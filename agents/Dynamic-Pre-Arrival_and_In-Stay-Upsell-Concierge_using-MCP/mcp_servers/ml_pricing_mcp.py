"""FastMCP Server 4: XGBoost ancillary propensity (CUDA with CPU fallback) and margin-floor pricing.

The classifier is trained on synthetic conversion data, so its probabilities show the
mechanics of the system; they are not business forecasts.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402
from fastmcp import FastMCP  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve  # noqa: E402

import config  # noqa: E402

log = config.setup_logger("mcp.ml", "mcp_ml_pricing.log")
mcp = FastMCP("ml_pricing")
warnings.filterwarnings("ignore", message=".*mismatched devices.*")

FEATURES = ["loyalty_rank", "lead_time_days", "party_size", "nights", "adr", "past_upsells",
            "category_code", "base_price", "weather_match", "is_ota"]
TRAIN_ROWS = 40_000
#: Price sensitivity by loyalty tier: change in log-odds per 100% discount.
ELASTICITY = {"Member": 4.2, "Silver": 3.6, "Gold": 3.0, "Platinum": 2.4}

_model: dict[str, Any] = {}


def _synthetic_data(n: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    loyalty = rng.integers(0, 4, n)
    lead = rng.integers(0, 120, n)
    party = rng.integers(1, 5, n)
    nights = rng.integers(1, 6, n)
    adr = rng.uniform(180, 1100, n)
    past = rng.choice(4, n, p=[0.62, 0.24, 0.10, 0.04])
    category = rng.integers(0, len(config.CATEGORIES), n)
    price = rng.uniform(40, 900, n)
    match = rng.integers(0, 2, n)
    ota = rng.integers(0, 2, n)
    category_bias = np.array([0.1, 0.0, -0.05, -0.1, 0.25])[category]
    logit = (-1.55 + 0.20 * loyalty + 0.45 * past + 0.95 * match - 0.0032 * price + 0.0009 * adr
             + 0.10 * (party == 2) + 0.07 * nights - 0.004 * lead - 0.30 * ota + category_bias
             + 0.35 * ((category == 0) & (nights >= 3)) + rng.normal(0, 0.25, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    x = np.column_stack([loyalty, lead, party, nights, adr, past, category, price, match, ota]).astype(np.float32)
    return x, y


def _fit(x: np.ndarray, y: np.ndarray, device: str) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.9,
                              colsample_bytree=0.9, eval_metric="logloss", tree_method="hist", device=device)
    model.fit(x, y)
    return model


def _save_plots(y_true: np.ndarray, raw: np.ndarray, calibrated: np.ndarray, model: xgb.XGBClassifier,
                auc: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_true, calibrated)
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (synthetic holdout)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "roc_curve.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    edges = np.linspace(0, 1, 11)
    for probs, label in ((raw, "raw"), (calibrated, "isotonic")):
        bins = np.clip(np.digitize(probs, edges) - 1, 0, 9)
        used = [b for b in range(10) if (bins == b).sum() >= 20]
        ax.plot([probs[bins == b].mean() for b in used], [y_true[bins == b].mean() for b in used], "o-", label=label)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="Predicted probability", ylabel="Observed rate", title="Calibration (synthetic holdout)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "calibration.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    order = np.argsort(model.feature_importances_)
    ax.barh([FEATURES[i] for i in order], model.feature_importances_[order])
    ax.set(title="XGBoost feature importance")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)


def train_or_load(force: bool = False) -> dict[str, Any]:
    """Load the cached model, or train it on CUDA (CPU if CUDA training fails)."""
    if _model and not force:
        return _model
    config.ensure_dirs()
    model_path, meta_path = config.MODEL_DIR / "propensity_xgb.json", config.MODEL_DIR / "propensity_meta.json"
    plotted = (config.PLOTS_DIR / "roc_curve.png").exists()  # retrain (under a second) to redraw
    if not force and plotted and model_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        model.set_params(device=meta["device"])
        try:
            model.predict_proba(np.zeros((1, len(FEATURES)), dtype=np.float32))
        except xgb.core.XGBoostError:
            model.set_params(device="cpu")
            meta["device"] = "cpu"
        _model.update(model=model, meta=meta)
        return _model

    x, y = _synthetic_data(TRAIN_ROWS)
    fit_end, cal_end = int(0.7 * TRAIN_ROWS), int(0.85 * TRAIN_ROWS)
    started = time.perf_counter()
    try:
        model, device = _fit(x[:fit_end], y[:fit_end], "cuda"), "cuda"
    except xgb.core.XGBoostError as exc:
        log.warning("CUDA training failed, using CPU: %s", str(exc).splitlines()[0])
        model, device = _fit(x[:fit_end], y[:fit_end], "cpu"), "cpu"
    seconds = time.perf_counter() - started
    # XGBoost only warns when it was built without CUDA; record what it actually used.
    actual = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
    if device == "cuda" and not actual.startswith("cuda"):
        device = "cpu"

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(model.predict_proba(x[fit_end:cal_end])[:, 1], y[fit_end:cal_end])
    raw = model.predict_proba(x[cal_end:])[:, 1]
    calibrated = iso.predict(raw)
    auc = float(roc_auc_score(y[cal_end:], calibrated))
    meta = {"device": device, "train_seconds": round(seconds, 2), "auc": round(auc, 4),
            "brier": round(float(brier_score_loss(y[cal_end:], calibrated)), 4), "rows": TRAIN_ROWS,
            "iso_x": iso.X_thresholds_.tolist(), "iso_y": iso.y_thresholds_.tolist(), "synthetic": True}
    model.save_model(model_path)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    _save_plots(y[cal_end:], raw, calibrated, model, auc)
    log.info("trained propensity model device=%s auc=%.3f in %.1fs", device, auc, seconds)
    _model.update(model=model, meta=meta)
    return _model


def _predict(rows: list[list[float]]) -> list[float]:
    bundle = train_or_load()
    raw = bundle["model"].predict_proba(np.array(rows, dtype=np.float32))[:, 1]
    calibrated = np.interp(raw, bundle["meta"]["iso_x"], bundle["meta"]["iso_y"])
    return [float(min(max(p, 0.0), 1.0)) for p in calibrated]


def _weather_match(category: str, weather: dict[str, Any]) -> int:
    condition = weather.get("condition", "SUNNY")
    if condition == "RAINY":
        return int(category in ("spa", "dining", "late_checkout"))
    if condition == "CONFERENCE_PEAK":
        return int(category in ("dining", "late_checkout"))
    return int(category in ("cabana", "room") and weather.get("temp_f", 80) >= 78)


def _feature_row(guest: dict[str, Any], category: str, base_price: float, match: int) -> list[float]:
    tier = guest.get("loyalty_tier", "Member")
    return [config.LOYALTY_TIERS.index(tier) if tier in config.LOYALTY_TIERS else 0,
            guest.get("lead_time_days", 14), guest.get("party_size", 2), guest.get("nights", 2),
            guest.get("adr", 280), guest.get("past_upsells", 0), config.CATEGORIES.index(category),
            base_price, match, int(guest.get("rate_code") == "OTA_OPAQUE")]


def propensity_at_discount(p0: float, loyalty_tier: str, discount: float) -> float:
    """Shift the rack-price log-odds by the tier's price elasticity."""
    p0 = min(max(p0, 1e-4), 1 - 1e-4)
    logit = math.log(p0 / (1 - p0)) + ELASTICITY.get(loyalty_tier, 3.5) * discount
    return 1 / (1 + math.exp(-logit))


def optimize_price(base_price: float, marginal_cost: float, loyalty_tier: str, p0: float) -> dict[str, Any]:
    """Whole-dollar price maximizing p * (price - cost) within [70% of rack, rack] and above the floor."""
    floor = marginal_cost + config.MIN_NET_MARGIN
    lowest = max(math.ceil(floor), math.ceil(base_price * (1 - config.MAX_DISCOUNT) - 1e-9))
    highest = math.floor(base_price + 1e-9)
    if base_price <= 0 or lowest > highest:
        return {"feasible": False, "margin_floor": floor, "reason": "rack price cannot clear the margin floor"}
    best: dict[str, Any] = {}
    for price in range(lowest, highest + 1):
        discount = 1 - price / base_price
        p = propensity_at_discount(p0, loyalty_tier, discount)
        value = p * (price - marginal_cost)
        if not best or value > best["expected_margin"]:
            best = {"final_price": float(price), "discount_pct": round(max(discount, 0.0), 4),
                    "propensity_at_price": p, "expected_margin": value}
    return {"feasible": True, "margin_floor": floor, **best}


@mcp.tool
def score_ancillary_propensity(guest_profile: dict, candidates: list[dict], weather: dict) -> dict[str, Any]:
    """Calibrated conversion probability at rack price for each candidate (needs category and rack_price)."""
    if not candidates:
        return {"scores": [], "device": train_or_load()["meta"]["device"]}
    matches = [_weather_match(c["category"], weather) for c in candidates]
    probs = _predict([_feature_row(guest_profile, c["category"], c["rack_price"], m)
                      for c, m in zip(candidates, matches)])
    return {"scores": [{"candidate_ref": c.get("candidate_ref"), "propensity": round(p, 4), "weather_match": m}
                       for c, p, m in zip(candidates, probs, matches)],
            "device": train_or_load()["meta"]["device"]}


@mcp.tool
def calculate_dynamic_offer(base_price: float, marginal_cost: float, loyalty_tier: str, propensity_score: float,
                            reservation_id: str = "", candidate_ref: str = "") -> dict[str, Any]:
    """Optimal 0-30% discount above the margin floor, locked with an HMAC pricing token."""
    result = optimize_price(base_price, marginal_cost, loyalty_tier, propensity_score)
    if not result["feasible"]:
        return result
    expires = int(time.time()) + config.TOKEN_TTL_S
    result["pricing_token"] = config.sign_pricing_token({
        "reservation_id": reservation_id, "candidate_ref": candidate_ref, "final_price": result["final_price"],
        "marginal_cost": marginal_cost, "loyalty_tier": loyalty_tier, "expires_at": expires})
    result["expires_at"] = expires
    result["propensity_at_price"] = round(result["propensity_at_price"], 4)
    result["expected_margin"] = round(result["expected_margin"], 2)
    return result


@mcp.tool
def simulate_pricing(loyalty_tier: str = "Gold", lead_time_days: int = 7, weather_match: bool = True,
                     base_price: float = 250, marginal_cost: float = 60, category: str = "cabana",
                     party_size: int = 2, nights: int = 3, adr: float = 320, past_upsells: int = 0) -> dict[str, Any]:
    """What-if curve of propensity and expected margin across discounts, for the pricing lab."""
    if category not in config.CATEGORIES or loyalty_tier not in config.LOYALTY_TIERS:
        return {"error": "unknown category or loyalty tier"}
    if base_price <= 0 or marginal_cost < 0:
        return {"error": "base_price must be positive and marginal_cost non-negative"}
    guest = {"loyalty_tier": loyalty_tier, "lead_time_days": lead_time_days, "party_size": party_size,
             "nights": nights, "adr": adr, "past_upsells": past_upsells}
    match = int(weather_match)
    p0 = _predict([_feature_row(guest, category, base_price, match)])[0]
    floor = marginal_cost + config.MIN_NET_MARGIN
    curve = []
    for step in range(0, 41):
        discount = step / 100
        price = base_price * (1 - discount)
        p = propensity_at_discount(p0, loyalty_tier, discount)
        curve.append({"discount_pct": discount, "price": round(price, 2), "propensity": round(p, 4),
                      "expected_margin": round(p * (price - marginal_cost), 2),
                      "allowed": price >= floor and discount <= config.MAX_DISCOUNT})
    leads = list(range(0, 121, 6))
    lead_probs = _predict([_feature_row({**guest, "lead_time_days": d}, category, base_price, match) for d in leads])
    return {"propensity_at_rack": round(p0, 4), "margin_floor": floor, "curve": curve,
            "lead_time_curve": [{"lead_time_days": d, "propensity": round(p, 4)} for d, p in zip(leads, lead_probs)],
            "optimal": optimize_price(base_price, marginal_cost, loyalty_tier, p0),
            "device": train_or_load()["meta"]["device"]}


@mcp.tool
def get_model_info() -> dict[str, Any]:
    """Device and holdout metrics of the loaded propensity model."""
    meta = train_or_load()["meta"]
    return {k: meta[k] for k in ("device", "auc", "brier", "rows", "train_seconds", "synthetic")}


if __name__ == "__main__":
    train_or_load()
    log.info("ML pricing MCP server starting")
    mcp.run(show_banner=False)
