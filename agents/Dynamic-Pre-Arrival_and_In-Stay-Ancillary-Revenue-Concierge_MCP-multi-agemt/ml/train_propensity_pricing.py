"""Train four XGBoost propensity models (GPU with CPU fallback), optimise bundle prices, plot and audit."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import config, llm  # noqa: E402
from agents.state import ChartAudit  # noqa: E402
from data import synthetic_generator as gen  # noqa: E402

log = config.get_logger("ml")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical order
INK, MUTED = "#1f2430", "#6b7280"
NUMERIC = ["occupancy_pct", "lead_time_hours", "party_size", "nights", "past_spend", "discount_pct"]
FEATURES = NUMERIC + ["tier_level"] + [f"rate_{r}" for r in gen.RATES] + [f"weather_{w}" for w in gen.WEATHER]
_models: dict[str, xgb.XGBClassifier] = {}


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    out = df[NUMERIC].astype(float).copy()
    out["tier_level"] = df["loyalty_tier"].map({t: i for i, t in enumerate(gen.TIERS)}).astype(float)
    for rate in gen.RATES:
        out[f"rate_{rate}"] = (df["rate_code"] == rate).astype(float)
    for weather in gen.WEATHER:
        out[f"weather_{weather}"] = (df["weather"] == weather).astype(float)
    return out[FEATURES]


def _fit(x: np.ndarray, y: np.ndarray, device: str) -> xgb.XGBClassifier:
    # A bigger discount can never lower predicted conversion.
    constraints = tuple(1 if f == "discount_pct" else 0 for f in FEATURES)
    model = xgb.XGBClassifier(n_estimators=220, max_depth=3, learning_rate=0.05, subsample=0.9,
                              colsample_bytree=0.9, min_child_weight=8, eval_metric="logloss",
                              tree_method="hist", device=device, monotone_constraints=constraints,
                              random_state=gen.SEED)
    model.fit(x, y)
    return model


def device_used(model: xgb.XGBClassifier) -> str:
    """XGBoost may only warn when CUDA is unavailable, so read back what it actually used."""
    cfg = json.loads(model.get_booster().save_config())
    return cfg["learner"]["generic_param"]["device"]


def train() -> dict[str, Any]:
    if not gen.TRAINING_CSV.exists():
        gen.main()
    df = pd.read_csv(gen.TRAINING_CSV)
    x = featurize(df).to_numpy()
    train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=gen.SEED)
    metrics: dict[str, Any] = {"rows": len(df), "trained_at": datetime.now(timezone.utc).isoformat(), "models": {}}
    curves = {}
    for target in gen.TARGETS:
        y = df[target].to_numpy()
        try:
            model = _fit(x[train_idx], y[train_idx], "cuda")
        except xgb.core.XGBoostError as exc:
            log.warning("CUDA training failed (%s); using CPU", exc)
            model = _fit(x[train_idx], y[train_idx], "cpu")
        used = device_used(model)
        model.get_booster().set_param({"device": "cpu"})   # single-row inference is faster on CPU
        probability = model.predict_proba(x[test_idx])[:, 1]
        metrics["models"][target] = {
            "roc_auc": round(float(roc_auc_score(y[test_idx], probability)), 4),
            "log_loss": round(float(log_loss(y[test_idx], probability)), 4),
            "positive_rate": round(float(y.mean()), 4), "device": used}
        curves[target] = roc_curve(y[test_idx], probability)[:2]
        model.save_model(config.MODEL_DIR / f"{target}.json")
        _models[target] = model
        log.info("%s trained on %s, AUC %.3f", target, used, metrics["models"][target]["roc_auc"])
    (config.LOG_DIR / "ml_training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_all(curves, metrics)
    return metrics


def load_models() -> dict[str, xgb.XGBClassifier]:
    if len(_models) < len(gen.TARGETS):
        if not all((config.MODEL_DIR / f"{t}.json").exists() for t in gen.TARGETS):
            train()
        for target in gen.TARGETS:
            model = xgb.XGBClassifier()
            model.load_model(config.MODEL_DIR / f"{target}.json")
            model.get_booster().set_param({"device": "cpu"})
            _models[target] = model
    return _models


def propensity(profile: dict[str, Any], offer_id: str, discounts: list[float]) -> np.ndarray:
    """Probability of acceptance for one offer at each discount level."""
    if offer_id in gen.TARGETS:
        frame = pd.DataFrame([{**profile, "discount_pct": d} for d in discounts])
        return load_models()[offer_id].predict_proba(featurize(frame).to_numpy())[:, 1]
    # Offers without a trained model (cabana, breakfast) use a transparent rule.
    base = {"sunny": 0.30, "cloudy": 0.20}.get(profile["weather"], 0.05)
    return np.array([min(0.95, base + (0.30 if d >= 0.199 else 0.0) + 0.1 * d) for d in discounts])


def optimize_price(profile: dict[str, Any], components: list[str]) -> dict[str, Any]:
    """Pick the discount maximising expected margin while never pricing below the margin floor."""
    rules = config.RULES["guardrails"]
    offers = config.RULES["offers"]
    list_price = float(sum(offers[c]["list_price"] for c in components))
    cost = float(sum(offers[c]["unit_cost"] for c in components))
    floor = float(math.ceil(round(cost / (1 - rules["min_gross_margin_floor"]), 2)))
    grid = [d for d in gen.DISCOUNTS if d <= rules["max_discount"] + 1e-9]
    probability = np.mean([propensity(profile, c, grid) for c in components], axis=0)
    curve = [{"discount_pct": d, "price": round(list_price * (1 - d)), "probability": round(float(p), 4),
              "expected_margin": round(float(p) * (round(list_price * (1 - d)) - cost), 2),
              "allowed": round(list_price * (1 - d)) >= floor} for d, p in zip(grid, probability)]
    allowed = [row for row in curve if row["allowed"]]
    best = max(allowed, key=lambda r: r["expected_margin"]) if allowed else {
        **curve[0], "price": max(list_price, floor)}
    return {"list_price": list_price, "unit_cost": cost, "floor_price": floor, "price": float(best["price"]),
            "discount_pct": best["discount_pct"], "probability": best["probability"],
            "expected_margin": best["expected_margin"], "curve": curve}


# ------------------------------------------------------------------ plots
def _style(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _label(offer_id: str) -> str:
    return config.RULES["offers"][offer_id]["name"]


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / name, dpi=140)
    plt.close(fig)


def plot_all(curves: dict[str, tuple], metrics: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for color, (target, (fpr, tpr)) in zip(SERIES, curves.items()):
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{_label(target)} (AUC {metrics['models'][target]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Chance")
    _style(ax, "Propensity ROC curves (hold-out set, synthetic data)", "False positive rate", "True positive rate")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "propensity_roc_curves.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, color, target in zip(axes.flat, SERIES, gen.TARGETS):
        top = pd.Series(_models[target].feature_importances_, index=FEATURES).nlargest(6)[::-1]
        ax.barh(top.index, top.values, color=color, height=0.6)
        _style(ax, _label(target), "Importance (gain)")
    fig.suptitle("XGBoost feature importance (top 6 per model)", color=INK, fontsize=13)
    _save(fig, "xgb_feature_importance.png")

    base = {"loyalty_tier": "Silver", "rate_code": "BAR", "weather": "heavy_rain", "lead_time_hours": 24,
            "party_size": 2, "nights": 3, "past_spend": 420.0, "occupancy_pct": 72.0}
    occupancy = [40, 50, 60, 70, 80, 90]
    bundle = config.RULES["bundles"]["rain_retreat"]["components"]
    results = [optimize_price({**base, "occupancy_pct": o}, bundle) for o in occupancy]
    grid = np.array([[row["expected_margin"] if row["allowed"] else np.nan for row in r["curve"]] for r in results])
    discounts = [row["discount_pct"] for row in results[0]["curve"]]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    mesh = ax.imshow(grid, aspect="auto", cmap="Blues", origin="lower")
    for i in range(len(occupancy)):
        for j in range(len(discounts)):
            value = grid[i, j]
            ax.text(j, i, "below floor" if np.isnan(value) else f"${value:.0f}", ha="center", va="center",
                    fontsize=9, color="white" if value > (np.nanmin(grid) + np.nanmax(grid)) / 2 else INK)
    ax.set_xticks(range(len(discounts)), [f"{d:.0%}\n${results[0]['curve'][j]['price']}" for j, d in enumerate(discounts)])
    ax.set_yticks(range(len(occupancy)), [f"{o}%" for o in occupancy])
    _style(ax, f"Expected margin per offer, Rainy-Day Retreat (floor ${results[0]['floor_price']:.0f})",
           "Discount / bundle price", "Occupancy")
    ax.grid(False)
    fig.colorbar(mesh, ax=ax, label="Expected margin ($)")
    _save(fig, "dynamic_bundle_margin_surface.png")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    width = 0.2
    for k, (color, target) in enumerate(zip(SERIES, gen.TARGETS)):
        values = [propensity({**base, "weather": w}, target, [0.20])[0] for w in gen.WEATHER]
        positions = np.arange(len(gen.WEATHER)) + (k - 1.5) * width
        ax.bar(positions, values, width - 0.02, color=color, label=_label(target))
        for xpos, v in zip(positions, values):
            ax.text(xpos, v + 0.01, f"{v:.0%}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(gen.WEATHER)), [w.replace("_", " ").title() for w in gen.WEATHER])
    _style(ax, "Predicted conversion at 20% off, by weather", "", "Probability of acceptance")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncols=2)
    _save(fig, "weather_conversion_uplift.png")


def audit_charts() -> dict[str, Any]:
    """Ask the vision model to QA each plot. Fallback only checks the files and says so."""
    results = []
    for path in sorted(config.PLOTS_DIR.glob("*.png")):
        audit, meta = llm.structured(
            ChartAudit, "You are a strict data-visualisation QA reviewer.",
            "Review this chart. Report the title you see, whether all text is legible, the single most "
            "important observation, and any real problems (overlaps, clipped text, missing labels).",
            images=[path])
        entry = audit.model_dump() if audit else {
            "title_seen": "", "readable": None, "issues": [],
            "key_observation": "Not visually inspected: model unavailable. File exists and is non-empty."
            if path.stat().st_size > 0 else "Empty file"}
        results.append({"chart": path.name, "engine": meta["engine"], **entry})
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "charts": results}
    (config.LOG_DIR / "vlm_chart_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(audit: Optional[bool] = True) -> None:
    train()
    if audit:
        audit_charts()


if __name__ == "__main__":
    main()
