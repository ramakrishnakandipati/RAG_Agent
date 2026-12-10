"""Flask REST API with Flasgger docs at /apidocs. Sole owner of graph, sessions and inventory."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flasgger import Swagger  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

from agents import config, flows, llm  # noqa: E402
from agents.graph import Concierge  # noqa: E402
from data import synthetic_generator as gen  # noqa: E402
from mcp_servers import gateway, store  # noqa: E402
from ml import train_propensity_pricing as ml  # noqa: E402
from ml import visualizations  # noqa: E402

MAX_MESSAGE = 500


class BadRequest(Exception):
    pass


def _body() -> dict[str, Any]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("send a JSON object")
    return body


def _rid(body: dict[str, Any]) -> str:
    rid = body.get("reservation_id")
    if not isinstance(rid, str) or rid not in store.reservations:
        raise KeyError(f"unknown reservation_id {rid!r}")
    return rid


def _overrides(body: dict[str, Any]) -> dict[str, Any]:
    weather, occupancy, clock = (body.get(k) for k in ("weather", "occupancy_pct", "local_time"))
    if weather is not None and weather not in gen.WEATHER:
        raise BadRequest(f"weather must be one of {gen.WEATHER}")
    if occupancy is not None and not (isinstance(occupancy, (int, float)) and 0 <= occupancy <= 100):
        raise BadRequest("occupancy_pct must be 0-100")
    if clock is not None and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(clock)):
        raise BadRequest("local_time must be HH:MM")
    return {"weather": weather, "occupancy_pct": occupancy, "local_time": clock}


def create_app() -> Flask:
    app = Flask(__name__)
    Swagger(app, template={"info": {"title": "Ancillary Revenue Concierge API", "version": "1.0",
                                    "description": "Local demo. No authentication; guest messaging is simulated."}})
    concierge = Concierge()
    ml.load_models()
    log = config.get_logger("api")

    @app.errorhandler(BadRequest)
    def _bad(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(KeyError)
    def _missing(exc):
        return jsonify(error=str(exc.args[0])), 404

    @app.errorhandler(ValueError)
    def _conflict(exc):
        return jsonify(error=str(exc)), 409

    @app.get("/api/v1/health")
    def health():
        """Service, GPU, model and VLM status.
        ---
        responses: {200: {description: Health report}}
        """
        metrics_path = config.LOG_DIR / "ml_training_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        return jsonify(status="ok",
                       gpu={"xgboost_cuda_build": bool(ml.xgb.build_info().get("USE_CUDA")),
                            "training_devices": sorted({m["device"] for m in metrics.get("models", {}).values()})},
                       xgboost_models_loaded=sorted(ml.load_models()), llm=llm.health(refresh=True))

    @app.get("/api/v1/reservations")
    def reservations():
        """Active guests with tier, rate code, weather, message count and folio.
        ---
        responses: {200: {description: Reservation list}}
        """
        return jsonify(reservations=list(store.reservations.values()))

    @app.post("/api/v1/trigger/evaluate")
    def evaluate():
        """Run context, merchandising and the policy gateway for one guest.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [reservation_id]
              properties:
                reservation_id: {type: string, example: RES-1001}
                weather: {type: string, enum: [sunny, cloudy, rain, heavy_rain]}
                occupancy_pct: {type: number, example: 72}
                local_time: {type: string, example: "14:00"}
        responses:
          200: {description: State trace, guardrail decisions and outbound payload}
          404: {description: Unknown reservation}
        """
        body = _body()
        return jsonify(concierge.trigger(_rid(body), **_overrides(body)))

    @app.post("/api/v1/chat/reply")
    def reply():
        """Resume the paused LangGraph thread with a guest message.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [reservation_id, message]
              properties:
                reservation_id: {type: string, example: RES-1001}
                message: {type: string, example: "Can we do $115?"}
        responses:
          200: {description: Negotiation result and updated folio}
          409: {description: No delivered, open offer}
        """
        body = _body()
        rid, message = _rid(body), body.get("message")
        if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE:
            raise BadRequest(f"message must be 1-{MAX_MESSAGE} characters")
        result = concierge.reply(rid, message.strip())
        visualizations.export()
        return jsonify(result)

    @app.get("/api/v1/sessions/<reservation_id>")
    def session(reservation_id):
        """Current conversation, offer, trace and guardrail events for one guest.
        ---
        parameters: [{in: path, name: reservation_id, type: string, required: true}]
        responses: {200: {description: Session snapshot}}
        """
        return jsonify(concierge.snapshot(reservation_id))

    @app.post("/api/v1/demo/advance-clock")
    def advance_clock():
        """Move the simulated property clock and release messages held for quiet hours.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema: {type: object, properties: {reservation_id: {type: string, example: RES-1002}, local_time: {type: string, example: "08:05"}}}
        responses: {200: {description: Session snapshot}}
        """
        body = _body()
        return jsonify(concierge.advance_clock(_rid(body), _overrides(body)["local_time"]))

    @app.post("/api/v1/demo/reset")
    def reset():
        """Reset one guest (or everything) so a demo can be replayed. The audit log is kept.
        ---
        parameters:
          - in: body
            name: body
            schema: {type: object, properties: {reservation_id: {type: string}}}
        responses: {200: {description: Reset done}}
        """
        body = request.get_json(silent=True) or {}
        concierge.reset(_rid(body) if body.get("reservation_id") else None)
        return jsonify(reset=body.get("reservation_id") or "all")

    @app.get("/api/v1/flows")
    def last_flows():
        """Metrics from the most recent end-to-end flow run.
        ---
        responses: {200: {description: Flow report, or null if none has run}}
        """
        return jsonify(report=flows.load())

    @app.post("/api/v1/flows/run")
    def run_flows():
        """Reset demo state, then run every end-to-end example with per-stage and overall metrics.
        ---
        responses: {200: {description: Flow report}}
        """
        report = flows.run_all(concierge)
        visualizations.export()
        return jsonify(report=report)

    @app.post("/api/v1/pricing/curve")
    def pricing_curve():
        """Propensity, price and expected margin across discounts for a what-if guest.
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema: {type: object, properties: {profile: {type: object}, components: {type: array, items: {type: string}}}}
        responses: {200: {description: Optimiser output}}
        """
        body = _body()
        profile, components = body.get("profile"), body.get("components")
        if not isinstance(components, list) or not components or not set(components) <= set(config.RULES["offers"]):
            raise BadRequest(f"components must be a non-empty list drawn from {list(config.RULES['offers'])}")
        defaults = dict(store.get("RES-1001"))
        defaults.update({k: v for k, v in (profile or {}).items() if k in defaults})
        return jsonify(ml.optimize_price(defaults, components))

    @app.get("/api/v1/inventory")
    def inventory():
        """Sellable quantity per resource after the 10% buffer.
        ---
        responses: {200: {description: Inventory}}
        """
        return jsonify(inventory=[store.availability(name) for name in store.inventory])

    @app.get("/api/v1/guardrails/audit")
    def audit():
        """Latest guardrail audit records.
        ---
        parameters: [{in: query, name: limit, type: integer, default: 200}]
        responses: {200: {description: Audit rows}}
        """
        limit = max(1, min(request.args.get("limit", 200, type=int), 5000))
        return jsonify(records=store.audit_rows(limit))

    @app.get("/api/v1/outputs/summary")
    def outputs_summary():
        """Paths and metrics for logs, plots, visualizations and screenshots.
        ---
        responses: {200: {description: Output inventory}}
        """
        visualizations.export()
        def listing(folder: Path) -> list[str]:
            return sorted(str(p) for p in folder.glob("*") if p.is_file() and p.name != ".gitkeep")
        def load(name: str) -> Any:
            path = config.LOG_DIR / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return jsonify(logs=listing(config.LOG_DIR), plots=listing(config.PLOTS_DIR),
                       visualizations=listing(config.VIZ_DIR), screenshots=listing(config.SCREENSHOT_DIR),
                       ml_metrics=load("ml_training_metrics.json"), vlm_chart_audit=load("vlm_chart_audit.json"),
                       mcp_calls=len(gateway.calls))

    log.info("API ready, LLM online=%s", llm.health().get("online"))
    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=config.API_PORT, use_reloader=False, threaded=True)
