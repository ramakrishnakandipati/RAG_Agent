"""Flask REST API with Swagger UI at /apidocs.

    python api/app.py
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flasgger import Swagger  # noqa: E402
from flask import Flask, Response, g, jsonify, request, send_from_directory  # noqa: E402
from flask_cors import CORS  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

import config  # noqa: E402
from agent.graph import (EVENT_TYPES, ConciergeEngine, NoPendingOffer, UnknownReservation,  # noqa: E402
                         pending_offer)
from agent.vlm_client import VLMUnavailable  # noqa: E402
from data.seed_generator import init_database  # noqa: E402
from scripts.export_outputs import (analytics_summary, export_dashboard, export_flows,  # noqa: E402
                                    export_pricing, flow_metrics)

log = config.setup_logger("api", "api.log")

WEATHER = ("AUTO", "SUNNY", "RAINY", "CONFERENCE_PEAK")
JOB_LIMIT = 200


def _doc(summary: str, tag: str, body: dict | None = None, params: list | None = None) -> dict[str, Any]:
    """Build a Swagger 2.0 operation description."""
    parameters = list(params or [])
    if body is not None:
        parameters.append({"in": "body", "name": "body", "required": True,
                           "schema": {"type": "object", "example": body}})
    return {"tags": [tag], "summary": summary, "parameters": parameters,
            "responses": {"200": {"description": "OK"}, "400": {"description": "Invalid request"},
                          "404": {"description": "Not found"}, "503": {"description": "Model unavailable"}}}


def _path_param(name: str, example: str) -> dict:
    return {"in": "path", "name": name, "required": True, "type": "string", "default": example}


def create_app(engine: ConciergeEngine | None = None) -> Flask:
    init_database()
    app = Flask(__name__)
    CORS(app, origins=[config.UI_URL, "http://127.0.0.1:8501"])
    app.json.sort_keys = False
    engine = engine or ConciergeEngine()
    app.extensions["engine"] = engine
    Swagger(app, config={"headers": [], "specs": [{"endpoint": "apispec", "route": "/apispec.json"}],
                         "static_url_path": "/flasgger_static", "swagger_ui": True, "specs_route": "/apidocs/"},
            template={"info": {"title": "Upsell Concierge API", "version": "1.0",
                               "description": "Pre-arrival and in-stay upsell flow."}})
    jobs: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------ cross-cutting
    @app.before_request
    def start_timer() -> None:
        g.started = time.perf_counter()

    @app.after_request
    def access_log(response: Response) -> Response:
        log.info("request", extra={"extra_fields": {
            "method": request.method, "path": request.path, "status": response.status_code,
            "ms": round((time.perf_counter() - g.get("started", time.perf_counter())) * 1000, 1)}})
        return response

    def fail(status: int, message: str):
        return jsonify({"error": message}), status

    @app.errorhandler(UnknownReservation)
    def unknown(exc):
        return fail(404, f"unknown reservation {exc}")

    @app.errorhandler(NoPendingOffer)
    def no_offer(exc):
        return fail(409, str(exc))

    @app.errorhandler(VLMUnavailable)
    def vlm_down(exc):
        return fail(503, str(exc))

    @app.errorhandler(ValueError)
    def invalid(exc):
        return fail(400, str(exc))

    @app.errorhandler(Exception)
    def unexpected(exc):
        if isinstance(exc, HTTPException):
            return fail(exc.code or 500, exc.description)
        log.exception("unhandled error on %s", request.path)
        return fail(500, f"{type(exc).__name__}: see outputs/logs/api.log")

    def json_body() -> dict[str, Any]:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValueError("a JSON object body is required")
        return body

    def required(body: dict, key: str) -> str:
        value = body.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'{key}' is required")
        return value.strip()

    def optional_bool(body: dict, key: str) -> bool | None:
        value = body.get(key)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"'{key}' must be true or false")
        return value

    # ------------------------------------------------------------ read endpoints
    def health():
        try:
            config.query_one("SELECT COUNT(*) AS n FROM reservations")
            database = {"ok": True, "path": config.DB_PATH.name}
        except Exception as exc:
            database = {"ok": False, "error": str(exc)}
        servers = engine.bridge.ping()
        model = None
        if servers["ml_pricing"]["reachable"]:
            model = engine.bridge.call("ml_pricing", "get_model_info")["result"]
        vlm = engine.vlm.health()
        core_ok = database["ok"] and all(s["reachable"] for s in servers.values())
        status = "healthy" if core_ok and vlm["online"] else "degraded" if core_ok else "unhealthy"
        return jsonify({"status": status, "database": database, "mcp_servers": servers,
                        "cuda_available": bool(model and model["device"] == "cuda"), "propensity_model": model,
                        "vlm": vlm, "fallback_default": config.VLM_FALLBACK_DEFAULT})

    def reservations():
        status = request.args.get("status", "ACTIVE").upper()
        limit = min(max(request.args.get("limit", 100, type=int), 1), 500)
        statuses = ("CONFIRMED", "IN_HOUSE") if status == "ACTIVE" else (status,)
        marks = ",".join("?" * len(statuses))
        rows = config.query(
            f"""SELECT r.reservation_id, r.guest_name, r.loyalty_tier, r.rate_code, r.room_type, r.room_number,
                       r.check_in, r.check_out, r.status, r.party_size,
                       i.housekeeping_status AS room_status,
                       (SELECT COALESCE(SUM(amount),0) FROM folio_ledger f
                         WHERE f.reservation_id=r.reservation_id) AS folio_total,
                       (SELECT o.status FROM offer_history o WHERE o.reservation_id=r.reservation_id
                         ORDER BY o.created_at DESC, o.rowid DESC LIMIT 1) AS offer_status
                FROM reservations r LEFT JOIN room_inventory i ON i.room_number=r.room_number
                WHERE r.status IN ({marks}) ORDER BY r.reservation_id LIMIT ?""", (*statuses, limit))
        return jsonify({"count": len(rows), "reservations": rows})

    def reservation_detail(res_id: str):
        row = config.query_one("SELECT * FROM reservations WHERE reservation_id=?", (res_id,))
        if not row:
            raise UnknownReservation(res_id)
        row["phone"] = config.mask_phone(row["phone"])
        folio = config.query("SELECT entry_id, description, category, amount, posted_at FROM folio_ledger "
                             "WHERE reservation_id=? ORDER BY entry_id", (res_id,))
        offers = config.query("SELECT offer_id, phase, offer_name, final_price, status, sms_copy, "
                              "visual_observations, image_path, vlm_mode, created_at FROM offer_history "
                              "WHERE reservation_id=? ORDER BY created_at, rowid", (res_id,))
        return jsonify({"reservation": row, "perks": config.LOYALTY_PERKS.get(row["loyalty_tier"], []),
                        "folio": folio, "folio_total": sum(f["amount"] for f in folio), "offers": offers,
                        "pending_offer_id": (pending_offer(res_id) or {}).get("offer_id"),
                        "trace": engine.traces(reservation_id=res_id)})

    def job(offer_id: str):
        entry = jobs.get(offer_id)
        if not entry:
            return fail(404, "unknown job")
        return jsonify({**entry, "trace": engine.traces(offer_id=offer_id)})

    def asset(name: str):
        return send_from_directory(config.ASSETS_DIR, name)

    # ------------------------------------------------------------ triggers
    def run_trigger(phase: str):
        body = json_body()
        res_id = required(body, "reservation_id")
        weather = str(body.get("weather_override") or "AUTO").upper()
        event = str(body.get("event_type") or "AUTO").upper()
        if weather not in WEATHER:
            raise ValueError(f"weather_override must be one of {WEATHER}")
        if event not in EVENT_TYPES:
            raise ValueError(f"event_type must be one of {EVENT_TYPES}")
        fallback = optional_bool(body, "fallback_mode")
        fallback = config.VLM_FALLBACK_DEFAULT if fallback is None else fallback
        engine.validate_trigger(res_id, phase, fallback)

        operational = None
        if phase == "in_stay" and event == "ROOM_CLEAN":
            number = str(body.get("room_number") or "402")
            operational = engine.bridge.call("pms", "set_housekeeping_status",
                                             room_number=number, status="CLEAN")["result"]
            if not operational["updated"]:
                raise ValueError(f"unknown room number {number}")

        offer_id = engine.new_offer_id()
        kwargs = {"phase": phase, "weather_override": weather, "event_type": event,
                  "fallback_mode": fallback, "offer_id": offer_id,
                  "released_room_type": (operational or {}).get("room_type") or ""}
        if not optional_bool(body, "async"):
            result = engine.trigger(res_id, **kwargs)
            return jsonify({**result, "operational_event": operational})

        def worker() -> None:
            try:
                jobs[offer_id] = {"state": "done", "result": engine.trigger(res_id, **kwargs),
                                  "operational_event": operational}
            except Exception as exc:  # reported to the poller instead of lost in the thread
                log.exception("background trigger failed")
                jobs[offer_id] = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}

        while len(jobs) >= JOB_LIMIT:
            jobs.pop(next(iter(jobs)))
        jobs[offer_id] = {"state": "running"}
        threading.Thread(target=worker, daemon=True).start()
        return jsonify({"offer_id": offer_id, "state": "running", "poll": f"/api/v1/jobs/{offer_id}"}), 202

    def pre_arrival():
        return run_trigger("pre_arrival")

    def in_stay():
        return run_trigger("in_stay")

    # ------------------------------------------------------------ guest reply webhook
    def guest_reply():
        if request.is_json:
            body = json_body()
            res_id, message = required(body, "reservation_id"), required(body, "message")
            result = engine.reply(res_id, message, optional_bool(body, "fallback_mode"))
            return jsonify(result)
        # Twilio posts form fields. NOTE: verify X-Twilio-Signature before exposing this publicly.
        sender, message = request.form.get("From", ""), request.form.get("Body", "").strip()
        if not sender or not message:
            raise ValueError("send JSON {reservation_id, message} or Twilio form fields From and Body")
        row = config.query_one(
            "SELECT r.reservation_id FROM reservations r JOIN offer_history o USING (reservation_id) "
            "WHERE r.phone=? AND o.status='SENT' ORDER BY o.created_at DESC LIMIT 1", (sender,))
        text = (engine.reply(row["reservation_id"], message)["outbound_reply"] if row
                else "There is no open offer for this number.")
        return Response(f'<?xml version="1.0" encoding="UTF-8"?><Response><Message>{escape(text)}</Message></Response>',
                        mimetype="application/xml")

    # ------------------------------------------------------------ pricing and analytics
    def simulate():
        body = json_body()
        allowed = {"loyalty_tier": str, "lead_time_days": int, "weather_match": bool, "base_price": float,
                   "marginal_cost": float, "category": str, "party_size": int, "nights": int, "adr": float,
                   "past_upsells": int}
        try:
            args = {k: allowed[k](v) for k, v in body.items() if k in allowed}
        except (TypeError, ValueError):
            raise ValueError("simulation parameters have the wrong type") from None
        result = engine.bridge.call("ml_pricing", "simulate_pricing", **args)["result"]
        if "error" in result:
            raise ValueError(result["error"])
        if body.get("export") is True:
            result["exported"] = export_pricing(result)
        return jsonify(result)

    def summary():
        return jsonify(analytics_summary(request.args.get("source", "all")))

    def export():
        body = request.get_json(silent=True) or {}
        return jsonify({"files": export_dashboard(str(body.get("source", "all"))) + export_flows()})

    def flows():
        return jsonify(flow_metrics())

    # ------------------------------------------------------------ routing
    example_res = {"reservation_id": "RES-10002", "weather_override": "SUNNY", "fallback_mode": False}
    routes: list[tuple[str, str, Any, dict]] = [
        ("GET", "/api/v1/health", health, _doc("SQLite, MCP, CUDA and VLM status", "system")),
        ("GET", "/api/v1/reservations", reservations, _doc("List reservations", "reservations", params=[
            {"in": "query", "name": "status", "type": "string", "default": "ACTIVE"},
            {"in": "query", "name": "limit", "type": "integer", "default": 100}])),
        ("GET", "/api/v1/reservations/<res_id>", reservation_detail,
         _doc("Guest, folio, offers and execution trace", "reservations", params=[_path_param("res_id", "RES-10002")])),
        ("POST", "/api/v1/triggers/pre-arrival", pre_arrival,
         _doc("Run the T-48h flow and dispatch an offer", "triggers", body=example_res)),
        ("POST", "/api/v1/triggers/in-stay", in_stay, _doc(
            "Run the in-stay flow for an operational event", "triggers",
            body={"reservation_id": "RES-10027", "event_type": "RAIN_STORM", "weather_override": "AUTO"})),
        ("GET", "/api/v1/jobs/<offer_id>", job,
         _doc("Progress of an async trigger", "triggers", params=[_path_param("offer_id", "OFF-...")])),
        ("POST", "/api/v1/webhooks/guest-reply", guest_reply, _doc(
            "Resume the paused thread with the guest's SMS (JSON or Twilio form)", "webhooks",
            body={"reservation_id": "RES-10002", "message": "YES"})),
        ("POST", "/api/v1/ml/simulate-pricing", simulate, _doc(
            "What-if propensity and margin simulation", "pricing",
            body={"loyalty_tier": "Gold", "lead_time_days": 7, "weather_match": True, "base_price": 250,
                  "marginal_cost": 60, "category": "cabana"})),
        ("GET", "/api/v1/analytics/summary", summary, _doc("Revenue and conversion KPIs", "analytics", params=[
            {"in": "query", "name": "source", "type": "string", "enum": ["all", "live", "seed"], "default": "all"}])),
        ("GET", "/api/v1/analytics/flows", flows,
         _doc("Per-stage and overall metrics of live executions", "analytics")),
        ("POST", "/api/v1/analytics/export", export,
         _doc("Write dashboard charts to outputs/visualizations", "analytics", body={"source": "all"})),
        ("GET", "/api/v1/assets/<path:name>", asset,
         _doc("Property preview image", "system", params=[_path_param("name", "cabana_poolside.png")])),
    ]
    for method, rule, view, doc in routes:
        view.specs_dict = doc  # read by flasgger
        app.add_url_rule(rule, view.__name__, view, methods=[method])
    return app


if __name__ == "__main__":
    application = create_app()
    application.extensions["engine"].bridge.ping()  # start MCP servers (and train the model) up front
    print(f"API on http://{config.FLASK_HOST}:{config.FLASK_PORT}  |  Swagger: /apidocs/")
    # No reloader: it would start a second set of MCP server processes.
    application.run(host=config.FLASK_HOST, port=config.FLASK_PORT, threaded=True, use_reloader=False)
