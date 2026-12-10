"""Centralized settings plus the small helpers every process shares.

The Flask API, the four MCP server subprocesses, tests and scripts all import this
module, so paths, database access, logging and pricing-token signing live here.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


# ---------------------------------------------------------------- paths
DATA_DIR = ROOT / "data"
DB_PATH = Path(_env("UPSELL_DB_PATH", str(DATA_DIR / "hospitality_upsell.db")))
CHECKPOINT_DB_PATH = DB_PATH.with_name(DB_PATH.stem + "_checkpoints.db")
ASSETS_DIR = DATA_DIR / "assets"
MODEL_DIR = Path(_env("UPSELL_MODEL_DIR", str(DATA_DIR / "models")))
OUTPUT_DIR = Path(_env("UPSELL_OUTPUT_DIR", str(ROOT / "outputs")))
PLOTS_DIR = OUTPUT_DIR / "plots"
VIZ_DIR = OUTPUT_DIR / "visualizations"
SCREENS_DIR = OUTPUT_DIR / "screens"
LOGS_DIR = OUTPUT_DIR / "logs"

# ---------------------------------------------------------------- VLM backend
VLM_BASE_URL = _env("VLM_BASE_URL", "http://127.0.0.1:1234/v1")
VLM_MODEL = _env("VLM_MODEL", "qwen3-vl-30b-a3b-instruct")
VLM_API_KEY = _env("VLM_API_KEY", "not-needed")
VLM_TIMEOUT_S = float(_env("VLM_TIMEOUT_S", "180"))
VLM_FALLBACK_DEFAULT = _env("VLM_FALLBACK", "0").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------- services
FLASK_HOST = _env("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(_env("FLASK_PORT", "5000"))
API_URL = _env("UPSELL_API_URL", f"http://127.0.0.1:{FLASK_PORT}")
UI_URL = _env("UPSELL_UI_URL", "http://localhost:8501")

# ---------------------------------------------------------------- business rules
LOCATION = _env("RESORT_LOCATION", "Miami Beach, FL")
ROOM_TIERS: list[str] = [
    "Standard King",
    "Garden Balcony",
    "Oceanfront Junior Suite",
    "Panoramic Corner Suite",
    "Presidential Villa",
]
LOYALTY_TIERS: list[str] = ["Member", "Silver", "Gold", "Platinum"]
CATEGORIES: list[str] = ["room", "spa", "dining", "cabana", "late_checkout"]

#: Perks a tier already receives free. Offers in these categories are suppressed.
LOYALTY_PERKS: dict[str, list[dict[str, str]]] = {
    "Member": [],
    "Silver": [{"code": "welcome_drink", "label": "Welcome drink"}],
    "Gold": [{"code": "welcome_drink", "label": "Welcome drink"},
             {"code": "breakfast", "label": "Complimentary breakfast"}],
    "Platinum": [{"code": "late_checkout", "label": "Complimentary 2:00 PM late checkout"},
                 {"code": "breakfast", "label": "Complimentary breakfast"}],
}

#: Minimum net margin in dollars: final_price >= marginal_cost + this.
MIN_NET_MARGIN: float = float(_env("MIN_NET_MARGIN", "25"))
MAX_DISCOUNT: float = 0.30
INVENTORY_BUFFER: int = int(_env("INVENTORY_BUFFER", "2"))
SMS_MAX_CHARS: int = 260
OFFER_CAP_PER_PHASE: int = 1
TOKEN_TTL_S: int = int(_env("TOKEN_TTL_S", str(72 * 3600)))


def ensure_dirs() -> None:
    for path in (DATA_DIR, ASSETS_DIR, MODEL_DIR, PLOTS_DIR, VIZ_DIR, SCREENS_DIR, LOGS_DIR, DB_PATH.parent):
        path.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- database
def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def get_db(write: bool = False) -> Iterator[sqlite3.Connection]:
    """Yield a connection; with write=True the block is one IMMEDIATE transaction."""
    conn = connect()
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        if conn.in_transaction:
            conn.commit()
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()


def query(sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
    with get_db() as db:
        return [dict(r) for r in db.execute(sql, params).fetchall()]


def query_one(sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
    rows = query(sql, params)
    return rows[0] if rows else None


# ---------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logger(name: str, filename: str) -> logging.Logger:
    """JSON logger to outputs/logs/<filename> and stderr (stdout is reserved for MCP stdio)."""
    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    file_handler = RotatingFileHandler(LOGS_DIR / filename, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    stream_handler.setLevel(logging.WARNING)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def append_jsonl(filename: str, record: dict[str, Any]) -> None:
    ensure_dirs()
    with open(LOGS_DIR / filename, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": utc_now(), **record}, default=str) + "\n")


def mask_phone(phone: str | None) -> str:
    return f"***-***-{phone[-4:]}" if phone else ""


# ---------------------------------------------------------------- pricing tokens
def _secret() -> bytes:
    configured = os.environ.get("PRICING_HMAC_SECRET", "").strip()
    if configured:
        return configured.encode()
    path = DB_PATH.with_name(".pricing_secret")
    try:
        with open(path, "x", encoding="ascii") as handle:  # first process wins
            handle.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    return path.read_text(encoding="ascii").strip().encode()


def sign_pricing_token(payload: dict[str, Any]) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, sort_keys=True).encode()).decode()
    signature = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def verify_pricing_token(token: str) -> dict[str, Any] | None:
    """Return the signed payload, or None if the token is malformed or tampered with."""
    try:
        body, signature = token.split(".", 1)
        expected = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        return json.loads(base64.urlsafe_b64decode(body.encode()))
    except (ValueError, AttributeError, TypeError):
        return None
