"""Paths, environment settings, property rules and logging shared by every module."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RULES = yaml.safe_load((ROOT / "config" / "property_rules.yaml").read_text(encoding="utf-8"))

DATA_DIR = Path(os.getenv("ARC_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("ARC_MODEL_DIR", ROOT / "ml" / "models"))
OUTPUT_DIR = Path(os.getenv("ARC_OUTPUT_DIR", ROOT / "outputs"))
PLOTS_DIR = OUTPUT_DIR / "plots"
VIZ_DIR = OUTPUT_DIR / "visualizations"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"
LOG_DIR = OUTPUT_DIR / "logs"
for _d in (DATA_DIR, MODEL_DIR, PLOTS_DIR, VIZ_DIR, SCREENSHOT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
LLM_MODEL = os.getenv("MODEL_NAME", "qwen3-vl-30b-a3b-instruct")
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "not-needed")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "180"))
# Used by the model benchmark: text-only models get no images, reasoning models need a larger budget.
LLM_VISION = os.getenv("LLM_VISION", "1") != "0"
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "700"))
API_PORT = int(os.getenv("ARC_API_PORT", "5000"))


def llm_mode() -> str:
    """auto (use the model when reachable), live, or fallback."""
    return os.getenv("LLM_MODE", "auto").lower()


def get_logger(name: str = "arc") -> logging.Logger:
    root = logging.getLogger("arc")
    if not root.handlers:
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
        for handler in (logging.FileHandler(LOG_DIR / "pipeline_execution.log", encoding="utf-8"),
                        logging.StreamHandler(sys.stderr)):   # stdout is reserved for MCP stdio
            handler.setFormatter(fmt)
            root.addHandler(handler)
    return root if name == "arc" else root.getChild(name)
