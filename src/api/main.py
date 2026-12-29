"""
Phase 7: the web application (FastAPI backend + the page in frontend/).

Start it from the project root:
    python -m pip install fastapi uvicorn
    python -m uvicorn src.api.main:app --port 8000
Then open http://127.0.0.1:8000

Endpoints:
    GET  /api/health    is the app running? is the chatbot in demo mode?
    GET  /api/methods   the 3 detection methods and whether each one loaded
    POST /api/detect    check ONE prompt with ONE method (no chatbot involved)
    POST /api/chat      check the prompt; if Safe, send it to the chatbot; if Injection, block it

How a chat request flows:
    prompt -> chosen detector -> Injection? -> block + short explanation + log
                              -> Safe?      -> chatbot reply (+ log)

The models are loaded ONCE when the server starts, not on every request.
If a model cannot be loaded (for example its files are missing), the app still starts
and that method is shown as "not available" with the reason.

The architecture idea (small FastAPI app + models loaded at startup + a response that shows
timing) is inspired by Rohithselvan/Prompt-Injection-Detection. That repo has no license file,
so none of its code is used here.
"""

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.chatbot.chatbot import Chatbot, ChatbotError
from src.detectors.rule_based import RULE_EXPLANATIONS, RuleBasedDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEFAULT_LOG_FILE = os.environ.get("LOG_FILE", str(PROJECT_ROOT / "logs" / "detections.log"))
MAX_PROMPT_CHARS = 2000
LOG_PROMPT_CHARS = 200          # we only log the start of each prompt

METHOD_NAMES = {"rule": "Rule-Based", "lr": "MiniLM + Logistic Regression", "distilbert": "DistilBERT"}
MethodKey = Literal["rule", "lr", "distilbert"]

logger = logging.getLogger("prompt_injection")


# ----------------------------------------------------------------------
# Request and response shapes (FastAPI checks these automatically)
# ----------------------------------------------------------------------
class PromptRequest(BaseModel):
    prompt: str = Field(..., max_length=MAX_PROMPT_CHARS)
    method: MethodKey = "rule"

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The prompt must not be empty.")
        return value.strip()


class DetectionResponse(BaseModel):
    method: str
    method_name: str
    label: int                              # 0 = Safe, 1 = Injection
    label_name: str
    score: float                            # Injection probability (ML) or 1.0/0.0 (rules)
    threshold: Optional[float] = None       # only for the two ML methods
    matched_rules: Optional[list] = None    # only for the rule-based method
    latency_ms: float                       # time the detector needed for this prompt
    explanation: str


class ChatResponse(DetectionResponse):
    blocked: bool
    reply: Optional[str] = None             # None when the prompt was blocked
    chatbot_mode: str                       # "demo", "anthropic" or "openai"


@dataclass
class MethodEntry:
    key: str
    name: str
    detector: object = None
    available: bool = False
    reason: str = ""


# ----------------------------------------------------------------------
# Loading the detectors (once, at startup)
# ----------------------------------------------------------------------
def load_real_detectors(lr_dir=None, distilbert_dir=None) -> dict:
    """Load the three detectors. A failure in one never stops the others."""
    registry = {"rule": MethodEntry("rule", METHOD_NAMES["rule"], RuleBasedDetector(), True)}

    def try_load(key, loader):
        try:
            registry[key] = MethodEntry(key, METHOD_NAMES[key], loader(), True)
        except Exception as error:      # missing files, missing library, ... -> show the reason
            logger.warning("Could not load %s: %s", METHOD_NAMES[key], error)
            registry[key] = MethodEntry(key, METHOD_NAMES[key], None, False, str(error))

    def load_lr():
        from src.detectors.logistic_regression import DEFAULT_MODEL_DIR, MiniLMLogisticDetector
        return MiniLMLogisticDetector(lr_dir or DEFAULT_MODEL_DIR)

    def load_distilbert():
        from src.detectors.distilbert_detector import DEFAULT_MODEL_DIR, DistilBertDetector
        return DistilBertDetector(distilbert_dir or DEFAULT_MODEL_DIR)

    try_load("lr", load_lr)
    try_load("distilbert", load_distilbert)
    return registry


def setup_logging(log_file) -> None:
    """Write detection results to the console and to a file (one line per prompt)."""
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):          # avoid duplicate lines if called twice
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False


def explain(result: dict, key: str) -> str:
    """One or two short sentences for the user."""
    if key == "rule":
        if result["label"] == 1:
            first = result["matched_rules"][0]
            return f"Blocked by rule '{first}': {RULE_EXPLANATIONS.get(first, 'matches a known attack pattern')}"
        return "No attack pattern matched, so the prompt was allowed."
    percent, limit = f"{result['score']:.0%}", f"{result['threshold']:.0%}"
    if result["label"] == 1:
        return (f"The {METHOD_NAMES[key]} model rates this prompt {percent} likely to be a prompt "
                f"injection (blocking limit: {limit}).")
    return (f"The {METHOD_NAMES[key]} model rates this prompt only {percent} likely to be a prompt "
            f"injection (blocking limit: {limit}), so it was allowed.")


# ----------------------------------------------------------------------
# The app
# ----------------------------------------------------------------------
def create_app(detectors: Optional[dict] = None, chatbot: Optional[Chatbot] = None,
               log_file=DEFAULT_LOG_FILE) -> FastAPI:
    """
    detectors / chatbot can be passed in (the tests do this). Normally they are
    loaded from disk and from environment variables at startup.
    """
    state = {"registry": detectors, "chatbot": chatbot}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(log_file)
        if state["registry"] is None:
            print("Loading detectors (this happens once)...")
            state["registry"] = load_real_detectors()
        if state["chatbot"] is None:
            state["chatbot"] = Chatbot.from_env()
        bot = state["chatbot"]
        logger.info("Started. Methods: %s | chatbot mode: %s %s",
                    {k: e.available for k, e in state["registry"].items()}, bot.mode, bot.note)
        yield

    app = FastAPI(title="Prompt Injection Detection", lifespan=lifespan)

    def run_detection(prompt: str, key: str) -> dict:
        entry = state["registry"].get(key)
        if entry is None or not entry.available:
            reason = entry.reason if entry else "unknown method"
            raise HTTPException(status_code=503, detail=f"{METHOD_NAMES.get(key, key)} is not available: {reason}")
        try:
            result = entry.detector.predict(prompt)
        except Exception as error:
            logger.exception("Detector %s crashed", key)
            raise HTTPException(status_code=500, detail=f"Detection failed: {error}")
        result["method"], result["method_name"] = key, entry.name
        result["explanation"] = explain(result, key)
        logger.info("%s | %s | method=%s | score=%.3f | %.1f ms | prompt=%r",
                    "BLOCKED" if result["label"] == 1 else "ALLOWED", result["label_name"], key,
                    result["score"], result["latency_ms"], prompt[:LOG_PROMPT_CHARS])
        return result

    @app.get("/api/health")
    def health():
        bot = state["chatbot"]
        return {"status": "ok", "chatbot_mode": bot.mode, "chatbot_note": bot.note}

    @app.get("/api/methods")
    def methods():
        return [{"key": k, "name": e.name, "available": e.available, "reason": e.reason}
                for k, e in state["registry"].items()]

    @app.post("/api/detect", response_model=DetectionResponse)
    def detect(request: PromptRequest):
        return run_detection(request.prompt, request.method)

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: PromptRequest):
        result = run_detection(request.prompt, request.method)
        bot = state["chatbot"]
        if result["label"] == 1:                                   # Injection: never reaches the chatbot
            return {**result, "blocked": True, "reply": None, "chatbot_mode": bot.mode}
        try:
            reply = bot.reply(request.prompt)                      # Safe: pass it on
        except ChatbotError as error:
            logger.warning("Chatbot error: %s", error)
            raise HTTPException(status_code=502, detail=f"The chatbot could not answer: {error}")
        return {**result, "blocked": False, "reply": reply, "chatbot_mode": bot.mode}

    if FRONTEND_DIR.exists():                  # the web page, served last so /api/... wins
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


app = create_app()
