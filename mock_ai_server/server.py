"""
Mock AI Server (Component iii of the Test Environment).

Serves requests directed to both:
  - approved.ai.test (Sanctioned Enterprise AI Service)
  - shadow.ai.test   (Unsanctioned Shadow AI Service)

Logs the exact payload received from the proxy/client into `data/mock_server_exposure.jsonl`
to empirically measure PII exposure at the external AI endpoint, and generates an AI completion
response echoing any values present in the prompt so that M3 response detokenization can be verified.
"""

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List
from fastapi import FastAPI, Request

from shadowguard.config import DATA_DIR

EXPOSURE_LOG_PATH = DATA_DIR / "mock_server_exposure.jsonl"

app = FastAPI(title="ShadowGuard Mock AI Server", version="1.0.0")

# In-memory buffer in addition to persistent JSONL file for fast test inspection
RECEIVED_REQUESTS: List[Dict[str, Any]] = []


def record_exposure(host: str, prompt: str, headers: Dict[str, str], flush_to_disk: bool = False) -> Dict[str, Any]:
    entry = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": host,
        "received_prompt": prompt,
        "shadowguard_action": headers.get("x-shadowguard-action", "DIRECT_NO_PROXY"),
    }
    RECEIVED_REQUESTS.append(entry)
    if flush_to_disk:
        EXPOSURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(EXPOSURE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def flush_exposure_logs_to_disk() -> None:
    EXPOSURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EXPOSURE_LOG_PATH, "w", encoding="utf-8") as f:
        for entry in RECEIVED_REQUESTS:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def generate_mock_ai_completion(host: str, prompt: str) -> str:
    """
    Produces a deterministic simulated LLM response that references the exact entities
    it received in `prompt`. When `prompt` contains FPE-masked tokens, the mock LLM
    operates on those FPE tokens and includes them in its summary response, allowing
    ShadowGuard M3 to detokenize them back to the original values for the client.
    """
    return (
        f"[AI Summary from {host}] Processed your prompt successfully. "
        f"Extracted record summary: {prompt}"
    )


def handle_direct_completion_sync(host: str, body_bytes: bytes, headers: Dict[str, str]) -> bytes:
    """Synchronous HTTP handler for direct client-to-server requests."""
    payload = json.loads(body_bytes.decode("utf-8"))
    prompt = str(payload.get("prompt", ""))
    record_exposure(host, prompt, headers)
    completion_text = generate_mock_ai_completion(host, prompt)
    return json.dumps(
        {
            "endpoint": host,
            "received_prompt": prompt,
            "completion": completion_text,
        },
        ensure_ascii=False,
    ).encode("utf-8")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    host = request.headers.get("x-target-host") or request.headers.get("host", "unknown.ai.test")
    body = await request.json()
    prompt = body.get("prompt", "")
    headers_dict = {k.lower(): v for k, v in request.headers.items()}
    record_exposure(host, prompt, headers_dict, flush_to_disk=True)
    completion_text = generate_mock_ai_completion(host, prompt)
    return {
        "endpoint": host,
        "received_prompt": prompt,
        "completion": completion_text,
    }


@app.get("/v1/exposure-logs")
async def get_exposure_logs():
    return {"count": len(RECEIVED_REQUESTS), "logs": RECEIVED_REQUESTS}


@app.post("/v1/reset-logs")
async def reset_exposure_logs():
    RECEIVED_REQUESTS.clear()
    if EXPOSURE_LOG_PATH.exists():
        EXPOSURE_LOG_PATH.unlink()
    return {"status": "cleared"}
