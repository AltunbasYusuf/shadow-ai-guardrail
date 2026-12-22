"""
ShadowGuard Standalone Forward Proxy Server (FastAPI/ASGI Gateway).

Provides HTTP forward proxy routing between employee clients and upstream AI endpoints
(`approved.ai.test` and `shadow.ai.test`), executing M1 -> M2 -> M3 -> M4 and restoring
original PII values in the response returned to the client.
"""

import json
import uuid
from typing import Dict, Tuple
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from shadowguard.engine import ShadowGuardEngine
from mock_ai_server.server import record_exposure, generate_mock_ai_completion

proxy_app = FastAPI(title="ShadowGuard Cryptographic Forward Proxy", version="1.0.0")
engine = ShadowGuardEngine()


def handle_proxy_completion_sync(
    target_host: str,
    client_id: str,
    fpe_mode: str,
    body_bytes: bytes,
) -> Tuple[int, bytes]:
    """
    Synchronous HTTP proxy pipeline executing JSON deserialization, ShadowGuard M1->M2->M3->M4,
    upstream Mock AI Server forwarding, response detokenization, and JSON response serialization.
    """
    req_id = str(uuid.uuid4())
    payload = json.loads(body_bytes.decode("utf-8"))
    prompt = str(payload.get("prompt", ""))

    decision = engine.process_request(
        request_id=req_id,
        client_id=client_id,
        endpoint=target_host,
        prompt=prompt,
        fpe_mode=fpe_mode,
    )

    if decision.blocked:
        match = decision.m2_result.matches[0] if (decision.m2_result and decision.m2_result.matches) else None
        resp_bytes = json.dumps(
            {
                "blocked": True,
                "action": decision.action,
                "alert": decision.alert_message,
                "source_id": match.source_id if match else None,
                "source_name": match.source_name if match else None,
                "serial_no": match.serial_no if match else None,
                "decoy_value": match.decoy_value if match else None,
                "proxy_latency_ms": decision.proxy_latency_ms,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        return 403, resp_bytes

    record_exposure(
        host=target_host,
        prompt=decision.outgoing_prompt,
        headers={"x-shadowguard-action": decision.action},
    )
    raw_upstream_completion = generate_mock_ai_completion(target_host, decision.outgoing_prompt)

    client_visible_completion = engine.process_response(
        request_id=req_id,
        response_text=raw_upstream_completion,
        reverse_map=decision.reverse_map,
    )

    resp_bytes = json.dumps(
        {
            "blocked": False,
            "endpoint": target_host,
            "action": decision.action,
            "server_received_prompt": decision.outgoing_prompt,
            "upstream_raw_completion": raw_upstream_completion,
            "client_completion": client_visible_completion,
            "pii_counts": decision.m3_result.pii_counts if decision.m3_result else {},
            "proxy_latency_ms": decision.proxy_latency_ms,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    return 200, resp_bytes


@proxy_app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request):
    target_host = (
        request.headers.get("x-target-host")
        or request.headers.get("host")
        or "shadow.ai.test"
    )
    client_id = request.headers.get("x-client-id", "employee-workstation-01")
    fpe_mode = request.headers.get("x-fpe-mode", engine.config.fpe_mode)
    body_bytes = await request.body()
    status_code, resp_bytes = handle_proxy_completion_sync(
        target_host=target_host,
        client_id=client_id,
        fpe_mode=fpe_mode,
        body_bytes=body_bytes,
    )
    return JSONResponse(status_code=status_code, content=json.loads(resp_bytes.decode("utf-8")))
