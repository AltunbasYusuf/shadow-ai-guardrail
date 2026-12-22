"""
Client Prompt Runner (Component i of the Test Environment).

Simulates employee workstation scripts sending prompts (structured customer rows, free-text prompts
with embedded PII, or benign prompts) to either `approved.ai.test` or `shadow.ai.test` through
the ShadowGuard forward proxy or directly to the upstream AI endpoint.
"""

import json
import time
from typing import Any, Dict

from shadowguard.proxy_server import handle_proxy_completion_sync
from mock_ai_server.server import handle_direct_completion_sync


class ShadowGuardClient:
    """
    Client interface for sending employee prompts via the ShadowGuard Proxy or directly
    to the Mock AI Server (for baseline latency comparison in Scenario S7).
    """

    def __init__(self, client_id: str = "employee-workstation-01"):
        self.client_id = client_id

    def send_via_proxy(
        self,
        endpoint: str,
        prompt: str,
        fpe_mode: str = "FF1",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req_bytes = json.dumps({"prompt": prompt}, ensure_ascii=False).encode("utf-8")
        status_code, resp_bytes = handle_proxy_completion_sync(
            target_host=endpoint,
            client_id=self.client_id,
            fpe_mode=fpe_mode,
            body_bytes=req_bytes,
        )
        data = json.loads(resp_bytes.decode("utf-8"))
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        data["http_status"] = status_code
        data["client_rtt_ms"] = rtt_ms
        return data

    def send_direct(self, endpoint: str, prompt: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req_bytes = json.dumps({"prompt": prompt}, ensure_ascii=False).encode("utf-8")
        resp_bytes = handle_direct_completion_sync(
            host=endpoint,
            body_bytes=req_bytes,
            headers={"x-target-host": endpoint},
        )
        data = json.loads(resp_bytes.decode("utf-8"))
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        data["http_status"] = 200
        data["client_rtt_ms"] = rtt_ms
        return data
