"""
ShadowGuard mitmproxy Add-on (Component ii of the Test Environment).

Usage with mitmproxy / mitmdump:
    mitmdump -s shadowguard/mitm_addon.py --listen-port 8080
"""

import json
import uuid
from typing import Dict

try:
    from mitmproxy import http
except ImportError:
    http = None  # Allows importing the addon class for inspection even when mitmproxy is not installed

from shadowguard.engine import ShadowGuardEngine


class ShadowGuardMitmAddon:
    """
    mitmproxy add-on that intercepts outgoing HTTP/HTTPS AI requests, applies
    M1 (allowlist + cert check), M2 (cryptographic canary scan), M3 (PII detection + FPE masking),
    and M4 (tamper-evident HMAC audit log), and detokenizes responses on the return path.
    """

    def __init__(self):
        self.engine = ShadowGuardEngine()
        self.flow_maps: Dict[str, Dict[str, str]] = {}

    def request(self, flow: "http.HTTPFlow") -> None:
        host = flow.request.pretty_host
        client_id = flow.request.headers.get("X-Client-ID", "employee-workstation-01")
        fpe_mode = flow.request.headers.get("X-FPE-Mode", self.engine.config.fpe_mode)
        req_id = str(uuid.uuid4())
        flow.metadata["shadowguard_req_id"] = req_id

        body_text = flow.request.get_text(strict=False) or ""
        prompt_text = body_text
        is_json = False
        payload_obj = None

        try:
            payload_obj = json.loads(body_text)
            if isinstance(payload_obj, dict) and "prompt" in payload_obj:
                prompt_text = str(payload_obj["prompt"])
                is_json = True
        except Exception:
            pass

        decision = self.engine.process_request(
            request_id=req_id,
            client_id=client_id,
            endpoint=host,
            prompt=prompt_text,
            fpe_mode=fpe_mode,
        )

        if decision.blocked:
            if http is not None:
                flow.response = http.Response.make(
                    403,
                    json.dumps(
                        {
                            "error": "ShadowGuard Security Block: Protected Data Canary Detected",
                            "action": decision.action,
                            "alert": decision.alert_message,
                            "source_id": decision.m2_result.matches[0].source_id
                            if decision.m2_result and decision.m2_result.matches
                            else None,
                            "source_name": decision.m2_result.matches[0].source_name
                            if decision.m2_result and decision.m2_result.matches
                            else None,
                        }
                    ).encode("utf-8"),
                    {"Content-Type": "application/json", "X-ShadowGuard-Action": decision.action},
                )
            return

        if decision.reverse_map:
            self.flow_maps[req_id] = decision.reverse_map

        if is_json and payload_obj is not None:
            payload_obj["prompt"] = decision.outgoing_prompt
            flow.request.set_text(json.dumps(payload_obj, ensure_ascii=False))
        else:
            flow.request.set_text(decision.outgoing_prompt)

        flow.request.headers["X-ShadowGuard-Action"] = decision.action

    def response(self, flow: "http.HTTPFlow") -> None:
        req_id = flow.metadata.get("shadowguard_req_id")
        if not req_id or req_id not in self.flow_maps:
            return
        rev_map = self.flow_maps.pop(req_id, {})
        resp_text = flow.response.get_text(strict=False) or ""
        restored_text = self.engine.process_response(req_id, resp_text, reverse_map=rev_map)
        flow.response.set_text(restored_text)
        flow.response.headers["X-ShadowGuard-Detokenized"] = "true"


addons = [ShadowGuardMitmAddon()]
