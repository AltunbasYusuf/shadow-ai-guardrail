"""
ShadowGuard Unified Cryptographic Proxy Engine (Orchestrating Modules M1 -> M2 -> M3 -> M4).
"""

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

from shadowguard.config import ShadowGuardConfig, DEFAULT_CONFIG
from shadowguard.m1_allowlist import EndpointAllowlistVerifier, EndpointAuthResult
from shadowguard.m2_canary import CanaryDetector, CanaryScanResult
from shadowguard.m3_fpe import FPEMasker, MaskingResult
from shadowguard.m4_audit import TamperEvidentAuditLog, AuditLogEntry


@dataclass
class ProxyDecision:
    request_id: str
    client_id: str
    endpoint: str
    blocked: bool
    status_code: int
    action: str
    original_prompt: str
    outgoing_prompt: str
    m1_result: EndpointAuthResult
    m2_result: Optional[CanaryScanResult] = None
    m3_result: Optional[MaskingResult] = None
    m4_entry: Optional[AuditLogEntry] = None
    alert_message: Optional[str] = None
    reverse_map: Dict[str, str] = field(default_factory=dict)
    proxy_latency_ms: float = 0.0


class ShadowGuardEngine:
    """
    Implements the complete ShadowGuard request/response pipeline depicted in Fig. 1 of the report:
      Request -> M1 (Allowlist + Cert)
        |-- [Approved]   -> Forward unchanged -> M4 Audit Log
        |-- [Unapproved] -> M2 (Canary HMAC Check)
              |-- [Canary Match] -> Block (403) + Alert (Source ID) -> M4 Audit Log
              |-- [No Canary]    -> M3 (PII Detection + FPE Masking) -> Forward masked;
                                    Detokenize response -> M4 Audit Log
    """

    def __init__(self, config: Optional[ShadowGuardConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.m1 = EndpointAllowlistVerifier(
            approved_endpoints=self.config.approved_endpoints,
            ca_cert_path=self.config.ca_cert_path,
        )
        self.m2 = CanaryDetector(
            secret_key=self.config.canary_secret_key,
            protected_sources=self.config.protected_sources,
            require_registered_source=False,
        )
        self.m3 = FPEMasker(
            session_key=self.config.fpe_master_key,
            fpe_mode=self.config.fpe_mode,
        )
        self.m4 = TamperEvidentAuditLog(
            db_path=self.config.audit_db_path,
            hmac_key=self.config.audit_hmac_key,
        )
        self._active_sessions: Dict[str, Dict[str, str]] = {}

    def process_request(
        self,
        request_id: str,
        client_id: str,
        endpoint: str,
        prompt: str,
        cert_pem: Optional[bytes] = None,
        fpe_mode: Optional[str] = None,
    ) -> ProxyDecision:
        t0 = time.perf_counter()

        # Step 1: M1 Endpoint Allowlist + X.509 Certificate Verification
        m1_res = self.m1.verify_endpoint(endpoint, cert_pem=cert_pem)

        if m1_res.is_approved:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            m4_entry = self.m4.append_event(
                client_id=client_id,
                endpoint=endpoint,
                action="FORWARDED_APPROVED",
                outgoing_payload=prompt,
                pii_counts={},
                canary_alert="",
                latency_ms=latency_ms,
            )
            return ProxyDecision(
                request_id=request_id,
                client_id=client_id,
                endpoint=endpoint,
                blocked=False,
                status_code=200,
                action="FORWARDED_APPROVED",
                original_prompt=prompt,
                outgoing_prompt=prompt,
                m1_result=m1_res,
                m4_entry=m4_entry,
                proxy_latency_ms=latency_ms,
            )

        # Step 2: Unapproved Endpoint -> M2 Cryptographic Canary Check
        m2_res = self.m2.scan_text(prompt)
        if m2_res.has_canary:
            first_match = m2_res.matches[0]
            alert_str = (
                f"CANARY_LEAK_DETECTED: Source_ID={first_match.source_id} "
                f"({first_match.source_name}), Serial={first_match.serial_no}, "
                f"Decoy_TCKN={first_match.decoy_value}"
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            m4_entry = self.m4.append_event(
                client_id=client_id,
                endpoint=endpoint,
                action="BLOCKED_CANARY",
                outgoing_payload="BLOCKED",
                pii_counts={"DECOY_TCKN": len(m2_res.matches)},
                canary_alert=f"SRC-{first_match.source_id}:{first_match.source_name}",
                latency_ms=latency_ms,
            )
            return ProxyDecision(
                request_id=request_id,
                client_id=client_id,
                endpoint=endpoint,
                blocked=True,
                status_code=403,
                action="BLOCKED_CANARY",
                original_prompt=prompt,
                outgoing_prompt="",
                m1_result=m1_res,
                m2_result=m2_res,
                m4_entry=m4_entry,
                alert_message=alert_str,
                proxy_latency_ms=latency_ms,
            )

        # Step 3: No Canary -> M3 PII Detection & Format-Preserving Encryption
        m3_res = self.m3.mask_text(prompt, mode=fpe_mode)
        total_pii = sum(m3_res.pii_counts.values())
        action_label = "MASKED_UNAPPROVED" if total_pii > 0 else "FORWARDED_UNAPPROVED_CLEAN"

        if m3_res.reverse_map:
            self._active_sessions[request_id] = m3_res.reverse_map

        latency_ms = (time.perf_counter() - t0) * 1000.0
        m4_entry = self.m4.append_event(
            client_id=client_id,
            endpoint=endpoint,
            action=action_label,
            outgoing_payload=m3_res.masked_text,
            pii_counts=m3_res.pii_counts,
            canary_alert="",
            latency_ms=latency_ms,
        )

        return ProxyDecision(
            request_id=request_id,
            client_id=client_id,
            endpoint=endpoint,
            blocked=False,
            status_code=200,
            action=action_label,
            original_prompt=prompt,
            outgoing_prompt=m3_res.masked_text,
            m1_result=m1_res,
            m2_result=m2_res,
            m3_result=m3_res,
            m4_entry=m4_entry,
            reverse_map=m3_res.reverse_map,
            proxy_latency_ms=latency_ms,
        )

    def process_response(self, request_id: str, response_text: str, reverse_map: Optional[Dict[str, str]] = None) -> str:
        """Restores original PII values in the response returned to the client."""
        rev = reverse_map if reverse_map is not None else self._active_sessions.pop(request_id, {})
        if not rev:
            return response_text
        return self.m3.detokenize_response(response_text, rev)
