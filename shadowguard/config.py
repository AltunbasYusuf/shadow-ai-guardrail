"""
Configuration and Cryptographic Key Management for ShadowGuard.
"""

import os
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Set

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CERTS_DIR = BASE_DIR / "certs"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

for d in (DATA_DIR, CERTS_DIR, RESULTS_DIR, GRAPHS_DIR):
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class ShadowGuardConfig:
    """Central configuration for ShadowGuard modules M1-M4."""

    # M1: Approved AI endpoints allowlist
    approved_endpoints: Set[str] = field(
        default_factory=lambda: {
            "approved.ai.test",
            "enterprise-llm.corp.internal",
        }
    )

    # M1: Path to Corporate Trusted Root CA certificate
    ca_cert_path: Path = CERTS_DIR / "corp_root_ca.pem"

    # M2: Secret key K_c for Cryptographic Canary / Decoy HMAC tag generation & verification
    canary_secret_key: bytes = field(
        default_factory=lambda: hashlib.sha256(
            os.environ.get("SHADOWGUARD_KC", "ShadowGuard-Canary-Master-Secret-Key-2026-Kc").encode("utf-8")
        ).digest()
    )

    # M2: Mapping of 2-digit Source Identifiers (11..99) to Protected Data Sources
    protected_sources: Dict[str, str] = field(
        default_factory=lambda: {
            "11": "HR_Payroll_Records_DB",
            "12": "VIP_Customer_Portfolio_Table",
            "13": "Mergers_And_Acquisitions_Doc",
            "14": "Core_Banking_IBAN_Ledger",
            "15": "Executive_Board_Directory",
        }
    )

    # M3: Master secret key for deriving per-session / per-request FPE keys
    fpe_master_key: bytes = field(
        default_factory=lambda: hashlib.sha256(
            os.environ.get("SHADOWGUARD_KFPE", "ShadowGuard-FPE-Master-Secret-Key-2026-Kfpe").encode("utf-8")
        ).digest()
    )

    # M3: Default FPE algorithm ("FF1" as baseline, "FAST" as high-speed alternative)
    fpe_mode: str = "FF1"

    # M4: Secret key K_log for Tamper-Evident HMAC-Chained Audit Log
    audit_hmac_key: bytes = field(
        default_factory=lambda: hashlib.sha256(
            os.environ.get("SHADOWGUARD_KLOG", "ShadowGuard-Audit-Chain-Secret-Key-2026-Klog").encode("utf-8")
        ).digest()
    )

    # M4: SQLite database path for the audit log
    audit_db_path: Path = DATA_DIR / "audit_log.db"


DEFAULT_CONFIG = ShadowGuardConfig()
