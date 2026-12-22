"""
Module M4: Tamper-Evident HMAC-Chained SQLite Audit Log.

Implements the cryptographic hash chain:
  h_0 = "0" * 64  (Genesis Anchor)
  h_i = HMAC-SHA256(K_log, h_{i-1} || event_i)

Records request metadata and the SHA-256 hash of the outgoing payload without ever storing
plaintext prompt content. Provides `verify_chain()` to detect modification, deletion,
reordering, or insertion at the exact first altered entry.
"""

import datetime
import hashlib
import hmac
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from shadowguard.config import DEFAULT_CONFIG

GENESIS_HASH = "0" * 64


@dataclass
class AuditLogEntry:
    seq_no: int
    timestamp: str
    client_id: str
    endpoint: str
    action: str
    prompt_sha256: str
    pii_counts_json: str
    canary_alert: str
    latency_ms: float
    prev_hmac: str
    entry_hmac: str

    def canonical_event_string(self) -> str:
        """Canonical serialization of event_i used inside HMAC(K_log, h_{i-1} || event_i)."""
        return (
            f"{self.seq_no}|{self.timestamp}|{self.client_id}|{self.endpoint}|"
            f"{self.action}|{self.prompt_sha256}|{self.pii_counts_json}|{self.canary_alert}"
        )


@dataclass
class ChainVerificationResult:
    is_valid: bool
    total_entries: int
    verified_entries: int
    first_invalid_seq: Optional[int] = None
    first_invalid_row_index: Optional[int] = None
    failure_reason: Optional[str] = None


class TamperEvidentAuditLog:
    """Implements M4: SQLite-backed HMAC-Chained Audit Log and Chain Verifier."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        hmac_key: Optional[bytes] = None,
    ):
        self.db_path = Path(db_path or DEFAULT_CONFIG.audit_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.hmac_key = hmac_key or DEFAULT_CONFIG.audit_hmac_key
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA synchronous = OFF")
            self._conn.execute("PRAGMA journal_mode = MEMORY")
        return self._conn

    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    seq_no INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    client_id TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    action TEXT NOT NULL,
                    prompt_sha256 TEXT NOT NULL,
                    pii_counts_json TEXT NOT NULL,
                    canary_alert TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prev_hmac TEXT NOT NULL,
                    entry_hmac TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def reset_log(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM audit_log")
            conn.execute("DELETE FROM sqlite_sequence WHERE name='audit_log'")
            conn.commit()

    def compute_entry_hmac(self, prev_hmac: str, canonical_event: str) -> str:
        msg = f"{prev_hmac}||{canonical_event}".encode("utf-8")
        return hmac.new(self.hmac_key, msg, hashlib.sha256).hexdigest()

    def append_event(
        self,
        client_id: str,
        endpoint: str,
        action: str,
        outgoing_payload: str,
        pii_counts: Optional[Dict[str, int]] = None,
        canary_alert: str = "",
        latency_ms: float = 0.0,
        timestamp: Optional[str] = None,
    ) -> AuditLogEntry:
        """
        Hashes `outgoing_payload` with SHA-256 (never storing plaintext), chains the record
        to the previous entry's HMAC tag, and persists it in SQLite.
        """
        ts = timestamp or datetime.datetime.now(datetime.timezone.utc).isoformat()
        prompt_sha256 = hashlib.sha256(outgoing_payload.encode("utf-8")).hexdigest()
        pii_json = json.dumps(pii_counts or {}, sort_keys=True)

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT seq_no, entry_hmac FROM audit_log ORDER BY row_id DESC LIMIT 1"
            )
            last_row = cur.fetchone()
            if last_row is None:
                seq_no = 1
                prev_hmac = GENESIS_HASH
            else:
                seq_no = int(last_row["seq_no"]) + 1
                prev_hmac = str(last_row["entry_hmac"])

            entry = AuditLogEntry(
                seq_no=seq_no,
                timestamp=ts,
                client_id=client_id,
                endpoint=endpoint,
                action=action,
                prompt_sha256=prompt_sha256,
                pii_counts_json=pii_json,
                canary_alert=canary_alert,
                latency_ms=round(float(latency_ms), 4),
                prev_hmac=prev_hmac,
                entry_hmac="",
            )
            entry.entry_hmac = self.compute_entry_hmac(prev_hmac, entry.canonical_event_string())

            conn.execute(
                """
                INSERT INTO audit_log (
                    seq_no, timestamp, client_id, endpoint, action,
                    prompt_sha256, pii_counts_json, canary_alert,
                    latency_ms, prev_hmac, entry_hmac
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.seq_no,
                    entry.timestamp,
                    entry.client_id,
                    entry.endpoint,
                    entry.action,
                    entry.prompt_sha256,
                    entry.pii_counts_json,
                    entry.canary_alert,
                    entry.latency_ms,
                    entry.prev_hmac,
                    entry.entry_hmac,
                ),
            )
            conn.commit()
            return entry

    def get_all_entries(self) -> List[AuditLogEntry]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY row_id ASC").fetchall()
            return [
                AuditLogEntry(
                    seq_no=r["seq_no"],
                    timestamp=r["timestamp"],
                    client_id=r["client_id"],
                    endpoint=r["endpoint"],
                    action=r["action"],
                    prompt_sha256=r["prompt_sha256"],
                    pii_counts_json=r["pii_counts_json"],
                    canary_alert=r["canary_alert"],
                    latency_ms=r["latency_ms"],
                    prev_hmac=r["prev_hmac"],
                    entry_hmac=r["entry_hmac"],
                )
                for r in rows
            ]

    def verify_chain(self) -> ChainVerificationResult:
        """
        Verifies the entire audit log chain from the genesis hash h_0.
        Immediately detects modification, deletion, or reordering at the first altered entry.
        """
        entries = self.get_all_entries()
        expected_prev_hmac = GENESIS_HASH

        for idx, entry in enumerate(entries):
            expected_seq = idx + 1

            # Check 1: Previous HMAC link integrity (detects deletions, reorderings, and link tampering)
            if not hmac.compare_digest(entry.prev_hmac, expected_prev_hmac):
                return ChainVerificationResult(
                    is_valid=False,
                    total_entries=len(entries),
                    verified_entries=idx,
                    first_invalid_seq=entry.seq_no,
                    first_invalid_row_index=idx + 1,
                    failure_reason=(
                        f"Broken HMAC chain link at position {idx + 1} (seq_no={entry.seq_no}): "
                        f"expected prev_hmac={expected_prev_hmac[:12]}..., found {entry.prev_hmac[:12]}..."
                    ),
                )

            # Check 2: Monotonic sequence number (detects deletion/reordering even if someone tries to relink)
            if entry.seq_no != expected_seq:
                return ChainVerificationResult(
                    is_valid=False,
                    total_entries=len(entries),
                    verified_entries=idx,
                    first_invalid_seq=entry.seq_no,
                    first_invalid_row_index=idx + 1,
                    failure_reason=(
                        f"Sequence discontinuity at position {idx + 1}: "
                        f"expected seq_no={expected_seq}, found seq_no={entry.seq_no}"
                    ),
                )

            # Check 3: Recompute entry HMAC over (h_{i-1} || event_i)
            recomputed_hmac = self.compute_entry_hmac(
                expected_prev_hmac, entry.canonical_event_string()
            )
            if not hmac.compare_digest(entry.entry_hmac, recomputed_hmac):
                return ChainVerificationResult(
                    is_valid=False,
                    total_entries=len(entries),
                    verified_entries=idx,
                    first_invalid_seq=entry.seq_no,
                    first_invalid_row_index=idx + 1,
                    failure_reason=(
                        f"HMAC mismatch at position {idx + 1} (seq_no={entry.seq_no}): "
                        f"expected {recomputed_hmac[:12]}..., found {entry.entry_hmac[:12]}..."
                    ),
                )

            expected_prev_hmac = entry.entry_hmac

        return ChainVerificationResult(
            is_valid=True,
            total_entries=len(entries),
            verified_entries=len(entries),
        )
