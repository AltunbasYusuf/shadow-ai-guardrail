"""
Module M2: Cryptographic Canary / Decoy Generation and Stateless Verification.

Constructs and verifies stateless decoy Turkish Identity Numbers (TCKN):
  TCKN (11 digits) = [Source ID (2 digits)] || [Serial No (2 digits)] || [HMAC Tag (5 digits)] || [Check Digits (2 digits)]

Where:
  - Source ID: 2 digits in [10..99] (first digit non-zero to satisfy TCKN rules)
  - Serial No: 2 digits in [00..99]
  - HMAC Tag:  5 digits = HMAC-SHA256(K_c, Source_ID || ":" || Serial_No) mod 10^5
  - Check Digits (d10, d11): Official Turkish Identity Number checksum digits:
      d10 = ((d1 + d3 + d5 + d7 + d9) * 7 - (d2 + d4 + d6 + d8)) mod 10
      d11 = sum(d1..d10) mod 10

Because verification recomputes the HMAC tag directly from the candidate number using secret key K_c:
  1. No database of decoys is required at the proxy (stateless O(1) check).
  2. An attacker who observes one decoy cannot forge a decoy for another source or serial without K_c.
  3. A random valid TCKN (or forged TCKN with random tag) matches the 5-digit tag with probability 10^-5.
"""

import hmac
import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from shadowguard.config import DEFAULT_CONFIG


TCKN_CANDIDATE_REGEX = re.compile(r"(?<!\d)([1-9]\d{10})(?!\d)")


def compute_tckn_check_digits(first_nine: str) -> str:
    """Computes the 10th and 11th check digits of a Turkish Identity Number (TCKN)."""
    if len(first_nine) != 9 or not first_nine.isdigit() or first_nine[0] == "0":
        raise ValueError(f"Invalid first 9 digits for TCKN: {first_nine!r}")
    digits = [int(c) for c in first_nine]
    odd_sum = digits[0] + digits[2] + digits[4] + digits[6] + digits[8]
    even_sum = digits[1] + digits[3] + digits[5] + digits[7]
    d10 = (odd_sum * 7 - even_sum) % 10
    d11 = (odd_sum + even_sum + d10) % 10
    return f"{d10}{d11}"


def is_valid_tckn(tckn: str) -> bool:
    """Validates an 11-digit Turkish Identity Number according to official checksum rules."""
    if len(tckn) != 11 or not tckn.isdigit() or tckn[0] == "0":
        return False
    expected = compute_tckn_check_digits(tckn[:9])
    return tckn[9:] == expected


@dataclass
class CanaryMatch:
    decoy_value: str
    source_id: str
    source_name: str
    serial_no: str
    hmac_tag: str


@dataclass
class CanaryScanResult:
    has_canary: bool
    matches: List[CanaryMatch] = field(default_factory=list)
    candidates_checked: int = 0


class CanaryDetector:
    """Implements M2: Stateless Cryptographic Canary Generator and Detector."""

    def __init__(
        self,
        secret_key: Optional[bytes] = None,
        protected_sources: Optional[Dict[str, str]] = None,
        require_registered_source: bool = False,
    ):
        self.secret_key = secret_key or DEFAULT_CONFIG.canary_secret_key
        self.protected_sources = protected_sources or dict(DEFAULT_CONFIG.protected_sources)
        self.require_registered_source = require_registered_source

    def compute_5digit_tag(self, source_id: str, serial_no: str) -> str:
        """Computes the 5-digit truncated HMAC-SHA256 tag over (source_id, serial_no)."""
        msg = f"{source_id}:{serial_no}".encode("utf-8")
        digest = hmac.new(self.secret_key, msg, hashlib.sha256).digest()
        val = int.from_bytes(digest[:8], byteorder="big") % 100000
        return f"{val:05d}"

    def generate_decoy_tckn(self, source_id: str, serial_no: int) -> str:
        """
        Generates a valid 11-digit Turkish Identity Number (TCKN) with an embedded
        cryptographic canary tag for `source_id` (2 digits, 10..99) and `serial_no` (0..99).
        """
        src_str = f"{int(source_id):02d}"
        if src_str[0] == "0" or len(src_str) != 2:
            raise ValueError("source_id must be a 2-digit number between 10 and 99.")
        ser_str = f"{int(serial_no):02d}"
        if len(ser_str) != 2:
            raise ValueError("serial_no must be between 0 and 99.")

        tag_str = self.compute_5digit_tag(src_str, ser_str)
        first_nine = f"{src_str}{ser_str}{tag_str}"
        check_digits = compute_tckn_check_digits(first_nine)
        return f"{first_nine}{check_digits}"

    def verify_candidate_tckn(self, tckn: str) -> Optional[CanaryMatch]:
        """
        Statelessly checks whether a valid 11-digit TCKN is a cryptographic decoy.
        Recomputes the 5-digit HMAC tag from the first 4 digits (source_id || serial_no)
        and compares it in constant time against digits 5..9.
        """
        if not is_valid_tckn(tckn):
            return None

        source_id = tckn[0:2]
        serial_no = tckn[2:4]
        candidate_tag = tckn[4:9]

        if self.require_registered_source and source_id not in self.protected_sources:
            return None

        expected_tag = self.compute_5digit_tag(source_id, serial_no)
        if hmac.compare_digest(candidate_tag, expected_tag):
            source_name = self.protected_sources.get(
                source_id, f"Unregistered_Source_{source_id}"
            )
            return CanaryMatch(
                decoy_value=tckn,
                source_id=source_id,
                source_name=source_name,
                serial_no=serial_no,
                hmac_tag=candidate_tag,
            )
        return None

    def scan_text(self, text: str) -> CanaryScanResult:
        """
        Extracts all candidate 11-digit numbers from `text`, validates TCKN checksums,
        and verifies whether any candidate carries a valid cryptographic canary tag.
        """
        matches: List[CanaryMatch] = []
        candidates = TCKN_CANDIDATE_REGEX.findall(text)
        valid_candidates = 0

        for cand in candidates:
            if is_valid_tckn(cand):
                valid_candidates += 1
                match = self.verify_candidate_tckn(cand)
                if match is not None:
                    matches.append(match)

        return CanaryScanResult(
            has_canary=len(matches) > 0,
            matches=matches,
            candidates_checked=valid_candidates,
        )
