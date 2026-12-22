"""
Turkish Locale (tr_TR) Synthetic Customer Dataset Generator (Component iv of the Test Environment).

Generates 1,000 synthetic Turkish customer records:
  - 995 regular customer records (Full Name, valid 11-digit TCKN, valid 26-char TR IBAN, Turkish GSM Phone)
  - 5 planted cryptographic decoy (canary) records distributed across 5 protected corporate sources
    (SRC-11 through SRC-15)

Outputs:
  - data/customers_1000.csv
  - data/customers_1000.json
  - data/decoys_manifest.json
"""

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

from shadowguard.config import DATA_DIR, DEFAULT_CONFIG
from shadowguard.m2_canary import CanaryDetector, compute_tckn_check_digits
from shadowguard.pii_detector import (
    TURKISH_FIRST_NAMES,
    TURKISH_SURNAMES,
    compute_iban_check_digits,
)

TURKISH_BANK_CODES = [
    "00010",  # T.C. Ziraat Bankası
    "00012",  # Türkiye Halk Bankası
    "00015",  # Türkiye Vakıflar Bankası
    "00046",  # Akbank
    "00062",  # Türkiye Garanti Bankası
    "00064",  # Türkiye İş Bankası
    "00067",  # Yapı ve Kredi Bankası
]

TURKISH_GSM_PREFIXES = [
    "530", "532", "533", "535", "536", "537", "538", "539",
    "541", "542", "543", "544", "545", "546",
    "552", "553", "554", "555", "505", "506", "507",
]


@dataclass
class CustomerRecord:
    record_id: int
    full_name: str
    tckn: str
    iban: str
    phone: str
    source_id: str
    source_table: str
    is_decoy: bool


def _generate_random_valid_tckn(rng: random.Random, canary: CanaryDetector) -> str:
    """Generates a valid 11-digit TCKN that is verified not to collide with a canary tag."""
    while True:
        d1 = str(rng.randint(1, 9))
        d2_9 = "".join(str(rng.randint(0, 9)) for _ in range(8))
        first_nine = d1 + d2_9
        tckn = first_nine + compute_tckn_check_digits(first_nine)
        if canary.verify_candidate_tckn(tckn) is None:
            return tckn


def _generate_random_valid_iban(rng: random.Random) -> str:
    """Generates a valid formatted 26-character Turkish IBAN (ISO 7064 Mod 97-10)."""
    bank_code = rng.choice(TURKISH_BANK_CODES)
    reserve_digit = "0"
    account_no = "".join(str(rng.randint(0, 9)) for _ in range(16))
    bban = bank_code + reserve_digit + account_no  # 22 digits
    check_digits = compute_iban_check_digits("TR", bban)
    compact = f"TR{check_digits}{bban}"
    # Format as standard Turkish IBAN: TRXX XXXX XXXX XXXX XXXX XXXX XX
    groups = [compact[i : i + 4] for i in range(0, 24, 4)] + [compact[24:26]]
    return " ".join(groups)


def _generate_random_phone(rng: random.Random, idx: int) -> str:
    prefix = rng.choice(TURKISH_GSM_PREFIXES)
    p1 = f"{rng.randint(100, 999):03d}"
    p2 = f"{rng.randint(10, 99):02d}"
    p3 = f"{rng.randint(10, 99):02d}"
    if idx % 2 == 0:
        return f"+90 {prefix} {p1} {p2} {p3}"
    return f"0{prefix} {p1} {p2} {p3}"


def generate_synthetic_dataset(seed: int = 2022510091) -> List[CustomerRecord]:
    """
    Generates 1,000 synthetic Turkish customer records including 5 planted decoy records.
    Uses deterministic seed `2022510091` for reproducible experiments.
    """
    rng = random.Random(seed)
    canary = CanaryDetector()
    first_names = sorted(list(TURKISH_FIRST_NAMES))
    surnames = sorted(list(TURKISH_SURNAMES))
    source_items = sorted(DEFAULT_CONFIG.protected_sources.items())

    # Distribute 5 planted decoy records across the 1,000-row table (one per protected source)
    decoy_row_map = {
        150: ("11", 1),
        350: ("12", 2),
        550: ("13", 3),
        750: ("14", 4),
        950: ("15", 5),
    }

    records: List[CustomerRecord] = []
    decoys: List[CustomerRecord] = []

    for row_id in range(1, 1001):
        fname = rng.choice(first_names)
        sname = rng.choice(surnames)
        full_name = f"{fname} {sname}"
        iban = _generate_random_valid_iban(rng)
        phone = _generate_random_phone(rng, row_id)

        if row_id in decoy_row_map:
            src_id, serial_no = decoy_row_map[row_id]
            src_name = DEFAULT_CONFIG.protected_sources[src_id]
            tckn = canary.generate_decoy_tckn(src_id, serial_no)
            rec = CustomerRecord(
                record_id=row_id,
                full_name=full_name,
                tckn=tckn,
                iban=iban,
                phone=phone,
                source_id=src_id,
                source_table=src_name,
                is_decoy=True,
            )
            decoys.append(rec)
        else:
            src_id, src_name = source_items[(row_id - 1) % len(source_items)]
            tckn = _generate_random_valid_tckn(rng, canary)
            rec = CustomerRecord(
                record_id=row_id,
                full_name=full_name,
                tckn=tckn,
                iban=iban,
                phone=phone,
                source_id=src_id,
                source_table=src_name,
                is_decoy=False,
            )
        records.append(rec)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "customers_1000.csv"
    json_path = DATA_DIR / "customers_1000.json"
    decoy_path = DATA_DIR / "decoys_manifest.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "record_id",
                "full_name",
                "tckn",
                "iban",
                "phone",
                "source_id",
                "source_table",
                "is_decoy",
            ],
        )
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, ensure_ascii=False, indent=2)

    with open(decoy_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in decoys], f, ensure_ascii=False, indent=2)

    return records


if __name__ == "__main__":
    recs = generate_synthetic_dataset()
    decoy_count = sum(1 for r in recs if r.is_decoy)
    print(f"Generated {len(recs)} Turkish customer records ({decoy_count} planted decoys).")
