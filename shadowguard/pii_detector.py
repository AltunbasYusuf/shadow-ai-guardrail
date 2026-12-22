"""
Module M3a: Sensitive PII Detector for Turkish Customer Data.

Combines:
1. Regular expressions + Official algorithmic checksum validation for:
   - Turkish Identity Number (TCKN - 11 digits with d10 & d11 mod-10 checksums)
   - Turkish IBAN (26 characters starting with TR, validated via ISO 7064 Mod 97-10)
   - Turkish Phone Numbers (+90 5XX ..., 05XX ..., etc.)
2. Named-Entity Recognizer (Lexicon-backed + Contextual Turkish NER) for:
   - Turkish Person Names (Given Name + Surname, supporting Turkish characters and suffixes)
"""

import re
from dataclasses import dataclass
from typing import List, Set, Tuple

from shadowguard.m2_canary import is_valid_tckn

# Comprehensive Turkish First Names & Surnames Lexicon (used by both dataset generator and NER)
TURKISH_FIRST_NAMES: Set[str] = {
    "Ahmet", "Mehmet", "Mustafa", "Ali", "Hüseyin", "Hasan", "İbrahim", "İsmail", "Osman", "Yusuf",
    "Murat", "Ömer", "Ramazan", "Halil", "Süleyman", "Abdullah", "Mahmut", "Salih", "Kemal", "Recep",
    "Fatma", "Ayşe", "Emine", "Hatice", "Zeynep", "Elif", "Meryem", "Şerife", "Zehra", "Sultan",
    "Hanife", "Merve", "Havva", "Zeliha", "Esra", "Fadime", "Özlem", "Hacer", "Yasemin", "Hülya",
    "Emre", "Burak", "Serkan", "Gökhan", "Uğur", "Volkan", "Tolga", "Onur", "Orhan", "Erkan",
    "Kaan", "Barış", "Sinan", "Cem", "Deniz", "Eren", "Furkan", "Arda", "Berk", "Can",
    "Büşra", "Kübra", "Betül", "Seda", "Gamze", "Derya", "Pınar", "Gizem", "Ebru", "Sibel",
    "Cansu", "Dilara", "İrem", "Sinem", "Gülşen", "Aslı", "Bahar", "Selin", "Melis", "Defne",
    "Tuğba", "Sevgi", "Gül", "Aylin", "Nilüfer", "Berna", "Ceren", "Damla", "Ece", "Ezgi",
    "Kerem", "Mert", "Yiğit", "Alper", "Tamer", "Levent", "Cengiz", "Metin", "Yasin", "Enes",
    "Bülent", "Kadir", "İlker", "Oğuz", "Selçuk", "Tarık", "Zafer", "Adem", "Yunus", "Fatih",
}

TURKISH_SURNAMES: Set[str] = {
    "Yılmaz", "Kaya", "Demir", "Çelik", "Şahin", "Yıldız", "Yıldırım", "Öztürk", "Aydın", "Özdemir",
    "Arslan", "Doğan", "Kılıç", "Aslan", "Çetin", "Kara", "Koç", "Kurt", "Özkan", "Şimşek",
    "Polat", "Özcan", "Korkmaz", "Çakır", "Erdoğan", "Yavuz", "Can", "Acar", "Şen", "Aktaş",
    "Güler", "Yalçın", "Güneş", "Bozkurt", "Bulut", "Keskin", "Ünal", "Turan", "Gül", "Özer",
    "Işık", "Kaplan", "Avcı", "Sarı", "Tekin", "Taş", "Köse", "Yüksel", "Ateş", "Aksoy",
    "Coşkun", "Karaca", "Uysal", "Çalışkan", "Duman", "Aydoğan", "Altunbaş", "Mutlu", "Soylu", "Eren",
    "Sönmez", "Çam", "Karataş", "Gündüz", "Cengiz", "Türk", "Dalkıran", "Bayrak", "İnce", "Ergin",
    "Korkut", "Sezer", "Akbulut", "Özgür", "Ertaş", "Demirci", "Bostancı", "Akgün", "Toprak", "Karadağ",
    "Pehlivan", "Uçar", "Dinç", "Zengin", "Yaman", "İlhan", "Ertürk", "Varol", "Bilgin", "Akın",
    "Korkmazer", "Durmaz", "Bilir", "Tunç", "Kalkan", "Uzun", "Albayrak", "Sağlam", "Sarıca", "Kahraman",
}


def compute_iban_check_digits(country_code: str, bban: str) -> str:
    """
    Computes ISO 7064 Mod 97-10 two-digit IBAN check digits for a given country code and 22-digit BBAN.
    """
    rearranged = bban + country_code.upper() + "00"
    numeric_str = "".join(
        str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged
    )
    remainder = int(numeric_str) % 97
    check = 98 - remainder
    return f"{check:02d}"


def is_valid_turkish_iban(iban_raw: str) -> bool:
    """
    Validates a Turkish IBAN (26 alphanumeric chars starting with TR, 24 digits after TR)
    using the ISO 7064 Mod 97-10 standard.
    """
    cleaned = re.sub(r"\s+", "", iban_raw).upper()
    if len(cleaned) != 26 or not cleaned.startswith("TR"):
        return False
    if not cleaned[2:].isdigit():
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric_str = "".join(
        str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged
    )
    return int(numeric_str) % 97 == 1


@dataclass
class DetectedEntity:
    entity_type: str  # "TCKN", "IBAN", "PHONE", "NAME"
    value: str
    start: int
    end: int


class PIIDetector:
    """
    Hybrid PII Detector combining regular expressions + algorithmic checksum validation
    (TCKN & IBAN) with a Turkish Named-Entity Recognizer for person names and phone numbers.
    """

    # Regex patterns
    TCKN_PATTERN = re.compile(r"(?<!\d)([1-9]\d{10})(?!\d)")
    IBAN_PATTERN = re.compile(
        r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b"
    )
    PHONE_PATTERN = re.compile(
        r"(?<!\d)(?:\+90[\s\-]?|0)(?:\(?(?:5\d{2}|2\d{2}|3\d{2}|4\d{2})\)?[\s\-]?)\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)"
    )

    # Capitalized Turkish two-or-three word sequence candidate
    NAME_CANDIDATE_PATTERN = re.compile(
        r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,20}(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,20}){1,2})\b"
    )
    # Explicit contextual cue pattern (e.g. "Name: X Y", "Customer: X Y", "Müşteri: X Y", "Sayın X Y")
    CONTEXT_NAME_PATTERN = re.compile(
        r"(?:Customer|Name|Client|Employee|Holder|Müşteri|Ad\s*Soyad|Sayın)\s*[:\-]?\s*([A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,20}\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,20})\b"
    )

    NON_NAME_WORDS: Set[str] = {
        "Summarize", "Please", "Customer", "List", "Table", "Record", "Account",
        "Identity", "Number", "Phone", "Turkish", "Bank", "Branch", "Total",
        "Balance", "Transfer", "Payment", "Invoice", "Report", "Confidential",
        "Shadow", "Guard", "System", "Proxy", "Server", "Client", "Request",
        "Response", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "January", "February", "March", "April", "June", "July", "August",
        "September", "October", "November", "December", "Izmir", "Istanbul",
        "Ankara", "Dokuz", "Eylul", "University", "Department", "Computer",
    }

    def __init__(self):
        self.first_names_lower = {n.lower() for n in TURKISH_FIRST_NAMES}
        self.surnames_lower = {s.lower() for s in TURKISH_SURNAMES}

    def _is_turkish_person_name(self, candidate: str) -> bool:
        words = candidate.split()
        if len(words) < 2 or len(words) > 3:
            return False
        if any(w in self.NON_NAME_WORDS for w in words):
            return False

        first_match = words[0].lower() in self.first_names_lower
        last_match = words[-1].lower() in self.surnames_lower

        if first_match and last_match:
            return True
        if len(words) == 3 and first_match and (
            words[1].lower() in self.first_names_lower or last_match
        ):
            return True
        return False

    def detect_all(self, text: str) -> List[DetectedEntity]:
        """
        Detects all sensitive PII entities (IBAN, TCKN, PHONE, NAME) in `text`.
        Resolves overlapping spans by prioritizing longer/higher-specificity spans
        (IBAN > TCKN > PHONE > NAME) and returns entities sorted by start position.
        """
        raw_entities: List[DetectedEntity] = []

        # 1. Detect Turkish IBANs (with ISO 7064 Mod 97-10 checksum validation)
        for m in self.IBAN_PATTERN.finditer(text):
            val = m.group(0)
            if is_valid_turkish_iban(val):
                raw_entities.append(DetectedEntity("IBAN", val, m.start(), m.end()))

        # 2. Detect Turkish Identity Numbers (TCKN, with official d10/d11 checksum validation)
        for m in self.TCKN_PATTERN.finditer(text):
            val = m.group(1)
            if is_valid_tckn(val):
                raw_entities.append(DetectedEntity("TCKN", val, m.start(1), m.end(1)))

        # 3. Detect Turkish Phone Numbers
        for m in self.PHONE_PATTERN.finditer(text):
            val = m.group(0)
            raw_entities.append(DetectedEntity("PHONE", val, m.start(), m.end()))

        # 4. Detect Turkish Person Names (Lexicon NER + Contextual cues)
        for m in self.NAME_CANDIDATE_PATTERN.finditer(text):
            val = m.group(1)
            if self._is_turkish_person_name(val):
                raw_entities.append(DetectedEntity("NAME", val, m.start(1), m.end(1)))

        for m in self.CONTEXT_NAME_PATTERN.finditer(text):
            val = m.group(1)
            words = val.split()
            if not any(w in self.NON_NAME_WORDS for w in words):
                raw_entities.append(DetectedEntity("NAME", val, m.start(1), m.end(1)))

        # Deduplicate and resolve overlaps
        priority = {"IBAN": 0, "TCKN": 1, "PHONE": 2, "NAME": 3}
        raw_entities.sort(key=lambda e: (e.start, priority.get(e.entity_type, 9), -(e.end - e.start)))

        filtered: List[DetectedEntity] = []
        occupied: List[Tuple[int, int]] = []

        for ent in raw_entities:
            overlaps = any(not (ent.end <= s or ent.start >= e) for s, e in occupied)
            if not overlaps:
                filtered.append(ent)
                occupied.append((ent.start, ent.end))

        filtered.sort(key=lambda e: e.start)
        return filtered
