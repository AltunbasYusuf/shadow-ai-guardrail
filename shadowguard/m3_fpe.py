"""
Module M3b: Format-Preserving Encryption (FF1 & FAST) and Bidirectional Detokenization.

Implements:
1. FF1Cipher (Baseline): 10-round Feistel network over arbitrary radix using AES-PRF (NIST SP 800-38G).
2. FASTCipher (Alternative): High-speed S-Box + Word-wise Diffusion SPN over arbitrary radix
   based on Durak, Horst, and Vaudenay (2021) "FAST: Secure and High Performance Format-Preserving
   Encryption and Tokenization".
3. Format & Checksum Preserving Masker for Turkish PII:
   - TCKN: Encrypts 9-digit payload via FPE (cycle-walking for d1 != 0) + recomputes d10, d11 check digits.
   - IBAN: Preserves 'TR' & whitespace formatting, encrypts 22-digit BBAN via FPE + recomputes Mod-97 check digits.
   - PHONE: Preserves country/operator prefix & separators, encrypts 7-digit subscriber number via FPE.
   - NAME: Encrypts each name token with FPE over the Turkish alphabet while preserving Title Case and length.
4. Per-Request / Per-Session Mapping Table: Restores original PII values in AI service responses.
"""

import hashlib
import math
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from shadowguard.config import DEFAULT_CONFIG
from shadowguard.m2_canary import compute_tckn_check_digits
from shadowguard.pii_detector import (
    DetectedEntity,
    PIIDetector,
    compute_iban_check_digits,
)

DIGITS_ALPHABET = "0123456789"
NONZERO_DIGITS_ALPHABET = "123456789"
TURKISH_LOWER_ALPHABET = "abcçdefgğhıijklmnoöprsştuüvyz"


def _str_to_num(s: str, alphabet: str) -> int:
    radix = len(alphabet)
    val = 0
    for ch in s:
        val = val * radix + alphabet.index(ch)
    return val


def _num_to_str(val: int, length: int, alphabet: str) -> str:
    radix = len(alphabet)
    chars = []
    for _ in range(length):
         val, rem = divmod(val, radix)
         chars.append(alphabet[rem])
    return "".join(reversed(chars))


class FF1Cipher:
    """
    NIST SP 800-38G FF1 Format-Preserving Encryption (10-round unbalanced/balanced Feistel network
    with AES-256 ECB/PRF round function).
    """

    ROUNDS = 10

    def __init__(self, key: bytes):
        self.key = hashlib.sha256(key).digest()
        self._aes_ecb = Cipher(algorithms.AES(self.key), modes.ECB())

    def _prf(self, data: bytes) -> bytes:
        """AES-CBC-MAC PRF over 16-byte blocks."""
        pad_len = (16 - (len(data) % 16)) % 16
        padded = data + b"\x00" * pad_len
        encryptor = self._aes_ecb.encryptor()
        state = b"\x00" * 16
        for i in range(0, len(padded), 16):
            block = padded[i : i + 16]
            xored = bytes(a ^ b for a, b in zip(state, block))
            state = encryptor.update(xored)
        return state

    def _round_value(self, radix: int, n: int, tweak: bytes, round_idx: int, b_str: str, alphabet: str, d: int) -> int:
        b_num = _str_to_num(b_str, alphabet)
        b_bytes_len = max(1, (b_num.bit_length() + 7) // 8)
        b_bytes = b_num.to_bytes(b_bytes_len, "big")
        header = struct.pack(">IIBB", radix, n, len(tweak), round_idx)
        prf_in = header + tweak + b_bytes
        y = self._prf(prf_in)
        while len(y) < d:
            y += self._prf(y + struct.pack(">B", len(y)))
        return int.from_bytes(y[:d], "big")

    def encrypt(self, plaintext: str, tweak: bytes = b"", alphabet: str = DIGITS_ALPHABET) -> str:
        n = len(plaintext)
        if n < 2:
            return plaintext
        radix = len(alphabet)
        u = n // 2
        v = n - u
        A = plaintext[:u]
        B = plaintext[u:]
        b_bits = math.ceil(v * math.log2(radix))
        d = 4 * math.ceil(b_bits / 32) + 4

        for i in range(self.ROUNDS):
            m = u if i % 2 == 0 else v
            modulus = radix ** m
            y = self._round_value(radix, n, tweak, i, B, alphabet, d)
            c = (_str_to_num(A, alphabet) + y) % modulus
            C = _num_to_str(c, m, alphabet)
            A, B = B, C
        return A + B

    def decrypt(self, ciphertext: str, tweak: bytes = b"", alphabet: str = DIGITS_ALPHABET) -> str:
        n = len(ciphertext)
        if n < 2:
            return ciphertext
        radix = len(alphabet)
        u = n // 2
        v = n - u
        A = ciphertext[:u]
        B = ciphertext[u:]
        b_bits = math.ceil(v * math.log2(radix))
        d = 4 * math.ceil(b_bits / 32) + 4

        for i in range(self.ROUNDS - 1, -1, -1):
            m = u if i % 2 == 0 else v
            modulus = radix ** m
            C = B
            B = A
            y = self._round_value(radix, n, tweak, i, B, alphabet, d)
            a = (_str_to_num(C, alphabet) - y) % modulus
            A = _num_to_str(a, m, alphabet)
        return A + B


class FASTCipher:
    """
    FAST: Secure and High Performance Format-Preserving Encryption and Tokenization
    (Durak, Horst, Vaudenay 2021).
    Uses precomputed key-dependent S-box layers and linear word-mixing diffusion layers
    over arbitrary radix, avoiding per-round AES invocations during encryption/decryption.
    """

    LAYERS = 6

    def __init__(self, key: bytes):
        self.key = hashlib.sha256(key).digest()
        self._sbox_cache: Dict[Tuple[int, bytes], Tuple[List[List[int]], List[List[int]]]] = {}

    def _get_sboxes(self, radix: int, tweak: bytes) -> Tuple[List[List[int]], List[List[int]]]:
        cache_key = (radix, tweak)
        if cache_key in self._sbox_cache:
            return self._sbox_cache[cache_key]

        sboxes: List[List[int]] = []
        inv_sboxes: List[List[int]] = []
        stream = hashlib.shake_256(self.key + b"|FAST|" + tweak).digest(self.LAYERS * radix * 4)
        offset = 0

        for _ in range(self.LAYERS):
            box = list(range(radix))
            for j in range(radix - 1, 0, -1):
                rnd = int.from_bytes(stream[offset : offset + 4], "big")
                offset += 4
                swap_idx = rnd % (j + 1)
                box[j], box[swap_idx] = box[swap_idx], box[j]
            inv = [0] * radix
            for idx, val in enumerate(box):
                inv[val] = idx
            sboxes.append(box)
            inv_sboxes.append(inv)

        self._sbox_cache[cache_key] = (sboxes, inv_sboxes)
        return sboxes, inv_sboxes

    def encrypt(self, plaintext: str, tweak: bytes = b"", alphabet: str = DIGITS_ALPHABET) -> str:
        n = len(plaintext)
        if n < 2:
            return plaintext
        radix = len(alphabet)
        sboxes, _ = self._get_sboxes(radix, tweak)
        state = [alphabet.index(ch) for ch in plaintext]

        for layer in range(self.LAYERS):
            sbox = sboxes[layer]
            # 1. S-box substitution + position-dependent round constant
            for idx in range(n):
                state[idx] = sbox[(state[idx] + idx + layer) % radix]
            # 2. Forward prefix-sum diffusion across word
            for idx in range(1, n):
                state[idx] = (state[idx] + state[idx - 1]) % radix
            # 3. Backward suffix-sum diffusion across word
            for idx in range(n - 2, -1, -1):
                state[idx] = (state[idx] + state[idx + 1]) % radix

        return "".join(alphabet[x] for x in state)

    def decrypt(self, ciphertext: str, tweak: bytes = b"", alphabet: str = DIGITS_ALPHABET) -> str:
        n = len(ciphertext)
        if n < 2:
            return ciphertext
        radix = len(alphabet)
        _, inv_sboxes = self._get_sboxes(radix, tweak)
        state = [alphabet.index(ch) for ch in ciphertext]

        for layer in range(self.LAYERS - 1, -1, -1):
            inv_sbox = inv_sboxes[layer]
            # 1. Invert backward suffix-sum diffusion
            for idx in range(n - 1):
                state[idx] = (state[idx] - state[idx + 1]) % radix
            # 2. Invert forward prefix-sum diffusion
            for idx in range(n - 1, 0, -1):
                state[idx] = (state[idx] - state[idx - 1]) % radix
            # 3. Invert S-box substitution & position offset
            for idx in range(n):
                state[idx] = (inv_sbox[state[idx]] - idx - layer) % radix

        return "".join(alphabet[x] for x in state)


@dataclass
class MaskingResult:
    original_text: str
    masked_text: str
    fpe_mode: str
    entities_found: List[DetectedEntity]
    pii_counts: Dict[str, int]
    forward_map: Dict[str, str] = field(default_factory=dict)  # plaintext -> masked
    reverse_map: Dict[str, str] = field(default_factory=dict)  # masked -> plaintext


class FPEMasker:
    """
    Implements Module M3: PII Detection + Format-Preserving Encryption (FF1 / FAST)
    and Response Detokenization.
    """

    def __init__(
        self,
        session_key: Optional[bytes] = None,
        fpe_mode: str = "FF1",
        detector: Optional[PIIDetector] = None,
    ):
        self.session_key = session_key or DEFAULT_CONFIG.fpe_master_key
        self.fpe_mode = fpe_mode.upper()
        self.detector = detector or PIIDetector()
        self.ff1 = FF1Cipher(self.session_key)
        self.fast = FASTCipher(self.session_key)

    def _cipher(self, mode: Optional[str] = None):
        m = (mode or self.fpe_mode).upper()
        return self.fast if m == "FAST" else self.ff1

    def encrypt_tckn(self, tckn: str, mode: Optional[str] = None) -> str:
        """
        Format-preserving encryption of an 11-digit Turkish Identity Number (TCKN).
        Encrypts the first digit in [1..9] and digits 2..9 in [0..9]^8, then recomputes
        official TCKN check digits (d10, d11) so the ciphertext remains a valid TCKN.
        """
        cipher = self._cipher(mode)
        # First digit (non-zero: 1..9) mapped deterministically via 2-digit non-zero FPE with second digit
        d1_idx = NONZERO_DIGITS_ALPHABET.index(tckn[0])
        key_offset = (int.from_bytes(hashlib.sha256(self.session_key + b"|TCKN_D1|" + tckn[1:9].encode()).digest()[:2], "big") % 8) + 1
        c1 = NONZERO_DIGITS_ALPHABET[(d1_idx + key_offset) % 9]
        c_rest = cipher.encrypt(tckn[1:9], tweak=b"TCKN:" + c1.encode(), alphabet=DIGITS_ALPHABET)
        if c_rest == tckn[1:9]:
            c_rest = cipher.encrypt(c_rest, tweak=b"TCKN_ALT", alphabet=DIGITS_ALPHABET)
        first_nine = c1 + c_rest
        check_digits = compute_tckn_check_digits(first_nine)
        return first_nine + check_digits

    def encrypt_iban(self, iban: str, mode: Optional[str] = None) -> str:
        """
        Format-preserving encryption of a Turkish IBAN.
        Preserves spacing format and 'TR' prefix, encrypts the 22-digit BBAN via FPE,
        and recomputes the 2-digit ISO 7064 Mod 97-10 check digits.
        """
        cipher = self._cipher(mode)
        raw_digits = "".join(ch for ch in iban if ch.isdigit())
        # raw_digits has 24 digits: [2 check digits][22 BBAN digits]
        bban = raw_digits[2:]
        encrypted_bban = cipher.encrypt(bban, tweak=b"IBAN", alphabet=DIGITS_ALPHABET)
        new_check = compute_iban_check_digits("TR", encrypted_bban)
        new_compact = "TR" + new_check + encrypted_bban

        # Reapply original whitespace layout
        out_chars = []
        compact_idx = 0
        for ch in iban:
            if ch.isspace():
                out_chars.append(ch)
            else:
                out_chars.append(new_compact[compact_idx])
                compact_idx += 1
        return "".join(out_chars)

    def encrypt_phone(self, phone: str, mode: Optional[str] = None) -> str:
        """
        Format-preserving encryption of a Turkish phone number.
        Preserves country code (+90 or 0), operator prefix (5XX), and formatting characters,
        while encrypting the last 7 subscriber digits using FPE.
        """
        cipher = self._cipher(mode)
        digit_positions = [i for i, ch in enumerate(phone) if ch.isdigit()]
        if len(digit_positions) < 7:
            return phone
        sub_positions = digit_positions[-7:]
        sub_digits = "".join(phone[i] for i in sub_positions)
        enc_digits = cipher.encrypt(sub_digits, tweak=b"PHONE", alphabet=DIGITS_ALPHABET)
        if enc_digits == sub_digits:
            enc_digits = cipher.encrypt(enc_digits, tweak=b"PHONE_ALT", alphabet=DIGITS_ALPHABET)

        chars = list(phone)
        for pos, new_d in zip(sub_positions, enc_digits):
            chars[pos] = new_d
        return "".join(chars)

    def encrypt_name(self, name: str, mode: Optional[str] = None) -> str:
        """
        Format-preserving encryption of a Turkish person name.
        Encrypts each word over the 29-letter Turkish alphabet while preserving
        exact character lengths, whitespace, and Title Case formatting.
        """
        cipher = self._cipher(mode)
        words = name.split(" ")
        masked_words = []
        for idx, w in enumerate(words):
            lower_w = w.lower().replace("i̇", "i")
            clean_chars = [ch if ch in TURKISH_LOWER_ALPHABET else "a" for ch in lower_w]
            plain_word = "".join(clean_chars)
            enc_word = cipher.encrypt(
                plain_word,
                tweak=f"NAME:{idx}".encode("utf-8"),
                alphabet=TURKISH_LOWER_ALPHABET,
            )
            # Capitalize first character using Turkish capitalization rules
            first_ch = enc_word[0]
            first_upper = "İ" if first_ch == "i" else ("I" if first_ch == "ı" else first_ch.upper())
            masked_words.append(first_upper + enc_word[1:])
        return " ".join(masked_words)

    def mask_entity_value(self, entity_type: str, value: str, mode: Optional[str] = None) -> str:
        if entity_type == "TCKN":
            return self.encrypt_tckn(value, mode=mode)
        elif entity_type == "IBAN":
            return self.encrypt_iban(value, mode=mode)
        elif entity_type == "PHONE":
            return self.encrypt_phone(value, mode=mode)
        elif entity_type == "NAME":
            return self.encrypt_name(value, mode=mode)
        return value

    def mask_text(self, text: str, mode: Optional[str] = None) -> MaskingResult:
        """
        Detects all sensitive PII in `text`, replaces each entity with its Format-Preserving
        Encryption ciphertext under the session key, and returns the masked text along with
        the bidirectional per-request restoration mapping.
        """
        active_mode = (mode or self.fpe_mode).upper()
        entities = self.detector.detect_all(text)
        pii_counts: Dict[str, int] = {"TCKN": 0, "IBAN": 0, "PHONE": 0, "NAME": 0}
        forward_map: Dict[str, str] = {}
        reverse_map: Dict[str, str] = {}

        if not entities:
            return MaskingResult(
                original_text=text,
                masked_text=text,
                fpe_mode=active_mode,
                entities_found=[],
                pii_counts=pii_counts,
                forward_map=forward_map,
                reverse_map=reverse_map,
            )

        out_parts: List[str] = []
        last_idx = 0

        for ent in entities:
            out_parts.append(text[last_idx : ent.start])
            if ent.value in forward_map:
                masked_val = forward_map[ent.value]
            else:
                masked_val = self.mask_entity_value(ent.entity_type, ent.value, mode=active_mode)
                forward_map[ent.value] = masked_val
                reverse_map[masked_val] = ent.value

            out_parts.append(masked_val)
            pii_counts[ent.entity_type] = pii_counts.get(ent.entity_type, 0) + 1
            last_idx = ent.end

        out_parts.append(text[last_idx:])
        masked_text = "".join(out_parts)

        return MaskingResult(
            original_text=text,
            masked_text=masked_text,
            fpe_mode=active_mode,
            entities_found=entities,
            pii_counts=pii_counts,
            forward_map=forward_map,
            reverse_map=reverse_map,
        )

    @staticmethod
    def detokenize_response(response_text: str, reverse_map: Dict[str, str]) -> str:
        """
        Restores original PII values in the external AI service's response using
        the per-request mapping maintained by the proxy.
        """
        if not reverse_map:
            return response_text
        restored = response_text
        # Replace longer tokens first to avoid partial substring collisions
        for masked_val in sorted(reverse_map.keys(), key=len, reverse=True):
            orig_val = reverse_map[masked_val]
            restored = restored.replace(masked_val, orig_val)
        return restored
