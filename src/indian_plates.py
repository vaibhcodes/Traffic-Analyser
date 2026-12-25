"""Indian Number Plate Validation, Normalization & OCR Confusion Correction.

Supports:
  1. Standard MoRTH / HSRP format:  SS DD L(L|LL) DDDD  (e.g. MH12DE1433, DL01AB1234, UP16C4521)
  2. Delhi 1- or 2-digit district:  DL D(D) L(L|LL) DDDD (e.g. DL3CAB1234, DL1CAB1234, DL01AB1234)
  3. Bharat Series (BH) format:     YY BH DDDD LL       (e.g. 22BH1234AA, 24BH6543AB)
  4. Temporary Registration:        T MMYY SS DDDD L    (e.g. T0524MH1234A)
  5. Diplomatic / Consular / UN:    DD CD DDDD / CC / UN

Rules enforced:
  - Series letters never contain 'I' or 'O'. In a series slot, '0' maps to 'D' (never 'O').
  - Trailing registration number requires 4 digits by default (configurable).
  - Always keeps the raw OCR text alongside the corrected text and edit count.
  - Allows at most `max_edits` (default 2) corrections per plate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# All valid Indian State / Union Territory RTO codes (including legacy OR/UA and TS/TG)
INDIAN_STATE_CODES: frozenset[str] = frozenset(
    {
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
        "RJ", "SK", "TN", "TR", "TS", "TG", "UK", "UA", "UP", "WB",
    }
)

# Digit -> Letter confusables for state code positions
TO_LETTER: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}

# Digit -> Letter confusables for series slots (series letters NEVER contain I or O!)
TO_SERIES_LETTER: dict[str, str] = {
    "0": "D",  # D or Q — never O
    "1": "L",  # L or T — never I
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}

# Forbidden letters in Indian series slots
FORBIDDEN_SERIES_LETTERS: frozenset[str] = frozenset({"I", "O"})

# Alternate secondary letter corrections (for state code matching)
ALT_TO_LETTER: dict[str, tuple[str, ...]] = {
    "0": ("O", "D", "Q"),
    "1": ("I", "L", "T"),
    "2": ("Z",),
    "3": ("B",),
    "4": ("A", "H"),
    "5": ("S",),
    "6": ("G",),
    "7": ("T", "Z"),
    "8": ("B", "R"),
    "9": ("P", "G"),
    "H": ("H", "N", "M"),
    "N": ("N", "M", "H"),
    "M": ("M", "H", "N"),
    "V": ("V", "Y", "W"),
    "W": ("W", "M", "V"),
    "I": ("I", "L"),
    "L": ("L", "I"),
}

# Letter -> Digit confusables (used in digit positions)
TO_DIGIT: dict[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "U": "0",
    "I": "1",
    "L": "1",
    "T": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
    "A": "4",
}

# Official regexes (series slots exclude I and O)
RE_STANDARD_STRICT = re.compile(r"^([A-Z]{2})([0-9]{2})([A-HJ-NP-Z]{1,3})([0-9]{4})$")
RE_STANDARD_RELAXED = re.compile(r"^([A-Z]{2})([0-9]{2})([A-HJ-NP-Z]{1,3})([0-9]{1,4})$")
RE_DELHI_STRICT = re.compile(r"^(DL)([0-9]{1,2})([A-HJ-NP-Z]{1,3})([0-9]{4})$")
RE_DELHI_RELAXED = re.compile(r"^(DL)([0-9]{1,2})([A-HJ-NP-Z]{1,3})([0-9]{1,4})$")
RE_BH = re.compile(r"^([0-9]{2})(BH)([0-9]{4})([A-HJ-NP-Z]{1,2})$")
RE_TEMP = re.compile(r"^T([0-9]{4})([A-Z]{2})([0-9]{4})([A-HJ-NP-Z]{1,2})$")
RE_DIPLO = re.compile(r"^([0-9]{1,3})(CD|CC|UN)([0-9]{1,4})$")

# Common OCR noise prefixes stripped from edges of HSRP plates (e.g. "IND")
IND_PREFIX_RE = re.compile(r"^IND(?=[A-Z0-9]{7,11}$)")


@dataclass(frozen=True)
class PlateValidationResult:
    raw: str
    normalized: str
    formatted: str
    is_valid: bool
    format_type: str  # STANDARD | BHARAT_SERIES | TEMPORARY | DIPLOMATIC | UNKNOWN
    state_code: str | None
    correction_penalty: float  # 0.0 (no edits) .. 0.25 (fuzzy fixes applied)
    edits_made: int


def clean_plate_text(text: str) -> str:
    """Uppercase, strip non-alphanumeric chars, and remove leading 'IND' watermark."""
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
    cleaned = IND_PREFIX_RE.sub("", cleaned)
    return cleaned


def _fix_char_as_letter(ch: str) -> tuple[str, int]:
    if "A" <= ch <= "Z":
        return ch, 0
    if ch in TO_LETTER:
        return TO_LETTER[ch], 1
    return ch, 0


def _fix_char_as_series_letter(ch: str) -> tuple[str, int]:
    if "A" <= ch <= "Z":
        return ch, 0
    if ch in TO_SERIES_LETTER:
        return TO_SERIES_LETTER[ch], 1
    return ch, 0


def _fix_char_as_digit(ch: str) -> tuple[str, int]:
    if "0" <= ch <= "9":
        return ch, 0
    if ch in TO_DIGIT:
        return TO_DIGIT[ch], 1
    return ch, 0


def _match_state_code(prefix: str) -> tuple[str | None, int]:
    """Resolve 2-char prefix to a valid Indian state code with minimal edits."""
    if len(prefix) != 2:
        return None, 99
    if prefix in INDIAN_STATE_CODES:
        return prefix, 0

    c0_direct, e0 = _fix_char_as_letter(prefix[0])
    c1_direct, e1 = _fix_char_as_letter(prefix[1])
    direct = c0_direct + c1_direct
    if direct in INDIAN_STATE_CODES:
        return direct, e0 + e1

    # Search confusable alternates
    opts0 = ALT_TO_LETTER.get(prefix[0], (c0_direct,))
    opts1 = ALT_TO_LETTER.get(prefix[1], (c1_direct,))
    best_code: str | None = None
    best_cost = 99
    for a in opts0:
        for b in opts1:
            cand = a + b
            if cand in INDIAN_STATE_CODES:
                cost = (0 if a == prefix[0] else 1) + (0 if b == prefix[1] else 1)
                if cost < best_cost:
                    best_cost = cost
                    best_code = cand
    if best_code is not None and best_cost <= 2:
        return best_code, best_cost

    return None, 99


def _try_bh_series(raw_text: str, cleaned: str, max_edits: int) -> PlateValidationResult | None:
    if len(cleaned) not in (9, 10):
        return None
    chars = list(cleaned)
    edits = 0

    for i in (0, 1):
        chars[i], e = _fix_char_as_digit(chars[i])
        edits += e
    b_ch, e_b = _fix_char_as_letter(chars[2])
    h_ch, e_h = _fix_char_as_letter(chars[3])
    if b_ch != "B" or h_ch != "H":
        return None
    chars[2], chars[3] = "B", "H"
    edits += e_b + e_h
    for i in (4, 5, 6, 7):
        chars[i], e = _fix_char_as_digit(chars[i])
        edits += e
    for i in range(8, len(chars)):
        chars[i], e = _fix_char_as_series_letter(chars[i])
        edits += e

    cand = "".join(chars)
    m = RE_BH.match(cand)
    if not m:
        return None
    year_int = int(m.group(1))
    if not (21 <= year_int <= 35):
        return None

    penalty = min(0.25, edits * 0.04)
    is_valid = edits <= max_edits
    return PlateValidationResult(
        raw=raw_text,
        normalized=cand if is_valid else cleaned,
        formatted=f"{m.group(1)} BH {m.group(3)} {m.group(4)}" if is_valid else cleaned,
        is_valid=is_valid,
        format_type="BHARAT_SERIES" if is_valid else "UNKNOWN",
        state_code="BH" if is_valid else None,
        correction_penalty=penalty,
        edits_made=edits,
    )


def _try_standard_plate(
    raw_text: str,
    cleaned: str,
    *,
    require_four_digits: bool = True,
    max_edits: int = 2,
) -> PlateValidationResult | None:
    if not (7 <= len(cleaned) <= 11):
        return None

    state_code, st_edits = _match_state_code(cleaned[:2])
    if state_code is None:
        return None

    district_lengths = (2, 1) if state_code == "DL" else (2,)
    min_digits = 4 if require_four_digits else 1

    best: PlateValidationResult | None = None
    best_score = -1e9
    best_over_limit: PlateValidationResult | None = None

    for dist_len in district_lengths:
        for series_len in (2, 1, 3):
            digits_len = len(cleaned) - 2 - dist_len - series_len
            if not (min_digits <= digits_len <= 4):
                continue

            edits = st_edits
            rto_end = 2 + dist_len
            series_end = rto_end + series_len

            rto_chars = []
            for ch in cleaned[2:rto_end]:
                fc, e = _fix_char_as_digit(ch)
                rto_chars.append(fc)
                edits += e
            rto = "".join(rto_chars)
            if not rto.isdigit():
                continue

            series_chars = []
            for ch in cleaned[rto_end:series_end]:
                fc, e = _fix_char_as_series_letter(ch)
                series_chars.append(fc)
                edits += e
            series = "".join(series_chars)
            if not series.isalpha() or any(ch in FORBIDDEN_SERIES_LETTERS for ch in series):
                continue

            num_chars = []
            for ch in cleaned[series_end:]:
                fc, e = _fix_char_as_digit(ch)
                num_chars.append(fc)
                edits += e
            num = "".join(num_chars)
            if not num.isdigit():
                continue

            cand = f"{state_code}{rto}{series}{num}"
            pat = (
                (RE_DELHI_STRICT if require_four_digits else RE_DELHI_RELAXED)
                if state_code == "DL"
                else (RE_STANDARD_STRICT if require_four_digits else RE_STANDARD_RELAXED)
            )
            if not pat.match(cand):
                continue

            penalty = min(0.28, edits * 0.04)
            if edits > max_edits:
                if best_over_limit is None or edits < best_over_limit.edits_made:
                    best_over_limit = PlateValidationResult(
                        raw=raw_text,
                        normalized=cleaned,
                        formatted=cleaned,
                        is_valid=False,
                        format_type="UNKNOWN",
                        state_code=None,
                        correction_penalty=penalty,
                        edits_made=edits,
                    )
                continue

            score = 1.0 - edits * 0.15
            if digits_len == 4:
                score += 0.25
            if series_len == 2:
                score += 0.08
            if st_edits == 0:
                score += 0.15

            if score > best_score:
                best_score = score
                best = PlateValidationResult(
                    raw=raw_text,
                    normalized=cand,
                    formatted=f"{state_code} {rto} {series} {num}",
                    is_valid=True,
                    format_type="STANDARD",
                    state_code=state_code,
                    correction_penalty=penalty,
                    edits_made=edits,
                )

    return best if best is not None else best_over_limit


def _try_temporary_plate(raw_text: str, cleaned: str) -> PlateValidationResult | None:
    if len(cleaned) not in (12, 13):
        return None
    m = RE_TEMP.match(cleaned)
    if not m or m.group(2) not in INDIAN_STATE_CODES:
        return None
    return PlateValidationResult(
        raw=raw_text,
        normalized=cleaned,
        formatted=f"T {m.group(1)} {m.group(2)} {m.group(3)} {m.group(4)}",
        is_valid=True,
        format_type="TEMPORARY",
        state_code=m.group(2),
        correction_penalty=0.0,
        edits_made=0,
    )


def _try_diplomatic_plate(raw_text: str, cleaned: str) -> PlateValidationResult | None:
    m = RE_DIPLO.match(cleaned)
    if not m:
        return None
    return PlateValidationResult(
        raw=raw_text,
        normalized=cleaned,
        formatted=f"{m.group(1)} {m.group(2)} {m.group(3)}",
        is_valid=True,
        format_type="DIPLOMATIC",
        state_code=None,
        correction_penalty=0.0,
        edits_made=0,
    )


def validate_and_correct_indian_plate(
    raw_text: str,
    *,
    require_four_digits: bool = True,
    max_edits: int = 2,
) -> PlateValidationResult:
    """Clean, validate, and apply position-aware OCR error correction for Indian plates."""
    cleaned = clean_plate_text(raw_text)
    if not cleaned:
        return PlateValidationResult(
            raw=raw_text,
            normalized="",
            formatted="",
            is_valid=False,
            format_type="UNKNOWN",
            state_code=None,
            correction_penalty=0.0,
            edits_made=0,
        )

    # Exact fast-path checks (zero edits)
    if m := RE_DELHI_STRICT.match(cleaned):
        return PlateValidationResult(
            raw=raw_text,
            normalized=cleaned,
            formatted=f"{m.group(1)} {m.group(2)} {m.group(3)} {m.group(4)}",
            is_valid=True,
            format_type="STANDARD",
            state_code="DL",
            correction_penalty=0.0,
            edits_made=0,
        )

    if m := RE_STANDARD_STRICT.match(cleaned):
        st = m.group(1)
        if st in INDIAN_STATE_CODES:
            return PlateValidationResult(
                raw=raw_text,
                normalized=cleaned,
                formatted=f"{st} {m.group(2)} {m.group(3)} {m.group(4)}",
                is_valid=True,
                format_type="STANDARD",
                state_code=st,
                correction_penalty=0.0,
                edits_made=0,
            )

    if bh := _try_bh_series(raw_text, cleaned, max_edits=max_edits):
        return bh

    if tmp := _try_temporary_plate(raw_text, cleaned):
        return tmp

    if dip := _try_diplomatic_plate(raw_text, cleaned):
        return dip

    if std := _try_standard_plate(
        raw_text,
        cleaned,
        require_four_digits=require_four_digits,
        max_edits=max_edits,
    ):
        return std

    return PlateValidationResult(
        raw=raw_text,
        normalized=cleaned,
        formatted=cleaned,
        is_valid=False,
        format_type="UNKNOWN",
        state_code=None,
        correction_penalty=0.0,
        edits_made=0,
    )


def format_indian_plate(
    plate: str,
    *,
    require_four_digits: bool = True,
    max_edits: int = 2,
) -> str:
    """Return human-readable spaced Indian plate string (e.g. 'MH 12 DE 1433')."""
    res = validate_and_correct_indian_plate(
        plate,
        require_four_digits=require_four_digits,
        max_edits=max_edits,
    )
    return res.formatted or clean_plate_text(plate)
