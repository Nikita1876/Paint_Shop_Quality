"""Transformation rules and quality gates, defined once.

Both the PySpark pipeline and the pandas reference implementation import this module.
Nothing here depends on pandas or Spark - it is plain Python - so the two engines
cannot silently drift apart on a mapping or a threshold. That is the whole point:
two implementations agreeing is evidence; one implementation agreeing with itself
is not.
"""
from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------------------
# Reason codes. Identical to the fault classes the generator injects, so recall per
# class can be measured directly.
# --------------------------------------------------------------------------------------
R_DUPLICATE = "DUPLICATE"
R_MISSING_STATION = "MISSING_STATION"
R_RANGE_VIOLATION = "RANGE_VIOLATION"
R_TIMESTAMP_ANOMALY = "TIMESTAMP_ANOMALY"
R_ORPHAN_STATION = "ORPHAN_STATION"
R_UNKNOWN_CATEGORY = "UNKNOWN_CATEGORY"

# Gates are evaluated in this order and the first failure wins, so that every rejected
# record carries exactly one primary reason. Deduplication runs before the gates:
# a re-exported duplicate is a duplicate first, whatever else is wrong with it.
GATE_ORDER = [
    R_MISSING_STATION,
    R_ORPHAN_STATION,
    R_TIMESTAMP_ANOMALY,
    R_RANGE_VIOLATION,
    R_UNKNOWN_CATEGORY,
]

# --------------------------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------------------------
SIZE_MIN_MM = 0.0          # exclusive: a defect of zero size is not a defect
SIZE_MAX_MM = 500.0        # a 500 mm paint defect on a panel is a data error, not a car
SEVERITY_VALID = (1, 2, 3, 4)
PROD_START = "2026-01-05"
PROD_END = "2026-06-30"

# Business key for deduplication. A re-export gets a fresh record_id but repeats these.
DEDUP_KEY = ["vin", "inspection_ts_clean", "station_id_clean", "defect_type_clean", "panel"]

# --------------------------------------------------------------------------------------
# Normalisation maps
# --------------------------------------------------------------------------------------
NULL_TOKENS = {"", "null", "n/a", "na", "none", "-", "nan"}

SHIFT_MAP = {
    "f": "F", "frueh": "F", "früh": "F",
    "s": "S", "spaet": "S", "spät": "S",
    "n": "N", "nacht": "N",
}

# Canonical defect type <- accepted variants. Keys are matched after _fold().
DEFECT_MAP_RAW = {
    "Orangenhaut": ["Orangenhaut", "orangenhaut", "ORANGENHAUT", "Orangen haut", "orange peel"],
    "Einschluss": ["Einschluss", "einschluss", "Einschluß", "inclusion"],
    "Laeufer": ["Laeufer", "Läufer", "laeufer", "LAEUFER", "run/sag"],
    "Krater": ["Krater", "krater", "KRATER", "crater"],
    "Nadelstich": ["Nadelstich", "nadelstich", "Nadel-Stich", "pinhole"],
    "Staubeinschluss": ["Staubeinschluss", "staubeinschluss", "Staub-Einschluss", "dirt inclusion"],
    "Kocher": ["Kocher", "kocher", "solvent pop"],
}

TRUE_TOKENS = {"ja", "yes", "y", "j", "1", "true", "wahr"}

# Mojibake repairs: UTF-8 bytes that were decoded as latin-1 somewhere upstream.
MOJIBAKE = {
    "Ã¼": "ue", "Ã¶": "oe", "Ã¤": "ae",
    "Ã\u009f": "ss", "Ãœ": "Ue", "Ã–": "Oe",
    "Ã„": "Ae",
}

# Umlaut folding, so that "Läufer" and "Laeufer" land on the same key.
UMLAUT = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
          "Ä": "ae", "Ö": "oe", "Ü": "ue"}

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_WS_RE = re.compile(r"\s+")
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")

# Timestamp formats present in the source export.
TS_FORMATS = ["%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M:%S"]


def _fold(s: str) -> str:
    """Aggressive key for fuzzy category matching: umlauts expanded, lowercased,
    everything non-alphanumeric removed. 'Nadel-Stich' and 'nadelstich' both fold
    to 'nadelstich'."""
    if s is None:
        return ""
    out = []
    for ch in s:
        out.append(UMLAUT.get(ch, ch))
    s = "".join(out).lower()
    s = _NONALNUM_RE.sub("", s)
    return s


# Folded lookup built once: folded variant -> canonical name.
DEFECT_LOOKUP = {}
for _canon, _variants in DEFECT_MAP_RAW.items():
    DEFECT_LOOKUP[_fold(_canon)] = _canon
    for _v in _variants:
        DEFECT_LOOKUP[_fold(_v)] = _canon

SHIFT_LOOKUP = {_fold(k): v for k, v in SHIFT_MAP.items()}


# --------------------------------------------------------------------------------------
# Scalar cleaning functions. These are the reference semantics; the Spark implementation
# reproduces them with native expressions and is checked against this module's output.
# --------------------------------------------------------------------------------------
def clean_text(value) -> str:
    """Make free text safe for a retrieval index: repair mojibake, drop control and
    ANSI sequences, normalise unicode, collapse whitespace."""
    if value is None:
        return ""
    s = str(value)
    for bad, good in MOJIBAKE.items():
        s = s.replace(bad, good)
    s = unicodedata.normalize("NFKC", s)       # turns NBSP into a normal space
    s = _ANSI_RE.sub(" ", s)
    s = _CONTROL_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s)
    return s.strip()


def clean_token(value) -> str:
    if value is None:
        return ""
    return _WS_RE.sub(" ", str(value)).strip()


def is_null_token(value) -> bool:
    return clean_token(value).lower() in NULL_TOKENS


def normalise_station(value) -> str:
    s = clean_token(value).upper()
    return "" if s.lower() in NULL_TOKENS else s


def normalise_shift(value):
    return SHIFT_LOOKUP.get(_fold(clean_token(value)))


def normalise_defect(value):
    return DEFECT_LOOKUP.get(_fold(clean_token(value)))


def parse_float(value):
    try:
        return float(clean_token(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def parse_int(value):
    try:
        return int(float(clean_token(value)))
    except (TypeError, ValueError):
        return None


def parse_bool(value):
    return clean_token(value).lower() in TRUE_TOKENS


def parse_timestamp(value):
    """Return 'YYYY-MM-DD HH:MM:SS' or None. Accepts both source formats."""
    import datetime as _dt
    s = clean_token(value)
    for fmt in TS_FORMATS:
        try:
            return _dt.datetime.strptime(s, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    return None


def iso_week(ts_clean):
    """ISO year-week label, e.g. '2026-W12'. Defined here rather than via each engine's
    date-format pattern so pandas and Spark cannot disagree at a year boundary."""
    import datetime as _dt
    if not ts_clean:
        return None
    try:
        d = _dt.date(int(ts_clean[0:4]), int(ts_clean[5:7]), int(ts_clean[8:10]))
    except (ValueError, TypeError):
        return None
    y, w, _ = d.isocalendar()
    return f"{y:04d}-W{w:02d}"


def gate_reason(station_clean, station_known, ts_clean, size, severity):
    """Return the primary reject reason, or None if the record passes every gate.
    Order follows GATE_ORDER so each rejected record has exactly one reason."""
    if not station_clean:
        return R_MISSING_STATION
    if not station_known:
        return R_ORPHAN_STATION
    if ts_clean is None:
        return R_TIMESTAMP_ANOMALY
    day = ts_clean[:10]
    if day < PROD_START or day > PROD_END:
        return R_TIMESTAMP_ANOMALY
    if size is None or size <= SIZE_MIN_MM or size > SIZE_MAX_MM:
        return R_RANGE_VIOLATION
    if severity not in SEVERITY_VALID:
        return R_RANGE_VIOLATION
    return None
