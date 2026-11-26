"""Synthetic paint-shop inspection data with deliberately injected data-quality faults.

The point of this generator is not to produce clean data. It is to produce data whose
faults are *known*, so the pipeline's quality gates can be measured rather than assumed.
Every injected fault is recorded in a ground-truth file that the pipeline never reads;
the test suite uses it to compute per-class recall.

Deterministic: the same seed always produces the same data and the same ground truth.
"""
from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Master data
# --------------------------------------------------------------------------------------

# Station master. The pipeline is given this list; rows referencing anything else are
# orphans and must be caught.
STATIONS = [
    ("PS-INSP-01", "Decklack", "Linie 1"),
    ("PS-INSP-02", "Decklack", "Linie 1"),
    ("PS-INSP-03", "Klarlack", "Linie 1"),
    ("PS-INSP-04", "Klarlack", "Linie 2"),
    ("PS-INSP-05", "Fueller", "Linie 2"),
    ("PS-INSP-06", "Finish", "Linie 2"),
]
VALID_STATION_IDS = [s[0] for s in STATIONS]

# Canonical defect names, with the misspelt/alternate variants that appear in the wild.
# Silver has to fold the variants onto the canonical name.
DEFECT_VARIANTS = {
    "Orangenhaut": ["Orangenhaut", "orangenhaut", "ORANGENHAUT", "Orangen haut", "orange peel"],
    "Einschluss": ["Einschluss", "einschluss", "Einschluß", "Einschluss ", "inclusion"],
    "Laeufer": ["Laeufer", "Läufer", "laeufer", "LAEUFER", "run/sag"],
    "Krater": ["Krater", "krater", "KRATER", "crater"],
    "Nadelstich": ["Nadelstich", "nadelstich", "Nadel-Stich", "pinhole"],
    "Staubeinschluss": ["Staubeinschluss", "staubeinschluss", "Staub-Einschluss", "dirt inclusion"],
    "Kocher": ["Kocher", "kocher", "solvent pop"],
}
CANONICAL_DEFECTS = list(DEFECT_VARIANTS.keys())

PANELS = [
    "Dach", "Motorhaube", "Heckklappe", "Tuer vorne links", "Tuer vorne rechts",
    "Tuer hinten links", "Tuer hinten rechts", "Kotfluegel links", "Kotfluegel rechts",
    "Seitenwand links", "Seitenwand rechts",
]

# Shift codes are entered inconsistently by different systems.
SHIFT_VARIANTS = {"F": ["F", "f", "Frueh", "FRUEH"],
                  "S": ["S", "s", "Spaet", "SPAET"],
                  "N": ["N", "n", "Nacht", "NACHT"]}
CANONICAL_SHIFTS = list(SHIFT_VARIANTS.keys())

NOTE_TEMPLATES = [
    "Fehler bei Sichtpruefung erkannt, Nacharbeit {rw}. Groesse ca. {size} mm auf {panel}.",
    "{defect} an {panel} festgestellt. Duesendruck geprueft, im Sollbereich.",
    "Wiederholt {defect} nach Duesenwechsel an {station}. Beobachtung laeuft.",
    "Operator note: {defect} found on {panel}, size {size} mm, rework {rw}.",
    "{defect} haeuft sich in Schicht {shift}. Filterwechsel empfohlen.",
    "Kleiner {defect} auf {panel}, unterhalb Grenzwert, keine Nacharbeit noetig.",
    "Lackierroboter {station}: {defect} reproduzierbar an gleicher Position.",
    "Nach Reinigung Kabine weiterhin {defect} sichtbar auf {panel}.",
    "{defect} an {panel}, {size} mm, Schicht {shift}, Station {station}. Nacharbeit {rw}.",
    "Pruefer meldet {defect} auf {panel} ({size} mm). Lackdicke im Sollbereich.",
    "Haeufung {defect} auf {panel} seit Chargenwechsel, aktuell {size} mm.",
    "{station}: {defect} auf {panel} mit {size} mm dokumentiert, Schicht {shift}.",
    "Sichtpruefung {panel}: {defect}, {size} mm. Freigabe nach Nacharbeit {rw}.",
    "Abweichung {defect} an {panel} erfasst, {size} mm, Bewertung durch QS offen.",
]

# Fault classes the generator injects. Names are used as reason codes end to end.
FAULT_DUPLICATE = "DUPLICATE"
FAULT_MISSING_STATION = "MISSING_STATION"
FAULT_RANGE_VIOLATION = "RANGE_VIOLATION"
FAULT_TIMESTAMP_ANOMALY = "TIMESTAMP_ANOMALY"
FAULT_TEXT_JUNK = "TEXT_JUNK"
FAULT_CATEGORY_VARIANT = "CATEGORY_VARIANT"
FAULT_ORPHAN_STATION = "ORPHAN_STATION"
FAULT_UNKNOWN_CATEGORY = "UNKNOWN_CATEGORY"

ALL_FAULTS = [
    FAULT_DUPLICATE, FAULT_MISSING_STATION, FAULT_RANGE_VIOLATION,
    FAULT_TIMESTAMP_ANOMALY, FAULT_TEXT_JUNK, FAULT_CATEGORY_VARIANT,
    FAULT_ORPHAN_STATION, FAULT_UNKNOWN_CATEGORY,
]

RAW_COLUMNS = [
    "record_id", "vin", "inspection_ts", "station_id", "line", "shift",
    "defect_type", "defect_size_mm", "panel", "severity", "operator_note", "rework_flag",
]

# ---------------------------------------------------------------------------------
# Injected PROCESS signal (as opposed to data-quality faults).
#
# Uniformly random data makes every station look identical, which makes any dashboard
# built on it meaningless. These are real, documented effects that the gold layer is
# expected to rediscover - the analytics equivalent of the fault ground truth.
# ---------------------------------------------------------------------------------
SIGNAL_STATION_DEFECT = ("PS-INSP-05", "Staubeinschluss", 3.0)   # filter degradation
SIGNAL_BATCH_WINDOW = ("2026-03-10", "2026-03-24", "Linie 2", "Laeufer", 2.5)  # viscosity
SIGNAL_NIGHT_REWORK_UPLIFT = 0.09                                 # night shift, +9 pp

# Production window. Anything outside it is a timestamp anomaly.
PROD_START = "2026-01-05"
PROD_END = "2026-06-30"


@dataclass
class GenConfig:
    n_records: int = 200_000
    seed: int = 20260920
    # Injection rates, as a fraction of base records.
    rate_duplicate: float = 0.020
    rate_missing_station: float = 0.012
    rate_range_violation: float = 0.010
    rate_timestamp_anomaly: float = 0.008
    rate_text_junk: float = 0.025
    rate_orphan_station: float = 0.006
    # Fraction of *all* rows whose defect_type uses a non-canonical spelling.
    rate_category_variant: float = 0.35
    rate_unknown_category: float = 0.004
    defects_per_vehicle: int = 4
    out_dir: str = "data"
    faults: list = field(default_factory=lambda: list(ALL_FAULTS))


def _ts_to_epoch_day(date_str: str) -> int:
    y, m, d = (int(x) for x in date_str.split("-"))
    # days since civil 1970-01-01 (Howard Hinnant's algorithm)
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _epoch_day_to_ts(day: int) -> str:
    z = day + 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    y += m <= 2
    return f"{y:04d}-{m:02d}-{d:02d}"


class Generator:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.start_day = _ts_to_epoch_day(PROD_START)
        self.end_day = _ts_to_epoch_day(PROD_END)
        self.ground_truth: list[tuple[str, str]] = []   # (record_id, fault_class)
        self._seq = 0
        n_vehicles = max(50, cfg.n_records // cfg.defects_per_vehicle)
        self.vin_pool = self._build_vin_pool(n_vehicles)

    # -- helpers ------------------------------------------------------------------
    def _next_id(self) -> str:
        self._seq += 1
        return f"R{self._seq:08d}"

    def _build_vin_pool(self, n_vehicles: int) -> list[str]:
        alphabet = "0123456789ABCDEFGHJKLMNPRSTUVWXYZ"
        return ["WDD" + "".join(self.rng.choice(alphabet) for _ in range(14))
                for _ in range(n_vehicles)]

    def _vin(self) -> str:
        # Vehicles carry several defects each, so defects-per-1000-vehicles is a real
        # ratio rather than a restatement of the row count.
        return self.rng.choice(self.vin_pool)

    def _timestamp(self) -> str:
        day = self.rng.randint(self.start_day, self.end_day)
        hh = self.rng.randint(0, 23)
        mm = self.rng.randint(0, 59)
        ss = self.rng.randint(0, 59)
        date = _epoch_day_to_ts(day)
        # Two formats coexist in the source system; silver must handle both.
        if self.rng.random() < 0.25:
            return f"{date[8:10]}.{date[5:7]}.{date[0:4]} {hh:02d}:{mm:02d}:{ss:02d}"
        return f"{date} {hh:02d}:{mm:02d}:{ss:02d}"

    def _mark(self, record_id: str, fault: str) -> None:
        self.ground_truth.append((record_id, fault))

    def _pick_defect(self, station_id: str, line: str, date: str) -> str:
        weights = [1.0] * len(CANONICAL_DEFECTS)
        st_station, st_defect, st_mult = SIGNAL_STATION_DEFECT
        if station_id == st_station:
            weights[CANONICAL_DEFECTS.index(st_defect)] *= st_mult
        b_start, b_end, b_line, b_defect, b_mult = SIGNAL_BATCH_WINDOW
        if line == b_line and b_start <= date <= b_end:
            weights[CANONICAL_DEFECTS.index(b_defect)] *= b_mult
        return self.rng.choices(CANONICAL_DEFECTS, weights=weights)[0]

    def _base_row(self) -> dict:
        station_id, _stage, line = self.rng.choice(STATIONS)
        canonical_shift = self.rng.choice(CANONICAL_SHIFTS)
        ts = self._timestamp()
        date_iso = ts[6:10] + "-" + ts[3:5] + "-" + ts[0:2] if "." in ts[:10] else ts[:10]
        canonical_defect = self._pick_defect(station_id, line, date_iso)
        panel = self.rng.choice(PANELS)
        size = round(self.rng.lognormvariate(0.5, 0.7), 2)
        size = min(size, 60.0)
        severity = self.rng.choices([1, 2, 3, 4], weights=[45, 32, 18, 5])[0]
        rework = "ja" if severity >= 3 or size > 5 else "nein"
        # Night shift carries a higher rework rate - fatigue and thinner staffing.
        if canonical_shift == "N" and self.rng.random() < SIGNAL_NIGHT_REWORK_UPLIFT:
            rework = "ja"
        rid = self._next_id()

        note = self.rng.choice(NOTE_TEMPLATES).format(
            defect=canonical_defect, panel=panel, size=f"{size:.1f}",
            rw=rework, station=station_id, shift=canonical_shift,
        )

        return {
            "record_id": rid,
            "vin": self._vin(),
            "inspection_ts": ts,
            "station_id": station_id,
            "line": line,
            "shift": self.rng.choice(SHIFT_VARIANTS[canonical_shift]),
            "defect_type": canonical_defect,
            "defect_size_mm": f"{size:.2f}",
            "panel": panel,
            "severity": str(severity),
            "operator_note": note,
            "rework_flag": self.rng.choice(["ja", "nein"]) if rework == "ja" else "nein",
            "_canonical_defect": canonical_defect,
            "_canonical_shift": canonical_shift,
        }

    # -- fault injection ----------------------------------------------------------
    def _inject_category_variant(self, row: dict) -> None:
        """Non-canonical spelling of defect_type. Not an error to reject - silver must
        fold it onto the canonical name. Recall is measured on the *normalisation*."""
        canon = row["_canonical_defect"]
        variant = self.rng.choice(DEFECT_VARIANTS[canon])
        if variant != canon:
            row["defect_type"] = variant
            self._mark(row["record_id"], FAULT_CATEGORY_VARIANT)

    def _inject_missing_station(self, row: dict) -> None:
        row["station_id"] = self.rng.choice(["", "   ", "NULL", "n/a"])
        self._mark(row["record_id"], FAULT_MISSING_STATION)

    def _inject_range_violation(self, row: dict) -> None:
        row["defect_size_mm"] = self.rng.choice(["-3.20", "-0.50", "9999.00", "1500.75"])
        self._mark(row["record_id"], FAULT_RANGE_VIOLATION)

    def _inject_timestamp_anomaly(self, row: dict) -> None:
        if self.rng.random() < 0.5:
            row["inspection_ts"] = f"2031-{self.rng.randint(1,12):02d}-15 08:30:00"   # future
        else:
            row["inspection_ts"] = f"1999-{self.rng.randint(1,12):02d}-10 14:05:00"   # pre-line
        self._mark(row["record_id"], FAULT_TIMESTAMP_ANOMALY)

    def _inject_text_junk(self, row: dict) -> None:
        note = row["operator_note"]
        style = self.rng.randint(0, 3)
        if style == 0:
            note = "  " + note.replace(" ", "   ") + "\t\t "
        elif style == 1:
            note = note + "\x00\x07 \x1b[0m"
        elif style == 2:
            # mojibake: UTF-8 bytes decoded as latin-1, the classic export bug
            note = note.replace("ue", "Ã¼").replace("oe", "Ã¶")
        else:
            note = note.replace(" ", " ")    # non-breaking spaces
        row["operator_note"] = note
        self._mark(row["record_id"], FAULT_TEXT_JUNK)

    def _inject_unknown_category(self, row: dict) -> None:
        """A defect name no mapping knows. Must not be silently dropped or guessed."""
        row["defect_type"] = self.rng.choice(
            ["Sonstiges", "unbekannt", "XXX-neu", "TBD"])
        self._mark(row["record_id"], FAULT_UNKNOWN_CATEGORY)

    def _inject_orphan_station(self, row: dict) -> None:
        row["station_id"] = self.rng.choice(["PS-INSP-99", "PS-XXXX-01", "TEST-STATION"])
        self._mark(row["record_id"], FAULT_ORPHAN_STATION)

    # -- main ---------------------------------------------------------------------
    def generate(self) -> tuple[list[dict], list[tuple[str, str]]]:
        cfg = self.cfg
        rng = self.rng
        rows: list[dict] = []

        n_base = cfg.n_records
        for _ in range(n_base):
            row = self._base_row()

            # Category variants are applied broadly - they are normal, not exceptional.
            if FAULT_CATEGORY_VARIANT in cfg.faults and rng.random() < cfg.rate_category_variant:
                self._inject_category_variant(row)

            # The remaining faults are mutually exclusive per row, so that recall per
            # class is unambiguous.
            r = rng.random()
            acc = 0.0
            applied = False
            for rate, fn, name in (
                (cfg.rate_missing_station, self._inject_missing_station, FAULT_MISSING_STATION),
                (cfg.rate_range_violation, self._inject_range_violation, FAULT_RANGE_VIOLATION),
                (cfg.rate_timestamp_anomaly, self._inject_timestamp_anomaly, FAULT_TIMESTAMP_ANOMALY),
                (cfg.rate_orphan_station, self._inject_orphan_station, FAULT_ORPHAN_STATION),
                (cfg.rate_unknown_category, self._inject_unknown_category, FAULT_UNKNOWN_CATEGORY),
            ):
                if name not in cfg.faults:
                    continue
                acc += rate
                if not applied and r < acc:
                    fn(row)
                    applied = True
            # Text junk is independent of the above - it does not invalidate the record,
            # it just has to be cleaned before the text reaches a retrieval index.
            if FAULT_TEXT_JUNK in cfg.faults and rng.random() < cfg.rate_text_junk:
                self._inject_text_junk(row)

            rows.append(row)

        # Duplicates are appended afterwards so the original stays in the file.
        if FAULT_DUPLICATE in cfg.faults:
            n_dup = int(n_base * cfg.rate_duplicate)
            for _ in range(n_dup):
                src = rng.choice(rows[:n_base])
                dup = dict(src)
                dup["record_id"] = self._next_id()
                # A re-export duplicate: same business key, new surrogate id, and
                # sometimes a slightly different note.
                if rng.random() < 0.3:
                    dup["operator_note"] = src["operator_note"] + " (Nachtrag)"
                rows.append(dup)
                self._mark(dup["record_id"], FAULT_DUPLICATE)

        rng.shuffle(rows)
        return rows, self.ground_truth


def write_dataset(cfg: GenConfig | None = None) -> dict:
    cfg = cfg or GenConfig()
    gen = Generator(cfg)
    rows, truth = gen.generate()

    os.makedirs(cfg.out_dir, exist_ok=True)
    raw_path = os.path.join(cfg.out_dir, "raw_inspections.csv")
    truth_path = os.path.join(cfg.out_dir, "ground_truth_faults.csv")
    station_path = os.path.join(cfg.out_dir, "station_master.csv")

    with open(raw_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RAW_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with open(truth_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["record_id", "fault_class"])
        w.writerows(truth)

    with open(station_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["station_id", "stage", "line"])
        w.writerows(STATIONS)

    counts: dict[str, int] = {}
    for _, f in truth:
        counts[f] = counts.get(f, 0) + 1

    return {
        "rows_written": len(rows),
        "raw_path": raw_path,
        "truth_path": truth_path,
        "station_path": station_path,
        "fault_counts": counts,
    }


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Generate synthetic paint-shop inspection data.")
    ap.add_argument("--n", type=int, default=200_000, help="number of base records")
    ap.add_argument("--seed", type=int, default=20260920)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    info = write_dataset(GenConfig(n_records=a.n, seed=a.seed, out_dir=a.out))
    print(json.dumps(info, indent=2, ensure_ascii=False))
