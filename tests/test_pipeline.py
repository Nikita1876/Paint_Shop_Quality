"""Tests that measure the quality gates rather than assume them.

Written as unittest.TestCase classes so they run under both `python -m unittest` and
`pytest` - CI uses pytest, but the suite has no hard dependency on it.

The central test is test_quality_gate_recall: the generator knows exactly which records
it broke, the pipeline never sees that ground truth, and the test checks that every
broken record was caught and attributed to the right reason.
"""
from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "reference"))

import pandas as pd  # noqa: E402

from paintqa import rules  # noqa: E402
from paintqa.generate_data import GenConfig, write_dataset  # noqa: E402
import pandas_pipeline as ref  # noqa: E402

N_TEST = 8000
SEED = 4242

# Fault classes that must cause a record to be rejected, mapped to the reason code
# the pipeline should attribute. CATEGORY_VARIANT and TEXT_JUNK are deliberately not
# here - those must be *repaired*, not rejected.
REJECTABLE = {
    "DUPLICATE": rules.R_DUPLICATE,
    "MISSING_STATION": rules.R_MISSING_STATION,
    "ORPHAN_STATION": rules.R_ORPHAN_STATION,
    "RANGE_VIOLATION": rules.R_RANGE_VIOLATION,
    "TIMESTAMP_ANOMALY": rules.R_TIMESTAMP_ANOMALY,
    "UNKNOWN_CATEGORY": rules.R_UNKNOWN_CATEGORY,
}

_CTRL = set(chr(c) for c in list(range(0, 9)) + [11, 12] + list(range(14, 32)) + [127])


class PipelineFixture(unittest.TestCase):
    """Generates one dataset and runs the reference pipeline once for the whole class."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="paintqa_")
        write_dataset(GenConfig(n_records=N_TEST, seed=SEED, out_dir=cls.tmp))

        truth = {}
        with open(os.path.join(cls.tmp, "ground_truth_faults.csv"), encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                truth.setdefault(row["record_id"], set()).add(row["fault_class"])
        cls.truth = truth

        stations = pd.read_csv(os.path.join(cls.tmp, "station_master.csv"), dtype=str)
        bronze = ref.bronze(os.path.join(cls.tmp, "raw_inspections.csv"))
        cls.bronze = bronze
        cls.clean, cls.rejects = ref.silver(bronze, stations)
        cls.gold = ref.gold_kpi(cls.clean, stations)
        cls.chunks, cls.chunk_stats = ref.gold_llm_chunks(cls.clean)

        cls.reject_reason = dict(zip(cls.rejects["record_id"],
                                     cls.rejects["_reject_reason"]))
        cls.clean_ids = set(cls.clean["record_id"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


class TestQualityGates(PipelineFixture):

    def test_quality_gate_recall(self):
        """Every injected fault of a rejectable class must be caught, with the right
        primary reason. Recall below 1.0 for any class fails the build."""
        caught = {k: 0 for k in REJECTABLE}
        total = {k: 0 for k in REJECTABLE}
        misattributed = []

        for rid, faults in self.truth.items():
            for fault in faults:
                if fault not in REJECTABLE:
                    continue
                total[fault] += 1
                reason = self.reject_reason.get(rid)
                if reason is None:
                    continue                       # reached gold - a miss
                caught[fault] += 1
                if reason != REJECTABLE[fault]:
                    misattributed.append((rid, fault, reason))

        for fault in REJECTABLE:
            if total[fault] == 0:
                continue
            recall = caught[fault] / total[fault]
            self.assertEqual(
                recall, 1.0,
                f"{fault}: recall {recall:.4f} ({caught[fault]}/{total[fault]}) - "
                f"{total[fault] - caught[fault]} bad records reached the gold layer")

        self.assertEqual(misattributed, [],
                         f"{len(misattributed)} records rejected for the wrong reason")

    def test_no_false_positives(self):
        """Nothing should be rejected that was not deliberately broken."""
        rejectable_ids = {rid for rid, faults in self.truth.items()
                          if faults & set(REJECTABLE)}
        wrongly_rejected = set(self.reject_reason) - rejectable_ids
        self.assertEqual(
            wrongly_rejected, set(),
            f"{len(wrongly_rejected)} good records rejected, e.g. "
            f"{sorted(wrongly_rejected)[:5]}")

    def test_every_reject_has_exactly_one_reason(self):
        self.assertTrue(self.rejects["_reject_reason"].notna().all())
        self.assertEqual(len(self.rejects), len(set(self.rejects["record_id"])))

    def test_clean_and_rejects_partition_bronze(self):
        self.assertEqual(len(self.clean) + len(self.rejects), len(self.bronze))
        self.assertEqual(self.clean_ids & set(self.reject_reason), set())


class TestRepairs(PipelineFixture):
    """Faults that must be fixed rather than rejected."""

    def test_category_variants_are_normalised_not_rejected(self):
        variant_ids = {rid for rid, f in self.truth.items() if "CATEGORY_VARIANT" in f}
        # A variant row may also carry a rejectable fault; only judge the rest.
        rejectable_ids = {rid for rid, f in self.truth.items() if f & set(REJECTABLE)}
        judge = variant_ids - rejectable_ids
        rejected = judge & set(self.reject_reason)
        self.assertEqual(rejected, set(),
                         f"{len(rejected)} spelling variants were rejected instead of "
                         f"being folded onto the canonical name")

        canonical = set(rules.DEFECT_MAP_RAW)
        got = set(self.gold["fact_defect"]["defect_type"].unique())
        self.assertTrue(got <= canonical, f"non-canonical types reached gold: {got - canonical}")

    def test_text_junk_is_cleaned(self):
        junk_ids = {rid for rid, f in self.truth.items() if "TEXT_JUNK" in f}
        rows = self.clean[self.clean["record_id"].isin(junk_ids)]
        self.assertGreater(len(rows), 0, "no junk-text rows survived to be checked")
        for note in rows["operator_note_clean"]:
            self.assertFalse(_CTRL & set(note), "control characters survived cleaning")
            self.assertNotIn(" ", note, "non-breaking space survived cleaning")
            self.assertNotIn("Ã¼", note, "mojibake survived cleaning")
            self.assertEqual(note, note.strip())
            self.assertNotIn("  ", note, "collapsed whitespace expected")

    def test_shift_codes_normalised(self):
        self.assertTrue(set(self.gold["fact_defect"]["shift_code"].unique()) <= {"F", "S", "N"})


class TestLLMLayer(PipelineFixture):
    """The retrieval layer must only ever carry quality-assured records."""

    def test_chunks_only_from_clean_records(self):
        leaked = set(self.chunks["source_record_id"]) - self.clean_ids
        self.assertEqual(leaked, set(),
                         f"{len(leaked)} chunks came from rejected records")

    def test_chunks_carry_provenance(self):
        for col in ("station_id", "inspection_ts", "defect_type", "vin", "source_record_id"):
            self.assertIn(col, self.chunks.columns)
            self.assertFalse(self.chunks[col].isna().any(), f"{col} has nulls")

    def test_chunk_text_is_deduplicated_and_long_enough(self):
        self.assertEqual(len(self.chunks), len(set(self.chunks["text"])))
        self.assertTrue((self.chunks["text"].str.len() >= ref.MIN_NOTE_CHARS).all())


class TestRules(unittest.TestCase):
    """Unit tests for the shared contract, independent of any engine."""

    def test_clean_text_repairs_mojibake(self):
        self.assertEqual(rules.clean_text("DÃ¼sendruck"), "Duesendruck")

    def test_clean_text_strips_control_and_ansi(self):
        self.assertEqual(rules.clean_text("a\x00b\x1b[0m c"), "a b c")

    def test_clean_text_normalises_nbsp(self):
        self.assertEqual(rules.clean_text("a  b"), "a b")

    def test_defect_folding(self):
        for variant in ("Nadel-Stich", "nadelstich", "NADELSTICH", "pinhole"):
            self.assertEqual(rules.normalise_defect(variant), "Nadelstich")
        self.assertEqual(rules.normalise_defect("Läufer"), "Laeufer")
        self.assertIsNone(rules.normalise_defect("Sonstiges"))

    def test_shift_folding(self):
        self.assertEqual(rules.normalise_shift("FRUEH"), "F")
        self.assertEqual(rules.normalise_shift("spät"), "S")
        self.assertIsNone(rules.normalise_shift("Z"))

    def test_timestamp_both_formats(self):
        self.assertEqual(rules.parse_timestamp("2026-03-07 22:32:50"), "2026-03-07 22:32:50")
        self.assertEqual(rules.parse_timestamp("04.04.2026 18:04:28"), "2026-04-04 18:04:28")
        self.assertIsNone(rules.parse_timestamp("not a date"))

    def test_gate_order_first_failure_wins(self):
        # blank station beats every other problem
        self.assertEqual(
            rules.gate_reason("", False, None, -1.0, 99), rules.R_MISSING_STATION)
        self.assertEqual(
            rules.gate_reason("PS-INSP-01", False, "2026-02-01 00:00:00", 1.0, 1),
            rules.R_ORPHAN_STATION)
        self.assertEqual(
            rules.gate_reason("PS-INSP-01", True, "2031-02-01 00:00:00", 1.0, 1),
            rules.R_TIMESTAMP_ANOMALY)
        self.assertEqual(
            rules.gate_reason("PS-INSP-01", True, "2026-02-01 00:00:00", -1.0, 1),
            rules.R_RANGE_VIOLATION)
        self.assertIsNone(
            rules.gate_reason("PS-INSP-01", True, "2026-02-01 00:00:00", 1.0, 1))

    def test_size_boundaries(self):
        ok = ("PS-INSP-01", True, "2026-02-01 00:00:00")
        self.assertEqual(rules.gate_reason(*ok, 0.0, 1), rules.R_RANGE_VIOLATION)
        self.assertIsNone(rules.gate_reason(*ok, 0.01, 1))
        self.assertIsNone(rules.gate_reason(*ok, 500.0, 1))
        self.assertEqual(rules.gate_reason(*ok, 500.01, 1), rules.R_RANGE_VIOLATION)


class TestDeterminism(unittest.TestCase):

    def test_same_seed_same_ground_truth(self):
        outs = []
        for _ in range(2):
            d = tempfile.mkdtemp(prefix="paintqa_det_")
            info = write_dataset(GenConfig(n_records=1500, seed=99, out_dir=d))
            with open(os.path.join(d, "raw_inspections.csv"), encoding="utf-8") as fh:
                outs.append((info["fault_counts"], fh.read()))
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual(outs[0][0], outs[1][0])
        self.assertEqual(outs[0][1], outs[1][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestSignalRecovery(unittest.TestCase):
    """The generator injects three process effects. The analytics layer must find all
    three - and not invent a fourth. This is the analytics counterpart of gate recall:
    a dashboard that cannot rediscover a known effect is not worth building.

    Needs more rows than the gate tests: an effect has to clear the noise floor.
    """

    N_SIGNAL = 60000

    @classmethod
    def setUpClass(cls):
        from paintqa import generate_data as gd
        cls.gd = gd
        cls.tmp = tempfile.mkdtemp(prefix="paintqa_sig_")
        write_dataset(GenConfig(n_records=cls.N_SIGNAL, seed=31337, out_dir=cls.tmp))
        stations = pd.read_csv(os.path.join(cls.tmp, "station_master.csv"), dtype=str)
        bronze = ref.bronze(os.path.join(cls.tmp, "raw_inspections.csv"))
        clean, _ = ref.silver(bronze, stations)
        cls.gold = ref.gold_kpi(clean, stations)
        cls.an = ref.gold_analytics(cls.gold["fact_defect"], stations)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_station_defect_concentration_found(self):
        station, defect, _mult = self.gd.SIGNAL_STATION_DEFECT
        flagged = self.an["station_defect_lift"]
        hit = flagged[(flagged["station_id"] == station)
                      & (flagged["defect_type"] == defect)]
        self.assertEqual(len(hit), 1)
        self.assertTrue(bool(hit["flagged"].iloc[0]),
                        f"injected concentration of {defect} at {station} was not "
                        f"flagged (lift {hit['lift'].iloc[0]:.2f})")

    def test_no_spurious_station_concentrations(self):
        """Only the injected pair should be flagged."""
        station, defect, _ = self.gd.SIGNAL_STATION_DEFECT
        flagged = self.an["station_defect_lift"]
        hits = flagged[flagged["flagged"]]
        pairs = set(zip(hits["station_id"], hits["defect_type"]))
        self.assertEqual(pairs, {(station, defect)},
                         f"unexpected concentrations flagged: {pairs}")

    def test_batch_window_spike_found(self):
        start, end, _line, defect, _mult = self.gd.SIGNAL_BATCH_WINDOW
        weekly = self.an["weekly_trend"]
        spikes = weekly[weekly["spike"] & (weekly["defect_type"] == defect)
                        & (weekly["line"] == _line)]
        self.assertGreater(len(spikes), 0,
                           f"injected {defect} batch window {start}..{end} produced no "
                           f"weekly spike")
        # the spike must fall inside the injected window, allowing for week boundaries
        weeks = set(spikes["iso_week"])
        expected = set(pd.date_range(start, end, freq="D").strftime("%G-W%V"))
        self.assertTrue(weeks & expected,
                        f"spike weeks {weeks} fall outside the injected window {expected}")

    def test_night_shift_rework_uplift_found(self):
        shift = self.an["shift_rework"]
        top = shift.iloc[0]
        self.assertEqual(top["shift_code"], "N",
                         "night shift should carry the highest rework rate")
        self.assertGreater(top["uplift_pp"], 1.0,
                           "night-shift rework uplift is below 1 percentage point")
