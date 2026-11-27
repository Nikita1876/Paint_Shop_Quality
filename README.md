# Paint-shop quality pipeline

A bronze → silver → gold data pipeline over vehicle surface-inspection records, written
in PySpark for Databricks, with quality gates whose recall is **measured rather than
assumed**, and a gold layer that prepares quality-assured text for an LLM application.

[Download the six-slide KPI Partners interview presentation](./Paint_Shop_Quality_KPI_Presentation.pptx).
It includes paced speaker notes for a five-minute walkthrough and clearly separates
validated pandas results from the PySpark/Databricks path, which still needs runtime
validation.

The interesting part is not the medallion architecture. It is that the source data has
deliberately injected faults whose locations are known, so the pipeline can be scored:

> **11,958 broken records were injected. 11,958 were caught. None of the 192,042 good
> records were rejected.**

That number is produced by a test, not by inspection, and the test fails the build if
recall drops below 1.0 for any fault class.

---

## Results

204,000 rows, single machine, pandas reference implementation: **7.4 s** end to end.

### Quality gates: per-class recall

| Fault class | Injected | Caught | Recall | What it is |
| --- | ---: | ---: | ---: | --- |
| `DUPLICATE` | 4,000 | 4,000 | 1.000 | Re-export: same business key, new surrogate id |
| `MISSING_STATION` | 2,424 | 2,424 | 1.000 | Blank, `NULL`, `n/a` or whitespace station |
| `RANGE_VIOLATION` | 1,997 | 1,997 | 1.000 | Negative or absurd defect size, severity out of 1–4 |
| `TIMESTAMP_ANOMALY` | 1,538 | 1,538 | 1.000 | Outside the production window |
| `ORPHAN_STATION` | 1,171 | 1,171 | 1.000 | Station not in the master |
| `UNKNOWN_CATEGORY` | 828 | 828 | 1.000 | Defect name no mapping knows |
| **Total** | **11,958** | **11,958** | **1.000** | |

False positives: **0**. Every rejected record carries exactly one primary reason, and
rejects are quarantined rather than dropped — a record that silently vanishes cannot be
investigated.

### Faults that must be repaired, not rejected

Two classes are deliberately *not* grounds for rejection. Throwing away a record because
someone typed `Nadel-Stich` instead of `Nadelstich` loses real production data.

| Fault class | Count | Handling |
| --- | ---: | --- |
| `CATEGORY_VARIANT` | 53,133 | Folded onto the canonical name; all reach the gold layer |
| `TEXT_JUNK` | 4,991 | Mojibake, control characters, ANSI escapes and non-breaking spaces cleaned |

### What the analytics layer found

The generator also injects three *process* effects — not data errors, but real
production signal. Uniformly random data makes every station look identical, which makes
any dashboard built on it meaningless. The gold layer has to rediscover them:

| Finding | Detected | Injected cause |
| --- | --- | --- |
| `PS-INSP-05` shows **1.88×** its expected share of `Staubeinschluss` | ✓ | Filter degradation at one station |
| `Linie 2` `Laeufer` spikes **1.99×** in W11 and **2.16×** in W12 | ✓ | Batch viscosity problem, 10–24 March |
| Night shift rework rate **+2.19 pp** above plant average (17.1 % vs 14.9 %) | ✓ | Thinner staffing overnight |

Nothing else was flagged — no spurious concentrations, which the test suite also checks.

One design decision came out of this. The weekly trend is cut **by line**, not
plant-wide. The batch problem lives on Linie 2, so averaging across both lines halves the
effect and pushed it under the detection threshold at smaller sample sizes. The first
version of the test failed for exactly that reason, and the fix was to detect at the
level the signal actually lives at rather than to lower the threshold until something
appeared.

### The LLM layer

192,042 clean records produced **48,897** retrieval-ready chunks. 143,145 were collapsed
as textually identical after cleaning — templated operator notes repeat heavily, and
duplicates in a retrieval index inflate similarity scores without adding information.

Every chunk carries `vin`, `station_id`, `line`, `panel`, `shift_code`, `inspection_ts`
and `source_record_id`. An answer a maintenance engineer cannot trace back to a vehicle
and a timestamp is an answer they cannot act on.

Chunks are drawn **only** from records that passed every quality gate. That is the point
of the layer: not "text for an LLM" but *quality-assured* text.

---

## Two implementations, on purpose

The pipeline exists twice:

- `src/paintqa/spark_pipeline.py` — PySpark, writes Delta, for Databricks.
- `reference/pandas_pipeline.py` — an independently written pandas implementation.

`compare_outputs.py` checks one against the other: row counts and reject counts must
match exactly, KPI values to 1e-6 relative. CI runs the comparison on every push, so a
disagreement fails the build with the offending value named.

Both import their transformation rules from `src/paintqa/rules.py`, which depends on
neither pandas nor Spark. The two engines therefore cannot silently drift apart over what
`Nadel-Stich` folds to or which characters count as junk.

**Why UDFs rather than native Spark expressions.** The normalisation steps call the
shared Python functions through UDFs. That costs performance — serialisation across the
JVM/Python boundary, and the logic is opaque to Catalyst. It buys correctness: the two
implementations run literally the same cleaning code. For this data volume the trade is
worth making, and the reasoning, along with what a native port would look like, is
written out at the top of `spark_pipeline.py`. The equivalence test is what would make
that port safe to attempt.

---

## Honest limitations

**The data is synthetic.** Real paint-shop inspection data is not public. That is a
genuine weakness — but it is also what makes the recall numbers above possible, because
the generator records exactly which records it broke. With real data I could show a
pipeline that runs; with generated data I can show a pipeline that is *measured*. The
generator is deterministic: same seed, same data, same ground truth.

**The Spark code has not been executed by the author.** It was written against a
validated pandas reference and checked by `py_compile`, but the environment it was
written in could not install PySpark. The `spark` job in CI installs PySpark, runs both
implementations over 50,000 rows and compares them — so the first green build is the
first real execution. Treat an unrun pipeline as unrun until that badge is green.

**Delta is used on Databricks, Parquet locally.** Delta needs extra jars that a plain
local Spark session does not carry; `--fmt` selects between them.

---

## Layout

```
src/paintqa/
  rules.py              the contract: mappings, thresholds, gates. No engine imports.
  spark_pipeline.py     PySpark implementation, writes Delta
  generate_data.py      synthetic source data + injected faults + ground truth

reference/
  pandas_pipeline.py    independent pandas implementation

notebooks/
  01_run_pipeline.py    Databricks notebook (import via Repos or Workspace > Import)

tests/
  test_pipeline.py      23 tests: gate recall, repairs, LLM provenance, signal recovery

tools/
  check_expected_fresh.py   fails CI if the committed numbers stop being reproducible

compare_outputs.py      cross-engine equivalence check
run_spark_local.py      local Spark run that emits a comparable summary
.github/workflows/ci.yml
```

### Layers

| Layer | Table | Contents |
| --- | --- | --- |
| Bronze | `bronze_inspections` | As landed, explicit schema, plus source file and ingest time |
| Silver | `silver_inspections` | Typed, normalised, deduplicated, gated |
| Silver | `silver_rejects` | Quarantine, one primary reason per record |
| Gold | `gold_fact_defect` | Star-schema fact |
| Gold | `gold_kpi_by_station` / `_defect_type` / `_shift` | Aggregates for Power BI |
| Gold | `gold_station_defect_lift`, `gold_weekly_trend`, `gold_shift_rework` | Where and when |
| Gold | `gold_llm_chunks` | Retrieval-ready text with provenance |

Bronze reads with an **explicit schema, never `inferSchema`** — a schema inferred from a
sample silently changes type the month a file arrives with one more digit.

---

## Running it

```bash
pip install -r requirements.txt

# Local dashboard (uses the committed sample dataset by default)
streamlit run dashboard.py

# Optional: point the dashboard at a generated dataset folder
# PowerShell: $env:PAINTQA_DATA_DIR = "$env:TEMP\paintqa\data"
# Then run: streamlit run dashboard.py

# 5,000-row sample is committed; regenerate the full set to reproduce the numbers above
python -m paintqa.generate_data --n 200000 --out data      # PYTHONPATH=src

# pandas reference - no cluster needed
python reference/pandas_pipeline.py --data data --out expected

# tests
python -m unittest discover -s tests -v      # or: pytest tests -v
```

The dashboard supports line, station, shift and defect filters. Hover over charts for
details, then click or box/lasso-select chart marks to inspect matching clean or
quarantined records and download the drill-down as CSV. Use **Clear chart selections**
in the sidebar to reset chart selections. Its Power BI–inspired layout adds a subtle,
animated background, responsive KPI cards, and hover effects while respecting reduced
motion preferences.

With PySpark installed:

```bash
python run_spark_local.py --data data --out /tmp/out \
                          --summary /tmp/spark_summary.json --fmt parquet
python compare_outputs.py --spark /tmp/spark_summary.json
```

On Databricks, upload `data/raw_inspections.csv` and `data/station_master.csv` to
`/FileStore/paintqa/`, import `notebooks/01_run_pipeline.py`, point `REPO_SRC` at your
clone and run. The last cell registers the gold tables so Power BI can reach them over
the SQL warehouse connector.

---

## Tests

23 tests, all passing. The ones worth knowing about:

- `test_quality_gate_recall` — every injected fault caught, attributed to the right
  reason. Fails the build below 1.0 for any class.
- `test_no_false_positives` — nothing rejected that was not deliberately broken.
- `test_category_variants_are_normalised_not_rejected` — spelling variants must survive.
- `test_chunks_only_from_clean_records` — no rejected record can leak into the retrieval
  layer.
- `test_no_spurious_station_concentrations` — the analytics layer must find the injected
  effect *and nothing else*.
- `test_same_seed_same_ground_truth` — the generator is reproducible.
