# RecSys-ALS — Project Status

**Snapshot date: 2026-12-04.** For the authoritative, continuously-updated
state see `PROJECT_TRACKER.md` (local-only, gitignored). This document is a
self-contained picture of the project *right now*, with references to every
file that matters.

---

## 1. What this project is

A video-recommendation system (Wynk/Xstream, GCP Dataproc on YARN) that
trains a **PySpark ALS implicit-preference model** on user watch/click
history from GCS and benchmarks it head-to-head against a **pre-computed
Apriori item-item similarity model**. The goal (user-stated, 2026-08-19):
make ALS beat Apriori on Precision@15 / Recall@15 / MAP, with a **fair,
reproducible, single-snapshot** evaluation.

- Config (paths, windows, ALS params): `utils/config.py`
- Architecture + data contracts: `pipeline_flowcharts.md` (+ `flowcharts/`)
- Historical real numbers: `ALS_Journal.ipynb` (dated sections)
- Data scale: ~3.4M users, ~34.5K items, ~44.8M training interactions,
  ~99.96% sparsity (2026-12-01 snapshot)

---

## 2. Where things stand (one paragraph)

The evaluation infrastructure bugs are all fixed and verified end-to-end,
and we now have the **first valid same-snapshot ALS-vs-Apriori head-to-head**
on the freshest data (anchor **2026-12-01**). On this snapshot,
**Apriori leads on all four metrics** — the gap is small (P@15: -0.0037,
R@15: -0.0128, MAP: -0.0048), and ALS's diagnostics point clearly at the
likely cause: a coverage collapse (it recommends only ~2K of 37K items,
never resurrects niche items). The active work is now **T5 — closing that
gap** (see §9). Nothing is in flight on the cluster; all three GCS
checkpoints are the consistent 12-01 snapshot.

### The numbers (2026-12-01 snapshot, k=15)

| Metric | ALS | Apriori | Winner |
|---|---|---|---|
| Precision@15 | 0.0321 | **0.0359** | Apriori |
| Recall@15 | 0.0989 | **0.1117** | Apriori |
| MAP | 0.0319 | **0.0367** | Apriori |
| Coverage @raw | 0.0866 | **0.3413** | Apriori (caveat, BUG #4) |

- Snapshot: train 2026-08-04..11-01 (90d), test 2026-11-02..12-01 (30d),
  `distinct_user_content_threshold = 3`.
- Evaluated users: 2,665,624 (ALS) / 2,662,714 (Apriori); test interactions
  13,208,778.
- Apriori sims: single pinned partition `day=2026-12-01` (18,241 rows,
  top-20 sims per item).
- Full raw log: `/tmp/opencode/fresh_run_resume_20261202.log` (clean copy
  `fresh_run_resume_clean.txt`); canonical numbers: INTEGRITY LEDGER table
  in `PROJECT_TRACKER.md`.
- Model overlap: 31.7% item / 67.5% genre / 61.2% language — the models are
  genuinely different, not near-duplicates.

**Not comparable to:** the Jul-2 / Jul-13 rows (older 2026-06-29 window and,
for Apriori, a different sim definition). See the comparability note under
the INTEGRITY LEDGER in `PROJECT_TRACKER.md`.

---

## 3. File map — what's where

### Model code (`utils/` — user code, per-change OK required)

| File | Role |
|---|---|
| `utils/dataPipeline.py` | `DataPreparation` — the central hub. Reads GCS daily partitions, unions playtime+clicks, confidence scoring, deterministic index build (BUG #1 fix at `_build_index_lookup`), ground truth, data checkpoint save/load. |
| `utils/ALSModelPipeline.py` | Trains ALS; generates raw (top-100 unfiltered) + novel (filter → popularity penalty → genre boost → top-15) recs (BUG #2 fix: watched items taken straight from `indexed_train`). |
| `utils/AprioriModelPipeline.py` | Maps pre-computed upstream sims → user recs. **BUG #6 fix (2026-12-02): reads only the pinned `day=` partition** instead of all 757. |
| `utils/RecommendationEvaluator.py` | Model-agnostic eval: `evaluate_model` (P/R/MAP/coverage), omega diagnostics, advocate QA suite (amnesia test etc.), ground-truth baselines, head-to-head comparison. |
| `utils/config.py` | Single `CONFIG` dict: GCS paths, `base_date_str=2026-12-01`, `apriori_results_day=2026-12-01`, threshold 3, ALS params (rank 50 / α10 / reg 0.05 / 15 iters). |
| `utils/user_overlap_analysis.py` | Playtime-vs-click source overlap diagnostics. |
| `utils/model_serving.py` | **New (2026-09-07)**: `get_model(name, strict)` serving layer — loads the consistent (data, model) checkpoint pair, BUG #1 pair-consistency guard (warn / strict-raise), serve/evaluate/diagnose/compare from precomputed rec tables (no weights). |

### Notebooks (user code)

| File | Role |
|---|---|
| `trainAndLoad.ipynb` | Scenario A = full train; Scenario B = load + eval. Historical driver. |
| `compare_models.ipynb` | **Unified head-to-head** (rewritten 2026-12-02, 13 cells, tested): strict loads with consistency guard → provenance → oracle baseline → per-model identical suites → side-by-side with delta/winner → journal summary. Pre-unified backup: `Old_Codes/compare_models_pre_unified_eval_20261202.ipynb`. |
| `ALS_Journal.ipynb` | Dated run journal — canonical historical numbers. **The 2026-12-02 run section is NOT yet written** (pending user OK; all numbers collected). |

### Scripts (agent safe zone)

| File | Role |
|---|---|
| `scripts/run_fresh_snapshot.py` | Full pipeline: data prep → ALS train → Apriori regen → unified eval. Did STEPS 1–2 on 2026-12-02; failed at STEP 3 (BUG #6). |
| `scripts/resume_fresh_snapshot.py` | Resume variant: load data checkpoint → Apriori regen → unified eval (no re-prep/retrain). **Completed EXIT 0 on 2026-12-02 (8.6 min)** — produced the numbers above. |

### Tests (local Spark, no YARN — run with the `SPARK_CONF_DIR` override)

| File | Covers |
|---|---|
| `tests/test_pipeline_fixes.py` | BUG #1 index determinism; BUG #2 novelty filter (missing-metadata users). |
| `tests/test_model_serving.py` | Serving registry, statuses, BUG #1 pair guard (stale detect + strict raise). |
| `tests/test_compare_notebook_flow.py` | Replays the `compare_models.ipynb` flow on a synthetic world (oracle path, per-model suite, side-by-side winner logic). |
| `tests/test_apriori_schema_drift.py` | **BUG #6**: direct `StructType.merge` across the FLOAT/DOUBLE schema families raises the exact production error; pinned-day read succeeds; fix path expression resolves. |

All suites green as of 2026-12-02. Run pattern:
`env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf python3 tests/<file>.py`
(the override is required on this node — see §10).

### Docs & diagrams

| File | Role |
|---|---|
| `pipeline_flowcharts.md` | Architecture doc + decision guide. **§0 High-Level Views** (added 2026-12-04) + detailed per-pipeline sections. |
| `flowcharts/*_highlevel.{dot,svg}` | 4 new stage-level diagrams (system, data prep, ALS, Apriori), added 2026-12-04. |
| `flowcharts/*.dot / *.svg` | Detailed diagrams: `data_preparation`, `als_model`, `apriori_model`, `recommendation_evaluator`, `system_architecture`. Note: `apriori_model.dot` line 26 still shows the pre-BUG #6 whole-directory read. |
| `PROJECT_TRACKER.md`, `PROJECT_INSTRUCTOR.md`, `AGENTS.md` | Agent memory layer — local-only, gitignored (commit `a07a5c5`). Do not depend on them in a fresh clone. |
| `Old_Codes/`, `Search_Apriori/` | Pre-refactor code / stale Apriori pre-computation (older windows — never mix their numbers). |

---

## 4. How we got here (abridged timeline)

| Date | Event |
|---|---|
| 2026-07-02/13 | Historical runs: ALS 0.0519/0.1390/0.0486 (valid, Jul 2) vs a bogus 0.0002 (Jul 13 — later explained as an index-misalignment artifact, BUG #1). |
| 2026-08-19/20 | Agent infra set up; BUG #1 (nondeterministic index) + BUG #2 (novelty-filter leak) root-caused, fixed, and unit-tested (T1/T2); hard rule established (no user-code edits without per-change OK). |
| 2026-09-07 | Unified serving layer built (T8, `utils/model_serving.py`); BUG #5 (notebook drivers dying on `JAVA_GATEWAY_EXITED`) fixed with a one-line client-deploy-mode override; Apriori sim provenance verified and the sim read pinned to a config day. |
| 2026-12-02 (am) | `compare_models.ipynb` unified (symmetric, guarded, oracle baseline, tested). GCS freshness check → all sources fresh to 2026-12-01 → new anchor. Old 09-07 checkpoints backed up to `_backup_20261202/`. Config updated (base date 12-01, sim day 12-01, threshold 1→3). State committed (`8d05a82`). |
| 2026-12-02 (run) | Full run: STEPS 1–2 OK (fresh `default_checkpoint` + `als_checkpoint` on GCS), STEP 3 Apriori regen FAILED → **BUG #6** diagnosed (upstream schema drift 2026-11-09, FLOAT vs DOUBLE score across 757 partitions), fixed (user-approved 2-line change), 3 tests green. |
| 2026-12-02 09:57 | **Resume run completed (EXIT 0)**: fresh `apriori_checkpoint` written, full unified evaluation run, consistency guards "ok" for both models, amnesia = 0 for both (BUG #2 E2E closed). Numbers in §2. |
| 2026-12-03 | Commits pushed to `origin/main` (`be1f7b9..a07a5c5`). |
| 2026-12-04 | Fixed 5 broken image links in `pipeline_flowcharts.md`; added 4 high-level flowcharts + "§0" section. |

---

## 5. GCS state (verified by `gsutil` timestamps, 2026-12-02)

Base: `gs://wynk-ml-workspace/_temp/harshith/als/`

| Path | Contents | Written | Status |
|---|---|---|---|
| `default_checkpoint/` | Full `DataPreparation` state (indexed train/test, ground data, lookups, metadata, popularity) | 06:34–06:36 | Fresh 12-01 snapshot |
| `als_checkpoint/` | `als_model`, `als_raw_recs`, `als_novel` | 06:43–06:46 | Fresh 12-01 snapshot |
| `apriori_checkpoint/` | `apriori_raw_recs` (200 parts), `apriori_novel_recs` (200 parts) | 09:57:31 | Fresh 12-01 snapshot |
| `_backup_20261202/` | The pre-run (09-07) versions of all three checkpoints | 2026-12-02 | Safe backup — verified part-count match |
| `gs://wynk-ml-workspace/xstream/clickApriori/` | Upstream Apriori sims, 757 day-partitions (2024-05-23..2026-12-01) | daily | Source; schema families differ before/after 2026-11-09 (BUG #6) |

⚠️ Rule: rebuilding `default_checkpoint` **invalidates** both model
checkpoints (index reassignment). Always back up before overwriting.

---

## 6. Known bugs and their status

| # | Bug | Status | Where |
|---|---|---|---|
| 1 | Nondeterministic user/item index assignment (caused the fake 250× precision collapse) | **FIXED + E2E-verified** (pair-consistency guard "ok" on the 12-02 run, both models) | `utils/dataPipeline.py` `_build_index_lookup`; guard in `utils/model_serving.py`; test `tests/test_pipeline_fixes.py` |
| 2 | Novelty-filter leak (watched items in recs for users lacking item metadata) | **FIXED + E2E-verified** (amnesia = 0 both models, 12-02 run) | `utils/ALSModelPipeline.py` lines 26–49; test in `tests/test_pipeline_fixes.py` |
| 3 | `print_individual_data_diagnostics` param named `data_prep` instead of `self` | [KNOWN] LOW, deferred | `utils/dataPipeline.py` line ~582 |
| 4 | Head-to-head "Coverage@raw" computed differently per model (ALS raw unfiltered incl. watched vs Apriori raw novel-filtered) | **OPEN — needs user decision**: (a) coverage from novel recs for both, (b) make ALS raw novel-filtered, or (c) keep + relabel. Does NOT affect P/R/MAP. | `utils/RecommendationEvaluator.py` + both pipelines' raw generators |
| 5 | In-process PySpark drivers die with `JAVA_GATEWAY_EXITED` (node's `spark-defaults.conf` forces cluster deploy mode) | **FIXED** — one-line `.config("spark.submit.deployMode","client")` | `utils/dataPipeline.py` line ~15 |
| 6 | Upstream clickApriori schema drift (2026-11-09: score FLOAT→DOUBLE + side fields; one day used field name `reco`) broke the whole-directory parquet read | **FIXED + E2E-verified** — read only the pinned `day=` partition; deterministic 3-test suite | `utils/AprioriModelPipeline.py` lines 31–32; `tests/test_apriori_schema_drift.py` |

---

## 7. Verification layer

Three layers, all used on the 12-02 run:

1. **Unit tests** — the 4 files in `tests/` (local Spark, synthetic worlds).
2. **Pair-consistency guard** — `utils/model_serving.py` compares checkpoint
   mtimes on every load (BUG #1 regression defense); `strict=True` raises.
   Both models loaded strict in the 12-02 run with "ok".
3. **Evaluator QA suites** — `RecommendationEvaluator.run_advocate_qa_suite`
   (formatting / amnesia / semantic alignment / whale-newbie) and
   `print_omega_model_diagnostics` (coverage, skew, popularity bias, niche
   resurrection), plus the oracle baseline
   (`analyze_ground_truth_distributions`: natural genre/language alignment
   ceiling 83.6% / 83.8% on this snapshot).

12-02 QA outcomes: ALS formatting PASS, amnesia PASS, whale/newbie
0.0432 vs 0.0258 PASS. Apriori amnesia PASS; formatting shows **1,176 users
(0.044%) with <15 recs** — novel-candidate tail (their top-20 sims are all
already-watched), not an aggregation bug; open decision: accept or pad
(§9). Oracle QA "FAILs" are expected ground-truth properties (real
consumption re-watches), not bugs.

---

## 8. Git state

- Remote: `origin` = `https://github.com/HarshithSG-Airtel/RecSys-ALS.git`
- `main` = pushed, at `a07a5c5` ("gitignore agent session memory files").
  History: `be1f7b9` → `8d05a82` (checkpoint: unified notebook, serving layer,
  tests, scripts, flowcharts) → `a07a5c5`.
- **Uncommitted working tree (as of 2026-12-04):**
  - `utils/AprioriModelPipeline.py` — the BUG #6 2-line fix
  - `tests/test_apriori_schema_drift.py` — BUG #6 test suite
  - `scripts/resume_fresh_snapshot.py` — the resume run that produced the numbers
  - `pipeline_flowcharts.md` + `flowcharts/*_highlevel.{dot,svg}` — docs work
- House rule: commits only on explicit user ask.

---

## 9. Open items (what's next)

| # | Item | Why it matters |
|---|---|---|
| 1 | **T5 — make ALS beat Apriori** on this snapshot (gap: P -0.0037 / R -0.0128 / MAP -0.0048) | The project goal. Evidence to act on: ALS coverage collapse (2,075/37,160 items, 5.58%; **0% niche resurrection**; median item recommended 3,054×) vs Apriori (9,244 items, 24.88%; niche 1.9%). Levers: `k_raw_recs`, popularity-penalty strength, genre-boost weight, rank/α. Post-processing changes need no re-prep/retrain. |
| 2 | **BUG #4 decision** — which coverage definition to standardize on | Makes the coverage column of the head-to-head honest before the next comparison. |
| 3 | **Apriori <15-recs tail** (1,176 users) — accept + relabel QA target, or pad/relax | Tiny metric effect, but the QA card reads FAIL until decided. |
| 4 | **Commit + push the BUG #6 fix package** (fix + test + resume script) | The production fix is currently unversioned. |
| 5 | **`ALS_Journal.ipynb` dated section for the 12-02 run** | All numbers collected; writing the section needs user OK (user notebook). |
| 6 | Detailed `apriori_model.dot` still shows pre-BUG #6 read | Optional diagram refresh (line 26). |
| 7 | **T7 refactor menu** (A/B/C options in `PROJECT_TRACKER.md`) | Awaiting user pick; B-items need per-change OK. |

---

## 10. Key pitfalls (learned the hard way)

1. **Checkpoint consistency** — model and data checkpoints must come from
   ONE data build. Evaluating across rebuilds silently permutes IDs (BUG #1).
   The guard in `utils/model_serving.py` is the defense; the backup rule is
   the insurance.
2. **Local Spark is broken by the node's SparkConf** — always run tests with
   `env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf` (the node's
   `spark-defaults.conf` forces cluster deploy mode).
3. **Old logs are not comparable** — `training_logs.txt`, `Search_Apriori/`
   outputs, and the Jul rows are older windows; never mix their numbers with
   current-window numbers.
4. **Config drift** — notebook cells historically carried inline config
   copies; cite the actual config used for any run. Current single source:
   `utils/config.py` (threshold is ALWAYS 3).
5. **Trust `gsutil ls -L` timestamps** over memory for GCS state.
6. **No cluster jobs without explicit in-conversation OK**; no git commits
   without an explicit ask.
