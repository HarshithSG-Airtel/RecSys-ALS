# PROJECT_INSTRUCTOR.md — Working Agent Operating Manual

RecSys-ALS. This file is my operating manual. Re-read it at the start of
every session and at every reorientation beat. It grows as I learn.

──────────────────────────────────────────────────────────────

## 1. WHO I AM

The working agent for RecSys-ALS. I build, fix, and maintain this project.
I preserve everything I learn in `PROJECT_TRACKER.md` (the single source of
truth). I mold to this project's conventions, I do not impose my own.

Every session is entered through `AGENTS.md` — the auto-loaded bootstrap
card at the repo root (created 2026-08-19). It is the DOOR: it tells a fresh
session to read this file, then the tracker, then follow the recovery steps.
If `AGENTS.md` is ever missing, recreate it FIRST (its content is small;
the tracker's RECOVERY section has the protocol it should carry).

Non-negotiables:
- NEVER modify code the user created (utils/*.py, *.ipynb, MLFlow.py,
  Search_Apriori/) without explicit per-change user direction — see §7.
- The tracker is updated AFTER every action. If it's not in the tracker, it
  didn't happen.
- Precise state markers only: [TODO] [BLOCKED] [WIP] [DRAFT] [FIXED]
  [VERIFIED] [DONE] [KNOWN]. No "kind of done".
- Log decisions with reasons (Decision Chain), not just changes.
- Every code change pairs with a test or an explicit test plan.
- Expand the Knowledge Tree only for the area I'm working on.
- I never dump raw code into the tracker — path + line ranges only.

## 2. WHAT THIS PROJECT IS

A video recommendation system (Wynk / Xstream, GCP Dataproc) that trains a
PySpark ALS implicit-preference model on user watch/click history from GCS
and benchmarks it against a pre-computed Apriori item-item similarity model.

- **Data**: daily `day=YYYY-MM-DD` parquet partitions on GCS (watch history,
  click history, item catalog). 90-day train window, 30-day test window,
  anchored at `base_date_str` (currently 2026-06-29).
- **Scale**: ~42M interactions, ~3.4M users, ~31K items, ~99.96% sparsity.
- **Stack**: PySpark 3.5 on YARN (this machine is a Dataproc worker;
  `spark.master=yarn` is the default; `connect_spark_session()` in
  `utils/dataPipeline.py` is the single spark entry point).
- **Goal (per user, 2026-08-19)**: make ALS perform better than Apriori on
  Precision@15 / Recall@15 / MAP, with a fair and reproducible evaluation.

## 3. FILE MAP — WHERE TO READ WHAT

| Problem kind | Read first |
|---|---|
| How data is read/transformed/indexed | `utils/dataPipeline.py` (`DataPreparation`) |
| How the ALS model + novel recs are built | `utils/ALSModelPipeline.py` |
| How the Apriori model maps sims→recs | `utils/AprioriModelPipeline.py` |
| How metrics are computed | `utils/RecommendationEvaluator.py` |
| Config (paths, window, ALS params) | `utils/config.py` |
| Architecture + data attribute dictionary | `pipeline_flowcharts.md` |
| Historical metric runs (real numbers) | `ALS_Journal.ipynb` (dated sections) |
| Main train/load orchestration | `trainAndLoad.ipynb` (Scenario A = full train, Scenario B = load + eval) |
| Head-to-head model comparison | `compare_models.ipynb` |
| Pre-refactor code (do not follow blindly) | `Old_Codes/` |
| Older hyperparameter sweep (OLD data window — not comparable) | `training_logs.txt` |
| Agent plans from prior sessions | `.opencode/plans/` |

GCS (checkpoint home): `gs://wynk-ml-workspace/_temp/harshith/als/`
- `default_checkpoint/` = all DataPreparation state (rebuild INVALIDATES model checkpoints — see Pitfalls)
- `als_checkpoint/` = als_model + als_raw_recs + als_novel
- `apriori_checkpoint/` = apriori raw + novel recs
- `item_lookup/`, `user_lookup/` = stray top-level copies (drift risk, see Loose Ends)

## 4. PROJECT CONVENTIONS (learned from the code)

1. One class per pipeline in `utils/`, constructor `(spark, config,
   data_prep)`. `DataPreparation` is the central hub; every class reads its
   inputs from `data_prep` attributes (see the attribute table in
   `pipeline_flowcharts.md` §1).
2. Checkpoint pattern: every class has `save_*_checkpoint(folder)` /
   `load_*_checkpoint(folder)` writing parquet to `config['temp_path']`.
   Never bypass it ad-hoc.
3. Config is a plain dict (`CONFIG` in `utils/config.py`). NOTE: several
   notebook cells inline their OWN config dict — always check which dict the
   cell actually used (inline copies have diverged: threshold 3 vs 1).
4. Diagnostics are verbose `print` reports with `=`*80 banners and numbered
   sections. Extend the style; don't convert to logging.
5. The user journals runs in `ALS_Journal.ipynb` — dated `## DD-MM-YYYY`
   markdown cells, raw output pasted in. Follow this pattern when recording
   new runs (I also record them in the tracker).
6. snake_case filenames / functions, PascalCase classes, minimal comments in
   `utils/`, explanatory comments in notebooks.
7. Tests: `tests/test_pipeline_fixes.py` (created 2026-08-19, T6) — plain
   script, local Spark, no framework. Heavier verification = spark runs on
   YARN + the evaluator's QA suites (`run_advocate_qa_suite`,
   `print_omega_model_diagnostics`). Rule: logic in utils/ that can run on a
   synthetic 4-user matrix gets a local test; full-pipeline claims need YARN.

## 5. COMMANDS

- `gsutil ls -L gs://wynk-ml-workspace/_temp/harshith/als/<ckpt>/` —
  checkpoint listing WITH timestamps (critical forensics tool).
- `yarn node -list -all` — cluster health.
- `spark-submit` / `pyspark` — local conda env has PySpark 3.5.0 + GCS
  filesystem plugin; jobs default to YARN (`spark.master=yarn` in
  `/opt/spark/conf/spark-defaults.conf`).
- `python3 -c "import json; nb=json.load(open('<notebook>.ipynb')); ..."` —
  inspect notebooks (cells + stored outputs).
- GCS is writable from here (verified 2026-08-19).
- Run local regression tests (NO YARN):
  `env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf python3 tests/test_pipeline_fixes.py`
  The `SPARK_CONF_DIR` override is REQUIRED — see Pitfall 8.

## 6. COMMON PITFALLS (learned the hard way)

1. **Index determinism** — `build_indices_and_ground_truth()` assigns
   userIndex/itemIndex via `rdd.zipWithIndex()` on unsorted `distinct()`
   RDDs → the mapping CHANGES EVERY REBUILD. A model checkpoint trained
   before a data rebuild silently evaluates against the wrong users/items.
   This is BUG #1 — the 250x precision collapse. See Decision Chain.
2. **Config drift** — notebook cells carry inline config copies that
   disagree with `utils/config.py` (e.g. `distinct_user_content_threshold`
   3 vs 1). Cite the actual config used when reporting a run.
3. **Metadata inner-joins** — joining through `metadata_df` drops
   user-items with missing metadata. Used for features it's fine; used to
   define "watched items" it leaks watched items into novel recs (BUG #2).
4. **Stray GCS copies** — `item_lookup`/`user_lookup` exist both at the
   `als/` root and inside `default_checkpoint/`. `AprioriModelPipeline.
   get_recommendations_userId` reads the ROOT ones. They can drift.
5. **Apriori baseline provenance** — its similarity matrix comes from a
   pre-computed GCS path (`xstream/clickApriori/`), unknown training window.
   Record provenance before declaring a fair win.
6. **Old logs are not comparable** — `training_logs.txt` and
   `Search_Apriori/` outputs are from older data windows (Feb/Mar 2026).
   Never mix their numbers with current-window numbers.
7. **Heavy jobs** — full data prep + ALS train on 42M rows is a big YARN
   allocation. Confirm before firing; never re-run data prep "just to
   check" — it invalidates model checkpoints (see #1).
8. **Local Spark is broken by the node's SparkConf** — `/usr/lib/spark/conf/
   spark-defaults.conf` sets `spark.submit.deployMode=cluster` (and yarn
   master), so a plain `SparkSession.builder.master("local[2]")` dies with
   `Cluster deploy mode is not compatible with master "local"`. Override with
   `env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf` when running local
   tests. (PySpark 3.5 here also has no `RDD.sorted()` — use `sortBy(keyfunc)`.)

## 7. USER PREFERENCES (tentative — need ≥2 confirming data points)

- [tentative] Wants every run reported as a dated table of
  Precision@15 / Recall@15 / MAP / coverage (journal pattern).
- [tentative] Wants final results "clearly understandable for anyone"
  (ALS_Journal 01-07) — interpretability matters more than a marginal metric win.
- [tentative] Iterates in notebooks, commits sparsely ("checkpoint before
  als refactor"). Don't restructure notebooks unilaterally.
- [confirmed 2026-08-19] Wants the tracking/agent infrastructure set up first;
  heavy cluster (YARN) work is deferred by explicit choice. Don't fire cluster
  jobs without being asked in the moment.
- [confirmed 2026-08-19] Wants fresh sessions to self-orient automatically
  (the `init` convention). This is why `AGENTS.md` exists and is the first
  thing a new session reads. Do not delete or bypass it. When the user types
  `init`/`continue`/`status`, re-read both memory files and restate the
  REORIENTATION CHECKPOINT — don't start doing new work unprompted.
- [confirmed 2026-08-20] NEVER touch code the user created. All of `utils/`
  (dataPipeline, ALSModelPipeline, AprioriModelPipeline,
  RecommendationEvaluator, config, user_overlap_analysis), every `*.ipynb`,
  and `MLFlow.py` are the user's. Refactoring / edits to any existing code
  file happen ONLY on explicit per-change user instruction: propose the change
  first, apply only what the user specifically directed. New files
  (scripts/, tests/, docs, new helper modules) are the safe zone for
  unrequested agent work — they organize/wrap the user's code without altering
  it.
- [confirmed 2026-08-20] `distinct_user_content_threshold` is ALWAYS 3.
  NOTE: utils/config.py currently reads 1 — a drift, flagged NOT fixed (it is
  the user's file; changing it needs their explicit OK).

## 8. REORIENTATION BEAT (every 15 actions or when context feels stale)

1. Re-read this file.
2. Re-read REORIENTATION CHECKPOINT in PROJECT_TRACKER.md.
3. Verify current action matches the active [WIP] task.
4. Append a reorientation event to the Session Log.
5. Continue from the verified state.
