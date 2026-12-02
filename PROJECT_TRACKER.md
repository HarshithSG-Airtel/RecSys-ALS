# PROJECT_TRACKER.md — RecSys-ALS

──────────────────────────────────────────────────────────────
## HEADER

- **Project**: RecSys-ALS (PySpark ALS vs Apriori video recommender, GCP Dataproc + GCS)
- **Path**: /home/B0336827/GitWork/RecSys-ALS
- **Last action**: (2026-12-02) COMPLETED compare_models.ipynb per user direction — the single-snapshot fair ALS-vs-Apriori head-to-head: `get_model(strict=True)` loads for both (BUG #1 consistency guard), provenance via `info()` + data diagnostics, oracle baseline (ground truth through the SAME eval scripts + `analyze_ground_truth_distributions`), per-model labeled suites (identical `evaluate`/`diagnostics`/`validate` — model swapped), head-to-head `compare()` + side-by-side table with delta/winner + BUG #4 coverage caveat + journal-ready summary; optional Apriori-regen cell moved to the end as production-only. Old notebook backed up to `Old_Codes/compare_models_pre_unified_eval_20261202.ipynb` (was untracked in git). NEW `tests/test_compare_notebook_flow.py` (3 tests) — ALL PASSED local Spark.
- **Current focus**: Comparison notebook now ready to run end-to-end on the next consistent YARN run (T3/T4). Open: user kernel restart + base_date edits (anchor needs RE-VERIFY — it is now 2026-12-02, data verified fresh only to 2026-09-06) + YARN GO; BUG #4 coverage fix option; T7 refactor menu still on table.
- **Summary**: The July 13 "ALS beats nothing" result (P@15 0.0002 vs Apriori 0.0289) is an artifact: the ALS checkpoint (Jul 2) was evaluated against a data checkpoint rebuilt Jul 13, and index assignment was non-deterministic, so every user/item ID was mismatched. ALS's last *valid* baseline (Jul 2, consistent snapshot) was P@15 0.0519 / R@15 0.1390 / MAP 0.0486 — already beating Apriori. Both root-cause bugs are fixed and unit-verified locally; the next step is one consistent YARN run (rebuild data + retrain + evaluate) to produce the first valid ALS-vs-Apriori number for the 2026-06-29 window.

## RECOVERY

Door: `AGENTS.md` (repo root) is auto-loaded by the agent CLI at session
start and encodes the steps below. If it is missing, recreate it first.
If the terminal died: read `PROJECT_INSTRUCTOR.md` (who I am), then this file.
Find the first [WIP], else first [TODO], in TASKS below. Read its Knowledge
Tree branch + related BUG/DECISION entries, then continue exactly there.
If no [WIP]/[TODO] remains, ask the user what's next.
GCS checkpoint states are listed under the task that owns them — trust
`gsutil ls -L` timestamps over memory.

──────────────────────────────────────────────────────────────
## KNOWLEDGE TREE

(collapsed — expanded for the area currently being worked on)

```
RecSys-ALS/
├── utils/                         [in-progress] model quality fix area
│   ├── dataPipeline.py
│   │   ├── DataPreparation
│   │   │   ├── _read_and_filter_data :38-131   GCS daily-partition read, common-user filter
│   │   │   ├── _assign_confidence_scores :147-170  playtime percent_rank → 0.2..4.0 buckets
│   │   │   ├── prepare_features_and_metadata :187-248  union playtime+clicks, load catalog meta
│   │   │   ├── _build_index_lookup :298-311  ← T1 FIXED: sorted deterministic id→index
│   │   │   ├── build_indices_and_ground_truth :314-389
│   │   │   │   ├── :316-327 whale cap 40 items/user (ordered by decay/confidence)
│   │   │   │   ├── :343-357 item_popularity + popularity_penalty (NOT applied to train)
│   │   │   │   ├── :360-364 distinct_user_content_threshold filter  ⚠ config drift 3 vs 1
│   │   │   │   └── :370-371 INDEX BUILD → _build_index_lookup (was BUG #1, fixed)
│   │   │   └── save/load_data_checkpoint :395-471  default_checkpoint on GCS
│   ├── config.py                  CONFIG + ALS_MODEL_PARAMS (rank50 alpha10 reg0.05 maxIter15)
│   ├── ALSModelPipeline.py
│   │   ├── _generate_novel_recommendations :23-96
│   │   │   ├── :30-33 watched_items_df ← T2 FIXED: straight from indexed_train
│   │   │   ├── :35-47 user_profiles (hist_genres via metadata; left join keeps all users)
│   │   │   ├── :58-59 novelty filter (coalesce(watched_items, array()))
│   │   │   ├── :60-70 popularity penalty: rating / log10(user_count+10)
│   │   │   └── :71-87 genre boost: base * (1 + 0.15*genre_overlap)
│   │   ├── train_ALS :88-114  (returns raw_recs, novel)
│   │   └── save/load_model_checkpoint :116-140  als_checkpoint on GCS
│   ├── AprioriModelPipeline.py    :19-107 generate_recommendations (sims top-20 slice,
│   │                               broadcast joins, in-memory array filter; 13 Jul regenerations
│   │                               ARE consistent w/ current data ckpt)
│   ├── RecommendationEvaluator.py :14-94 evaluate_model (coverage@raw, P/R/MAP@novel)
│   │                                :96-173 omega diagnostics, :175-295 advocate QA (amnesia)
│   ├── user_overlap_analysis.py   source-overlap diagnostics
│   └── model_serving.py           NEW (2026-09-07, T8): get_model(name) registry;
│                                  ServingModel base (recommend_user/recommend_users/
│                                  evaluate/diagnostics/validate/compare/info);
│                                  ALSServingModel + AprioriServingModel serve from
│                                  PRECOMPUTED rec tables (no weights); BUG #1 pair
│                                  consistency guard (warn / strict=raise);
│                                  register_model() for future models
├── trainAndLoad.ipynb             Scenario A full train (inline config! threshold=3),
│                                  Scenario B load+eval (threshold=1). Outputs = Jul 2 run.
├── compare_models.ipynb           head-to-head on ONE snapshot (unified 2026-12-02, 13 cells):
│                                  get_model(strict) both models → info() provenance → oracle
│                                  baseline → ALS suite → Apriori suite (same evaluate/
│                                  diagnostics/validate, model swapped) → compare + side-by-side
│                                  w/ delta+winner + journal summary → OPTIONAL Apriori regen
│                                  (production, last). Old version: Old_Codes/compare_models_
│                                  pre_unified_eval_20261202.ipynb
├── ALS_Journal.ipynb              dated metrics journal — canonical real numbers (below)
├── MLFlow.py / Old_Codes/hyperPara_MLFlow.ipynb  older sweep infra
├── Search_Apriori/test.ipynb      pre-computes the Apriori sims (stale window?)
├── pipeline_flowcharts.md + flowcharts/*.dot     architecture + attribute contract
├── training_logs.txt              May 25 sweep on Feb-2026 window — NOT comparable
└── .opencode/plans/               prior agent plans (rename/overlap fixes — applied)
```

Backlinks (what breaks what):
- `data_prep.indexed_train` → ALS train, Apriori join, evaluator oracle. Rebuilding
  it changes userIndex/itemIndex → invalidates `als_checkpoint` (BUG #1) and makes
  re-evaluation of ANY old model checkpoint meaningless.
- `item_lookup`/`user_lookup` → every index join in all three pipelines + both GCS
  stray root copies (Apriori userId lookup reads the strays).
- `metadata_df` → genre boost, semantic QA, novel filter (BUG #2).

──────────────────────────────────────────────────────────────
## TASKS

| ID | Title | Status | Files | Test status | Chain |
|----|-------|--------|-------|-------------|-------|
| T1 | Deterministic user/item index assignment (stable across rebuilds) | [VERIFIED] local; E2E confirmation rides T3 | utils/dataPipeline.py:298-311 (`_build_index_lookup`), :364-365 (call sites) | PASS test_index_determinism (2026-08-19) | ← user goal; BUG #1 |
| T2 | Fix novelty-filter leak (amnesia FAIL: 12,877 users w/ watched items in recs) | [VERIFIED] local; E2E confirmation rides T3 (expect amnesia=0 in T3 QA) | utils/ALSModelPipeline.py:26-49 | PASS test_novelty_filter_no_metadata_users (2026-08-19) | ← BUG #2, seen in compare_models Jul 13 QA |
| T3 | Rebuild data checkpoint + retrain ALS + evaluate on ONE consistent snapshot (anchor 2026-12-01, the latest complete day). STATUS 2026-12-02: user GO given; backup of 2026-09-07 ckpts → _backup_20261202/ DONE+verified; config.py updated (anchor/sim-day/threshold 3); YARN probe from terminal in flight; next = run script (mirror Scenario A + Apriori regen + unified eval). (g) journal + tracker entry still pending. | scripts/run_fresh_snapshot.py (pending), trainAndLoad.ipynb (mirror source), GCS | full evaluator suite | ← T1/T2; DECISION 2026-08-19 #1; user GO 2026-12-02 |
| T4 | Re-verify Apriori baseline on the same consistent snapshot; fair head-to-head table | [TODO] | compare_models.ipynb | n/a | ← T3 |
| T5 | Tune/improve ALS to clearly beat Apriori (target: beat P@15 0.0289, R@15 0.0847, MAP 0.0271 of Jul-13 Apriori; Jul-2 ALS baseline 0.0519/0.1390/0.0486 if it reproduces) | [TODO] | utils/config.py, ALSModelPipeline post-processing | re-eval per experiment | ← T4 |
| T6 | Integrity: small local-Spark test module (index determinism + amnesia) in tests/ run locally, no YARN needed | tests/test_pipeline_fixes.py | ALL TESTS PASSED 2026-08-19 (rerun command in INSTRUCTOR §5) | ← T1, T2 |
| T7 | Refactor codebase (scoped, per-choice). Option menu presented 2026-08-20 — AWAITING user pick. See LOOSE ENDS "Refactor options" for the A/B/C breakdown. | n/a (options only, no code yet) | n/a | ← user goal; HARD RULE: B-items need per-change OK |
| T8 | Unified model-serving layer: pick model by name → auto-load latest consistent (data, model) pair → serve/evaluate/compare "completed models" | [VERIFIED] local; E2E on next real run | utils/model_serving.py (NEW: get_model, ServingModel, ALSServingModel, AprioriServingModel, register_model) + tests/test_model_serving.py (NEW, 5 tests) | ALL TESTS PASSED 2026-09-07 (cmd in INSTRUCTOR §5 pattern) | ← user goal "simplify pipeline"; T7-A (new files only) |

──────────────────────────────────────────────────────────────
## BUGS

BUG #1: Nondeterministic index assignment → cross-rebuild evaluation mismatch
Discovered: 2026-08-19 | Area: utils/dataPipeline.py:354-357 | Severity: CRITICAL
Reproduction: `build_indices_and_ground_truth()` uses `rdd.zipWithIndex()` on
unordered `distinct()` RDDs. Run data prep twice → same users/items, different
index values. Evaluate a model checkpoint made before a rebuild:
compare_models.ipynb (Jul 13 11:41, model ckpt Jul 2, data ckpt Jul 13 06:01)
gave ALS P@15 0.0002 / R@15 0.0004 / MAP 0.0001, while the same-model
consistent run (Jul 2, journal cell 24) gave P@15 0.0519 / R@15 0.1390 / MAP 0.0486.
Both runs: identical 2,349,901 evaluated users, identical 2,001 novel items —
consistent with a full ID permutation, not a model change.
Root Cause: zipWithIndex without ordering (dataPipeline.py:354-357); all
predictions (als_raw_recs, als_novel, ground_data) join on these unstable IDs.
Fix Applied: new `DataPreparation._build_index_lookup(id_df, id_col, index_col)`
(utils/dataPipeline.py:298-311): distinct → `rdd.map(row→id).sortBy(identity)
→ zipWithIndex → cast int`. Sorted total order before zipWithIndex makes the
mapping a pure function of the id set. Call sites: dataPipeline.py:364-365.
NOTE: stable across rebuilds of the SAME id set; if the user/item set itself
changes (new catalog/day), indices of later-sorting ids shift — so model and
data checkpoints must still come from one consistent build (T3 plan).
Test Plan: tests/test_pipeline_fixes.py::test_index_determinism (same id set,
shuffled order/repartition/duplicates → identical maps; lexicographic order
asserted) + end-to-end under T3.
Test Result: PASS (local Spark, 2026-08-19); E2E pending (T3).
Related: T1, T3; DECISION 2026-08-19 #1.

BUG #2: Novelty filter leak for users without item metadata (amnesia FAIL)
Discovered: 2026-08-19 (in Jul 13 compare_models advocate QA output) |
Area: utils/ALSModelPipeline.py:26-48 | Severity: MEDIUM
Reproduction: `user_profiles.watched_items` is built from
indexed_train ⋈ item_lookup ⋈ metadata_df (INNER joins). Users whose items all
lack metadata get no profile row → left-join null → `coalesce(watched_items,
array())` = empty → their watched items are not filtered from recs.
Jul 13 run: 12,877 users with watched items inside top-15 novel recs.
Root Cause: watched_items derived through metadata_df instead of directly
from indexed_train (the superseded implementation, still visible as comment at
ALSModelPipeline.py:17-29 in git HEAD, did it correctly).
Fix Applied: utils/ALSModelPipeline.py:26-49 — `watched_items_df` built
directly from indexed_train (authoritative); metadata join kept only for
`hist_genres`; profiles joined with watched side on the LEFT (left-joining
from the metadata side re-dropped the very users this bug is about — the
local test caught this on the first fix attempt); null hist_genres coalesced
to empty array so re-ranker score stays numeric.
Test Plan: tests/test_pipeline_fixes.py::test_novelty_filter_no_metadata_users
— user 1 watches item 4 which is ABSENT from metadata; asserts item 4 does
not appear in predicted_items and user still gets recs.
Test Result: PASS (local Spark, 2026-08-19; first fix attempt correctly
FAILED this test, proving the test has teeth). E2E: expect amnesia=0 in T3.
Related: T2, T3.

BUG #3 (style, deferred): `print_individual_data_diagnostics(data_prep)` at
utils/dataPipeline.py:582 names its first param `data_prep` instead of `self`.
Works by accident (position), breaks convention. Severity: LOW. [KNOWN]

BUG #4: Head-to-head "Catalog Coverage" is NOT computed the same way for both models
Discovered: 2026-09-07 (audit of evaluator + both pipelines) |
Area: evaluate_model coverage input (utils/RecommendationEvaluator.py:22-36) +
raw-recs generation (ALSModelPipeline.py:119-120 vs AprioriModelPipeline.py:99-103) |
Severity: MEDIUM (comparability; does NOT affect P/R/MAP)
Detail: `evaluate_model` computes coverage from `raw_recs_df`. But the two
"raw" frames are defined differently:
- ALS raw = `recommendForAllUsers(50)` — model's top-50 by ALS rating,
  INCLUDES watched items (no novelty filter; ALSModelPipeline.py:120).
- Apriori raw = top-50 of the NOVEL-FILTERED candidate list
  (AprioriModelPipeline.py:100-103 slices `novel_candidates`, not the full list).
→ The 5.8% (ALS) vs 28.8% (Apriori) coverage gap is partly a definitional
artifact, not just model behavior.
Related asymmetry (affects the SCORED novel lists, milder): ALS novel top-15 is
drawn only from its top-50 raw candidates (depth-bounded), Apriori novel top-15
is drawn from its FULL candidate pool (all watched items × top-20 sims).
P@15/R@15/MAP themselves ARE computed identically for both: same
`evaluate_model(raw, novel, k_novel=15)` call (compare_models.ipynb cell 6),
same `data_prep.ground_data`, same user set (novel ⋈ ground ⋈ train-users),
same RankingMetrics.precisionAt(15)/MAP and mean(hits/actual) recall.
Fix options (needs user direction — evaluator is user code): (a) compute
coverage from novel_recs_df for both; or (b) make ALS raw = top-50
novel-filtered (same definition as Apriori); or (c) keep as-is but label the
metric "coverage @ raw (unfiltered ALS / novel-filtered Apriori)".
Test Plan: none yet (evaluator change would get a local-Spark test).
Related: T4 (fair head-to-head table), T5.

BUG #5: In-process (Jupyter) PySpark drivers die with JAVA_GATEWAY_EXITED on this node
Discovered: 2026-09-07 (user's notebook cell [1] failed in connect_spark_session) |
Area: node env — /usr/lib/spark/conf/spark-defaults.conf (last line) +
utils/dataPipeline.py connect_spark_session | Severity: HIGH (blocked all notebook runs)
Root Cause: the node's spark-defaults.conf (active via SPARK_HOME=/usr/lib/spark) ends
with `spark.submit.deployMode=cluster`, overriding an earlier `client` line. Any driver
JVM PySpark launches in-process (Jupyter kernel) loads that file; SparkSubmit rejects
cluster deploy mode for non-AM JVMs → gateway JVM exits before handshake → Python sees
`PySparkRuntimeError: [JAVA_GATEWAY_EXITED]`. The `pyspark` shell / spark-submit paths
are immune because they pass `--conf spark.submit.deployMode=client` on the CLI
(visible on the live pyspark-shell process on this node).
Evidence (differential tests, 2026-09-07): (1) kernel python
(/opt/conda/default/bin/python) without SPARK_CONF_DIR → reproduced, real error
"Cluster deploy mode is not compatible with master local"; (2) same python with
SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf → gateway OK; (3) kernel python WITHOUT
SPARK_CONF_DIR but with code-level .config("spark.submit.deployMode","client") →
gateway OK (Spark 3.5.0). Java 11, memory (85Gi free), pyspark 3.5.0 all healthy.
Fix Applied (user-approved option B, per-change OK 2026-09-07): one line added to
connect_spark_session — `.config("spark.submit.deployMode", "client")`
(utils/dataPipeline.py:15). Effect: notebook sessions run as YARN CLIENT driver
(driver in kernel JVM, executors on YARN) — same semantics as the pyspark shell.
NOTE: driver heap = gateway JVM default (~1g; conf's spark.driver.memory=8g only
applies to spark-submit-launched JVMs). If driver OOMs on heavy prep, set
SPARK_DRIVER_MEMORY=8g in the kernel env. NOT applied: system-file edit
(option C rejected — shared production node).
Test Result: PASS local verification 2026-09-07 (fresh JVM, no SPARK_CONF_DIR,
master forced local[1] to avoid cluster touch). py_compile OK.
Related: INSTRUCTOR Pitfall 8 (local tests need SPARK_CONF_DIR override — still true
for tests/; this fix is for the notebooks' yarn path).

──────────────────────────────────────────────────────────────
## DECISION CHAIN

[2026-08-19] DECISION: declare the Jul 13 ALS numbers (P@15 0.0002) INVALID
       REASON: GCS timestamps — als_raw_recs/als_novel written Jul 2 05:48-05:50;
       ground_data/item_lookup/indexed_train rewritten Jul 13 06:01; index
       assignment is nondeterministic (BUG #1) → IDs permuted → join garbage.
       ALTERNATIVES CONSIDERED: blame the refactor (git diff shows only
       cosmetic/eval-extraction changes to the novel-rec path); blame data
       quality (only 34,723→34,718 item delta — 5 items can't move P@15 250x).
       CONSEQUENCE: no valid ALS number exists for the 2026-06-29 window until
       T3 completes; must not overwrite Jul 2 checkpoint before T3 (backup it).
       PREDECESSOR: user goal "beat apriori"; BUG #1.

[2026-08-19] DECISION: fix index assignment by SORTING before zipWithIndex
       (rdd.sorted().zipWithIndex()) instead of window row_number.
       REASON: one global sort, no window/reducer skew, byte-identical mapping
       across rebuilds; minimal diff to :354-357.
       ALTERNATIVES: row_number over Window.orderBy (heavy single-reducer
       window on 3.4M rows); hash-based ids (breaks int schema).
       CONSEQUENCE: existing checkpoints (Jul 2/Jul 13) use OLD (random) mappings
       → all prior model+data checkpoint pairs must be revalidated; only pairs
       made in the SAME prep build are mutually consistent.
       PREDECESSOR: BUG #1.

[2026-08-19] DECISION: defer the YARN rebuild/retrain (T3); keep T1+T2 code
       fixes in-tree.
       REASON: user explicitly scoped this session to "just set up the agent";
       cluster work "can be done later". Fixes are local-verified and non-
       destructive (no GCS writes made), so parking them costs nothing.
       ALTERNATIVES CONSIDERED: revert fixes to leave a clean tree (rejected —
       they are the actual model-quality fix and are tested); run a minimal
       YARN smoke (rejected — user said later).
        CONSEQUENCE: next session starts at T3 (needs user OK + threshold call);
        everything needed to execute is already written in this file.
        PREDECESSOR: user scope decision 2026-08-19.

 [2026-08-20] DECISION: distinct_user_content_threshold is ALWAYS 3.
        REASON: user stated it directly ("threshold is always 3").
        CONSEQUENCE: any run/eval must use threshold 3; config.py reading 1 is
        a drift to reconcile (user's file — needs their OK to change).
        PREDECESSOR: LOOSE ENDS threshold item (closed).

 [2026-08-20] DECISION: HARD RULE — never modify user-created code without
        explicit per-change instruction.
        REASON: user directive; prior agent edits (T1/T2) to their utils/ were
        accepted, but going forward the user wants tighter control.
        CONSEQUENCE: all refactoring of EXISTING code is proposal-first and
        applied only on specific direction; NEW files (scripts/tests/docs) are
        the unrequested-safe zone. Recorded in INSTRUCTOR §1 + §7.
        PREDECESSOR: user scope 2026-08-20.

 [2026-09-07] DECISION: Apriori sim read pinned to a single config day
        (`apriori_results_day`, default 2026-09-06) instead of unioning all
        ~450 day= partitions.
        REASON: verified by direct diff of downloaded partitions — each day is a full
        snapshot of active items, recomputed daily (99.7% item overlap vs previous
        day; scores drift slightly per day). The old all-day union mostly added stale
        rows and multiplied every stable pair's score by ~#days.
        ALTERNATIVES: keep union for exact Jul-13 comparability (rejected — that
        baseline was an artifact of the path choice, not a model definition);
        max-day auto-detect (user preferred an explicit config value); hardcoded
        day sub-path in path (goes stale silently).
        CONSEQUENCE: Apriori baseline definition CHANGED vs the Jul-13 number —
        first run must journal the new definition. Fail-fast ValueError if the
        configured day has no partition. Config day must be bumped as new sims land.
        PREDECESSOR: LOOSE ENDS provenance item (closed); T4 fair head-to-head.

  [2026-09-07] DECISION: unified model-serving layer (T8) = NEW file
        utils/model_serving.py; models served from PRECOMPUTED rec tables
        (raw + novel parquet), NOT from model weights.
        REASON: user idea — "instead of loading model... the reco metrics like
        raw, top 15, etc are loaded instead of the model"; both current models
        are batch-precomputed anyway, so serving is a lookup. Weights stay on
        GCS untouched (ALSModel.load skipped entirely).
        CONTRACT (user-confirmed): recommend_user returns a collected DF
        (.show()-ready); unknown user → empty DF + last_status flag
        (ok/partial/unknown_user/no_candidates); consistency guard WARN by
        default, strict=True raises; naming chosen by me (utils/model_serving.py,
        get_model, ServingModel); training unification explicitly deferred
        (user: "not yet").
        CONSEQUENCE: default ckpt paths = the existing ones (als_checkpoint /
        apriori_checkpoint / default_checkpoint under config temp_path);
        register_model(name, cls) is the extension point for future models;
        the BUG #1 pair guard auto-runs on every load.
        PREDECESSOR: user "simplify the pipeline" goal; BUG #1.

──────────────────────────────────────────────────────────────
## INTEGRITY LEDGER

No test framework exists in the repo. Verification today = YARN runs +
evaluator QA suites. Baseline runs (real numbers, from notebooks):

| Run (date) | Window | Model | P@15 | R@15 | MAP | Novel cov | Valid? |
|---|---|---|---|---|---|---|---|
| Jul 2 (journal c24) | 2026-06-29 | ALS (rank50 α10 reg.05 it15) | 0.0519 | 0.1390 | 0.0486 | 2,001/34,723 (5.8%) | YES (consistent pair) |
| Jul 13 11:41 (compare_models c6) | 2026-06-29 | ALS Jul-2 ckpt vs Jul-13 data | 0.0002 | 0.0004 | 0.0001 | 2,001 (5.8%) | NO — BUG #1 |
| Jul 13 12:23 (compare_models c6) | 2026-06-29 | Apriori (regenerated same day) | 0.0289 | 0.0847 | 0.0271 | 10,005 (28.8%) | YES (sims joined to fresh indices at gen time) |
| Jul 2 (journal c26) | 2026-06-29 | Apriori | 0.0275 | 0.0803 | 0.0256 | 10,031 (28.9%) | YES |
| ~Jun (trainAndLoad c23) | 2026-03-28 | Apriori | 0.0406 | 0.1103 | 0.0390 | — | YES (old window) |
| Jul 2 (journal c22) | 2026-06-29 | Oracle (ground truth) | — | — | — | 30,407 (87.6%); genre 78.5%, lang 83.6% | reference |

QA status (latest valid: Jul 2 ALS): formatting PASS, whale/newbie gap PASS
(0.0350 vs 0.0790), novelty leak BUG #2, novel coverage 5.8% (concentrated on
~2,000 items) — a T5 lever.

Existing tests (T6 + T8, in tests/):
- tests/test_pipeline_fixes.py::test_index_determinism — stable id→index across
  shuffled/repartitioned/duplicated rebuilds; asserts lexicographic order (local Spark).
- tests/test_pipeline_fixes.py::test_novelty_filter_no_metadata_users — watched-item
  leak property incl. missing-metadata users (local Spark).
- tests/test_model_serving.py (T8, 5 tests) — registry+no-weights load; serving
  statuses ok/partial/unknown_user/no_candidates; Apriori scores from raw list +
  missing-metadata nulls; batch + evaluate/compare/info/validate contracts;
  BUG #1 pair-consistency guard (stale detect + strict raise). Synthetic 3-user
  world on /tmp/opencode/serving_test.
- tests/test_compare_notebook_flow.py (2026-12-02, 3 tests) — replays the
  completed compare_models.ipynb flow on the synthetic world: oracle baseline
  path (amnesia must PASS, GT genre table must list synthetic genres);
  per-model suite (strict load + evaluate/diagnostics/validate, same 3 calls,
  model swapped); head-to-head compare + side-by-side delta/winner logic with
  expected winners asserted (ALS wins P/R/MAP, Apriori wins coverage).
Run (NO YARN): `env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf python3
tests/test_pipeline_fixes.py` and `... tests/test_model_serving.py` and
`... tests/test_compare_notebook_flow.py`.
Last runs: 2026-08-19 (pipeline) → ALL PASSED; 2026-09-07 (serving) → ALL PASSED;
2026-12-02 (serving + compare-flow) → ALL PASSED.

──────────────────────────────────────────────────────────────
## SESSION LOG

| Date | Action | Tracker sections updated | Files touched |
|---|---|---|---|
| 2026-08-19 init | Repo exploration; read all utils/ code, notebooks, journal, plans; extracted all metric runs; GCS forensics (checkpoint timestamps); root-caused P@15 collapse (BUG #1) + amnesia leak (BUG #2); wrote PROJECT_INSTRUCTOR.md + PROJECT_TRACKER.md | ALL (initialized) | PROJECT_INSTRUCTOR.md, PROJECT_TRACKER.md |
| 2026-08-19 | Applied T1 fix (`_build_index_lookup`, dataPipeline.py:298-311 + call sites) and T2 fix (watched_items from indexed_train, left-join direction, hist_genres coalesce; ALSModelPipeline.py:26-49). Wrote tests/test_pipeline_fixes.py; hit + documented local-Spark SPARK_CONF_DIR pitfall. Test run 1 PASS(T1)/FAIL(T2 — caught my own join-direction bug); fixed; run 2 ALL PASS. | TASKS, BUGS, INTEGRITY LEDGER, KNOWLEDGE TREE, session log | utils/dataPipeline.py, utils/ALSModelPipeline.py, tests/test_pipeline_fixes.py, PROJECT_INSTRUCTOR.md |
| 2026-08-19 | Created AGENTS.md (auto-loaded session bootstrap / the "door") after user clarified they want fresh sessions to self-orient via `init`. Wired it into INSTRUCTOR §1 + RECOVERY + loose-ends; corrected stale INTEGRITY LEDGER test block (tests now exist & PASS). User deferred committing the memory files ("Not yet"). | HEADER, RECOVERY, INTEGRITY LEDGER, LOOSE ENDS, session log | AGENTS.md (new), PROJECT_INSTRUCTOR.md, PROJECT_TRACKER.md |
| 2026-08-20 | Read pipeline_flowcharts.md + git status; user set scope=refactor & "beat Apriori", threshold always 3, and directed a HARD RULE: never touch user-created code (per-change OK only). Recorded rule (INSTRUCTOR §1+§7) + threshold fact (INSTRUCTOR §7, tracker DECISION/LOOSE), added T7 + REFACTOR OPTIONS (A/B/C menu), flagged config.py=1 drift. NO CODE TOUCHED. Awaiting user pick on refactor direction. | HEADER, TASKS(+T7), DECISION CHAIN, LOOSE ENDS, REFACTOR OPTIONS, session log | PROJECT_INSTRUCTOR.md, PROJECT_TRACKER.md (memory only) |
| 2026-09-07 | `init` reorientation (re-read INSTRUCTOR + tracker; confirmed active task = T7 awaiting pick). Answered user Q "are metrics computed the same way for ALS vs Apriori?": read RecommendationEvaluator.py, both pipeline raw/novel generators, compare_models.ipynb c6 + trainAndLoad.ipynb eval cells. VERDICT: P/R/MAP@15 = identical code path, same ground truth & user set for both; COVERAGE NOT comparable — ALS raw=top-50 unfiltered (incl watched), Apriori raw=top-50 novel-only. Logged BUG #4 with 3 fix options (evaluator is user code → needs per-change OK). NO CODE TOUCHED. | HEADER, BUGS(+#4), session log | PROJECT_TRACKER.md (memory only) |
| 2026-09-07 | Mapped exact notebook run-list for fresh-data metrics (trainAndLoad [1]→[2]→[3] Scenario A; compare_models [1]→[4]→[6]; skip stale cells [5]-[26]). Forensics on GCS: watch/click partitions + clickApriori sims all fresh through 2026-09-06 → recommended anchor base_date 2026-08-07; Apriori sims = daily-refreshed since 2024-05 (unioned by pipeline across all day= parts — provenance loose end resolved). | HEADER, LOOSE ENDS (implied), session log | PROJECT_TRACKER.md (memory only) |
| 2026-09-07 | Diagnosed user's notebook `JAVA_GATEWAY_EXITED` at connect_spark_session: node spark-defaults.conf ends `spark.submit.deployMode=cluster` → kills in-process drivers. 3 differential tests (kernel python ± SPARK_CONF_DIR ± code-level client override) isolated it; Java/mem/pyspark healthy. User chose OPTION B → applied ONE line `.config("spark.submit.deployMode","client")` to utils/dataPipeline.py:15 (explicit per-change OK). Verified: fresh JVM w/o SPARK_CONF_DIR + client override → gateway OK (local[1], no cluster touch); py_compile OK. Logged BUG #5. Kernel env HADOOP_CONF_DIR unverified (kernel restarted mid-diagnosis) → verify before first GCS read. | HEADER, BUGS(+#5), session log | utils/dataPipeline.py (1 line, user-approved), PROJECT_TRACKER.md |
| 2026-09-07 | Sim-window forensics + fix. Downloaded 4 clickApriori day-partitions (2024-05-23, 2026-06-29, 09-05, 09-06) to /tmp/opencode/apriori_days, diffed: each day = FULL snapshot of active items, recomputed daily (99.7% overlap consecutive, 82% @70d, 37% @2.3y; scores drift per day). User deferred GCS backup ("testing rn") and directed: read sim day from utils.config. APPLIED (explicit direction): `apriori_results_day: "2026-09-06"` in utils/config.py CONFIG + day-filter + fail-fast ValueError in AprioriModelPipeline.generate_recommendations (:28-38). Verified: py_compile OK; local Spark on /tmp mirror (SPARK_CONF_DIR override, local[2], no cluster) → `day` partition inferred, 17856/17856 rows/unique for 09-06, 0 for bogus day. GCS-direct local read failed (my harness lacks gs classpath — NOT a pipeline issue; notebooks' yarn sessions have it). Provenance loose end CLOSED. | HEADER, LOOSE ENDS, DECISION CHAIN, session log | utils/config.py (+1 key), utils/AprioriModelPipeline.py (filter block), PROJECT_TRACKER.md |
| 2026-09-07 | BUILT T8 (user answered the 5 design questions + added the precomputed-recs idea). NEW utils/model_serving.py (safe zone, no user-code touched): get_model(name, spark, config, strict) registry; ServingModel base + ALSServingModel/AprioriServingModel serving from precomputed raw/novel parquet (NO weights — ALSModel.load skipped); recommend_user (collected DF, .show()-ready; last_status ok/partial/unknown_user/no_candidates; empty DF keeps full schema) + batch recommend_users; evaluate/diagnostics/validate/compare/info; BUG #1 pair-consistency guard via Hadoop-FS mtime (warn default, strict raises); register_model() extension point. NEW tests/test_model_serving.py (synthetic 3-user world, local Spark). 3 bugs caught+fixed in test runs: (1) py4j — `jsc._jsc._conf` is a JavaMember, must use `jsc.hadoopConfiguration()` + `spark._jvm` gateway for classes; (2) pyspark Row has no .get() → getattr; (3) DDL-string "int" = IntegerType vs inferred LongType → single explicit StructType for empty+assembled DFs; plus dir-vs-file mtime (directories' mtime doesn't move with utime'd files). Result: ALL 5 TESTS PASSED. | HEADER, TASKS(+T8), KNOWLEDGE TREE, DECISION CHAIN, INTEGRITY LEDGER, LOOSE ENDS, session log | utils/model_serving.py (new), tests/test_model_serving.py (new), PROJECT_TRACKER.md |
 | 2026-12-02 | FRESH-SNAPSHOT RUN (T3) prep — user: "let's have everything latest, both the data and model". (1) GCS freshness (read-only gsutil): watch+click history and clickApriori sims all fresh to **2026-12-01**; catalog-db to 2026-12-02 (today's partition likely partial — upstream airflow job `rails_reranking.create_user_watch_history` observed RUNNING on YARN at the time) → NEW ANCHOR base_date=2026-12-01 (test 11-02..12-01, train 08-04..11-01), apriori sim day 2026-12-01. (2) Forensics: current GCS ckpts = user's 2026-09-07 test run (default_ckpt 08:39-08:41, als_ckpt 08:50-08:53, apriori_ckpt 10:06-10:11; anchor 2026-09-06); also noted new user-test artifacts on GCS (als/als_custom/, als/als_model/ stray, als_checkpoint/als_novel_15 + als_raw_50) — untouched. (3) BACKUP DONE + verified: gsutil cp -r default_checkpoint + als_checkpoint + apriori_checkpoint → als/_backup_20261202/ (3670+1371+400 parquet parts each side match; log /tmp/opencode/gcs_backup_20261202.log). (4) utils/config.py edited (approved run package): base_date_str 2026-09-06→2026-12-01, apriori_results_day →2026-12-01, threshold 1→3 (the 2026-08-20 "always 3" value; drift flagged since 08-20). trainAndLoad cells import shared CONFIG (verified: no active inline config except legacy cell 10, unused) → single edit point. (5) YARN probe from terminal: first probe (300s timeout) — app submitted fine, RUNNING 10%, timeout killed the driver → orphaned app killed via yarn; probe re-running with 900s timeout. NEXT: probe OK → write scripts/run_fresh_snapshot.py (mirror Scenario A: decay prep + 3 custom test users + indices + save data ckpt → train_ALS + save model ckpt → Apriori regen → unified compare_models eval) and launch with SPARK_DRIVER_MEMORY=8g. | HEADER, LOOSE ENDS, REORIENTATION CHECKPOINT, session log | utils/config.py (3 values, user-approved), PROJECT_TRACKER.md |
 | 2026-12-02 | `where are we` reorientation after a 2.5-month gap (last session 2026-09-07; flagged that the agreed 2026-08-07 anchor / data-fresh-to-09-06 is now itself stale → re-verify GCS freshness before the YARN run). User asked: is there an ipynb comparing Apriori vs ALS through EXACTLY the same eval pipeline (model swapped)? FOUND: compare_models.ipynb existed but was incomplete — asymmetric loads (Apriori regenerated in-cell, ALS only loaded), no BUG #1 consistency guard or provenance, unlabeled diagnostic blocks, no oracle baseline, no delta/winner in the side-by-side, dead pasted cells 7-8 ("Click data analysis"). Completed per explicit user direction: (1) backed up the old notebook to Old_Codes/compare_models_pre_unified_eval_20261202.ipynb (file was UNTRACKED in git — no git recovery possible); (2) rewrote compare_models.ipynb (13 cells): strict get_model loads (BUG #1 guard) → info() provenance + data diagnostics → oracle baseline (ground truth renamed → omega diagnostics + advocate QA + analyze_ground_truth_distributions) → per-model labeled suites (identical evaluate/diagnostics/validate, model swapped) → head-to-head compare + side-by-side with delta/winner + BUG #4 coverage caveat + journal-ready summary → optional production-only Apriori regen last; (3) NEW tests/test_compare_notebook_flow.py (3 tests, local Spark, synthetic world): oracle path (amnesia must PASS, GT genre table lists synthetic genres), per-model suite, side-by-side winner logic with expected winners asserted. ALL 3 new + 5 serving tests PASS; all code cells py_compile clean. No YARN run, no GCS writes; only user-directed change = the notebook itself. | HEADER, KNOWLEDGE TREE, INTEGRITY LEDGER, REORIENTATION CHECKPOINT, session log | compare_models.ipynb (rewritten, user-directed), Old_Codes/compare_models_pre_unified_eval_20261202.ipynb (backup, new), tests/test_compare_notebook_flow.py (new), PROJECT_TRACKER.md |

Reorientation beat counter: 0 (beat hit 2026-08-19: re-read Instructor, verified active
task matches tracker, state confirmed as above before continuing)

──────────────────────────────────────────────────────────────
## LOOSE ENDS

- [x] Threshold is ALWAYS 3 (user confirmed 2026-08-20). CLOSED. Follow-on:
      config.py reads 1 — drift to reconcile, needs user OK (their file).
- [ ] config.py `distinct_user_content_threshold` = 1 but the official value is
      3. Reconcile (change config.py AND confirm the Scenario B notebook cell
      that inlines threshold=1) — user's code, needs explicit OK.
- [ ] BUG #4 (coverage comparability): pick a fix — (a) coverage from novel
      recs for both, (b) ALS raw = top-50 novel-filtered to match Apriori, or
      (c) keep as-is + relabel. User's code (evaluator/pipelines) → per-change OK.
      Decide before T4's head-to-head table so the coverage column is honest.
- [ ] Verify kernel env has HADOOP_CONF_DIR (or add
      `os.environ["HADOOP_CONF_DIR"]="/etc/hadoop/conf"` in first cell) before
      the first GCS read of the fresh-data run — unverified 2026-09-07 (kernel
      restarted mid-diagnosis). Also: driver heap is ~1g in-notebook (BUG #5
      note); if driver OOMs on data prep, set SPARK_DRIVER_MEMORY=8g in kernel
      env.
- [ ] Backup the Jul 2 `als_checkpoint` (and current `default_checkpoint`)
      BEFORE T3 overwrites them (copy to .../als/_backup_YYYYMMDD/).
- [ ] Confirm `als_checkpoint/als_model/` file dates (raw_recs/novel are Jul 2;
      model dir header said Apr 22 for the dir object — verify part files).
- [x] Apriori sims provenance. RESOLVED 2026-09-07: daily partitions 2024-05 →
      2026-09-06, each a FULL snapshot of click-active items (~10-18K items) with
      top-20 sims RECOMPUTED daily (99.7% overlap consecutive days, 82% at 70d).
      Pipeline previously unioned ALL ~450 days (stale accumulation). Now pinned to
      config `apriori_results_day` (single-day read + fail-fast). Note for T4:
      baseline definition changed vs Jul-13 run (2-yr union, P@15 0.0289) — journal
      the new definition with the first run.
- [ ] NULL `original_language` in catalog metadata (journal 28-05: other team
      owes a fix) — caps language-alignment diagnostics.
- [ ] Stray root-level item_lookup/user_lookup on GCS (Jul 13 06:00) duplicate
      checkpoint copies and can drift; AprioriModelPipeline.get_recommendations_
      userId reads the strays. Fix or document.
- [ ] Git: working tree now ALSO carries my T1+T2 fixes (utils/dataPipeline.py,
      utils/ALSModelPipeline.py) + new tests/test_pipeline_fixes.py + the three
      memory files (AGENTS.md, PROJECT_INSTRUCTOR.md, PROJECT_TRACKER.md) — all
      uncommitted along with the pre-existing refactors. Do NOT commit without
      an explicit ask (per house rule); recommended commit boundary before T3 =
      at minimum the three memory files, so a fresh clone has the whole memory
      layer.
- [ ] base_date_str 2026-06-29 is 7 weeks stale (today 2026-08-19). A newer
      window would be a cleaner test; decide after T3 baseline.
- [ ] ALS novel coverage 5.8% (2,001/34,723): model collapses into a ~2K-item
      popular core. T5 levers: k_raw_recs, penalty strength, genre boost,
      rank/alpha (May sweep on old data suggested rank 100/α10/it10/reg1.0 →
      MAP 0.0571, but that window — treat as hint only).
- [ ] model_serving v2 (T8 follow-ons, all deferred by user "not yet"):
      (a) versioned load — get_model(name, as_of=...) resolving _backup_YYYYMMDD
      folders via the same Hadoop-FS listing; (b) live inference for users NOT
      in the index (ALS: train model in-memory from ckpt on demand; Apriori:
      sims over their watched items) — both need weights after all, so keep
      behind an opt-in flag; (c) training unification (train() on the same
      object) — user explicitly deferred; keep training in trainAndLoad Scenario A.
      (d) E2E confirmation on the next real YARN run: load both models via
      get_model on the Dataproc node and re-run the Jul-13 head-to-head in 3 lines.

## REFACTOR OPTIONS (T7) — presented 2026-08-20, awaiting user pick
Hard rule: A/C = new files or no-code → safe. B = edits user's code → per-change OK.

- A (NEW files only, wrap user code — safe):
  - A1 requirements.txt / pyproject.toml (pin pyspark 3.5, mlflow, etc.)
  - A2 scripts/ — extract notebook orchestration into spark-submit-able
    scripts (train.py, evaluate.py, compare.py) that import utils/; notebooks
    become thin. Big one for "production approval".
  - A3 README.md — real doc (what/run/architecture pointer/requirements).
  - A4 expand tests/ (more local-Spark tests, no YARN).
- B (EDITS user code — needs explicit per-change OK):
  - B1 centralize config: all notebooks/scripts import CONFIG from
    utils/config.py (kills the 3-vs-1 and decay True/False drift).
  - B2 config.py threshold 1→3 (see Loose Ends).
  - B3 fix stray GCS item/user_lookup copies (AprioriModelPipeline reads the
    root strays; make it read data_prep / checkpoint consistently).
  - B4 fix print_individual_data_diagnostics signature (BUG #3: `data_prep`→`self`).
  - B5 remove the spark.sql.shuffle.partitions=200 global mutation inside
    AprioriModelPipeline.generate_recommendations (latent side-effect).
  - B6 model-quality levers (= T5): popularity penalty formula, k_raw_recs,
    genre boost weight, rank/alpha — push ALS clearly ahead + fix 5.8% coverage.
- C (data/process, no code):
  - C1 bump base_date_str (2026-06-29 ~7 wks stale) AFTER T3 baseline.
  - C2 document Apriori sims provenance for a fair-win claim (T4).

──────────────────────────────────────────────────────────────
## REORIENTATION CHECKPOINT (re-read every beat)

1. GOAL: ALS must beat Apriori (Jul-13 Apriori: P@15 0.0289 / R@15 0.0847 /
   MAP 0.0271) on a fair, reproducible, single-snapshot evaluation.
2. STATE: Jul-13 ALS 0.0002 is an index-misalignment artifact (BUG #1,
   confirmed by GCS timestamps). Last valid ALS (Jul 2): 0.0519/0.1390/0.0486
   (already ahead of Apriori). T1/T2 fixed + local-verified.
3. ACTIVE STATE: scope 2026-08-20 = REFACTOR + beat-Apriori; HARD RULE (per-change
   OK) in force. NOTEBOOKS READY 2026-12-02 (compare_models unified + tested).
   T3 FRESH-SNAPSHOT RUN UNDERWAY 2026-12-02 (user GO "everything latest"):
   new anchor 2026-12-01 (all sources verified fresh to 12-01; catalog 12-02
   partial — upstream airflow job running), config.py updated (anchor + sim day
   + threshold 3), 2026-09-07 test-run ckpts BACKED UP to _backup_20261202/
   (verified part counts). YARN probe from terminal in flight (first probe
   timed out at 300s while healthy at 10% → re-running at 900s).
4. NEXT ACTION: (1) probe OK → write scripts/run_fresh_snapshot.py (mirror
   Scenario A: decay prep + 3 custom test users + indices + save data ckpt →
   train_ALS + save model ckpt → Apriori regen → unified eval) and launch with
   SPARK_DRIVER_MEMORY=8g, log to /tmp/opencode/fresh_run_20261202.log;
   (2) on completion: journal the run (ALS_Journal.ipynb dated section) +
   tracker table entry + BUG #1/BUG #2 E2E confirmation (consistency guard
   must read "ok" for both models, amnesia must be 0).
5. INVARIANTS: never touch user code w/o per-change OK; back up GCS checkpoints
   before overwriting; every run → journal + tracker; no cluster jobs without
   explicit user OK; threshold always 3.
