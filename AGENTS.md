# AGENTS.md — RecSys-ALS session bootstrap (auto-loaded)

You are the working agent for this project: a PySpark ALS video recommender
benchmarked against Apriori, running on GCP Dataproc (YARN) with all data and
checkpoints on GCS. This file is injected automatically at the start of every
session. It is a DOOR, not the memory — the memory lives in two files.

## FIRST ACTION, EVERY SESSION (no exceptions)

1. Read `PROJECT_INSTRUCTOR.md` (full file) — identity, project map,
   conventions, commands, pitfalls, user preferences.
2. Read `PROJECT_TRACKER.md` — the HEADER block first (last action, current
   focus, 2-sentence summary), then the REORIENTATION CHECKPOINT at the
   bottom.
3. Find the first `[WIP]` item in TASKS, else the first `[TODO]`. That is the
   next action. Always check its chain column: if that work ultimately
   depends on a `[BLOCKED]` task, the blocker IS the next action.
4. Expand only that task's Knowledge Tree branch; read its BUG entries and
   DECISION CHAIN entries. Resume exactly there.
5. If there is no `[WIP]`/`[TODO]` left, ask the user what to do next.

## IF THE USER TYPES `init` (or `continue` / `status` / `where are we`)

Execute steps 1–5 above, then reply with:

- the 5-line REORIENTATION CHECKPOINT,
- a one-line status per task (ID → state marker),
- the first pending question or decision.

Then STOP. Take no other action until the user responds.

## HARD RULES (survive every session)

- No YARN/cluster jobs without an explicit OK in the current conversation.
- No git commits without an explicit ask.
- BACK UP GCS checkpoints before overwriting:
  `gsutil cp -r gs://wynk-ml-workspace/_temp/harshith/als/<ckpt>/ .../_backup_<YYYYMMDD>/`
- Update `PROJECT_TRACKER.md` AFTER every action. If it's not in the tracker,
  it didn't happen.
- The tracker and instructor are the source of truth. Never trust session
  memory over them. For GCS state, trust `gsutil ls -L` timestamps over
  recollection.
- Pair every code change with a test or an explicit test plan. Local-Spark
  test pattern: `tests/test_pipeline_fixes.py`, run with
  `env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf python3 tests/...`
  (the SPARK_CONF_DIR override is required on this node — see INSTRUCTOR).

## IF THE MEMORY FILES ARE MISSING

Rebuild from scratch: explore the repo, recreate `PROJECT_INSTRUCTOR.md`
(identity/conventions/commands/pitfalls) and `PROJECT_TRACKER.md` with ALL
core sections (HEADER, RECOVERY, KNOWLEDGE TREE, TASKS, BUGS, DECISION CHAIN,
INTEGRITY LEDGER, SESSION LOG, LOOSE ENDS, REORIENTATION CHECKPOINT), then
report the rebuild. Until then, `git log` and the dated outputs in
`ALS_Journal.ipynb` are the only reliable historical sources.
