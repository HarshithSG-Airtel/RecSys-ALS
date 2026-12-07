# T5 Experiment Tracker — ALS vs Apriori (beat the bar, snapshot 2026-12-01)

**Created 2026-12-04 at user request** so experiment/run detail does not
bloat `PROJECT_TRACKER.md`. That file keeps project-level state, gates, and
a pointer here.

- **Project source of truth:** `PROJECT_TRACKER.md` (INTEGRITY LEDGER =
  valid run numbers).
- **Research basis:** `T5_RESEARCH_20261204.md` — §8 analysis method
  (retrieval×ranking decomposition), §9 KPI suite, §10 design question,
  §11 corrections/provenance.
- **Raw run numbers live in:** per-run logs + `ALS_Journal.ipynb` dated
  sections (pending explicit user OK per hard rule — user notebook).

## STATUS

- **Last action:** (2026-12-06, J6/RR) **J6 re-rank ablation + dedup grid — FULL RUN #5 COMPLETE (EXIT=0, wall 32.6 min) — J6 DONE.** All computation gates PASS (deterministic: runs #3/#4/#5 identical): SANITY prod/g015/doff = 0.0321/0.0989/0.0319 (exact ledger); dup prod/doff = 96,217 exact; top-1 vs saved als_novel 100.0000% order-aware (positional 99.9785% = E1 collect_list artifact cap); pool-order R@15 x-set 0.1149 (Δ4.1e-4 vs E0 0.1153); reach@100 x-set 0.2760 (Δ2.9e-5 vs E0); BF pure-Python 100k-user 4 corners PASS; coverage@raw 0.0866; short=0, amnesia=0 ×16. GCS: all 16×14 parts = 224 objects uploaded to rr_t5_*/ (als_novel schema) + script object-level verify PASS + read-back PASS; INDEPENDENT audit outside the script: 224/224 remote==local, 0 mismatches, 0 extra, MD5 spot-check part-00000 ×16 folders = 16/16. Bug 26 (gsutil, upload-side, 3 sub-bugs): empty-prefix exit-1 tolerated by pre-check only; BARE urls are exact-name lookups not prefix scans (old pre-check = silent no-op safety hole → wildcard + -r, abort path live-tested); `ls -L -r` emits metadata blocks not "SIZE URI" lines (parser rewritten, unit-verified on live output). **FINAL GRID (eval set G = 2,357,466; P/R/MAP):** off/goff/doff 0.0378/0.1149/0.0398 ← BEST overall, beats Apriori bar 0.0359/0.1117/0.0367 on ALL THREE (Δ +0.0019/+0.0032/+0.0031); off/goff/don 0.0371/0.1153/0.0385 (best R; +0.0036 vs bar); off/g075/don 0.0356/0.1118/0.0357 (only other R-beater); prod/g015/doff 0.0321/0.0989/0.0319 (= production). **VERDICT:** (1) the production penalty+genre re-rank costs 0.0160 R@15 (pool-order off/goff/doff 0.1149 → prod 0.0989) — E0's −0.0164 prediction CONFIRMED; splitting: penalty removal ≈ +0.0076, genre-off removal ≈ +0.0084 (≈symmetric); (2) genre strength monotone: 0.075 → 0.15 → 0.3 strictly worse on R (boost hurts; more so with penalty on); (3) dedup arm (BUG #7) = **+0.0005 mean ΔR across all 8 combos** (uniform +0.0004/+0.0005; E0's ~+0.0020 estimate was ~4× high — mechanism still real: 130 fan-out items, max 5 meta rows, dup users prod/g015 96,217 → don 0) but P@15/MAP drop slightly under dedup (R recovers because a deduped slot's freed rank is refilled by the next pool item, which is mostly a miss at rank ≤15; the gain is slot-reuse at the margin); (4) off/goff/doff is the first ALS variant to beat the Apriori bar on P, R, AND MAP simultaneously — via removing the re-rank, NOT the pool (E1: k-invariant top-15). Dedup stays an EXPERIMENTAL arm — permanent ALSModelPipeline.py fix = separate user decision pending review of these results. Artifacts: /tmp/opencode/t5_reports/rank_results.md + rank_grid.csv (16 rows) + rank_strata.csv (48 rows); GCS gs://wynk-ml-workspace/_temp/harshith/als/rr_t5_*/ (224 objects); log /tmp/opencode/t5_rr_local.log (run #5; run #4 pre-clear ls -L snapshot at /tmp/opencode/rr_t5_gcs_lsL.txt).
- **Prev last action:** (2026-12-06, J2/E1) **J2/E1 k_raw sweep — FULL RUN #5 COMPLETE — E1 DONE.** (full history below in the J2-E1 run-log cell): top-15 KPIs do NOT move with k_raw (Δ ≤ 4e-5 vs production; novelty-filtered top-15 fully determined inside the top-100 prefix); deeper raw pools buy retrieval headroom only (reach 0.2760 → 0.5118 = +86%, cov@raw 8.66% → 28.54%; k500 ≡ k1000 byte-identical md5 2053a09c…); final P/R/MAP 0.032127/0.098863/0.031898 (Δ vs prod ≤ 3.7e-5); all 3 GCS tables REUSE-verified byte-identical + read-back; R@15 sweep anomaly root-caused (KPIAcc weighted-mean vs MLlib equal-weight mean; fixed + unit-tested) and fixed. The top-15 Apriori gap is a re-rank problem, not a pool-depth problem → fed J6 (this beat).
- **Prev last action:** (2026-12-06) USER APPROVED re-rank audit + BUG #7 dedup "as an experiment" → **J6 (RR grid) launched** (ses_db3939bccffdHuRzgoRZi8LptI): penalty{prod,off} × genre{off,0.075,0.15,0.3} × dedup{off,on} = 16 variants on the SAVED als_raw_recs (k_raw=100, no retrain, no product pass — saved ratings verified = factor product by E0); sanity = prod/prod/dedup-off reproduces 0.0321/0.0989/0.0319 exactly + dup count ≈96,217±1%; dedup arm expected ≈+0.0020 R@15; writes rr_t5_*/ only; dedup stays an experimental arm — no permanent user-code change until results reviewed. **INFRA INCIDENT + RETRY:** model-server ECONNREFUSED killed both prior subagent sessions (J2/J5) — nothing lost (scripts complete + on disk; ENS fully smoke-verified 9× with latest RUN_COMPLETE green; E1 script compiles, catalog downloaded, no smoke yet; GCS targets still empty) → **J2 relaunched** (ses_db3939bccffeZHpI1NSJoMYe70: smoke → full) + **J5 relaunched** (ses_db3939bcdffeM0Y8x442p13Sut: full run only). All three local-first deterministic, standing guard rule, own folders. GCS directory listings flaky same day (server issues) — object-level ops fine; GCS write verification done at file level.
- **Prev last action:** (2026-12-04) **E0 COMPLETE** (full scale, deterministic local compute from md5-verified GCS mirror; sanity 8/8 exact; independent brute-force cross-check deltas ≤1e-3). DECISIVE FINDINGS: (1) truncation = binding constraint — ALS Reach@100 0.2760 is only 53.9% of Reach@1000 0.5118 (+86% ceiling headroom); saved pool wastes ~11 slots on watched items; (2) R@15 decomposition: ALS pool-order R@15 0.1153 BEATS Apriori 0.1117 — the production penalty+genre re-rank costs −0.0164 (14% rel.) and creates the entire +0.0128 production gap; (3) hybrid structurally supported: union reach +0.0386, Spearman 0.2774, mutually-exclusive truth hits 20.6%/39.5%; (4) whales hit hardest (40.9% of deep ceiling at @100; Apriori beats ALS in whale pool-order R@15); (5) niche reach ALS ≈0 at all depths (popularity engine — E3 question); NEW defect: als_novel duplicate slots (96,217 users, ≤3×; −0.0020 R@15) → flagged BUG #7 candidate (user code → per-change OK). **J2 (E1 k_raw sweep) + J5 (ENS ensemble) LAUNCHED** as background subagents (J2 ses_dbca9a307ffewRvXo1M5fvGjrb, J5 ses_dbca9a307ffd1gLL7tE3tqB0Va) — both local-first deterministic from the md5-verified e0_mirror, guard-hardened per standing rule, own ckpt folders only (als_t5_e1_k{K}/, ens_t5_*/); J3 (E3 grid) stays queued behind the E1 winner (its k_raw input). RE-RANK AUDIT (new, cheapest + largest k=15 lever per E0: −0.0164 R@15) = PENDING USER OK. NOTE: the prior beat's "LAUNCHED" line was recorded before the subagent calls actually executed (session checkpointed) — launch is real as of this beat.
- **Prev last action:** (2026-12-04, beat 2) GO given by user: "do till phase 3, and
  the other experiments using subagents and report back your findings" →
  executed: J1 (E0) + J4 (LFM) launched, J4 complete, J1 complete (see above).
  **KPI suite status per user:** recorded but **NOT to be used for decisions**
  until the user has read and understood it
  ("these are too many… let's just record them too but not base our decisions
  on them yet").
- **Current focus:** J6 (RR) COMPLETE + reported to user (2026-12-06):
  re-rank ablation grid done — best cell off/goff/doff
  0.0378/0.1149/0.0398 beats the Apriori bar 0.0359/0.1117/0.0367 on
  ALL THREE metrics; prod penalty+genre re-rank costs −0.0160 R@15
  (E0 prediction confirmed); dedup arm +0.0005 mean ΔR (uniform, below
  E0's ~+0.0020 estimate); dedup stays an EXPERIMENTAL arm pending user
  review of results (permanent ALSModelPipeline.py fix = separate
  decision). J2 (E1) COMPLETE earlier today (k_raw does NOT move
  top-15, Δ ≤ 4e-5; deeper pools = retrieval headroom only, reach
  0.4014/0.4522/0.5118). **ALL RUNS COMPLETE** (2026-12-07 ~07:00 UTC). J5/ENS attempt-6 green
  end-to-end (RUN_COMPLETE EXIT=0, 125.1 min; sanity 8/8 exact;
  recon order 100.0000%; QA 0/0/0; in-run GCS VERIFY PASS + parent
  file-level re-count 16/16 parts, md5+size; cross-checks PASS at 2k
  ≤1.2e-16 and 100k max 9.4e-7) — FINAL: rrf 0.0414/0.1267/0.0446,
  w05 0.0387/0.1201/0.0421, w07 0.0384/0.1190/0.0419, w09
  0.0376/0.1167/0.0398 vs Ap prod 0.0359/0.1117/0.0367 → all 4 beat
  Apriori on P/R/MAP. Consolidated beat-Apriori recommendation
  reported to user (merge = lead; re-rank removal = second; dedup =
  small correctness fix). AWAITING USER per-change decisions. J3/E3
  retrain grid downgraded LOW priority (root cause = re-rank +
  coverage, not training). Then J3 (E3 grid;
  k_raw default 100 per E1 k-invariance). User review pending on: E0
  findings, E1 verdict, J6 results, ENS results, KPI suite.
- **Success bar (unchanged):** beat Apriori P@15 0.0359 / R@15 0.1117 / MAP
  0.0367 on the same 2026-12-01 snapshot, same unified eval code path,
  intersection user set — CORRECTED by E0: true intersection = 2,355,877
  (the ledger's 2,662,714 note was the min of the two model user-sets;
  PROJECT_TRACKER.md to be corrected). Coverage column stays labeled per D3
  until fixed.
- **Execution policy:** max 2 concurrent YARN jobs (cluster shared; 12-02
  resume run = 8.6 min wall; MLFlow.py precedent = 4-way parallel train).
  Node runs jobs in client mode (spark.master=yarn default conf); local
  smoke tests use SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf (recreated
  2026-12-04). Reports land in /tmp/opencode/t5_reports/.
- **INCIDENT NOTE (integrity):** agent made two read-only HTTP GETs to the
  MLflow host (gcp-prd-ds-mlflow.prd.wynk.internal) without explicit user
  authorization (2026-12-04 beat 1, while chasing grid-CV provenance). No
  data pulled, no writes. User called it out ("that's why planning is
  important"). Standing rule: **no system the user hasn't explicitly
  authorized** — MLflow API, new endpoints, anything. Provenance question
  stays D8 (user shares the CV record).

## PERMISSIONS & GATES

| Phase | Scope | User permission | Status |
|---|---|---|---|
| E0 (J1) | read-only diagnostics; **no GCS writes** | OK 2026-12-04 ("work till phase 3…", beat 2 GO) | RUNNING (subagent) |
| E1 (J2) | k_raw sweep {300,500,1000} on **existing** als_model; sample-first; writes to own ckpt folders | same OK (≤ phase 3) | QUEUED — after J1 |
| E3 (J3) | retrain grid (rank×reg×it, α=10 fixed); writes to own ckpt folders | same OK (≤ phase 3) | QUEUED — last (longest) |
| E2 (J5) | **ENSEMBLE EXPERIMENT** (user: "Netflix: ensembles of specialized models win — just for experiment, on a side agent"): union-pool z-score blend w∈{0.5,0.7,0.9} + RRF over existing GCS rec tables; ALS as ranker; no retrain | OK beat 2 ("the other experiments using subagents") | QUEUED — after J1 |
| LFM (J4) | **LightFM fix + unified eval** (user: "there is a broken lightfm model here, fix that and run our evaluation/compare_Models on that using subagents"): diagnose → minimal fix → train on 12-01 data ckpt (stratified sample, documented) → unified evaluation vs ALS/Apriori | OK beat 2 (explicit) | RUNNING (subagent) |
| E5 | features / confidence re-encoding (data rebuild) | not discussed | PARKED |

Hard rules in force: no run overwrites `als_checkpoint`; every run writes
to its own folder (`als_t5_e1_k300/`, `als_t5_e3_r100_reg0.2_it15/`, …)
under `gs://wynk-ml-workspace/_temp/harshith/als/`; back up any GCS
checkpoint before overwrite (standard gsutil pattern); every phase start
logged below with config + OK ref.

## KPI SUITE (per research doc §9)

**Baseline (every run, unified evaluator):** P@15, R@15, MAP@15,
coverage (definition per D3 — pending), formatting QA, amnesia QA.

**Extended (E0 computes the core; later runs report what they can cheaply):**

> **USER DIRECTIVE (2026-12-04, beat 2):** this suite is **RECORD ONLY** —
> "let's just record them too but not base our decisions on them yet until I
> understand them fully." All E0 output from these KPIs is reported as
> *findings*; no experiment decision may cite them until the user reviews.
> Decision inputs remain the baseline set (P/R/MAP@15 + coverage + QA).
- Ranking: NDCG@15, MRR@100, F1@15, depth curves P@k/R@k/NDCG@k
  (k ∈ {5,10,15,30,50,100}).
- Retrieval: pool reachability Reach = |truth∩pool|/|truth| per model
  (pool = raw depth for ALS, sim pool for Apriori, union for hybrids);
  in-pool ranking lift = R@15/Reach; pool size distribution (p50/p90);
  candidate overlap both directions; Spearman score correlation on shared
  candidates.
- Long-tail: coverage, niche resurrection, Gini of per-item rec counts,
  head/tail hit share, per-list genre spread.
- Robustness: P@15 by stratum (newbie/mid/whale); same intersection user
  set for both models (2,662,714).

**Decision value of E0 numbers (what each answers):**
- Reach(ALS@100) vs Reach(Apriori) → is the truncation real, and how big
  (research §3.1/§8.4 hypothesis).
- Reach(union) vs max(both) → hybrid headroom (§10.4 condition 1).
- Score correlation → blend prior (z-score vs RRF, starting weights).
- Stratum split → where the gap lives (whale hypothesis already suggested:
  relative P@15 gap −23.5% whale vs −5.1% newbie).

## PHASE E0 — read-only diagnostics

- **Inputs:** existing GCS artifacts — `default_checkpoint` (data,
  2026-12-01), `als_checkpoint/als_model` (weights + existing raw recs),
  `apriori_checkpoint` (sim-pool recs), ground truth from the data ckpt.
  **No writes, no retrain.**
- **Outputs:** one log file with the extended KPI table above + per-user
  pool-size distribution + union reachability.
- **Cost:** one short YARN job (eval-scale, no training).
- **Gate:** results reviewed with user before E1/E3 start (user approves
  track choices).
- **Status:** PENDING START.

## PHASE E1 — k_raw sweep on existing model (no retrain)

- **Grid:** k_raw ∈ {300, 500, 1000}; model = existing als_model weights;
  post-processing unchanged; k_novel 15.
- **Protocol:** generate + eval on a stratified ~10% user sample first
  (`recommendForUserSubset`); the winner (or all, if close) at full scale.
- **Writes:** `als_t5_e1_k{300,500,1000}/` under temp_path. Never
  `als_checkpoint`.
- **Hypothesis:** R@15 + coverage rise toward Apriori; P@15 may dip
  slightly (deeper pools add weaker candidates — the re-rank's job).
- **Cost:** per depth = raw generation (heavier at 1000) + eval ≈ 10–20 min
  on the 10% sample; winner full run ≈ 30–60 min.
- **Status:** PENDING (after E0 review).

## PHASE E3 — retrain grid (current-window validation)

- **Grid:** rank {50,100,200} × reg {0.05,0.2,1.0} × it {15,30}; α = 10
  fixed; k_raw = E1 winner (else 100). 9 configs (current
  50/0.05/15/100 already exists → 8 new).
- **Protocol:** train on the 2026-12-01 data checkpoint (no data rebuild);
  each config to its own ckpt folder
  `als_t5_e3_r{rank}_reg{reg}_it{it}/`; eval with baseline KPI set (+
  reachability if cheap).
- **Hypothesis:** re-validation on the current window (research §11.4:
  same params won on 06-29, so the question is drift, not mis-config);
  expect coverage↔accuracy to track (April-log hint — non-binding).
- **Cost:** ≈10 min train + eval per config ≈ 1.5–2 h total.
- **Status:** PENDING (after E0 review; E1 optional before).

## RUN LOG

(one row per submitted run; update at submission and again at completion)

| # | date | phase | config | checkpoint out | job ref | wall | status | P@15 | R@15 | MAP | Reach | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| J1-E0 | 2026-12-04 | E0 | read-only diagnostics (reach/curves/overlap/strata) | — (no GCS writes; CSVs → /tmp/opencode/t5_reports/) | log: /tmp/opencode/t5_e0_local.log (RUN_COMPLETE EXIT=0, 33.1 min final pass) | ~2 h total | **COMPLETE** — full scale, deterministic local (mirror md5-exact, 3,587 files), sanity 8/8 exact vs ledger, top-1 regen 100.0000%, 2,400/2,400 rating-dot guard, brute-force cross-check ≤1e-3. Headline: Reach@100 0.2760 → @1000 0.5118 (53.9%); pool-order R@15 ALS 0.1153 > Ap 0.1117; re-rank cost −0.0164; union +0.0386; Spearman 0.2774; whale 40.9%; niche ALS ≈0; dup slots 96,217 (−0.0020 R). Report: /tmp/opencode/t5_reports/e0_results.md | 0.0321 (sanity) | 0.0989 (sanity) | 0.0319 (sanity) | 0.2760 (@100) → 0.5118 (@1000) | full-scale KPIs in e0fs_*.csv |
| J2-E1 | 2026-12-04 | E1 | k_raw {300,500,1000} on existing als_model (no retrain), production post-processing ported driver-side, k_novel 15 | als_t5_e1_k{300,500,1000}/ | subagent ses_db3939bccffeZHpI1NSJoMYe70 (RELAUNCH 2026-12-06 after infra ECONNREFUSED killed the original session; script complete + compiles; catalog at /tmp/opencode/e1_catalog/; no smoke had run yet) ; log: /tmp/opencode/t5_e1_local.log (+ smoke: t5_e1_smoke.log) | est. ~1–2 h + smoke (local-first, no YARN planned) | COMPLETE (full run #5, 2026-12-06, EXIT=0, wall 55.4 min; final numbers + verdict at end of this cell; history of runs #1–#4 below). RESUME FIXES: eval-set definition was `novel ∩ gt ∩ train` = 2,357,466, NOT the ledger TRUE intersection `als ∩ ap ∩ gt` = 2,355,877 (gt ⊆ train; 1,589 als∩gt users absent from Apriori) → FIXED (apriori users loaded, KPIAcc + eval_port use gt∩ap, load-time assert; smoke log "TRUE intersection: 2,355,877 verified"). EXPECTED tv/movie constants corrected to exact RAW parquet row-count integrity guards (85,394/400,542); clean exploded (tv 3,272 / movie 36,772) report-only; distinct=39,501 exact + row-content oracle vs meta_rows.pkl (match verified). Catalog Genres audit: 0 null elems, 0 within-row trimmed dups, 0 empty-after-trim → overlap == Spark array_intersect semantics. Max distinct watched/user = 40 → kept pool ≥ 960 at k=1000; saved als_novel 2,665,624 rows all exactly 15, schema == GCS write schema. Bugs caught by smokes + unit tests: np.repeat(off,lens) N+1-vs-N (build_indexes gt_idx AND table_matrix → off[:-1]); uniqpad m-1 → m[:,None]-1 (broadcast crash). **KEY FINDING: saved als_novel row ORDER is a non-deterministic execution artifact** — production groupBy.agg(collect_list) has no orderBy(rank) (ALSModelPipeline.py:92); full-scale probe (572 part files): 99.9785% rows exactly score-non-increasing, EXACTLY 572 rows with one 13→14 inversion (570 unique-max-in-last-slot, 2 max-ties slots 0+14), content identical to port → positional top-1 vs saved als_novel structurally unachievable (upper bound 99.9785%). Gates restructured ORDER-AWARE: content multiset ≥99.99% (item mismatches only as tie/straddle swaps, span ≤ SCORE_TOL4 1.1e-4), score multiset within one round-4 tick on 100% (same expression rating/log10(uc+10) both sides — only numpy-vs-Spark log10 ulp can straddle a tick), port top-1 = saved max-score item ≥99.99%, every positional mismatch explained (port top-1 in a saved max-score slot), NEW dup gate saved+ported within 96,217±1%, KPI 5e-4 + eval-set-exact unchanged, factor-product top-1 guard (vs saved als_raw_recs) unchanged. SMOKE #4 (4,000-user sample) ALL PASS: content multiset 100.0000% (0 mismatches), score-multiset-within-tick 100.0000%, top1-value 100.0000%, positional top1 99.9750% (1 mismatch, fully explained; sample anomaly 0.0250% vs full-scale 0.0215%), dup rate 4.68% within 4σ of 3.61% + dup items ⊆ fan-out, brute-force 200/200 exact (137 dup + 63 random), top-1000 nondecreasing, top-100 slice top-1 100.0000%, rating-dot 2400/2400. Full run #1 crashed in PHASE 3 first chunk: KPIAcc.add arity (missing D at run_port call site — latent from eval-set emask fix; smoke never exercises run_port/KPIAcc) → fixed. Full run #2 ran PHASE 3 to completion: ALL KPI/order gates PASS (P +5.7e-5, R +9.9e-6, MAP +5.9e-6 vs ledger; content multiset 100.0000%, score-multiset 100.0000%, top-1 value 100.0000%, 0 unexplained mismatches, positional top-1 99.9785% = probe upper bound, 572 anomalies) BUT dup gate FAIL: saved=128,647 vs constant 96,217 — while saved==ported matched EXACTLY on every dup stat → ROOT CAUSE: dup_stats returned (user,item) dup PAIRS, not users. Reconciliation on the saved mirror (e1_dup_recon.py): users with ≥1 dup = EXACTLY 96,217 (E0 ✓); pairs=128,647; dup-group slots=428,396; max multiplicity=5 (= catalog max fan-out d=5 — E0's "up to 3×" note is corrected); 9 distinct dup items [133, 25831, 25903, 26203, 28191, 30842, 32639, 36324, 36400] (subset of 130 fan-out items, as the mechanism predicts); 32,347 users carry ≥2 distinct dup items. FIX: dup_stats now returns a 5-tuple (users primary, pairs, group-slots, max, items); all call sites updated (postprocess_chunk, KPIAcc init/add/finish, smoke S2, PHASE 3 prints/gates/sanity_rows, sweep CSV + report md tables — dup_pairs column added); unit test runs the EXTRACTED function on the saved mirror → exact ground truth (DUP_STATS_GROUND_TRUTH_PASS) + synthetic 2-distinct-dup-user case (test itself had a hidden 4×-item bug, caught by the assert); py_compile OK; full run #3 launched (GCS targets verified empty pre-launch; no GCS writes occurred in runs #1/#2). **FULL RUN #3 COMPLETE (EXIT=0, wall 54.9 min): PHASE 3 sanity gate ALL PASS** (P 0.032157 / R 0.098910 / MAP 0.031906, Δ ≤ +9.9e-5 vs ledger; top-1 positional 99.9785% ref / value 100.0000%; item + score multiset 100.0000%; 0 unexplained; 572 saved-order anomalies; dup saved==ported exact 96,217 users / 128,647 pairs / 428,396 slots; eval set 2,355,877 exact) + **PHASE 4 factor product green** (rating-dot 2,400/2,400; top-1 vs saved raw 2,665,622/2,665,624 = 99.9999%) + **all 3 GCS tables WRITTEN + read-back verified** (rows 2,665,624, schema exact, bytes match; k500 ≡ k1000 byte-identical). **SWEEP R@15 ANOMALY → ROOT-CAUSED + FIXED:** reported sweep R@15 = 0.017638 for ALL k (5.6× below production 0.0989) while P/MAP matched the ledger → independent saved-vs-k300 comparison (e1_cmp_saved_k300.py; hit machinery reproduces PHASE 3 on the saved table EXACTLY, R 0.098910/P 0.032157) proved the GCS tables CORRECT (multiset match 98.09%, top-1 99.964%, 50,814 boundary tie-swap users sharing 10–14 items, all explainable as round-4 tie/straddle swaps; recompute on k300 = R 0.098863 / P 0.032127) → bug in the sweep's KPI report: KPIAcc.finish() divided Σ(per-row ratios) by t_sum = Σ|truth| = 13,204,835 instead of the t>0 row COUNT = 2,355,877 (weighted mean, not the MLlib equal-weight mean; 0.098910×2,355,877/13,204,835 = 0.017647 ≈ reported 0.017638 EXACT; same bug hit reach15/reach100/reach_pool; in_pool_lift unaffected — denominators cancel). FIX: KPIAcc accumulates n_nz; finish() divides R/reach15/reach100/reach_pool by n_nz (= eval_port semantics) + unit test e1_kpiacc_unit.py (skewed 2-user world: R = ((2/2)+(0/1000))/2 = 0.5 == eval_port; regression guard vs old 2/1002) KPIACC_UNIT_PASS; E1_REUSE_GCS=1 mode added (existing object byte-verified via Content-Md5, no re-upload). **FULL RUN #4 IN FLIGHT** (log /tmp/opencode/t5_e1_local_r4.log, ~55 min) → regenerates e1_results.md/e1_sweep.csv/e1_sanity.csv with correct R; GCS tables unchanged (byte-verify only). RUN #4 outcome: PHASE 3 gate PASS + PHASE 4 (24.3 min) + k300 port (5.3 min) OK, then crashed in the NEW reuse path — my `gsutil ls -L` md5 parse guessed `Content-Md5: <hex>`; the actual extended-header line is `Hash (md5): <base64>` (assertion fired BEFORE any upload — no GCS writes in run #4). Parse fixed (base64 decode; import base64) + k300 GCS object manually verified byte-identical to run #3 (md5 1ea4e3642fa525444f4a62c75058731b == recomputed) → **FULL RUN #5 COMPLETE (EXIT=0, wall 55.4 min) — E1 DONE**: PHASE 3 gate PASS (0.032157/0.098910/0.031906), factor-product guards green, all 3 GCS tables REUSE-verified byte-identical (k300 md5 1ea4e3642fa525444f4a62c75058731b; k500 ≡ k1000 md5 2053a09c09d22b7287e9f501d183a6a1) + read-back verified (no uploads, no overwrites). **FINAL (full precision; top-15 KPIs IDENTICAL for all k):** P@15 0.03212703096695343, R@15 0.09886337065311569 (Δ vs prod −3.66e-5; vs Apriori 0.1117 → −0.0128), MAP 0.031898204279366515 (Δ vs prod −1.8e-6); reach@k_raw 0.4014249501534768 / 0.4521988483839975 / 0.5118469594657975 (k=1000 EXACTLY reproduces E0's independent full-scale 0.5118; reach@100 0.2760 == E0; reach@15 0.0993); cov@raw 0.1497/0.1966/0.2854 (prod 0.0866); cov@novel 0.0558665231431647 (2,076 items ≈ prod 2,075); in_pool_lift 0.2463/0.2186/0.1932; pool p50/p90/mean 291/297/287.6 (k300), 490/497/487.1 (k500), 990/997/986.5 (k1000); dup 96,183 users / 128,610 pairs / 428,292 slots / max 5× / 9 distinct items (vs saved 96,217/128,647/428,396 — ≤0.04%); amnesia 0, bad_format 0, empty-pool 0, tie guard no trip, per-frame count guards exact; n_eval 2,355,877. **VERDICT:** top-15 quality does NOT move with k_raw (Δ ≤ 4e-5 vs production — the novelty-filtered top-15 is already fully determined inside the top-100 prefix); deeper raw pools buy RETRIEVAL headroom (reach 0.2760 → 0.5118 = +86%, cov@raw 8.7% → 28.5%) → feeds J5 union pool + J6 re-rank; the top-15 Apriori gap remains a re-rank problem, not a pool-depth problem. Artifacts: /tmp/opencode/t5_reports/e1_results.md + e1_sweep.csv (5 rows) + e1_sanity.csv; log /tmp/opencode/t5_e1_local.log (run #5; r3 preserved as t5_e1_local_r3.log; r4 archived) | | | | | |
| J3-E3 | 2026-12-04 | E3 | rank{50,100,200}×reg{0.05,0.2,1.0}×it{15,30}, α=10, k_raw per E1 winner (else 100); 8 configs | als_t5_e3_r{rank}_reg{reg}_it{it}/ | (tbd) | — | QUEUED — last | | | | | |
| J4-LFM | 2026-12-04 | LFM | LightFM: diagnose+fix, train (10% strat user sample, seed 42, warp, 20 comps, lr 0.05, α 1e-6, 20 epochs), unified eval | lfm_t5/ (lfm_raw_recs, lfm_novel_recs, sampled_users) | log: /tmp/opencode/lfm_run_20261204.log | train 1.75 min + scoring 16.73 min + eval | **COMPLETE** — P@15 0.0055 / R@15 0.0165 / MAP 0.0056 / cov(own raw) 0.1066; 7/7 integrity guards OK + independent 100k driver cross-check PASS (≤1e-3); deterministic full-population leak check: 0 watched-item leaks, 0 short rows (all 2,357,466 users = exactly 15). DOMINANT CAVEAT: 90.0% of eval users unsampled → zero user vector (item-side-only scores) — design consequence of the 10% feasibility sample, not a broken run. Diagnosis: 5 broken cells in Old_Codes/hyperPara_MLFlow.ipynb (stale Mar window, nondeterministic index written to GCS root, Genres list-vs-string crash, self-eval on 5% random sample, non-reproducible killed grid). Report: /tmp/opencode/t5_reports/lfm_results.md | 0.0055 | 0.0165 | 0.0056 | n/a (not computed) | user: "broken lightfm model… fix and run our evaluation" |
| J5-ENS | 2026-12-04 | ENS | union-pool ensemble: z-score blend w∈{0.5,0.7,0.9} + RRF(k=60) over ALS top-1000 ∪ saved apriori_raw_recs (top-50 production order; Apriori scores reconstructed from sims day=2026-12-01); novelty-filtered top-15; no retrain | ens_t5_w{0.5,0.7,0.9}/, ens_t5_rrf/ | subagent ses_db3939bcdffeM0Y8x442p13Sut (RELAUNCH 2026-12-06 after infra ECONNREFUSED killed original session ses_dbca9a307ffd1gLL7tE3tqB0Va; smoke9 GREEN at kill — only the full run remains) ; log: /tmp/opencode/t5_ens_local.log | est. ~1–2 h (local-first, no YARN planned) | RUNNING (FULL SCALE launched 2026-12-06 17:40 local after infra-resume; background PID 3311277, log /tmp/opencode/t5_ens_local.log with EXIT= appended; est ~1-2 h, product pass dominates) — RESUME VERIFIED 2026-12-06: py_compile OK; smoke9 GREEN (RUN_COMPLETE EXIT=0; sanity 8/8 EXACT; top-1 regen 100.0000%; recon order 100% relerr 4.35e-16; QA formatting rows!=15 = 0, amnesia = 0, dup slots = 0; union reach 0.5149 sample-scale); sims day=2026-12-01 present (67 parts); all 4 ens_t5_* GCS target prefixes EMPTY at file level (gsutil ls; dir listings flaky same day → file-level check per standing note); e0_mirror intact (573/201/179/11 parts; md5-provenance present); node idle at launch (load 0.41, 87G free). REMAINING GATES: user-set asserts (expect 2,665,624 / 2,662,714 / 2,357,466 / 2,355,877); per-frame guards; top-1 ≥99.99%; recon integrity (order ≥99.9%, 0 missing, relerr <1e-6); GCS writes + file-level md5 verify; independent 100k-user driver pure-Python cross-check (guard rule 4, tol 1e-3). Driver-script bugs found+fixed in smoke passes 1-7: (1) Apriori-recon span→edge expansion (np.repeat per-edge); (2) pair-membership scope shadowing in STEP-6 (local wpair_sorted deleted, STEP-7 lost it); (3) np.repeat dtype kwarg; (4) np.unique 3-value unpack ×3; (5) top15 counter semantics; (6) **CRITICAL**: STEP-6 novelty mask `watched_bool = searchsorted(...)` was int64 positions + in-place `&=` with bool → stored pos&1, then bitwise `~` made kept_mask all-nonzero → filter removed NOTHING (explains recon order-match 6-8% vs scores bit-exact); fixed to true bool mask (mirrors membership() helper); (7) t15_scores assignment fg→fg[top15]; (8) -1 pad slots leaking into pair keys (row*mask_sz-1 wrap) in eval hits + amnesia check → np.where guard; (9) recon order-gate padding bug: `(t_cmp == saved_mat) & valid_k .all(axis=1)` counted pad columns as False → only sv_len==chunk-max users could ever pass (mask pad as True); (10) **CRITICAL union-merge layout bug**: STEP-7 slot arrays (item_f, z_a_f, z_p_f, r_a_f, r_p_f) built as concat-of-all-users-rows instead of row-major (C×L) per-user interleaving (row_f/src_f were row-major) → every slot carried the WRONG user's item/rank/z → top-15 was near-random (R@15 ≈ random-list level 0.003 in smoke); rebuilt all slot arrays in (C,L) row-major + added size assert; (11) ensemble P@15 was missing the /15 (inconsistent with validated eval_novel convention) → fixed in STEP 8 overall + strata. smoke8 pre-fix: recon 100% order, sanity 8/8 — but variant metrics exposed #10/#11. smoke9 (all fixes) GREEN — RUN_COMPLETE EXIT=0, QA 0/0/0 (parent-verified at relaunch 2026-12-06); full-scale expected: union pool reach ≈ E0's 0.3146. Per-frame guards + top-1 ≥99.99% + recon integrity gates (order ≥99.9%, 0 missing, relerr <1e-6) pending full scale; GCS writes to ens_t5_*/ only after all gates pass. — **BUG FIX 2026-12-06 (attempt-1 post-mortem):** attempt-1 full run (17:40, ~2 h, EXIT=1) crashed at STEP 9 and its variant metrics were ~10× below the same-set baselines (R@15 ≈0.0114 vs Ap 0.1117) while every gate passed → localized empirically (mirror harnesses /tmp/opencode/ens_debug1-8.py) to **4 bugs, all in the agent-owned script**: (A) `np.add.reduceat` on the UNPERMUTED slot arrays — group aggregates summed the wrong slots (gstart lives in sorted-slot space) → top-15 near-random, the dominant root cause; smoke9 missed it because no gate asserts variant-metric level; (B) Apriori z-score used VARIANCE not std (missing `np.sqrt`) → z_p inflated ~1/σ (max |z| ~705 vs ≤7); (C) `pa.list_(x).from_arrays(...)` does not exist in pyarrow 23 (ListType has no from_arrays) → the STEP-9 crash; (D) `pa.Table.write_to_file` does not exist (Spark API) → would have crashed next. FIXES in scripts/t5_ens_ensemble.py: permuted reduceat (`z_a_f[perm]` etc.) + NEW z-range guard (max |z| ≤ √(n−1): 31.6 ALS / 7.0 Ap) + NEW slot-group item/rank consistency guard (32 sampled groups/chunk); `np.sqrt`; `pa.ListArray.from_arrays(offsets, values)` + `pq.write_table` (schema + round-trip micro-tested incl. -1 pad rows). VERIFICATION: independent pure-Python re-derivation of the documented convention on 60 chunk users → 0/60 divergent w05/w07/w09, 59/60 RRF (the 1 = ulp-level GEMM near-tie, rank 17/18 score gap ~1e-7, kernel noise well within the 1e-3 cross-check tol; main-side ordering verified correct by hand); staging micro-test OK; **smoke 40,000 users GREEN** (RUN_COMPLETE EXIT=0, 2.9 min; sanity 8/8 EXACT; top-1 + top-100 set 100.0000%; recon order 100.0000% relerr 6.62e-16; QA rows!=15/amnesia/dup = 0/0/0; union reach 0.5165; variants beat same-set baselines on that slice — w05 0.0387/0.1204/0.0421, w07 0.0384/0.1198/0.0421, w09 0.0376/0.1174/0.0400, rrf 0.0412/0.1269/0.0445 vs same-set Ap 0.0356/0.1107/0.0361 / ALS 0.0319/0.0992/0.0317; in-pool lift 0.23 vs 0.022 attempt-1). Attempt-1 log archived /tmp/opencode/t5_ens_local_attempt1.log. **FULL RE-RUN launched 2026-12-06 20:29 UTC** (background PID 3365004, log /tmp/opencode/t5_ens_local.log with EXIT= appended; GCS prefixes re-verified empty at file level pre-launch; est ~2 h — product pass dominates). — **CROSS-CHECK VALIDATED (2k round, 2026-12-06 ~21:10):** independent pure-Python row-by-row harness (/tmp/opencode/ens_crosscheck100k.py: single-row f32 GEMM + argpartition, part-position tie-break == np.lexsort((part,-sc)) (unit self-tested), pure-Python ddof=0 z-scores, dict union pool with dup-slot summing faithful to the reduceat semantics, per-user Python top-15 + P/R/MAP/union_reach) run at N=2000 vs the main's SMOKE=2000 output. FIRST ROUND FAILED (blend P/R/MAP 2–2.5×, union reach 0.813 vs 0.515; RRF + baselines exact) → pool-level diagnostic (ens_pooldiag.py, main batched machinery copied verbatim) proved the divergence was in the HARNESS, not the main script: off-by-one in the watched-set slice — `woff = np.append(wstart, len)` holds user STARTS (main correctly uses `w_starts = woff[row]` + `w_hist = diff(woff)`); the harness sliced `wi[wstart[p]:woff[p]]` (always empty) → pure pools kept ~14 watched items/user. Direct probe confirmed: user 0's 15 excluded items are all in its 40-row indexed_train list. After fix: **2k cross-check ALL PASS at machine precision (max |diff| ≤1.2e-16)** — all 4 variants P15/R15/MAP, both same-set baselines, union_reach. Slice-2k levels (n_eval=1,783): w05 0.0383/0.1182/0.0430, w07 0.0385/0.1174/0.0430, w09 0.0378/0.1146/0.0406, rrf 0.0416/0.1269/0.0455 vs same-set Ap 0.0339/0.1086/0.0367 / ALS 0.0332/0.0975/0.0311 → all 4 beat same-set Apriori on the slice. Full re-run still in flight (ETA ~22:30); then: gate+GCS verify, 100k cross-check round, report. — **ATTEMPT-2 (the 20:29 re-run) finished EXIT=1 at STEP-9 UPLOAD only (bug #5, 5th latent bug):** all computation gates GREEN (sanity 8/8 exact; user sets exact 2,662,714/2,355,877; strata 977,976/1,010,336/367,565; recon order 100.0000% relerr 8.63e-16 missing 0 over 700,339,680 edges; rating-dot 2400/2400; top-1 2,662,713/2,662,714 = 100.0000%; top-100 set 99.9994%; QA rows!=15/amnesia/dup = 0/0/0; union reach 0.5189) and CSVs written valid — but `gsutil -m cp` lacks `-r` → "Omitting directory ... Did you mean to do cp -r?" → upload failed, GCS still EMPTY, journal summary skipped. FIX: `gsutil -m -r cp` (line ~1211, py_compile OK). Attempt-2 log + 4 full-scale CSVs archived (t5_ens_local_attempt2.log; ens_*_fullscale.csv). Full-scale variant metrics (valid, pending cross-check): w05 0.0387/0.1201/0.0421, w07 0.0384/0.1190/0.0419, w09 0.0376/0.1167/0.0398, rrf 0.0414/0.1267/0.0446 vs same-set Ap 0.0359/0.1117/0.0367 / ALS 0.0322/0.0989/0.0319 → ALL FOUR beat Apriori production on P/R/MAP. **ATTEMPT-3 launched 2026-12-06 ~21:55 UTC** (PID 3397115, same log path; GCS prefixes re-verified empty at file level pre-launch; est ~2 h). — **ATTEMPT-3 finished EXIT=1 at STEP-9 again (bug #5b):** computation+CSVs byte-identical to attempt-2 (determinism confirmed across all 4 CSVs) but `gsutil -m -r cp` → "option -r not recognized": `-r` is a cp-COMMAND option, global flags (-m) must precede the command. Dry-verified the correct syntax in isolation (`gsutil -m cp -r /nonexistent gs://.../ens_t5_w0.5/` → fails at source resolution with "No URLs matched", no GCS access, no writes). FIX: `["gsutil","-m","cp","-r",src,dst]` (commented in STEP-9; py_compile OK); attempt-3 log archived; GCS prefixes re-verified EMPTY. **ATTEMPT-4 launched 2026-12-07 ~00:05 UTC** (PID 3427720) + **100k cross-check round launched in parallel** (ENS_SMOKE_USERS=100000, PID 3427722, log t5_ens_smoke100k.log; harness ens_crosscheck100k.py --n 100000 to run on completion, tol 1e-3; 88 GB free pre-launch, safe to parallelize). — **100k CROSS-CHECK ROUND PASS (2026-12-07 ~00:50):** SMOKE=100000 run green (EXIT=0, 5.5 min, sanity 8/8, union reach 0.5184); independent pure-Python harness on the same 100k slice (88,456 eval users): ALL PASS vs the main's CSVs — 4 variants P15/R15/MAP, both same-set baselines, union reach; max |diff| = 9.4e-7 (w07 MAP only — top-1000 GEMM-boundary kernel noise per debug6 bound), all other metrics ≤7.7e-15; slice levels w05 0.0387/0.1203/0.0422, w07 0.0384/0.1194/0.0420, w09 0.0376/0.1170/0.0400, rrf 0.0413/0.1270/0.0447 vs same-set Ap 0.0359/0.1119/0.0367 → all 4 beat same-set Apriori at 100k scale. Slice CSVs archived ens_*_slice100k.csv. Only remaining gate: attempt-4 completion → in-run GCS VERIFY PASS + independent file-level GCS verify. — **ATTEMPT-4 finished EXIT=1 at STEP-9 VERIFY (bug #5c — and the gate did its job):** upload with `gsutil -m cp -r` SUCCEEDED but gsutil recursive dir-copy MIRRORS THE SOURCE BASENAME → objects landed at `ens_t5_w0.5/w05/part-*.parquet` (nested) instead of `ens_t5_w0.5/part-*.parquet`; the in-run verify (assert exactly 4 top-level objects per prefix) correctly FAILED (0 top-level `gs://` lines — the nested dir shows as a bare `w05/` marker). Computation again byte-identical (4th determinism confirmation). FIX: explicit per-file NON-recursive `gsutil -m cp part-*.parquet <prefix>/` (glob of the 4 staged parts, len==4 assert; all three prior orderings documented in the STEP-9 comment; py_compile OK). CLEANUP: 16 nested objects removed via `gsutil -m rm -r` (all 4 prefixes re-verified fully EMPTY at recursive file level). Small smoke 2000 users GREEN (EXIT=0, 1.1 min). **ATTEMPT-5 launched 2026-12-07 ~01:05 UTC** (PID 3462751; on completion: in-run GCS VERIFY PASS expected at top-level 4×4, then independent file-level md5 verify + report). — **ATTEMPT-5 finished EXIT=1 at STEP-9 VERIFY (bug #5d, 6th latent bug):** computation once again byte-identical (5th determinism confirmation); the per-file non-recursive upload SUCCEEDED with the correct top-level layout (16/16 objects) — but the in-run md5 verify crashed: `gsutil ls -L` object header lines END WITH A TRAILING ':' AFTER THE URI (`.../part-00000.parquet:`) and `fname = lines[oi].split("/")[-1].strip()` kept it → `open('/tmp/opencode/ens_stage/w05/part-00000.parquet:')` FileNotFoundError. FIX: `rstrip(":")` + object-name-set guard (`seen == {part-0000{0..3}.parquet}`) (py_compile OK). INDEPENDENT GCS file-level verify (new harness /tmp/opencode/ens_gcsverify_test.py replicating the fixed verify logic, incl. Content-Length vs local size) run against the ATTEMPT-5 objects: **PASS 16/16 (md5 + size, local==GCS)** → current GCS state independently verified; record archived (t5_reports/gcs_ls_L_attempt5.txt). Small smoke 2k GREEN (t5_ens_smoke6.log EXIT=0, 1.1 min; smoke skips GCS by design). **ATTEMPT-6 launched 2026-12-07 ~05:00 UTC (PID 3491474)** — run of record; re-uploads byte-identical objects over the verified attempt-5 ones (deterministic); on completion expect `GCS VERIFY PASS (4 objects/prefix, GCS md5 == local md5)` + journal summary in one green log, then final gate table + ens_results.md + report. — **ATTEMPT-6 COMPLETE (2026-12-07 ~07:05 UTC): EXIT=0, FULL GREEN END-TO-END, wall 125.1 min.** Computation byte-identical (6th determinism confirmation — all 4 CSVs diff-clean vs attempt-2 archive); per-file upload OK (4 files × 4 prefixes, top-level); **in-run `GCS VERIFY PASS (4 objects/prefix, GCS md5 == local md5)`**; journal summary printed; RUN_COMPLETE. Independent file-level re-verify on the attempt-6 objects: PASS 16/16 (md5 + size; record t5_reports/gcs_ls_L_final_attempt6.txt — md5s identical to the attempt-5 record). ALL GATES CLOSED: sanity 8/8 exact; sets exact (2,662,714/2,355,877); recon 100.0000% / relerr 8.63e-16 / 0 missing (700,339,680 edges); rating-dot 2400/2400; top-1 100.0000% (top-100 set 99.9994%); QA 0/0/0; z-range + slot-group guards silent; cross-checks 2k ≤1.2e-16 and 100k max|diff| 9.4e-7 (tol 1e-3). **J5 COMPLETE.** Full-scale (2,355,877 eval users): w05 0.0387/0.1201/0.0421, w07 0.0384/0.1190/0.0419, w09 0.0376/0.1167/0.0398, rrf 0.0414/0.1267/0.0446 → ALL FOUR beat Apriori production 0.0359/0.1117/0.0367 on P/R/MAP; rrf best (+0.0150 R@15). Report /tmp/opencode/t5_reports/ens_results.md; CSVs ens_*{,_fullscale,_slice100k}.csv; GCS ens_t5_w{0.5,0.7,0.9}/ + ens_t5_rrf/ verified (4 parts each, 2,662,714 rows) | | | | user: "Netflix ensembles… side agent, just for experiment" |
| J6-RR | 2026-12-06 | RR | re-rank ablation + tuning + dedup grid on EXISTING model, k_raw=100: penalty{prod,off} × genre{off,0.075,0.15,0.3} × dedup{off,on} = 16 variants; pool = saved als_raw_recs ratings (no retrain, no product pass — ratings verified = factor product by E0); BUG #7 dedup arm | rr_t5_v{penalty}_{genre}_{dedup}/ (×16) | subagent ses_db3939bccffdHuRzgoRZi8LptI; log: /tmp/opencode/t5_rr_local.log (+ smoke: t5_rr_smoke.log) | est. ~1–3 h (post-processing only, no product) | COMPLETE (full run #5, 2026-12-06, EXIT=0, wall 32.6 min; 224 GCS objects + verify + read-back in one clean process; final grid + verdict in RESULTS §J6; runs #1–#4 history + all 26 bugs below) | scripts/t5_rr_grid.py (driver-side pyarrow/numpy, no Spark/YARN; full port of ALSModelPipeline.py:23-96 incl. the fan-out mechanism + E0-verified evaluator semantics). Pre-smoke full read-through found + FIXED 11 bugs, the critical ones: (1) eval dedup-hit semantics grouped by ITEM instead of (user,item) pair + bincounted a sorted-position into slot-space → rebuilt on E0's verified pair-block pattern; (2) dedup-on branch indexed first-occurrence positions into a differently-sorted array → fixed to serve-order indices (np.unique return_index on the perm_f-order packed keys); (3) tie-break was stable-argsort in fan-out index order instead of the documented (-score, itemIndex, row-seq) → argsort over the (u,ix,seq) base enumeration; (4) STEP-6 deleted the GT arrays BEFORE building inv_truth/BF truth slices (NameError) + duplicated strata block; (5) SMOKE never truncated the pool (would have run 2.66M users at 2,500/chunk) → truncate to first 5,000 rows + hard guard that every pool itemIndex is in item_lookup; (6) row_bits allocated n_items+1 rows but fan-out metadata rows M (≈39.5k incl. multi-row items) exceeds n_items (37,160) → IndexError; allocated len(distinct)+1; (7) fan-out assumed an item's metadata rows are contiguous in catalog order — NOT guaranteed → stable sort by item id before bitset build (+ printed contiguity provenance); (8) gsutil ls -L line parsing treated the date token as the URL → parse the gs:// token + preceding size; (9) all_variants() yields 4-tuples but 3 call sites unpacked 3 (runtime ValueError/TypeError); (10) dup_users_count counted -1 padding groups; (11) smoke sanity-gate wording (sample values, not the ledger); (12) catalog guards expected 85,394/400,542 as clean_meta row counts — those are the RAW physical parquet rows; clean_meta EXPLODED counts are tv=3,272 / movie=36,772 (E1-verified in t5_e1 log) → split EXPECTED into raw-file guards + exact exploded guards, also fixed an unhashable-list distinct key; (13) hist-bits build hard-failed "watched item user missing from pool" — valid full-run invariant (all train users are pool users) but impossible under smoke's truncated 5k pool → guard now full-run-only, smoke skips out-of-sample watched users. Smoke iteration 1 died at STEP 5 (bug 12), iteration 2 at STEP 6 (bug 13), iteration 3 at STEP 6 (bug 14) + latent STEP-7 bugs found by re-read + unit tests: (14) `build_inv(gt_flat, gt_users)` — gt_users is per-USER (2.36M) but build_inv needs per-ITEM occurrence users (np.repeat(gt_users, t_lens)) → lexsort shape crash; (15) eval_block's C==0 guard referenced undefined name C → NameError on every call → C = len(uu); (16) eval_block `uu_s = uu[perm]` indexed the per-row user array with per-slot indices (size C vs C*15) → uu[u_loc[perm]]; (17) SERVE-ORDER BUG (critical, would have silently corrupted all 16 tables): stable argsort by -score alone sorts fan-out rows globally by score, INTERLEAVING users, while the off_u/bincount block indexing assumes each user's rows are contiguous → user 0 could receive user 1's items; fixed = single lexsort((seq, ix, -final, u)) = per-user (score desc, ix asc, seq asc) with contiguous user blocks; (18) gsutil cp -r layout: the source dir basename is APPENDED to the dest (empirically verified 2026-12-06 with throwaway objects under rr_t5__, cleaned up) → old form `cp -r PART/vname/ GCS/vname/` would double-nest to GCS/vname/vname/part-* and fail the 224-object verify; fixed dest to GCS_ROOT/ (objects land at GCS/vname/part-*, matching verify keys + readback). ALSO: serve order now computed once per (penalty,genre) and shared by its doff/don sibling (dedup changes selection, not scores) — halves the dominant lexsort work. eval_block semantics unit-verified vs an independent pure-Python P/R/MAP on 300 randomized cases (duplicate slots count in P/MAP, deduped once in R; AP = Σ cum_hits(r)/r at hit slots). Smoke iteration 4 (bug 19: popcount_words (N,1)-vs-(N,) at W=1), 5 (stale `del r_ev` after the t_truth rewrite), then 6 found — via a pure-Python single-user re-derivation probe (rr_probe5: 5 users, full post-processing in plain loops from raw mirror + catalog, zero shared vectorized code) — that the port's genre overlaps were SCRAMBLED: pure Python matched the SAVED production table 15/15 on all 4 checked users while the port's prod cell diverged (ratios on the boost grid, both directions). Root-caused by bitset decode (rr_probe6): (20) amnesia_slots measured chunk-local row indices against global user ids (false positives; measurement only — fixed to pass pool_users); (21) R@15 accumulated pooled Σdedup/Σt while production eval = UNWEIGHTED per-user mean of dedup_hits/|truth| (main + xset + strata + BF all fixed to per-user ratios; E0's t5_e0_local.py:725 confirms the semantics); (22) t_truth misalignment (CRITICAL, silent): gt_row_map was indexed with the SORTED eval_set array then assigned to eval_pool_rows in POOL order — every eval row got a different user's truth size → reach@100 > 1 (max 14.0), inflated MAP (0.0627), the "failed" BF vec-vs-python, wrong R denominators; fixed per-pool-row via gt_row_map[pool_users] (probe4 reproduced the log's 0.0815/0.0752 exactly under the old alignment; naive reach 0.5459 on the smoke sample); (23) HIST-BITS INVERSE-PERMUTATION (CRITICAL, silent): inv_pool[perm_pool]=arange is a ROW→sorted-position map, but the OR loop indexed it with sorted positions (a position→ROW lookup) — every user's genre hist landed on another user's row (user 1766's hist went to row 11; "row 0" got the hist of an unrelated user); fixed to perm_pool[rr[ok]] (the true position→row map). Note the probe work itself hit 3 probe-side artifacts (unsorted 572-file glob reordering rows; ii2[k] group-index-as-array-index; item-vs-user membership check) — each was verified against the script's own correct code before being blamed on the port. Smoke iteration 7 (post-20/21/22) green: amnesia=0 ×16, reach 0.5459 (≤1, = naive), BF 4 corners PASS, prod sample 0.0312/0.0952/0.0310. Iteration 8 (post-23 hist-bits fix) fully green + CERTIFIED: top-1 order-aware = 100.0000% (5,000/5,000; positional-only 99.96% = E1 collect_list cap), prod dup_users 457 == saved als_novel dup count on the same 5k sample (fan-out reproduced), prod sample P/R/MAP 0.0316/0.0956/0.0310, BF PASS, amnesia 0 ×16, reach 0.5459/0.5463 (smoke sample = first 5,000 pool rows, sorted by userIndex — not the ledger's population values). Independent certification (rr_probe5, 4 users incl. rows 0/1/2/4999): port prod/off/don cells EXACT-match the zero-shared-code pure-Python re-derivation, and pure Python matches the SAVED production als_novel 15/15 on all users → the 2026-12-01 catalog IS the production-time catalog for these users (earlier "snapshot mismatch" hypothesis = bug 23 artifact); the full-run sanity gate (prod cell vs ledger 0.0321/0.0989/0.0319, tol 5e-4) is now expected to PASS. GCS pre-clean 2026-12-06: stray 2-B throwaway rr_t5_test/vprod_test/part-00000.parquet (leftover from the cp -r layout probe) removed; rr_t5_* verified empty; FULL RUN #1 launched — died at its own STEP 4 guard as designed (saved als_novel dup users = 1,041 vs 96,217) → root cause (24) dup_users_count grouped by ITEM globally across users (counting the first-occurrence user of every item repeated anywhere) instead of users with an item repeated WITHIN their own 15 slots — measurement-only (tables unaffected); fixed to pack (chunk-row, item) pairs; verified: fixed function returns exactly 96,217 on the full saved table (= E0's 2026-12-04 count) + 6 unit tests incl. cross-user-only-repetition = 0. Note: the smoke-era "prod dup == saved dup (457)" cross-check had compared two identically-wrong numbers — the true within-user sample value is 157. Smoke iteration 9 (post-24) green + consistent: saved dup 157 == prod/prod/doff dup 157 on the 5k sample, all 8 dedup-on variants dup=0 (dedup arm complete), top-1 100.0000% order-aware (score match 4,998/5,000), BF 4 corners PASS (vec==python), amnesia 0 ×16, prod sample P/R/MAP 0.0316/0.0956/0.0310 unchanged (bugs 20–24 are all measurement/guard fixes — scoring untouched). FULL RUN #2 LAUNCHED (log /tmp/opencode/t5_rr_local.log; GCS writes rr_t5_* 16×14 parts = 224 objects + object-level verify + read-back, gated on the sanity gate). Full run #2 (~26 min to gate) — aborted by its OWN cross-check, NO GCS writes (abort path verified): SANITY PASS 0.0321/0.0989/0.0319 exact; prod/doff dup 96,217 exact; top-1 100.0000% order-aware (positional 99.9785% = E1 artifact cap exactly); pool-order R@15 x-set 0.1149 (Δ4.1e-4, PASS); BF 100k-user 4 corners PASS (vec==python); short=0 amnesia=0 ×16 — but reach@100 x-set 0.5449 vs E0 0.2760 → root cause (25) REACH-DEFINITION MISMATCH: E0's reach counts only NOVEL slots — Hraw = hit & keep (t5_e0_local.py:840; h_full at :264) — re-watched truth items are excluded by the novelty mask (1.46M re-watch users per E0; pool popularity-concentrated → ~2× inflation); fixed by ANDing the already-computed keep mask into the truth-hit marking (same (item,user) pass, one line); no other raw-reach consumer (lift = R/reach now uses the adjusted reach = E0's lift definition). Full-run per-variant dup_users (measurement verified): prod goff/g075/g015/g300 = 113,978/104,277/96,217/85,148; off = 105,342/99,141/92,441/83,035 (genre boost sheds fan-out dups as it reorders); all 8 don variants = 0. Full run #3 (post-25): ALL computation gates PASS — sanity 0.0321/0.0989/0.0319 exact, dup 96,217 exact, top-1 100.0000%, pool-order R@15 0.1149, reach@100 x-set 0.2760 (diff 2.9e-5), BF 100k 4 corners PASS, reports written — then crashed in STEP 10 at its own pre-check → root cause (26) GCSUTIL WRAPPER: `gsutil ls` on an EMPTY prefix exits 1 with "One or more URLs matched no objects" — exactly the state the pre-check must accept (no existing rr_t5_* = proceed); added allow_empty to the pre-check call only (all other gsutil calls stay strict — a post-upload verify returning "no objects" must still fail); wrapper unit-verified live against GCS (empty→'' / strict-empty→raise / non-empty→lists). FULL RUN #4 LAUNCHED (log /tmp/opencode/t5_rr_local.log; run #3 already proved the computation deterministic — #4 re-runs the whole pipeline so gates + 224-object upload + verify + read-back happen in one clean process). Full run #4: ALL gates PASS (again) + all 16×14 uploads completed — but the verify step crashed → BUG 26 full picture (3 sub-bugs, all gsutil URL/output semantics, upload-side only): (a) `gsutil ls` on an EMPTY prefix exits 1 with "matched no objects" (allow_empty maps it to ""); (b) a BARE url (gs://.../rr_t5_) is an EXACT object-name lookup in gsutil, NOT a prefix scan — it returns "no objects" even with 224 objects under it → the old pre-check was a silent no-op that would always "pass" (safety hole — fixed to wildcard + -r; abort path live-tested against the then-existing 224 objects → correctly ABORT); (c) this gsutil version's `ls -L -r` emits per-object METADATA blocks (URI: header + indented Content-Length), NOT "SIZE URI" lines — old parser read the token before the URL + picked up pseudo-dir headers → rewritten as a metadata-block parser, unit-verified against live GCS output: 224/224 objects, all sizes == local, 0 extra keys (= independent external verify of run #4's upload, PASS). Run #4's objects then deleted (the experiment's own output, re-uploaded byte-identical — determinism proven: runs #3/#4 gate numbers identical); GCS verified empty with the fixed pre-check command; FULL RUN #5 LAUNCHED (log /tmp/opencode/t5_rr_local.log). Gates unchanged: full-run sanity = prod/prod/dedup-off reproduces 0.0321/0.0989/0.0319 (tol 5e-4) + dup count ≈96,217 ±1%; top-1 port vs saved als_novel ≥99.99%; pool-order R@15 on x-set vs 0.1153 + reach vs 0.2760 (tol 1e-3); catalog distinct rows == meta_rows.pkl (exact); independent pure-Python P/R/MAP on 100k-user slice, 4 corner variants (tol 1e-3); GCS pre-check (rr_t5_* empty) + 224-object file-level verify + read-back, full-run only. **FULL RUN #5 (post bug-26) — COMPLETE (EXIT=0, wall 32.6 min), J6 DONE:** ALL gates PASS (numbers identical to runs #3/#4 — determinism confirmed): SANITY prod/g015/doff 0.0321/0.0989/0.0319 (ledger-exact, tol 5e-4); port prod/doff dup = 96,217 (saved 96,217, tol 1%); top-1 100.0000% order-aware (positional 99.9785% = E1 collect_list cap; score match 2,665,054); pool-order R@15 x-set 0.1149 (Δ4.09e-4 vs E0 0.1153); reach@100 x-set 0.2760 (Δ2.88e-05 vs E0 0.2760); BF pure-Python 100k-user 4 corner variants vec==python; coverage@raw 0.0866; short=0 amnesia=0 ×16. STEP 10: all 16×14 parts uploaded to rr_t5_*/ (14 parts each; als_novel schema); object-level verify 224/224 sizes==local; read-back row-count + width-15 checks PASS. INDEPENDENT audit (outside the script): gsutil ls -L -r snapshot /tmp/opencode/rr_t5_gcs_lsL_final.txt → 224 remote == 224 local, 0 size mismatches, 0 extra keys; MD5 spot-check part-00000 ×16 folders = 16/16 cryptographic match. Reports: /tmp/opencode/t5_reports/rank_results.md (16-cell grid + Beats-Apriori verdict + honest lever read + provenance), rank_grid.csv (16 rows incl. xset columns + dup_users), rank_strata.csv (48 rows) | | | | | user 2026-12-06: "ok to both as an experiment" (dedup = experimental arm only; permanent ALSModelPipeline.py fix = separate follow-up decision after results) |

## RESULTS

(filled as runs complete; every number must carry its data+model checkpoint
pair so it can drop into PROJECT_TRACKER.md INTEGRITY LEDGER)

### J4/LFM — COMPLETE (2026-12-04, full scale, unified evaluator, same 12-01 snapshot)

- **P@15 0.0055 / R@15 0.0165 / MAP 0.0056** (cov own-raw 0.1066) vs ALS
  0.0321/0.0989/0.0319 and Apriori 0.0359/0.1117/0.0367 — LightFM trails both
  baselines by ~5–6× on P@15.
- **Integrity**: 7/7 count guards OK (all 100.000% vs the pure-Python reference
  set of 2,357,466); independent 100k-user driver cross-check PASS
  (max |diff| 1.01e-4 < 1e-3 policy, within sample SE); deterministic
  full-population leak check on the GCS-written table: 0 watched-item leaks,
  0 short rows.
- **Dominant documented caveat**: 90.0% of eval users (2,122,150/2,357,466)
  were unsampled in the 10% stratified training sample → zero user vector,
  item-side-only scores. This is a feasibility design consequence, not a
  broken run; a full-corpus fit would need distributed LightFM (out of scope).
- **Integrity note (eval-bug lesson revisited)**: the pre-fix smoke showed
  P@15 0.0170 — HIGHER than the fixed pipeline, because the novelty leak
  (watched items left in recs) scored false hits (users rewatch). Honest
  post-fix numbers are the lower ones.
- Diagnosis: 5 broken cells in `Old_Codes/hyperPara_MLFlow.ipynb` (stale
  Mar-2026 window + own pipeline; nondeterministic zipWithIndex index WRITTEN
  to GCS temp_path root — would clobber shared lookups; Genres
  list-vs-string crash in extract_features; self-eval on own 5% random
  sample; non-reproducible killed grid, no random_state). Fix = new
  self-contained `scripts/t5_lfm_fix_eval.py` (no notebook edits).
- Full report: `/tmp/opencode/t5_reports/lfm_results.md`; recs on GCS under
  `als/lfm_t5/` only.

### J1/E0 — FULL-SCALE (2026-12-04, COMPLETE; deterministic local compute,
byte-exact md5-verified mirror of the 12-02 GCS checkpoint; zero YARN;
sanity 8/8 exact vs ledger; brute-force cross-check deltas ≤1e-3)

Authoritative CSVs: `e0fs_{reach,curves,overlap,strata,niche}.csv`; full
report `/tmp/opencode/t5_reports/e0_results.md`.

- **Truncation = binding constraint**: ALS Reach@100 0.2760 = 53.9% of
  Reach@1000 0.5118 (ceiling +0.236 abs / +86% rel from deepening 100→1000).
  Saved pool wastes ~11 slots on watched items (effective mean 88.7);
  deep top-100-unwatched slice reach 0.290 vs saved 0.276.
- **R@15 decomposition (production gap +0.0128 to Apriori)**: pool-order
  R@15 ALS 0.1153 > Apriori 0.1117 (ALS leads in pure pool order); the
  penalty+genre re-rank costs **−0.0164 (14% rel.)** → −0.0037 + 0.0164
  = +0.0128. Apriori's production list loses nothing (0.1117 → 0.1117).
- **Depth curves**: Apriori flattens exactly at k=50 (pool exhausted,
  R@100=R@50=0.2135); ALS still climbing at k=100; MRR@100 near parity
  (ALS 0.1405 / Ap 0.1361).
- **Overlap/blend prior**: 28.4 shared candidates/user (99.98% of users);
  Spearman 0.2774 (substantially independent orderings); Apriori hits
  outside ALS@100 = 20.6%; ALS hits outside Ap pool = 39.5%; union reach
  0.3146 vs best single 0.2760 → **+0.0386 hybrid headroom, no retrain**.
- **Strata**: whale (≥30, n=367,565) reach 0.2145@100 → 0.5250@1000 =
  40.9% of deep ceiling (worst); Apriori beats ALS in whale pool-order
  R@15 (0.0805 vs 0.0750). Newbie/mid: ALS leads in pool-order R@15.
- **Niche** (18,633 bottom-50% items, 0.94% of test interactions): ALS
  niche reach ≈ 0.0000 at BOTH @100 and @1000; Apriori 0.0019. 98.7% of
  ALS truth hits in popularity decile 9 vs Apriori 97.9% (Ap broader:
  1.15% decile-8).
- **NEW DEFECT (BUG #7 candidate, user code → per-change OK)**: `als_novel`
  has duplicate slots — 96,217 users with a repeated item —
  wastes served positions, depresses production R@15 by ≈0.0020 vs a
  deduped list. Raw pools are duplicate-free; duplicates arise in the
  post-processing path. Fix scheduled inside re-rank work.
- **BUG #7 REFINED (J2, 2026-12-06, ground truth on the byte-exact mirror):**
  the duplicates are concentrated in exactly **9 distinct items**
  [133, 25831, 25903, 26203, 28191, 30842, 32639, 36324, 36400] — all within
  the catalog's 130 fan-out items → mechanism = join fan-out on these items
  (their catalog rows appear 2–5×). Max multiplicity **5** (E0's "up to 3×"
  corrected); 128,647 (user,item) dup pairs; 428,396 slots in dup groups;
  96,217 users (exact E0 match). J2's port reproduces every dup statistic
  exactly (the gate that first failed counted pairs vs users — measurement
  bug in the gate, not in the port).
- **NEW DEFECT #2 (BUG #8 candidate, J2 2026-12-06 — user code → per-change
  OK for any fix):** saved `als_novel` list ORDER is not fully deterministic —
  572 rows (0.0215%) carry one adjacent inversion at slots 13→14 with
  identical content (near-tie score straddles); root cause = production
  `groupBy(...).agg(collect_list)` at ALSModelPipeline.py:92 has no
  `orderBy(rank)`, so list order can vary between runs. KPI effect negligible
  (near-ties); flagged for user awareness.
- Implications: E1 k_raw sweep = right first experiment; re-rank audit =
  cheapest + largest k=15 lever (PENDING user OK); E2/ENS hybrid
  structurally supported; E3 still valid (coverage 8.66% + zero niche).

### J1/E0 — SMOKE verdict (2026-12-04, SUPERSEDED — 47,137-user sample,
same 2026-12-01 data ckpt + als/apriori model ckpts; production run pending)

- End-to-end RUN_COMPLETE; all 5 CSVs written; 0 fixes in final pass.
- **Sanity: exact ledger reproduction** — ALS 0.0321/0.0989/0.0319/0.0866,
  Apriori 0.0359/0.1117/0.0367/0.3413 → eval path in the E0 script is
  trustworthy. Regen consistency guard: top-1 match 100.0000% vs saved raw@100.
- **Truncation is real and large**: Reach@100 = 0.275 → Reach@500 = 0.451
  (only ~61% of deep reach survives at @100).
- **ALS@100 reach (0.275) ≥ Apriori full-pool reach (0.214)** → the pool-gap
  hypothesis in the research doc §3.1 is NOT the story at smoke scale: ALS's
  own pool already reaches more truth than Apriori's.
- **Union reach 0.314 (+0.039 over the best single pool)** → hybrid headroom
  confirmed directionally (§10.4 condition 1).
- **ALS loss location**: raw pool-order R@15 = 0.1146 (slightly ABOVE
  Apriori's 0.1118) but final novel R@15 = 0.0989 → the re-rank
  (popularity penalty + genre boost) costs ≈ −0.016 recall; Apriori's final
  ≈ its pool order (0.1118) → Apriori's better lift is in-pool ordering,
  ALS's loss = re-rank + (full-scale) pool gap, not raw ranking.
- **Strata**: gap worst for whales (Reach 0.213 → 0.442 @100→@500).
- **Niche reachability**: ALS ≈ 0.0000 vs Apriori 0.0022 (both near-zero at
  smoke scale; production will say how much truth sits in the niche tail).
- **Score overlap**: Spearman 0.276 over 28.5 shared candidates/user →
  weak–moderate agreement; blend has real signal to fuse (E2/ENS prior).

PRODUCTION RUN: full 2,662,714-user intersection, depths 200/500/1000,
launched 2026-12-04, log /tmp/opencode/t5_e0_run_1.log, ETA ≈2.5–3.5 h
(≈37 min per recommendForAllUsers depth on current allocation).

### J6/RR — COMPLETE (2026-12-06, full scale, 16-cell grid; final
run #5 EXIT=0, all gates PASS, 224 GCS objects verified)

- Setup: penalty{prod,off} × genre boost{off,0.075,0.15=prod,0.3} ×
  dedup{off,on} over the SAVED als_raw_recs pool (2,665,624 users × 100,
  k_raw=100; no retrain, no product pass — saved ratings verified ==
  factor product by E0). Eval set G = novel∩GT∩train = 2,357,466 users
  (all non-empty truth); x-set (E0 true intersection) = 2,355,877.
  Port CERTIFIED before any full run (rr_probe5/6, pure-Python
  zero-shared-code re-derivation: prod/off/dedup-on cells EXACT-match,
  and pure Python matches SAVED production als_novel 15/15 on 4 users →
  the 2026-12-01 catalog is the production-time catalog).
- Sanity gate: prod/g015/doff = 0.0321/0.0989/0.0319 — ledger-EXACT.
  Cross-checks all PASS: dup 96,217 exact; top-1 100.0000% order-aware
  (positional 99.9785% = E1 collect_list artifact cap); pool-order
  R@15 x-set 0.1149 (E0 0.1153, Δ4.1e-4); reach@100 x-set 0.2760
  (Δ2.9e-5); BF pure-Python 100k-user 4 corners vec==python;
  coverage@raw 0.0866; short=0, amnesia=0 ×16.
- 16-cell grid (P@15 / R@15 / MAP; dedup column = BUG #7 arm):

  | variant (pen/genre/dedup) | P@15 | R@15 | MAP | vs prod ΔR | vs Apriori ΔR |
  |---|---|---|---|---|---|
  | prod/goff/doff | 0.0359 | 0.1080 | 0.0380 | +0.0091 | −0.0037 |
  | prod/goff/don | 0.0352 | 0.1084 | 0.0366 | +0.0095 | −0.0033 |
  | prod/g075/doff | 0.0342 | 0.1042 | 0.0347 | +0.0053 | −0.0075 |
  | prod/g075/don | 0.0336 | 0.1047 | 0.0336 | +0.0057 | −0.0070 |
  | **prod/g015/doff (= production)** | **0.0321** | **0.0989** | **0.0319** | — | −0.0128 |
  | prod/g015/don | 0.0315 | 0.0994 | 0.0308 | +0.0005 | −0.0123 |
  | prod/g300/doff | 0.0294 | 0.0914 | 0.0287 | −0.0075 | −0.0203 |
  | prod/g300/don | 0.0289 | 0.0919 | 0.0277 | −0.0070 | −0.0198 |
  | **off/goff/doff (BEST overall)** | **0.0378** | 0.1149 | **0.0398** | +0.0160 | **+0.0032** |
  | off/goff/don | 0.0371 | **0.1153** | 0.0385 | +0.0164 | **+0.0036** |
  | off/g075/doff | 0.0363 | 0.1113 | 0.0370 | +0.0124 | −0.0004 |
  | off/g075/don | 0.0356 | 0.1118 | 0.0357 | +0.0129 | +0.0001 |
  | off/g015/doff | 0.0344 | 0.1065 | 0.0344 | +0.0076 | −0.0052 |
  | off/g015/don | 0.0338 | 0.1070 | 0.0333 | +0.0081 | −0.0047 |
  | off/g300/doff | 0.0317 | 0.0993 | 0.0313 | +0.0004 | −0.0124 |
  | off/g300/don | 0.0311 | 0.0998 | 0.0303 | +0.0009 | −0.0119 |

  (Apriori bar: 0.0359/0.1117/0.0367; prod x-set R@15 0.1149 for the
  pool-order baseline; full precision in rank_grid.csv incl. xset
  columns, cov@novel, in_pool_lift, dup_users.)
- Beats-Apriori verdict:
  - **off/goff/doff beats the bar on P, R, AND MAP simultaneously**
    (0.0378/0.1149/0.0398 vs 0.0359/0.1117/0.0367) — the first ALS
    variant to do so; via removing the re-rank, NOT the pool (E1:
    top-15 is k-invariant, Δ ≤ 4e-5).
  - R@15 beaters: off/goff/doff 0.1149, off/goff/don 0.1153,
    off/g075/don 0.1118. P@15/MAP beaters add prod/goff/doff
    (0.0359/0.0380 — P is a hair above the bar, 0.035932 vs 0.0359) and
    off/g075/doff (0.0363/0.0370).
- Lever decomposition (G set): penalty removal ≈ +0.0076 R@15
  (prod→off at g015: 0.0989→0.1065); genre-off removal ≈ +0.0084
  (g015→goff, both penalty settings); combined 0.0160 ≈ E0's −0.0164
  prediction (confirmed within 2.4%). Genre strength is monotone
  HARMFUL on R: 0.075 < 0.15 < 0.3 in every penalty setting (the boost
  hurts recall; it only ever trades P↔MAP at the margin).
- Dedup arm (BUG #7): **+0.0005 mean ΔR** across all 8 penalty/genre
  combos — uniform +0.0004/+0.0005, directionally consistent, but ~4×
  below E0's ~+0.0020 estimate. Mechanism confirmed (fan-out dups:
  130 catalog items ×2–5 metadata rows, max 5×; dup users
  prod/g015/doff 96,217 → don 0), but the freed rank slot is refilled
  by the next pool item which is mostly a miss at rank ≤15, so R gain
  is marginal; P@15 and MAP actually DROP slightly under dedup
  (duplicate slots count at every occurrence in slot-semantics
  P/MAP — deduping removes counted duplicate hit slots). Dedup is
  therefore a NEUTRAL-to-slightly-negative KPI move as measured; its
  value is cleanliness (no wasted slots), not recall. Stays an
  EXPERIMENTAL arm — permanent ALSModelPipeline.py fix = separate user
  decision pending review of these numbers.
- Artifacts: report /tmp/opencode/t5_reports/rank_results.md;
  rank_grid.csv (16 rows) + rank_strata.csv (48 rows); GCS
  gs://wynk-ml-workspace/_temp/harshith/als/rr_t5_v{pen}_{gen}_{dedup}/
  (16 folders × 14 parts = 224 objects, als_novel schema; object-level
  size verify 224/224 + MD5 spot-check 16/16 + read-back row/width
  checks); log /tmp/opencode/t5_rr_local.log (run #5).

## ENVIRONMENT PITFALLS (observed during J1/J4 runs, 2026-12-04)

- **CLUSTER ROOT-CAUSE (parent investigation 2026-12-04 ~19:07):** the shared
  production ML cluster is **autoscaling inward** — `yarn node -list` shows
  only 6 nodes; 4 of app _3004's (E0 attempt 3) executor nodes (sw-1w9,
  sw-1fs9, sw-3fl5, sw-6r8w) are NO LONGER in the cluster. Attempt 2 had
  preemption + executor removal 17:54–18:07; attempt 3 had ZERO preemptions
  but the same 97–98% row loss → node evictions mid-run are the consistent
  factor. Cached ~2.4M-row user frames lose nearly all rows at downstream
  joins when their executors vanish.
- **STANDING RULE for every T5 experiment (YARN or local): large user-frame
  joins (>~1M rows) are NOT trusted from Spark shuffle/cache — on YARN or
  local (local joins observed non-deterministic too: same frame pair → 75K
  vs 294K counts across sessions, J4).** Mitigations, in order of
  preference: (1) compute deterministically driver-side (pyarrow/numpy,
  chunked) from a byte-exact local mirror; (2) if YARN Spark is unavoidable,
  per-frame count guards (tol 2%) + an independent driver-side sample
  recomputation cross-check (100k users, pure Python, tol 1e-3); abort +
  report loudly on mismatch.
- `approxQuantile` triggers an internal broadcast join; at full scale
  (2.36M rows) it exceeds the default autoBroadcastJoinThreshold → fix =
  `spark.sql.autoBroadcastJoinThreshold=-1` per session (applied in
  scripts/t5_e0_diagnostics.py).
- Consequence for E1/E3: their eval steps (rec-table ⋈ ground truth on
  YARN) must be guard-hardened per the standing rule BEFORE launch; local
  deterministic eval against a mirror is the reference path.

## DECISION LOG

| # | date | decision | ref |
|---|---|---|---|
| 1 | 2026-12-04 | E0→E3 approved for background subagent execution; start after user reads the 2026-12-04 reply; E2 held | user msg |
| 2 | 2026-12-04 | Experiment detail split out of PROJECT_TRACKER.md into this file | user msg |
| 3 | 2026-12-04 | GO for phases 1–3 + side experiments (LFM fix+eval, ensemble); subagents; report findings; all tracked here | user msg beat 2 |
| 4 | 2026-12-04 | KPI suite (§9) = RECORD ONLY, not decision input until user review | user msg beat 2 |
| 5 | 2026-12-04 | E2 (ensemble) UNHELD as an experiment per user; MLflow access unauthorized → standing rule: no unapproved systems | user msg beat 2 |
| 6 | 2026-12-04 | E0 YARN path BLOCKED (3 attempts; cluster autoscale-in evicting executor nodes mid-run → 97–98% silent row loss in large cached frames) → PIVOT to deterministic local rerun (byte-exact GCS mirror + driver-side computation, zero YARN) — within approved E0 scope (read-only on GCS, same KPIs) | parent, cluster investigation (yarn node -list + app _3004 forensics) |
| 7 | 2026-12-04 | STANDING RULE: large user-frame joins not trusted from Spark shuffle (YARN or local); guard + driver cross-check mandatory; E1/E3 evals to be hardened before launch | parent, J1/J4 evidence |
| 8 | 2026-12-04 | E0 complete (local deterministic); findings: truncation binding (Reach@100 53.9% of @1000) + re-rank cost −0.0164 = whole production gap; union headroom +0.0386 → J2/J5 launched; re-rank audit = new experiment PENDING user OK; als_novel dup slots flagged BUG #7 candidate | E0 report + user GO beat 2 |
| 9 | 2026-12-06 | Re-rank audit (ablate/tune penalty+genre on existing model) + BUG #7 als_novel dedup APPROVED — framed by user "as an experiment" → J6 16-variant grid; dedup is an experimental arm, NO permanent user-code change until results reviewed (permanent fix = separate follow-up OK) | user msg 2026-12-06 |
| 10 | 2026-12-06 | INFRA INCIDENT + RETRY: model-server ECONNREFUSED killed J2/J5 subagent sessions mid-run (no work lost: scripts on disk, ENS smoke-verified 9×, E1 pre-smoke, GCS targets empty); same-day GCS `ls -d` directory listing flakiness (object-level ops fine) → relaunched both with state-resume briefs; GCS write verification now at file level; J6 launched in the same wave | parent, incident forensics (ps/logs/gsutil checks) |
| 11 | 2026-12-06 | J6 RESULTS: re-rank removal is the lever — off/goff/doff 0.0378/0.1149/0.0398 beats the Apriori bar on P+R+MAP (first ALS variant to do so); prod penalty+genre re-rank costs −0.0160 R@15 (E0 prediction confirmed); genre boost monotone harmful; dedup arm = +0.0005 mean ΔR (below E0's ~+0.0020 estimate; P/MAP drop slightly under slot semantics) → dedup stays EXPERIMENTAL arm, no permanent ALSModelPipeline.py change; permanent re-rank/dedup fix = separate user decision after results review | J6 run #5 final grid (rank_results.md) + user approval framing (row 9) |
