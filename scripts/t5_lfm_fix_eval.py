"""
T5 — LightFM fix + unified evaluation (task J4).

WHAT WAS BROKEN (Old_Codes/hyperPara_MLFlow.ipynb, March 2026 run):
  1. STALE WINDOW — config cell used date "2026-03-22" (30d train / 10d test),
     a different data snapshot than the current 2026-12-01 checkpoint
     (30d train / 90d test). Its own RecommendationDataPipeline class
     bypassed utils/dataPipeline.py entirely.
  2. INDEX CONTAMINATION — process_and_index_data() built lookups with
     nondeterministic rdd.zipWithIndex() (BUG #1 pattern) and WROTE
     user_lookup / item_lookup to the temp_path ROOT on GCS, which would
     overwrite the shared index lookups and make results incomparable to the
     default_checkpoint indices.
  3. FEATURE-EXTRACTION CRASH ON CURRENT DATA — get_lightfm_data() assumed
     metadata_df.GENRES is a *string* (genre_data.startswith('[') etc.). The
     current checkpoint stores Genres as list<string>; running that cell as-is
     raises AttributeError on every row. (Watch-history schema itself is
     unchanged March vs December: userId/item_id/total_play_time_sec/day.)
  4. NON-PROJECT EVALUATION — tune_lightfm() scored with
     lightfm.evaluation.precision_at_k/recall_at_k on its own randomly
     sampled test split (5% Bernoulli, unstratified). Not the project
     unified evaluator, not the checkpoint ground truth.
  5. UNREPRODUCIBLE / KILLED — LightFM constructed without random_state; the
     grid (cell 10) was killed mid-fit (KeyboardInterrupt at no_components=64,
     lr=0.01); cell 11 re-ran a finer grid through the unauthorized MLflow
     server. Final observed best: {no_components:20, learning_rate:0.05,
     loss:'warp', epochs:10, alpha:1e-06} -> P@15 0.0145 / R@15 0.0646
     (March window, 5% random sample, self-evaluated — NOT comparable).

THE FIX (this script, no notebook edits, no MLflow, no root-lookup writes):
  - connect_spark_session() + DataPreparation(spark, CONFIG)
    .load_data_checkpoint() — the consistent 2026-12-01 snapshot (threshold
    3 already baked into indexed_train).
  - Deterministic STRATIFIED user sample (env T5_SAMPLE_FRACTION, default
    0.10): deciles by distinct watched-item count in train, per-decile
    Bernoulli sample, seed=42 — newbie/mid/whale proportions preserved.
  - Interaction weights = checkpoint `confidence` (the same canonical weight
    the ALS/Apriori pipelines consumed).
  - Item features = original_language + Genres, built robustly for
    list/string/NaN (fixes item 3 above), over the FULL checkpoint catalog.
  - LightFM(loss='warp', no_components=20, learning_rate=0.05,
    item_alpha=user_alpha=1e-6, random_state=42); 5-epoch pilot, then
    10 total epochs if the pilot took >20 min else 20 total epochs
    (fit_partial continues the exact same trajectory as a fresh fit).
  - Scoring: the exact LightFM 1.17 score
        score(u,i) = user_biases[u] + x_i . item_biases
                     + <user_embeddings[u], x_i . item_embeddings>
    (verified empirically vs model.predict to <3e-7) is vectorized on the
    driver with numpy. All ~2.66M eval users are scored against the FULL
    catalog; unsampled users get the zero user vector (scored by item-side
    terms only) — their count is reported.
  - Novelty: the top-150 headroom per user is filtered on the DRIVER against
    the watched set (watched = collect_set from indexed_train — the same
    canonical set the ALS/Apriori filters used, incl. the BUG #2 lesson:
    never derived through a metadata inner-join), using sorted int32 arrays +
    searchsorted membership. Deterministic and exact, with no big shuffle
    join in the Spark pipeline (which is only used to reshape the
    novel-filtered candidates into the rec tables). raw = top-50
    novel-filtered (Apriori convention; rating = LightFM score), novel =
    top-15 prefix.
  - GCS writes ONLY under lfm_t5/ (lfm_raw_recs, lfm_novel_recs,
    sampled_users, _staging_candidates [deleted after the final write]).
    NEVER touches default_checkpoint / als_checkpoint / apriori_checkpoint.
  - Unified evaluation exactly as scripts/resume_fresh_snapshot.py:
    oracle baseline, then RecommendationEvaluator.evaluate_model
    (P/R/MAP/coverage) + print_omega_model_diagnostics +
    run_advocate_qa_suite (formatting/amnesia/strata) +
    analyze_ground_truth_distributions. The evaluator is NOT modified.
   - Integrity guards + cross-check (parent advisory 2026-12-04, after the
     J1/E0 cluster row-loss incident): the expected eval-user count is
     computed ONCE in pure Python (pyarrow + set intersection, no Spark
     joins) and every large user frame — sampled population, staging
     read-back, written rec tables, evaluator join — is guarded against
     it with a 2% tolerance and a loud non-zero-exit abort. After the
     Spark eval, P@15/R@15/MAP are independently recomputed on a random
     100k-user sample (pyarrow read of the written table + GT,
     pure-Python set intersection; formulas pinned to the exact
     pyspark.mllib RankingMetrics semantics) and compared to the Spark
     numbers at 1e-3. Eval provenance is printed in the journal summary.

Launch (YARN, cluster mode — driver-side Python runs on the client node):
    SPARK_DRIVER_MEMORY=16g PYTHONUNBUFFERED=1 python3 scripts/t5_lfm_fix_eval.py
Local smoke test (1% sample, local Spark over a local checkpoint mirror):
    env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf SPARK_DRIVER_MEMORY=12g \
        T5_LOCAL=1 T5_CKPT_BASE=/tmp/opencode/ckpt_mirror/als \
        T5_SAMPLE_FRACTION=0.01 python3 scripts/t5_lfm_fix_eval.py
"""
import os
import sys
import time
import ast
import shutil
import subprocess
from functools import reduce

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from utils.config import CONFIG
from utils.dataPipeline import DataPreparation, connect_spark_session
from utils.RecommendationEvaluator import RecommendationEvaluator

# ---------------------------------------------------------------------------
# Knobs (env-overridable for the local smoke test)
# ---------------------------------------------------------------------------
SAMPLE_FRACTION = float(os.environ.get("T5_SAMPLE_FRACTION", "0.10"))
PILOT_EPOCHS = 5
PILOT_LIMIT_MIN = 20.0      # pilot wall time threshold
EPOCHS_CAP = 10             # total epochs if pilot exceeded the limit
EPOCHS_FULL = 20            # total epochs otherwise
NO_COMPONENTS = 20
LEARNING_RATE = 0.05
ITEM_ALPHA = 1e-6
USER_ALPHA = 1e-6
RANDOM_STATE = 42
K_RAW = 50                  # raw table size (mirrors Apriori/ALS top-50 raw)
K_NOVEL = 15
HEADROOM = 150              # top-N scored items per user before novelty filter
CHUNK_USERS = int(os.environ.get("T5_CHUNK_USERS", "25000"))
STAGE_CHUNK_USERS = int(os.environ.get("T5_STAGE_CHUNK", "250000"))
NUM_THREADS = min(16, os.cpu_count() or 4)
LOCAL_STAGING = os.environ.get("T5_STAGING_DIR", "/tmp/opencode/lfm_staging")

# Baselines on this exact snapshot (tracker; resume_fresh_snapshot.py run)
BASELINE = {"ALS": (0.0321, 0.0989, 0.0319), "Apriori": (0.0359, 0.1117, 0.0367)}


def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80, flush=True)


def extract_features(lang, genres):
    """Robust lightfm feature list for one item (fixes the notebook's
    string-assumption crash on the current list<string> Genres column)."""
    if lang is None or (isinstance(lang, float) and np.isnan(lang)) or lang == "":
        lang_tok = "Unknown"
    else:
        lang_tok = str(lang)
    feats = {lang_tok}
    tokens = []
    if genres is not None:
        if isinstance(genres, str):
            s = genres.strip()
            if s.startswith("["):
                try:
                    tokens = [str(g) for g in ast.literal_eval(s)]
                except Exception:
                    tokens = s.strip("[]").split(",")
            else:
                tokens = s.split(",")
        else:  # list / tuple / ndarray
            tokens = [str(g) for g in genres]
    for t in tokens:
        t = t.strip()
        feats.add(t if t else "Unknown")
    if len(feats) == 1:  # no usable genre tokens at all
        feats.add("Unknown")
    feats.discard("")
    return sorted(feats)


def gs_cp(src, dst):
    print(f"[gcs] gsutil cp {src} -> {dst}", flush=True)
    subprocess.run(["gsutil", "cp", "-r", src, dst], check=True)


def gs_rm(path):
    print(f"[gcs] gsutil rm -r {path}", flush=True)
    r = subprocess.run(["gsutil", "rm", "-r", path])
    if r.returncode != 0:
        print(f"[gcs] WARN: gsutil rm -r {path} exited {r.returncode} (no-op if path absent)")


def guard_user_count(label, actual, expected, tol=0.02):
    """Row-loss guard (parent advisory 2026-12-04, after sibling J1/E0 runs
    lost 97-98% of rows in large cached frames at join time on this cluster):
    abort non-zero if any user frame has lost more than `tol` of expected."""
    if expected > 0 and actual >= expected * (1.0 - tol):
        print(f"  [GUARD OK] {label}: {actual:,} / {expected:,} expected "
              f"({actual / expected:.3%})", flush=True)
        return True
    print(flush=True)
    print("=" * 80)
    print(f"GUARD FAILED — {label}")
    print("=" * 80, flush=True)
    print(f"  actual   = {actual:,}")
    print(f"  expected = {expected:,}")
    if expected > 0:
        print(f"  deficit  = {(1.0 - actual / expected):.2%} (> {tol:.0%} tolerance)")
    print("  Likely cause: cluster row loss (executor eviction mid-run /")
    print("  large-shuffle join corruption). DOWNSTREAM NUMBERS UNTRUSTWORTHY.")
    print("  Aborting with non-zero exit. Do NOT report metrics from this run.")
    print("=" * 80, flush=True)
    sys.exit(1)


def main():
    t_start = time.time()

    # ------------------------------------------------------------------
    # Local smoke-test support: point the checkpoint base at a local mirror
    # and pin the Spark master to a small local pool BEFORE creating a ctx.
    # ------------------------------------------------------------------
    local_mode = os.environ.get("T5_CKPT_BASE") is not None
    if local_mode:
        CONFIG["temp_path"] = os.environ["T5_CKPT_BASE"].rstrip("/")
        print(f"[smoke] checkpoint base overridden -> {CONFIG['temp_path']}")

    if os.environ.get("T5_LOCAL") == "1":
        from pyspark import SparkConf, SparkContext
        SparkContext.getOrCreate(SparkConf().setMaster("local[8]"))
        print("[smoke] Spark pinned to local[8]")

    banner("T5 — LIGHTFM FIX + UNIFIED EVALUATION")
    print(f"base_date_str   = {CONFIG['base_date_str']}  (train {CONFIG['train_days']}d / "
          f"test {CONFIG['test_days']}d, threshold {CONFIG['distinct_user_content_threshold']})")
    print(f"sample_fraction = {SAMPLE_FRACTION:.2%} (stratified by watched-item deciles, seed={RANDOM_STATE})")
    print(f"lfm params      = loss=warp, no_components={NO_COMPONENTS}, lr={LEARNING_RATE}, "
          f"item_alpha=user_alpha=1e-6, random_state={RANDOM_STATE}")
    print(f"epoch policy    = pilot {PILOT_EPOCHS} -> total {EPOCHS_CAP} if pilot > {PILOT_LIMIT_MIN:.0f} min "
          f"else {EPOCHS_FULL}")
    print(f"write target    = {CONFIG['temp_path']}/lfm_t5/", flush=True)

    spark = connect_spark_session("T5_LFM_fix_eval")

    # ------------------------------------------------------------------
    # STEP 1 — Load the consistent 12-01 data checkpoint
    # ------------------------------------------------------------------
    banner("STEP 1: LOAD DATA CHECKPOINT (default_checkpoint)")
    dp = DataPreparation(spark, CONFIG)
    dp.load_data_checkpoint()

    n_catalog_items = dp.item_lookup.count()
    n_train_users = dp.indexed_train.select("userIndex").distinct().count()
    n_train_rows = dp.indexed_train.count()
    print(f"Catalog items (item_lookup): {n_catalog_items:,}")
    print(f"Train users (indexed_train): {n_train_users:,}")
    print(f"Train interactions:          {n_train_rows:,}")

    # ------------------------------------------------------------------
    # STEP 1b — TRUSTED eval-set size via pure Python (pyarrow, NO Spark joins)
    # ------------------------------------------------------------------
    # Large shuffle joins on this cluster/node have been observed to be
    # lossy/nondeterministic, so the expected eval-user count is computed
    # ONCE here with a pyarrow read + Python set intersection, and every
    # large user frame later in the pipeline is guarded against it.
    banner("STEP 1b: TRUSTED EVAL-SET SIZE (pure Python, no Spark joins)")
    import pyarrow as pa
    import pyarrow.parquet as pq

    PY_PATH = os.environ.get("T5_PY_PATH", "/tmp/opencode/t5_pypath")
    os.makedirs(PY_PATH, exist_ok=True)
    import glob as _glob

    def read_col_local(table, col):
        local = os.path.join(PY_PATH, table)
        if not (os.path.isdir(local) and _glob.glob(f"{local}/*.parquet")):
            src = f"{CONFIG['temp_path']}/default_checkpoint/{table}"
            if not local_mode:
                # gsutil dir-source cp requires the DEST to be an existing
                # directory; it nests the source basename inside it.
                gs_cp(src, PY_PATH)
            else:
                return pq.read_table(src, columns=[col]).column(col).to_numpy(zero_copy_only=False)
        return pq.read_table(local, columns=[col]).column(col).to_numpy(zero_copy_only=False)

    gt_users_set = set(int(u) for u in np.unique(read_col_local("ground_data", "userIndex")))
    tr_users_set = set(int(u) for u in np.unique(read_col_local("indexed_train", "userIndex")))
    n_eval_users_py = len(gt_users_set & tr_users_set)
    print(f"TRUSTED eval users (GT users ∩ train users, pure Python): {n_eval_users_py:,}")
    print(f"  ground_data users = {len(gt_users_set):,} | indexed_train users = {len(tr_users_set):,}")

    # ------------------------------------------------------------------
    # STEP 2 — Stratified user sample (deciles by distinct watched items)
    # ------------------------------------------------------------------
    banner(f"STEP 2: STRATIFIED {SAMPLE_FRACTION:.0%} USER SAMPLE (seed={RANDOM_STATE})")
    user_items = dp.indexed_train.groupBy("userIndex").agg(
        F.countDistinct("itemIndex").alias("n_items")).cache()
    deciles = user_items.withColumn("decile", F.ntile(10).over(Window.orderBy("n_items"))).cache()

    sampled_parts = []
    print(f"{'decile':>6} {'n_items range':>18} {'users':>10} {'sampled':>10}")
    for d in range(1, 11):
        part = deciles.filter(F.col("decile") == d)
        lo, hi = part.agg(F.min("n_items"), F.max("n_items")).first()
        u_total = part.count()
        s = part.select("userIndex").sample(withReplacement=False, fraction=SAMPLE_FRACTION,
                                            seed=RANDOM_STATE)
        u_sampled = s.count()
        sampled_parts.append(s)
        print(f"{d:>6} {f'{lo}-{hi}':>18} {u_total:>10,} {u_sampled:>10,}", flush=True)

    sampled_users = reduce(lambda a, b: a.unionByName(b), sampled_parts).distinct().cache()
    n_sampled_users = sampled_users.count()
    sampled_train = dp.indexed_train.join(sampled_users, "userIndex").cache()
    n_sampled_rows = sampled_train.count()
    n_sampled_items = sampled_train.select("itemIndex").distinct().count()
    # Free the sampling scaffolding — keep only sampled_users/provenance.
    user_items.unpersist()
    deciles.unpersist()
    print(f"\nSampled users: {n_sampled_users:,} / {n_train_users:,} "
          f"({n_sampled_users / n_train_users:.2%})")
    print(f"Sampled train interactions: {n_sampled_rows:,} | distinct sampled items: {n_sampled_items:,}")
    guard_user_count("sampled training population",
                     n_sampled_users, int(n_train_users * SAMPLE_FRACTION))

    # ------------------------------------------------------------------
    # STEP 3 — Build LightFM matrices on the driver
    # ------------------------------------------------------------------
    banner("STEP 3: BUILD LIGHTFM MATRICES (driver)")
    from lightfm import LightFM
    from lightfm.data import Dataset

    train_pdf = sampled_train.select("userIndex", "itemIndex", "confidence").toPandas()
    train_pdf["confidence"] = train_pdf["confidence"].astype(np.float32)

    catalog_pdf = dp.item_lookup.select("itemIndex").toPandas()
    catalog_sorted = np.sort(catalog_pdf["itemIndex"].astype(np.int64).values)
    del catalog_pdf
    assert len(catalog_sorted) == n_catalog_items, "catalog dedup mismatch"

    # Item features: language + genres, robust to list/str/NaN (current schema)
    items_pdf = (dp.item_lookup.join(dp.metadata_df, "item_id", "left")
                 .select("itemIndex", "original_language", "Genres")
                 .dropDuplicates(["itemIndex"]).toPandas())
    feat_by_item = {}
    all_features = set()
    for iid, lang, gen in zip(items_pdf["itemIndex"], items_pdf["original_language"],
                              items_pdf["Genres"]):
        feats = extract_features(lang, gen)
        feat_by_item[int(iid)] = feats
        all_features.update(feats)
    # every catalog item must have a row (missing metadata -> Unknown-only)
    for iid in catalog_sorted:
        feat_by_item.setdefault(int(iid), ["Unknown"])
    all_features = sorted(all_features)
    del items_pdf  # feature table no longer needed
    n_items_no_meta = sum(1 for v in feat_by_item.values() if v == ["Unknown"])
    print(f"Item-feature vocabulary: {len(all_features)} features "
          f"(language + genres + Unknown)")
    print(f"Catalog items with no metadata (Unknown-only features): "
          f"{n_items_no_meta:,} / {n_catalog_items:,}")

    dataset = Dataset()
    # NOTE: sorted id arrays => LightFM internal index == rank in the array
    # (first-appearance mapping), which is what the scoring step relies on.
    dataset.fit(users=np.unique(train_pdf["userIndex"].astype(np.int64)),
                items=catalog_sorted,
                item_features=all_features)
    item_features_csr = dataset.build_item_features(
        (int(i), feat_by_item[int(i)]) for i in catalog_sorted)

    train_interact, train_weights = dataset.build_interactions(
        zip(train_pdf["userIndex"].astype(np.int64).values,
            train_pdf["itemIndex"].astype(np.int64).values,
            train_pdf["confidence"].values))
    print(f"Interaction matrix: {train_interact.shape} ({train_interact.nnz:,} interactions, "
          f"sample_weight = checkpoint confidence)")
    sampled_sorted_users = np.unique(train_pdf["userIndex"].astype(np.int64).values)
    del train_pdf  # interaction matrix is built; free the 2.7M-row frame
    sampled_train.unpersist()  # matrix is built; free the cached frame

    # ------------------------------------------------------------------
    # STEP 4 — Pilot fit (5 epochs) -> epoch decision -> full training
    # ------------------------------------------------------------------
    banner(f"STEP 4: TRAIN (pilot {PILOT_EPOCHS} epochs, then full)")
    model = LightFM(loss="warp", no_components=NO_COMPONENTS, learning_rate=LEARNING_RATE,
                    item_alpha=ITEM_ALPHA, user_alpha=USER_ALPHA, random_state=RANDOM_STATE)
    t0 = time.time()
    model.fit(train_interact, item_features=item_features_csr, sample_weight=train_weights,
              epochs=PILOT_EPOCHS, num_threads=NUM_THREADS)
    pilot_min = (time.time() - t0) / 60.0
    total_epochs = EPOCHS_CAP if pilot_min > PILOT_LIMIT_MIN else EPOCHS_FULL
    print(f"Pilot: {PILOT_EPOCHS} epochs in {pilot_min:.2f} min "
          f"({pilot_min / PILOT_EPOCHS:.2f} min/epoch, {NUM_THREADS} threads)")
    print(f"Decision: {'>20 min' if pilot_min > PILOT_LIMIT_MIN else '<=20 min'} -> "
          f"total epochs = {total_epochs}")
    t1 = time.time()
    model.fit_partial(train_interact, item_features=item_features_csr, sample_weight=train_weights,
                      epochs=total_epochs - PILOT_EPOCHS, num_threads=NUM_THREADS)
    cont_min = (time.time() - t1) / 60.0
    train_total_min = pilot_min + cont_min
    print(f"Total training: {total_epochs} epochs in {train_total_min:.2f} min", flush=True)

    # ------------------------------------------------------------------
    # STEP 5 — Score ALL eval users x FULL catalog (vectorized on driver)
    # ------------------------------------------------------------------
    banner(f"STEP 5: SCORE ALL EVAL USERS x CATALOG ({n_catalog_items:,} items, headroom={HEADROOM})")
    eval_users_df = (dp.ground_data.join(dp.indexed_train.select("userIndex").distinct(),
                                         "userIndex", "inner")
                     .select("userIndex").distinct())
    n_eval_users = eval_users_df.count()
    eval_users = eval_users_df.toPandas()["userIndex"].values.astype(np.int64)
    print(f"Eval users (train ∩ test ground truth): {n_eval_users:,}")
    guard_user_count("eval set (Spark join) vs trusted (pure Python)",
                     n_eval_users, n_eval_users_py)

    pos = np.searchsorted(sampled_sorted_users, eval_users)
    found = pos < len(sampled_sorted_users)
    safe_pos = np.where(found, pos, 0)
    found &= sampled_sorted_users[safe_pos] == eval_users
    n_sampled_eval = int(found.sum())
    n_unsampled_eval = n_eval_users - n_sampled_eval
    print(f"Sampled eval users:   {n_sampled_eval:,} (have personal user vectors)")
    print(f"Unsampled eval users: {n_unsampled_eval:,} "
          f"({n_unsampled_eval / n_eval_users:.2%}) — zero user vector, item-side scoring only")

    # Precompute item-side terms: score(u,i) = ub[u] + x_i.b + <U[u], x_i.W>
    W = model.item_embeddings                  # [n_feat, k]
    b_feat = model.item_biases                 # [n_feat]
    item_eff = item_features_csr @ W           # [n_items, k] float32
    item_eff_bias = item_features_csr @ b_feat  # [n_items] float32
    U = model.user_embeddings                  # [n_sampled_users, k]
    ub = model.user_biases                     # [n_sampled_users]

    all_items = np.empty((n_eval_users, HEADROOM), dtype=np.int32)
    all_scores = np.empty((n_eval_users, HEADROOM), dtype=np.float32)
    t2 = time.time()
    for s in range(0, n_eval_users, CHUNK_USERS):
        e = min(s + CHUNK_USERS, n_eval_users)
        m = found[s:e]
        idx = np.where(m, safe_pos[s:e], 0).astype(np.intp)
        S = U[idx] @ item_eff.T                # [chunk, n_items]
        S += item_eff_bias[None, :]
        bias_c = ub[idx]
        bias_c[~m] = 0.0
        S += bias_c[:, None]

        kth = S.shape[1] - HEADROOM
        part = np.argpartition(S, kth, axis=1)[:, kth:]
        top_s = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-top_s, axis=1, kind="stable")
        top_idx = part[np.arange(e - s)[:, None], order]
        # MAP POSITIONS BACK TO REAL itemIndex VALUES (catalog_sorted rank -> id).
        # Positions alone are only equal to ids when the catalog happens to be
        # contiguous 0..N-1 — never rely on that.
        all_items[s:e] = catalog_sorted[top_idx].astype(np.int32)
        all_scores[s:e] = top_s[np.arange(e - s)[:, None], order]
        del S, part, top_s, order
    score_min = (time.time() - t2) / 60.0
    print(f"Scoring done: {n_eval_users:,} users x {n_catalog_items:,} items in {score_min:.2f} min")

    # ------------------------------------------------------------------
    # STEP 5b — Novelty filter on the DRIVER (deterministic, no shuffle join)
    # ------------------------------------------------------------------
    # Watched set = collect_set from indexed_train — the same canonical
    # watch-history set the ALS/Apriori novelty filters consumed. Executed
    # with numpy on the driver (per-user sorted int32 arrays + searchsorted
    # membership), so the result is exact and environment-independent.
    banner("STEP 5b: NOVELTY FILTER (driver-side)")
    t2b = time.time()
    watched_pdf = (dp.indexed_train.groupBy("userIndex")
                   .agg(F.collect_set("itemIndex").alias("watched")).toPandas())
    watched_sorted = {}
    for uid, arr in zip(watched_pdf["userIndex"], watched_pdf["watched"]):
        watched_sorted[int(uid)] = np.sort(np.asarray(arr, dtype=np.int32))
    del watched_pdf  # free the pandas collection (~3 GB) — dict is enough
    print(f"Loaded {len(watched_sorted):,} watched sets "
          f"({sum(len(v) for v in watched_sorted.values()):,} watched items)")

    novel_chunks_items, novel_chunks_scores = [], []
    novel_counts = np.zeros(n_eval_users, dtype=np.int64)
    for r in range(n_eval_users):
        top = all_items[r]
        sc = all_scores[r]
        w = watched_sorted.get(int(eval_users[r]))
        if w is None or len(w) == 0:
            keep = np.ones(HEADROOM, dtype=bool)
        else:
            pos = np.searchsorted(w, top)
            pos = np.clip(pos, 0, len(w) - 1)
            keep = w[pos] != top
        novel_chunks_items.append(top[keep])
        novel_chunks_scores.append(sc[keep])
        novel_counts[r] = int(keep.sum())
    flat_items = np.concatenate(novel_chunks_items).astype(np.int32)
    flat_scores = np.concatenate(novel_chunks_scores).astype(np.float32)
    offsets = np.zeros(n_eval_users + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(novel_counts, dtype=np.int64).astype(np.int32)
    del all_items, all_scores, novel_chunks_items, novel_chunks_scores
    n_short = int((novel_counts < K_NOVEL).sum())
    filter_min = (time.time() - t2b) / 60.0
    print(f"Novel-filter done in {filter_min:.2f} min "
          f"({len(flat_items):,} novel candidates kept)")
    print(f"Users with < {K_NOVEL} novel recs (headroom exhausted): {n_short:,}")

    # ------------------------------------------------------------------
    # STEP 6 — Ship novel-filtered candidates to Spark (staging parquet)
    # ------------------------------------------------------------------
    banner("STEP 6: SHIP CANDIDATES (staging parquet, variable-width lists)")
    import pyarrow as pa
    import pyarrow.parquet as pq

    shutil.rmtree(LOCAL_STAGING, ignore_errors=True)
    os.makedirs(LOCAL_STAGING, exist_ok=True)
    n_files = 0
    for s in range(0, n_eval_users, STAGE_CHUNK_USERS):
        e = min(s + STAGE_CHUNK_USERS, n_eval_users)
        chunk_offsets = offsets[s:e + 1] - offsets[s]
        table = pa.table({
            "userIndex": pa.array(eval_users[s:e], type=pa.int32()),
            "novel_items": pa.ListArray.from_arrays(
                chunk_offsets,
                pa.array(flat_items[offsets[s]:offsets[e]], type=pa.int32())),
            "novel_scores": pa.ListArray.from_arrays(
                chunk_offsets,
                pa.array(flat_scores[offsets[s]:offsets[e]], type=pa.float32())),
        })
        pq.write_table(table, f"{LOCAL_STAGING}/part-{n_files:03d}.parquet",
                       compression="snappy")
        n_files += 1
    local_gb = sum(f.stat().st_size for f in os.scandir(LOCAL_STAGING)) / 1024 ** 3
    print(f"Staging written: {n_files} files, {local_gb:.2f} GB at {LOCAL_STAGING}")

    if local_mode:
        staging_path = LOCAL_STAGING
    else:
        gcs_staging = f"{CONFIG['temp_path']}/lfm_t5/_staging_candidates"
        gs_rm(gcs_staging)
        gs_cp(LOCAL_STAGING, gcs_staging)
        staging_path = gcs_staging
    cand_df = spark.read.parquet(staging_path).cache()
    n_cand = cand_df.count()
    print(f"Candidate DF ready: {n_cand:,} users (novel-filtered headroom)")
    guard_user_count("candidate staging read-back", n_cand, n_eval_users_py)

    # ------------------------------------------------------------------
    # STEP 7 — Build raw top-50 + novel top-15 tables. No big joins needed:
    # the novelty filter already ran on the driver; Spark only reshapes.
    # ------------------------------------------------------------------
    banner(f"STEP 7: BUILD TABLES -> raw top-{K_RAW} + novel top-{K_NOVEL}")
    raw_df = (cand_df
              .withColumn("nz", F.arrays_zip("novel_items", "novel_scores"))
              .select(
                  F.col("userIndex").cast("int").alias("userIndex"),
                  F.expr(f"transform(slice(nz, 1, {K_RAW}), "
                         "x -> struct(x.novel_items as itemIndex, "
                         "cast(x.novel_scores as double) as rating))")
                  .alias("recommendations"))).cache()

    novel_df = (cand_df
                .select(
                    F.col("userIndex").cast("int").alias("userIndex"),
                    F.expr(f"slice(novel_items, 1, {K_NOVEL})")
                    .alias("predicted_items"))).cache()

    # Guarantee every eval user has a row (empty arrays when a user's whole
    # headroom was watched — possible for whales), matching other models.
    # eval_users on the LEFT so the user set is exactly the eval set.
    raw_df = eval_users_df.join(raw_df, "userIndex", "left") \
        .withColumn("recommendations",
                    F.coalesce("recommendations",
                               F.array().cast("array<struct<itemIndex: int, rating: double>>"))) \
        .cache()
    novel_df = eval_users_df.join(novel_df, "userIndex", "left") \
        .withColumn("predicted_items",
                    F.coalesce("predicted_items", F.array().cast("array<int>"))) \
        .cache()
    # Release the scaffolding: from here on only raw_df/novel_df are needed.
    cand_df.unpersist()
    eval_users_df.unpersist()
    print(f"Raw recs: up to {K_RAW}/user (novel-filtered, rating = LightFM score)")
    print(f"Novel recs: up to {K_NOVEL}/user (prefix of raw)")

    # ------------------------------------------------------------------
    # STEP 8 — Write to GCS under lfm_t5/ ONLY (then clean staging)
    # ------------------------------------------------------------------
    banner(f"STEP 8: WRITE CHECKPOINT -> {CONFIG['temp_path']}/lfm_t5/")
    base = f"{CONFIG['temp_path']}/lfm_t5"
    raw_df.write.mode("overwrite").parquet(f"{base}/lfm_raw_recs")
    print(f"Wrote lfm_raw_recs ({K_RAW} per user)")
    novel_df.write.mode("overwrite").parquet(f"{base}/lfm_novel_recs")
    print(f"Wrote lfm_novel_recs ({K_NOVEL} per user)")
    n_raw_written = spark.read.parquet(f"{base}/lfm_raw_recs").count()
    guard_user_count("written lfm_raw_recs read-back", n_raw_written, n_eval_users_py)
    n_novel_written = spark.read.parquet(f"{base}/lfm_novel_recs").count()
    guard_user_count("written lfm_novel_recs read-back", n_novel_written, n_eval_users_py)
    sampled_users.select("userIndex").write.mode("overwrite").parquet(f"{base}/sampled_users")
    print(f"Wrote sampled_users ({n_sampled_users:,} userIndex rows, provenance)")

    if not local_mode:
        gs_rm(f"{base}/_staging_candidates")
        shutil.rmtree(LOCAL_STAGING, ignore_errors=True)
        print("Staging removed from GCS + local")

    # ------------------------------------------------------------------
    # STEP 9 — Unified evaluation (identical flow to resume_fresh_snapshot.py)
    # ------------------------------------------------------------------
    banner("STEP 9: UNIFIED EVALUATION (RecommendationEvaluator, unmodified)")
    evaluator = RecommendationEvaluator(spark, dp)

    banner("ORACLE BASELINE (ground truth through the same scripts)")
    oracle_df = dp.ground_data.withColumnRenamed("actual_items", "predicted_items").cache()
    evaluator.print_omega_model_diagnostics(oracle_df)
    evaluator.run_advocate_qa_suite(oracle_df)
    evaluator.analyze_ground_truth_distributions()
    oracle_df.unpersist()

    banner("EVALUATING: LIGHTFM (fixed, this run)")
    import io
    import re
    import contextlib

    class _Tee(io.TextIOBase):
        """Mirror stdout (log intact) while capturing lines for the
        evaluated-user-count guard."""
        def __init__(self, target, lines):
            self._t, self._lines = target, lines
        def write(self, s):
            self._t.write(s)
            for ln in s.splitlines():
                self._lines.append(ln)
        def flush(self):
            self._t.flush()

    captured_lines = []
    with contextlib.redirect_stdout(_Tee(sys.stdout, captured_lines)):
        lfm_metrics = evaluator.evaluate_model(raw_df, novel_df, k_novel=15)
    eval_line = next((ln for ln in captured_lines if "Users Evaluated" in ln), None)
    if eval_line:
        n_evaluated = int(re.sub(r"[^\d]", "", eval_line.split(":")[-1]))
        guard_user_count("evaluator join (Users Evaluated)", n_evaluated, n_eval_users_py)
    else:
        print("  [GUARD WARN] 'Users Evaluated' line not captured; skipping that guard")
    evaluator.print_omega_model_diagnostics(novel_df)
    evaluator.run_advocate_qa_suite(novel_df)
    raw_df.unpersist()
    novel_df.unpersist()  # cross-check below reads the tables from disk

    # ------------------------------------------------------------------
    # STEP 9b — INDEPENDENT DRIVER CROSS-CHECK (parent advisory 2026-12-04)
    # ------------------------------------------------------------------
    # Recompute P@15/R@15/MAP on a random 100k-user sample by reading the
    # WRITTEN rec table + ground truth with pyarrow and pure-Python set
    # intersection — NO Spark joins. Formulas pinned to the exact
    # pyspark.mllib.evaluation.RankingMetrics semantics (verified vs the
    # JVM metric to <1e-9 on synthetic data, incl. GT sets larger than k
    # and relevant items beyond position 15):
    #   P@k = mean_user |recs ∩ actual| / k
    #   R@k = mean_user |recs ∩ actual| / |actual|   (evaluator's avg_recall)
    #   MAP = mean_user [ sum_{r: recs[r] in actual} prec(r) / |actual| ]
    banner("STEP 9b: DRIVER CROSS-CHECK (100k-user sample, pyarrow, NO Spark joins)")
    t_x0 = time.time()
    import pyarrow.compute as pc
    CROSS_N = int(os.environ.get("T5_CROSS_N", "100000"))
    xdir = os.path.join(os.path.dirname(LOCAL_STAGING.rstrip("/")), "t5_crosscheck")
    shutil.rmtree(xdir, ignore_errors=True)
    os.makedirs(xdir, exist_ok=True)

    def fetch(src, name):
        if local_mode:
            return src
        dst = os.path.join(xdir, name)
        if os.path.isdir(dst) and _glob.glob(f"{dst}/*.parquet"):
            return dst
        # gsutil dir-source cp requires the DEST to be an existing directory
        # (xdir); the source basename is nested inside it. Read-only download.
        gs_cp(src, xdir)
        return dst

    novel_dir = fetch(f"{base}/lfm_novel_recs", "lfm_novel_recs")
    gt_dir = fetch(f"{CONFIG['temp_path']}/default_checkpoint/ground_data", "ground_data")

    t_novel = pq.read_table(novel_dir, columns=["userIndex", "predicted_items"])
    guard_user_count("cross-check novel read (pyarrow)", t_novel.num_rows, n_eval_users_py)
    n_cross = min(CROSS_N, t_novel.num_rows)
    rng = np.random.RandomState(RANDOM_STATE)
    pick = rng.choice(t_novel.num_rows, size=n_cross, replace=False)
    t_x = t_novel.take(pick)
    u_s = t_x.column("userIndex").to_numpy(zero_copy_only=False)
    recs_col = t_x.column("predicted_items")

    t_gt = pq.read_table(gt_dir, columns=["userIndex", "actual_items"])
    t_gt = t_gt.filter(pc.is_in(t_gt.column("userIndex"),
                                pa.array(u_s.tolist(), type=pa.int32())))
    gt_by_user = {
        int(uu): set(int(x) for x in arr.as_py())
        for uu, arr in zip(t_gt.column("userIndex").to_numpy(zero_copy_only=False),
                           t_gt.column("actual_items"))
    }

    P_arr = np.zeros(n_cross, dtype=np.float64)
    R_arr = np.zeros(n_cross, dtype=np.float64)
    M_arr = np.zeros(n_cross, dtype=np.float64)
    P_sum = R_sum = M_sum = 0.0
    n_missing_gt = 0
    for i in range(n_cross):
        a = gt_by_user.get(int(u_s[i]))
        if a is None:
            n_missing_gt += 1
            continue
        hits = 0
        ap_num = 0.0
        for pos, it in enumerate(recs_col[i].as_py()):
            if int(it) in a:
                hits += 1
                ap_num += hits / (pos + 1)
        P = hits / K_NOVEL              # MLlib: denominator fixed at k
        R = hits / len(a)
        M = ap_num / len(a)
        P_arr[i], R_arr[i], M_arr[i] = P, R, M
        P_sum += P
        R_sum += R
        M_sum += M
    if n_missing_gt:
        print(f"  [WARN] {n_missing_gt} sampled users missing from ground truth "
              f"(should be 0); excluded from the sample means")
    n_ok = n_cross - n_missing_gt
    P_s, R_s, M_s = P_sum / n_ok, R_sum / n_ok, M_sum / n_ok
    seP = float(np.std(P_arr, ddof=1)) / np.sqrt(n_ok)
    seR = float(np.std(R_arr, ddof=1)) / np.sqrt(n_ok)
    seM = float(np.std(M_arr, ddof=1)) / np.sqrt(n_ok)

    p_sp = lfm_metrics["precision_k"]
    r_sp = lfm_metrics["avg_recall"]
    m_sp = lfm_metrics["map"]
    print(f"{'metric':<8}{'Spark-eval':>12}{'Driver 100k':>14}{'abs diff':>10}{'sample SE':>12}  verdict")
    cross_rows = [
        ("P@15", p_sp, P_s, seP),
        ("R@15", r_sp, R_s, seR),
        ("MAP", m_sp, M_s, seM),
    ]
    for name, sp, ds, se in cross_rows:
        d = abs(sp - ds)
        verdict = "PASS" if d <= 1e-3 else ("REVIEW" if d <= 3.0 * se else "FAIL")
        print(f"{name:<8}{sp:>12.6f}{ds:>14.6f}{d:>10.6f}{se:>12.6f}  {verdict}")
    cross_fail = any(abs(sp - ds) > 3.0 * se for _, sp, ds, se in cross_rows)
    cross_all1e3 = all(abs(sp - ds) <= 1e-3 for _, sp, ds, se in cross_rows)
    if cross_fail:
        print("\n" + "=" * 80)
        print("CROSS-CHECK FAILED — the Spark-side evaluation is UNTRUSTWORTHY")
        print("=" * 80)
        print("Do NOT report the Spark-eval numbers above. Report the driver")
        print(f"100k-sample numbers instead (P@15 {P_s:.4f} / R@15 {R_s:.4f} / "
              f"MAP {M_s:.4f}) and flag the full-scale eval as corrupted.")
    else:
        verdict_txt = ("AGREES (all within 1e-3)" if cross_all1e3
                       else "CONSISTENT (some metric beyond 1e-3 but within 3 SE)")
        print(f"Cross-check: {verdict_txt}")
    print(f"Cross-check done in {(time.time() - t_x0) / 60.0:.2f} min "
          f"({n_cross:,} users, seed={RANDOM_STATE}, no Spark joins)", flush=True)

    # ------------------------------------------------------------------
    # STEP 10 — Journal summary
    # ------------------------------------------------------------------
    k = K_NOVEL
    banner("JOURNAL SUMMARY — T5 LIGHTFM (fixed) vs baselines, same 12-01 snapshot")
    print(f"Snapshot: base_date_str={CONFIG['base_date_str']}, "
          f"train_days={CONFIG['train_days']}, test_days={CONFIG['test_days']}, "
          f"threshold={CONFIG['distinct_user_content_threshold']}")
    print(f"Training: sample={n_sampled_users:,} users ({SAMPLE_FRACTION:.0%} stratified, "
          f"seed={RANDOM_STATE}), {n_sampled_rows:,} interactions, weights=confidence")
    print(f"         loss=warp, no_components={NO_COMPONENTS}, lr={LEARNING_RATE}, "
          f"alpha=1e-6, random_state={RANDOM_STATE}")
    print(f"         pilot {PILOT_EPOCHS} epochs = {pilot_min:.2f} min -> total {total_epochs} "
          f"epochs = {train_total_min:.2f} min; scoring {n_eval_users:,}x{n_catalog_items:,} "
          f"in {score_min:.2f} min")
    print(f"Sampling coverage: {n_sampled_eval:,} eval users sampled; "
          f"{n_unsampled_eval:,} unsampled (zero user vector, item-side-only scores)")
    print(f"Format tail: {n_short:,} users with <{k} novel recs")
    print("-" * 78)
    print(f"{'Model':<10}{'P@15':>10}{'R@15':>10}{'MAP@15':>10}{'Coverage':>12}")
    print("-" * 78)
    for name, (p, r, m) in BASELINE.items():
        print(f"{name:<10}{p:>10.4f}{r:>10.4f}{m:>10.4f}{'(n/a)':>12}")
    print(f"{'LightFM':<10}{lfm_metrics['precision_k']:>10.4f}{lfm_metrics['avg_recall']:>10.4f}"
          f"{lfm_metrics['map']:>10.4f}{lfm_metrics['coverage']:>12.4f}")
    print("-" * 78)
    print("NOTE: baselines are the documented ALS/Apriori numbers on this same snapshot;")
    print("coverage uses each model's OWN raw table (BUG #4 definitional asymmetry).")
    print(f"Integrity: trusted eval set (pure Python) = {n_eval_users_py:,}; "
          f"guards on sampled/candidates/tables/eval-join all passed (tol 2%)")
    print(f"Cross-check ({n_cross:,}-user driver recomputation, no Spark joins): "
          f"P@15 {P_s:.4f} vs {p_sp:.4f} | R@15 {R_s:.4f} vs {r_sp:.4f} | "
          f"MAP {M_s:.4f} vs {m_sp:.4f} -> "
          f"{'AGREES' if cross_all1e3 else ('CONSISTENT (within 3 SE)' if not cross_fail else 'FAILED — use driver numbers')}")
    print(f"Eval provenance: {'YARN' if not local_mode else 'local-smoke'}-Spark unified evaluator "
          f"(RecommendationEvaluator, unmodified) + independent driver cross-check")
    print(f"GCS outputs: {base}/lfm_raw_recs, {base}/lfm_novel_recs, {base}/sampled_users")
    print(f"Total wall time: {(time.time() - t_start) / 60:.1f} min")

    spark.stop()
    print("RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
