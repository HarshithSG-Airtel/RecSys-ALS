"""
T5 E0 (J1) — READ-ONLY diagnostics: retrieval x ranking decomposition
====================================================================

Answers the T5 root-cause questions from T5_RESEARCH_20261204.md §8 on the
2026-12-01 snapshot (train 08-04..11-01, test 11-02..12-01, threshold 3):

  * Is the ALS top-100 truncation real, and how big?
      Reach(d) = mean_u |truth(u) ∩ pool_top_d(u)| / |truth(u)|
      for d = {100, 200, 500, 1000} (ALS) and the Apriori pool; plus
      UNION reach (ALS@100 ∪ Apriori) — the hybrid headroom number.
  * Pool-gap vs ranking-gap split of the ALS-Apriori difference:
      Lift = R@15 / Reach(pool size); depth curves P@k/R@k/NDCG@k
      (k = 5,10,15,30,50,100) in each pool's OWN order; MRR@100, F1@15.
  * Where the gap lives: strata (newbie/mid/whale per the evaluator QA
      suite definitions) + niche reachability (bottom-50% popularity items
      from the data checkpoint's item_popularity).
  * What a blend could fuse: candidate overlap both directions + Spearman
      rank correlation over shared candidates.

READ-ONLY by construction:
  - loads default_checkpoint + als_checkpoint + apriori_checkpoint only;
  - regenerates deeper ALS raw pools IN MEMORY from the saved ALS model
    weights (als_checkpoint/als_model) — nothing is written back;
  - all outputs go to /tmp/opencode/t5_reports/ (CSVs) + this log.

Pools (all with the user's watched items subtracted, per the task spec —
watched set built from indexed_train exactly as ALSModelPipeline does):
  - ALS@100     : existing als_raw_recs (top-100 raw by ALS rating,
                  UNFILTERED incl. watched — BUG #4 definition; subtracted here)
  - ALS@200/500/1000 : recommendForAllUsers(d) from the saved ALSModel,
                  then subtract watched (E1-compatible "raw@k minus watched")
  - Apriori     : existing apriori_raw_recs = top-50 slice of the full sim
                  pool (watched x top-20 sims, summed score), in score order.
                  RECON VERDICT (printed at run time): the saved table is the
                  pipeline's "raw pool" slice (top-50), NOT the full sim pool —
                  the full pool is not persisted, so Apriori reachability is
                  measured at its raw depth 50.
  - Union       : (ALS@100 pool) ∪ (Apriori pool), unordered — reachability only.

Ordering used for depth curves / MRR / F1 / Spearman:
  - ALS pools   : raw ALS-rating order of the (watched-subtracted) pool
                  (NOT the production penalty+genre re-rank order — that is a
                  separate production number, reported via the sanity eval).
  - Apriori     : its score order (summed sim score desc) — a score column
                  EXISTS in apriori_raw_recs (struct field `rating`), so no
                  rank-proxy fallback is needed; within-user score rank ==
                  position in the saved list, which is what we correlate.

Usage (both modes run in YARN client mode with the node's default conf —
node spark-defaults.conf sets master=yarn; connect_spark_session() forces
deployMode=client):
  smoke (YARN client, ~50k sampled users for pool/curve work, no @1000 regen;
  the sanity evaluate() is full-scale in both modes so it must match the ledger):
    SMOKE=1 SPARK_DRIVER_MEMORY=8g PYTHONUNBUFFERED=1 \
        python3 scripts/t5_e0_diagnostics.py
  production (YARN client, full intersection, all depths):
    SPARK_DRIVER_MEMORY=8g PYTHONUNBUFFERED=1 python3 scripts/t5_e0_diagnostics.py
"""
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.ml.recommendation import ALSModel
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, IntegerType

from utils.dataPipeline import DataPreparation, connect_spark_session
from utils.config import ALS_MODEL_PARAMS, CONFIG
from utils.model_serving import _get_shared_data_prep, get_model

# ----------------------------------------------------------------------
# Run-mode constants
# ----------------------------------------------------------------------
SMOKE = os.environ.get("SMOKE") == "1"
REPORT_DIR = "/tmp/opencode/t5_reports"
KS = [5, 10, 15, 30, 50, 100]                     # depth-curve k values
AL_DEPTHS = [200, 500, 1000] if not SMOKE else [200, 500]
SMOKE_HASH_MOD = 100                              # xxhash64(userIndex) % 100 < 2 (~2%)
SMOKE_HASH_KEEP = 2

# Ledger (2026-12-02 unified eval, INTEGRITY LEDGER) — sanity targets
LEDGER = {
    "als":     {"precision_k": 0.0321, "avg_recall": 0.0989, "map": 0.0319, "coverage": 0.0866},
    "apriori": {"precision_k": 0.0359, "avg_recall": 0.1117, "map": 0.0367, "coverage": 0.3413},
}
SANITY_TOL = 5e-4


def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80, flush=True)


def check_columns(df, name, expected):
    """Recon guard: fail loudly if a checkpoint table lost a column."""
    actual = list(df.columns)
    missing = [c for c in expected if c not in actual]
    print(f"  [recon] {name}: columns = {actual}")
    if missing:
        raise ValueError(f"[recon] {name} missing expected columns {missing}; actual={actual}")
    return df


def mean_of(df, col=None):
    if col is None:
        col = df.columns[0]
    v = df.select(F.mean(col)).collect()[0][0]
    return v if v is not None else 0.0


def assert_full_scale(df, name, expected, tol=0.02):
    """Integrity guard: fail loudly if a cached user frame shrank below
    `expected` (tolerance `tol`). Detects YARN-preemption-induced cached-block
    loss that would otherwise compute silently on a small subset — seen in the
    2026-12-04 production run (2.36M eval set came back as ~57.7k users in the
    pool/curve/strata/overlap frames while `base_df.count()` still reported the
    full count). Every user-frame below must contain ~n_users rows; a shrink is
    never legitimate here, so abort rather than write subset-scale numbers."""
    n = df.count()
    if expected > 0 and n < expected * (1.0 - tol):
        raise RuntimeError(
            f"[integrity] {name}: {n:,} users but expected ~{expected:,} "
            f"({n / expected:.1%}). Cached-frame data loss (likely YARN "
            f"preemption). Aborting to avoid writing subset-scale numbers.")
    print(f"  [integrity] {name}: {n:,} users (expected ~{expected:,}) OK", flush=True)
    return n


def spearman_from_sums(n, sa, sb, sab, sa2, sb2):
    """Pearson correlation of two rank variables from sufficient statistics."""
    cov = n * sab - sa * sb
    var_a = n * sa2 - sa * sa
    var_b = n * sb2 - sb * sb
    if var_a <= 0 or var_b <= 0:
        return 0.0
    return cov / math.sqrt(var_a * var_b)


def log2_prefix(max_m=100):
    """L[m] = sum_{i=1..m} 1/log2(i+1) — ideal DCG for m relevant items."""
    out = [0.0]
    for m in range(1, max_m + 1):
        out.append(out[-1] + 1.0 / math.log2(m + 1))
    return out


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  [csv] wrote {path} ({len(rows)} rows)", flush=True)


def main():
    t0 = time.time()
    mode = "SMOKE (sampled users, no @1000)" if SMOKE else "PRODUCTION (full)"
    banner(f"T5 E0 / J1 — READ-ONLY DIAGNOSTICS ({mode})")
    print(f"base_date_str = {CONFIG['base_date_str']}  (test {CONFIG['test_days']}d / "
          f"train {CONFIG['train_days']}d, threshold={CONFIG['distinct_user_content_threshold']})")
    print(f"GCS base = {CONFIG['temp_path']}   (NO WRITES — read-only experiment)")
    print(f"ALS depths to regenerate: {AL_DEPTHS}   Apriori raw depth: 50 (saved table)")
    print(f"CSV/report dir = {REPORT_DIR}")

    spark = connect_spark_session()
    # Full-scale approxQuantile() internal join exceeds the driver's broadcast
    # limit (seen at 2.3M rows; fine at the 47k-row smoke sample). Documented
    # workaround: disable auto-broadcast joins for this session (explicit
    # F.broadcast() calls are unaffected).
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
    os.makedirs(REPORT_DIR, exist_ok=True)

    # ==================================================================
    # STEP 1 — data checkpoint + both models (BUG #1 pair guards, strict)
    # ==================================================================
    banner("STEP 1: LOAD DATA CHECKPOINT + MODELS (BUG #1 pair consistency guards, strict)")
    # shared data checkpoint (same cached DataPreparation that get_model() uses
    # internally — one GCS read, one cached copy)
    dp = _get_shared_data_prep(spark, CONFIG)

    als = get_model("als", spark, CONFIG, strict=True)
    apriori = get_model("apriori", spark, CONFIG, strict=True)
    als.info()
    apriori.info()

    # ==================================================================
    # STEP 2 — schema recon (exact column names + 3 sample rows each)
    # ==================================================================
    banner("STEP 2: SCHEMA RECON (checkpoint tables)")
    base = CONFIG["temp_path"]
    sources = {
        "als_raw_recs": f"{base}/als_checkpoint/als_raw_recs",
        "als_novel": f"{base}/als_checkpoint/als_novel",
        "apriori_raw_recs": f"{base}/apriori_checkpoint/apriori_raw_recs",
        "apriori_novel_recs": f"{base}/apriori_checkpoint/apriori_novel_recs",
    }
    expected_cols = {
        "als_raw_recs": ("userIndex", "recommendations"),
        "als_novel": ("userIndex", "predicted_items"),
        "apriori_raw_recs": ("userIndex", "recommendations"),
        "apriori_novel_recs": ("userIndex", "predicted_items"),
        "ground_data": ("userIndex", "actual_items"),
        "indexed_train": ("userIndex", "itemIndex", "confidence"),
        "item_lookup": ("item_id", "itemIndex"),
        "item_popularity": ("item_id", "user_count", "popularity_score"),
    }
    recon = {}
    for name, cols in expected_cols.items():
        df = spark.read.parquet(sources[name]) if name in sources else getattr(dp, name)
        check_columns(df, name, cols)
        print(f"  [recon] {name} schema: {df.schema}")
        df.limit(3).show(3, truncate=False, vertical=True)
        recon[name] = df

    # cache the rec tables they are joined repeatedly below (avoids re-reading GCS)
    recon["als_raw_recs"] = recon["als_raw_recs"].cache()
    recon["apriori_raw_recs"] = recon["apriori_raw_recs"].cache()
    dp.item_lookup = dp.item_lookup.cache()

    # struct field names come from the schema (no collect needed)
    als_struct = recon["als_raw_recs"].schema["recommendations"].dataType.elementType
    ap_struct = recon["apriori_raw_recs"].schema["recommendations"].dataType.elementType
    print(f"  [recon] als_raw_recs rec struct fields: {list(als_struct.fieldNames())}")
    print(f"  [recon] apriori_raw_recs rec struct fields: {list(ap_struct.fieldNames())}")
    assert set(als_struct.fieldNames()) >= {"itemIndex", "rating"}, "als raw struct changed"
    assert set(ap_struct.fieldNames()) >= {"itemIndex", "rating"}, "apriori raw struct changed"

    als_raw_len = recon["als_raw_recs"].select(
        F.max(F.size("recommendations")).alias("m")).collect()[0]["m"]
    ap_raw_len = recon["apriori_raw_recs"].select(
        F.max(F.size("recommendations")).alias("m")).collect()[0]["m"]
    n_als_raw = recon["als_raw_recs"].count()
    n_ap_raw = recon["apriori_raw_recs"].count()
    n_ground = dp.ground_data.count()
    print(f"  [recon] als_raw_recs: {n_als_raw:,} users, max list len {als_raw_len}")
    print(f"  [recon] apriori_raw_recs: {n_ap_raw:,} users, max list len {ap_raw_len}")
    print(f"  [recon] ground_data: {n_ground:,} users")
    print(f"  [recon] VERDICT: apriori_raw_recs = top-{ap_raw_len} slice of the full sim pool")
    print(f"          (novelty-filtered, score order) — the FULL sim pool is not persisted,")
    print(f"          so Apriori reachability is measured at its raw depth {ap_raw_len}.")

    # ==================================================================
    # STEP 3 — SANITY CHECK: standard unified evaluate() on both models
    # ==================================================================
    banner("STEP 3: SANITY CHECK — unified evaluate() must reproduce the 2026-12-02 ledger")
    sanity = {}
    for name, model in [("als", als), ("apriori", apriori)]:
        m = model.evaluate(k_novel=15)
        sanity[name] = m
        exp = LEDGER[name]
        ok = all(abs(m[k] - exp[k]) <= SANITY_TOL for k in ("precision_k", "avg_recall", "map"))
        print(f"  [{name}] P@15={m['precision_k']:.4f} (ledger {exp['precision_k']:.4f})  "
              f"R@15={m['avg_recall']:.4f} (ledger {exp['avg_recall']:.4f})  "
              f"MAP={m['map']:.4f} (ledger {exp['map']:.4f})  cov@raw={m['coverage']:.4f}  "
              f"-> {'PASS' if ok else 'MISMATCH'}")
        if not ok:
            raise RuntimeError(f"Sanity check FAILED for {name}: {m} vs ledger {exp}")

    # ==================================================================
    # STEP 4 — intersection user set + watched + truth base df
    # ==================================================================
    banner("STEP 4: INTERSECTION USER SET (ALS raw ∩ Apriori raw ∩ ground truth)")
    users_als = recon["als_raw_recs"].select("userIndex").distinct()
    users_ap = recon["apriori_raw_recs"].select("userIndex").distinct()
    users_gt = dp.ground_data.select("userIndex").distinct()

    user_set = users_als.join(users_ap, "userIndex", "inner").join(users_gt, "userIndex", "inner")
    if SMOKE:
        user_set = user_set.withColumn("h", F.pmod(F.xxhash64(F.col("userIndex").cast("string")), F.lit(SMOKE_HASH_MOD))) \
            .filter(F.col("h") < F.lit(SMOKE_HASH_KEEP)).drop("h")
        print(f"  [smoke] user set sampled: xxhash64(userIndex) % {SMOKE_HASH_MOD} < {SMOKE_HASH_KEEP} (~2%)")
    n_users = user_set.count()
    print(f"  intersection users (eval set for all pool/curve numbers): {n_users:,}")

    # watched set exactly as ALSModelPipeline / the QA suite build it
    watched = dp.indexed_train.groupBy("userIndex").agg(
        F.collect_set("itemIndex").alias("watched_items")).cache()

    base_df = user_set.join(watched, "userIndex", "left") \
        .join(dp.ground_data, "userIndex", "inner") \
        .withColumn("watched_items",
                    F.coalesce("watched_items", F.array().cast(ArrayType(IntegerType())))) \
        .select("userIndex", "watched_items",
                F.col("actual_items").alias("truth"),
                F.size("actual_items").alias("t_truth"),
                F.size("watched_items").alias("hist_size")).cache()
    assert_full_scale(base_df, "base_df", n_users)

    # ------------------------------------------------------------------
    # pool / curve helpers (closures over base_df)
    # ------------------------------------------------------------------
    def make_pool(struct_df, tag, keep_struct=True):
        """struct_df: (userIndex, recommendations array<struct<itemIndex,rating>>).
        Returns (pool_items_df cached [userIndex, pool_items ordered ints,
        pool_size, reach], pool_struct_df cached or None, meta dict)."""
        joined = struct_df.join(base_df, "userIndex", "inner") \
            .withColumn("pool_struct",
                        F.expr("filter(recommendations, x -> not array_contains(watched_items, x.itemIndex))"))
        pool_items = joined.withColumn("pool_items",
                                       F.expr("transform(pool_struct, x -> x.itemIndex)")) \
                           .select("userIndex", "pool_items",
                                   F.size("pool_struct").alias("pool_size"),
                                   F.size(F.array_intersect("pool_items", F.col("truth"))).alias("hits_full"),
                                   "t_truth") \
                           .withColumn("reach", F.col("hits_full") / F.col("t_truth")).cache()
        assert_full_scale(pool_items, f"pool_items[{tag}]", n_users)
        pool_struct = joined.select("userIndex", "pool_struct").cache() if keep_struct else None
        p50, p90 = pool_items.select("pool_size").stat.approxQuantile("pool_size", [0.5, 0.9], 0.01)
        meta = {"pool": tag, "reach": mean_of(pool_items.select("reach")),
                "p50": float(p50), "p90": float(p90),
                "mean_size": mean_of(pool_items.select("pool_size"))}
        print(f"  [{tag}] reach={meta['reach']:.4f}  pool_size mean={meta['mean_size']:.1f} "
              f"p50={p50:.0f} p90={p90:.0f}", flush=True)
        return pool_items, pool_struct, meta

    L = log2_prefix(max(KS))
    L_arr = F.array(*[F.lit(float(v)) for v in L])

    def curves_and_stats(pool_items_df, tag, keep_stats=True):
        """Depth curves P/R/NDCG at k in KS from the pool's OWN order (top-100
        slice of the ordered pool), MRR@100, F1@15, Lift — means over ALL users
        in the (sampled) intersection set. Optionally returns per-user stats df
        (used for strata / niche)."""
        top100 = pool_items_df.select("userIndex", F.slice("pool_items", 1, 100).alias("top100"))
        ex = top100.select("userIndex", F.posexplode("top100").alias("pos", "itemIndex")) \
            .withColumn("rank", F.col("pos") + 1).drop("pos")
        truth_ex = base_df.select("userIndex", F.explode("truth").alias("itemIndex"))
        hits = ex.join(truth_ex, ["userIndex", "itemIndex"], "inner")

        aggs = [F.min("rank").alias("first_rank"), F.count("*").alias("hits_pool")]
        aggs += [F.sum(F.when(F.col("rank") <= k, F.lit(1)).otherwise(0)).cast("int").alias(f"h{k}")
                 for k in KS]
        aggs += [F.sum(F.when(F.col("rank") <= k, 1.0 / F.log2(F.col("rank") + 1.0))
                       .otherwise(0.0)).alias(f"d{k}") for k in KS]
        per_user_hits = hits.groupBy("userIndex").agg(*aggs).cache()

        stats = base_df.join(per_user_hits, "userIndex", "left") \
            .join(pool_items_df.select("userIndex", "pool_size", "reach"), "userIndex", "inner") \
            .select("userIndex", "hist_size", "t_truth", "pool_size", "reach",
                    *[f for f in per_user_hits.columns if f not in ("userIndex", "hits_pool")]) \
            .withColumn("first_rank", F.coalesce("first_rank", F.lit(0)))
        for k in KS:
            stats = stats.withColumn(f"h{k}", F.coalesce(F.col(f"h{k}"), F.lit(0))) \
                         .withColumn(f"d{k}", F.coalesce(F.col(f"d{k}"), F.lit(0.0)))
        stats = stats \
            .withColumn("mrr100", F.when(F.col("first_rank") > 0, 1.0 / F.col("first_rank"))
                         .otherwise(0.0)) \
            .withColumn("p15", F.col("h15") / F.lit(15.0)) \
            .withColumn("r15p", F.col("h15") / F.col("t_truth")) \
            .withColumn("f15", F.when((F.col("p15") + F.col("r15p")) > 0,
                                      (2 * F.col("p15") * F.col("r15p")) /
                                      (F.col("p15") + F.col("r15p"))).otherwise(0.0)) \
            .withColumn("ndcg15", F.col("d15") / L_arr[F.least(F.lit(15), F.col("t_truth"))])
        stats = stats.cache()
        assert_full_scale(stats, f"stats[{tag}]", n_users)

        curve_rows = []
        for k in KS:
            st = stats.withColumn("m_k", F.least(F.lit(k), F.col("t_truth"))) \
                      .withColumn("idcg", L_arr[F.col("m_k")]) \
                      .select(F.mean(F.col(f"h{k}") / F.lit(float(k))).alias("P"),
                              F.mean(F.col(f"h{k}") / F.col("t_truth")).alias("R"),
                              F.mean(F.col(f"d{k}") / F.col("idcg")).alias("N"),
                              F.sum(F.col(f"h{k}")).alias("H")).collect()[0]
            curve_rows.append({"k": k, "P": st["P"] or 0.0, "R": st["R"] or 0.0,
                               "N": st["N"] or 0.0, "H": st["H"] or 0})
        mrr = stats.select(F.mean("mrr100")).collect()[0][0] or 0.0
        f15 = stats.select(F.mean("f15")).collect()[0][0] or 0.0
        reach = mean_of(pool_items_df.select("reach"))
        r15 = next(r for r in curve_rows if r["k"] == 15)["R"]
        lift = r15 / reach if reach > 0 else 0.0
        print(f"  [{tag}] P@15={curve_rows[2]['P']:.4f} R@15={r15:.4f} "
              f"NDCG@15={curve_rows[2]['N']:.4f} MRR@100={mrr:.4f} F1@15={f15:.4f} "
              f"Lift(R@15/Reach)={lift:.4f}")
        per_user_hits.unpersist()
        if not keep_stats:
            stats.unpersist()
        return curve_rows, mrr, f15, lift, (stats if keep_stats else None)

    # ==================================================================
    # STEP 5 — candidate pools + curves (ALS@100, Apriori, union)
    # ==================================================================
    banner("STEP 5: CANDIDATE POOLS — ALS@100 (saved) + APRIORI (saved) + UNION")
    REACH_ROWS = []
    CURVE_ROWS = []

    als100_items, als100_struct, als100_meta = make_pool(recon["als_raw_recs"], "ALS@100 (saved)")
    REACH_ROWS.append(["als", "ALS@100 (saved)", 100, als100_meta["reach"],
                       als100_meta["p50"], als100_meta["p90"], als100_meta["mean_size"]])
    als100_curve, als100_mrr, als100_f15, als100_lift, als100_stats = \
        curves_and_stats(als100_items, "ALS@100 (saved)")

    ap_items, ap_struct, ap_meta = make_pool(recon["apriori_raw_recs"], f"Apriori@{ap_raw_len} (saved)")
    REACH_ROWS.append(["apriori", f"Apriori@{ap_raw_len} (saved)", ap_raw_len,
                       ap_meta["reach"], ap_meta["p50"], ap_meta["p90"], ap_meta["mean_size"]])
    ap_curve, ap_mrr, ap_f15, ap_lift, ap_stats = \
        curves_and_stats(ap_items, f"Apriori@{ap_raw_len} (saved)")

    # Union pool: ALS@100 ∪ Apriori (unordered — reachability only)
    union_df = als100_items.select("userIndex", F.col("pool_items").alias("als_items")) \
        .join(ap_items.select("userIndex", F.col("pool_items").alias("ap_items")),
              "userIndex", "inner") \
        .join(base_df.select("userIndex", "truth", "t_truth"), "userIndex", "inner") \
        .withColumn("union_items", F.array_union("als_items", "ap_items")) \
        .withColumn("reach", F.size(F.array_intersect("union_items", "truth")) / F.col("t_truth")) \
        .withColumn("pool_size", F.size("union_items")).cache()
    assert_full_scale(union_df, "union_df", n_users)
    union_meta = {"reach": mean_of(union_df.select("reach")),
                  "mean_size": mean_of(union_df.select("pool_size"))}
    union_p50, union_p90 = union_df.select("pool_size").stat.approxQuantile("pool_size", [0.5, 0.9], 0.01)
    REACH_ROWS.append(["union", "union (ALS@100 + Apriori)", "100+50", union_meta["reach"],
                       float(union_p50), float(union_p90), union_meta["mean_size"]])
    print(f"  [UNION] reach={union_meta['reach']:.4f}  mean size={union_meta['mean_size']:.1f} "
          f"p50={union_p50:.0f} p90={union_p90:.0f}")
    union_df.unpersist()

    for tag, rows, mrr, f15, lift, model in [
        ("als", als100_curve, als100_mrr, als100_f15, als100_lift, "ALS@100 (saved)"),
        ("apriori", ap_curve, ap_mrr, ap_f15, ap_lift, f"Apriori@{ap_raw_len} (saved)")]:
        for r in rows:
            CURVE_ROWS.append([model, r["k"], r["P"], r["R"], r["N"], mrr, f15, lift,
                               base_df.count(), r["H"]])

    # ==================================================================
    # STEP 5b — deeper ALS pools from saved weights (IN MEMORY; no GCS write)
    # ==================================================================
    banner(f"STEP 5b: REGENERATE DEEPER ALS RAW POOLS from saved weights (depths {AL_DEPTHS})")
    model_ckpt = f"{CONFIG['temp_path']}/als_checkpoint/als_model"
    als_model = ALSModel.load(model_ckpt)
    print(f"  [recon] loaded ALSModel from {model_ckpt} (rank={als_model.rank}); "
          f"config params for reference: rank={ALS_MODEL_PARAMS['rank']}, "
          f"alpha={ALS_MODEL_PARAMS['alpha']}, regParam={ALS_MODEL_PARAMS['regParam']}, "
          f"maxIter={ALS_MODEL_PARAMS['maxIter']}", flush=True)

    deep = {}          # d -> (pool_items, meta)
    deep_curve = {}    # d -> (rows, mrr, f15, lift)
    deep_stats = {}    # d -> per-user stats (deepest only)
    for i, d in enumerate(AL_DEPTHS):
        print(f"  [regen] depth {d}: recommendForAllUsers({d}) ...", flush=True)
        t_d = time.time()
        regen = als_model.recommendForAllUsers(d)
        # consistency guard (once): regen top-1 vs saved raw top-1 — same weights
        # must reproduce the saved table (catches a stale/mismatched model dir)
        if i == 0:
            # slim top-1 projection, cached so the heavy pass runs once
            top1_df = regen.select(
                "userIndex", F.expr("recommendations[0].itemIndex").alias("t1")).cache()
            n_cmp = top1_df.count()
            top1 = top1_df.join(recon["als_raw_recs"].select(
                "userIndex", F.expr("recommendations[0].itemIndex").alias("t1s")),
                "userIndex", "inner") \
                .filter(F.col("t1") == F.col("t1s")).count()
            top1_df.unpersist()
            print(f"  [regen] top-1 match vs saved raw@{als_raw_len}: "
                  f"{top1 / n_cmp:.4%} (expect ~100%)", flush=True)
            if top1 / n_cmp < 0.99:
                raise RuntimeError("Regenerated ALS top-1 diverges from saved raw table — "
                                   "saved model dir may not match the saved recs; aborting.")
        pool_items, _, meta = make_pool(regen, f"ALS@{d} (regen)", keep_struct=False)
        rows, mrr, f15, lift, stats = curves_and_stats(
            pool_items, f"ALS@{d} (regen)", keep_stats=(d == max(AL_DEPTHS)))
        deep[d] = (pool_items, meta)
        deep_curve[d] = (rows, mrr, f15, lift)
        if stats is not None:
            deep_stats[d] = stats
        REACH_ROWS.append(["als", f"ALS@{d} (regen)", d,
                           meta["reach"], meta["p50"], meta["p90"], meta["mean_size"]])
        for r in rows:
            CURVE_ROWS.append([f"ALS@{d} (regen)", r["k"], r["P"], r["R"], r["N"],
                               mrr, f15, lift, base_df.count(), r["H"]])
        # free this depth's pool unless it is the deepest (needed for strata/niche)
        if d != max(AL_DEPTHS):
            pool_items.unpersist()
        print(f"  [regen] depth {d}: wall {(time.time() - t_d) / 60:.1f} min", flush=True)

    # ==================================================================
    # STEP 6 — candidate overlap (both directions) + Spearman score corr
    # ==================================================================
    banner("STEP 6: CANDIDATE OVERLAP + SPEARMAN SCORE CORRELATION (shared candidates)")
    als_ex = als100_struct.select("userIndex", F.posexplode("pool_struct").alias("pos", "rec")) \
        .withColumn("a_rank", (F.col("pos") + 1).cast("double")) \
        .select("userIndex", F.col("rec.itemIndex").alias("itemIndex"), "a_rank")
    ap_ex = ap_struct.select("userIndex", F.posexplode("pool_struct").alias("pos", "rec")) \
        .withColumn("b_rank", (F.col("pos") + 1).cast("double")) \
        .select("userIndex", F.col("rec.itemIndex").alias("itemIndex"), "b_rank")
    shared = als_ex.join(ap_ex, ["userIndex", "itemIndex"], "inner").cache()
    ss = shared.agg(F.count("*").alias("n"),
                    F.sum("a_rank").alias("sa"), F.sum("b_rank").alias("sb"),
                    F.sum(F.col("a_rank") * F.col("b_rank")).alias("sab"),
                    F.sum(F.pow(F.col("a_rank"), 2)).alias("sa2"),
                    F.sum(F.pow(F.col("b_rank"), 2)).alias("sb2")).collect()[0]
    rho = spearman_from_sums(ss["n"], ss["sa"], ss["sb"], ss["sab"], ss["sa2"], ss["sb2"])
    users_shared = shared.select("userIndex").distinct().count()
    print(f"  shared candidates (user,item in both pools): {ss['n']:,} over "
          f"{users_shared:,} users ({users_shared / base_df.count():.2%} of users)")
    print(f"  Spearman rank correlation of within-pool score ranks: {rho:.4f}")
    als100_struct.unpersist()
    ap_struct.unpersist()
    shared.unpersist()

    # truth-hit overlap both directions (item-level, over the intersection set)
    ov = als100_items.select("userIndex", F.col("pool_items").alias("als_items")) \
        .join(ap_items.select("userIndex", F.col("pool_items").alias("ap_items")),
              "userIndex", "inner") \
        .join(base_df.select("userIndex", "truth"), "userIndex", "inner") \
        .withColumn("ap_hits", F.array_intersect("ap_items", "truth")) \
        .withColumn("als_hits", F.array_intersect("als_items", "truth")) \
        .withColumn("ap_out", F.size(F.array_except("ap_hits", "als_items"))) \
        .withColumn("als_out", F.size(F.array_except("als_hits", "ap_items"))) \
        .withColumn("shared_items", F.size(F.array_intersect("als_items", "ap_items")))
    assert_full_scale(ov, "overlap_ov", n_users)
    ova = ov.agg(F.sum(F.size("ap_hits")).alias("ap_hits_tot"),
                 F.sum("ap_out").alias("ap_out_tot"),
                 F.sum(F.size("als_hits")).alias("als_hits_tot"),
                 F.sum("als_out").alias("als_out_tot"),
                 F.mean(F.when(F.size("ap_hits") > 0, F.col("ap_out") / F.size("ap_hits"))
                        .alias("ap_out_user")),
                 F.mean(F.when(F.size("als_hits") > 0, F.col("als_out") / F.size("als_hits"))
                        .alias("als_out_user")),
                 F.mean("shared_items").alias("shared_mean")).collect()[0]
    frac_ap_out = (ova["ap_out_tot"] / ova["ap_hits_tot"]) if ova["ap_hits_tot"] else 0.0
    frac_als_out = (ova["als_out_tot"] / ova["als_hits_tot"]) if ova["als_hits_tot"] else 0.0
    print(f"  Apriori truth hits outside ALS@100 pool: {ova['ap_out_tot']:,} / "
          f"{ova['ap_hits_tot']:,} = {frac_ap_out:.4%} (item-level)")
    print(f"  ALS@100 truth hits outside Apriori pool: {ova['als_out_tot']:,} / "
          f"{ova['als_hits_tot']:,} = {frac_als_out:.4%} (item-level)")
    print(f"  mean shared candidates/user: {ova['shared_mean']:.2f}")
    OVERLAP_ROWS = [
        ["apriori_hits_total", ova["ap_hits_tot"]],
        ["apriori_hits_outside_als100_pool", ova["ap_out_tot"]],
        ["frac_apriori_hits_outside_als100", frac_ap_out],
        ["als100_hits_total", ova["als_hits_tot"]],
        ["als100_hits_outside_apriori_pool", ova["als_out_tot"]],
        ["frac_als100_hits_outside_apriori", frac_als_out],
        ["shared_candidates_total", ss["n"]],
        ["users_with_shared_candidates", users_shared],
        ["frac_users_with_shared_candidates", users_shared / base_df.count()],
        ["mean_shared_candidates_per_user", ova["shared_mean"]],
        ["spearman_rank_corr_shared_candidates", rho],
    ]

    # ==================================================================
    # STEP 7 — strata (newbie/mid/whale per evaluator QA suite definitions)
    # ==================================================================
    banner("STEP 7: STRATA — newbie(<10) / mid(10-29) / whale(>=30) watched items")
    STRATA_ROWS = []

    def strata_for(tag, model_label, stats_df):
        st = stats_df.withColumn(
            "stratum",
            F.when(F.col("hist_size") < 10, "newbie(<10)")
            .when(F.col("hist_size") < 30, "mid(10-29)")
            .otherwise("whale(>=30)"))
        out = st.groupBy("stratum").agg(
            F.count("*").alias("n"),
            F.mean("reach").alias("reach"),
            F.mean("r15p").alias("r15"),
            F.mean("mrr100").alias("mrr100"),
            F.mean("ndcg15").alias("ndcg15"),
            F.mean("f15").alias("f15")) \
            .orderBy(F.col("n").desc()) \
            .collect()
        for r in out:
            STRATA_ROWS.append([model_label, tag, r["stratum"], int(r["n"]),
                                r["reach"] or 0, r["r15"] or 0, r["mrr100"] or 0,
                                r["ndcg15"] or 0, r["f15"] or 0])
        print(f"  [{model_label} / {tag}]")
        for r in out:
            print(f"    {r['stratum']:<14} n={r['n']:>9,}  reach={r['reach']:.4f}  "
                  f"R@15={r['r15']:.4f}  MRR@100={r['mrr100']:.4f}")

    strata_for("ALS@100", "als", als100_stats)
    strata_for(f"ALS@{max(AL_DEPTHS)} (deep pool)", "als", deep_stats[max(AL_DEPTHS)])
    strata_for(f"Apriori@{ap_raw_len}", "apriori", ap_stats)

    # ==================================================================
    # STEP 8 — niche reachability (bottom-50% popularity items)
    # ==================================================================
    banner("STEP 8: NICHE REACHABILITY (item_popularity: bottom-50% = niche)")
    pop_idx = dp.item_popularity.join(dp.item_lookup, "item_id", "inner") \
        .select("itemIndex", "user_count").cache()
    uc = sorted(r[0] for r in pop_idx.select("user_count").collect())
    med = (uc[len(uc) // 2 - 1] + uc[len(uc) // 2]) / 2 if len(uc) % 2 == 0 else float(uc[len(uc) // 2])
    n_items = len(uc)
    n_niche = sum(1 for v in uc if v <= med)
    print(f"  item_popularity: {n_items:,} items, median user_count={med:.0f} "
          f"-> niche={n_niche:,} items (bottom 50%), head={n_items - n_niche:,}")

    truth_ex = base_df.select("userIndex", F.explode("truth").alias("itemIndex"))
    flagged = truth_ex.join(F.broadcast(pop_idx), "itemIndex", "left") \
        .withColumn("is_niche", F.coalesce(F.col("user_count") <= F.lit(med), F.lit(False)))
    user_niche = flagged.groupBy("userIndex").agg(
        F.collect_set(F.when(F.col("is_niche"), F.col("itemIndex"))).alias("niche_arr"),
        F.sum(F.when(F.col("is_niche"), F.lit(1)).otherwise(0)).cast("int").alias("t_niche")) \
        .cache()
    # user_niche has one row per user with >=1 truth item (empty-truth users
    # explode to zero rows), so guard against that count, not n_users.
    assert_full_scale(user_niche, "user_niche",
                      base_df.filter(F.size("truth") > 0).count())
    share_df = base_df.join(user_niche.select("userIndex", "t_niche"), "userIndex", "left") \
        .withColumn("t_niche", F.coalesce("t_niche", F.lit(0)))
    s = share_df.select(F.sum("t_niche").alias("s_niche"), F.sum("t_truth").alias("s_truth"),
                        F.mean("t_niche").alias("m_niche")).collect()[0]
    share_niche = (s["s_niche"] / s["s_truth"]) if s["s_truth"] else 0.0
    print(f"  truth: {share_niche:.2%} of test interactions are niche items; "
          f"mean niche-truth items/user = {s['m_niche']:.2f}")

    NICHE_ROWS = []

    def niche_for(tag, model_label, pool_items_df):
        nr = pool_items_df.select("userIndex", "pool_items") \
            .join(user_niche, "userIndex", "left") \
            .withColumn("t_niche", F.coalesce("t_niche", F.lit(0))) \
            .filter(F.col("t_niche") > 0) \
            .withColumn("niche_arr",
                        F.coalesce("niche_arr", F.array().cast(ArrayType(IntegerType())))) \
            .withColumn("niche_reach",
                        F.size(F.array_intersect("pool_items", "niche_arr")) / F.col("t_niche"))
        n_u = nr.count()
        m_nr = mean_of(nr.select("niche_reach"))
        NICHE_ROWS.append([model_label, tag, n_u, s["m_niche"], share_niche, m_nr])
        print(f"  [{model_label} / {tag}] niche reach (users w/ niche truth = {n_u:,}): "
              f"{m_nr:.4f}")

    niche_for("ALS@100", "als", als100_items)
    niche_for(f"ALS@{max(AL_DEPTHS)} (deep pool)", "als", deep[max(AL_DEPTHS)][0])
    niche_for(f"Apriori@{ap_raw_len}", "apriori", ap_items)
    pop_idx.unpersist()
    user_niche.unpersist()

    # ==================================================================
    # STEP 9 — CSVs + JOURNAL SUMMARY
    # ==================================================================
    banner("STEP 9: WRITE CSVs + JOURNAL SUMMARY")
    write_csv(f"{REPORT_DIR}/e0_reach.csv",
              ["model", "pool", "d", "reach", "pool_size_p50", "pool_size_p90", "pool_size_mean"],
              REACH_ROWS)
    write_csv(f"{REPORT_DIR}/e0_curves.csv",
              ["model", "k", "precision", "recall", "ndcg", "mrr_at_100", "f1_at_15",
               "lift_r15_over_reach", "users", "total_hits_at_k"],
              CURVE_ROWS)
    write_csv(f"{REPORT_DIR}/e0_overlap.csv", ["metric", "value"], OVERLAP_ROWS)
    write_csv(f"{REPORT_DIR}/e0_strata.csv",
              ["model", "pool", "stratum", "n_users", "reach", "r15_pool_order",
               "mrr_at_100", "ndcg_at_15", "f1_at_15"],
              STRATA_ROWS)
    write_csv(f"{REPORT_DIR}/e0_niche.csv",
              ["model", "pool", "users_with_niche_truth", "mean_niche_truth_per_user",
               "niche_share_of_truth", "niche_reach"],
              NICHE_ROWS)

    dmax = max(AL_DEPTHS)
    als100_r = next(r for r in REACH_ROWS if r[1] == "ALS@100 (saved)")[3]
    als_deep_r = next(r for r in REACH_ROWS if r[1] == f"ALS@{dmax} (regen)")[3]
    ap_r = next(r for r in REACH_ROWS if r[1] == f"Apriori@{ap_raw_len} (saved)")[3]
    un_r = next(r for r in REACH_ROWS if r[0] == "union")[3]

    banner("JOURNAL SUMMARY — T5 E0 / J1 read-only diagnostics")
    print(f"Mode: {mode}   Snapshot: base_date_str={CONFIG['base_date_str']} "
          f"(train {CONFIG['train_days']}d / test {CONFIG['test_days']}d, "
          f"threshold={CONFIG['distinct_user_content_threshold']})")
    print(f"Eval set (intersection ALS raw ∩ Apriori raw ∩ ground): {n_users:,} users")
    print(f"Sanity (unified evaluate, full user sets): "
          f"ALS P/R/MAP = {sanity['als']['precision_k']:.4f}/{sanity['als']['avg_recall']:.4f}/"
          f"{sanity['als']['map']:.4f}  (ledger 0.0321/0.0989/0.0319);  "
          f"Apriori = {sanity['apriori']['precision_k']:.4f}/{sanity['apriori']['avg_recall']:.4f}/"
          f"{sanity['apriori']['map']:.4f}  (ledger 0.0359/0.1117/0.0367)")
    print("-" * 80)
    print("REACH (pool recall, watched subtracted):")
    for r in REACH_ROWS:
        print(f"  {r[0]:<9} {r[1]:<52} reach={r[3]:.4f}  p50={r[4]:.0f} p90={r[5]:.0f}")
    print(f"  TRUNCATION ANSWER: ALS Reach@100={als100_r:.4f} vs Reach@{dmax}={als_deep_r:.4f} "
          f"({als100_r / als_deep_r:.1%} of deep reach)"
          + ("" if dmax == 1000 else f"  [SMOKE: @1000 not computed]"))
    print(f"  HYBRID HEADROOM: union Reach={un_r:.4f} vs max(both)="
          f"{max(als100_r, ap_r):.4f}  (+{un_r - max(als100_r, ap_r):.4f} absolute)")
    print("-" * 80)
    print("POOL-GAP vs RANKING-GAP (R@15 = pool's-own-order recall; Lift = R@15/Reach):")
    als_r15 = next(r for r in CURVE_ROWS if r[0] == "ALS@100 (saved)" and r[1] == 15)[3]
    ap_r15 = next(r for r in CURVE_ROWS if r[0] == f"Apriori@{ap_raw_len} (saved)" and r[1] == 15)[3]
    gap = ap_r15 - als_r15
    # exact 2-term decomposition of (Apriori - ALS):
    #   gap = (Reach_ap - Reach_als)*Lift_als  +  Reach_als*(Lift_ap - Lift_als)
    reach_contrib = (ap_r - als100_r) * als100_lift
    lift_contrib = als100_r * (ap_lift - als100_lift)
    print(f"  R@15 ALS@100-pool={als_r15:.4f}  Apriori={ap_r15:.4f}  gap(Ap-ALS)={gap:+.4f}")
    print(f"  split: pool/reach term={reach_contrib:+.4f}  ranking/lift term={lift_contrib:+.4f}  "
          f"(sum={reach_contrib + lift_contrib:+.4f})")
    print(f"  Lift: ALS@100={als100_lift:.4f}  Apriori={ap_lift:.4f}")
    print("  NOTE: ALS R@15 here is the RAW pool order (ALS rating), not the production")
    print("  penalty+genre re-rank order; the production number is the sanity-eval R@15 above.")
    print("-" * 80)
    print("DEPTH CURVES (pool's own order):")
    pools = []
    for r in CURVE_ROWS:
        if r[0] not in pools:
            pools.append(r[0])
    print("      " + "".join(f"{p[:15]:>17}" for p in pools))
    for k in KS:
        line = f"{k:<7}"
        for p in pools:
            row = next(r for r in CURVE_ROWS if r[0] == p and r[1] == k)
            line += f"{(f'{row[2]:.3f}/{row[3]:.3f}/{row[4]:.3f}'):>17}"
        print(line)
    print("      (each cell: P@k / R@k / NDCG@k)")
    print("-" * 80)
    print("OVERLAP + SCORE CORRELATION:")
    for r in OVERLAP_ROWS:
        print(f"  {r[0]}: {r[1] if isinstance(r[1], int) else round(float(r[1]), 4)}")
    print("-" * 80)
    print("STRATA (reach + R@15 pool-order; newbie<10 / mid10-29 / whale>=30):")
    for r in STRATA_ROWS:
        print(f"  {r[0]:<9} {r[1]:<24} {r[2]:<12} n={r[3]:>9,}  reach={r[4]:.4f}  R@15={r[5]:.4f}")
    print("-" * 80)
    print(f"NICHE (bottom-50% popularity items; {n_niche:,} items, median user_count={med:.0f}):")
    for r in NICHE_ROWS:
        print(f"  {r[0]:<9} {r[1]:<24} niche reach={r[5]:.4f} (n={r[2]:,} users w/ niche truth; "
              f"niche share of truth={r[4]:.2%})")
    print("-" * 80)
    print(f"CSVs: {REPORT_DIR}/e0_reach.csv, e0_curves.csv, e0_overlap.csv, e0_strata.csv, e0_niche.csv")
    print(f"Total wall time: {(time.time() - t0) / 60:.1f} min")

    spark.stop()
    print("RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
