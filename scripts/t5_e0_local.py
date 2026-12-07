#!/usr/bin/env python3
"""
T5 E0 (J1) — DETERMINISTIC LOCAL RE-RUN of the full-scale diagnostics
=====================================================================

Recomputes every E0 KPI over the full eval set directly from the byte-exact
GCS mirror at /tmp/opencode/e0_mirror (gsutil cp -r of the checkpoint tables,
2026-12-04; GCS is only ever read, never written).

SPARK-JOIN-FREE by design: all large-frame work (user-set intersections, pools,
depth curves, union, overlap, Spearman, strata, niche, sanity eval) runs
in-process with pyarrow + numpy. No Spark at all. Reason: on this node,
~2.4M-row cached frames lost 97-98% of rows in downstream Spark joins — once
under YARN preemption (prod attempt 2) and once with zero preemption per the
YARN ApplicationMaster report (prod attempt 3); a sibling subagent (J4)
observed non-deterministic local Spark shuffle joins on this same node.

Definitions: identical to scripts/t5_e0_diagnostics.py —
  * pools with watched items subtracted (watched = indexed_train, per-user set);
  * set-based array semantics (Spark array_intersect/array_except/array_union
    all deduplicate — reproduced with boolean slot membership, which is
    inherently set-based);
  * Spark NULL-mean semantics: reach / R@k / NDCG@k means skip users with
    empty truth (t=0); P@k / MRR@100 / F1@15 / pool sizes include them;
    strata means follow the same per-metric null rules;
  * pooled Spearman over shared (user, candidate) pairs; a_rank/b_rank =
    1-based position within each pool's OWN (watched-subtracted) order;
  * niche = items with user_count <= median(user_count) over the
    item_popularity x item_lookup INNER join; truth items absent from
    item_popularity are NOT niche (left-join null -> false);
  * strata by watched-item count: newbie <10 / mid 10-29 / whale >=30;
  * curve NDCG@k denominator = L[least(k, t)] with L the 1/log2 ideal-DCG
    prefix sums (exactly the original's log2_prefix).

ALS depth pools: ONE float32 user x item score product from the saved ALS
factors (chunked over users), top-1000 per user, each row ordered by
(-score, itemIndex) — deterministic. MLlib's tie order is non-deterministic,
so deep pools can differ from a Spark regen only in near-tie order, which is
intrinsic to the model, not to this port. The product is computed ONLY over
the items that carry factors (MLlib recommendForAllUsers never recommends
factor-less items). The @100 pool is the SAVED als_raw_recs table (byte-exact,
unfiltered incl. watched -> subtracted here), not recomputed. Depths 200/500
are prefixes of the watched-subtracted top-1000 (identical to
recommendForAllUsers(d) minus watched, since top-k is nested). Their depth
curves share the same top-100-of-pool slice, exactly as the original
per-depth regen (each recommendForAllUsers(d)'s top-100 slice equals the
top-100 of the top-1000, apart from near-tie order).

SANITY (mandatory, computed before anything is trusted; if it fails, NO CSVs
are written and the run stops):
  * unified-eval numbers reproduced within 5e-4 on each model's own eval set
    (= its novel-recs users intersect ground-truth users intersect train
    users, exactly RecommendationEvaluator.evaluate_model; users with empty
    truth are KEPT for P@15/MAP (contributing 0) and dropped for recall via
    the h/t null semantics):
      ALS     P@15/R@15/MAP/cov@raw = 0.0321/0.0989/0.0319/0.0866
      Apriori P@15/R@15/MAP/cov@raw = 0.0359/0.1117/0.0367/0.3413
    MLlib binary-relevance semantics (verified against the pyspark
    RankingMetrics docstring doctests, Spark 3.5.0):
      precisionAt(k) = mean(|pred[:k] & truth| / k) over ALL rows
      meanAveragePrecision = mean(AP_row) over ALL rows, where
        AP_row = sum_{hits, in rank order} (cum_hits / rank) / numLabels,
        numLabels = size of the user's truth set, rows w/ 0 truth -> 0.0
    (meanAveragePrecisionAt(k) divides by k instead of numLabels — not used
    here; the ledger MAP uses the no-arg meanAveragePrecision.)
    R@15 EXCEPTS: the ledger's avg_recall comes from
    F.array_intersect(predicted_items, actual_items) — which DEDUPLICATES
    repeated (item,user) slots — while precisionAt/meanAveragePrecision
    (MLlib) count every list position. The saved als_novel contains
    duplicate items (96,217 rows, verified 2026-12-04), so R is computed
    from deduped hits and P/MAP from slot hits. (Slot-based R would be
    0.1009 vs the ledger's dedup 0.0989.)
  * ALS regenerated top-1 matches saved als_raw_recs top-1 for >= 99.99% of
    users (prior Spark regen guard: 100.0000%).

Outputs: /tmp/opencode/t5_reports/e0fs_{reach,curves,overlap,strata,niche}.csv
(same schemas as the original e0_*.csv) + journal summary in the log
(/tmp/opencode/t5_e0_local.log). Exit code 0 + RUN_COMPLETE only if every
guard and the sanity check passed.

Known deliberate deviation: pool-size p50/p90 use EXACT percentiles
(np.percentile) instead of Spark approxQuantile(relativeError=0.01) —
strictly closer to the truth, difference bounded by the 1% approximation.
"""
import csv
import glob
import math
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

MIRROR = "/tmp/opencode/e0_mirror"
REPORT_DIR = "/tmp/opencode/t5_reports"
KS = [5, 10, 15, 30, 50, 100]
DEEP = 1000                       # deepest regenerated ALS depth
CHUNK_PROD = 20000                # users per score-product chunk
CHUNK_STAT = 250000               # users per KPI-accumulation chunk
TOP1_GUARD = 0.9999               # top-1 match threshold
KN_OVEL = 15                      # novel-rec list length for sanity

# Ledger (2026-12-02 unified eval, INTEGRITY LEDGER) — sanity targets
LEDGER = {
    "als":     {"precision_k": 0.0321, "avg_recall": 0.0989, "map": 0.0319, "coverage": 0.0866},
    "apriori": {"precision_k": 0.0359, "avg_recall": 0.1117, "map": 0.0367, "coverage": 0.3413},
}
SANITY_TOL = 5e-4
EXPECTED = {
    "als_raw_users": 2_665_624,
    "ap_raw_users": 2_662_714,
    "ground_users": 2_357_466,
    "eval_users": 2_355_877,
    "rank": 50,
}


def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80, flush=True)


def read_parquet_dir(path):
    files = sorted(glob.glob(os.path.join(path, "part-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {path}")
    return pq.read_table(files)


def list_col(table, col):
    """(offsets, flat_values) for a list column (no nulls tolerated)."""
    c = table[col].combine_chunks()
    if c.null_count:
        raise ValueError(f"{col}: {c.null_count} null list rows")
    return c.offsets.to_numpy(zero_copy_only=False).astype(np.int64), c.values.to_numpy()


def struct_items(table, col):
    """(offsets, flat_itemIndex) for list<struct<itemIndex,...>> (no nulls)."""
    c = table[col].combine_chunks()
    if c.null_count:
        raise ValueError(f"{col}: {c.null_count} null list rows")
    return c.offsets.to_numpy(zero_copy_only=False).astype(np.int64), \
        c.values.field("itemIndex").to_numpy()


def membership(tg, t):
    """tg (user-sorted int array) membership in sorted int array t -> bool."""
    if t is None:
        return np.zeros(len(tg), dtype=bool)
    pos = np.searchsorted(t, tg)
    ok = pos < t.size
    if ok.any():
        ok &= t[np.minimum(pos, t.size - 1)] == tg
    return ok


def table_row_map(users):
    """user id -> TABLE-ROW index, by direct indexing.

    CRITICAL: none of the checkpoint tables are sorted by userIndex (Spark
    groupBy/saveAsParquet emits rows in partition order). A user's row in the
    table is found by using the user's own id as the index, NEVER by a
    sorted-rank (np.searchsorted over unique users) — that rank is only valid
    for arrays that were themselves built in sorted-user order. Returns an
    int64 array of size max(user)+1 with -1 where a user is absent.
    """
    m = np.full(int(users.max()) + 1, -1, dtype=np.int64)
    m[users] = np.arange(len(users), dtype=np.int64)
    return m


def build_inv(items, users):
    """item -> sorted array of user rows, from flat occurrence arrays."""
    order = np.lexsort((users, items))
    ii = items[order]
    uu = users[order]
    del order
    uniq, starts, counts = np.unique(ii, return_index=True, return_counts=True)
    inv = {}
    for k, j in enumerate(uniq):
        s0 = starts[k]
        inv[int(j)] = uu[s0:s0 + counts[k]]
    return inv


def log2_prefix(max_m):
    out = [0.0]
    for m in range(1, max_m + 1):
        out.append(out[-1] + 1.0 / math.log2(m + 1))
    return out


def spearman_from_sums(n, sa, sb, sab, sa2, sb2):
    cov = n * sab - sa * sb
    var_a = n * sa2 - sa * sa
    var_b = n * sb2 - sb * sb
    if var_a <= 0 or var_b <= 0:
        return 0.0
    return cov / math.sqrt(var_a * var_b)


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  [csv] wrote {path} ({len(rows)} rows)", flush=True)


class PoolAccumulator:
    """Per-pool chunk accumulators.

    prefixes: tuple of K values for which per-user pool size and full-pool
    hit counts are stored (curve stats always come from the top-100 slice).
    """

    def __init__(self, n_users, t, strat, prefixes):
        self.n = n_users
        self.t = t                      # int32 (n,)
        self.strat = strat              # int8 (n,)
        self.prefixes = tuple(prefixes)
        self.pool_size = {K: np.empty(n_users, dtype=np.int32) for K in self.prefixes}
        self.h_full = {K: np.empty(n_users, dtype=np.int32) for K in self.prefixes}
        self.P_sum = {k: 0.0 for k in KS}
        self.R_sum = {k: 0.0 for k in KS}
        self.N_sum = {k: 0.0 for k in KS}
        self.H_tot = {k: 0 for k in KS}
        self.mrr_sum = 0.0
        self.f15_sum = 0.0
        self.ndcg15_sum = 0.0
        self.str = [
            {"reach": 0.0, "r15": 0.0, "mrr": 0.0, "ndcg": 0.0, "f15": 0.0,
             "reach_cnt": 0, "n": 0} for _ in range(3)
        ]
        self.niche_sum = 0.0
        self.niche_cnt = 0
        self.chunks = 0

    def add(self, i0, i1, pool_size_c, H_filt, items_filt, Lw, dec_rank, dec, Larr):
        C = i1 - i0
        assert C == pool_size_c.shape[0] == H_filt.shape[0] == items_filt.shape[0]
        assert H_filt.shape[1] == Lw == items_filt.shape[1]
        self.chunks += 1
        t_c = self.t[i0:i1]
        strat_c = self.strat[i0:i1]
        nz = t_c > 0

        L100 = min(Lw, 100)
        H100 = H_filt[:, :L100]
        Ht = H100.T.astype(np.float64)                    # (L100, C)
        disc = 1.0 / np.log2(np.arange(1, L100 + 1) + 1)
        Dt = Ht * disc[:, None]
        pref_h = np.cumsum(Ht, axis=0).astype(np.int64)   # pref_h[r]: hits rank<=r+1
        pref_d = np.cumsum(Dt, axis=0)                    # DCG up to rank r+1

        # per-prefix pool size + full-pool hits (first K kept items)
        h_all = H_filt.sum(axis=1).astype(np.int64)
        for K in self.prefixes:
            self.pool_size[K][i0:i1] = np.minimum(pool_size_c, K).astype(np.int32)
            self.h_full[K][i0:i1] = H_filt[:, :min(K, Lw)].sum(axis=1).astype(np.int32)
        del h_all

        for k in KS:
            kk = min(k, L100)
            hk = pref_h[kk - 1]
            dk = pref_d[kk - 1]
            self.P_sum[k] += float((hk / float(k)).sum())
            if nz.any():
                self.R_sum[k] += float((hk[nz] / t_c[nz]).sum())
                denom = Larr[np.minimum(k, t_c[nz])]
                self.N_sum[k] += float((dk[nz] / denom).sum())
            self.H_tot[k] += int(hk.sum())
        # MRR@100, F1@15, NDCG@15
        first = np.zeros(C, dtype=np.float64)
        has = H100.any(axis=1)
        if has.any():
            first[has] = 1.0 / (np.argmax(H100[has], axis=1).astype(np.float64) + 1.0)
        self.mrr_sum += float(first.sum())
        h15 = H100[:, :min(15, L100)].sum(axis=1).astype(np.float64)
        p15 = h15 / 15.0
        r15 = np.where(nz, h15 / np.where(nz, t_c, 1), 0.0)
        denom_f = np.where((p15 + r15) > 0, p15 + r15, 1.0)
        f15 = np.where((p15 + r15) > 0, (2.0 * p15 * r15) / denom_f, 0.0)
        self.f15_sum += float(f15.sum())
        nd15_all = np.zeros(C, dtype=np.float64)
        if nz.any():
            d15 = pref_d[min(15, L100) - 1]
            self.ndcg15_sum += float((d15[nz] / Larr[np.minimum(15, t_c[nz])]).sum())
            nd15_all = np.where(nz, d15 / Larr[np.minimum(15, t_c)], 0.0)
        # strata
        hfull_f = H_filt.sum(axis=1).astype(np.float64)
        for s in range(3):
            ms = strat_c == s
            ms_t = ms & nz
            a = self.str[s]
            a["n"] += int(ms.sum())
            if ms_t.any():
                a["reach"] += float((hfull_f[ms_t] / t_c[ms_t]).sum())
                a["reach_cnt"] += int(ms_t.sum())
                a["r15"] += float((h15[ms_t] / t_c[ms_t]).sum())
                a["ndcg"] += float(nd15_all[ms_t].sum())
            a["mrr"] += float(first[ms].sum())
            a["f15"] += float(f15[ms].sum())
        # decile x rank-bucket (journal extra; dec: 0..9 item decile, -1 no pop)
        if dec_rank is not None and dec is not None and L100 >= 1:
            hr, hc = np.nonzero(H100)
            if len(hr):
                it = items_filt[hr, hc]
                d = dec[it]
                ok = d >= 0
                if ok.any():
                    np.add.at(dec_rank,
                              (d[ok].astype(np.int64), (hc[ok] // 10).astype(np.int64)), 1)


def main():
    t0 = time.time()
    banner("T5 E0 / J1 — DETERMINISTIC LOCAL RE-RUN (SPARK-JOIN-FREE, numpy/pyarrow)")
    print(f"mirror = {MIRROR} (byte-exact gsutil copies, 2026-12-04; "
          f"provenance: {REPORT_DIR}/e0_mirror_provenance.txt)")
    print(f"CSV dir = {REPORT_DIR} (prefix e0fs_)", flush=True)

    # ==================================================================
    # STEP 1 — item universe + popularity tables
    # ==================================================================
    banner("STEP 1: ITEM UNIVERSE (item_lookup, item_popularity)")
    itl = read_parquet_dir(f"{MIRROR}/default_checkpoint/item_lookup")
    item_ids = itl["item_id"].to_pylist()
    item_ix = itl["itemIndex"].to_numpy().astype(np.int32)
    n_items = len(item_ix)
    lookup_ix_sorted = np.sort(item_ix)
    id_to_ix = {iid: int(ix) for iid, ix in zip(item_ids, item_ix)}
    assert len(id_to_ix) == n_items, "item_lookup item_id not unique"
    print(f"  item_lookup: {n_items:,} items (itemIndex {item_ix.min()}..{item_ix.max()})",
          flush=True)

    pop = read_parquet_dir(f"{MIRROR}/default_checkpoint/item_popularity")
    pop_ids = pop["item_id"].to_pylist()
    pop_uc_raw = pop["user_count"].to_numpy()
    del pop
    pop_ix, pop_ucl = [], []
    for iid, uc in zip(pop_ids, pop_uc_raw):
        ix = id_to_ix.get(iid)
        if ix is not None:
            pop_ix.append(ix)
            pop_ucl.append(int(uc))
    pop_ix = np.array(pop_ix, dtype=np.int32)
    pop_uc = np.array(pop_ucl, dtype=np.int64)
    del pop_ids, pop_uc_raw
    uc_sorted = np.sort(pop_uc)
    n_pop = len(uc_sorted)
    med = ((uc_sorted[n_pop // 2 - 1] + uc_sorted[n_pop // 2]) / 2
           if n_pop % 2 == 0 else float(uc_sorted[n_pop // 2]))
    n_niche = int(np.sum(pop_uc <= med))
    print(f"  item_popularity inner-join: {n_pop:,} items, median user_count={med:.0f} "
          f"-> niche={n_niche:,} (bottom 50%), head={n_pop - n_niche:,}", flush=True)

    # ==================================================================
    # STEP 2 — ground truth + watched (train)
    # ==================================================================
    banner("STEP 2: GROUND TRUTH + WATCHED (ground_data, indexed_train)")
    gt = read_parquet_dir(f"{MIRROR}/default_checkpoint/ground_data")
    gt_users = gt["userIndex"].to_numpy().astype(np.int32)
    gt_off, gt_flat = list_col(gt, "actual_items")
    del gt
    n_gt = len(gt_users)
    assert n_gt == EXPECTED["ground_users"], f"ground users {n_gt} != {EXPECTED['ground_users']}"
    u_gt = np.unique(gt_users)
    # NOTE: gt_users kept alive — STEP 4 builds the direct user->table-row
    # map from the table-order array (ground_data is NOT sorted by userIndex).
    print(f"  ground_data: {n_gt:,} users", flush=True)

    tr = read_parquet_dir(f"{MIRROR}/default_checkpoint/indexed_train")
    tr_users = tr["userIndex"].to_numpy().astype(np.int32)
    tr_items = tr["itemIndex"].to_numpy().astype(np.int32)
    del tr
    n_tr = len(tr_users)
    print(f"  indexed_train: {n_tr:,} (user,item) rows (verified duplicate-free)", flush=True)
    order = np.lexsort((tr_items, tr_users))
    wu = tr_users[order]
    wi = tr_items[order]
    del order, tr_users, tr_items
    wuniq, wstart = np.unique(wu, return_index=True)
    woff = np.append(wstart, len(wu)).astype(np.int64)
    w_hist_all = np.diff(woff).astype(np.int32)
    train_users = wuniq
    del wu, wstart

    # ==================================================================
    # STEP 3 — recommendation tables (raw + novel)
    # ==================================================================
    banner("STEP 3: RECOMMENDATION TABLES (raw + novel)")
    ar = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_raw_recs")
    ar_users = ar["userIndex"].to_numpy().astype(np.int32)
    ar_off, ar_items = struct_items(ar, "recommendations")
    ar_rats = ar["recommendations"].combine_chunks().values \
        .field("rating").to_numpy().astype(np.float64)
    assert len(ar_rats) == len(ar_items), "als rating/item count mismatch"
    del ar
    n_ar = len(ar_users)
    assert n_ar == EXPECTED["als_raw_users"], f"als raw users {n_ar} != {EXPECTED['als_raw_users']}"
    als_raw_len = int(np.diff(ar_off).max())
    assert als_raw_len == 100 and int(np.diff(ar_off).min()) == 100, \
        f"als_raw_recs list width not uniform 100 (min {int(np.diff(ar_off).min())}, max {als_raw_len})"
    print(f"  als_raw_recs: {n_ar:,} users (list len {als_raw_len})", flush=True)

    ap = read_parquet_dir(f"{MIRROR}/apriori_checkpoint/apriori_raw_recs")
    ap_users = ap["userIndex"].to_numpy().astype(np.int32)
    ap_off, ap_items = struct_items(ap, "recommendations")
    del ap
    n_ap = len(ap_users)
    assert n_ap == EXPECTED["ap_raw_users"], f"apriori raw users {n_ap} != {EXPECTED['ap_raw_users']}"
    ap_raw_len = int(np.diff(ap_off).max())
    print(f"  apriori_raw_recs: {n_ap:,} users (max list len {ap_raw_len})", flush=True)

    an = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_novel")
    an_users = an["userIndex"].to_numpy().astype(np.int32)
    an_off, an_items = list_col(an, "predicted_items")
    del an
    assert int(np.diff(an_off).max()) <= KN_OVEL, \
        f"als_novel list too long for sanity (max {int(np.diff(an_off).max())} > {KN_OVEL})"
    pn = read_parquet_dir(f"{MIRROR}/apriori_checkpoint/apriori_novel_recs")
    pn_users = pn["userIndex"].to_numpy().astype(np.int32)
    pn_off, pn_items = list_col(pn, "predicted_items")
    del pn
    assert int(np.diff(pn_off).max()) <= KN_OVEL, \
        f"apriori_novel_recs list too long for sanity (max {int(np.diff(pn_off).max())} > {KN_OVEL})"
    print(f"  als_novel: {len(an_users):,} users; apriori_novel_recs: {len(pn_users):,} users",
          flush=True)

    # ==================================================================
    # STEP 4 — intersection user set (eval set) + row maps
    # ==================================================================
    banner("STEP 4: INTERSECTION USER SET (ALS raw ∩ Apriori raw ∩ ground truth)")
    u_als = np.unique(ar_users)
    u_ap = np.unique(ap_users)
    eval_set = np.intersect1d(np.intersect1d(u_als, u_ap), u_gt)
    n_users = len(eval_set)
    print(f"  eval set: {n_users:,} users", flush=True)
    assert n_users == EXPECTED["eval_users"], f"eval set {n_users} != {EXPECTED['eval_users']}"

    # user -> TABLE-ROW maps (tables are NOT sorted by userIndex; a
    # sorted-rank into table-order offsets is invalid — see table_row_map)
    row_ar = table_row_map(ar_users)[eval_set]
    row_ap = table_row_map(ap_users)[eval_set]
    gt_row_map = table_row_map(gt_users)
    row_gt = gt_row_map[eval_set]
    for row, tag in ((row_ar, "als_raw_recs"), (row_ap, "apriori_raw_recs"),
                     (row_gt, "ground_data")):
        assert (row >= 0).all(), f"eval-set user missing from {tag}"
    del gt_users
    # row_tr is the ONE legitimate sorted-rank below: w_hist_all/woff were
    # built from the lexsorted train rows, i.e. in sorted-user order, so the
    # k-th sorted user maps to the k-th watched offset.
    row_tr = np.searchsorted(train_users, eval_set)
    assert np.all(train_users[row_tr] == eval_set)

    t_truth = (gt_off[row_gt + 1] - gt_off[row_gt]).astype(np.int32)
    w_hist = w_hist_all[row_tr]
    n_nonempty = int(np.sum(t_truth > 0))
    assert n_nonempty == n_users, \
        f"expected all eval users to have non-empty truth ({n_nonempty:,}/{n_users:,})"
    strat = np.where(w_hist < 10, 0, np.where(w_hist < 30, 1, 2)).astype(np.int8)
    print(f"  strata sizes: newbie={int((strat == 0).sum()):,} "
          f"mid={int((strat == 1).sum()):,} whale={int((strat == 2).sum()):,} "
          f"(watched-item counts)", flush=True)

    max_item = max(int(item_ix.max()), int(ar_items.max()), int(ap_items.max()),
                   int(gt_flat.max()), int(wi.max()))
    mask_sz = max_item + 1
    assert mask_sz >= n_items
    print(f"  item index space: 0..{max_item} (size {mask_sz:,})", flush=True)

    # niche mask + popularity deciles over the full item index space
    niche_mask = np.zeros(mask_sz, dtype=bool)
    niche_mask[pop_ix[pop_uc <= med]] = True
    dec = np.full(mask_sz, -1, dtype=np.int8)
    if n_pop:
        q = np.quantile(pop_uc, np.arange(1, 10) / 10)
        dec[pop_ix] = np.digitize(pop_uc, q).astype(np.int8)
    del pop_ix, pop_uc, uc_sorted

    # flat watched/truth occurrences for eval users (for inverted indexes)
    w_lens = w_hist.astype(np.int64)
    w_starts = woff[row_tr]
    w_total = int(w_lens.sum())
    w_idx = (np.repeat(w_starts, w_lens)
             + (np.arange(w_total, dtype=np.int64)
                - np.repeat(np.concatenate([[0], np.cumsum(w_lens)[:-1]]), w_lens)))
    w_flat = wi[w_idx].astype(np.int32)
    w_users = np.repeat(np.arange(n_users, dtype=np.int32), w_lens)
    assert len(w_flat) == w_total
    del w_idx, w_starts, wi

    gt_starts = gt_off[row_gt]
    gt_lens = t_truth.astype(np.int64)
    gt_total = int(gt_lens.sum())
    gt_idx = (np.repeat(gt_starts, gt_lens)
              + (np.arange(gt_total, dtype=np.int64)
                 - np.repeat(np.concatenate([[0], np.cumsum(gt_lens)[:-1]]), gt_lens)))
    gt_flat_ev = gt_flat[gt_idx].astype(np.int32)
    gt_users_ev = np.repeat(np.arange(n_users, dtype=np.int32), gt_lens)
    assert len(gt_flat_ev) == gt_total
    del gt_idx, gt_starts

    print(f"  building inverted indexes (truth {gt_total:,} pairs, watched {w_total:,} pairs) ...",
          flush=True)
    inv_truth = build_inv(gt_flat_ev, gt_users_ev)
    inv_watched = build_inv(w_flat, w_users)
    del w_flat, w_users

    # niche-truth occurrences + per-user niche-truth counts
    is_nt = niche_mask[gt_flat_ev]
    t_niche = np.bincount(gt_users_ev[is_nt], minlength=n_users).astype(np.int32)
    nt_occ = gt_flat_ev[is_nt]
    nt_users = gt_users_ev[is_nt]
    del gt_flat_ev, gt_users_ev, is_nt
    # NOTE: gt_flat kept alive — STEP 6 sanity_eval indexes into it; freed there.
    inv_nt = build_inv(nt_occ, nt_users) if len(nt_occ) else {}
    del nt_occ, nt_users
    s_niche = int(t_niche.sum())
    share_niche = s_niche / gt_total if gt_total else 0.0
    m_niche = s_niche / n_users
    n_niche_users = int((t_niche > 0).sum())
    print(f"  niche: {share_niche:.2%} of test interactions; mean niche-truth/user="
          f"{m_niche:.4f}; users with niche truth: {n_niche_users:,}", flush=True)

    # ==================================================================
    # STEP 5 — ALS factors -> ONE score product -> top-1000 per eval user
    # ==================================================================
    banner(f"STEP 5: ALS FACTOR PRODUCT (float32, chunk {CHUNK_PROD}, top-{DEEP}/user)")
    uf_t = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_model/userFactors")
    uf_ids = uf_t["id"].to_numpy().astype(np.int64)
    uf_col = uf_t["features"].combine_chunks()
    uf_off = uf_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    uf_flat = uf_col.values.to_numpy().astype(np.float32)
    rank = int(np.diff(uf_off)[0])
    assert np.all(np.diff(uf_off) == rank), "userFactors rows not uniform length"
    assert rank == EXPECTED["rank"], f"rank {rank} != {EXPECTED['rank']}"
    UF = uf_flat.reshape(len(uf_ids), rank)
    del uf_t, uf_col, uf_off, uf_flat

    it_t = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_model/itemFactors")
    it_ids = it_t["id"].to_numpy().astype(np.int64)
    it_col = it_t["features"].combine_chunks()
    it_off = it_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    it_flat = it_col.values.to_numpy().astype(np.float32)
    rank_i = int(np.diff(it_off)[0])
    assert np.all(np.diff(it_off) == rank_i), "itemFactors rows not uniform length"
    IT = it_flat.reshape(len(it_ids), rank_i)
    del it_t, it_col, it_off, it_flat
    assert rank_i == rank, "factor rank mismatch"
    assert len(np.unique(it_ids)) == len(it_ids), "itemFactors ids not unique"
    n_factors = len(it_ids)
    print(f"  userFactors: {len(uf_ids):,} users (rank {rank}); "
          f"itemFactors: {n_factors:,} items (rank {rank_i}); "
          f"item space {mask_sz:,} -> {mask_sz - n_factors:,} items have NO factors "
          f"(MLlib never recommends them)", flush=True)
    assert len(np.intersect1d(uf_ids, u_als)) == len(u_als), \
        "userFactors users != als_raw_recs users"

    it_order = np.argsort(it_ids)
    it_ids_s = it_ids[it_order]
    IT = IT[it_order]
    del it_ids, it_order
    IT_T = IT.T  # (rank, n_factors), rows sorted by item id
    del IT

    uf_order = np.argsort(uf_ids)
    UF_s = UF[uf_order]
    uf_ids_s = uf_ids[uf_order]
    del UF, uf_ids, uf_order
    row_uf = np.searchsorted(uf_ids_s, eval_set)
    assert np.all(uf_ids_s[row_uf] == eval_set), "some eval user missing from userFactors"

    # ---- RATING-DOT GUARD (encodes the 2026-12-04 corrected oracle):
    # for sampled eval users, the saved top-12 ratings must equal the float32
    # factor dot of the saved model within 1e-5. Any divergence means the
    # mirror's model/recs pair (or the user->row mapping) is inconsistent
    # -> stop, no CSVs. (Full 120/120 + Spark 120/120 verified 2026-12-04.)
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(n_users, size=min(200, n_users), replace=False))
    n_rd = n_rm = 0
    for i in sample:
        base = ar_off[row_ar[i]]
        for k in range(12):
            p = base + k
            if p >= len(ar_items):
                break
            itab = int(ar_items[p])
            jf = int(np.searchsorted(it_ids_s, itab))
            if jf >= n_factors or int(it_ids_s[jf]) != itab:
                raise RuntimeError(f"saved rec item {itab} has no factors — "
                                   "MLlib never emits factor-less items")
            d32 = float(np.dot(UF_s[row_uf[i]], IT_T[:, jf]))
            n_rd += 1
            n_rm += int(abs(d32 - ar_rats[p]) < 1e-5)
    print(f"  rating-dot guard: {n_rm}/{n_rd} saved top-12 ratings == float32 "
          f"factor dot (<1e-5) on {len(sample):,} sampled users", flush=True)
    assert n_rm == n_rd, \
        ("saved ALS ratings != saved-model factor dots — checkpoint pair or "
         "user->row mapping inconsistent; stopping, no CSVs.")
    del ar_rats

    deep = np.empty((n_users, DEEP), dtype=np.int32)
    n_top1_cmp = n_top1_match = n_top10_match = n_top100_match = 0
    ar_first = ar_items[ar_off[row_ar]]
    for i0 in range(0, n_users, CHUNK_PROD):
        i1 = min(i0 + CHUNK_PROD, n_users)
        C = i1 - i0
        assert C <= CHUNK_PROD
        S = UF_s[row_uf[i0:i1]] @ IT_T                 # (C, n_factors) float32
        assert S.shape == (C, n_factors)
        part = np.argpartition(S, -DEEP, axis=1)[:, -DEEP:]
        sc = np.take_along_axis(S, part, axis=1)
        del S
        ord_ = np.lexsort((part, -sc))                 # (-score, itemIndex)
        topk = it_ids_s[np.take_along_axis(part, ord_, axis=1)].astype(np.int32)
        del part, sc, ord_
        deep[i0:i1] = topk
        # top-1 vs saved raw top-1
        ok = topk[:, 0] == ar_first[i0:i1]
        n_top1_cmp += int(ok.shape[0])
        n_top1_match += int(ok.sum())
        # top-10 / top-100 SET match vs saved (order-insensitive)
        for K in (10, 100):
            sl = np.empty((C, K), dtype=np.int32)
            for k in range(K):
                sl[:, k] = ar_items[ar_off[row_ar[i0:i1]] + k]
            same = (np.sort(sl, axis=1) == np.sort(deep[i0:i1, :K], axis=1)).all(axis=1)
            if K == 10:
                n_top10_match += int(same.sum())
            else:
                n_top100_match += int(same.sum())
        print(f"  [product] users {i0:,}-{i1:,} done ({i1 / n_users:.1%})", flush=True)
    top1_rate = n_top1_match / n_top1_cmp if n_top1_cmp else 0.0
    print(f"  top-1 match vs saved raw: {n_top1_match:,}/{n_top1_cmp:,} "
          f"= {top1_rate:.4%} (guard >= {TOP1_GUARD:.2%})", flush=True)
    print(f"  top-10 set match: {n_top10_match:,}/{n_users:,} "
          f"= {n_top10_match / n_users:.4%} (reference)", flush=True)
    print(f"  top-100 set match: {n_top100_match:,}/{n_users:,} "
          f"= {n_top100_match / n_users:.4%} (reference)", flush=True)
    if top1_rate < TOP1_GUARD:
        raise RuntimeError(f"Regenerated ALS top-1 diverges from saved raw table "
                           f"({top1_rate:.4%} < {TOP1_GUARD:.2%}) — stopping, no CSVs.")
    del UF_s, IT_T, ar_first

    # ==================================================================
    # STEP 6 — SANITY: unified evaluate_model() reproduction (mandatory)
    # ==================================================================
    banner("STEP 6: SANITY — unified evaluate_model() reproduction (mandatory)")

    def sanity_eval(novel_users, novel_off, novel_items):
        s = np.intersect1d(np.intersect1d(np.unique(novel_users), u_gt), train_users)
        M = len(s)
        # direct user->table-row maps (novel table NOT sorted by userIndex)
        row_n = table_row_map(novel_users)[s]
        row_g = gt_row_map[s]
        assert (row_n >= 0).all(), "sanity user missing from novel table"
        assert (row_g >= 0).all(), "sanity user missing from ground truth"
        t = (gt_off[row_g + 1] - gt_off[row_g]).astype(np.int32)
        # pred matrix (M x KN_OVEL) padded -1
        lens = novel_off[row_n + 1] - novel_off[row_n]
        tot_n = int(lens.sum())
        starts = novel_off[row_n]
        idx = (np.repeat(starts, lens)
               + (np.arange(tot_n, dtype=np.int64)
                  - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)))
        pm_flat = np.full(M * KN_OVEL, -1, dtype=np.int32)
        m_rep = np.repeat(np.arange(M, dtype=np.int64), lens)
        k_rep = (np.arange(tot_n, dtype=np.int64)
                 - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]), lens))
        pm_flat[m_rep * KN_OVEL + k_rep] = novel_items[idx].astype(np.int32)
        del lens, tot_n, starts, idx, m_rep, k_rep
        pm = pm_flat.reshape(M, KN_OVEL)
        # truth inv over this user space (gt_off/gt_flat still in scope)
        t_starts = gt_off[row_g]
        t_lens = t.astype(np.int64)
        tot = int(t_lens.sum())
        t_idx = (np.repeat(t_starts, t_lens)
                 + (np.arange(tot, dtype=np.int64)
                    - np.repeat(np.concatenate([[0], np.cumsum(t_lens)[:-1]]), t_lens)))
        inv_t = build_inv(gt_flat[t_idx].astype(np.int32),
                          np.repeat(np.arange(M, dtype=np.int32), t_lens))
        del t_starts, t_lens, tot, t_idx
        # hit matrix via item-grouped pass
        flat = pm.reshape(-1)
        perm = np.lexsort((np.repeat(np.arange(M, dtype=np.int64), KN_OVEL), flat))
        si = flat[perm]
        uu = perm // KN_OVEL
        hit = np.zeros(len(perm), dtype=bool)
        uniq, starts_u, counts_u = np.unique(si, return_index=True, return_counts=True)
        for kx, j in enumerate(uniq):
            s0, c = starts_u[kx], counts_u[kx]
            if j == -1:
                continue
            hit[s0:s0 + c] = membership(uu[s0:s0 + c], inv_t.get(int(j)))
        del flat, si, uniq
        # uu kept alive — the deduped-hit correction below indexes it
        # scatter back to original slot order (hit is indexed by SORTED position)
        H_flat = np.empty(len(perm), dtype=bool)
        H_flat[perm] = hit
        del perm
        H = H_flat.reshape(M, KN_OVEL).astype(np.uint8)
        del H_flat
        # DEDUPED truth hits per user — the original avg_recall uses
        # F.array_intersect(predicted_items, actual_items), which DEDUPLICATES
        # repeated (item,user) slots. The ALS novel table contains duplicate
        # items (96,217 rows; verified 2026-12-04), so slot-based recall
        # (0.1009) overstates the ledger's dedup recall (0.0989). P@15/MAP
        # keep the MLlib slot semantics (every list position is counted) —
        # they match the ledger exactly, so only R is corrected.
        grp = np.repeat(np.arange(len(starts_u), dtype=np.int64), counts_u)
        chg = (grp[1:] != grp[:-1]) | (uu[1:] != uu[:-1])
        pair_pos = np.concatenate([[0], np.nonzero(chg)[0] + 1])
        dedup_hits = np.bincount(uu[pair_pos][hit[pair_pos]], minlength=M)
        del grp, chg, pair_pos
        h15 = H.sum(axis=1).astype(np.float64)
        P = float(h15.mean()) / KN_OVEL
        nz = t > 0
        R = float((dedup_hits[nz].astype(np.float64) / t[nz]).mean()) \
            if nz.any() else 0.0
        # MAP = mean( sum_{hits, rank order} cum_hits/rank / numLabels )
        Cmat = np.cumsum(H, axis=1).astype(np.float64)
        ranks = np.arange(1, KN_OVEL + 1, dtype=np.float64)[None, :]
        terms = np.where(H > 0, Cmat / ranks, 0.0)
        ap = np.zeros(M, dtype=np.float64)
        if nz.any():
            ap[nz] = terms[nz].sum(axis=1) / t[nz]
        del Cmat, terms
        return {"M": M, "P": P, "R": R, "MAP": float(ap.mean()),
                "t_nonempty": int(nz.sum())}

    san_als = sanity_eval(an_users, an_off, an_items)
    san_ap = sanity_eval(pn_users, pn_off, pn_items)
    del gt_flat  # sanity done with the raw ground-truth flat
    print(f"  ALS sanity users: {san_als['M']:,} (KPI eval set {n_users:,}); "
          f"non-empty truth: {san_als['t_nonempty']:,}", flush=True)
    print(f"  Apriori sanity users: {san_ap['M']:,} (KPI eval set {n_users:,}); "
          f"non-empty truth: {san_ap['t_nonempty']:,}", flush=True)

    # coverage@raw over item_lookup
    cov_als = int(np.isin(np.unique(ar_items), lookup_ix_sorted).sum())
    cov_ap = int(np.isin(np.unique(ap_items), lookup_ix_sorted).sum())
    cov_als_f = cov_als / n_items
    cov_ap_f = cov_ap / n_items
    print(f"  coverage@raw: ALS={cov_als_f:.4f} (ledger {LEDGER['als']['coverage']:.4f}), "
          f"Apriori={cov_ap_f:.4f} (ledger {LEDGER['apriori']['coverage']:.4f})", flush=True)

    sanity_ok = True
    for tag, s, covf in (("als", san_als, cov_als_f), ("apriori", san_ap, cov_ap_f)):
        exp = LEDGER[tag]
        for name, val, target in (
            ("P@15", s["P"], exp["precision_k"]),
            ("R@15", s["R"], exp["avg_recall"]),
            ("MAP", s["MAP"], exp["map"]),
            ("cov@raw", covf, exp["coverage"]),
        ):
            ok = abs(val - target) <= SANITY_TOL
            print(f"  [{tag}] {name}={val:.4f} (ledger {target:.4f}) "
                  f"-> {'PASS' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                sanity_ok = False
    if not sanity_ok:
        print("  SANITY FAILED — stopping; NO CSVs written.", flush=True)
        sys.exit(1)
    print("  SANITY PASS (both models, tolerance 5e-4)", flush=True)
    del an_users, an_off, an_items, pn_users, pn_off, pn_items

    # ==================================================================
    # STEP 7 — KPI pass (chunked, vectorized; no per-user Python loops)
    # ==================================================================
    banner("STEP 7: KPI PASS — pools, curves, union inputs, strata, niche")
    Larr = np.array(log2_prefix(max(KS)))

    def pool_pass(items_full, Lw, acc, dec_rank=None, build_inv_ranked=None, tag=""):
        """items_full: (n_users, Lw) int32 matrix, -1 padding where shorter.
        Computes watched-subtracted pool + truth/niche hits per chunk,
        accumulates into acc. Optionally records per-item (users, 1-based
        ranks) into build_inv_ranked for overlap/Spearman."""
        t0p = time.time()
        for ci, i0 in enumerate(range(0, n_users, CHUNK_STAT)):
            i1 = min(i0 + CHUNK_STAT, n_users)
            C = i1 - i0
            assert C == min(CHUNK_STAT, n_users - i0), "chunk row-count guard"
            items_c = items_full[i0:i1]
            assert items_c.shape == (C, Lw)
            flat = items_c.reshape(-1)
            u_loc = np.repeat(np.arange(C, dtype=np.int64), Lw)
            perm = np.lexsort((u_loc, flat))           # by (item, user)
            si = flat[perm]
            uu = (perm // Lw + i0).astype(np.int32)    # global eval row
            del u_loc, flat
            uniq, starts_u, counts_u = np.unique(si, return_index=True, return_counts=True)
            n_slots = len(perm)
            keep_s = np.empty(n_slots, dtype=bool)
            hit_s = np.empty(n_slots, dtype=bool)
            hitn_s = np.empty(n_slots, dtype=bool)
            for kx, j in enumerate(uniq):
                s0, c = starts_u[kx], counts_u[kx]
                if j == -1:
                    keep_s[s0:s0 + c] = False
                    hit_s[s0:s0 + c] = False
                    hitn_s[s0:s0 + c] = False
                    continue
                tg = uu[s0:s0 + c]
                keep_s[s0:s0 + c] = ~membership(tg, inv_watched.get(int(j)))
                hit_s[s0:s0 + c] = membership(tg, inv_truth.get(int(j)))
                hitn_s[s0:s0 + c] = membership(tg, inv_nt.get(int(j)))
            keep_o = np.empty(n_slots, dtype=bool)
            keep_o[perm] = keep_s
            keep_m = keep_o.reshape(C, Lw)
            # compacted 1-based rank within the watched-subtracted pool —
            # matches the original's posexplode over the filtered pool_struct
            cum_keep = np.cumsum(keep_m, axis=1).astype(np.int32)
            rk_s = np.where(keep_s, cum_keep[perm // Lw, perm % Lw], 0)
            del cum_keep
            if build_inv_ranked is not None:
                # accumulate per-chunk parts (an item spans many chunks; the
                # final concatenation happens at the end of pool_pass)
                for kx, j in enumerate(uniq):
                    s0, c = starts_u[kx], counts_u[kx]
                    if j == -1:
                        continue
                    kmask = keep_s[s0:s0 + c]
                    if kmask.any():
                        build_inv_ranked.setdefault(int(j), []).append(
                            (uu[s0:s0 + c][kmask],
                             rk_s[s0:s0 + c][kmask].astype(np.int32)))
            del uniq
            hit_o = np.empty(n_slots, dtype=bool)
            hit_o[perm] = hit_s
            hitn_o = np.empty(n_slots, dtype=bool)
            hitn_o[perm] = hitn_s
            del keep_s, hit_s, hitn_s, perm, si, uu, rk_s
            Hraw = (hit_o & keep_o).reshape(C, Lw).astype(np.uint8)
            Hn_raw = (hitn_o & keep_o).reshape(C, Lw).astype(np.uint8)
            del keep_o, hit_o, hitn_o
            pool_size_c = keep_m.sum(axis=1).astype(np.int32)
            # compact: kept items first, original order preserved (stable)
            order2 = np.argsort(keep_m.astype(np.int8) * -1, axis=1, kind="stable")
            H_filt = np.take_along_axis(Hraw, order2, axis=1)
            Hn_filt = np.take_along_axis(Hn_raw, order2, axis=1)
            items_filt = np.take_along_axis(items_c, order2, axis=1)
            del Hraw, Hn_raw, order2, keep_m
            colidx = np.arange(Lw)[None, :]
            valid = colidx < pool_size_c[:, None]
            H_filt = np.where(valid, H_filt, 0).astype(np.uint8)
            Hn_filt = np.where(valid, Hn_filt, 0).astype(np.uint8)
            items_filt = np.where(valid, items_filt, -1).astype(np.int32)
            del valid
            acc.add(i0, i1, pool_size_c, H_filt, items_filt, Lw, dec_rank, dec, Larr)
            # niche reach (users with t_niche>0)
            tn_c = t_niche[i0:i1]
            mt = tn_c > 0
            if mt.any():
                hn = Hn_filt.sum(axis=1).astype(np.float64)
                acc.niche_sum += float((hn[mt] / tn_c[mt].astype(np.float64)).sum())
                acc.niche_cnt += int(mt.sum())
            del H_filt, Hn_filt, items_filt, pool_size_c
            if (ci + 1) % 2 == 0:
                print(f"  [{tag}] chunk {ci + 1}: users {i1:,}/{n_users:,} "
                      f"({i1 / n_users:.1%}) elapsed {(time.time() - t0p) / 60:.1f} min",
                      flush=True)
        assert acc.chunks == (n_users + CHUNK_STAT - 1) // CHUNK_STAT, \
            f"[{tag}] pool_pass chunk-count guard: {acc.chunks}"
        if build_inv_ranked is not None:
            # chunks were processed in ascending user order, so the
            # concatenated per-item user arrays stay sorted
            for j, parts in build_inv_ranked.items():
                build_inv_ranked[j] = (np.concatenate([p[0] for p in parts]),
                                       np.concatenate([p[1] for p in parts]))
        print(f"  [{tag}] done ({time.time() - t0p:.0f} s)", flush=True)

    # --- ALS@100 (saved) ---
    als100 = np.empty((n_users, 100), dtype=np.int32)
    for k in range(100):
        als100[:, k] = ar_items[ar_off[row_ar] + k]
    acc_als = PoolAccumulator(n_users, t_truth, strat, (100,))
    A_inv_ranked = {}
    dec_als = np.zeros((10, 10), dtype=np.int64)
    pool_pass(als100, 100, acc_als, dec_rank=dec_als,
              build_inv_ranked=A_inv_ranked, tag="als100")
    del als100

    # --- Apriori@50 (saved) ---
    ap_lens = ap_off[row_ap + 1] - ap_off[row_ap]
    ap50 = np.full((n_users, ap_raw_len), -1, dtype=np.int32)
    for k in range(ap_raw_len):
        have = ap_lens > k
        ap50[have, k] = ap_items[ap_off[row_ap[have]] + k]
    acc_ap = PoolAccumulator(n_users, t_truth, strat, (ap_raw_len,))
    B_inv_ranked = {}
    dec_ap = np.zeros((10, 5), dtype=np.int64)
    pool_pass(ap50, ap_raw_len, acc_ap, dec_rank=dec_ap,
              build_inv_ranked=B_inv_ranked, tag=f"ap{ap_raw_len}")
    del ap50, ap_lens

    # --- ALS deep top-1000 (factor product) ---
    acc_deep = PoolAccumulator(n_users, t_truth, strat, (200, 500, DEEP))
    pool_pass(deep, DEEP, acc_deep, tag="deep")
    del deep

    # ==================================================================
    # STEP 8 — union / overlap / Spearman from ranked inverted indexes
    # ==================================================================
    banner("STEP 8: UNION + OVERLAP + SPEARMAN")
    shared_cnt = np.zeros(n_users, dtype=np.int32)
    shared_hit_cnt = np.zeros(n_users, dtype=np.int32)
    sp_n = 0
    sp_sa = sp_sb = sp_sab = sp_sa2 = sp_sb2 = 0.0
    items_both = sorted(set(A_inv_ranked) & set(B_inv_ranked))
    t0s = time.time()
    for j in items_both:
        au, ar_a = A_inv_ranked[j]
        bu, br_b = B_inv_ranked[j]
        um, ia, ib = np.intersect1d(au, bu, return_indices=True)
        if um.size == 0:
            continue
        np.add.at(shared_cnt, um, 1)
        fa = ar_a[ia].astype(np.float64)
        fb = br_b[ib].astype(np.float64)
        sp_n += int(um.size)
        sp_sa += float(fa.sum())
        sp_sb += float(fb.sum())
        sp_sab += float((fa * fb).sum())
        sp_sa2 += float((fa * fa).sum())
        sp_sb2 += float((fb * fb).sum())
        tj = inv_truth.get(j)
        if tj is not None:
            m2 = membership(um, tj)
            if m2.any():
                np.add.at(shared_hit_cnt, um[m2], 1)
    rho = spearman_from_sums(sp_n, sp_sa, sp_sb, sp_sab, sp_sa2, sp_sb2)
    users_shared = int((shared_cnt > 0).sum())
    mean_shared = float(shared_cnt.mean())
    print(f"  shared candidates: {sp_n:,} over {users_shared:,} users "
          f"({users_shared / n_users:.2%}); Spearman={rho:.4f} "
          f"(merge took {(time.time() - t0s) / 60:.1f} min)", flush=True)

    # union + overlap
    nz = t_truth > 0
    a_size = acc_als.pool_size[100]
    ap_size = acc_ap.pool_size[ap_raw_len]
    a_hits = acc_als.h_full[100]
    ap_hits = acc_ap.h_full[ap_raw_len]
    union_size = (a_size + ap_size - shared_cnt).astype(np.int32)
    union_reach = float(((a_hits + ap_hits - shared_hit_cnt)[nz] / t_truth[nz]).mean())
    a_reach = float((a_hits[nz] / t_truth[nz]).mean())
    ap_reach = float((ap_hits[nz] / t_truth[nz]).mean())
    deep_reach = float((acc_deep.h_full[DEEP][nz] / t_truth[nz]).mean())
    d200_reach = float((acc_deep.h_full[200][nz] / t_truth[nz]).mean())
    d500_reach = float((acc_deep.h_full[500][nz] / t_truth[nz]).mean())

    ap_hits_tot = int(ap_hits.sum())
    als_hits_tot = int(a_hits.sum())
    shared_hit_tot = int(shared_hit_cnt.sum())
    ap_out_tot = ap_hits_tot - shared_hit_tot
    als_out_tot = als_hits_tot - shared_hit_tot
    frac_ap_out = ap_out_tot / ap_hits_tot if ap_hits_tot else 0.0
    frac_als_out = als_out_tot / als_hits_tot if als_hits_tot else 0.0
    ap_pos = ap_hits > 0
    als_pos = a_hits > 0
    ap_out_user_frac = float(((ap_hits - shared_hit_cnt)[ap_pos]
                              / ap_hits[ap_pos]).mean()) if ap_pos.any() else 0.0
    als_out_user_frac = float(((a_hits - shared_hit_cnt)[als_pos]
                               / a_hits[als_pos]).mean()) if als_pos.any() else 0.0
    print(f"  Apriori truth hits outside ALS@100 pool: {ap_out_tot:,}/{ap_hits_tot:,} "
          f"= {frac_ap_out:.4%} (item-level)", flush=True)
    print(f"  ALS@100 truth hits outside Apriori pool: {als_out_tot:,}/{als_hits_tot:,} "
          f"= {frac_als_out:.4%} (item-level)", flush=True)

    # ==================================================================
    # STEP 9 — assemble rows + CSVs
    # ==================================================================
    banner("STEP 9: ASSEMBLE + WRITE e0fs_*.csv")
    REACH_ROWS = []
    CURVE_ROWS = []
    OVERLAP_ROWS = []
    STRATA_ROWS = []
    NICHE_ROWS = []
    STRAT_NAMES = ["newbie(<10)", "mid(10-29)", "whale(>=30)"]

    def curve_rows(acc, label, Lw):
        """Per-k curve rows from the accumulator's top-100-slice stats."""
        rows = []
        for k in KS:
            P = acc.P_sum[k] / n_users
            R = acc.R_sum[k] / n_nonempty
            N = acc.N_sum[k] / n_nonempty
            rows.append([label, k, P, R, N,
                         acc.mrr_sum / n_users, acc.f15_sum / n_users, None,
                         n_users, int(acc.H_tot[k])])
        return rows

    def reach_of(hits):
        return float((hits[nz] / t_truth[nz]).mean())

    # ALS@100
    m = {"reach": a_reach,
         "p50": float(np.percentile(a_size, 50)),
         "p90": float(np.percentile(a_size, 90)),
         "mean": float(a_size.mean())}
    REACH_ROWS.append(["als", "ALS@100 (saved)", 100, m["reach"], m["p50"], m["p90"], m["mean"]])
    als_r15 = acc_als.R_sum[15] / n_nonempty
    lift_als = als_r15 / m["reach"] if m["reach"] > 0 else 0.0
    _rows = curve_rows(acc_als, "ALS@100 (saved)", 100)
    for r in _rows:
        r[7] = lift_als
    CURVE_ROWS += _rows

    # Apriori
    m = {"reach": ap_reach,
         "p50": float(np.percentile(ap_size, 50)),
         "p90": float(np.percentile(ap_size, 90)),
         "mean": float(ap_size.mean())}
    REACH_ROWS.append(["apriori", f"Apriori@{ap_raw_len} (saved)", ap_raw_len,
                       m["reach"], m["p50"], m["p90"], m["mean"]])
    ap_r15 = acc_ap.R_sum[15] / n_nonempty
    lift_ap = ap_r15 / m["reach"] if m["reach"] > 0 else 0.0
    _rows = curve_rows(acc_ap, f"Apriori@{ap_raw_len} (saved)", ap_raw_len)
    for r in _rows:
        r[7] = lift_ap
    CURVE_ROWS += _rows

    # union
    u = {"reach": union_reach,
         "p50": float(np.percentile(union_size, 50)),
         "p90": float(np.percentile(union_size, 90)),
         "mean": float(union_size.mean())}
    REACH_ROWS.append(["union", "union (ALS@100 + Apriori)", "100+50",
                       u["reach"], u["p50"], u["p90"], u["mean"]])

    # ALS deep pools (curves share the top-100 slice; reach per prefix)
    for d, reach_d in ((200, d200_reach), (500, d500_reach), (DEEP, deep_reach)):
        ps = acc_deep.pool_size[d]
        m = {"reach": reach_d,
             "p50": float(np.percentile(ps, 50)),
             "p90": float(np.percentile(ps, 90)),
             "mean": float(ps.mean())}
        REACH_ROWS.append(["als", f"ALS@{d} (regen)", d, m["reach"],
                           m["p50"], m["p90"], m["mean"]])
        lift_d = (acc_deep.R_sum[15] / n_nonempty) / m["reach"] if m["reach"] > 0 else 0.0
        _rows = curve_rows(acc_deep, f"ALS@{d} (regen)", DEEP)
        for r in _rows:
            r[7] = lift_d
        CURVE_ROWS += _rows

    OVERLAP_ROWS = [
        ["apriori_hits_total", ap_hits_tot],
        ["apriori_hits_outside_als100_pool", ap_out_tot],
        ["frac_apriori_hits_outside_als100", frac_ap_out],
        ["als100_hits_total", als_hits_tot],
        ["als100_hits_outside_apriori_pool", als_out_tot],
        ["frac_als100_hits_outside_apriori", frac_als_out],
        ["shared_candidates_total", sp_n],
        ["users_with_shared_candidates", users_shared],
        ["frac_users_with_shared_candidates", users_shared / n_users],
        ["mean_shared_candidates_per_user", mean_shared],
        ["spearman_rank_corr_shared_candidates", rho],
    ]

    for p, tag, model_label in (("als100", "ALS@100", "als"),
                                ("deep", f"ALS@{DEEP} (deep pool)", "als"),
                                ("ap", f"Apriori@{ap_raw_len}", "apriori")):
        acc = acc_als if p == "als100" else (acc_deep if p == "deep" else acc_ap)
        for st in range(3):
            a = acc.str[st]
            STRATA_ROWS.append([model_label, tag, STRAT_NAMES[st], a["n"],
                                a["reach"] / a["reach_cnt"] if a["reach_cnt"] else 0.0,
                                a["r15"] / a["reach_cnt"] if a["reach_cnt"] else 0.0,
                                a["mrr"] / a["n"] if a["n"] else 0.0,
                                a["ndcg"] / a["reach_cnt"] if a["reach_cnt"] else 0.0,
                                a["f15"] / a["n"] if a["n"] else 0.0])

    for p, tag, model_label in (("als100", "ALS@100", "als"),
                                ("deep", f"ALS@{DEEP} (deep pool)", "als"),
                                ("ap", f"Apriori@{ap_raw_len}", "apriori")):
        acc = acc_als if p == "als100" else (acc_deep if p == "deep" else acc_ap)
        NICHE_ROWS.append([model_label, tag, n_niche_users, m_niche, share_niche,
                           acc.niche_sum / acc.niche_cnt if acc.niche_cnt else 0.0])

    write_csv(f"{REPORT_DIR}/e0fs_reach.csv",
              ["model", "pool", "d", "reach", "pool_size_p50", "pool_size_p90", "pool_size_mean"],
              REACH_ROWS)
    write_csv(f"{REPORT_DIR}/e0fs_curves.csv",
              ["model", "k", "precision", "recall", "ndcg", "mrr_at_100", "f1_at_15",
               "lift_r15_over_reach", "users", "total_hits_at_k"],
              CURVE_ROWS)
    write_csv(f"{REPORT_DIR}/e0fs_overlap.csv", ["metric", "value"], OVERLAP_ROWS)
    write_csv(f"{REPORT_DIR}/e0fs_strata.csv",
              ["model", "pool", "stratum", "n_users", "reach", "r15_pool_order",
               "mrr_at_100", "ndcg_at_15", "f1_at_15"],
              STRATA_ROWS)
    write_csv(f"{REPORT_DIR}/e0fs_niche.csv",
              ["model", "pool", "users_with_niche_truth", "mean_niche_truth_per_user",
               "niche_share_of_truth", "niche_reach"],
              NICHE_ROWS)

    # ==================================================================
    # STEP 10 — journal summary
    # ==================================================================
    als100_r = a_reach
    als_deep_r = deep_reach
    ap_r = ap_reach
    un_r = union_reach

    banner("JOURNAL SUMMARY — T5 E0 / J1 deterministic local re-run (FULL SCALE)")
    print(f"Eval set: {n_users:,} users (ALS raw ∩ Apriori raw ∩ ground); "
          f"all with non-empty truth")
    print(f"Sanity user sets: ALS {san_als['M']:,} / Apriori {san_ap['M']:,} "
          f"(novel ∩ ground ∩ train)")
    print(f"Sanity ALS: P/R/MAP/cov = {san_als['P']:.4f}/{san_als['R']:.4f}/"
          f"{san_als['MAP']:.4f}/{cov_als_f:.4f}  (ledger 0.0321/0.0989/0.0319/0.0866) PASS")
    print(f"Sanity Apriori: P/R/MAP/cov = {san_ap['P']:.4f}/{san_ap['R']:.4f}/"
          f"{san_ap['MAP']:.4f}/{cov_ap_f:.4f}  (ledger 0.0359/0.1117/0.0367/0.3413) PASS")
    print(f"Top-1 regen match: {top1_rate:.4%} (top-10 set {n_top10_match / n_users:.4%}, "
          f"top-100 set {n_top100_match / n_users:.4%})")
    print("-" * 80)
    print("REACH (pool recall, watched subtracted):")
    for r in REACH_ROWS:
        print(f"  {r[0]:<9} {r[1]:<26} reach={r[3]:.4f}  p50={r[4]:.0f} p90={r[5]:.0f}")
    print(f"  TRUNCATION ANSWER: ALS Reach@100={als100_r:.4f} vs Reach@{DEEP}={als_deep_r:.4f} "
          f"({als100_r / als_deep_r:.1%} of deep reach)")
    print(f"  HYBRID HEADROOM: union Reach={un_r:.4f} vs max(both)="
          f"{max(als100_r, ap_r):.4f}  (+{un_r - max(als100_r, ap_r):.4f} absolute)")
    print("-" * 80)
    print("POOL-GAP vs RANKING-GAP (R@15 pool's-own-order; Lift = meanR15/meanReach):")
    gap = ap_r15 - als_r15
    reach_contrib = (ap_r - als100_r) * lift_als
    lift_contrib = als100_r * (lift_ap - lift_als)
    cross = (ap_r - als100_r) * (lift_ap - lift_als)
    print(f"  R@15 ALS@100-pool={als_r15:.4f}  Apriori={ap_r15:.4f}  gap(Ap-ALS)={gap:+.4f}")
    print(f"  3-term split: pool/reach={reach_contrib:+.4f}  ranking/lift={lift_contrib:+.4f}  "
          f"cross(ΔR·ΔL)={cross:+.4f}  (sum={reach_contrib + lift_contrib + cross:+.4f})")
    print(f"  Lift: ALS@100={lift_als:.4f}  Apriori={lift_ap:.4f}")
    print("  NOTE: ALS R@15 here is the RAW pool order (ALS rating), not the production")
    print("  penalty+genre re-rank order; the production number is the sanity-eval R@15 above.")
    print("-" * 80)
    print("DEPTH CURVES (pool's own order; each cell: P@k / R@k / NDCG@k):")
    labels = ["ALS@100 (saved)", f"Apriori@{ap_raw_len} (saved)",
              "ALS@200 (regen)", "ALS@500 (regen)", f"ALS@{DEEP} (regen)"]
    print("      " + "".join(f"{lab[:15]:>17}" for lab in labels))
    for k in KS:
        line = f"{k:<7}"
        for lab in labels:
            row = next(r for r in CURVE_ROWS if r[0] == lab and r[1] == k)
            line += f"{(f'{row[2]:.3f}/{row[3]:.3f}/{row[4]:.3f}'):>17}"
        print(line)
    print("-" * 80)
    print("OVERLAP + SCORE CORRELATION:")
    for r in OVERLAP_ROWS:
        print(f"  {r[0]}: {r[1] if isinstance(r[1], int) else round(float(r[1]), 4)}")
    print("-" * 80)
    print("STRATA (reach + R@15 pool-order; newbie<10 / mid10-29 / whale>=30):")
    for r in STRATA_ROWS:
        print(f"  {r[0]:<9} {r[1]:<24} {r[2]:<12} n={r[3]:>9,}  reach={r[4]:.4f}  R@15={r[5]:.4f}")
    print("-" * 80)
    print(f"NICHE (bottom-50% popularity; {n_niche:,} items, median user_count={med:.0f}):")
    for r in NICHE_ROWS:
        print(f"  {r[0]:<9} {r[1]:<24} niche reach={r[5]:.4f} (n={r[2]:,} users w/ niche truth; "
              f"niche share of truth={r[4]:.2%})")
    print("-" * 80)
    print("POPULARITY DECILE x RANK-BUCKET for truth hits (ALS@100; bucket = 10 ranks):")
    print("       " + "".join(f"{b:>8}" for b in range(10)))
    for d_ in range(10):
        print(f"  d{d_:<2} " + "".join(f"{v:>8,}" for v in dec_als[d_]))
    print("POPULARITY DECILE x RANK-BUCKET for truth hits (Apriori@50; bucket = 10 ranks):")
    for d_ in range(10):
        print(f"  d{d_:<2} " + "".join(f"{v:>8,}" for v in dec_ap[d_]))
    print("-" * 80)
    print(f"CSVs: {REPORT_DIR}/e0fs_reach.csv, e0fs_curves.csv, e0fs_overlap.csv, "
          f"e0fs_strata.csv, e0fs_niche.csv")
    print(f"Total wall time: {(time.time() - t0) / 60:.1f} min")
    print("RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
