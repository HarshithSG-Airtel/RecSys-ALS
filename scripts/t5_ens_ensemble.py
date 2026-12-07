#!/usr/bin/env python3
"""
T5 ENS / J5 — UNION-POOL ENSEMBLE EXPERIMENT (z-blend + RRF), DETERMINISTIC LOCAL
===============================================================================

EXPERIMENT (no retrain): union-pool ensemble over the EXISTING rec artifacts of
the 2026-12-01 snapshot. Per user, union pool = (a) ALS top-1000 from the saved
model factors (chunked float32 user x item product) UNION (b) the saved
production Apriori ranked list (apriori_raw_recs, <=50, production order).
The union is novelty-filtered (watched = indexed_train) and ranked by:

  * z-blend w in {0.5, 0.7, 0.9}: z-normalize each model's scores WITHIN ITS
    OWN LIST (ALS within its top-1000; Apriori within its own <=50 list,
    population std ddof=0, std==0 or list<=1 -> z=0); item score =
    w*z_ALS + (1-w)*z_Ap, with z = 0 for items missing from that model's list
    (neutral).
  * RRF k=60: score = 1/(60+rank_ALS) + 1/(60+rank_Ap), 0 for a missing side.
    rank = 1-based position within the model's OWN list (ALS: within top-1000;
    Apriori: within its saved <=50 list). The novelty filter only removes
    items from pool membership; it does not re-rank the model lists.
  * top-15 per user by final score; ties -> lower itemIndex (documented).

All work is driver-side pyarrow/numpy (SPARK-JOIN-FREE — standing guard rule 1:
no Spark shuffle/cache joins on this node; E0 established the pattern). GCS is
read-only for inputs; writes ONLY under als/ens_t5_*/ (four top-15 tables in
EXACTLY the als_novel schema: userIndex int32, predicted_items list<int32>,
genre_scores list<double> — the final ensemble score goes into genre_scores,
documented that way in ens_results.md).

SCORE CONVENTION (documented): the Apriori blend uses the SAVED production
scores — apriori_raw_recs.recommendations.rating (float64 = the production
total_score each item was ranked on). A full sim-based RECONSTRUCTION
(day=2026-12-01 partition — verified in utils/config.py:
apriori_results_path=gs://wynk-ml-workspace/xstream/clickApriori/,
apriori_results_day=2026-12-01 — top-20 slice, sum over watched items,
replicating AprioriModelPipeline.generate_recommendations semantics) is run as
an independent INTEGRITY CHECK: it must (i) reproduce the saved production
order (top-50 by -score, itemIndex) for >= 99.9% of users, (ii) reproduce the
saved ratings to < 1e-6 relative error, (iii) have 0 listed items missing. If
the check passes, the saved ratings are confirmed as the production scores and
are the exact blend input; if it fails, the run stops before quoting ensemble
numbers. ALS scores are the float32 factor-product scores (verified against
the saved top-12 raw ratings by the E0 rating-dot guard logic).

SANITY (mandatory, tol 5e-4, computed before anything is trusted; on failure
NO CSVs/tables are written and the run stops):
  * the 2026-12-02 ledger baselines reproduced EXACTLY by this eval port on
    each model's own eval set (novel users ∩ ground ∩ train):
      ALS     P@15/R@15/MAP/cov@raw = 0.0321/0.0989/0.0319/0.0866
      Apriori P@15/R@15/MAP/cov@raw = 0.0359/0.1117/0.0367/0.3413
    MLlib binary-relevance semantics (verified in E0 against the pyspark
    RankingMetrics doctest): precisionAt(k)=mean over ALL rows;
    meanAveragePrecision = mean over ALL rows of (sum_{hits} cum_hits/rank
    / |truth|); R@15 uses DEDUPED truth hits (the ledger's array_intersect
    semantics) — identical to slot hits for ensemble lists (sets by
    construction).
  * regenerated ALS top-1 == saved als_raw_recs top-1 for >= 99.99% of users.

User sets: ALS raw 2,665,624 | Apriori raw 2,662,714 | ground 2,357,466 |
TRUE intersection (both models' rec users ∩ ground ∩ train) = 2,355,877.
Ensemble table users = ALS users ∩ Apriori users (every such user has ALS
factors, since userFactors users == ALS raw users); eval on the 2,355,877
intersection.

Outputs:
  GCS    gs://wynk-ml-workspace/_temp/harshith/als/ens_t5_{w0.5,w0.7,w0.9,rrf}/
  CSV    /tmp/opencode/t5_reports/ens_{variants,strata,apriori_recon,guards}.csv
  report /tmp/opencode/t5_reports/ens_results.md
  log    /tmp/opencode/t5_ens_local.log (RUN_COMPLETE + EXIT=)

SMOKE: ENS_SMOKE_USERS=N restricts the recon/ensemble passes to N users
(logic test only; sanity ledger asserts + top-1 guard + GCS writes are
skipped in smoke mode).
"""
import csv
import glob
import os
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MIRROR = "/tmp/opencode/e0_mirror"
SIMS_DIR = "/tmp/opencode/ens_sims"
REPORT_DIR = "/tmp/opencode/t5_reports"
STAGE_DIR = "/tmp/opencode/ens_stage"
GCS_BASE = "gs://wynk-ml-workspace/_temp/harshith/als"
GCS_TARGETS = {"w05": "ens_t5_w0.5", "w07": "ens_t5_w0.7",
               "w09": "ens_t5_w0.9", "rrf": "ens_t5_rrf"}

ALSD = 1000                    # ALS depth for the ensemble pool
APD = 50                       # max saved Apriori list length
KN_OVEL = 15                   # serving length
TOP1_GUARD = 0.9999
SANITY_TOL = 5e-4
RECON_ORDER_MIN = 0.999        # Apriori recon: production-order repro gate
RECON_RELERR_MAX = 1e-6        # Apriori recon: score relerr gate
CHUNK_PROD = 20000             # users per ALS product + ensemble chunk
CHUNK_AP = 50000               # users per Apriori recon chunk
VARIANTS = {"w05": 0.5, "w07": 0.7, "w09": 0.9, "rrf": None}

LEDGER = {
    "als":     {"precision_k": 0.0321, "avg_recall": 0.0989, "map": 0.0319, "coverage": 0.0866},
    "apriori": {"precision_k": 0.0359, "avg_recall": 0.1117, "map": 0.0367, "coverage": 0.3413},
}
EXPECTED = {
    "als_raw_users": 2_665_624,
    "ap_raw_users": 2_662_714,
    "ground_users": 2_357_466,
    "eval_users": 2_355_877,
    "rank": 50,
}
SMOKE = int(os.environ.get("ENS_SMOKE_USERS", "0"))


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
    """(offsets, flat_itemIndex, flat_rating) for list<struct<itemIndex,rating>>."""
    c = table[col].combine_chunks()
    if c.null_count:
        raise ValueError(f"{col}: {c.null_count} null list rows")
    return (c.offsets.to_numpy(zero_copy_only=False).astype(np.int64),
            c.values.field("itemIndex").to_numpy(),
            c.values.field("rating").to_numpy())


def membership(tg, t):
    """tg (int array) membership in sorted int array t -> bool. (E0 port)"""
    if t is None:
        return np.zeros(len(tg), dtype=bool)
    pos = np.searchsorted(t, tg)
    ok = pos < t.size
    if ok.any():
        ok &= t[np.minimum(pos, t.size - 1)] == tg
    return ok


def table_row_map(users):
    """user id -> TABLE-ROW index. (E0 port — tables are NOT sorted by userIndex.)"""
    m = np.full(int(users.max()) + 1, -1, dtype=np.int64)
    m[users] = np.arange(len(users), dtype=np.int64)
    return m


def build_inv(items, users):
    """item -> sorted array of user rows, from flat occurrence arrays. (E0 port)"""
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


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  [csv] wrote {path} ({len(rows)} rows)", flush=True)


def main():
    t0 = time.time()
    banner("T5 ENS / J5 — UNION-POOL ENSEMBLE (z-blend w in {0.5,0.7,0.9} + RRF k=60)")
    print(f"mirror = {MIRROR} (byte-exact GCS copies, 2026-12-04; shared read-only)")
    print(f"sims   = {SIMS_DIR} (gs://wynk-ml-workspace/xstream/clickApriori/day=2026-12-01, "
          f"downloaded 2026-12-04; config-verified)", flush=True)
    if SMOKE:
        print(f"SMOKE MODE: {SMOKE} users — logic test only, NO GCS writes, "
              f"sanity ledger asserts skipped", flush=True)

    # ==================================================================
    # STEP 1 — item universe
    # ==================================================================
    banner("STEP 1: ITEM UNIVERSE (item_lookup)")
    itl = read_parquet_dir(f"{MIRROR}/default_checkpoint/item_lookup")
    item_ids = itl["item_id"].to_pylist()
    item_ix = itl["itemIndex"].to_numpy().astype(np.int32)
    n_items = len(item_ix)
    id_to_ix = {iid: int(ix) for iid, ix in zip(item_ids, item_ix)}
    assert len(id_to_ix) == n_items, "item_lookup item_id not unique"
    lookup_ix_sorted = np.sort(item_ix)
    print(f"  item_lookup: {n_items:,} items (itemIndex {item_ix.min()}..{item_ix.max()})",
          flush=True)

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
    gt_row_map = table_row_map(gt_users)
    print(f"  ground_data: {n_gt:,} users", flush=True)

    tr = read_parquet_dir(f"{MIRROR}/default_checkpoint/indexed_train")
    tr_users = tr["userIndex"].to_numpy().astype(np.int32)
    tr_items = tr["itemIndex"].to_numpy().astype(np.int32)
    del tr
    n_tr = len(tr_users)
    print(f"  indexed_train: {n_tr:,} (user,item) rows", flush=True)
    order = np.lexsort((tr_items, tr_users))
    wu = tr_users[order]
    wi = tr_items[order]
    del order, tr_users, tr_items
    wuniq, wstart = np.unique(wu, return_index=True)
    woff = np.append(wstart, len(wu)).astype(np.int64)
    w_hist_all = np.diff(woff).astype(np.int64)
    train_users = wuniq
    max_watched = int(w_hist_all.max())
    print(f"  train users: {len(train_users):,}; watched/user max={max_watched} "
          f"(whale cap), mean={w_hist_all.mean():.2f}", flush=True)
    del wu, wstart

    # ==================================================================
    # STEP 3 — recommendation tables
    # ==================================================================
    banner("STEP 3: RECOMMENDATION TABLES")
    ar = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_raw_recs")
    ar_users = ar["userIndex"].to_numpy().astype(np.int32)
    ar_off, ar_items, ar_rats = struct_items(ar, "recommendations")
    del ar
    assert len(ar_rats) == len(ar_items)
    n_ar = len(ar_users)
    assert n_ar == EXPECTED["als_raw_users"], f"als raw users {n_ar}"
    als_raw_len = int(np.diff(ar_off).max())
    assert als_raw_len == 100 and int(np.diff(ar_off).min()) == 100
    print(f"  als_raw_recs: {n_ar:,} users x {als_raw_len}", flush=True)

    ap = read_parquet_dir(f"{MIRROR}/apriori_checkpoint/apriori_raw_recs")
    ap_users = ap["userIndex"].to_numpy().astype(np.int32)
    ap_off, ap_items, ap_rats = struct_items(ap, "recommendations")
    del ap
    assert len(ap_rats) == len(ap_items)
    n_ap = len(ap_users)
    assert n_ap == EXPECTED["ap_raw_users"], f"apriori raw users {n_ap}"
    ap_raw_len = int(np.diff(ap_off).max())
    assert ap_raw_len == APD
    print(f"  apriori_raw_recs: {n_ap:,} users x <= {ap_raw_len} "
          f"(rating = production total_score, float64)", flush=True)
    ap_rats_all = ap_rats

    an = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_novel")
    an_users = an["userIndex"].to_numpy().astype(np.int32)
    an_off, an_items = list_col(an, "predicted_items")
    del an
    pn = read_parquet_dir(f"{MIRROR}/apriori_checkpoint/apriori_novel_recs")
    pn_users = pn["userIndex"].to_numpy().astype(np.int32)
    pn_off, pn_items = list_col(pn, "predicted_items")
    del pn
    an_min_len = int(np.diff(an_off).min())
    pn_min_len = int(np.diff(pn_off).min())
    print(f"  als_novel: {len(an_users):,} users (min list {an_min_len}); "
          f"apriori_novel_recs: {len(pn_users):,} users (min list {pn_min_len})", flush=True)

    # ==================================================================
    # STEP 4 — user sets + row maps
    # ==================================================================
    banner("STEP 4: USER SETS (ensemble users + eval intersection)")
    u_als = np.unique(ar_users)
    u_ap = np.unique(ap_users)
    u_both = np.intersect1d(u_als, u_ap)
    if SMOKE:
        u_both = u_both[:SMOKE]
    n_both = len(u_both)
    eval_set = np.intersect1d(u_both, u_gt)
    n_users = len(eval_set)
    print(f"  ensemble users (ALS raw ∩ Apriori raw): {n_both:,}"
          f"{' [SMOKE-restricted]' if SMOKE else ''}")
    print(f"  eval set (∩ ground truth): {n_users:,} "
          f"(expected {EXPECTED['eval_users']:,}{' (skipped in smoke)' if SMOKE else ''})")
    if not SMOKE:
        assert n_users == EXPECTED["eval_users"], \
            f"eval set {n_users} != {EXPECTED['eval_users']}"
    assert np.all(np.isin(u_both, train_users)), "ensemble user missing from indexed_train"

    row_ar = table_row_map(ar_users)[u_both]
    row_ap = table_row_map(ap_users)[u_both]
    row_gt_b = gt_row_map[u_both]
    for row, tag in ((row_ar, "als_raw_recs"), (row_ap, "apriori_raw_recs")):
        assert (row >= 0).all(), f"ensemble user missing from {tag}"
    # eval-row position within the sorted u_both array (contiguous chunks below)
    both_pos_of_eval = np.searchsorted(u_both, eval_set)
    assert np.all(u_both[both_pos_of_eval] == eval_set)
    row_ar_e = row_ar[both_pos_of_eval]
    row_gt_e = row_gt_b[both_pos_of_eval]
    assert (row_gt_e >= 0).all(), "eval user missing from ground_data"

    row_tr = np.searchsorted(train_users, u_both)
    assert np.all(train_users[row_tr] == u_both)
    w_hist = w_hist_all[row_tr]
    t_truth = (gt_off[row_gt_e + 1] - gt_off[row_gt_e]).astype(np.int32)
    strat = np.where(w_hist[both_pos_of_eval] < 10, 0,
                     np.where(w_hist[both_pos_of_eval] < 30, 1, 2)).astype(np.int8)
    n_nonempty = int(np.sum(t_truth > 0))
    assert n_nonempty == n_users, f"eval users with empty truth: {n_users - n_nonempty:,}"
    print(f"  strata (eval rows): newbie={int((strat == 0).sum()):,} "
          f"mid={int((strat == 1).sum()):,} whale={int((strat == 2).sum()):,}", flush=True)

    max_item = max(int(item_ix.max()), int(ar_items.max()), int(ap_items.max()),
                   int(gt_flat.max()), int(wi.max()))
    mask_sz = int(max_item) + 1
    print(f"  item index space: 0..{max_item} (size {mask_sz:,})", flush=True)

    # watched (all ensemble users) + truth (eval users) sorted (user,item) pair arrays.
    # KEYING CONVENTION: watched pairs are keyed on GLOBAL ensemble row ids
    # (0..n_both-1, u_both sorted order); truth pairs on eval-row ids (0..n_users-1).
    w_lens = w_hist.astype(np.int64)
    w_starts = woff[row_tr]
    w_total = int(w_lens.sum())
    w_idx = (np.repeat(w_starts, w_lens)
             + (np.arange(w_total, dtype=np.int64)
                - np.repeat(np.concatenate([[0], np.cumsum(w_lens)[:-1]]), w_lens)))
    w_flat = wi[w_idx].astype(np.int32)
    w_users = np.repeat(np.arange(n_both, dtype=np.int32), w_lens)
    assert len(w_flat) == w_total
    del w_idx, w_starts
    gt_starts = gt_off[row_gt_e]
    gt_lens = t_truth.astype(np.int64)
    gt_total = int(gt_lens.sum())
    gt_idx = (np.repeat(gt_starts, gt_lens)
              + (np.arange(gt_total, dtype=np.int64)
                 - np.repeat(np.concatenate([[0], np.cumsum(gt_lens)[:-1]]), gt_lens)))
    gt_flat_ev = gt_flat[gt_idx].astype(np.int32)
    gt_users_ev = np.repeat(np.arange(n_users, dtype=np.int32), gt_lens)
    assert len(gt_flat_ev) == gt_total
    del gt_idx, gt_starts
    # GLOBAL (user,item) pair arrays for vectorized novelty/truth membership
    # (pair = user_row * mask_sz + item; sorted once, reused per chunk).
    # Replaces E0's per-item inverted-index loops: one searchsorted per chunk
    # instead of ~37k per-item searchsorts.
    print(f"  building sorted (user,item) pair arrays "
          f"(watched {w_total:,} pairs, truth {gt_total:,} pairs) ...", flush=True)
    wpair_sorted = np.sort(w_users.astype(np.int64) * mask_sz + w_flat.astype(np.int64))
    del w_flat, w_users
    tpair_sorted = np.sort(gt_users_ev.astype(np.int64) * mask_sz
                           + gt_flat_ev.astype(np.int64))
    del gt_flat_ev, gt_users_ev

    def pair_membership(pairs, sorted_pairs):
        """bool: each (user,item) pair present in sorted_pairs."""
        pos = np.searchsorted(sorted_pairs, pairs)
        ok = pos < len(sorted_pairs)
        if ok.any():
            ok &= sorted_pairs[np.minimum(pos, len(sorted_pairs) - 1)] == pairs
        return ok

    # ==================================================================
    # STEP 5 — SANITY: ledger reproduction (mandatory gate)
    # ==================================================================
    banner("STEP 5: SANITY — ledger baseline reproduction (mandatory, tol 5e-4)")

    def eval_novel(novel_users, novel_off, novel_items, restrict=None):
        """Port of RecommendationEvaluator.evaluate_model (E0 semantics):
        P@15/MAP = MLlib slot semantics over ALL rows (short rows padded with
        misses, denominator fixed at 15); R@15 = deduped-truth-hit/|truth|
        mean over non-empty truth. restrict: optional user array to intersect."""
        s = np.intersect1d(np.intersect1d(np.unique(novel_users), u_gt), train_users)
        if restrict is not None:
            s = np.intersect1d(s, np.unique(restrict))
        M = len(s)
        row_n = table_row_map(novel_users)[s]
        row_g = gt_row_map[s]
        assert (row_n >= 0).all() and (row_g >= 0).all()
        t = (gt_off[row_g + 1] - gt_off[row_g]).astype(np.int32)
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
        t_starts = gt_off[row_g]
        t_lens = t.astype(np.int64)
        tot = int(t_lens.sum())
        t_idx = (np.repeat(t_starts, t_lens)
                 + (np.arange(tot, dtype=np.int64)
                    - np.repeat(np.concatenate([[0], np.cumsum(t_lens)[:-1]]), t_lens)))
        inv_t = build_inv(gt_flat[t_idx].astype(np.int32),
                          np.repeat(np.arange(M, dtype=np.int32), t_lens))
        del t_starts, t_lens, tot, t_idx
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
        H_flat = np.empty(len(perm), dtype=bool)
        H_flat[perm] = hit
        del perm
        H = H_flat.reshape(M, KN_OVEL).astype(np.uint8)
        del H_flat
        # deduped truth hits (array_intersect semantics) per user
        grp = np.repeat(np.arange(len(starts_u), dtype=np.int64), counts_u)
        chg = (grp[1:] != grp[:-1]) | (uu[1:] != uu[:-1])
        pair_pos = np.concatenate([[0], np.nonzero(chg)[0] + 1])
        dedup_hits = np.bincount(uu[pair_pos][hit[pair_pos]], minlength=M)
        del grp, chg, pair_pos
        h15 = H.sum(axis=1).astype(np.float64)
        P = float(h15.mean()) / KN_OVEL
        nz = t > 0
        R = float((dedup_hits[nz].astype(np.float64) / t[nz]).mean()) if nz.any() else 0.0
        Cmat = np.cumsum(H, axis=1).astype(np.float64)
        ranks = np.arange(1, KN_OVEL + 1, dtype=np.float64)[None, :]
        terms = np.where(H > 0, Cmat / ranks, 0.0)
        ap_ = np.zeros(M, dtype=np.float64)
        if nz.any():
            ap_[nz] = terms[nz].sum(axis=1) / t[nz]
        del Cmat, terms
        return {"M": M, "P": P, "R": R, "MAP": float(ap_.mean()),
                "t_nonempty": int(nz.sum())}

    san_als = eval_novel(an_users, an_off, an_items)
    san_ap = eval_novel(pn_users, pn_off, pn_items)
    print(f"  ALS sanity users: {san_als['M']:,} (non-empty truth {san_als['t_nonempty']:,})")
    print(f"  Apriori sanity users: {san_ap['M']:,} "
          f"(non-empty truth {san_ap['t_nonempty']:,})", flush=True)

    cov_als_f = int(np.isin(np.unique(ar_items), lookup_ix_sorted).sum()) / n_items
    cov_ap_f = int(np.isin(np.unique(ap_items), lookup_ix_sorted).sum()) / n_items
    sanity_ok = True
    sanity_rows = []
    for tag, s, covf in (("als", san_als, cov_als_f), ("apriori", san_ap, cov_ap_f)):
        exp = LEDGER[tag]
        for name, val, target in (("P@15", s["P"], exp["precision_k"]),
                                  ("R@15", s["R"], exp["avg_recall"]),
                                  ("MAP", s["MAP"], exp["map"]),
                                  ("cov@raw", covf, exp["coverage"])):
            ok = abs(val - target) <= SANITY_TOL
            verdict = "PASS" if ok else ("SKIP (smoke)" if SMOKE else "MISMATCH")
            print(f"  [{tag}] {name}={val:.4f} (ledger {target:.4f}) -> {verdict}", flush=True)
            if not ok and not SMOKE:
                sanity_ok = False
            sanity_rows.append([tag, name, val, target, verdict])
    if not sanity_ok:
        print("  SANITY FAILED — stopping; NO CSVs, NO GCS writes.", flush=True)
        sys.exit(1)
    if not SMOKE:
        print("  SANITY PASS (both models, tolerance 5e-4)", flush=True)

    # same-set baselines (saved novel tables restricted to the ensemble eval set)
    base_als = eval_novel(an_users, an_off, an_items, restrict=eval_set)
    base_ap = eval_novel(pn_users, pn_off, pn_items, restrict=eval_set)
    print(f"  same-set baselines (ensemble eval set {n_users:,}): "
          f"ALS P/R/MAP = {base_als['P']:.4f}/{base_als['R']:.4f}/{base_als['MAP']:.4f} "
          f"(n={base_als['M']:,}); Apriori = {base_ap['P']:.4f}/{base_ap['R']:.4f}/"
          f"{base_ap['MAP']:.4f} (n={base_ap['M']:,})", flush=True)
    del an_users, an_off, an_items, pn_users, pn_off, pn_items

    # ==================================================================
    # STEP 6 — Apriori score RECONSTRUCTION from sims (integrity check)
    # ==================================================================
    banner("STEP 6: APRIORI SCORE RECONSTRUCTION (day=2026-12-01 sims, top-20, sum-over-watched)")
    sim_files = sorted(glob.glob(os.path.join(SIMS_DIR, "part-*.parquet")))
    assert sim_files, f"no sim parts under {SIMS_DIR}"
    st = read_parquet_dir(SIMS_DIR)
    src_ids = st["item_id"].to_pylist()
    sim_lists = st["similar_items"].to_pylist()
    del st
    n_src = len(src_ids)
    print(f"  sims partition: {len(sim_files):,} files, {n_src:,} source rows "
          f"(expected ~18,241)", flush=True)
    # top-20 slice + both-side item_lookup inner-join (production semantics,
    # AprioriModelPipeline.generate_recommendations steps 2-3)
    src_rows, rec_rows, sim_scores = [], [], []
    n_src_kept = 0
    for sid, sl in zip(src_ids, sim_lists):
        sx = id_to_ix.get(sid)
        if sx is None:
            continue
        n_src_kept += 1
        for e in sl[:20]:
            rx = id_to_ix.get(e["item_id"])
            if rx is None:
                continue
            src_rows.append(sx)
            rec_rows.append(rx)
            sim_scores.append(float(e["score"]))
    del src_ids, sim_lists
    src_arr = np.array(src_rows, dtype=np.int32)
    rec_arr = np.array(rec_rows, dtype=np.int32)
    sc_arr = np.array(sim_scores, dtype=np.float64)
    del src_rows, rec_rows, sim_scores
    n_edges = len(src_arr)
    print(f"  sim edges after top-20 slice + both-side lookup join: {n_edges:,} "
          f"(sources kept {n_src_kept:,}; avg {n_edges / max(n_src_kept, 1):.1f} per source)",
          flush=True)
    src_order = np.argsort(src_arr, kind="stable")
    src_s = src_arr[src_order]
    rec_s = rec_arr[src_order]
    sc_s = sc_arr[src_order]
    del src_arr, rec_arr, sc_arr, src_order
    src_uniq, src_start, src_count = np.unique(src_s, return_index=True, return_counts=True)
    src_map = np.full(mask_sz, -1, dtype=np.int64)
    src_map[src_uniq] = np.arange(len(src_uniq))

    ap_users_sorted = np.sort(ap_users)
    if SMOKE:
        ap_users_sorted = ap_users_sorted[:SMOKE]
    row_ap_s = table_row_map(ap_users)[ap_users_sorted]
    row_tr_ap = np.searchsorted(train_users, ap_users_sorted)
    assert np.all(train_users[row_tr_ap] == ap_users_sorted)
    w_hist_ap = w_hist_all[row_tr_ap]
    w_off_ap = woff[row_tr_ap]

    n_order_match = n_set_match = n_missing_listed = 0
    max_relerr = 0.0
    sum_relerr = 0.0
    n_listed = 0
    total_edges = 0
    recon_chunks = 0
    t0r = time.time()
    for i0 in range(0, len(ap_users_sorted), CHUNK_AP):
        i1 = min(i0 + CHUNK_AP, len(ap_users_sorted))
        C = i1 - i0
        assert C == min(CHUNK_AP, len(ap_users_sorted) - i0), "recon chunk row guard"
        # watched flat for this chunk (chunk-local rows 0..C-1)
        wl = w_hist_ap[i0:i1]
        ws = w_off_ap[i0:i1]
        W = int(wl.sum())
        widx = (np.repeat(ws, wl)
                + (np.arange(W, dtype=np.int64)
                   - np.repeat(np.concatenate([[0], np.cumsum(wl)[:-1]]), wl)))
        wflat = wi[widx].astype(np.int32)
        u_loc = np.repeat(np.arange(C, dtype=np.int32), wl)
        del widx, wl, ws
        # span lookup: for each watched item, its sim edges (<=20)
        sp = src_map[wflat]
        valid = sp >= 0
        n_spans = int(valid.sum())          # watched items that carry sim edges
        g_uniq = g_score = np.empty(0, dtype=np.int64)
        novel_cnt = np.zeros(C, dtype=np.int32)
        if n_spans:
            spv = sp[valid]
            stt = src_start[spv]
            ct = src_count[spv]
            n_edges = int(ct.sum())
            total_edges += n_edges
            assert n_edges <= W * 20, "edge count exceeds 20-per-source bound"
            u_e = np.repeat(u_loc[valid], ct)      # per-edge user (chunk-local)
            stt_rep = np.repeat(stt, ct)           # per-edge span start offset
            off = (np.arange(n_edges, dtype=np.int64)
                   - np.repeat(np.concatenate([[0], np.cumsum(ct)[:-1]]), ct))
            rec_e = rec_s[stt_rep + off]
            sc_e = sc_s[stt_rep + off]
            del spv, stt, ct, off, stt_rep
            # aggregate (user, rec) -> total score (float64, production F.sum)
            key = (u_e.astype(np.int64) * mask_sz) + rec_e.astype(np.int64)
            del u_e
            perm = np.argsort(key, kind="stable")
            key_s = key[perm]
            sc_s2 = sc_e[perm]
            del key, sc_e
            g_uniq, g_start, g_cnt = np.unique(key_s, return_index=True, return_counts=True)
            g_user = (g_uniq // mask_sz).astype(np.int32)
            g_rec = (g_uniq % mask_sz).astype(np.int32)
            g_score = np.add.reduceat(sc_s2, g_start)
            del key_s, sc_s2, g_start, g_cnt
            # per-user rank by (-score, itemIndex) — production array_sort
            # over struct(neg_score, rec_itemIndex, total_score)
            perm2 = np.lexsort((g_rec, -g_score, g_user))
            gu2 = g_user[perm2]
            gr2 = g_rec[perm2]
            del g_user, g_rec, perm2
            _, g_start2, g_cnt2 = np.unique(gu2, return_index=True, return_counts=True)
            rank_in = (np.arange(len(gu2), dtype=np.int64)
                       - np.repeat(g_start2, g_cnt2)) + 1
            # novelty filter: (user,item) membership in watched
            pair = (gu2.astype(np.int64) * mask_sz) + gr2.astype(np.int64)
            wpair = (np.repeat(np.arange(C, dtype=np.int64), w_hist_ap[i0:i1]) * mask_sz
                     + wflat.astype(np.int64))
            del wflat
            wpair_rec = np.sort(wpair)
            wpos = np.searchsorted(wpair_rec, pair)
            # NOTE: build a real bool mask (searchsorted returns int64 positions;
            # in-place `&=` of int64 with bool would store pos&1 and `~` below
            # would be a bitwise NOT, keeping every entry)
            watched_bool = (wpos < len(wpair_rec)) & \
                (wpair_rec[np.minimum(wpos, len(wpair_rec) - 1)] == pair)
            del wpos
            if SMOKE:
                p0 = 0 * mask_sz + 25812
                pos0 = int(np.searchsorted(wpair_rec, np.array([p0], dtype=np.int64))[0])
                if pos0 < len(wpair_rec):
                    hit0 = bool(wpair_rec[pos0] == p0)
                else:
                    hit0 = False
                print(f"  [probe] C={C} W={len(wpair)} wpair_rec len={len(wpair_rec)} "
                      f"pair len={len(pair)} watched_bool sum={int(watched_bool.sum())}",
                      flush=True)
                print(f"  [probe] pair(0,25812)={p0} pos={pos0} hit={hit0}",
                      flush=True)
                print(f"  [probe] wpair[:6]={wpair_rec[:6]} pair[:6]={pair[:6]}",
                      flush=True)
            del wpair, wpair_rec, pair
            # novel candidates per user in ranked order; top-50
            kept_mask = ~watched_bool
            del rank_in, watched_bool
            kept_order = np.nonzero(kept_mask)[0]
            del kept_mask
            ku = gu2[kept_order]
            gr_kept = gr2[kept_order]
            del gu2, gr2
            _, starts_k, counts_k = np.unique(ku, return_index=True, return_counts=True)
            pos_k = (np.arange(len(ku), dtype=np.int64)
                     - np.repeat(starts_k, counts_k)) + 1
            del starts_k, counts_k
            novel_cnt = np.bincount(ku, minlength=C).astype(np.int32)
            topk_mask = pos_k <= APD
            t_items = np.full((C, APD), -1, dtype=np.int32)
            t_items[ku[topk_mask], (pos_k[topk_mask] - 1).astype(np.int32)] = \
                gr_kept[topk_mask].astype(np.int32)
            del ku, gr_kept, pos_k, topk_mask, kept_order
        else:
            t_items = np.full((C, APD), -1, dtype=np.int32)
        del sp, valid, u_loc
        # ---- vectorized comparison vs saved production list
        rows_c = row_ap_s[i0:i1]
        sv_len = ap_off[rows_c + 1] - ap_off[rows_c]
        slen_max = int(sv_len.max()) if C else 0
        saved_mat = np.full((C, slen_max), -1, dtype=np.int32)
        saved_rating_mat = np.zeros((C, slen_max), dtype=np.float64)
        if slen_max:
            for k in range(slen_max):
                have = sv_len > k
                if have.any():
                    saved_mat[have, k] = ap_items[ap_off[rows_c[have]] + k]
                    saved_rating_mat[have, k] = ap_rats_all[ap_off[rows_c[have]] + k]
        t_cmp = t_items[:, :slen_max]
        # production saves slice(novel_candidates, 1, 50): users with >50 novel
        # candidates have a full top-50 saved list — compare the first sv_len
        # positions and require at least sv_len reconstructed candidates
        valid_k = np.arange(slen_max, dtype=np.int64)[None, :] < sv_len[:, None]
        # NOTE: padding columns (k >= sv_len) must count as True; `& valid_k`
        # would make them False and .all(axis=1) would fail every short list
        cmp_ok = (t_cmp == saved_mat) | ~valid_k
        order_match = (novel_cnt >= sv_len) & cmp_ok.all(axis=1)
        n_order_match += int(order_match.sum())
        t_pad = np.where(valid_k, t_cmp, -1)
        set_match = (novel_cnt >= sv_len) & \
            np.all(np.sort(t_pad, axis=1) == np.sort(saved_mat, axis=1), axis=1)
        n_set_match += int(set_match.sum())
        if SMOKE and not order_match.all():
            bad = np.nonzero(~order_match)[0][:3]
            for b in bad:
                n = int(sv_len[b])
                fd = None
                for k in range(min(n, APD)):
                    if t_items[b, k] != saved_mat[b, k]:
                        fd = k
                        break
                print(f"  [diag] user {int(ap_users_sorted[i0 + b])} "
                      f"(row {int(rows_c[b])}): sv_len={n} novel_cnt={int(novel_cnt[b])} "
                      f"first_diff_pos={fd}", flush=True)
                print(f"    saved[:12] : {saved_mat[b, :12]}", flush=True)
                print(f"    recon[:12] : {t_items[b, :12]}", flush=True)
        # ---- score check for saved listed items vs reconstructed totals
        # (exact (user,item) key lookup into the sorted group keys)
        if slen_max:
            flat_u = np.repeat(np.arange(C, dtype=np.int64), slen_max)
            flat_it = saved_mat.astype(np.int64).reshape(-1)
            flat_r = saved_rating_mat.reshape(-1)
            valid_it = flat_it >= 0
            n_valid = int(valid_it.sum())
            if n_valid:
                if len(g_uniq) == 0:
                    n_missing_listed += n_valid
                else:
                    skey = flat_u[valid_it] * mask_sz + flat_it[valid_it]
                    s_saved = flat_r[valid_it]
                    p = np.searchsorted(g_uniq, skey)
                    found = (p < len(g_uniq)) & \
                        (g_uniq[np.minimum(p, len(g_uniq) - 1)] == skey)
                    n_missing_listed += int((~found).sum())
                    if found.any():
                        s_rec = g_score[p[found]]
                        rel = np.abs(s_rec - s_saved[found]) / \
                            np.maximum(1e-30, np.abs(s_saved[found]))
                        n_listed += int(found.sum())
                        sum_relerr += float(rel.sum())
                        if float(rel.max()) > max_relerr:
                            max_relerr = float(rel.max())
        recon_chunks += 1
        if (recon_chunks % 5) == 0:
            print(f"  [recon] users {i1:,}/{len(ap_users_sorted):,} "
                  f"({i1 / len(ap_users_sorted):.1%}) edges so far {total_edges:,} "
                  f"elapsed {(time.time() - t0r) / 60:.1f} min", flush=True)
    print(f"  recon done: {recon_chunks} chunks, {total_edges:,} contribution edges, "
          f"{(time.time() - t0r) / 60:.1f} min", flush=True)
    order_rate = n_order_match / len(ap_users_sorted)
    ap_recon_rows = [
        ["recon_users", len(ap_users_sorted)],
        ["recon_chunks", recon_chunks],
        ["contribution_edges_total", total_edges],
        ["order_match_users", n_order_match],
        ["order_match_rate", order_rate],
        ["set_match_users", n_set_match],
        ["set_match_rate", n_set_match / len(ap_users_sorted)],
        ["listed_items_checked", n_listed],
        ["listed_items_missing_from_recon", n_missing_listed],
        ["score_relerr_mean", sum_relerr / n_listed if n_listed else 0.0],
        ["score_relerr_max", max_relerr],
    ]
    print(f"  PRODUCTION-ORDER REPRODUCTION: {order_rate:.4%} users (top-50 by -score,itemIndex); "
          f"score relerr max={max_relerr:.2e} mean={sum_relerr / max(n_listed, 1):.2e}; "
          f"missing listed items={n_missing_listed}", flush=True)
    if not SMOKE:
        if order_rate < RECON_ORDER_MIN:
            print(f"  RECONSTRUCTION FAILED to reproduce production order "
                  f"({order_rate:.4%} < {RECON_ORDER_MIN:.1%}) — stopping before "
                  f"ensemble numbers.", flush=True)
            sys.exit(1)
        if n_missing_listed > 0:
            print("  RECONSTRUCTION failed: listed items absent from sim sums — stopping.",
                  flush=True)
            sys.exit(1)
        if max_relerr > RECON_RELERR_MAX:
            print(f"  RECONSTRUCTION score mismatch (max relerr {max_relerr:.2e} "
                  f"> {RECON_RELERR_MAX:.0e}) — stopping before ensemble numbers.",
                  flush=True)
            sys.exit(1)
        print(f"  RECON PASS: saved production ratings confirmed as sim-sum scores "
              f"(order {order_rate:.4%}, relerr < {RECON_RELERR_MAX:.0e})", flush=True)

    # ==================================================================
    # STEP 7 — ALS factors + ensemble pass (chunked; product + merge + eval)
    # ==================================================================
    banner(f"STEP 7: ALS PRODUCT (float32, chunk {CHUNK_PROD}) + UNION + 4 VARIANTS + EVAL")
    uf_t = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_model/userFactors")
    uf_ids = uf_t["id"].to_numpy().astype(np.int64)
    uf_col = uf_t["features"].combine_chunks()
    uf_off = uf_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    uf_flat = uf_col.values.to_numpy().astype(np.float32)
    rank = int(np.diff(uf_off)[0])
    assert np.all(np.diff(uf_off) == rank) and rank == EXPECTED["rank"]
    UF = uf_flat.reshape(len(uf_ids), rank)
    del uf_t, uf_col, uf_off, uf_flat
    it_t = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_model/itemFactors")
    it_ids = it_t["id"].to_numpy().astype(np.int64)
    it_col = it_t["features"].combine_chunks()
    it_off = it_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    it_flat = it_col.values.to_numpy().astype(np.float32)
    assert np.all(np.diff(it_off) == rank)
    IT = it_flat.reshape(len(it_ids), rank)
    del it_t, it_col, it_off, it_flat
    assert len(np.unique(it_ids)) == len(it_ids)
    n_factors = len(it_ids)
    assert n_factors >= ALSD, f"itemFactors {n_factors} < {ALSD}"
    it_order = np.argsort(it_ids)
    it_ids_s = it_ids[it_order]
    IT = IT[it_order]
    del it_ids, it_order
    IT_T = IT.T
    del IT
    uf_order = np.argsort(uf_ids)
    UF_s = UF[uf_order]
    uf_ids_s = uf_ids[uf_order]
    del UF, uf_ids, uf_order
    row_uf = np.searchsorted(uf_ids_s, u_both)
    assert np.all(uf_ids_s[row_uf] == u_both), "ensemble user missing from userFactors"

    # rating-dot guard on sampled users (E0 logic) — mirror model/recs consistency
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(n_both, size=min(200, n_both), replace=False))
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
                raise RuntimeError(f"saved rec item {itab} has no factors")
            d32 = float(np.dot(UF_s[row_uf[i]], IT_T[:, jf]))
            n_rd += 1
            n_rm += int(abs(d32 - float(ar_rats[p])) < 1e-5)
    print(f"  rating-dot guard: {n_rm}/{n_rd} saved top-12 ratings == float32 factor dot (<1e-5)",
          flush=True)
    if not SMOKE:
        assert n_rm == n_rd, "saved ALS ratings != saved-model factor dots — stopping."
    del ar_rats

    # global accumulators
    N = n_users
    acc = {}
    for v in VARIANTS:
        acc[v] = {"P": 0.0, "R": 0.0, "MAP": 0.0,
                  "str": [{"P": 0.0, "R": 0.0, "MAP": 0.0, "n": 0} for _ in range(3)]}
    union_sizes = np.zeros(N, dtype=np.int64)      # union pool size per eval row
    union_hits = np.zeros(N, dtype=np.int64)       # |truth ∩ union pool| per eval row
    n_top1_cmp = n_top1_match = 0
    t100_set_match = 0
    n_rows_neq15 = 0
    n_amnesia_fail = 0
    n_dup_slots = 0
    t15_items = {v: np.full((n_both, KN_OVEL), -1, dtype=np.int32) for v in VARIANTS}
    t15_scores = {v: np.full((n_both, KN_OVEL), 0.0, dtype=np.float64) for v in VARIANTS}
    ar_first_all = ar_items[ar_off[row_ar]]

    t0e = time.time()
    chunk_no = 0
    for i0 in range(0, n_both, CHUNK_PROD):
        i1 = min(i0 + CHUNK_PROD, n_both)
        C = i1 - i0
        assert C == min(CHUNK_PROD, n_both - i0), "product chunk row guard"
        rows_c = row_ar[i0:i1]
        # ---- ALS product -> top-1000 (items + scores, ordered (-score,itemIndex))
        S = UF_s[row_uf[i0:i1]] @ IT_T                       # (C, n_factors) f32
        assert S.shape == (C, n_factors)
        part = np.argpartition(S, -ALSD, axis=1)[:, -ALSD:]
        sc = np.take_along_axis(S, part, axis=1)
        del S
        ord_ = np.lexsort((part, -sc))
        a_items = it_ids_s[np.take_along_axis(part, ord_, axis=1)].astype(np.int32)
        a_scores = np.take_along_axis(sc, ord_, axis=1)
        del part, sc, ord_
        # guards vs saved raw (ALS raw table)
        ok1 = a_items[:, 0] == ar_first_all[i0:i1]
        n_top1_cmp += int(ok1.shape[0])
        n_top1_match += int(ok1.sum())
        ar_top100_c = np.empty((C, 100), dtype=np.int32)
        for k in range(100):
            ar_top100_c[:, k] = ar_items[ar_off[rows_c] + k]
        same100 = (np.sort(a_items[:, :100], axis=1) == np.sort(ar_top100_c, axis=1)).all(axis=1)
        t100_set_match += int(same100.sum())
        del ar_top100_c
        # ---- Apriori saved list + saved production scores (ratings)
        rows_ap_c = row_ap[i0:i1]
        p_lens = ap_off[rows_ap_c + 1] - ap_off[rows_ap_c]
        p_items = np.full((C, APD), -1, dtype=np.int32)
        p_scores = np.full((C, APD), 0.0, dtype=np.float64)
        for k in range(APD):
            have = p_lens > k
            if have.any():
                p_items[have, k] = ap_items[ap_off[rows_ap_c[have]] + k]
                p_scores[have, k] = ap_rats_all[ap_off[rows_ap_c[have]] + k]
        # ---- z-scores within each model's own list (den guarded: std==0 -> z=0)
        af = a_scores.astype(np.float64)
        m_a = af.mean(axis=1)
        s_a = af.std(axis=1)
        den_a = np.where(s_a > 0, s_a, 1.0)
        z_a = np.where(s_a[:, None] > 0, (af - m_a[:, None]) / den_a[:, None], 0.0)
        del af
        pv = p_items >= 0
        psv = p_scores * pv
        p_n = pv.sum(axis=1).astype(np.float64)
        m_p = psv.sum(axis=1) / np.where(p_n > 0, p_n, 1.0)
        va = (psv ** 2).sum(axis=1) / np.where(p_n > 0, p_n, 1.0) - m_p ** 2
        # std (NOT variance) — the sqrt was missing (full-run incident
        # 2026-12-06: z_p came out as (x-m)/var, inflated ~1/std, and the
        # w-blend top-15 was dominated by wrong-scale Apriori values).
        s_p = np.where(p_n > 1, np.sqrt(np.clip(va, 0.0, None)), 0.0)
        den_p = np.where(s_p > 0, s_p, 1.0)
        z_p = np.where(pv & (s_p[:, None] > 0), (p_scores - m_p[:, None]) / den_p[:, None], 0.0)
        del psv, m_p, va, s_p, den_a, den_p
        # ---- eval-row ids for this chunk (needed for union truth hits + eval)
        ev_in = (i0 <= both_pos_of_eval) & (both_pos_of_eval < i1)
        evp = np.nonzero(ev_in)[0]          # eval-row ids (0..n_users-1), in order
        ev_rows_e = both_pos_of_eval[ev_in]  # their ensemble-row positions
        # ---- union slot merge: C x (ALSD + APD) slots, dedup by item per user
        # ROW-MAJOR layout: slot position u*L+j belongs to user u (j < ALSD =
        # its ALS rank j+1 slot, j >= ALSD = its Apriori rank j-ALSD+1 slot).
        # Every slot array below must follow this layout (row_f and the
        # per-user-template tile of src_f already do).
        L = ALSD + APD
        item_f = np.concatenate([a_items, p_items], axis=1).reshape(-1)
        src_f = np.tile(np.concatenate([np.zeros(ALSD, dtype=np.uint8),
                                        np.ones(APD, dtype=np.uint8)]), C)
        z_a_f = np.zeros((C, L), dtype=np.float64)
        z_a_f[:, :ALSD] = z_a
        z_a_f = z_a_f.reshape(-1)
        z_p_f = np.zeros((C, L), dtype=np.float64)
        z_p_f[:, ALSD:] = z_p.astype(np.float64)
        z_p_f = z_p_f.reshape(-1)
        r_a_f = np.zeros((C, L), dtype=np.int32)
        r_a_f[:, :ALSD] = np.tile(np.arange(1, ALSD + 1, dtype=np.int32), (C, 1))
        r_a_f = r_a_f.reshape(-1)
        r_p_f = np.zeros((C, L), dtype=np.int32)
        r_p_f[:, ALSD:] = np.tile(np.arange(1, APD + 1, dtype=np.int32), (C, 1))
        r_p_f = r_p_f.reshape(-1)
        row_f = np.repeat(np.arange(i0, i1, dtype=np.int64), L)
        assert item_f.size == L * C == z_a_f.size == row_f.size, "slot layout guard"
        del a_scores, p_scores, z_a, z_p   # a_items/p_items kept alive for the
                                           # slot-group consistency guard below
        perm = np.lexsort((src_f, item_f, row_f))
        del src_f
        item_s = item_f[perm]
        row_s = perm // L + i0                 # global ensemble row per sorted slot
        del item_f, row_f
        chg = np.concatenate([[True], (item_s[1:] != item_s[:-1]) |
                               (row_s[1:] != row_s[:-1])])
        gstart = np.nonzero(chg)[0]
        del chg
        item_g = item_s[gstart]
        row_g = row_s[gstart]
        n_g = len(item_g)
        # NOTE: the per-slot arrays must be brought into the SAME sorted slot
        # space that gstart/item_s/row_s live in (gstart = group starts within
        # the PERMUTED array). reduceat on the unpermuted row-major arrays
        # silently sums the WRONG slots — each group then carries another
        # slot's z/rank and the top-15 is near-random (full-run incident
        # 2026-12-06: variant R@15 ~10x below the independent pure-Python
        # re-derivation of the same convention while every gate passed).
        z_als_g = np.add.reduceat(z_a_f[perm], gstart)
        z_ap_g = np.add.reduceat(z_p_f[perm], gstart)
        r_als_g = np.add.reduceat(r_a_f[perm], gstart).astype(np.int32)
        r_ap_g = np.add.reduceat(r_p_f[perm], gstart).astype(np.int32)
        del z_a_f, z_p_f, r_a_f, r_p_f, gstart, item_s, row_s, perm
        # z-range guard: a group carries at most ONE slot per model, so its
        # aggregate IS that slot's z. Max |z| (ddof=0) = sqrt(n-1):
        # sqrt(999)=31.6 for ALS, sqrt(49)=7.0 for Apriori. A violation means
        # a wrong-scale z (missing sqrt) or a misaligned group aggregate.
        if n_g:
            assert float(np.abs(z_als_g).max()) <= ALSD ** 0.5 + 1.0, \
                "z_als_g out of z-score range (scale/align corruption)"
            assert float(np.abs(z_ap_g).max()) <= APD ** 0.5 + 1.0, \
                "z_ap_g out of z-score range (scale/align corruption)"
        has_als = r_als_g > 0
        has_ap = r_ap_g > 0
        # novelty filter — vectorized (user,item) pair membership;
        # padded (-1) slot groups are dropped (they carry no real item)
        keep = item_g >= 0
        if keep.any():
            pair_g = row_g[keep].astype(np.int64) * mask_sz + item_g[keep].astype(np.int64)
            keep[keep] &= ~pair_membership(pair_g, wpair_sorted)
            del pair_g
        n_keep = int(keep.sum())
        # ---- slot-group consistency guard (targeted, per chunk): a sampled
        # kept group's item must equal the user's item at its ALS/Ap rank.
        # Catches any group-aggregate/list misalignment (the reduceat-perm
        # bug class) instead of trusting it silently.
        if n_keep:
            gchk = np.random.default_rng(1000 + chunk_no).choice(
                np.nonzero(keep)[0], size=min(32, n_keep), replace=False)
            for gx in gchk:
                uu = int(row_g[gx]) - i0
                ra = int(r_als_g[gx])
                if ra:
                    assert int(item_g[gx]) == int(a_items[uu, ra - 1]), \
                        f"slot-group ALS item/rank misaligned (row {int(row_g[gx])})"
                rp_ = int(r_ap_g[gx])
                if rp_:
                    assert int(item_g[gx]) == int(p_items[uu, rp_ - 1]), \
                        f"slot-group Ap item/rank misaligned (row {int(row_g[gx])})"
            del gchk
        # rows with <15 novel pool items (counted once per chunk, pool shared)
        if n_keep:
            pool_per_user = np.bincount(row_g[keep] - i0, minlength=C)
            n_rows_neq15 += int((pool_per_user < KN_OVEL).sum())
            del pool_per_user
        # ---- union pool size + truth hits (record-only extended KPIs)
        if n_keep:
            kc = keep.nonzero()[0]
            row_k = row_g[kc]
            item_k = item_g[kc]
            pool_c = np.bincount(row_k, minlength=n_both)
            union_sizes[evp] = pool_c[ev_rows_e]
            del pool_c
            # truth hits: map kept-group ensemble rows -> eval-row ids, then
            # vectorized (eval-row,item) pair membership
            ep = np.searchsorted(both_pos_of_eval, row_k)
            in_eval = (ep < n_users) & (both_pos_of_eval[np.minimum(ep, n_users - 1)] == row_k)
            ep_e = ep[in_eval]
            pair_k = ep_e.astype(np.int64) * mask_sz + item_k[in_eval].astype(np.int64)
            uh_e = pair_membership(pair_k, tpair_sorted)
            union_hits[evp] = np.bincount(ep_e[uh_e], minlength=n_users)[evp]
            del ep, in_eval, ep_e, pair_k, uh_e, row_k, item_k, kc
        # ---- variant final scores + top-15
        for v in VARIANTS:
            if VARIANTS[v] is None:
                fin = np.where(has_als, 1.0 / (60 + r_als_g), 0.0) + \
                    np.where(has_ap, 1.0 / (60 + r_ap_g), 0.0)
            else:
                w = VARIANTS[v]
                fin = w * np.where(has_als, z_als_g, 0.0) + \
                    (1 - w) * np.where(has_ap, z_ap_g, 0.0)
            order = np.lexsort((item_g[keep], -fin[keep], row_g[keep]))
            fg = fin[keep][order]
            itg = item_g[keep][order]
            rg = row_g[keep][order]
            _, gs, gc = np.unique(rg, return_index=True, return_counts=True)
            pos = np.arange(len(rg), dtype=np.int64) - np.repeat(gs, gc)
            top15 = pos < KN_OVEL
            top_items = itg[top15]
            top_users = rg[top15]
            top_pos = pos[top15].astype(np.int32)
            if len(top_items):
                dupchk = np.lexsort((top_pos, top_items, top_users))
                dup_items = top_items[dupchk]
                dup_users = top_users[dupchk]
                n_dup_slots += int(((dup_items[1:] == dup_items[:-1])
                                   & (dup_users[1:] == dup_users[:-1])).sum())
            t15_items[v][top_users, top_pos] = top_items.astype(np.int32)
            t15_scores[v][top_users, top_pos] = fg[top15]
            del fin, order, fg, itg, rg, gs, gc, pos, top15
        del item_g, row_g, keep, has_als, has_ap, r_als_g, r_ap_g, z_als_g, z_ap_g
        # ---- amnesia QA (all users in chunk) — vectorized pair membership
        u_rep = np.repeat(np.arange(i0, i1, dtype=np.int64), KN_OVEL)
        am_tot = 0
        for v in VARIANTS:
            flat15 = t15_items[v][i0:i1].reshape(-1)
            pair_am = np.where(flat15 >= 0,
                               u_rep * mask_sz + flat15.astype(np.int64), -1)
            am_tot += int(pair_membership(pair_am, wpair_sorted).sum())
        del u_rep
        n_amnesia_fail += am_tot
        # ---- eval metrics for eval rows in this chunk (evp = eval-row ids)
        if len(evp):
            t_c = t_truth[evp]
            st_c = strat[evp]
            for v in VARIANTS:
                flat15 = t15_items[v][ev_rows_e].reshape(-1)
                pair15 = np.where(flat15 >= 0,
                                  np.repeat(evp.astype(np.int64), KN_OVEL) * mask_sz
                                  + flat15.astype(np.int64), -1)
                Hm = pair_membership(pair15, tpair_sorted) \
                    .reshape(len(evp), KN_OVEL).astype(np.uint8)
                h15 = Hm.sum(axis=1).astype(np.float64)
                a = acc[v]
                a["P"] += float(h15.sum())
                a["R"] += float((h15 / t_c).sum())
                Cmat = np.cumsum(Hm, axis=1).astype(np.float64)
                ap_ = np.where(t_c > 0,
                               (np.where(Hm > 0,
                                         Cmat / np.arange(1, KN_OVEL + 1, dtype=np.float64)[None, :],
                                         0.0).sum(axis=1) / t_c), 0.0)
                a["MAP"] += float(ap_.sum())
                for s_ in range(3):
                    ms = st_c == s_
                    a["str"][s_]["n"] += int(ms.sum())
                    a["str"][s_]["P"] += float(h15[ms].sum())
                    a["str"][s_]["R"] += float((h15[ms] / t_c[ms]).sum())
                    a["str"][s_]["MAP"] += float(ap_[ms].sum())
        chunk_no += 1
        if chunk_no % 10 == 0:
            print(f"  [ens] users {i1:,}/{n_both:,} ({i1 / n_both:.1%}) "
                  f"elapsed {(time.time() - t0e) / 60:.1f} min", flush=True)
    top1_rate = n_top1_match / n_top1_cmp if n_top1_cmp else 0.0
    print(f"  top-1 vs saved raw: {n_top1_match:,}/{n_top1_cmp:,} = {top1_rate:.4%} "
          f"(guard >= {TOP1_GUARD:.2%}); top-100 set match {t100_set_match:,}/{n_both:,} "
          f"= {t100_set_match / n_both:.4%} (reference)", flush=True)
    if not SMOKE and top1_rate < TOP1_GUARD:
        print(f"  TOP-1 GUARD FAILED ({top1_rate:.4%}) — stopping, no GCS writes.", flush=True)
        sys.exit(1)
    del UF_s, IT_T, ar_first_all

    nz = t_truth > 0
    union_reach = float((union_hits[nz].astype(np.float64) / t_truth[nz]).mean()) if nz.any() else 0.0
    union_pool_p50 = float(np.percentile(union_sizes, 50))
    union_pool_mean = float(union_sizes.mean())
    print(f"  union pool: reach (truth-hit) = {union_reach:.4f}; size p50={union_pool_p50:.0f} "
          f"mean={union_pool_mean:.1f}", flush=True)

    # ==================================================================
    # STEP 8 — coverage, final metrics table, CSVs
    # ==================================================================
    banner("STEP 8: COVERAGE + METRIC TABLE + CSVs")
    cov = {}
    for v in VARIANTS:
        uq = np.unique(t15_items[v].reshape(-1))
        cov[v] = int(np.isin(uq, lookup_ix_sorted).sum()) / n_items

    rows_var = []
    rows_strata = []
    STRAT_NAMES = ["newbie(<10)", "mid(10-29)", "whale(>=30)"]
    for v in VARIANTS:
        a = acc[v]
        # P@15 = slot hits / 15 / rows (same convention as eval_novel)
        P = a["P"] / (N * KN_OVEL)
        R = a["R"] / N
        M = a["MAP"] / N
        lift = R / union_reach if union_reach > 0 else 0.0
        rows_var.append([
            f"ens_{v}", P, R, M, cov[v], union_reach, lift,
            P - base_als["P"], R - base_als["R"], M - base_als["MAP"],
            P - base_ap["P"], R - base_ap["R"], M - base_ap["MAP"],
            P - LEDGER["als"]["precision_k"], R - LEDGER["als"]["avg_recall"],
            M - LEDGER["als"]["map"],
            P - LEDGER["apriori"]["precision_k"], R - LEDGER["apriori"]["avg_recall"],
            M - LEDGER["apriori"]["map"],
        ])
        for s_ in range(3):
            sa = a["str"][s_]
            rows_strata.append([f"ens_{v}", STRAT_NAMES[s_], sa["n"],
                                sa["P"] / (sa["n"] * KN_OVEL) if sa["n"] else 0.0,
                                sa["R"] / sa["n"] if sa["n"] else 0.0,
                                sa["MAP"] / sa["n"] if sa["n"] else 0.0])
    rows_var.append(["als_novel_same_set", base_als["P"], base_als["R"], base_als["MAP"],
                     cov_als_f, "", "", "", "", "", "", "", "", "", "", "", "", "", ""])
    rows_var.append(["apriori_novel_same_set", base_ap["P"], base_ap["R"], base_ap["MAP"],
                     cov_ap_f, "", "", "", "", "", "", "", "", "", "", "", "", "", ""])
    rows_var.append(["als_novel_prod_ledger", LEDGER["als"]["precision_k"],
                     LEDGER["als"]["avg_recall"], LEDGER["als"]["map"], LEDGER["als"]["coverage"],
                     "", "", "", "", "", "", "", "", "", "", "", "", "", ""])
    rows_var.append(["apriori_novel_prod_ledger", LEDGER["apriori"]["precision_k"],
                     LEDGER["apriori"]["avg_recall"], LEDGER["apriori"]["map"],
                     LEDGER["apriori"]["coverage"], "", "", "", "", "", "", "", "", "", "", "", "", ""])

    write_csv(f"{REPORT_DIR}/ens_variants.csv",
              ["variant", "P15", "R15", "MAP", "cov_novel", "union_reach", "in_pool_lift",
               "dP_als_same", "dR_als_same", "dMAP_als_same",
               "dP_ap_same", "dR_ap_same", "dMAP_ap_same",
               "dP_als_prod", "dR_als_prod", "dMAP_als_prod",
               "dP_ap_prod", "dR_ap_prod", "dMAP_ap_prod"], rows_var)
    write_csv(f"{REPORT_DIR}/ens_strata.csv",
              ["variant", "stratum", "n", "P15", "R15", "MAP"], rows_strata)
    write_csv(f"{REPORT_DIR}/ens_apriori_recon.csv", ["metric", "value"], ap_recon_rows)
    write_csv(f"{REPORT_DIR}/ens_guards.csv",
              ["check", "value"],
              [["mirror", "e0_mirror (md5-verified 2026-12-04)"],
               ["sims_partition", "gs://wynk-ml-workspace/xstream/clickApriori/day=2026-12-01"],
               ["als_raw_users", n_ar], ["apriori_raw_users", n_ap],
               ["ground_users", n_gt], ["ensemble_users", n_both],
               ["eval_users", n_users],
               ["sanity_als", f"{san_als['P']:.4f}/{san_als['R']:.4f}/{san_als['MAP']:.4f}"],
               ["sanity_apriori", f"{san_ap['P']:.4f}/{san_ap['R']:.4f}/{san_ap['MAP']:.4f}"],
               ["same_set_als", f"{base_als['P']:.4f}/{base_als['R']:.4f}/{base_als['MAP']:.4f}"],
               ["same_set_apriori", f"{base_ap['P']:.4f}/{base_ap['R']:.4f}/{base_ap['MAP']:.4f}"],
               ["top1_match_rate", top1_rate],
               ["top100_set_match_rate", t100_set_match / n_both],
               ["rows_neq_15", n_rows_neq15], ["amnesia_fail", n_amnesia_fail],
               ["dup_slots_in_top15", n_dup_slots],
               ["recon_order_match_rate", order_rate],
               ["recon_score_relerr_max", max_relerr],
               ["chunk_count_product", chunk_no],
               ["chunk_count_recon", recon_chunks]])

    # ==================================================================
    # STEP 9 — GCS staging + upload
    # ==================================================================
    banner("STEP 9: GCS STAGING + UPLOAD (ens_t5_*/ only)")
    if SMOKE:
        print("  SMOKE MODE — GCS upload SKIPPED", flush=True)
    else:
        os.makedirs(STAGE_DIR, exist_ok=True)
        for v, gdir in GCS_TARGETS.items():
            local = os.path.join(STAGE_DIR, v)
            os.makedirs(local, exist_ok=True)
            t_items = t15_items[v].astype(np.int32)
            t_sc = t15_scores[v].astype(np.float64)
            sch = pa.schema([
                ("userIndex", pa.int32()),
                ("predicted_items", pa.list_(pa.int32())),
                ("genre_scores", pa.list_(pa.float64())),
            ])
            n_parts = 4
            for pidx in range(n_parts):
                a = pidx * (n_both // n_parts)
                b = n_both if pidx == n_parts - 1 else (pidx + 1) * (n_both // n_parts)
                sub_u = u_both[a:b].astype(np.int32)
                sub_i = t_items[a:b].reshape(-1)
                sub_s = t_sc[a:b].reshape(-1)
                offs = pa.array(np.arange(0, (b - a) * KN_OVEL + 1, KN_OVEL, dtype=np.int32))
                # pa.ListArray.from_arrays(offsets, values) — ListType has no
                # from_arrays in pyarrow 23 (full-run crash 2026-12-06 STEP 9).
                tbl = pa.Table.from_arrays(
                    [pa.array(sub_u),
                     pa.ListArray.from_arrays(offs, pa.array(sub_i)),
                     pa.ListArray.from_arrays(offs, pa.array(sub_s))],
                    schema=sch)
                pq.write_table(tbl, os.path.join(local, f"part-{pidx:05d}.parquet"))
            print(f"  staged {local} ({b - a:,}..{n_both:,} rows total {n_both:,})", flush=True)
        for v, gdir in GCS_TARGETS.items():
            # EXPLICIT per-file, NON-recursive copy. Two gsutil syntax bugs
            # burned two full attempts here (2026-12-06/-07):
            #   "-m cp"    -> refuses a directory source ("Did you mean to
            #                 do cp -r?"                      attempt-2)
            #   "-m -r cp" -> 'option -r not recognized' (global flags go
            #                 before the command; -r is a cp option)
            #   "-m cp -r dir/" -> 'option' fine, but recursive dir copy
            #                 MIRRORS THE SOURCE BASENAME: objects landed
            #                 at ens_t5_w0.5/w05/part-*.parquet instead of
            #                 ens_t5_w0.5/part-*.parquet; in-run verify
            #                 correctly failed (0 top-level objects)
            #                 (attempt-4).
            # Non-recursive multi-file cp places each file directly under
            # the destination prefix (validated by the dry-run convention:
            # nonexistent local source fails at source resolution, no GCS
            # access).
            files = sorted(glob.glob(os.path.join(STAGE_DIR, v, "part-*.parquet")))
            assert len(files) == 4, f"staging incomplete for {v}: {len(files)} files"
            cmd = ["gsutil", "-m", "cp"] + files + [f"{GCS_BASE}/{gdir}/"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  GCS UPLOAD FAILED for {gdir}: {r.stderr[:500]}", flush=True)
                sys.exit(1)
            print(f"  uploaded {GCS_BASE}/{gdir}/ (4 files)", flush=True)
        import base64
        import hashlib
        for v, gdir in GCS_TARGETS.items():
            r = subprocess.run(["gsutil", "ls", "-L", f"{GCS_BASE}/{gdir}/"],
                               capture_output=True, text=True)
            lines = r.stdout.splitlines()
            obj_idx = [i for i, l in enumerate(lines) if l.startswith("gs://")]
            assert len(obj_idx) == 4, \
                f"GCS verify failed for {gdir}: {len(obj_idx)} objects"
            local = os.path.join(STAGE_DIR, v)
            seen = set()
            for k, oi in enumerate(obj_idx):
                # ls -L object header lines END WITH a trailing ':' after the
                # URI (verified 2026-12-07; bug #5d — attempt-5 verify crashed
                # with FileNotFoundError on 'part-00000.parquet:').
                fname = lines[oi].split("/")[-1].strip().rstrip(":")
                seen.add(fname)
                end = obj_idx[k + 1] if k + 1 < len(obj_idx) else len(lines)
                md5_b64 = None
                for l in lines[oi + 1:end]:
                    if "Hash (md5):" in l:
                        md5_b64 = l.split("Hash (md5):")[-1].strip()
                assert md5_b64 is not None, f"no md5 in gsutil output for {gdir}/{fname}"
                with open(os.path.join(local, fname), "rb") as f:
                    lmd5 = base64.b64encode(hashlib.md5(f.read()).digest()).decode()
                assert md5_b64 == lmd5, f"MD5 mismatch {gdir}/{fname}: {md5_b64} != {lmd5}"
            assert seen == {f"part-{i:05d}.parquet" for i in range(4)}, \
                f"unexpected GCS object set for {gdir}: {sorted(seen)}"
        print("  GCS VERIFY PASS (4 objects/prefix, GCS md5 == local md5)", flush=True)

    # ==================================================================
    # STEP 10 — journal summary
    # ==================================================================
    banner("JOURNAL SUMMARY — T5 ENS / J5 union-pool ensemble")
    print(f"Ensemble users: {n_both:,} | eval set: {n_users:,}")
    print(f"Sanity (ledger, tol 5e-4): ALS {san_als['P']:.4f}/{san_als['R']:.4f}/"
          f"{san_als['MAP']:.4f} | Apriori {san_ap['P']:.4f}/{san_ap['R']:.4f}/"
          f"{san_ap['MAP']:.4f}")
    print(f"Top-1 regen match: {top1_rate:.4%} (top-100 set {t100_set_match / n_both:.4%})")
    print(f"Apriori recon: order match {order_rate:.4%}, score relerr max {max_relerr:.2e}")
    print("-" * 80)
    print(f"{'variant':<24} {'P@15':>8} {'R@15':>8} {'MAP':>8} {'cov':>7} {'lift':>7} "
          f"{'dP_ap':>8} {'dR_ap':>8} {'dM_ap':>8}")
    for r in rows_var:
        if str(r[0]).startswith("ens_"):
            print(f"{r[0]:<24} {r[1]:8.4f} {r[2]:8.4f} {r[3]:8.4f} {r[4]:7.4f} {r[6]:7.4f} "
                  f"{r[16]:+8.4f} {r[17]:+8.4f} {r[18]:+8.4f}")
    print(f"  (dP_ap etc = delta vs Apriori PRODUCTION ledger 0.0359/0.1117/0.0367)")
    print(f"  same-set baselines: ALS {base_als['P']:.4f}/{base_als['R']:.4f}/"
          f"{base_als['MAP']:.4f} | Apriori {base_ap['P']:.4f}/{base_ap['R']:.4f}/"
          f"{base_ap['MAP']:.4f}")
    print("-" * 80)
    print("STRATA (P@15 / R@15 / MAP):")
    for r in rows_strata:
        print(f"  {r[0]:<12} {r[1]:<12} n={r[2]:>9,}  P={r[3]:.4f} R={r[4]:.4f} MAP={r[5]:.4f}")
    print("-" * 80)
    print(f"Formatting QA: rows!=15 = {n_rows_neq15}; amnesia fail = {n_amnesia_fail}; "
          f"dup slots in top-15 = {n_dup_slots}")
    print(f"Union pool reach (truth-hit): {union_reach:.4f} (size p50={union_pool_p50:.0f}, "
          f"mean={union_pool_mean:.1f})")
    print(f"Total wall time: {(time.time() - t0) / 60:.1f} min")
    print("RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
