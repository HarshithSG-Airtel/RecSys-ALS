#!/usr/bin/env python3
"""
T5 E1 / J2 — k_raw SWEEP {300, 500, 1000} ON THE EXISTING ALS MODEL
===================================================================

Question: what do deeper raw pools (k_raw in {300,500,1000}) do to
P@15 / R@15 / MAP@15 / coverage vs the production k_raw=100 baseline
(ledger 0.0321 / 0.0989 / 0.0319) and the Apriori bar (0.0359 / 0.1117 /
0.0367)?  Model is NOT retrained: the saved ALS factors (rank 50) are
scored over the full item space, top-1000 per user; k_raw=300/500 are
prefix slices.  k_raw=100 sanity port uses the SAVED als_raw_recs
(byte-exact float ratings) — no factor product needed.

SPARK-JOIN-FREE by design (standing guard rule #1): everything runs
driver-side with pyarrow + numpy from the byte-exact GCS mirror
(/tmp/opencode/e0_mirror, md5-verified 2026-12-04) plus the 2026-12-01
catalog partition (/tmp/opencode/e1_catalog/2026-12-01, downloaded
2026-12-04 from gs://wynk-ml-workspace/projects/xstream_nlu/catalog-db/
2026-12-01 — the partition of the 12-01 data build per
utils/dataPipeline.prepare_features_and_metadata: db_path + base_date_str,
confirmed in utils/config.py).

DEFINITIONS — faithful driver-side port of
utils/ALSModelPipeline._generate_novel_recommendations (lines 23-97):
  1. watched set per user: collect_set(itemIndex) over indexed_train
     (BUG #2 fix: straight from indexed_train, NOT via metadata join).
  2. hist_genres per user: collect_set(trim(genre)) over
     indexed_train inner item_lookup inner metadata_df,
     explode_outer(Genres).  (collect_set drops nulls; "" survives.)
  3. novelty filter: raw recs item NOT in the user's watched set
     (array_contains semantics, set-based).
  4. popularity penalty: popularity_idx = item_popularity inner
     item_lookup (item_id); LEFT join on itemIndex; fillna
     user_count=1.0; base_score = als_rating / log10(user_count + 10.0)
     (float64 arithmetic, as Spark double).
  5. genre boost: item_genres_df = item_lookup inner metadata_df
     (item_id) select (itemIndex, Genres) — NOT grouped, one row per
     distinct metadata row.  LEFT join on itemIndex; coalesce Genres to
     []; overlap = size(array_intersect(item_genres, hist_genres));
     final_score = base_score * (1 + 0.15 * overlap).
     *** DUPLICATE-SLOT FAN-OUT (verified mechanism for the 12-01
     catalog): metadata_df = clean_meta(tv) union clean_meta(movie)
     .distinct() — distinct keys on the 4-tuple (item_id, title,
     original_language, Genres-array order-sensitive), NOT item_id.
     155 item_ids therefore carry 2-5 distinct rows each, so
     item_genres_df has d_i rows for those items; the left join
     multiplies each candidate row by d_i; the window row_number treats
     the duplicates as separate slots, so one item can occupy up to d_i
     of the 15 slots.  The port PRESERVES this exactly: per (user, item)
     there are d_i slots (1 if d_i=0), slot s score =
     base * (1 + 0.15 * |genres_s ∩ hist|).
  6. window partitionBy(userIndex) orderBy(final_score desc),
     row_number <= 15; groupBy user: collect_list(itemIndex) and
     collect_list(round(final_score, 4)).
     TIE ORDER: Spark row_number among equal final_score is
     non-deterministic.  The port uses a deterministic tie-break:
     items by (final_score desc, itemIndex asc); slots by
     (final_score desc, itemIndex asc, meta-row id asc).  Only exact
     float64 ties can differ from a Spark regen — intrinsic, documented.
  7. Top-15 selection is exact: the 15th-best slot score is >= the 15th
     per-item max final score, so the top-15 slots are contained in the
     slots of the items with final-max in the top-15 item order (ties at
     the boundary handled by exact boundary expansion, guarded).

EVALUATION — port of utils/RecommendationEvaluator.evaluate_model
(lines 14-94), identical semantics to the E0-verified port:
  eval set = table users ∩ ground users ∩ apriori_raw users — the
  TRUE intersection (2,355,877), exactly the set the E0 ledger numbers
  0.0321/0.0989/0.0319 were computed on (scripts/t5_e0_local.py:
  intersect1d(intersect1d(u_als, u_ap), u_gt)).  NOTE: ground ⊆ train,
  so a ∩ gt ∩ train definition would add 1,589 non-Apriori users and
  would NOT reproduce the ledger.  Rows with empty truth, if any,
  kept for P@15/MAP contributing 0, dropped for R@15 via the t>0 mask.  MLlib binary-relevance semantics (pyspark
  RankingMetrics, E0-verified):
    P@15 = mean over ALL rows of (slot hits in first 15 slots / 15)
    MAP  = mean over ALL rows of AP_row =
           sum_{hit slots, rank order}(cum_hits/rank) / |truth|
    R@15 = mean over rows with t>0 of
           size(array_intersect(predicted_items, actual_items)) / |truth|
           — array_intersect DEDUPLICATES repeated slots (the saved
           als_novel contains duplicate slots; slot-based R would read
           0.1009 vs the ledger's dedup 0.0989).
  coverage@k_raw = unique items in the raw pool / item_lookup (37,160)
  coverage@novel = unique items in the top-15 table / item_lookup
  reach@k (record-only) = mean over eval users, t>0, of
           (dedup truth hits in the top-k KEPT items by final-max order)
           / |truth|
  in-pool lift = R@15 / reach@k_raw
  amnesia QA = users with any watched item among their 15 slots (0 by
  construction of the novelty filter; asserted anyway)
  formatting QA = rows with != 15 slots (report-only: production emits
  whatever the kept pool allows; 0-kept users are asserted absent)

GCS WRITES (the ONLY writes this run makes, per hard constraints):
  gs://wynk-ml-workspace/_temp/harshith/als/als_t5_e1_k{300,500,1000}/
  one parquet per k, EXACT als_novel schema:
    userIndex int32, predicted_items list<int32>,
    genre_scores list<double> = round(final_score, 4), aligned with
    predicted_items.  Row order: ascending userIndex (deterministic).
  Refuses to run if a target directory already exists (no overwrite).

SANITY GATE (mandatory before any number is trusted; run stops on fail):
  ported k_raw=100 top-15 must
    (a) match the SAVED als_novel CONTENT: the 15 (item, score)
        multisets agree — scores within one round-4 tick (SCORE_TOL4
        = 1.1e-4; numpy-vs-Spark log10 may differ by <=1 ulp) for 100%
        of users, item mismatches only as exact tie-swaps; the port
        top-1 is the saved row's max-score item (>= 99.99%); and EVERY
        positional top-1 mismatch is explained by the saved row's
        order anomaly or a top tie.  Positional top-1 itself is NOT
        gated: the saved order is the production window/collect_list
        order, which carries a 572/2,665,624-row (0.0215%) 13->14
        single-inversion artifact (probe 2026-12-06, e1_bad_rows.csv;
        no orderBy(rank) before collect_list — ALSModelPipeline.py:92).
    (b) reproduce ledger P@15/R@15/MAP 0.0321/0.0989/0.0319 within 5e-4
        on the same eval set (2,355,877 users).
    (c) reproduce the duplicate-slot defect: saved and ported dup-user
        counts within 1% of 96,217.
  The factor product must match the saved als_raw_recs top-1 for
  >= 99.99% of users (E0 achieved 100.0000%) and pass the E0 rating-dot
  guard (sampled saved top-12 ratings == float32 factor dots < 1e-5).

STAGES (argv[1]):
  smoke  — load everything, then on a 4,000-user seeded sample verify the
           port cheaply BEFORE committing a full run:
             (a) k=100 port content vs saved als_novel: the 15 (item,
                 score) multisets agree (item mismatches only as
                 tie-swaps; scores within one round-4 tick), the port
                 top-1 is the saved max-score item (>= 99.99%), and
                 every positional top-1 mismatch is explained by the
                 saved row's 13->14 order anomaly or a top tie
                 (positional top-1 is reported, not gated);
             (b) duplicate-slot mechanism reproduces: sample dup-user rate
                 consistent with the full ~3.61% (96,217 / 2,665,624)
                 within +-4 sigma of the binomial, and every duplicated
                 item is a catalog fan-out item (>= 2 distinct meta rows);
             (c) pure-Python BRUTE-FORCE reimplementation of the whole
                 post-processing pipeline on a 200-user slice (all dup
                 users + random fill) matches the ported vectorized
                 output exactly (items + round4 scores, deterministic
                 tie-break) — any mismatch is a port bug;
             (d) mini factor product on the sample: regenerated top-100
                 slice top-1 vs saved raw >= 99.99%, rating-dot guard on
                 200 users x top-12, and the top-1000 list is
                 score-nondecreasing (k=300/500 are exact prefixes).
           No GCS writes, no sweep.  Log /tmp/opencode/t5_e1_smoke.log.
  sanity — phases 0-3 full scale (ported k=100 + ledger gate), no writes.
  full   — everything + k-sweep + GCS writes + report.

Outputs: /tmp/opencode/t5_reports/e1_results.md + e1_*.csv, GCS tables,
log /tmp/opencode/t5_e1_local.log.  Exit 0 + RUN_COMPLETE only if every
guard and the sanity gate passed.
"""
from collections import Counter

import base64
import csv
import glob
import hashlib
import os
import pickle
import re
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MIRROR = "/tmp/opencode/e0_mirror"
CATALOG = "/tmp/opencode/e1_catalog/2026-12-01"
REPORT_DIR = "/tmp/opencode/t5_reports"
GCS_ROOT = "gs://wynk-ml-workspace/_temp/harshith/als"
LOCAL_GCS = "/tmp/opencode/e1_gcs"

LEDGER_ALS = {"P": 0.0321, "R": 0.0989, "MAP": 0.0319, "COV": 0.0866}
LEDGER_AP = {"P": 0.0359, "R": 0.1117, "MAP": 0.0367, "COV": 0.3413}
SANITY_TOL = 5e-4
TOP1_GUARD = 0.9999
SCORE_TOL4 = 1.1e-4      # one round-4 tick + margin.  Port and
                         # production use the SAME expression
                         # (rating / log10(user_count + 10),
                         # ALSModelPipeline.py:68), but numpy vs Spark
                         # log10 may differ by <=1 ulp, so a score
                         # landing on a round-4 boundary can straddle
                         # by 0.0001; any real port bug shifts scores
                         # by >= 1e-3.
KN = 15                    # k_novel
K_SWEEP = (300, 500, 1000)
DEEP = 1000                # deepest regenerated pool
SEL_T = 128                # selection width: candidate set = top-SEL_T plus
                           # exact ties at the boundary (guarded <= 2*SEL_T)
SLOT_T = 15                # slot expansion: the top-15 items by final-max
                           # suffice (their slots contain the top-15 slots:
                           # 15 higher-max items force >= 15 higher slots)
DMAX = 5                   # max distinct metadata rows per item (catalog
                           # verified: 155 fan-out items, max d=5)
CHUNK_PROD = 20_000        # users per factor-product chunk
CHUNK_POST = 100_000       # users per post-processing chunk

EXPECTED = {
    "item_lookup": 37_160,
    "item_popularity": 37_216,
    "ground_users": 2_357_466,
    "indexed_train": 38_965_760,
    "als_raw_users": 2_665_624,
    "apriori_raw_users": 2_662_714,
    "user_factors": 2_665_624,
    "item_factors": 37_147,
    "rank": 50,
    "eval_users": 2_355_877,
    "tv_rows": 85_394,        # raw enriched_tv.parquet row count (exact)
    "movie_rows": 400_542,    # raw enriched_movie.parquet row count (exact)
    "distinct_rows": 39_501,  # clean_meta + distinct metadata_df rows
                              # (oracle: /tmp/opencode/e1_catalog/meta_rows.pkl)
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
    """(offsets int64, flat values) for a list column (no nulls)."""
    c = table[col].combine_chunks()
    if c.null_count:
        raise ValueError(f"{col}: {c.null_count} null list rows")
    return c.offsets.to_numpy(zero_copy_only=False).astype(np.int64), \
        c.values.to_numpy()


def struct_items(table, col):
    """(offsets, flat itemIndex int32) for list<struct<itemIndex,rating>>."""
    c = table[col].combine_chunks()
    if c.null_count:
        raise ValueError(f"{col}: {c.null_count} null list rows")
    return c.offsets.to_numpy(zero_copy_only=False).astype(np.int64), \
        c.values.field("itemIndex").to_numpy().astype(np.int32)


def membership(tg, t):
    """tg membership in sorted int array t -> bool same shape as tg."""
    if t is None:
        return np.zeros(len(tg), dtype=bool)
    pos = np.searchsorted(t, tg)
    ok = pos < t.size
    if ok.any():
        ok &= t[np.minimum(pos, t.size - 1)] == tg
    return ok


def table_row_map(users, size=None):
    """user id -> TABLE-ROW index by direct indexing.

    CRITICAL: checkpoint tables are NOT sorted by userIndex; a user's row
    is found by the user's own id, NEVER by a sorted rank (the bug that
    corrupted an earlier run).  Only arrays built in sorted-user order
    may use searchsorted ranks.  size: explicit map size when users is
    not the full key range (default max(users)+1).
    """
    m = np.full(size if size is not None else int(users.max()) + 1,
                -1, dtype=np.int64)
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


def round4(x):
    """Spark round(x, 4): half away from zero (scores are positive)."""
    return np.floor(x * 1e4 + 0.5) / 1e4


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  [csv] wrote {path} ({len(rows)} rows)", flush=True)


def gsutil(args, check=True):
    r = subprocess.run(["gsutil"] + args, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"gsutil {' '.join(args)} failed: {r.stderr}")
    return r.stdout + r.stderr


def item_grouped_pass(mat, users, inv):
    """Per-slot boolean matrix: slot item j, user u -> membership(u, inv[j]).

    mat: (C, W) int32 with -1 padding.  users: (C,) GLOBAL userIndex values
    (inv is keyed by userIndex).  Returns (C, W) bool (-1 slots -> False).
    """
    C, W = mat.shape
    flat = mat.reshape(-1)
    u_loc = np.repeat(users.astype(np.int64), W)
    perm = np.lexsort((u_loc, flat))
    si = flat[perm]
    uu = u_loc[perm]
    out_s = np.zeros(len(perm), dtype=bool)
    uniq, st, ct = np.unique(si, return_index=True, return_counts=True)
    for kx, j in enumerate(uniq):
        s0, c = st[kx], ct[kx]
        if j == -1:
            continue
        out_s[s0:s0 + c] = membership(uu[s0:s0 + c], inv.get(int(j)))
    out = np.empty(len(perm), dtype=bool)
    out[perm] = out_s
    return out.reshape(C, W)


# ======================================================================
# PHASE 0 — mirror tables
# ======================================================================
def load_mirror():
    D = {}
    banner("PHASE 0: MIRROR TABLES (count guards)")
    itl = read_parquet_dir(f"{MIRROR}/default_checkpoint/item_lookup")
    item_ids = itl["item_id"].to_pylist()
    item_ix = itl["itemIndex"].to_numpy().astype(np.int32)
    n_items = len(item_ix)
    assert n_items == EXPECTED["item_lookup"], f"item_lookup {n_items}"
    assert len(set(item_ids)) == n_items, "item_lookup item_id not unique"
    assert int(item_ix.min()) == 0 and int(item_ix.max()) == n_items - 1, \
        "itemIndex not contiguous from 0"
    D["n_items"] = n_items
    D["id_to_ix"] = {iid: int(ix) for iid, ix in zip(item_ids, item_ix)}
    del itl, item_ids, item_ix

    pop = read_parquet_dir(f"{MIRROR}/default_checkpoint/item_popularity")
    pop_ids = pop["item_id"].to_pylist()
    n_null_uc = int(pop["user_count"].null_count)
    pop_uc = pop["user_count"].to_numpy(zero_copy_only=False)
    assert len(pop_ids) == EXPECTED["item_popularity"], \
        f"item_popularity {len(pop_ids)}"
    assert len(set(pop_ids)) == len(pop_ids), \
        "item_popularity not duplicate-free (would fan out the penalty join)"
    D["pop_ids"] = pop_ids
    D["pop_uc"] = pop_uc
    D["n_null_uc"] = n_null_uc
    del pop

    gt = read_parquet_dir(f"{MIRROR}/default_checkpoint/ground_data")
    gt_users = gt["userIndex"].to_numpy().astype(np.int32)
    gt_off, gt_flat = list_col(gt, "actual_items")
    assert len(gt_users) == EXPECTED["ground_users"], \
        f"ground users {len(gt_users)}"
    assert len(np.unique(gt_users)) == len(gt_users), "ground users not unique"
    D["gt_users"] = gt_users
    D["gt_off"] = gt_off
    D["gt_flat"] = gt_flat
    D["u_gt"] = np.unique(gt_users)
    del gt

    tr = read_parquet_dir(f"{MIRROR}/default_checkpoint/indexed_train")
    tr_users = tr["userIndex"].to_numpy().astype(np.int32)
    tr_items = tr["itemIndex"].to_numpy().astype(np.int32)
    assert abs(len(tr_users) - EXPECTED["indexed_train"]) <= \
        0.02 * EXPECTED["indexed_train"], \
        f"indexed_train rows {len(tr_users)} outside 2% guard"
    order = np.lexsort((tr_items, tr_users))
    wu = tr_users[order]
    wi = tr_items[order]
    dupmask = (wu[1:] == wu[:-1]) & (wi[1:] == wi[:-1])
    D["n_train_dup_pairs"] = int(dupmask.sum())
    del order, tr, tr_users, tr_items
    D["train_users"] = np.unique(wu)
    D["wu"] = wu
    D["wi"] = wi
    print(f"  item_lookup: {D['n_items']:,} | item_popularity: "
          f"{len(D['pop_ids']):,} (null user_count: {n_null_uc}) | ground: "
          f"{len(D['gt_users']):,} | train: {len(D['train_users']):,} users, "
          f"{len(wu):,} rows (dup pairs: {D['n_train_dup_pairs']})", flush=True)

    ap_files = sorted(glob.glob(
        f"{MIRROR}/apriori_checkpoint/apriori_raw_recs/part-*.parquet"))
    assert ap_files, "apriori_raw_recs parquet missing from mirror"
    ap_users = pq.read_table(ap_files, columns=["userIndex"]) \
        ["userIndex"].to_numpy().astype(np.int64)
    assert len(ap_users) == EXPECTED["apriori_raw_users"], \
        f"apriori raw users {len(ap_users)}"
    D["u_ap"] = np.unique(ap_users)
    del ap_files, ap_users

    ar = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_raw_recs")
    ar_users = ar["userIndex"].to_numpy().astype(np.int32)
    ar_off, ar_items = struct_items(ar, "recommendations")
    ar_rats = ar["recommendations"].combine_chunks().values \
        .field("rating").to_numpy().astype(np.float32)
    assert len(ar_users) == EXPECTED["als_raw_users"], \
        f"als raw users {len(ar_users)}"
    assert int(np.diff(ar_off).min()) == 100 and int(np.diff(ar_off).max()) == 100, \
        "als_raw_recs not uniform width 100"
    D["ar_users"] = ar_users
    D["ar_off"] = ar_off
    D["ar_items"] = ar_items
    D["ar_rats"] = ar_rats
    D["row_ar"] = table_row_map(ar_users)
    del ar

    an = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_novel")
    an_users = an["userIndex"].to_numpy().astype(np.int32)
    an_off, an_items = list_col(an, "predicted_items")
    _, an_scores = list_col(an, "genre_scores")
    D["an_users"] = an_users
    D["an_off"] = an_off
    D["an_items"] = an_items.astype(np.int32)
    D["an_scores"] = an_scores.astype(np.float64)
    assert int(np.diff(an_off).max()) <= KN
    assert (np.diff(an_off) == KN).all(), \
        f"saved als_novel has a row with width != {KN} (verified " \
        f"2026-12-06: all {len(an_users):,} rows exactly {KN})"
    assert int(an_off[-1]) == len(an_scores), \
        "als_novel genre_scores length != predicted_items length"
    del an
    print(f"  als_raw_recs: {len(ar_users):,} users x 100 | als_novel (saved): "
          f"{len(an_users):,} users | apriori_raw_recs users: "
          f"{len(D['u_ap']):,}", flush=True)

    uf_t = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_model/userFactors")
    uf_ids = uf_t["id"].to_numpy().astype(np.int32)
    uf_col = uf_t["features"].combine_chunks()
    uf_off = uf_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    UF = uf_col.values.to_numpy().astype(np.float32) \
        .reshape(len(uf_ids), int(np.diff(uf_off)[0]))
    assert len(uf_ids) == EXPECTED["user_factors"], f"userFactors {len(uf_ids)}"
    assert len(np.unique(uf_ids)) == len(uf_ids), "userFactors ids not unique"
    it_t = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_model/itemFactors")
    it_ids = it_t["id"].to_numpy().astype(np.int32)
    it_col = it_t["features"].combine_chunks()
    it_off = it_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    IT = it_col.values.to_numpy().astype(np.float32) \
        .reshape(len(it_ids), int(np.diff(it_off)[0]))
    assert len(it_ids) == EXPECTED["item_factors"], f"itemFactors {len(it_ids)}"
    assert len(np.unique(it_ids)) == len(it_ids), "itemFactors ids not unique"
    rank = UF.shape[1]
    assert rank == EXPECTED["rank"] and IT.shape[1] == rank, f"rank {rank}"
    del uf_t, it_t, uf_col, it_col, uf_off, it_off
    # MLlib guarantee: every raw-table item carries factors
    it_order = np.argsort(it_ids)
    it_ids_s = it_ids[it_order]
    D["it_ids_s"] = it_ids_s
    D["IT_T"] = IT[it_order].T
    assert membership(ar_items, it_ids_s).all(), \
        "saved raw rec contains a factor-less item (MLlib never does)"
    # all raw users have user factors
    uf_order = np.argsort(uf_ids)
    uf_ids_s = uf_ids[uf_order]
    UF_s = UF[uf_order]
    all_users = np.sort(ar_users)
    row_uf = np.searchsorted(uf_ids_s, all_users)
    assert np.all(uf_ids_s[row_uf] == all_users), \
        "raw user missing from userFactors"
    D["all_users"] = all_users
    D["UF_s"] = UF_s
    D["uf_ids_s"] = uf_ids_s
    D["row_uf"] = row_uf
    D["n_users"] = len(all_users)
    # sized by the GLOBAL user max so any raw user can index it
    D["gt_row_map"] = table_row_map(
        D["gt_users"], size=int(all_users.max()) + 1)
    # THE ledger eval set (TRUE intersection, per scripts/t5_e0_local.py):
    # als raw ∩ apriori raw ∩ ground.  Guard it here so any downstream
    # deviation is caught at load time.
    s_chk = np.intersect1d(np.intersect1d(all_users, D["u_ap"]),
                           D["u_gt"])
    assert len(s_chk) == EXPECTED["eval_users"], \
        f"TRUE intersection {len(s_chk)} != {EXPECTED['eval_users']}"
    del s_chk
    print(f"  userFactors: {len(uf_ids):,} users x rank {rank} | "
          f"itemFactors: {len(it_ids):,} items (all raw-rec items covered) "
          f"| TRUE intersection (eval set): {EXPECTED['eval_users']:,} "
          f"verified", flush=True)
    return D


# ======================================================================
# PHASE 1 — catalog metadata (clean_meta + union + distinct port)
# ======================================================================
def clean_parquet(f):
    """Port of dataPipeline.clean_meta for one catalog file:
    filter (XstreamContentIds != array()) & (Published == True), explode
    XstreamContentIds, keep (item_id, title, original_language, Genres)."""
    t = pq.read_table(f, columns=["XstreamContentIds", "Published",
                                  "Title", "OriginalLanguage", "Genres"])
    xcid = t.column("XstreamContentIds").combine_chunks()
    pub = t.column("Published").to_numpy(zero_copy_only=False)
    title = t.column("Title")
    lang = t.column("OriginalLanguage")
    gen = t.column("Genres")
    lens = xcid.offsets.to_numpy()
    keep = (np.diff(lens) > 0) & pub
    vals = xcid.values.to_pylist()
    out = []
    for i in np.nonzero(keep)[0]:
        s, e = int(lens[i]), int(lens[i + 1])
        ti = title[i].as_py()
        la = lang[i].as_py()
        ge = gen[i].as_py()
        for v in vals[s:e]:
            out.append((str(v), ti, la, ge))
    del t
    return out


def load_catalog():
    banner("PHASE 1: CATALOG METADATA (2026-12-01 partition, clean_meta port)")
    # raw file row counts — download integrity (EXACT, from the 2026-12-04
    # download; the clean_meta EXPLODED counts are different and reported
    # only).
    n_tv_file = pq.ParquetFile(
        f"{CATALOG}/enriched_tv.parquet").metadata.num_rows
    n_mv_file = pq.ParquetFile(
        f"{CATALOG}/enriched_movie.parquet").metadata.num_rows
    assert n_tv_file == EXPECTED["tv_rows"], \
        f"enriched_tv raw rows {n_tv_file} != {EXPECTED['tv_rows']}"
    assert n_mv_file == EXPECTED["movie_rows"], \
        f"enriched_movie raw rows {n_mv_file} != {EXPECTED['movie_rows']}"
    tv = clean_parquet(f"{CATALOG}/enriched_tv.parquet")
    movie = clean_parquet(f"{CATALOG}/enriched_movie.parquet")
    print(f"  clean_meta exploded rows: tv={len(tv):,} movie={len(movie):,} "
          f"(from {n_tv_file:,} / {n_mv_file:,} raw rows)", flush=True)
    rows = tv + movie
    del tv, movie
    # distinct() on (item_id, title, original_language, Genres); Spark array
    # equality is element-order sensitive; null == null.
    seen = set()
    distinct = []
    for it, ti, la, ge in rows:
        key = (it, ti, la, tuple(ge) if ge is not None else None)
        if key not in seen:
            seen.add(key)
            distinct.append((it, ge))
    del rows, seen
    print(f"  metadata_df: {len(distinct):,} distinct rows over "
          f"{len(set(x for x, _ in distinct)):,} item_ids", flush=True)
    assert len(distinct) == EXPECTED["distinct_rows"], \
        f"distinct metadata rows {len(distinct)} != " \
        f"{EXPECTED['distinct_rows']}"
    # exact content oracle: the prior session's own clean_meta+distinct port
    # (meta_rows.pkl, 2026-12-04) — must match row-for-row.
    with open(f"{CATALOG}/../meta_rows.pkl", "rb") as f:
        ref_rows = pickle.load(f)["distinct_rows"]
    ref = set((it, tuple(ge) if ge is not None else None)
              for it, ge in ref_rows)
    mine = set((it, tuple(ge) if ge is not None else None)
               for it, ge in distinct)
    assert ref == mine, (
        f"distinct metadata content mismatch vs meta_rows.pkl: "
        f"only-ref={len(ref - mine)} only-mine={len(mine - ref)}")
    print(f"  distinct metadata content == meta_rows.pkl oracle "
          f"({len(mine):,} rows)", flush=True)
    # genre vocabulary: Spark trim strips ' \t\n\r\f\v
    genre_ids = {}
    trim_divergent = 0
    for it, ge in distinct:
        if ge is None:
            continue
        for g in ge:
            if g is None:
                continue
            if g.strip() != g.strip(" "):
                trim_divergent += 1
            gs = g.strip()
            if gs not in genre_ids:
                genre_ids[gs] = len(genre_ids)
    G = len(genre_ids)
    print(f"  genre vocabulary: {G} trimmed genres "
          f"(strings divergent under full-trim: {trim_divergent})", flush=True)
    return distinct, genre_ids, G


def build_meta_structures(distinct, genre_ids, n_items, id_to_ix):
    """Per itemIndex: one tuple of genre ids per DISTINCT metadata row
    (multiplicity preserved — that multiplicity IS the duplicate-slot
    fan-out).  An item absent from metadata gets d=0 (left-join null)."""
    meta_rows_by_ix = {}
    for it, ge in distinct:
        ix = id_to_ix.get(it)
        if ix is None:
            continue
        if ge is None:
            gl = ()
        else:
            gl = tuple(genre_ids[g.strip()] for g in ge
                       if g is not None and g.strip() in genre_ids)
        meta_rows_by_ix.setdefault(ix, []).append(gl)
    del distinct
    d_arr = np.zeros(n_items, dtype=np.int32)
    for ix, gls in meta_rows_by_ix.items():
        d_arr[ix] = len(gls)
    n_with_meta = int((d_arr > 0).sum())
    n_fanout = int((d_arr >= 2).sum())
    print(f"  items in item_lookup with metadata: {n_with_meta:,} | "
          f"fan-out items (>=2 distinct meta rows): {n_fanout} | "
          f"max d = {int(d_arr.max())}", flush=True)
    assert int(d_arr.max()) <= DMAX, \
        f"catalog fan-out exceeds DMAX={DMAX}: max d={int(d_arr.max())}"
    return meta_rows_by_ix, d_arr


def build_inv_log10(n_items, id_to_ix, pop_ids, pop_uc):
    """log10(user_count + 10.0) per itemIndex; left-join null -> user_count
    1.0 (fillna semantics, incl. null user_count in the source row).
    Also returns uc10 = user_count + 10.0 per itemIndex (11.0 fill) so the
    smoke-stage brute force can recompute base scores from the raw join
    instead of sharing inv_log10."""
    inv = np.full(n_items, np.log10(1.0 + 10.0), dtype=np.float64)
    uc10 = np.full(n_items, 11.0, dtype=np.float64)
    n_filled_join = 0
    for iid, uc in zip(pop_ids, pop_uc):
        ix = id_to_ix.get(iid)
        if ix is None:
            continue
        if uc is None or (isinstance(uc, float) and np.isnan(uc)):
            n_filled_join += 1
            continue
        uc10[ix] = float(uc) + 10.0
        inv[ix] = np.log10(uc10[ix])
    del pop_ids, pop_uc
    return inv, uc10, n_filled_join


# ======================================================================
# PHASE 2 — watched/truth inverted indexes + hist genres
# ======================================================================
def build_indexes(D):
    banner("PHASE 2: WATCHED / TRUTH INDEXES + HIST GENRES")
    # NOTE: both inverted indexes are keyed by GLOBAL userIndex values
    # (not by any rank) — the chunk arrays carry raw userIndex values.
    wu, wi = D["wu"], D["wi"]
    D["inv_watched"] = build_inv(wi.astype(np.int32), wu.astype(np.int32))
    # keep wu/wi (2 x 38.9M int32 ~ 312 MB): the smoke-stage brute force
    # needs per-user watched lists; they stay sorted by (user, item).
    gt_users, gt_off, gt_flat = D["gt_users"], D["gt_off"], D["gt_flat"]
    gt_lens = (gt_off[1:] - gt_off[:-1]).astype(np.int64)
    gt_total = int(gt_lens.sum())
    # row-start offsets are gt_off[:-1] (N of them), NOT gt_off (N+1)
    gt_idx = (np.repeat(gt_off[:-1], gt_lens)
              + (np.arange(gt_total, dtype=np.int64)
                 - np.repeat(np.concatenate([[0], np.cumsum(gt_lens)[:-1]]),
                             gt_lens)))
    D["inv_truth"] = build_inv(gt_flat[gt_idx].astype(np.int32),
                               np.repeat(gt_users.astype(np.int64), gt_lens))
    del gt_idx
    assert membership(D["u_gt"], D["train_users"]).all(), \
        "some ground-truth users are not train users"
    print(f"  watched: {sum(len(v) for v in D['inv_watched'].values()):,} "
          f"pairs over {len(D['train_users']):,} users | truth: "
          f"{gt_total:,} pairs over {len(D['u_gt']):,} users", flush=True)


def build_hist_genres(meta_rows_by_ix, inv_watched, G, n_users_max):
    """hist_mask: (n_users_max, G) bool, keyed by userIndex.
    user u has genre g in hist iff any watched item carries a metadata
    row containing g (collect_set over the exploded inner join)."""
    hist_mask = np.zeros((n_users_max, G), dtype=bool)
    for ix, gls in meta_rows_by_ix.items():
        s = set()
        for gl in gls:
            s.update(gl)
        if not s:
            continue
        ua = inv_watched.get(ix)
        if ua is None:
            continue
        for g in s:
            hist_mask[ua, g] = True
    n_pairs = int(hist_mask.sum())
    print(f"  hist genre-pairs: {n_pairs:,} (user x genre), "
          f"hist_mask {hist_mask.nbytes / 1e6:.0f} MB", flush=True)
    return hist_mask


# ======================================================================
# CORE — ported post-processing for one chunk of users
# ======================================================================
def postprocess_chunk(users, items, scores, D, hist_mask, inv_log10,
                      meta_rows_by_ix, d_arr, tag):
    """Port of _generate_novel_recommendations for C users.

    users:  (C,) int32 GLOBAL userIndex values
    items:  (C, K) int32 raw pool, ordered as in the source table
    scores: (C, K) float64 als_rating
    Returns dict with items15 (C,15) int32 (-1 pad), scores15 (C,15)
    float64 (unrounded final scores; -inf pad), plus per-chunk stat
    arrays.  Deterministic tie-break: (final desc, item asc, meta asc).
    """
    C, K = items.shape
    t0 = time.time()
    inv_w, inv_t = D["inv_watched"], D["inv_truth"]

    # ---- novelty keep mask (+ pool truth hits for reach@pool) ----
    # uu = GLOBAL user ids (membership against the global inverted indexes);
    # lr = CHUNK-LOCAL rows (indexing into the (C, K) chunk matrices).
    flat = items.reshape(-1)
    u_loc = np.repeat(users.astype(np.int64), K)
    lr = np.repeat(np.arange(C, dtype=np.int64), K)
    perm = np.lexsort((u_loc, flat))
    si = flat[perm]
    uu = u_loc[perm]
    lrc = lr[perm]
    cols_all = perm % K
    uniq, st, ct = np.unique(si, return_index=True, return_counts=True)
    keep_s = np.empty(len(perm), dtype=bool)
    poolhit_s = np.zeros(len(perm), dtype=bool)
    n_pool_dups = 0
    for kx, j in enumerate(uniq):
        s0, c = st[kx], ct[kx]
        grp = uu[s0:s0 + c]
        n_pool_dups += int(c - np.unique(grp).size)
        km = ~membership(grp, inv_w.get(int(j)))
        keep_s[s0:s0 + c] = km
        tr = inv_t.get(int(j))
        if tr is not None:
            poolhit_s[s0:s0 + c] = km & membership(grp, tr)
    if n_pool_dups:
        raise RuntimeError(f"[{tag}] raw pool not item-distinct for "
                           f"{n_pool_dups} (user,item) occurrences — "
                           "reach/QA semantics assume distinct pool items")
    keep_m = np.empty(C * K, dtype=bool)
    keep_m[perm] = keep_s
    keep_m = keep_m.reshape(C, K)
    pool_sizes = keep_m.sum(axis=1).astype(np.int32)
    ph_o = np.empty(len(perm), dtype=np.int32)
    ph_o[perm] = poolhit_s.astype(np.int32)
    pool_hits = ph_o.reshape(C, K).sum(axis=1).astype(np.int32)
    # kept occurrences per item: (j, LOCAL rows, cols)
    occ = []
    for kx, j in enumerate(uniq):
        s0, c = st[kx], ct[kx]
        km = keep_s[s0:s0 + c]
        if km.any():
            occ.append((int(j), lrc[s0:s0 + c][km].astype(np.int32),
                        cols_all[s0:s0 + c][km]))
    del flat, u_loc, lr, perm, si, uu, lrc, cols_all, uniq, st, ct, \
        keep_s, poolhit_s, ph_o

    # ---- base score + per-item max final (S) ----
    base = scores / inv_log10[items]
    S = np.where(keep_m, base, -np.inf)
    hm_c = hist_mask[users]                     # (C, G) chunk view
    for j, vr, cj in occ:
        if d_arr[j] < 1:
            continue
        ovmax = None
        for gl in meta_rows_by_ix[j]:
            ov = hm_c[vr][:, gl].sum(axis=1) if gl \
                else np.zeros(len(vr), dtype=np.int32)
            ovmax = ov if ovmax is None else np.maximum(ovmax, ov)
        S[vr, cj] = S[vr, cj] * (1.0 + 0.15 * ovmax)

    # ---- item selection: (final desc, item asc); EXACT on boundary ties ----
    # Candidate set per user = ALL kept items with S >= mT (mT = T-th best
    # value), size cnt (guarded <= CMAX = 2*T).  First-15 candidates are the
    # top-15 items by (final desc, item asc); first-100 feed reach@100.
    # Rows where exact ties at mT spill past the argpartition T-subset
    # ("boundary rows") are expanded exactly, per row.
    T = min(SEL_T, K)
    CMAX = 2 * T
    pT = np.argpartition(S, -T, axis=1)[:, -T:]
    sT = np.take_along_axis(S, pT, axis=1)
    mT = sT.min(axis=1)
    finite = np.isfinite(mT)
    cnt = np.where(finite, (S >= mT[:, None]).sum(axis=1),
                   pool_sizes).astype(np.int32)
    n_guard = int((cnt > CMAX).sum())
    if n_guard:
        raise RuntimeError(f"[{tag}] selection-boundary guard tripped for "
                           f"{n_guard} users (>{CMAX} exact-tie kept items "
                           f"at the top-{T} boundary); raise SEL_T")
    A = np.take_along_axis(items, pT, axis=1)
    o1 = np.argsort(A, axis=1, kind="stable")          # item asc
    So = np.take_along_axis(sT, o1, axis=1)
    o2 = np.argsort(-So, axis=1, kind="stable")        # -S; ties keep item asc
    p_sorted = np.take_along_axis(
        pT, np.take_along_axis(o1, o2, axis=1), axis=1)
    cand_items = np.full((C, CMAX), -1, dtype=np.int32)
    S_sorted = np.full((C, CMAX), -np.inf, dtype=np.float64)
    cand_items[:, :T] = np.take_along_axis(items, p_sorted, axis=1)
    S_sorted[:, :T] = np.take_along_axis(So, o2, axis=1)
    bnd = cnt > T
    n_bnd = int(bnd.sum())
    if n_bnd:
        for r in np.nonzero(bnd)[0]:
            cols = np.flatnonzero(S[r] >= mT[r])      # == cnt[r] kept cols
            ord_r = np.lexsort((items[r][cols].astype(np.int64),
                                -S[r, cols]))
            cs = cols[ord_r]
            cand_items[r, :len(cs)] = items[r, cs].astype(np.int32)
            S_sorted[r, :len(cs)] = S[r, cs]
    del A, So, o1, o2, p_sorted, pT, sT
    w15 = min(KN, CMAX)          # CMAX >= 15 in production (SEL_T=128)
    col15 = np.arange(w15)[None, :]
    cand15 = cand_items[:, :w15].copy()
    cand15[~(col15 < cnt[:, None])] = -1
    w100 = min(100, CMAX)        # CMAX >= 100 in production (SEL_T=128)
    col100 = np.arange(w100)[None, :]
    cand100 = cand_items[:, :w100].copy()
    cand100[~(col100 < cnt[:, None])] = -1

    # ---- slot expansion for the first SLOT_T selected items ----
    # (top-15 slots are contained in the slots of the top-15 items by
    # final-max — 15 higher-max items force >= 15 higher slots — so
    # SLOT_T = KN suffices exactly; wS guards small-SEL_T test configs)
    wS = min(SLOT_T, CMAX)
    slot_score = np.full((C, wS, DMAX), -np.inf, dtype=np.float64)
    slot_item = np.full((C, wS, DMAX), -1, dtype=np.int32)
    c64 = cand_items[:, :wS]
    v64 = S_sorted[:, :wS] > -np.inf
    flat64 = c64.reshape(-1)
    u64 = np.repeat(np.arange(C, dtype=np.int64), wS)
    perm64 = np.lexsort((u64, flat64))
    si64 = flat64[perm64]
    uu64 = u64[perm64]
    pos64 = perm64 % wS
    v64f = v64.reshape(-1)[perm64]
    uniq64, st64, ct64 = np.unique(si64, return_index=True,
                                   return_counts=True)
    occ_map = {j: (vr, cj) for j, vr, cj in occ}
    for kx, j in enumerate(uniq64):
        s0, c = st64[kx], ct64[kx]
        kk = v64f[s0:s0 + c]
        if j < 0 or not kk.any():
            continue
        vr_c = uu64[s0:s0 + c][kk]
        pos = pos64[s0:s0 + c][kk]
        vr_j, cj_j = occ_map[j]
        found = np.searchsorted(vr_j, vr_c)
        ok = (found < vr_j.size) & \
            (vr_j[np.minimum(found, vr_j.size - 1)] == vr_c)
        if not ok.all():
            raise RuntimeError(f"[{tag}] slot-fill internal inconsistency "
                               f"(item {j})")
        base_c = base[vr_c, cj_j[found]]
        if d_arr[j] > 0:
            for s, gl in enumerate(meta_rows_by_ix[j]):
                ov = hm_c[vr_c][:, gl].sum(axis=1) if gl \
                    else np.zeros(len(vr_c), dtype=np.int32)
                slot_score[vr_c, pos, s] = base_c * (1.0 + 0.15 * ov)
                slot_item[vr_c, pos, s] = j
        else:
            slot_score[vr_c, pos, 0] = base_c
            slot_item[vr_c, pos, 0] = j
    del flat64, u64, perm64, si64, uu64, pos64, v64f, uniq64, st64, ct64, \
        occ_map, cand_items, c64, v64, S_sorted

    # ---- per-user top-15 slots: (final desc, item asc, meta asc) ----
    fS = slot_score.reshape(C, wS * DMAX)
    fIt = slot_item.reshape(C, wS * DMAX)
    fMe = np.tile(np.arange(wS * DMAX)[None, :] % DMAX, (C, 1))
    p = np.argsort(-fS, axis=1, kind="stable")
    s16 = np.take_along_axis(fS, p[:, :16], axis=1)
    tie = (s16[:, 14] == s16[:, 15])
    tie |= (s16[:, :14] == s16[:, 15:]).any(axis=1)
    n_tie = int(tie.sum())
    if tie.any():
        kIt = fIt + 1          # -1 -> 0 so invalid sorts first on item key
        for r in np.nonzero(tie)[0]:
            p[r, :15] = np.lexsort((fMe[r], kIt[r], -fS[r]))[:15]
        del kIt
    items15 = np.take_along_axis(fIt, p[:, :15], axis=1).astype(np.int32)
    scores15 = np.take_along_axis(fS, p[:, :15], axis=1)
    nslot = (items15 > -1).sum(axis=1).astype(np.int32)
    del fS, fIt, fMe, p, s16, tie, slot_score, slot_item, S, base

    # ---- per-chunk eval/QA stats ----
    H = item_grouped_pass(items15, users, inv_t)
    amem = item_grouped_pass(items15, users, inv_w).any(axis=1)
    dedup_hits = dedup_hits_from_H(H, items15)
    R15_hit = item_grouped_pass(cand15, users, inv_t) \
        .sum(axis=1).astype(np.int32)
    R100_hit = item_grouped_pass(cand100, users, inv_t) \
        .sum(axis=1).astype(np.int32)
    del cand15, cand100

    dup_users, dup_pairs, dup_slots, maxdup, dup_items = dup_stats(items15)

    print(f"  [{tag}] chunk users {len(users):,} done in "
          f"{time.time() - t0:.1f}s (tie rows {n_tie})", flush=True)
    return {"users": users, "items15": items15, "scores15": scores15,
            "nslot": nslot, "pool_sizes": pool_sizes, "pool_hits": pool_hits,
            "dedup_hits": dedup_hits, "amem": amem, "H": H,
            "R15_hit": R15_hit, "R100_hit": R100_hit,
            "dup_users": dup_users, "dup_pairs": dup_pairs,
            "dup_slots": dup_slots,
            "maxdup": maxdup, "dup_items": dup_items,
            "keep": keep_m}


def dedup_hits_from_H(H, items15):
    """array_intersect semantics: distinct (user,item) pairs that hit.

    H: (C,15) slot hit booleans; items15: (C,15) with -1 pad.
    (u_loc here is CHUNK-LOCAL row labels — grouping only, no membership.)
    """
    C, W = items15.shape
    flat = items15.reshape(-1)
    u_loc = np.repeat(np.arange(C, dtype=np.int64), W)
    perm = np.lexsort((u_loc, flat))
    si = flat[perm]
    uu = u_loc[perm]
    # h must be aligned to the SORTED order: sorted position j holds
    # original slot perm[j], so h[j] = H_flat[perm[j]]  (NOT h[perm]=H_flat,
    # which is only right when the source is the one in sorted order)
    h = H.reshape(-1)[perm]
    chg = (si[1:] != si[:-1]) | (uu[1:] != uu[:-1])
    pair_pos = np.concatenate([[0], np.nonzero(chg)[0] + 1])
    first_valid = si[pair_pos] != -1
    return np.bincount(uu[pair_pos][first_valid & h[pair_pos]],
                       minlength=C).astype(np.int32)


def dup_stats(items15):
    """Duplicate-slot stats over (C,15), per (user,item) multiplicity:
      users_dup   : users with >=1 repeated slot item — the E0 ledger
                    basis (96,217 on the saved als_novel; recon
                    2026-12-06 vs pairs 128,647: 32,347 users carry
                    >=2 distinct dup items);
      pairs_dup   : (user,item) groups with multiplicity >=2;
      group_slots : total slots inside dup groups (incl. first
                    occurrence);
      maxdup      : max multiplicity of one item in one row (saved
                    table: 5 = catalog max fan-out d, NOT E0's note
                    "up to 3x");
      dup_items   : set of items with multiplicity >=2 anywhere
                    (saved table: 9 items)."""
    C, W = items15.shape
    flat = items15.reshape(-1)
    u_loc = np.repeat(np.arange(C, dtype=np.int64), W)
    perm = np.lexsort((u_loc, flat))
    si = flat[perm]
    uu = u_loc[perm]
    chg = (si[1:] != si[:-1]) | (uu[1:] != uu[:-1])
    starts = np.concatenate([[0], np.nonzero(chg)[0] + 1, [len(perm)]])
    sizes = np.diff(starts)
    s0 = starts[:-1]
    m = (sizes > 1) & (si[s0] != -1)
    if not m.any():
        return 0, 0, 0, 0, set()
    return int(np.unique(uu[s0[m]]).size), int(m.sum()), \
        int(sizes[m].sum()), int(sizes[m].max()), \
        set(int(x) for x in np.unique(si[s0[m]]))


# ======================================================================
# KPI accumulation (unified eval, driver-side port)
# ======================================================================
class KPIAcc:
    """Per-k chunk accumulators for the unified eval (port of
    RecommendationEvaluator.evaluate_model + record-only reach KPIs)."""

    def __init__(self, n_items):
        self.P_sum = 0.0
        self.R_sum = 0.0
        self.MAP_sum = 0.0
        self.n_eval = 0
        self.t_sum = 0
        self.r15_sum = 0.0
        self.r100_sum = 0.0
        self.pool_sum = 0.0
        self.amnesia = 0
        self.bad = 0
        self.dup_users = 0
        self.dup_pairs = 0
        self.dup_slots = 0
        self.maxdup = 0
        self.dup_items = set()
        self.n_nz = 0
        self.pool_sizes = []
        self.n_zero_pool = 0
        self.cov_pool = np.zeros(n_items, dtype=bool)
        self.cov_novel = np.zeros(n_items, dtype=bool)

    def add(self, ch, items_c, D):
        users = ch["users"]
        items15 = ch["items15"]
        C = len(users)
        H = ch["H"]                     # slot hits, from postprocess_chunk
        # TRUE intersection: ground ∩ apriori_raw (the ledger eval set).
        # ground ⊆ train is asserted in build_indexes, so no train term.
        emask = membership(users, D["u_gt"]) & membership(users, D["u_ap"])
        row_g = D["gt_row_map"][users]
        ok = emask & (row_g >= 0)
        t = np.zeros(C, dtype=np.int32)
        rg = row_g[ok]
        t[ok] = D["gt_off"][rg + 1] - D["gt_off"][rg]
        h15 = H.sum(axis=1).astype(np.float64)
        self.P_sum += float(h15[emask].sum())
        self.MAP_sum += float(_map_sum(H, t, emask))
        nz = ok & (t > 0)
        if nz.any():
            self.n_nz += int(nz.sum())
            self.R_sum += float((ch["dedup_hits"][nz] / t[nz]).sum())
            self.r15_sum += float((ch["R15_hit"][nz] / t[nz]).sum())
            self.r100_sum += float((ch["R100_hit"][nz] / t[nz]).sum())
            self.pool_sum += float((ch["pool_hits"][nz] / t[nz]).sum())
            self.t_sum += int(t[nz].sum())
        self.n_eval += int(emask.sum())
        self.amnesia += int(ch["amem"].sum())
        self.bad += int((ch["nslot"] != KN).sum())
        self.dup_users += ch["dup_users"]
        self.dup_pairs += ch["dup_pairs"]
        self.dup_slots += ch["dup_slots"]
        self.maxdup = max(self.maxdup, ch["maxdup"])
        self.dup_items |= ch["dup_items"]
        self.pool_sizes.append(ch["pool_sizes"])
        self.n_zero_pool += int((ch["pool_sizes"] == 0).sum())
        # coverage@raw(k) = unique items in the RAW top-k pool (unfiltered —
        # E0 definition); coverage@novel = unique items in the top-15 table
        self.cov_pool[items_c.ravel()] = True
        self.cov_novel[items15[items15 > -1]] = True
        del emask, ok, t, h15

    def finish(self):
        n = self.n_eval
        ps = np.concatenate(self.pool_sizes) if self.pool_sizes \
            else np.empty(0, dtype=np.int32)
        return {
            "P": self.P_sum / (KN * n) if n else 0.0,
            # R/reach = MEAN over rows with t>0 of per-row hit_ratio
            # (MLlib binary-relevance, E0-verified; identical to eval_port's
            # (dedup[nz]/t[nz]).mean()).  The old /t_sum denominator turned
            # the per-row mean into a weighted mean (5.6x too small).
            "R": self.R_sum / self.n_nz if self.n_nz else 0.0,
            "MAP": self.MAP_sum / n if n else 0.0,
            "reach15": self.r15_sum / self.n_nz if self.n_nz else 0.0,
            "reach100": self.r100_sum / self.n_nz if self.n_nz else 0.0,
            "reach_pool": self.pool_sum / self.n_nz if self.n_nz else 0.0,
            "n_nz": self.n_nz,
            "cov_pool": float(self.cov_pool.sum()),
            "cov_novel": float(self.cov_novel.sum()),
            "n_eval": n,
            "amnesia": self.amnesia,
            "bad_format": self.bad,
            "dup_users": self.dup_users,
            "dup_pairs": self.dup_pairs,
            "dup_slots": self.dup_slots,
            "maxdup": self.maxdup,
            "n_dup_items": len(self.dup_items),
            "n_zero_pool": self.n_zero_pool,
            "pool_p50": float(np.percentile(ps, 50)) if len(ps) else 0.0,
            "pool_p90": float(np.percentile(ps, 90)) if len(ps) else 0.0,
            "pool_mean": float(ps.mean()) if len(ps) else 0.0,
        }


def _map_sum(H, t, emask):
    """sum over emask rows of AP_row = sum_{hit slots}(cum_hits/rank)/t."""
    C = H.shape[0]
    Cmat = np.cumsum(H.astype(np.float64), axis=1)
    ranks = np.arange(1, H.shape[1] + 1, dtype=np.float64)[None, :]
    terms = np.where(H > 0, Cmat / ranks, 0.0)
    ap = np.zeros(C, dtype=np.float64)
    nz = emask & (t > 0)
    if nz.any():
        ap[nz] = terms[nz].sum(axis=1) / t[nz]
    return float(ap[emask].sum())


# ======================================================================
# Sanity helpers
# ======================================================================
def table_matrix(users, off, flat_items):
    """(N, KN) int32 matrix (-1 pad) from table-order list column."""
    N = len(users)
    lens = (off[1:] - off[:-1]).astype(np.int64)
    tot = int(lens.sum())
    # row-start offsets are off[:-1] (N of them), NOT off (N+1)
    idx = (np.repeat(off[:-1], lens)
           + (np.arange(tot, dtype=np.int64)
              - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]),
                          lens)))
    pm = np.full(N * KN, -1, dtype=np.int32)
    m_rep = np.repeat(np.arange(N, dtype=np.int64), lens)
    k_rep = (np.arange(tot, dtype=np.int64)
             - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]), lens))
    pm[m_rep * KN + k_rep] = flat_items[idx].astype(np.int32)
    return pm.reshape(N, KN)


def set_match_rows(a, b):
    """Row-wise SET equality of two (N, W) int32 matrices (-1 pad)."""
    def uniqpad(x):
        xs = np.sort(x, axis=1)
        keep = np.ones_like(xs, dtype=bool)
        keep[:, 1:] = xs[:, 1:] != xs[:, :-1]
        keep &= xs != -1
        c = keep.sum(axis=1)
        m = np.maximum(c, 1)
        pos = np.where(keep, np.cumsum(keep, axis=1) - 1,
                       m[:, None] - 1)
        out = np.full(x.shape, -1, dtype=np.int32)
        out[np.arange(x.shape[0])[:, None], pos] = xs
        return out
    return (uniqpad(a) == uniqpad(b)).all(axis=1)


def novel_order_stats(port_items, port_scores, saved_items, saved_scores):
    """Row-wise comparison of ported top-15 vs SAVED als_novel rows.

    The saved order is the production window/collect_list order:
    score-descending EXCEPT for a characterized execution artifact —
    572 / 2,665,624 saved rows (0.0215%) have exactly one inversion,
    at slot 13->14: the unique max (or a max-tie member) sits in the
    LAST slot while slots 0..13 are strictly descending (probe
    2026-12-06, /tmp/opencode/e1_bad_rows.csv; production code has no
    orderBy(rank) before collect_list — ALSModelPipeline.py:92).  The
    CONTENT (the 15 (item, score) pairs) defines the recommendation;
    the saved order anomaly is intrinsic to that checkpoint and not
    reproducible deterministically.

    Score comparisons allow SCORE_TOL4 (one round-4 tick): see the
    SCORE_TOL4 definition for the ulp-straddle rationale.

    Returns dict of row-aligned boolean masks:
      pos_top1       port slot 0 == saved slot 0
      score_multiset sorted 4-dec score lists agree within SCORE_TOL4
      item_multiset  sorted item lists equal
      top1_value     port top-1 score within SCORE_TOL4 of saved max
      saved_bad      saved row matches the 572-row signature
      explained      port top-1 item appears in a saved max-score slot
                     (explains every legitimate pos_top1 mismatch)
    """
    ps = round4(port_scores)
    rs = round4(saved_scores)
    sp = np.sort(ps, axis=1)
    sr = np.sort(rs, axis=1)
    pos_top1 = port_items[:, 0] == saved_items[:, 0]
    score_multiset = (np.abs(sp - sr) <= SCORE_TOL4).all(axis=1)
    item_multiset = (np.sort(port_items, axis=1)
                     == np.sort(saved_items, axis=1)).all(axis=1)
    amax = rs.max(axis=1)
    top1_value = np.abs(ps[:, 0] - amax) <= SCORE_TOL4
    saved_bad = ((np.diff(rs[:, :14], axis=1) <= 1e-12).all(axis=1)
                 & (rs[:, 13] < rs[:, 14] - 1e-12))
    is_max = rs >= (amax[:, None] - SCORE_TOL4)
    eq = saved_items == port_items[:, 0][:, None]
    explained = np.where(eq, is_max, False).any(axis=1)
    return {"pos_top1": pos_top1, "score_multiset": score_multiset,
            "item_multiset": item_multiset, "top1_value": top1_value,
            "saved_bad": saved_bad, "explained": explained}


def _swap_span(pi, ps_, si, rs_):
    """Score span of the items swapped between two 15-slot rows.

    added   = port items absent from the saved row (multiset diff)
    removed = saved items absent from the port row
    span    = |max added port-score - min removed saved-score|
              (0.0 when the item multisets already agree).

    An exact-tie (or round-4-straddle) swap spans <= SCORE_TOL4; a
    real selection bug (wrong item at the boundary, in EITHER
    direction) spans >= 1e-3.
    """
    a = Counter(int(x) for x in pi)
    b = Counter(int(x) for x in si)
    added, removed = a - b, b - a
    if not added or not removed:
        return 0.0
    a_sc = max(float(ps_[i]) for i, x in enumerate(pi) if int(x) in added)
    r_sc = min(float(rs_[j]) for j, x in enumerate(si) if int(x) in removed)
    return abs(a_sc - r_sc)


def eval_port(novel_users, novel_off, novel_items, D):
    """Unified eval (port of evaluate_model) on a novel table.
    eval set = novel users ∩ ground users ∩ apriori_raw users — the
    TRUE intersection (2,355,877), the set the ledger was computed on
    (scripts/t5_e0_local.py).  All members are train users (gt ⊆ train,
    asserted in build_indexes); verified here as a safety net."""
    s = np.intersect1d(np.intersect1d(novel_users, D["u_gt"]), D["u_ap"])
    M = len(s)
    assert membership(s, D["train_users"]).all(), \
        "eval set contains a non-train user (gt ⊆ train invariant broken)"
    row_n = table_row_map(novel_users)[s]
    row_g = D["gt_row_map"][s]
    assert (row_n >= 0).all() and (row_g >= 0).all()
    t = (D["gt_off"][row_g + 1] - D["gt_off"][row_g]).astype(np.int32)
    pm = _gather_rows(novel_users, novel_off, novel_items, s)
    H = item_grouped_pass(pm, s, D["inv_truth"])
    dedup = dedup_hits_from_H(H, pm)
    h15 = H.sum(axis=1).astype(np.float64)
    P = float(h15.mean()) / KN
    nz = t > 0
    R = float((dedup[nz] / t[nz]).mean()) if nz.any() else 0.0
    Cmat = np.cumsum(H.astype(np.float64), axis=1)
    ranks = np.arange(1, KN + 1, dtype=np.float64)[None, :]
    terms = np.where(H > 0, Cmat / ranks, 0.0)
    ap = np.zeros(M, dtype=np.float64)
    if nz.any():
        ap[nz] = terms[nz].sum(axis=1) / t[nz]
    return {"M": M, "P": P, "R": R, "MAP": float(ap.mean()),
            "n_empty_truth": int((t == 0).sum())}


def _gather_rows(users, off, flat_items, s):
    """Rows of the table for user set s (table NOT sorted by user)."""
    row = table_row_map(users)[s]
    lens = (off[row + 1] - off[row]).astype(np.int64)
    tot = int(lens.sum())
    idx = (np.repeat(off[row], lens)
           + (np.arange(tot, dtype=np.int64)
              - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]),
                          lens)))
    pm = np.full(len(s) * KN, -1, dtype=np.int32)
    m_rep = np.repeat(np.arange(len(s), dtype=np.int64), lens)
    k_rep = (np.arange(tot, dtype=np.int64)
             - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]), lens))
    pm[m_rep * KN + k_rep] = flat_items[idx].astype(np.int32)
    return pm.reshape(len(s), KN)


# ======================================================================
# Factor product (ALL raw users), top-DEEP per user
# ======================================================================
def factor_product(D):
    banner(f"PHASE 4: FACTOR PRODUCT (float32, chunk {CHUNK_PROD}, "
           f"top-{DEEP}/user over all {D['n_users']:,} users)")
    N = D["n_users"]
    UF, IT_T = D["UF_s"], D["IT_T"]
    it_ids_s, row_uf = D["it_ids_s"], D["row_uf"]
    row_ar_all = D["row_ar"][D["all_users"]]
    saved_first = D["ar_items"][D["ar_off"][row_ar_all]]
    # rating-dot guard (E0-verified oracle): sampled saved top-12 ratings
    # == float32 factor dots within 1e-5
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(N, size=min(200, N), replace=False))
    n_rd = n_rm = 0
    for i in sample:
        b0 = D["ar_off"][row_ar_all[i]]
        for k in range(12):
            p = b0 + k
            itab = int(D["ar_items"][p])
            jf = int(np.searchsorted(it_ids_s, itab))
            if jf >= len(it_ids_s) or it_ids_s[jf] != itab:
                raise RuntimeError(f"saved rec item {itab} has no factors")
            d32 = float(np.dot(UF[row_uf[i]], IT_T[:, jf]))
            n_rd += 1
            n_rm += int(abs(d32 - D["ar_rats"][p]) < 1e-5)
    print(f"  rating-dot guard: {n_rm}/{n_rd} saved top-12 ratings == "
          f"float32 factor dot (<1e-5) on {len(sample)} sampled users",
          flush=True)
    assert n_rm == n_rd, "rating-dot guard failed — stopping"
    deep = np.empty((N, DEEP), dtype=np.int32)
    deep_sc = np.empty((N, DEEP), dtype=np.float32)
    top1_ok = top1_tot = 0
    t0 = time.time()
    for i0 in range(0, N, CHUNK_PROD):
        i1 = min(i0 + CHUNK_PROD, N)
        S = UF[row_uf[i0:i1]] @ IT_T          # (C, n_factors) float32
        part = np.argpartition(S, -DEEP, axis=1)[:, -DEEP:]
        sc = np.take_along_axis(S, part, axis=1)
        del S
        ord_ = np.lexsort((part, -sc))        # (-score, itemIndex)
        topk = it_ids_s[np.take_along_axis(part, ord_, axis=1)].astype(np.int32)
        deep[i0:i1] = topk
        deep_sc[i0:i1] = np.take_along_axis(sc, ord_, axis=1)
        del part, sc, ord_
        ok = topk[:, 0] == saved_first[i0:i1]
        top1_ok += int(ok.sum())
        top1_tot += int(ok.shape[0])
        if (i1 // CHUNK_PROD) % 10 == 0:
            print(f"  [product] users {i1:,}/{N:,} "
                  f"({i1 / N:.1%}) elapsed {(time.time() - t0) / 60:.1f} min",
                  flush=True)
    top1_rate = top1_ok / top1_tot if top1_tot else 0.0
    print(f"  top-1 match vs saved raw: {top1_ok:,}/{top1_tot:,} "
          f"= {top1_rate:.4%} (guard >= {TOP1_GUARD:.2%})", flush=True)
    assert top1_rate >= TOP1_GUARD, \
        "regenerated top-1 diverges from saved raw — stopping, no writes"
    print(f"  [product] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return deep, deep_sc, top1_rate


# ======================================================================
# Ported post-processing over the full user set, chunked
# ======================================================================
def run_port(pool_items, pool_scores_f32, D, hist_mask, inv_log10,
             meta_rows_by_ix, d_arr, tag):
    """pool_scores_f32: (N, K) float32 als_rating (view or array); cast to
    float64 per chunk (Spark double arithmetic)."""
    N = D["n_users"]
    users_all = D["all_users"]
    items15 = np.empty((N, KN), dtype=np.int32)
    scores15 = np.empty((N, KN), dtype=np.float64)
    acc = KPIAcc(D["n_items"])
    t0 = time.time()
    for i0 in range(0, N, CHUNK_POST):
        i1 = min(i0 + CHUNK_POST, N)
        ch = postprocess_chunk(users_all[i0:i1], pool_items[i0:i1],
                               pool_scores_f32[i0:i1].astype(np.float64),
                               D, hist_mask, inv_log10,
                               meta_rows_by_ix, d_arr, tag)
        items15[i0:i1] = ch["items15"]
        scores15[i0:i1] = ch["scores15"]
        acc.add(ch, pool_items[i0:i1], D)
        del ch
    print(f"  [{tag}] full port done in {(time.time() - t0) / 60:.1f} min",
          flush=True)
    return items15, scores15, acc


# ======================================================================
# SMOKE — sample-scale port verification (stage "smoke")
# ======================================================================
SMOKE_N = 4_000           # sample users (mission: ~2-5k)
SMOKE_SEED = 20261206
SMOKE_BRUTE = 200         # brute-force slice size
FULL_DUP_N = 96_217        # saved als_novel users with >=1 dup slot
FULL_DUP_RATE = FULL_DUP_N / 2_665_624   # ~3.61%


def brute_force_user(raw_items, raw_ratings, watched_set, uc10,
                     meta_rows_by_ix, id_genre):
    """Pure-Python reimplementation of
    _generate_novel_recommendations for ONE user (independent of the
    vectorized port: no numpy indexing, plain sets/lists).

    Overlap uses SET semantics exactly like Spark array_intersect —
    catalog-audited safe: zero null Genres elements, zero within-row
    trimmed duplicates, zero empty-after-trim (probe 2026-12-06).
    Deterministic tie-break: (final desc, item asc, meta-row asc).
    Returns (items15, scores15_r4) lists, length <= 15.
    """
    hist = set()
    for it in watched_set:
        for gl in meta_rows_by_ix.get(it, ()):
            hist.update(id_genre[g] for g in gl)
    slots = []
    for pos, it in enumerate(raw_items):
        if it in watched_set:
            continue
        base = float(raw_ratings[pos]) / np.log10(uc10[it])
        rows = meta_rows_by_ix.get(it)
        if not rows:
            slots.append((base, it, 0))
        else:
            for s, gl in enumerate(rows):
                gset = {id_genre[g] for g in gl}
                ov = len(gset & hist)
                slots.append((base * (1.0 + 0.15 * ov), it, s))
    slots.sort(key=lambda t: (-t[0], t[1], t[2]))
    top = slots[:15]
    return [t[1] for t in top], [round4(t[0]) for t in top]


def watched_of(u, D):
    """Watched distinct items for one global user (wu/wi sorted by
    (user, item); train has zero duplicate (u,i) pairs — verified)."""
    lo = np.searchsorted(D["wu"], u)
    hi = np.searchsorted(D["wu"], u + 1)
    return D["wi"][lo:hi]


def run_smoke(D, hist_mask, inv_log10, meta_rows_by_ix, d_arr, genre_ids):
    banner(f"SMOKE: sample-scale port verification ({SMOKE_N} users, "
           f"seed {SMOKE_SEED})")
    t0 = time.time()
    all_users = D["all_users"]
    rng_s = np.random.default_rng(SMOKE_SEED)
    sample = np.sort(rng_s.choice(all_users, SMOKE_N, replace=False))
    print(f"  sample users: {len(sample):,} "
          f"(min {int(sample.min()):,} .. max {int(sample.max()):,})",
          flush=True)

    rows = []
    gate = []

    def check(name, ok, detail, target="PASS"):
        gate.append(bool(ok))
        rows.append([name, detail, target, "PASS" if ok else "FAIL"])
        print(f"  [{name}] {detail} (target {target}) -> "
              f"{'PASS' if ok else 'FAIL'}", flush=True)

    # ---------------- S1: k=100 port on the sample ----------------
    row_ar_s = D["row_ar"][sample]
    b0_all = D["ar_off"][row_ar_s]
    p_items = np.empty((SMOKE_N, 100), dtype=np.int32)
    p_sc = np.empty((SMOKE_N, 100), dtype=np.float32)
    for k in range(100):
        p_items[:, k] = D["ar_items"][b0_all + k]
        p_sc[:, k] = D["ar_rats"][b0_all + k]
    ch = postprocess_chunk(sample, p_items, p_sc.astype(np.float64),
                           D, hist_mask, inv_log10, meta_rows_by_ix,
                           d_arr, "smoke-k100")
    items15 = ch["items15"]
    scores15 = ch["scores15"]
    check("pool_min_kept_ge_15", int(ch["pool_sizes"].min()) >= 15,
          f"min kept pool = {int(ch['pool_sizes'].min())}")

    # saved als_novel rows for the sample (items + scores, table order)
    row_n = table_row_map(D["an_users"])[sample]
    assert (row_n >= 0).all(), \
        "smoke sample has a user missing from saved als_novel"
    saved_s_mat = table_matrix(D["an_users"], D["an_off"],
                               D["an_items"])[row_n]
    saved_s_sc = D["an_scores"].reshape(-1, KN)[row_n]
    st = novel_order_stats(items15, scores15, saved_s_mat, saved_s_sc)

    # S1 gates (ORDER-AWARE).  The saved order is the production window
    # order — score-descending EXCEPT 572/2,665,624 rows (0.0215%)
    # with one 13->14 inversion (probe 2026-12-06) — so positional
    # top-1 is NOT an identity check (upper bound 99.9785%).  Gates:
    #   (a) content: the 15 (item, score) multisets agree — scores
    #       exact within one round-4 tick (n_sm_mm == 0); item
    #       mismatches, if any, must be tie/straddle swaps
    #       (swap span <= SCORE_TOL4);
    #   (b) the port top-1 is the saved row's max-score item;
    #   (c) EVERY positional top-1 mismatch is explained by the saved
    #       row's order anomaly or a top tie (the port top-1 item
    #       sits in a saved max-score slot).
    pos = float(st["pos_top1"].mean())
    mm = float(st["item_multiset"].mean())
    sm = float(st["score_multiset"].mean())
    tv = float(st["top1_value"].mean())
    n_bad_saved = int(st["saved_bad"].sum())
    n_pos_mm = int((~st["pos_top1"]).sum())
    n_unexpl = int(((~st["pos_top1"]) & ~st["explained"]).sum())
    n_sm_mm = int((~st["score_multiset"]).sum())
    n_im_mm = int((~st["item_multiset"]).sum())
    n_swap_ok = 0
    swap_bad = []
    for r in np.flatnonzero(~st["item_multiset"]):
        span = _swap_span(items15[r], round4(scores15[r]),
                          saved_s_mat[r], round4(saved_s_sc[r]))
        n_swap_ok += int(span <= SCORE_TOL4)
        if span > SCORE_TOL4 and len(swap_bad) < 3:
            swap_bad.append((int(sample[r]), f"span={span:.2e}"))
    check("s1_content_multiset_ge_9999",
          mm >= TOP1_GUARD and n_im_mm == n_swap_ok,
          f"item multiset {mm:.4%} ({n_im_mm} mismatches, {n_swap_ok} "
          f"tie/straddle swaps) | score multiset within one tick: "
          f"{sm:.4%} ({n_sm_mm} mismatches)"
          + (f" | {swap_bad}" if swap_bad else ""),
          f">= {TOP1_GUARD:.2%}; item mismatches must be tie swaps")
    check("s1_scores_within_one_tick", n_sm_mm == 0,
          f"score multiset within {SCORE_TOL4:.0e} (round-4 tick) on "
          f"{SMOKE_N - n_sm_mm}/{SMOKE_N} users", "100%")
    check("s1_top1_value_ge_9999", tv >= TOP1_GUARD,
          f"port top-1 score == saved row max on {tv:.4%} of users "
          f"(tol {SCORE_TOL4:.0e})", f">= {TOP1_GUARD:.2%}")
    check("s1_top1_mismatches_explained", n_unexpl == 0,
          f"positional top-1 {pos:.4%} ({n_pos_mm} mismatches of "
          f"{SMOKE_N}, all explained by saved order anomaly or top "
          f"tie); sample saved-order anomalies {n_bad_saved}/{SMOKE_N} "
          f"= {n_bad_saved / SMOKE_N:.4%} (full-scale 0.0215%)",
          "0 unexplained positional mismatches")
    rows.append(["s1_top1_positional_match", f"{pos:.4%}", "ref", "-"])
    rows.append(["s1_multiset_match_ref", f"{mm:.4%}", "ref", "-"])
    rows.append(["s1_score_multiset_match_ref", f"{sm:.4%}", "ref", "-"])
    rows.append(["s1_saved_order_anomalies_sample", str(n_bad_saved),
                 "ref (full-scale 572)", "-"])

    # ---------------- S2: duplicate-slot mechanism ----------------
    # user-level rate vs the full-scale user-level rate (96,217 /
    # 2,665,624 = 3.61% on the saved table); pair-level counts are
    # reported (full-scale: 128,647 pairs, 428,396 dup-group slots).
    p_du, p_dp, p_ds, p_md, p_di = dup_stats(items15)
    s_du_m, s_dp_m, s_ds_m, s_md_m, s_di_m = dup_stats(saved_s_mat)
    rate = p_du / SMOKE_N
    sigma = float(np.sqrt(FULL_DUP_RATE * (1 - FULL_DUP_RATE) / SMOKE_N))
    check("s2_dup_rate_within_4sigma", abs(rate - FULL_DUP_RATE) <= 4 * sigma,
          f"sample {p_du}/{SMOKE_N} = {rate:.4%} vs full "
          f"{FULL_DUP_RATE:.4%} (+/-4 sigma = {4 * sigma:.4%})",
          f"{FULL_DUP_RATE - 4 * sigma:.4%}..{FULL_DUP_RATE + 4 * sigma:.4%}")
    fanout = set(int(j) for j in np.flatnonzero(d_arr >= 2))
    check("s2_dup_items_are_fanout", (p_di <= fanout) and (s_di_m <= fanout),
          f"ported dup items {len(p_di)}, saved dup items {len(s_di_m)}; "
          f"all have >=2 distinct catalog meta rows",
          "subset of fan-out items")
    rows.append(["s2_saved_sample_dup_users", str(s_du_m), "ref", "-"])
    rows.append(["s2_saved_sample_dup_pairs", str(s_dp_m), "ref", "-"])
    rows.append(["s2_saved_sample_dup_slots", str(s_ds_m), "ref", "-"])
    rows.append(["s2_ported_sample_dup_users", str(p_du), "ref", "-"])
    rows.append(["s2_ported_sample_dup_pairs", str(p_dp), "ref", "-"])
    rows.append(["s2_ported_sample_dup_slots", str(p_ds), "ref", "-"])
    rows.append(["s2_ported_max_dup", str(p_md), "ref", "-"])
    rows.append(["s2_dup_item_overlap_port_vs_saved",
                 f"{len(p_di & s_di_m)}/{max(len(p_di), len(s_di_m))}",
                 "ref", "-"])

    # ---------------- S3: brute-force recompute on a slice ----------------
    assert (items15 > -1).all(), "smoke sample has a <15-kept user"
    srt = np.sort(items15, axis=1)
    per_user_dup = (srt[:, 1:] == srt[:, :-1]).any(axis=1)
    dup_idx = np.flatnonzero(per_user_dup)
    nondup_idx = np.flatnonzero(~per_user_dup)
    rng_bf = np.random.default_rng(SMOKE_SEED + 1)
    take = min(len(dup_idx), SMOKE_BRUTE)
    slice_local = np.concatenate([
        rng_bf.choice(dup_idx, size=take, replace=False),
        rng_bf.choice(nondup_idx, size=SMOKE_BRUTE - take, replace=False)])
    id_genre = {v: k for k, v in genre_ids.items()}
    n_exact = 0
    first_mism = None
    for r in slice_local:
        u = int(sample[r])
        wset = set(int(x) for x in watched_of(u, D))
        bf_i, bf_s = brute_force_user(
            [int(x) for x in p_items[r]], p_sc[r], wset, D["uc10"],
            meta_rows_by_ix, id_genre)
        port_i = [int(x) for x in items15[r]]
        port_s = [float(x) for x in round4(scores15[r])]
        if bf_i == port_i and bf_s == port_s:
            n_exact += 1
        elif first_mism is None:
            first_mism = (u, bf_i[:4], port_i[:4], bf_s[:4], port_s[:4])
    check("s3_brute_force_exact", n_exact == len(slice_local),
          f"{n_exact}/{len(slice_local)} users exact (items + round4 "
          f"scores; slice = {take} dup users + {SMOKE_BRUTE - take} "
          f"random)" + (f" | first mismatch: {first_mism}"
                        if first_mism else ""),
          "100%")

    # ---------------- S4: mini factor product on the sample -------------
    pos_a = np.searchsorted(all_users, sample)
    S = D["UF_s"][D["row_uf"][pos_a]] @ D["IT_T"]
    part = np.argpartition(S, -1000, axis=1)[:, -1000:]
    sc = np.take_along_axis(S, part, axis=1)
    del S
    ord_ = np.lexsort((part, -sc))
    top1000 = D["it_ids_s"][np.take_along_axis(part, ord_, axis=1)]
    sc_sorted = np.take_along_axis(sc, ord_, axis=1)
    del part, sc, ord_
    check("s4_top1000_nondecreasing",
          bool((np.diff(sc_sorted, axis=1) <= 0).all()),
          "top-1000 score list non-increasing per user (k=300/500 are "
          "exact prefixes of the same list)", "all rows")
    deep100 = top1000[:, :100]
    top1d = float((deep100[:, 0] == p_items[:, 0]).mean())
    set100 = float(set_match_rows(deep100, p_items).mean())
    check("s4_top100_slice_top1", top1d >= TOP1_GUARD,
          f"regen top-100 top-1 vs saved raw: {top1d:.4%} "
          f"(set match {set100:.4%}; near-tie order intrinsically "
          f"non-deterministic)", f">= {TOP1_GUARD:.2%}")
    rng_dot = np.random.default_rng(SMOKE_SEED + 2)
    rs = rng_dot.choice(SMOKE_N, size=200, replace=False)
    n_rd = n_rm = 0
    for i in rs:
        b0 = int(b0_all[i])
        for k in range(12):
            itab = int(D["ar_items"][b0 + k])
            jf = int(np.searchsorted(D["it_ids_s"], itab))
            assert jf < len(D["it_ids_s"]) and D["it_ids_s"][jf] == itab, \
                f"saved rec item {itab} has no factors"
            d32 = float(np.dot(D["UF_s"][D["row_uf"][pos_a[i]]],
                               D["IT_T"][:, jf]))
            n_rd += 1
            n_rm += int(abs(d32 - D["ar_rats"][b0 + k]) < 1e-5)
    check("s4_rating_dot_guard", n_rm == n_rd,
          f"{n_rm}/{n_rd} saved top-12 ratings == float32 factor dot "
          f"(<1e-5) on 200 sampled users", "100%")
    del top1000, sc_sorted

    write_csv(f"{REPORT_DIR}/e1_smoke.csv",
              ["check", "detail", "target", "status"], rows)
    if all(gate):
        print(f"\n  SMOKE PASS in {(time.time() - t0) / 60:.1f} min — "
              f"port verified on sample; safe to run full.", flush=True)
        print("SMOKE_COMPLETE")
        return
    print("\n  SMOKE FAIL — fixing required before any full run / GCS "
          "write.", flush=True)
    sys.exit(1)


# ======================================================================
# GCS writes (only allowed writes) + read-back verify
# ======================================================================
def write_gcs_table(k, users, items15, scores15):
    local_dir = f"{LOCAL_GCS}/als_t5_e1_k{k}"
    gcs_dir = f"{GCS_ROOT}/als_t5_e1_k{k}"
    fname = f"part-00000-e1k{k}.parquet"
    out = gsutil(["ls", f"{gcs_dir}/"], check=False)
    if ".parquet" in out:
        # E1_REUSE_GCS=1: existing table is byte-identical to what this run
        # recomputed (deterministic pipeline) -> verify md5, skip upload.
        if os.environ.get("E1_REUSE_GCS") == "1":
            remote = gsutil(["ls", f"{gcs_dir}/{fname}"])
            if fname not in remote:
                raise RuntimeError(
                    f"{gcs_dir} has parquet objects but not {fname} — "
                    "cannot reuse")
        else:
            raise RuntimeError(f"{gcs_dir} already contains parquet objects — "
                               "refusing to overwrite (backup required)")
    os.makedirs(local_dir, exist_ok=True)
    # variable-width rows exactly as production emits them: a user with
    # fewer than 15 kept items gets a shorter list; a user with 0 kept
    # items would have NO row in production (asserted absent upstream,
    # n_zero_pool == 0)
    valid = items15 > -1
    nslot = valid.sum(axis=1).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(nslot)]).astype(np.int32)
    flat_i = items15[valid].astype(np.int32)
    flat_s = round4(scores15[valid]).astype(np.float64)
    assert int(off[-1]) == len(flat_i) == int(valid.sum())
    tbl = pa.table({
        "userIndex": pa.array(users, type=pa.int32()),
        "predicted_items": pa.ListArray.from_arrays(
            pa.array(off, type=pa.int32()),
            pa.array(flat_i, type=pa.int32())),
        "genre_scores": pa.ListArray.from_arrays(
            pa.array(off, type=pa.int32()),
            pa.array(flat_s, type=pa.float64())),
    })
    f = os.path.join(local_dir, f"part-00000-e1k{k}.parquet")
    pq.write_table(tbl, f, compression="snappy")
    md5 = md5_file(f)
    if os.environ.get("E1_REUSE_GCS") == "1":
        meta = gsutil(["ls", "-L", f"{gcs_dir}/{fname}"])
        m = re.search(r"Hash \(md5\):\s*(\S+)", meta)
        assert m, f"no 'Hash (md5)' in ls -L for {gcs_dir}/{fname}"
        remote_md5 = base64.b64decode(m.group(1)).hex()
        assert remote_md5 == md5, (
            f"GCS {gcs_dir}/{fname} md5 {remote_md5} != recomputed {md5} "
            "— tables differ; refusing silent reuse")
        print(f"  [gcs] k={k}: REUSE verified — local {f} (md5 {md5}) "
              f"== {gcs_dir}/{fname} (no upload)", flush=True)
        return f, md5
    gsutil(["cp", f, f"{gcs_dir}/"])
    print(f"  [gcs] k={k}: wrote {f} (md5 {md5}) -> {gcs_dir}/", flush=True)
    return f, md5


def verify_gcs_table(k, users, items15, scores15):
    gcs_dir = f"{GCS_ROOT}/als_t5_e1_k{k}"
    local = f"{LOCAL_GCS}/verify_k{k}.parquet"
    gsutil(["cp", f"{gcs_dir}/part-00000-e1k{k}.parquet", local])
    t = pq.read_table(local)
    assert t.num_rows == len(users), "row count mismatch on read-back"
    assert t.column_names == ["userIndex", "predicted_items", "genre_scores"]
    assert t.schema.field("userIndex").type == pa.int32()
    assert t.schema.field("predicted_items").type == pa.list_(pa.int32())
    assert t.schema.field("genre_scores").type == pa.list_(pa.float64())
    u = t["userIndex"].to_numpy()
    pi_off, pi_flat = list_col(t, "predicted_items")
    gs_off, gs_flat = list_col(t, "genre_scores")
    valid = items15 > -1
    nslot = valid.sum(axis=1).astype(np.int64)
    exp_off = np.concatenate([[0], np.cumsum(nslot)])
    assert len(u) == len(users)
    assert (pi_off == exp_off).all() and (gs_off == exp_off).all() \
        , "row widths mismatch on read-back"
    assert (u == users).all(), "row order mismatch on read-back"
    assert (pi_flat == items15[valid].astype(np.int32)).all(), \
        "items mismatch on read-back"
    assert np.array_equal(gs_flat,
                          round4(scores15[valid]).astype(np.float64)) \
        , "scores mismatch on read-back"
    os.remove(local)
    print(f"  [gcs] k={k}: read-back verified (rows {len(users):,}, "
          f"schema exact, bytes match)", flush=True)


# ======================================================================
# Report
# ======================================================================
def catalog_provenance():
    lines = []
    for f in ("enriched_tv.parquet", "enriched_movie.parquet"):
        p = os.path.join(CATALOG, f)
        st = os.stat(p)
        mt = time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))
        lines.append(f"{f}: {st.st_size / 2**20:.1f} MiB, local mtime {mt}, "
                     f"md5 {md5_file(p)}")
    return lines


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "full"
    assert stage in ("smoke", "sanity", "full"), \
        "stage must be smoke|sanity|full"
    t_start = time.time()
    banner(f"T5 E1 / J2 — k_raw SWEEP (300/500/1000) ON EXISTING ALS MODEL "
           f"— DETERMINISTIC LOCAL, STAGE={stage}")
    print(f"mirror = {MIRROR} (byte-exact gsutil copies, md5-verified "
          f"2026-12-04; provenance: {REPORT_DIR}/e0_mirror_provenance.txt)")
    print(f"catalog = {CATALOG} (gs://wynk-ml-workspace/projects/"
          f"xstream_nlu/catalog-db/2026-12-01 — the partition of the 12-01 "
          f"data build: db_path + base_date_str per "
          f"utils/dataPipeline.prepare_features_and_metadata, "
          f"utils/config.py)", flush=True)

    # ---------------- PHASES 0-2 ----------------
    D = load_mirror()
    distinct, genre_ids, G = load_catalog()
    meta_rows_by_ix, d_arr = build_meta_structures(
        distinct, genre_ids, D["n_items"], D["id_to_ix"])
    inv_log10, uc10, n_filled = build_inv_log10(
        D["n_items"], D["id_to_ix"], D["pop_ids"], D["pop_uc"])
    D["uc10"] = uc10
    print(f"  popularity penalty: {D['n_null_uc']} null user_count "
          f"(fillna 1.0)", flush=True)
    build_indexes(D)
    n_users_max = int(D["all_users"].max()) + 1
    hist_mask = build_hist_genres(meta_rows_by_ix, D["inv_watched"], G,
                                  n_users_max)

    if stage == "smoke":
        run_smoke(D, hist_mask, inv_log10, meta_rows_by_ix, d_arr,
                  genre_ids)
        return

    # ---------------- PHASE 3: k_raw=100 sanity port + gate ----------------
    banner("PHASE 3: PORTED k_raw=100 (SAVED raw recs) + SANITY GATE")
    row_ar_all = D["row_ar"][D["all_users"]]
    p100_items = np.empty((D["n_users"], 100), dtype=np.int32)
    p100_scores = np.empty((D["n_users"], 100), dtype=np.float32)
    for k in range(100):
        p100_items[:, k] = D["ar_items"][D["ar_off"][row_ar_all] + k]
        p100_scores[:, k] = D["ar_rats"][D["ar_off"][row_ar_all] + k]
    items15_100, scores15_100, acc100 = run_port(
        p100_items, p100_scores, D, hist_mask, inv_log10, meta_rows_by_ix,
        d_arr, "k100-port")
    del p100_items, p100_scores

    # saved table stats + order-aware comparisons.  The saved order is
    # the production window order with a 572-row 13->14 inversion
    # artifact, so positional top-1 is REPORTED, not gated; content
    # (multisets), scores (one-tick), value (top-1 is saved max-score
    # item) and explanation (every positional mismatch) are gated.
    saved_mat = table_matrix(D["an_users"], D["an_off"], D["an_items"])
    s_du, s_dp, s_ds, s_md, s_di = dup_stats(saved_mat)
    s = np.intersect1d(D["all_users"], D["an_users"])
    row_n = table_row_map(D["an_users"])[s]
    saved_sc = D["an_scores"].reshape(-1, KN)[row_n]
    port_rows = np.searchsorted(D["all_users"], s)
    port_mat = items15_100[port_rows]
    port_sc = scores15_100[port_rows]
    saved_mat_s = saved_mat[row_n]
    st = novel_order_stats(port_mat, port_sc, saved_mat_s, saved_sc)
    top1_match = float(st["pos_top1"].mean())
    multiset_match = float(st["item_multiset"].mean())
    score_multiset_match = float(st["score_multiset"].mean())
    top1_value_match = float(st["top1_value"].mean())
    n_bad_saved = int(st["saved_bad"].sum())
    n_unexpl = int(((~st["pos_top1"]) & ~st["explained"]).sum())
    n_sm_mm = int((~st["score_multiset"]).sum())
    n_im_mm = int((~st["item_multiset"]).sum())
    mm_idx = np.flatnonzero(~st["item_multiset"])
    n_swap_ok = 0
    swap_bad = []
    for r in mm_idx[:200]:
        span = _swap_span(port_mat[r], round4(port_sc[r]),
                          saved_mat_s[r], round4(saved_sc[r]))
        n_swap_ok += int(span <= SCORE_TOL4)
        if span > SCORE_TOL4 and len(swap_bad) < 3:
            swap_bad.append((int(s[r]), f"span={span:.2e}"))
    if len(mm_idx) > 200:
        swap_bad.append((f"{len(mm_idx)} item mismatches",
                         "span check covered first 200 only"))

    ev = eval_port(D["all_users"],
                   np.arange(D["n_users"] + 1, dtype=np.int64) * KN,
                   items15_100.reshape(-1), D)
    # coverage@raw over the saved raw table (ledger metric)
    cov_raw_100 = float(np.isin(np.unique(D["ar_items"]),
                                np.arange(D["n_items"])).sum()) / D["n_items"]

    print(f"  ported k=100 users: {D['n_users']:,} | saved als_novel: "
          f"{len(D['an_users']):,} | common: {len(s):,}")
    print(f"  saved-table dup slots: users={s_du:,} pairs={s_dp:,} "
          f"slots={s_ds:,} "
          f"max={s_md} distinct_items={len(s_di)}")
    a100 = acc100.finish()
    print(f"  ported-table dup slots: users={a100['dup_users']:,} "
          f"pairs={a100['dup_pairs']:,} "
          f"slots={a100['dup_slots']:,} max={a100['maxdup']} "
          f"distinct_items={a100['n_dup_items']}")
    print(f"  top-1 positional match vs saved als_novel: "
          f"{top1_match:.4%} (reference; saved order carries the "
          f"{n_bad_saved}-row 13->14 inversion artifact, "
          f"{n_bad_saved / max(1, len(s)):.4%} of common users)")
    print(f"  top-1 value match (port top-1 is saved max-score item): "
          f"{top1_value_match:.4%} (guard >= {TOP1_GUARD:.2%})")
    print(f"  item multiset match: {multiset_match:.4%} "
          f"(guard >= {TOP1_GUARD:.2%}; {n_im_mm} mismatches, "
          f"{n_swap_ok} tie-swaps) | score multiset within one tick: "
          f"{score_multiset_match:.4%} (guard 100%; {n_sm_mm} "
          f"mismatches)")
    print(f"  unexplained positional top-1 mismatches: {n_unexpl} "
          f"(guard 0)" + (f" | {swap_bad}" if swap_bad else ""))
    print(f"  dup users: saved={s_du:,} ported={a100['dup_users']:,} "
          f"(guard {FULL_DUP_N:,} +/- 1%)")
    print(f"  eval set: {ev['M']:,} (expected {EXPECTED['eval_users']:,}); "
          f"empty truth: {ev['n_empty_truth']:,}")
    gate = []
    for name, val, target in (
        ("P@15", ev["P"], LEDGER_ALS["P"]),
        ("R@15", ev["R"], LEDGER_ALS["R"]),
        ("MAP", ev["MAP"], LEDGER_ALS["MAP"]),
    ):
        ok = abs(val - target) <= SANITY_TOL
        gate.append(ok)
        print(f"  [{name}] port={val:.6f} ledger={target:.4f} "
              f"diff={val - target:+.2e} -> {'PASS' if ok else 'FAIL'}",
              flush=True)
    print(f"  [cov@raw] saved raw table: {cov_raw_100:.4f} "
          f"(ledger {LEDGER_ALS['COV']:.4f})", flush=True)
    gate.append(abs(cov_raw_100 - LEDGER_ALS["COV"]) <= SANITY_TOL)
    gate.append(n_sm_mm == 0)
    gate.append(multiset_match >= TOP1_GUARD
                and len(mm_idx) <= 200 and n_im_mm == n_swap_ok)
    gate.append(top1_value_match >= TOP1_GUARD)
    gate.append(n_unexpl == 0)
    dup_tol = 0.01 * FULL_DUP_N
    gate.append(abs(s_du - FULL_DUP_N) <= dup_tol)
    gate.append(abs(a100["dup_users"] - FULL_DUP_N) <= dup_tol)
    gate.append(ev["M"] == EXPECTED["eval_users"])
    sanity_pass = all(gate)
    if not sanity_pass:
        print("  SANITY GATE FAILED — NO sweep, NO GCS writes. Stopping.",
              flush=True)
        sys.exit(1)
    print("  SANITY GATE PASS (content vs saved exact, ledger within "
          "5e-4, dups 96,217 +/-1%, eval set exact)", flush=True)
    sanity_rows = [
        ["top1_positional_match_vs_saved", f"{top1_match:.6%}",
         "ref (saved order carries 572-row 13->14 artifact; "
         "upper bound 99.9785%)", "-"],
        ["top1_value_match_vs_saved", f"{top1_value_match:.6%}",
         f">= {TOP1_GUARD:.2%}",
         "PASS" if top1_value_match >= TOP1_GUARD else "FAIL"],
        ["top1_mismatches_unexplained", str(n_unexpl), "0",
         "PASS" if n_unexpl == 0 else "FAIL"],
        ["multiset_match_vs_saved", f"{multiset_match:.6%}",
         f">= {TOP1_GUARD:.2%} (item mismatches only as tie-swaps)",
         "PASS" if multiset_match >= TOP1_GUARD
         and len(mm_idx) <= 200 and n_im_mm == n_swap_ok else "FAIL"],
        ["score_multiset_within_tick_vs_saved",
         f"{score_multiset_match:.6%}", "100%",
         "PASS" if n_sm_mm == 0 else "FAIL"],
        ["saved_order_anomaly_rows", str(n_bad_saved),
         "ref (full-scale probe: 572)", "-"],
        ["P@15_ported", f"{ev['P']:.6f}", f"{LEDGER_ALS['P']:.4f}",
         "PASS" if abs(ev['P'] - LEDGER_ALS['P']) <= SANITY_TOL else "FAIL"],
        ["R@15_ported", f"{ev['R']:.6f}", f"{LEDGER_ALS['R']:.4f}",
         "PASS" if abs(ev['R'] - LEDGER_ALS['R']) <= SANITY_TOL else "FAIL"],
        ["MAP_ported", f"{ev['MAP']:.6f}", f"{LEDGER_ALS['MAP']:.4f}",
         "PASS" if abs(ev['MAP'] - LEDGER_ALS['MAP']) <= SANITY_TOL else "FAIL"],
        ["coverage@raw_saved", f"{cov_raw_100:.6f}",
         f"{LEDGER_ALS['COV']:.4f}",
         "PASS" if abs(cov_raw_100 - LEDGER_ALS['COV']) <= SANITY_TOL else "FAIL"],
        ["eval_set_size", str(ev["M"]), str(EXPECTED["eval_users"]),
         "PASS" if ev["M"] == EXPECTED["eval_users"] else "FAIL"],
        ["saved_dup_users", str(s_du), f"{FULL_DUP_N} +/- 1%",
         "PASS" if abs(s_du - FULL_DUP_N) <= 0.01 * FULL_DUP_N
         else "FAIL"],
        ["ported_dup_users", str(a100["dup_users"]),
         f"{FULL_DUP_N} +/- 1%",
         "PASS" if abs(a100["dup_users"] - FULL_DUP_N)
         <= 0.01 * FULL_DUP_N else "FAIL"],
        ["saved_dup_pairs", str(s_dp), "ref (full-scale 128,647)", "-"],
        ["ported_dup_pairs", str(a100["dup_pairs"]),
         "ref (full-scale 128,647)", "-"],
        ["saved_dup_slots", str(s_ds), "ref", "-"],
        ["ported_dup_slots", str(a100["dup_slots"]), "ref", "-"],
        ["saved_dup_max", str(s_md), "ref", "-"],
        ["ported_dup_max", str(a100["maxdup"]), "ref", "-"],
        ["saved_dup_distinct_items", str(len(s_di)), "ref", "-"],
        ["ported_dup_distinct_items", str(a100["n_dup_items"]), "ref", "-"],
    ]
    if stage == "sanity":
        write_csv(f"{REPORT_DIR}/e1_sanity.csv",
                  ["metric", "value", "target", "status"], sanity_rows)
        print(f"  total wall: {(time.time() - t_start) / 60:.1f} min",
              flush=True)
        print("SANITY_STAGE_COMPLETE")
        return

    # ---------------- PHASE 4: factor product ----------------
    deep, deep_sc, prod_top1 = factor_product(D)

    # ---------------- PHASE 5: k-sweep + GCS + report ----------------
    banner("PHASE 5: k_raw SWEEP {300, 500, 1000} + GCS WRITES")
    sweep = {}
    gcs_files = {}
    for k in K_SWEEP:
        t_k = time.time()
        items15, scores15, acc = run_port(
            deep[:, :k], deep_sc[:, :k], D, hist_mask,
            inv_log10, meta_rows_by_ix, d_arr, f"k{k}")
        m = acc.finish()
        assert m["amnesia"] == 0, "amnesia QA failed — novelty filter leak"
        assert m["n_zero_pool"] == 0, "users with empty kept pool"
        m["lift"] = m["R"] / m["reach_pool"] if m["reach_pool"] > 0 else 0.0
        m["runtime_min"] = (time.time() - t_k) / 60
        sweep[k] = m
        users = D["all_users"]
        f, md5 = write_gcs_table(k, users, items15, scores15)
        verify_gcs_table(k, users, items15, scores15)
        gcs_files[k] = (f, md5)
        del items15, scores15
    del deep, deep_sc

    # ---------------- report ----------------
    banner("PHASE 6: REPORT")
    os.makedirs(REPORT_DIR, exist_ok=True)
    hdr = ["k_raw", "P@15", "R@15", "MAP", "dP_vs_prod", "dR_vs_prod",
           "dMAP_vs_prod", "dP_vs_ap", "dR_vs_ap", "dMAP_vs_ap",
           "cov@raw(k)", "cov@novel", "reach@15", "reach@100",
           "reach@k_raw", "in_pool_lift", "pool_p50", "pool_p90",
           "pool_mean", "dup_users", "dup_pairs", "dup_slots", "dup_max",
           "n_dup_items", "amnesia", "bad_format", "n_users", "n_eval",
           "runtime_min"]
    rows = []
    for k in K_SWEEP:
        m = sweep[k]
        rows.append([k, m["P"], m["R"], m["MAP"],
                     m["P"] - LEDGER_ALS["P"], m["R"] - LEDGER_ALS["R"],
                     m["MAP"] - LEDGER_ALS["MAP"],
                     m["P"] - LEDGER_AP["P"], m["R"] - LEDGER_AP["R"],
                     m["MAP"] - LEDGER_AP["MAP"],
                     m["cov_pool"] / D["n_items"],
                     m["cov_novel"] / D["n_items"],
                     m["reach15"], m["reach100"], m["reach_pool"],
                     m["lift"], m["pool_p50"], m["pool_p90"], m["pool_mean"],
                     m["dup_users"], m["dup_pairs"], m["dup_slots"],
                     m["maxdup"],
                     m["n_dup_items"], m["amnesia"], m["bad_format"],
                     D["n_users"], m["n_eval"], m["runtime_min"]])
    rows.append(["prod(k=100, saved)", LEDGER_ALS["P"], LEDGER_ALS["R"],
                 LEDGER_ALS["MAP"], 0.0, 0.0, 0.0,
                 LEDGER_ALS["P"] - LEDGER_AP["P"],
                 LEDGER_ALS["R"] - LEDGER_AP["R"],
                 LEDGER_ALS["MAP"] - LEDGER_AP["MAP"],
                 LEDGER_ALS["COV"], None, None, None, 0.2760, None,
                 None, None, None, s_du, s_dp, s_ds, s_md, len(s_di), 0, 0,
                 D["n_users"], ev["M"], None])
    rows.append(["apriori(bar)", LEDGER_AP["P"], LEDGER_AP["R"],
                 LEDGER_AP["MAP"],
                 LEDGER_AP["P"] - LEDGER_ALS["P"],
                 LEDGER_AP["R"] - LEDGER_ALS["R"],
                 LEDGER_AP["MAP"] - LEDGER_ALS["MAP"], 0.0, 0.0, 0.0,
                 LEDGER_AP["COV"], None, None, None, None, None,
                 None, None, None, None, None, None, None, None, None,
                 None, None, None, None])
    write_csv(f"{REPORT_DIR}/e1_sweep.csv", hdr, rows)
    write_csv(f"{REPORT_DIR}/e1_sanity.csv",
              ["metric", "value", "target", "status"], sanity_rows)

    best = max(K_SWEEP, key=lambda k: sweep[k]["R"])
    md = []
    md.append("# E1 / J2 — k_raw sweep {300, 500, 1000} on the existing ALS model\n")
    md.append(f"Run: {time.strftime('%Y-%m-%d %H:%M:%S')}, stage=full, "
              f"total wall {(time.time() - t_start) / 60:.1f} min. "
              f"Spark-free (pyarrow/numpy only); log /tmp/opencode/t5_e1_local.log.\n")
    md.append("## Provenance\n")
    md.append(f"- Mirror: `{MIRROR}` (byte-exact gsutil copies, md5-verified "
              f"2026-12-04; als_raw_recs GCS build 2026-12-02 06:45; see "
              f"{REPORT_DIR}/e0_mirror_provenance.txt)")
    for ln in catalog_provenance():
        md.append(f"- Catalog {CATALOG}: {ln}")
    md.append("- Catalog partition: `gs://wynk-ml-workspace/projects/"
              "xstream_nlu/catalog-db/2026-12-01/` (db_path + base_date_str "
              "per utils/config.py + utils/dataPipeline.prepare_features_and_metadata)")
    md.append("- ALS params (config): rank 50, alpha 10, reg 0.05, 15 iters, "
              "implicit, cold-start drop; k_novel 15; production k_raw 100")
    md.append("\n## Sanity gate (ported k_raw=100 vs saved als_novel / ledger)\n")
    for r in sanity_rows:
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    md.append(f"\nFactor product: rating-dot guard PASS; top-1 vs saved raw "
              f"{prod_top1:.4%} (guard >= 99.99%).\n")
    md.append("## Duplicate-slot fan-out (BUG #7 mechanism)\n")
    n_meta_rows_in_lookup = sum(len(v) for v in meta_rows_by_ix.values())
    md.append(f"Catalog 2026-12-01: {n_meta_rows_in_lookup:,} distinct "
              f"metadata rows over {len(meta_rows_by_ix):,} item_lookup "
              f"items; fan-out items (>=2 rows): "
              f"{int((d_arr >= 2).sum())}, max d={int(d_arr.max())} "
              f"(see PHASE 1 log). Mechanism: `item_lookup join metadata_df "
              f"(item_id, inner)` keeps one row per DISTINCT 4-tuple "
              f"(item_id, title, original_language, Genres-array), NOT per "
              f"item_id; the LEFT join in the genre-boost step then "
              f"multiplies candidate rows by d_i, and row_number() counts "
              f"the duplicates as separate slots. Port preserves this "
              f"exactly.\n")
    md.append("| table | dup users | dup pairs | dup slots | max | distinct items |")
    md.append("|---|---|---|---|---|---|")
    md.append(f"| saved als_novel | {s_du:,} | {s_dp:,} | {s_ds:,} | {s_md} | "
              f"{len(s_di)} |")
    for k in K_SWEEP:
        m = sweep[k]
        md.append(f"| port k={k} | {m['dup_users']:,} | "
                  f"{m['dup_pairs']:,} | {m['dup_slots']:,} | "
                  f"{m['maxdup']} | {m['n_dup_items']} |")
    md.append(f"\nPort k=100 vs saved: dup users {a100['dup_users']:,} vs "
              f"{s_du:,}.\n")
    md.append("## Per-k results (own eval set, unified eval semantics)\n")
    md.append("| k | P@15 | R@15 | MAP | dP(dR,dMAP) vs prod | dP(dR,dMAP) vs Apriori | "
              "cov@raw | cov@novel | reach@15/100/k | lift |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in K_SWEEP:
        m = sweep[k]
        md.append(f"| {k} | {m['P']:.4f} | {m['R']:.4f} | {m['MAP']:.4f} | "
                  f"{m['P'] - LEDGER_ALS['P']:+.4f} ({m['R'] - LEDGER_ALS['R']:+.4f}, "
                  f"{m['MAP'] - LEDGER_ALS['MAP']:+.4f}) | "
                  f"{m['P'] - LEDGER_AP['P']:+.4f} ({m['R'] - LEDGER_AP['R']:+.4f}, "
                  f"{m['MAP'] - LEDGER_AP['MAP']:+.4f}) | "
                  f"{m['cov_pool'] / D['n_items']:.4f} | "
                  f"{m['cov_novel'] / D['n_items']:.4f} | "
                  f"{m['reach15']:.4f}/{m['reach100']:.4f}/"
                  f"{m['reach_pool']:.4f} | {m['lift']:.4f} |")
    md.append(f"\nWinner by R@15: k={best} "
              f"({sweep[best]['R']:.4f}). "
              f"vs production 0.0989, vs Apriori bar 0.1117.\n")
    md.append("## Guards\n")
    md.append(f"- amnesia: 0 for all k (novelty filter intact)")
    md.append(f"- formatting: rows with != 15 slots per k: "
              f"{[sweep[k]['bad_format'] for k in K_SWEEP]} (report-only; "
              f"production emits whatever the kept pool allows)")
    md.append(f"- users with empty kept pool: 0 for all k")
    md.append(f"- per-frame count guards: all exact (see PHASE 0 log)")
    md.append(f"- selection-boundary tie guard: no trip (SEL_T={SEL_T})")
    md.append(f"- GCS read-back: schema exact + bytes match for all 3 tables")
    md.append("\n## GCS tables written\n")
    for k in K_SWEEP:
        f, md5 = gcs_files[k]
        md.append(f"- `gs://wynk-ml-workspace/_temp/harshith/als/"
                  f"als_t5_e1_k{k}/part-00000-e1k{k}.parquet` "
                  f"(local md5 {md5})")
    md.append("\n## Artifacts\n")
    md.append(f"- {REPORT_DIR}/e1_sweep.csv, {REPORT_DIR}/e1_sanity.csv, "
              f"{REPORT_DIR}/e1_results.md")
    md.append("- log: /tmp/opencode/t5_e1_local.log")
    with open(f"{REPORT_DIR}/e1_results.md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"  [md] wrote {REPORT_DIR}/e1_results.md", flush=True)

    print(f"\n  SUMMARY: winner k={best} R@15={sweep[best]['R']:.4f} "
          f"(prod 0.0989, apriori 0.1117)")
    for k in K_SWEEP:
        m = sweep[k]
        print(f"  k={k}: P={m['P']:.4f} R={m['R']:.4f} MAP={m['MAP']:.4f} "
              f"reach@k={m['reach_pool']:.4f} cov_raw="
              f"{m['cov_pool'] / D['n_items']:.4f}")
    print(f"  total wall: {(time.time() - t_start) / 60:.1f} min")
    print("RUN_COMPLETE")


if __name__ == "__main__":
    main()
