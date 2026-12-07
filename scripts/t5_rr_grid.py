#!/usr/bin/env python3
"""
T5 RR (J6) — RE-RANK ABLATION + TUNING + DEDUP GRID, existing model, k_raw=100
=============================================================================

User-approved experiment (2026-12-06, "ok to both as an experiment").
Measures two levers from the E0 diagnostics (/tmp/opencode/t5_reports/
e0_results.md) on the EXISTING ALS model — no retrain, no re-prep,
driver-side only (pyarrow/numpy; NO Spark, NO YARN):

  L1  penalty+genre RE-RANK: E0 found the production penalty+genre re-rank
      costs -0.0164 R@15 (pool-order R@15 0.1153 > Apriori bar 0.1117).
  L2  als_novel DUPLICATE SLOTS (BUG #7 candidate): 96,217 users carry
      repeated items in their top-15 (up to 3x) from a fan-out join in the
      post-processing; E0 estimated ~ -0.0020 R@15.

Grid (16 variants, all driver-side):
    penalty  in {prod formula, off}
    genre    in {off, 0.075, 0.15 (=prod), 0.3}
    dedup    in {off, on (=stable first-occurrence, up to 15 distinct)}

Pool = saved als_raw_recs (2,665,624 users x 100, ALS ratings). E0 verified
the saved ratings provably match the factor product (top-1 regen 100.0000%;
rating-dot guard 2,400/2,400), so the saved ratings are used as pool scores.

FAITHFUL PORT of utils/ALSModelPipeline._generate_novel_recommendations
(lines 23-96, read-only reference):
  * novelty filter (:58-59): watched items straight from indexed_train
    (ALWAYS on, same as production);
  * popularity penalty (:61-70): base = als_rating / log10(user_count+10);
    user_count from item_popularity INNER-joined to item_lookup by item_id,
    LEFT-joined to the recs with fillna(user_count=1.0) for items missing
    from the popularity table (safety net, counted);
  * genre boost (:72-85): item_genres_df = item_lookup INNER metadata_df
    by item_id -- NOT de-duplicated: an item with d distinct metadata rows
    appears d times -> the left join on itemIndex FANS OUT d rows per
    (user,item), each carrying its own metadata row's Genres array and
    its own overlap. THIS is the duplicate-slot mechanism (the raw pool
    and item_popularity are dup-free; the fan-out lives in this join).
    item_genres = coalesce(Genres, array()); overlap =
    size(array_intersect(item_genres, hist_genres)) — the item side is
    NOT trimmed, the hist side IS (collect_set(trim(genre))), array_
    intersect dedups (catalog audit: no null elements, no within-row
    dupes, no empty-after-trim, so set semantics are unambiguous);
    hist_genres per user = union over watched items with metadata of the
    trimmed genre codes.
  * final = base * (1 + w * overlap);
  * top-15: production does row_number() over the fan-out rows per user
    ordered by final_score desc (ties broken arbitrarily). The port breaks
    ties deterministically by (final desc, itemIndex asc, meta-row seq asc)
    — metric impact negligible (exact float64 ties are rare; documented).
      dedup-off: first 15 ROWS (duplicate slots preserved, as production)
      dedup-on : stable first-occurrence of each item until 15 distinct
  * genre_scores: final score of each served slot, rounded to 4 decimals
    (Spark round, half away from zero — sign-aware).

EVALUATION (per variant; exact RecommendationEvaluator.evaluate_model
semantics — E0-verified port of pyspark RankingMetrics, reproduced the
ledger exactly in E0):
  eval user set = novel users ∩ ground-truth users ∩ train users
                 = 2,357,466 (all variants; all have non-empty truth)
  P@15  = mean over ALL eval users of (hit SLOTS in first 15 positions)/15
          (MLlib slot semantics: every list position counts; duplicate
          slots count twice)
  R@15  = mean over non-empty-truth users of
          (DEDUPED distinct-item hits in first 15) / |truth|
          (the evaluator's F.array_intersect semantics, which deduplicate;
          slot-based R would read 0.1009 vs ledger 0.0989 for ALS prod)
  MAP@15= mean over all rows of AP_row, AP_row =
          sum_{hit slots r, rank order} (cum_hits(r)/r) / |truth|
  coverage@raw  = distinct raw-pool items / item_lookup (variant-INVARIANT;
          all variants share the same als_raw_recs pool; ledger 0.0866)
  coverage@novel = distinct served items in the variant's top-15 table /
          item_lookup (variant-DEPENDENT, reported alongside)
  in-pool lift = R@15 / reach@100, reach@100 variant-invariant
          (mean over eval users of |truth ∩ pool100| / |truth|)

MANDATORY SANITY GATE (full run, before any GCS write or quoted number):
  prod/g015/doff must reproduce the production ledger
  (P/R/MAP = 0.0321/0.0989/0.0319, tol 5e-4) on the full eval set.
  If it fails, the run stops and no results are quoted.

Cross-checks (full run):
  * fan-out reproduction: port's prod/doff duplicate-user count vs the
    saved als_novel's 96,217 (tol 1%);
  * top-1 match: port's prod/doff top-1 item vs saved als_novel top-1,
    >= 99.99% of pool users;
  * pool-order cross-check: off/goff/doff R@15 on E0's 2,355,877-user
    true-intersection set vs E0's measured 0.1153 (tol 1e-3);
  * reach@100 on G and on the intersection set vs E0's 0.2760 (tol 1e-3);
  * catalog: metadata distinct rows vs E1's meta_rows.pkl (exact);
  * independent pure-Python recomputation of P/R/MAP on a 100k-user slice
    (500 in smoke) for the 4 corner variants (tol 1e-3).

GCS WRITES (full run only, ONLY these 16 folders, multi-part tables):
  gs://wynk-ml-workspace/_temp/harshith/als/rr_t5_v{pen}_{gen}_{ded}/
  one top-15 table per folder, EXACTLY the als_novel schema
  (userIndex int32; predicted_items list<int32>; genre_scores list<double>),
  one row per pool user (2,665,624), rows in pool-table order;
  row counts guarded before upload, object-level verification after.

Read-only inputs: /tmp/opencode/e0_mirror (md5-verified GCS mirror),
/tmp/opencode/e1_catalog/2026-12-01 (catalog partition, E1 download),
/tmp/opencode/e1_catalog/meta_rows.pkl (E1 distinct metadata rows),
/tmp/opencode/ens_sims (J5 Apriori sims download — unused by this script,
kept for provenance).

Usage:
  python3 scripts/t5_rr_grid.py --smoke    (5,000-user sample, no GCS)
  python3 scripts/t5_rr_grid.py --full     (full 2,357,466-eval-set run
                                            + GCS upload + reports)
"""
import argparse
import csv
import glob
import math
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

MIRROR = "/tmp/opencode/e0_mirror"
CATALOG = "/tmp/opencode/e1_catalog/2026-12-01"
META_PKL = "/tmp/opencode/e1_catalog/meta_rows.pkl"
REPORT_DIR = "/tmp/opencode/t5_reports"
PARTIALS = "/tmp/opencode/t5_rr_partials"      # local chunk tables (upload source)
READBACK = "/tmp/opencode/t5_rr_readback"      # GCS read-back verification
GCS_ROOT = "gs://wynk-ml-workspace/_temp/harshith/als"
K_NOVEL = 15
POOL_W = 100

# ---------------------------------------------------------------------------
# grid definition
# ---------------------------------------------------------------------------
GENRE_WEIGHTS = (("goff", 0.0), ("g075", 0.075), ("g015", 0.15), ("g300", 0.3))
PENALTIES = ("prod", "off")
DEDUPS = ("doff", "don")


def variant_name(pen, gen, ded):
    return f"rr_t5_v{pen}_{gen}_{ded}"


def all_variants():
    for pen in PENALTIES:
        for gname, gw in GENRE_WEIGHTS:
            for ded in DEDUPS:
                yield pen, gname, gw, ded


assert len(list(all_variants())) == 16

LEDGER_ALS = {"P": 0.0321, "R": 0.0989, "MAP": 0.0319}
APRIORI_BAR = {"P": 0.0359, "R": 0.1117, "MAP": 0.0367}
SANITY_TOL = 5e-4
XCHECK_TOL = 1e-3             # cross-check vs E0-measured values
BF_TOL = 1e-3                 # pure-Python recomputation tolerance
TOP1_GUARD = 0.9999
DUP_TOL = 0.01                # dup-user count vs 96,217 (1%)

EXPECTED = {                  # full-run only; smoke prints actuals instead
    "item_lookup": 37_160,
    "item_popularity": 37_216,
    "als_raw_users": 2_665_624,
    "als_novel_users": 2_665_624,
    "ap_priori_users": 2_662_714,
    "ground_users": 2_357_466,
    "true_intersection": 2_355_877,
    "train_users": 2_665_624,
    "catalog_tv_rows": 85_394,          # raw enriched_tv.parquet row count (exact)
    "catalog_movie_rows": 400_542,      # raw enriched_movie.parquet row count (exact)
    "tv_clean_exploded": 3_272,         # E1-verified clean_meta EXPLODED counts
    "movie_clean_exploded": 36_772,
    "meta_distinct_rows": 39_501,       # clean_meta + distinct metadata_df rows
    "als_novel_dup_users": 96_217,      # E0-verified
    "index_train_rows": 38_965_760,
    "pool_order_r15_xset": 0.1153,      # E0, on the 2,355,877 intersection set
    "reach100_xset": 0.2760,            # E0, on the 2,355,877 intersection set
}

CROSSCHECK_VARIANTS = (       # pure-Python recomputed
    ("prod", "g015", "doff"), ("prod", "g015", "don"),
    ("off", "goff", "doff"), ("off", "goff", "don"),
)
GCS_READBACK_FILES = (        # (variant, part-index) read back from GCS
    ("rr_t5_vprod_g015_doff", 0),
    ("rr_t5_voff_goff_doff", 0),
    ("rr_t5_voff_goff_don", 1),
)

OUT_SCHEMA = pa.schema([
    ("userIndex", pa.int32()),
    ("predicted_items", pa.list_(pa.int32())),
    ("genre_scores", pa.list_(pa.float64())),
])


# ---------------------------------------------------------------------------
# small helpers (same semantics as scripts/t5_e0_local.py / t5_e1_sweep.py —
# read-only references)
# ---------------------------------------------------------------------------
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
    return c.offsets.to_numpy(zero_copy_only=False).astype(np.int64), \
        c.values.to_numpy()


def struct_items(table, col):
    c = table[col].combine_chunks()
    if c.null_count:
        raise ValueError(f"{col}: {c.null_count} null list rows")
    return c.offsets.to_numpy(zero_copy_only=False).astype(np.int64), \
        c.values.field("itemIndex").to_numpy()


def membership(tg, t):
    """tg membership in SORTED int array t -> bool array (None -> all False)."""
    if t is None:
        return np.zeros(len(tg), dtype=bool)
    pos = np.searchsorted(t, tg)
    ok = pos < t.size
    if ok.any():
        ok &= t[np.minimum(pos, t.size - 1)] == tg
    return ok


def table_row_map(users):
    """user id -> TABLE-ROW index (tables are NOT sorted by userIndex)."""
    m = np.full(int(users.max()) + 1, -1, dtype=np.int64)
    m[users] = np.arange(len(users), dtype=np.int64)
    return m


def build_inv(items, users):
    """item -> sorted array of user ids, from flat occurrence arrays."""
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


def count_guard(name, n, expected, tol=0.0):
    """Guard on a large-frame count. expected=None -> report only (smoke)."""
    if expected is None:
        print(f"  [guard] {name}: {n:,} (smoke: no expected)", flush=True)
        return
    ok = abs(n - expected) <= tol * expected if expected else n == expected
    print(f"  [guard] {name}: {n:,} (expected {expected:,}, tol {tol:.0%}) "
          f"-> {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise RuntimeError(f"count guard failed: {name} = {n:,} != {expected:,}")


def round4_spark(x):
    """Spark round(x, 4): half away from zero (sign-aware)."""
    return np.sign(x) * np.floor(np.abs(x) * 1e4 + 0.5) / 1e4


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  [csv] wrote {path} ({len(rows)} rows)", flush=True)


LUT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def popcount_words(a):
    """a: (N, W) uint64 -> (N,) int32 total popcount per row (LUT-based;
    numpy 1.26 has no np.bitwise_count)."""
    a = np.asarray(a)
    s = np.zeros(a.shape[0], dtype=np.int32)
    for b in range(8):
        byte = ((a >> np.uint64(8 * b)) & np.uint64(0xFF)).astype(np.intp)
        s += LUT8[byte].sum(axis=-1)
    return s


# ---------------------------------------------------------------------------
# catalog metadata (faithful clean_meta + distinct port, pure pyarrow;
# column selection = E1's verified first-occurrence semantics — the enriched
# parquet has duplicate column names and Spark resolves the first occurrence)
# ---------------------------------------------------------------------------
def clean_parquet(f):
    """Port of dataPipeline.clean_meta for one catalog file:
    filter (XstreamContentIds != array()) & (Published == True), explode
    XstreamContentIds, keep (item_id, title, original_language, Genres)."""
    t = pq.read_table(f, columns=["XstreamContentIds", "Published",
                                  "Title", "OriginalLanguage", "Genres"])
    xcid = t.column("XstreamContentIds").combine_chunks()
    pub = pc.fill_null(t.column("Published"), False) \
        .to_numpy(zero_copy_only=False)
    xc_null = pc.is_null(xcid).to_numpy(zero_copy_only=False)
    title = t.column("Title")
    lang = t.column("OriginalLanguage")
    gen = t.column("Genres")
    lens = xcid.offsets.to_numpy()
    keep = (np.diff(lens) > 0) & ~xc_null & pub
    vals = xcid.values.to_pylist()
    out = []
    for i in np.flatnonzero(keep):
        s, e = int(lens[i]), int(lens[i + 1])
        ti = title[i].as_py()
        la = lang[i].as_py()
        ge = gen[i].as_py()
        for v in vals[s:e]:
            out.append((str(v), ti, la, ge))
    del t
    return out


def build_metadata():
    """metadata_df = clean_meta(tv) UNION clean_meta(movie), then distinct()
    over (item_id, title, original_language, Genres) with Spark array
    equality (element-order sensitive; null == null).
    Returns (distinct_rows, n_padded) where distinct_rows = list of
    (item_id, genres_list|None)."""
    # raw-file row counts — download integrity (exact, as in E1)
    n_tv_file = pq.ParquetFile(
        f"{CATALOG}/enriched_tv.parquet").metadata.num_rows
    n_mv_file = pq.ParquetFile(
        f"{CATALOG}/enriched_movie.parquet").metadata.num_rows
    count_guard("enriched_tv raw rows", n_tv_file,
                EXPECTED["catalog_tv_rows"])
    count_guard("enriched_movie raw rows", n_mv_file,
                EXPECTED["catalog_movie_rows"])
    tv = clean_parquet(f"{CATALOG}/enriched_tv.parquet")
    movie = clean_parquet(f"{CATALOG}/enriched_movie.parquet")
    count_guard("catalog tv clean_meta exploded rows", len(tv),
                EXPECTED["tv_clean_exploded"])
    count_guard("catalog movie clean_meta exploded rows", len(movie),
                EXPECTED["movie_clean_exploded"])
    rows = tv + movie
    del tv, movie
    seen = set()
    distinct = []
    n_padded = 0
    for it, ti, la, ge in rows:
        key = (it, ti, la, tuple(ge) if ge is not None else None)
        if key not in seen:
            seen.add(key)
            distinct.append((it, ge))
            if ge is not None:
                for g in ge:
                    if g is not None and g != g.strip():
                        n_padded += 1
    del rows, seen
    count_guard("metadata_df distinct rows", len(distinct),
                EXPECTED["meta_distinct_rows"])
    print(f"  metadata_df: {len(distinct):,} distinct rows over "
          f"{len(set(x for x, _ in distinct)):,} item_ids; raw genre "
          f"strings with padding (raw != strip): {n_padded}", flush=True)
    return distinct, n_padded


def cross_check_meta_pkl(distinct):
    """Per-item genre-row multiplicity must equal E1's meta_rows.pkl
    (independent build of the same clean_meta+distinct)."""
    with open(META_PKL, "rb") as f:
        d = pickle.load(f)
    e1 = d["distinct_rows"]
    count_guard("meta_rows.pkl rows", len(e1), EXPECTED["meta_distinct_rows"])

    def by_item(rows):
        m = {}
        for it, ge in rows:
            m.setdefault(it, set()).add(tuple(ge) if ge is not None else None)
        return m

    mine = by_item(distinct)
    theirs = by_item(e1)
    if set(mine) != set(theirs):
        om = set(mine) - set(theirs)
        ot = set(theirs) - set(mine)
        raise RuntimeError(
            f"metadata item-id sets diverge from E1 meta_rows.pkl: "
            f"only-mine {len(om)} e.g. {sorted(om)[:5]}, only-theirs "
            f"{len(ot)} e.g. {sorted(ot)[:5]}")
    n_diff = sum(1 for it in mine if mine[it] != theirs[it])
    if n_diff:
        ex = next((it, sorted(mine[it])[:4], sorted(theirs[it])[:4])
                  for it in mine if mine[it] != theirs[it])
        raise RuntimeError(f"metadata per-item genre rows diverge from "
                           f"E1 meta_rows.pkl for {n_diff} items, e.g. {ex}")
    print(f"  [xcheck] metadata distinct rows == E1 meta_rows.pkl "
          f"({len(distinct):,} rows; per-item multiplicity exact)", flush=True)


def build_genre_bits(distinct, id_to_ix, n_items):
    """Genre structures as uint64 bitsets (W = ceil(G/64) words).

    item_bits[ix]  = union over the item's metadata rows of {trim(g)}
                     (the hist side IS trimmed; nulls skipped) — feeds the
                     per-user hist set.
    row_bits[m]    = per DISTINCT metadata row, the item-side effective set
                     = raw values g with g == g.strip() (an untrimmed raw
                     string can never be a member of the trimmed hist set),
                     mapped to codes.  row_bits[M] = zero row (dummies for
                     items without metadata).
    m_start[ix]    = first metadata-row id of item ix (-1 if none); the
                     rows of an item are contiguous in `distinct` order, so
                     a fan-out copy seq has id m_start[ix] + seq.
    d_arr[ix]      = number of metadata rows (= fan-out factor).
    """
    genre_ids = {}
    for it, ge in distinct:
        if ge is None:
            continue
        for g in ge:
            if g is None:
                continue
            gs = g.strip()
            if gs not in genre_ids:
                genre_ids[gs] = len(genre_ids)
    G = len(genre_ids)
    W = max(1, (G + 63) // 64)
    print(f"  genre vocabulary: {G} trimmed genres -> {W} uint64 word(s)",
          flush=True)

    # group each item's metadata rows contiguously (stable: row order
    # within an item preserved) — the fan-out indexing assumes
    # m_start[ix] .. m_start[ix]+d-1 are exactly the item's rows
    n_blocks = (sum(1 for i in range(1, len(distinct))
                    if distinct[i][0] != distinct[i - 1][0])
                + (1 if distinct else 0))
    n_items_meta = len(set(x for x, _ in distinct))
    print(f"  metadata rows contiguous per item in catalog order: "
          f"{n_blocks == n_items_meta} (n_blocks={n_blocks}, "
          f"n_items={n_items_meta}) — sorted by item id before bitset build",
          flush=True)
    rows = sorted(distinct, key=lambda t: t[0])

    item_bits = np.zeros((n_items, W), dtype=np.uint64)
    row_bits = np.zeros((len(distinct) + 1, W), dtype=np.uint64)  # + dummy
    m_start = np.full(n_items, -1, dtype=np.int32)
    d_arr = np.zeros(n_items, dtype=np.int32)
    M = 0
    for it, ge in rows:
        ix = id_to_ix.get(it)
        if ix is None:
            continue
        if m_start[ix] < 0:
            m_start[ix] = M
        d_arr[ix] += 1
        if ge is not None:
            hs = set()
            eff = set()
            for g in ge:
                if g is None:
                    continue
                hs.add(genre_ids[g.strip()])
                if g == g.strip():
                    eff.add(genre_ids[g])
            for c in hs:
                item_bits[ix, c // 64] |= np.uint64(1) << np.uint64(c % 64)
            for c in eff:
                row_bits[M, c // 64] |= np.uint64(1) << np.uint64(c % 64)
        M += 1
    row_bits = row_bits[:M + 1]
    n_with = int((d_arr > 0).sum())
    n_fan = int((d_arr >= 2).sum())
    print(f"  items with metadata: {n_with:,} | fan-out items (>=2 meta "
          f"rows): {n_fan} | max rows/item = {int(d_arr.max())} | "
          f"metadata rows M = {M:,}", flush=True)
    return genre_ids, G, W, item_bits, row_bits, m_start, d_arr


# ---------------------------------------------------------------------------
# evaluation port (E0-verified MLlib binary-relevance semantics)
# ---------------------------------------------------------------------------
def eval_block(items15, uu, inv_truth, t):
    """items15: (C,15) int32 (no padding expected; -1 tolerated).
    uu: (C,) GLOBAL user ids. t: (C,) truth sizes (>0).
    Returns (h15, dedup_hits, ap_num):
      h15        : (C,) hit SLOTS in the 15 positions (slot semantics)
      dedup_hits : (C,) distinct-item hits (array_intersect semantics)
      ap_num     : (C,) sum_{hit slots r} cum_hits(r)/r  (divide by |t|)
    Membership is against GLOBAL user ids (inv_truth: item -> sorted
    global-user array)."""
    C = len(uu)
    if C == 0:
        z = np.zeros(0, dtype=np.int32)
        return z, z.copy(), np.zeros(0, dtype=np.float64)
    flat = items15.reshape(-1)
    u_loc = np.repeat(np.arange(C, dtype=np.int64), 15)
    perm = np.lexsort((u_loc, flat))
    si = flat[perm]
    uu_s = uu[u_loc[perm]]
    hit = np.zeros(len(perm), dtype=bool)
    uniq, st, ct = np.unique(si, return_index=True, return_counts=True)
    for kx, j in enumerate(uniq):
        s0, c = st[kx], ct[kx]
        if j < 0:
            continue
        hit[s0:s0 + c] = membership(uu_s[s0:s0 + c],
                                   inv_truth.get(int(j)))
    H_flat = np.empty(len(perm), dtype=np.uint8)
    H_flat[perm] = hit
    H = H_flat.reshape(C, 15)
    del uu_s, H_flat
    h15 = H.sum(axis=1).astype(np.int32)
    # deduped hits: one per distinct (user,item) pair — first slot of each
    # (user,item) block in the (user,item)-sorted order (exact E0 pattern;
    # array_intersect dedup semantics). uu_p = local row at each sorted pos.
    uu_p = u_loc[perm]
    grp = np.repeat(np.arange(len(uniq), dtype=np.int64), ct)
    chg = (grp[1:] != grp[:-1]) | (uu_p[1:] != uu_p[:-1])
    pair_pos = np.concatenate([[0], np.nonzero(chg)[0] + 1])
    dedup_hits = np.bincount(uu_p[pair_pos][hit[pair_pos]],
                             minlength=C).astype(np.int32)
    del si, hit, perm, uniq, st, ct, grp, chg, pair_pos, uu_p, flat
    Cmat = np.cumsum(H, axis=1).astype(np.float64)
    ranks = np.arange(1, 16, dtype=np.float64)[None, :]
    ap_num = np.where(H > 0, Cmat / ranks, 0.0).sum(axis=1)
    del Cmat, H
    return h15, dedup_hits, ap_num


def dup_users_count(items15):
    """Users with a repeated (non-padding) item among their OWN slots.
    (BUG fixed 2026-12-06, bug 24: the old version grouped by ITEM
    globally across users and counted the first-occurrence user of every
    item repeated ANYWHERE — that measures cross-user item repetition,
    not within-user duplicates: it returned 1,041 on the saved
    als_novel instead of the true 96,217.)"""
    C = len(items15)
    flat = items15.reshape(-1)
    u_loc = np.repeat(np.arange(C, dtype=np.int64), 15)
    m = flat >= 0
    if not m.any():
        return 0
    sf = flat[m]
    su = u_loc[m]
    perm = np.lexsort((sf, su))
    sf = sf[perm]
    su = su[perm]
    pack = su * 100_000_000 + sf
    uq, ct = np.unique(pack, return_counts=True)
    d = ct > 1
    if not d.any():
        return 0
    return int(np.unique(uq[d] // 100_000_000).size)


def amnesia_slots(items15, users, inv_watched):
    """Served slots overlapping the user's watched set (must be 0).
    users: (C,) GLOBAL user ids (BUG fixed 2026-12-06: the old version
    compared chunk-local row indices 0..C-1 against global user ids,
    producing false positives for user ids < C)."""
    C = len(items15)
    flat = items15.reshape(-1)
    u_loc = np.repeat(np.arange(C, dtype=np.int64), 15)
    perm = np.lexsort((u_loc, flat))
    si = flat[perm]
    uu = users[u_loc[perm]]
    nbad = 0
    uniq, st, ct = np.unique(si, return_index=True, return_counts=True)
    for kx, j in enumerate(uniq):
        if j < 0:
            continue
        s0, c = st[kx], ct[kx]
        nbad += int(membership(uu[s0:s0 + c], inv_watched.get(int(j))).sum())
    return nbad


def brute_force_prm(items_list, truth):
    """Pure-Python P@15/R@15/MAP (independent of the vectorized port).
    P: hit slots/15 (slot semantics). R: distinct hits/|truth|.
    MAP: sum_{hit slots r} cum_hits(r)/r / |truth| (MLlib semantics on a
    15-slot list; duplicate slots count at every occurrence)."""
    slots = items_list[:15]
    hits = [it in truth for it in slots]
    P = float(sum(hits)) / 15.0
    d = set()
    for it, h in zip(slots, hits):
        if h and it not in d:
            d.add(it)
    R = len(d) / len(truth)
    cum = 0
    s = 0.0
    for r, h in enumerate(hits, start=1):
        if h:
            cum += 1
            s += cum / r
    return P, R, s / len(truth)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    args = ap.parse_args()
    SMOKE = args.smoke
    MODE = "SMOKE" if SMOKE else "FULL"
    t_start = time.time()

    banner(f"T5 RR / J6 — RE-RANK GRID ({MODE}) — driver-side, no Spark, no YARN")
    if SMOKE:
        N_POOL = 5_000
        CHUNK = 2_500
        BF_SLICE = 500
        print("SMOKE MODE: 5,000-user sample — logic verification only, "
              "NO GCS writes, ledger sanity relaxed (self-consistency vs the "
              "saved als_novel table instead)")
    else:
        N_POOL = None
        CHUNK = 200_000
        BF_SLICE = 100_000
    print(f"mirror = {MIRROR} | catalog = {CATALOG} | reports = {REPORT_DIR}")
    E = EXPECTED if not SMOKE else None   # None -> guards report-only

    # ==================================================================
    # STEP 1 — item universe + popularity
    # ==================================================================
    banner("STEP 1: ITEM UNIVERSE (item_lookup, item_popularity)")
    itl = read_parquet_dir(f"{MIRROR}/default_checkpoint/item_lookup")
    item_ids = itl["item_id"].to_pylist()
    item_ix = itl["itemIndex"].to_numpy().astype(np.int32)
    n_items = len(item_ix)
    count_guard("item_lookup rows", n_items,
                None if E is None else EXPECTED["item_lookup"])
    id_to_ix = {iid: int(ix) for iid, ix in zip(item_ids, item_ix)}
    if len(id_to_ix) != n_items:
        raise RuntimeError("item_lookup item_id not unique")
    del itl

    pop = read_parquet_dir(f"{MIRROR}/default_checkpoint/item_popularity")
    pop_ids = pop["item_id"].to_pylist()
    pop_uc = pop["user_count"].to_numpy()
    n_pop = len(pop_ids)
    count_guard("item_popularity rows", n_pop,
                None if E is None else EXPECTED["item_popularity"])
    if len(set(pop_ids)) != n_pop:
        raise RuntimeError("item_popularity not dup-free by item_id")
    del pop

    # 1/log10(user_count+10) per itemIndex; left-join null -> user_count 1.0
    # (production fillna default: log10(1.0 + 10))
    inv_log10 = np.full(n_items, 1.0 / math.log10(11.0), dtype=np.float64)
    n_pop_missing_lookup = 0
    for iid, uc in zip(pop_ids, pop_uc):
        ix = id_to_ix.get(iid)
        if ix is None:
            n_pop_missing_lookup += 1
            continue
        inv_log10[ix] = 1.0 / math.log10(float(uc) + 10.0)
    print(f"  popularity items not in item_lookup: {n_pop_missing_lookup} "
          f"(dropped by the inner join; fillna(1.0) semantics apply to "
          f"pool items they would have covered)", flush=True)

    # ==================================================================
    # STEP 2 — ground truth + watched (train)
    # ==================================================================
    banner("STEP 2: GROUND TRUTH + WATCHED (ground_data, indexed_train)")
    gt = read_parquet_dir(f"{MIRROR}/default_checkpoint/ground_data")
    gt_users = gt["userIndex"].to_numpy().astype(np.int32)
    gt_off, gt_flat = list_col(gt, "actual_items")
    del gt
    count_guard("ground_data users", len(gt_users),
                None if E is None else EXPECTED["ground_users"])
    u_gt = np.unique(gt_users)

    tr = read_parquet_dir(f"{MIRROR}/default_checkpoint/indexed_train")
    tr_users = tr["userIndex"].to_numpy().astype(np.int32)
    tr_items = tr["itemIndex"].to_numpy().astype(np.int32)
    del tr
    count_guard("indexed_train rows", len(tr_users),
                None if E is None else EXPECTED["index_train_rows"])
    order = np.lexsort((tr_items, tr_users))
    wu = tr_users[order]
    wi = tr_items[order]
    del order, tr_users, tr_items
    wuniq, wstart = np.unique(wu, return_index=True)
    woff = np.append(wstart, len(wu)).astype(np.int64)
    w_hist_all = np.diff(woff).astype(np.int32)
    train_users = wuniq
    count_guard("indexed_train users", len(train_users),
                None if E is None else EXPECTED["train_users"])
    print(f"  watched pairs: {len(wu):,} over {len(train_users):,} users "
          f"(max {int(w_hist_all.max())} items/user — whale cap 40)",
          flush=True)
    inv_watched = build_inv(wi, wu)
    del wu, wi

    # ==================================================================
    # STEP 3 — recommendation tables
    # ==================================================================
    banner("STEP 3: RECOMMENDATION TABLES (ALS raw/novel, Apriori raw)")
    ar = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_raw_recs")
    pool_users = ar["userIndex"].to_numpy().astype(np.int32)
    ar_off, pool_items = struct_items(ar, "recommendations")
    pool_ratings32 = (ar["recommendations"].combine_chunks().values
                      .field("rating").to_numpy().astype(np.float32))
    del ar
    n_pool = len(pool_users)
    count_guard("als_raw_recs users", n_pool,
                None if E is None else EXPECTED["als_raw_users"])
    d_off = np.diff(ar_off)
    if not (int(d_off.min()) == POOL_W and int(d_off.max()) == POOL_W):
        raise RuntimeError(f"pool list width not uniform {POOL_W}")
    if len(np.unique(pool_users)) != n_pool:
        raise RuntimeError("als_raw_recs userIndex not unique")

    # SMOKE: first N_POOL pool rows only (logic verification, no GCS writes)
    if SMOKE:
        pool_users = pool_users[:N_POOL]
        ar_off = ar_off[:N_POOL + 1]
        pool_items = pool_items[:N_POOL * POOL_W]
        pool_ratings32 = pool_ratings32[:N_POOL * POOL_W]
        n_pool = N_POOL
        print(f"  [smoke] pool truncated to first {N_POOL:,} rows",
              flush=True)

    # every pool slot must reference a valid item_lookup index (fan-out /
    # popularity arrays are indexed by itemIndex)
    if (pool_items < 0).any() or (pool_items >= n_items).any():
        n_oor = int(((pool_items < 0) | (pool_items >= n_items)).sum())
        raise RuntimeError(f"{n_oor:,} pool slots reference itemIndex "
                           f"outside item_lookup (0..{n_items - 1})")

    an = read_parquet_dir(f"{MIRROR}/als_checkpoint/als_novel")
    an_users = an["userIndex"].to_numpy().astype(np.int32)
    an_off, an_items = list_col(an, "predicted_items")
    an_scores = (an["genre_scores"].combine_chunks()
                 .values.to_numpy().astype(np.float64))
    del an
    count_guard("als_novel users", len(an_users),
                None if E is None else EXPECTED["als_novel_users"])
    saved_max_len = int(np.diff(an_off).max())
    if saved_max_len > K_NOVEL:
        raise RuntimeError(f"als_novel list longer than {K_NOVEL}")

    ap_r = read_parquet_dir(f"{MIRROR}/apriori_checkpoint/apriori_raw_recs")
    ap_users = ap_r["userIndex"].to_numpy().astype(np.int32)
    del ap_r
    count_guard("apriori_raw_recs users", len(ap_users),
                None if E is None else EXPECTED["ap_priori_users"])
    ap_users_set = np.unique(ap_users)

    # ==================================================================
    # STEP 4 — eval user set + saved-table alignment
    # ==================================================================
    banner("STEP 4: EVAL USER SET + SAVED als_novel ALIGNMENT")
    u_als = np.unique(pool_users)
    if len(np.intersect1d(u_als, train_users)) != len(u_als):
        raise RuntimeError("als_novel users not all train users")
    eval_set = np.intersect1d(np.intersect1d(u_als, u_gt), train_users)
    count_guard("eval user set (novel ∩ GT ∩ train)", len(eval_set),
                None if E is None else EXPECTED["ground_users"])
    x_set = np.intersect1d(np.intersect1d(u_als, ap_users_set), u_gt)
    count_guard("E0 true intersection (ALS∩Apriori∩GT)", len(x_set),
                None if E is None else EXPECTED["true_intersection"])
    in_x = membership(pool_users, x_set)
    in_eval = membership(pool_users, eval_set)
    print(f"  eval set {len(eval_set):,} users | E0 cross-check set "
          f"{len(x_set):,} users | pool rows {n_pool:,} "
          f"({int(in_x.sum()):,} pool rows inside cross-check set)",
          flush=True)

    # saved als_novel in POOL row order (top-1/dup/length comparisons)
    row_an = table_row_map(an_users)
    r = row_an[pool_users]
    if (r < 0).any():
        raise RuntimeError("pool user missing from als_novel")
    s_all = an_off[r]
    e_all = an_off[r + 1]
    L_saved = (e_all - s_all).astype(np.int64)
    saved_items = np.full((n_pool, K_NOVEL), -1, dtype=np.int32)
    saved_scores = np.full((n_pool, K_NOVEL), np.nan, dtype=np.float64)
    tot_saved = int(L_saved.sum())
    idx = (np.repeat(s_all, L_saved)
           + (np.arange(tot_saved, dtype=np.int64)
              - np.repeat(np.concatenate([[0], np.cumsum(L_saved)[:-1]]),
                          L_saved)))
    m_rep = np.repeat(np.arange(n_pool, dtype=np.int64), L_saved)
    k_rep = (np.arange(tot_saved, dtype=np.int64)
             - np.repeat(np.concatenate([[0], np.cumsum(L_saved)[:-1]]),
                         L_saved))
    saved_items_flat = an_items[idx].astype(np.int32)
    saved_items[m_rep, k_rep] = saved_items_flat
    saved_scores[m_rep, k_rep] = an_scores[idx]
    del an_users, an_off, an_items, an_scores, row_an, s_all, e_all, L_saved
    del idx, m_rep, k_rep, saved_items_flat
    n_saved_short = int((saved_items[:, -1] == -1).sum())
    # saved-table dup users (E0: 96,217)
    n_saved_dup = dup_users_count(saved_items)
    count_guard("saved als_novel dup users", n_saved_dup,
                None if E is None else EXPECTED["als_novel_dup_users"],
                tol=0.001)
    print(f"  saved als_novel: {n_saved_short:,} rows <15 slots; "
          f"dup-slot users = {n_saved_dup:,}", flush=True)

    # ==================================================================
    # STEP 5 — catalog metadata + genre bit structures + hist bits
    # ==================================================================
    banner("STEP 5: CATALOG METADATA (clean_meta + distinct, faithful port)")
    distinct, n_padded = build_metadata()
    cross_check_meta_pkl(distinct)
    genre_ids, G, W, item_bits, row_bits, m_start, d_arr = build_genre_bits(
        distinct, id_to_ix, n_items)
    M_meta = len(row_bits) - 1
    del distinct
    print(f"  (fan-out preserved: an item with d metadata rows is served d "
          f"times per candidate — the BUG #7 mechanism)", flush=True)

    # hist genre bits per POOL row (uint64, W words)
    pool_sorted, perm_pool = np.sort(pool_users, kind="stable"), \
        np.argsort(pool_users, kind="stable")
    hist_bits_all = np.zeros((n_pool, W), dtype=np.uint64)
    t0 = time.time()
    for ix in range(n_items):
        bits = item_bits[ix]
        if not bits.any():
            continue
        ua = inv_watched.get(ix)
        if ua is None:
            continue
        rr = np.searchsorted(pool_sorted, ua)
        ok = np.zeros(len(ua), dtype=bool)
        inr = rr < n_pool
        ok[inr] = pool_sorted[rr[inr]] == ua[inr]
        if E is not None:
            # full run: every train user is a pool user by construction
            if not ok.all():
                raise RuntimeError("watched item user missing from pool")
        # smoke (E is None): pool is truncated — watched users outside
        # the sample have no pool row to OR into; they are simply skipped
        if ok.any():
            # BUG fixed 2026-12-06 (bug 20): the old code built
            # inv_pool[perm_pool] = arange, i.e. a ROW -> sorted-position
            # map, and then indexed it with sorted positions (rr) —
            # a position -> ROW lookup. The maps are inverses of each
            # other, so every user's hist bits landed on another user's
            # row (e.g. user 1766's hist went to row 11). perm_pool is
            # the correct position -> row map.
            hist_bits_all[perm_pool[rr[ok]]] |= bits
    del pool_sorted, perm_pool
    print(f"  hist genre bits built for {n_pool:,} pool rows "
          f"({time.time() - t0:.1f}s)", flush=True)

    # ==================================================================
    # STEP 6 — eval bookkeeping (truth, strata, reach, BF slice)
    # ==================================================================
    banner("STEP 6: EVAL BOOKKEEPING (truth, strata, reach@100, BF slice)")
    gt_row_map = table_row_map(gt_users)
    # per POOL ROW: that user's GT row. (BUG fixed 2026-12-06: the old
    # version indexed gt_row_map with the SORTED eval_set array and then
    # assigned the result to eval_pool_rows in POOL order — eval user k's
    # truth size went to pool row k, i.e. a different user. Consequences:
    # reach@100 > 1, inflated MAP, bogus BF "vec" R/MAP.)
    r_pool = gt_row_map[pool_users]
    t_truth = np.zeros(n_pool, dtype=np.int32)
    nz_pool = np.nonzero(r_pool >= 0)[0]
    t_truth[nz_pool] = gt_off[r_pool[nz_pool] + 1] - gt_off[r_pool[nz_pool]]
    assert (t_truth[in_eval] > 0).all()
    eval_pool_rows = np.nonzero(in_eval)[0]
    nz_all = t_truth > 0
    count_guard("eval users with non-empty truth", int(nz_all.sum()),
                None if E is None else len(eval_set))

    w_rank = np.searchsorted(train_users, pool_users)
    assert (w_rank < len(train_users)).all()
    assert np.all(train_users[w_rank] == pool_users)
    wcnt = w_hist_all[w_rank]
    strat = np.where(wcnt < 10, 0, np.where(wcnt < 30, 1, 2)).astype(np.int8)
    del w_rank, wcnt

    # truth inverted index (item -> sorted GLOBAL user ids) + BF slices,
    # built BEFORE the GT arrays are released
    t_lens = gt_off[1:] - gt_off[:-1]
    inv_truth = build_inv(gt_flat.astype(np.int32),
                          np.repeat(gt_users, t_lens).astype(np.int64))
    bf_rows = eval_pool_rows[:BF_SLICE]
    bf_mask = np.zeros(n_pool, dtype=bool)
    bf_mask[bf_rows] = True
    bf_truth = {}
    for i in bf_rows:
        r = int(gt_row_map[int(pool_users[i])])
        bf_truth[int(pool_users[i])] = gt_flat[gt_off[r]:gt_off[r + 1]]
    del gt_off, gt_flat, gt_users, gt_row_map, u_gt

    print(f"  strata: newbie={int((strat == 0).sum()):,} "
          f"mid={int((strat == 1).sum()):,} whale={int((strat == 2).sum()):,}",
          flush=True)
    cov_raw = float(np.unique(pool_items).size) / n_items
    print(f"  coverage@raw (variant-invariant): {cov_raw:.4f} "
          f"(ledger 0.0866)", flush=True)

    # ==================================================================
    # STEP 7 — chunked post-processing + 16 variants
    # ==================================================================
    banner("STEP 7: CHUNKED PORT (novelty, fan-out, 16 variants, eval)")
    shutil.rmtree(PARTIALS, ignore_errors=True)
    os.makedirs(PARTIALS, exist_ok=True)
    acc = {variant_name(p, g, d): {
        "h15": 0.0, "Rsum": 0.0, "tsum": 0.0, "apnorm": 0.0, "M": 0,
        "strata": {s: [0.0, 0.0, 0.0, 0.0, 0] for s in range(3)},
        "xset": [0.0, 0.0, 0.0, 0.0, 0],
        "dup_users": 0, "short_rows": 0,
        "cov": np.zeros(n_items, dtype=bool),
    } for p, g, _gw, d in all_variants()}
    bf_vec = {v: [0.0, 0.0, 0.0, 0.0, 0] for v in CROSSCHECK_VARIANTS}
    bf_py = {v: [0.0, 0.0, 0.0, 0] for v in CROSSCHECK_VARIANTS}
    reach_sum = 0.0
    reach_M = 0
    reach_x_sum = 0.0
    reach_x_M = 0
    n_chunks = (n_pool + CHUNK - 1) // CHUNK
    t_step7 = time.time()
    for ci, i0 in enumerate(range(0, n_pool, CHUNK)):
        i1 = min(i0 + CHUNK, n_pool)
        C = i1 - i0
        t0 = time.time()
        users_c = pool_users[i0:i1]
        flat = pool_items[ar_off[i0]:ar_off[i1]]            # (C*100,) int32
        ratings_c = pool_ratings32[ar_off[i0]:ar_off[i1]].astype(np.float64)
        assert len(flat) == C * POOL_W

        # ---- one (item, user) sorted pass: novelty mask + raw reach ----
        u_loc = np.repeat(np.arange(C, dtype=np.int64), POOL_W)
        uu = users_c[u_loc]
        perm = np.lexsort((uu, flat))
        si = flat[perm]
        uu_s = uu[perm]
        keep = np.ones(len(flat), dtype=bool)
        reach_hits = np.zeros(len(flat), dtype=np.int8)
        uniq, st, ct = np.unique(si, return_index=True, return_counts=True)
        for kx, j in enumerate(uniq):
            s0, c = st[kx], ct[kx]
            seg = uu_s[s0:s0 + c]
            ua = inv_watched.get(int(j))
            if ua is not None:
                pos = np.searchsorted(ua, seg)
                m = pos < ua.size
                if m.any():
                    ok = m & (ua[np.minimum(pos, ua.size - 1)] == seg)
                    keep[s0 + np.nonzero(ok)[0]] = False
            ut = inv_truth.get(int(j))
            if ut is not None:
                pos = np.searchsorted(ut, seg)
                m = pos < ut.size
                if m.any():
                    ok = m & (ut[np.minimum(pos, ut.size - 1)] == seg)
                    # BUG fixed 2026-12-06 (bug 25): E0's reach@100 counts
                    # only NOVEL slots — Hraw = hit & keep
                    # (t5_e0_local.py:840), i.e. re-watched truth items are
                    # excluded by the novelty mask (they cannot be served
                    # from the pool). The old version counted every truth
                    # hit, inflating reach (0.5449 vs E0 0.2760). The keep
                    # mask for this group is already final (watched pass
                    # above ran first in the same iteration).
                    ok = ok & keep[s0:s0 + c]
                    reach_hits[s0 + np.nonzero(ok)[0]] = 1
        # scatter back to slot order (perm: sorted position -> original slot)
        keep_o = np.empty(len(flat), dtype=bool)
        keep_o[perm] = keep
        reach_hits_o = np.empty(len(flat), dtype=np.int8)
        reach_hits_o[perm] = reach_hits
        del uu, perm, si, uu_s, keep, reach_hits, uniq, st, ct
        reach_u = np.zeros(C, dtype=np.int64)
        np.add.at(reach_u, u_loc, reach_hits_o)
        del reach_hits_o
        n_kept = int(keep_o.sum())

        # ---- reach@100 accumulation (RAW pool, eval rows + x rows) ----
        in_eval_c = in_eval[i0:i1]
        in_x_c = in_x[i0:i1]
        t_ev = t_truth[i0:i1]
        reach_sum += float((reach_u[in_eval_c] / t_ev[in_eval_c]).sum())
        reach_M += int(in_eval_c.sum())
        reach_x_sum += float((reach_u[in_x_c] / t_ev[in_x_c]).sum())
        reach_x_M += int(in_x_c.sum())
        del reach_u, t_ev

        # ---- fan-out: each kept slot x its metadata-row multiplicity ----
        k_idx = np.flatnonzero(keep_o)
        del keep_o
        u_k = u_loc[k_idx]
        ix_k = flat[k_idx].astype(np.int32, copy=False)
        rats_k = ratings_c[k_idx]
        del flat, ratings_c, u_loc
        d_k = d_arr[ix_k]
        mst_k = m_start[ix_k]
        counts_k = np.where(d_k > 0, d_k, 1).astype(np.int64)
        N = int(counts_k.sum())
        u_flat = np.repeat(u_k, counts_k)
        ix_flat = np.repeat(ix_k, counts_k)
        cumc = np.cumsum(counts_k)
        starts_k = np.repeat(cumc - counts_k, counts_k)
        m_flat = np.repeat(mst_k, counts_k) + (np.arange(N, dtype=np.int64)
                                               - starts_k)
        seq_flat = np.arange(N, dtype=np.int64) - starts_k
        base_off = np.repeat(rats_k, counts_k)
        base_prod = np.repeat(rats_k * inv_log10[ix_k], counts_k)
        del u_k, ix_k, rats_k, d_k, mst_k, counts_k, cumc, starts_k
        m_row = m_flat.copy()
        m_row[m_flat < 0] = M_meta          # dummy zero row
        overlap = popcount_words(hist_bits_all[i0:i1][u_flat]
                                 & row_bits[m_row])
        del m_flat, m_row
        print(f"  chunk {ci + 1}/{n_chunks}: C={C:,} kept={n_kept:,} "
              f"fan-out rows={N:,} ({time.time() - t0:.1f}s)", flush=True)

        # ---- 16 variants (8 distinct serve orders: don reuses the
        # doff sibling's score order — dedup changes selection, not scores)
        cur_key = None
        for pen, gname, gw, ded in all_variants():
            vname = variant_name(pen, gname, ded)
            if (pen, gname) != cur_key:
                final = base_prod if pen == "prod" else base_off
                if gw > 0.0:
                    final = final * (1.0 + gw * overlap.astype(np.float64))
                # per-user serve order: (score desc, itemIndex asc,
                # meta-row seq asc), users contiguous — a single lexsort
                # over the fan-out arrays. (A stable argsort by -score
                # alone would interleave users across score values and
                # break the per-user block indexing below.)
                perm_f = np.lexsort((seq_flat, ix_flat, -final, u_flat))
                u_s = u_flat[perm_f]
                ix_s = ix_flat[perm_f]
                scf = final[perm_f]
                del final, perm_f
                cur_key = (pen, gname)
            counts_u = np.bincount(u_s, minlength=C)
            if (counts_u < K_NOVEL).any():
                raise RuntimeError(f"{vname}: user with <{K_NOVEL} novel "
                                   f"fan-out rows in chunk {ci}")
            off_u = np.concatenate([[0], np.cumsum(counts_u, dtype=np.int64)])
            pos = off_u[np.arange(C)][:, None] + np.arange(K_NOVEL)[None, :]
            items_s = ix_s[pos]
            scores_s = scf[pos]
            a = acc[vname]
            short_n = 0
            if ded == "doff":
                a["dup_users"] += dup_users_count(items_s)
            else:
                # stable first-occurrence dedup: the (u,item) first seen in
                # serve order (= highest score; ties by item, row-seq)
                # survives
                packed = u_s.astype(np.int64) * n_items + ix_s
                _, first_idx, _cnt_g = np.unique(packed, return_index=True,
                                                return_counts=True)
                g_u = u_s[first_idx]
                g_ix = ix_s[first_idx]
                g_pos = first_idx
                g_sc = scf[first_idx]
                counts_g = np.bincount(g_u, minlength=C)
                if (counts_g < K_NOVEL).any():
                    raise RuntimeError(f"{vname}: user with <15 distinct "
                                       f"novel items (chunk {ci})")
                perm_h = np.lexsort((g_pos, g_u))
                off_g = np.concatenate([[0], np.cumsum(counts_g,
                                                       dtype=np.int64)])
                pos_g = off_g[np.arange(C)][:, None] \
                    + np.arange(K_NOVEL)[None, :]
                items_s = g_ix[perm_h][pos_g]
                scores_s = g_sc[perm_h][pos_g]
                del packed, _cnt_g, g_u, g_ix, g_pos, \
                    g_sc, perm_h, counts_g, off_g, pos_g
            a["short_rows"] += short_n
            # ---- eval (eval-set rows; E0-verified semantics) ----
            rows_ev = np.flatnonzero(in_eval_c)
            if rows_ev.size:
                uu_ev = users_c[rows_ev]
                t_ev2 = t_truth[i0 + rows_ev]
                h15, dedup_hits, ap_num = eval_block(items_s[rows_ev],
                                                    uu_ev, inv_truth, t_ev2)
                ap_norm = ap_num / t_ev2
                a["h15"] += float(h15.sum())
                # R@15 = production semantics: per-user mean of
                # dedup_hits/|truth| (NOT pooled sum(dedup)/sum(|truth|))
                a["Rsum"] += float((dedup_hits.astype(np.float64)
                                    / t_ev2).sum())
                a["tsum"] += float(t_ev2.sum())
                a["apnorm"] += float(ap_norm.sum())
                a["M"] += int(rows_ev.size)
                s_local = strat[i0 + rows_ev]
                for s in range(3):
                    m_s = s_local == s
                    if m_s.any():
                        a["strata"][s][0] += float(h15[m_s].sum())
                        a["strata"][s][1] += float(
                            (dedup_hits[m_s].astype(np.float64)
                             / t_ev2[m_s]).sum())
                        a["strata"][s][2] += float(t_ev2[m_s].sum())
                        a["strata"][s][3] += float(ap_norm[m_s].sum())
                        a["strata"][s][4] += int(m_s.sum())
                m_x = in_x_c[rows_ev]
                if m_x.any():
                    a["xset"][0] += float(h15[m_x].sum())
                    a["xset"][1] += float(
                        (dedup_hits[m_x].astype(np.float64)
                         / t_ev2[m_x]).sum())
                    a["xset"][2] += float(t_ev2[m_x].sum())
                    a["xset"][3] += float(ap_norm[m_x].sum())
                    a["xset"][4] += int(m_x.sum())
            # ---- coverage (distinct served items) ----
            a["cov"][np.unique(items_s)] = True
            # ---- pure-Python cross-check rows + slice metrics ----
            if (pen, gname, ded) in CROSSCHECK_VARIANTS:
                rows_bf = np.flatnonzero(bf_mask[i0:i1])
                if rows_bf.size:
                    uu_bf = users_c[rows_bf]
                    t_bf = t_truth[i0 + rows_bf]
                    h15b, db, apb = eval_block(items_s[rows_bf], uu_bf,
                                              inv_truth, t_bf)
                    bfv = bf_vec[(pen, gname, ded)]
                    bfv[0] += float(h15b.sum())
                    bfv[1] += float((db.astype(np.float64) / t_bf).sum())
                    bfv[2] += float(t_bf.sum())
                    bfv[3] += float((apb / t_bf).sum())
                    bfv[4] += int(rows_bf.size)
                    for rbf in rows_bf:
                        P_, R_, MAP_ = brute_force_prm(
                            [int(x) for x in items_s[rbf]],
                            bf_truth[int(users_c[rbf])])
                        bfp = bf_py[(pen, gname, ded)]
                        bfp[0] += P_
                        bfp[1] += R_
                        bfp[2] += MAP_
                        bfp[3] += 1
            # ---- partial table (als_novel schema, pool row order) ----
            os.makedirs(f"{PARTIALS}/{vname}", exist_ok=True)
            pq.write_table(pa.table({
                "userIndex": pa.array(users_c, type=pa.int32()),
                "predicted_items": pa.array(items_s.tolist(),
                                            type=pa.list_(pa.int32())),
                "genre_scores": pa.array(round4_spark(scores_s).tolist(),
                                         type=pa.list_(pa.float64())),
            }, schema=OUT_SCHEMA),
                f"{PARTIALS}/{vname}/part-{ci:05d}.parquet")
            del items_s, scores_s, counts_u, off_u, pos
        del u_flat, ix_flat, seq_flat, base_off, base_prod, overlap, \
            in_eval_c, in_x_c, u_s, ix_s, scf, cur_key
        if ci % 2 == 0 or ci == n_chunks - 1:
            print(f"  chunk {ci + 1}/{n_chunks} done "
                  f"({time.time() - t0:.1f}s; step7 elapsed "
                  f"{time.time() - t_step7:.0f}s)", flush=True)

    # ==================================================================
    # STEP 8 — assemble + verify every variant table
    # ==================================================================
    banner("STEP 8: ASSEMBLE + VERIFY 16 TABLES")
    all_vnames = [variant_name(p, g, d) for p, g, _gw, d in all_variants()]
    ver = {}
    top1_prod = None
    score1_prod = None
    prod_vname = variant_name("prod", "g015", "doff")
    for vname in all_vnames:
        files = sorted(glob.glob(f"{PARTIALS}/{vname}/part-*.parquet"))
        if len(files) != n_chunks:
            raise RuntimeError(f"{vname}: {len(files)} != {n_chunks} parts")
        t = pq.read_table(files)
        if len(t) != n_pool:
            raise RuntimeError(f"{vname}: {len(t)} != {n_pool} rows")
        ucol = t["userIndex"].to_numpy()
        if not np.array_equal(ucol, pool_users):
            raise RuntimeError(f"{vname}: userIndex order != pool order")
        off, vals = list_col(t, "predicted_items")
        sc_off, sc_vals = list_col(t, "genre_scores")
        w = np.diff(off)
        if not (w == np.diff(sc_off)).all():
            raise RuntimeError(f"{vname}: items/scores widths differ")
        n_short = int((w < K_NOVEL).sum())
        # padded matrix for amnesia + dup QA
        lens = w.astype(np.int64)
        tot = int(lens.sum())
        k_rep = (np.arange(tot, dtype=np.int64)
                 - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]),
                             lens))
        pm = np.full(n_pool * K_NOVEL, -1, dtype=np.int32)
        pm[np.repeat(np.arange(n_pool, dtype=np.int64), lens) * K_NOVEL
           + k_rep] = vals[np.repeat(off[:-1], lens) + k_rep].astype(np.int32)
        pm = pm.reshape(n_pool, K_NOVEL)
        n_amn = amnesia_slots(pm, pool_users, inv_watched)
        dup_n = dup_users_count(pm)
        ver[vname] = {"n": n_pool, "n_short": n_short, "amn": n_amn,
                      "dup": dup_n}
        if vname == prod_vname:
            top1_prod = pm[:, 0].copy()
            score1_prod = sc_vals[sc_off[:-1]]
        del t, off, vals, sc_off, sc_vals, ucol, lens, tot, k_rep, pm
        print(f"  {vname}: rows={n_pool:,} short={n_short} "
              f"amnesia={n_amn} dup_users={dup_n:,}", flush=True)

    # top-1 vs saved als_novel (prod cell), all pool rows. ORDER-AWARE:
    # saved slot order is a non-deterministic collect_list artifact (E1
    # finding: 572 rows carry their max-score item at slot 14; positional
    # top-1 is structurally capped at ~99.9785%), so ok = positional match
    # OR port top-1 within 2 round-4 ticks of the saved row's max score
    # (= port top-1 sits in a saved max-score slot; same expression both
    # sides — ALSModelPipeline.py:68/84 — so only numpy-vs-Spark log10
    # ulp can straddle a tick; a real bug moves scores by >=1e-3 = 10 ticks)
    valid = saved_items[:, 0] != -1
    n_valid = int(valid.sum())
    port_t1 = top1_prod[valid]
    saved_t1 = saved_items[valid, 0]
    pos_mask = port_t1 == saved_t1
    saved_max4 = saved_scores[valid].max(axis=1)
    tie_mask = np.abs(round4_spark(score1_prod[valid]) - saved_max4) <= 2.2e-4
    top1_mask = pos_mask | tie_mask
    top1_rate = int(top1_mask.sum()) / n_valid
    pos_rate = int(pos_mask.sum()) / n_valid
    score1_match = int((round4_spark(score1_prod[valid])
                        == saved_scores[valid, 0]).sum())
    print(f"  top-1 vs saved als_novel (order-aware): "
          f"{int(top1_mask.sum()):,}/{n_valid:,} = {top1_rate:.4%} "
          f"(guard >= {TOP1_GUARD:.2%}); positional-only {pos_rate:.4%} "
          f"(E1 artifact cap ~99.9785%); top-1 score match {score1_match:,}",
          flush=True)

    # ==================================================================
    # STEP 9 — metrics, sanity gate, cross-checks, reports
    # ==================================================================
    banner("STEP 9: METRICS + SANITY GATE + CROSS-CHECKS + REPORTS")
    reach_G = reach_sum / reach_M if reach_M else 0.0
    reach_x = reach_x_sum / reach_x_M if reach_x_M else 0.0
    print(f"  reach@100 on G = {reach_G:.4f} | on E0 intersection set = "
          f"{reach_x:.4f} (E0: 0.2760)", flush=True)

    grid_rows = []
    metrics = {}
    for v in all_variants():
        vname = variant_name(v[0], v[1], v[3])
        a = acc[vname]
        P = a["h15"] / (K_NOVEL * a["M"]) if a["M"] else 0.0
        R = a["Rsum"] / a["M"] if a["M"] else 0.0
        MAP = a["apnorm"] / a["M"] if a["M"] else 0.0
        cov_n = float(a["cov"].sum()) / n_items
        lift = R / reach_G if reach_G else 0.0
        xr = a["xset"][1] / a["xset"][4] if a["xset"][4] else 0.0
        xp = (a["xset"][0] / (K_NOVEL * a["xset"][4])
              if a["xset"][4] else 0.0)
        xm = a["xset"][3] / a["xset"][4] if a["xset"][4] else 0.0
        metrics[vname] = {"P": P, "R": R, "MAP": MAP, "cov_n": cov_n,
                          "lift": lift, "xR": xr, "xP": xp, "xMAP": xm}
        grid_rows.append([vname, v[0], v[1], v[3],
                          f"{P:.6f}", f"{R:.6f}", f"{MAP:.6f}",
                          f"{cov_n:.6f}", f"{lift:.6f}",
                          ver[vname]["dup"], ver[vname]["n_short"],
                          f"{xr:.6f}", f"{xp:.6f}", f"{xm:.6f}"])
    write_csv(f"{REPORT_DIR}/rank_grid.csv",
              ["variant", "penalty", "genre", "dedup", "P15", "R15", "MAP",
               "cov_novel", "in_pool_lift", "dup_users", "short_rows",
               "xset_R15", "xset_P15", "xset_MAP"],
              grid_rows)

    strata_rows = []
    strata_names = ("newbie(<10)", "mid(10-29)", "whale(>=30)")
    for v in all_variants():
        vname = variant_name(v[0], v[1], v[3])
        a = acc[vname]
        for s in range(3):
            sh, sd, st_, sa, n_s = a["strata"][s]
            if not n_s:
                continue
            strata_rows.append([vname, strata_names[s], n_s,
                                f"{sh / (K_NOVEL * n_s):.6f}",
                                f"{sd / n_s:.6f}",
                                f"{sa / n_s:.6f}"])
    write_csv(f"{REPORT_DIR}/rank_strata.csv",
              ["variant", "stratum", "users", "P15", "R15", "MAP"],
              strata_rows)

    prod = metrics[prod_vname]
    gate_ok = True
    if SMOKE:
        print("  SANITY: ledger comparison is full-run only; smoke sample "
              f"values P={prod['P']:.4f} R={prod['R']:.4f} "
              f"MAP={prod['MAP']:.4f} (full-run gate target "
              "0.0321/0.0989/0.0319)", flush=True)
    else:
        for name, val, exp in (("P@15", prod["P"], LEDGER_ALS["P"]),
                               ("R@15", prod["R"], LEDGER_ALS["R"]),
                               ("MAP", prod["MAP"], LEDGER_ALS["MAP"])):
            ok = abs(val - exp) <= SANITY_TOL
            gate_ok = gate_ok and ok
            print(f"  SANITY {name}: {val:.4f} (ledger {exp:.4f}, "
                  f"tol {SANITY_TOL:g}) -> {'PASS' if ok else 'MISMATCH'}",
                  flush=True)
        if not gate_ok:
            print("  SANITY FAILED — run aborted; results NOT quoted; NO GCS "
                  "writes.", flush=True)
            sys.exit(1)

    dup_ok = top1_ok = po_ok = re_ok = True
    if not SMOKE:
        dup_exp = EXPECTED["als_novel_dup_users"]
        dup_port = ver[prod_vname]["dup"]
        dup_ok = abs(dup_port - dup_exp) <= DUP_TOL * dup_exp
        print(f"  [xcheck] port prod/doff dup users = {dup_port:,} vs saved "
              f"{dup_exp:,} (tol 1%) -> "
              f"{'PASS' if dup_ok else 'FAIL'}", flush=True)
        top1_ok = top1_rate >= TOP1_GUARD
        print(f"  [xcheck] top-1 match {top1_rate:.4%} (guard "
              f"{TOP1_GUARD:.2%}) -> {'PASS' if top1_ok else 'FAIL'}",
              flush=True)
        po = metrics[variant_name("off", "goff", "doff")]
        po_diff = abs(po["xR"] - EXPECTED["pool_order_r15_xset"])
        po_ok = po_diff <= XCHECK_TOL
        print(f"  [xcheck] pool-order R@15 on x-set = {po['xR']:.4f} "
              f"(E0 0.1153, diff {po_diff:.2e}, tol {XCHECK_TOL:g}) -> "
              f"{'PASS' if po_ok else 'FAIL'}", flush=True)
        re_diff = abs(reach_x - EXPECTED["reach100_xset"])
        re_ok = re_diff <= XCHECK_TOL
        print(f"  [xcheck] reach@100 on x-set = {reach_x:.4f} "
              f"(E0 0.2760, diff {re_diff:.2e}, tol {XCHECK_TOL:g}) -> "
              f"{'PASS' if re_ok else 'FAIL'}", flush=True)

    bf_ok = True
    for v in CROSSCHECK_VARIANTS:
        vname = variant_name(*v)
        bfv, bfp = bf_vec[v], bf_py[v]
        if not bfp[3]:
            continue
        vP = bfv[0] / (K_NOVEL * bfv[4])
        vR = bfv[1] / bfv[4]
        vM = bfv[3] / bfv[4]
        pP, pR, pM = bfp[0] / bfp[3], bfp[1] / bfp[3], bfp[2] / bfp[3]
        ok = (abs(vP - pP) <= BF_TOL and abs(vR - pR) <= BF_TOL
              and abs(vM - pM) <= BF_TOL)
        bf_ok = bf_ok and ok
        print(f"  [xcheck BF {bf_py[v][3]:,} users] {vname}: vec P/R/MAP "
              f"{vP:.4f}/{vR:.4f}/{vM:.4f} vs python "
              f"{pP:.4f}/{pR:.4f}/{pM:.4f} -> "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    if not (dup_ok and top1_ok and po_ok and re_ok and bf_ok) and not SMOKE:
        print("  CROSS-CHECK FAILED — run aborted; NO GCS writes.",
              flush=True)
        sys.exit(1)

    # ---- report ----
    best = {m: max(metrics, key=lambda k: metrics[k][m])
            for m in ("P", "R", "MAP")}
    dedup_deltas = {}
    for pen in PENALTIES:
        for gname, _ in GENRE_WEIGHTS:
            dedup_deltas[(pen, gname)] = (
                metrics[variant_name(pen, gname, "don")]["R"]
                - metrics[variant_name(pen, gname, "doff")]["R"])
    dedup_mean = float(np.mean(list(dedup_deltas.values())))
    beat_R = [v for v in all_vnames if metrics[v]["R"] >= APRIORI_BAR["R"]]
    beat_P = [v for v in all_vnames if metrics[v]["P"] >= APRIORI_BAR["P"]]
    beat_MAP = [v for v in all_vnames
                if metrics[v]["MAP"] >= APRIORI_BAR["MAP"]]
    prod_off = metrics[variant_name("off", "goff", "doff")]
    md = f"""# T5 RR — re-rank ablation + tuning + dedup grid (J6)

Mode: **{MODE}** — run {time.strftime('%Y-%m-%d %H:%M', time.localtime())},
{MODE} of the user-approved experiment (2026-12-06). Driver-side
pyarrow/numpy port of the production post-processing
(`utils/ALSModelPipeline.py:23-96`, read-only); no retrain, no re-prep,
no Spark, no YARN. Pool = saved `als_raw_recs`
({n_pool:,} users x {POOL_W}, saved ratings; E0 verified saved ratings ==
factor product). Eval set G = novel ∩ ground ∩ train = {len(eval_set):,}
users (all non-empty truth); E0 true-intersection x-set = {len(x_set):,}.

## Sanity gate ({prod_vname} vs production ledger)
P/R/MAP = {prod['P']:.4f}/{prod['R']:.4f}/{prod['MAP']:.4f}
(ledger 0.0321/0.0989/0.0319, tol 5e-4) — {'n/a (smoke sample values)' if SMOKE else ('PASS' if gate_ok else 'FAIL')}
## Cross-checks
- fan-out reproduction: port prod/doff dup users = {ver[prod_vname]['dup']:,}
  vs saved {EXPECTED['als_novel_dup_users']:,} (tol 1%) —
  {'n/a (smoke)' if SMOKE else ('PASS' if dup_ok else 'FAIL')}
- top-1 vs saved als_novel = {top1_rate:.4%} (guard 99.99%) —
  {'n/a (smoke)' if SMOKE else ('PASS' if top1_ok else 'FAIL')};
  top-1 score match {score1_match:,}
- pool-order R@15 on x-set = {prod_off['xR']:.4f} vs E0 0.1153 (tol 1e-3) —
  {'n/a (smoke)' if SMOKE else ('PASS' if po_ok else 'FAIL')}
- reach@100: G = {reach_G:.4f}, x-set = {reach_x:.4f} vs E0 0.2760 —
  {'n/a (smoke)' if SMOKE else ('PASS' if re_ok else 'FAIL')}
- pure-Python recomputation ({BF_SLICE:,} users, 4 corner variants,
  tol 1e-3) — {'PASS' if bf_ok else 'FAIL'}
- coverage@raw = {cov_raw:.4f} (variant-invariant; ledger 0.0866)
- amnesia: {max(vv['amn'] for vv in ver.values())} slots across all 16
  tables (target 0)
- formatting: short rows (<15) per variant =
  {', '.join(f"{vn.split('rr_t5_')[-1][:12]}:{ver[vn]['n_short']}" for vn in all_vnames)}
  (all expected 0: whale cap 40 watched -> >=60 novel candidates)

## 16-cell grid (eval set G = {len(eval_set):,})
| variant | P@15 | R@15 | MAP | cov@novel | lift | ΔR vs prod | ΔR vs Apriori |
|---|---|---|---|---|---|---|---|
"""
    for vname in all_vnames:
        m = metrics[vname]
        md += (f"| {vname} | {m['P']:.4f} | {m['R']:.4f} | "
               f"{m['MAP']:.4f} | {m['cov_n']:.4f} | {m['lift']:.4f} | "
               f"{m['R'] - prod['R']:+.4f} | "
               f"{m['R'] - APRIORI_BAR['R']:+.4f} |\n")
    md += f"""
Best per metric: P = {best['P']} ({metrics[best['P']]['P']:.4f}),
R = {best['R']} ({metrics[best['R']]['R']:.4f}),
MAP = {best['MAP']} ({metrics[best['MAP']]['MAP']:.4f}).

## Dedup (BUG #7) effect
Mean ΔR (don - doff) over the 8 penalty/genre combos:
**{dedup_mean:+.4f}** (E0 estimate: ~+0.0020).
Per combo: {', '.join(f"{p}/{g}: {d:+.4f}" for (p, g), d in dedup_deltas.items())}.

## Beats-Apriori verdict (bar P/R/MAP = 0.0359/0.1117/0.0367)
- R@15 beats bar: {beat_R if beat_R else 'NO variant'}
- P@15 beats bar: {beat_P if beat_P else 'NO variant'}
- MAP beats bar: {beat_MAP if beat_MAP else 'NO variant'}
- Pool-order baseline (off/goff/doff) on G: R@15 = {prod_off['R']:.4f}
  vs Apriori 0.1117 — {'ALS pool order BEATS the bar' if prod_off['R'] >= APRIORI_BAR['R'] else 'below the bar on G'}
  (E0 measured 0.1153 on the x-set).

## Honest lever read
- The re-rank (penalty+genre, prod weights) moves production from
  pool-order R@15 {prod_off['R']:.4f} to {prod['R']:.4f} on G —
  the ablation shows the penalty+genre stage is {'costing' if prod['R'] < prod_off['R'] else 'helping'}
  {abs(prod['R'] - prod_off['R']):.4f} R@15 relative to raw pool order.
- Dedup alone recovers {dedup_mean:+.4f} R@15 (duplicate slots from the
  un-de-duplicated item_genres left join; mechanism: {int((d_arr >= 2).sum())} catalog items
  carry 2-5 distinct metadata rows, fan-out max {int(d_arr.max())}x).
- No variant is a production change yet: dedup stays an experimental arm
  until the user reviews these results (permanent fix = separate
  decision, per mission constraints).

## Provenance
- Inputs: /tmp/opencode/e0_mirror (md5-verified GCS mirror of the
  2026-12-01 checkpoint: als_raw_recs/als_novel/ground_data/
  indexed_train/item_lookup/item_popularity/apriori_raw_recs),
  /tmp/opencode/e1_catalog/2026-12-01 (catalog, E1 download),
  /tmp/opencode/e1_catalog/meta_rows.pkl (E1 metadata cross-check, exact).
- GCS (full run): gs://wynk-ml-workspace/_temp/harshith/als/rr_t5_*/
  (16 folders x {n_chunks} parts each; als_novel schema; row counts
  guarded pre-upload + object-level size verify + read-back after).
- Script: scripts/t5_rr_grid.py (new; no user code modified).
- Resume: report /tmp/opencode/t5_reports/rank_results.md,
  rank_grid.csv, rank_strata.csv; log /tmp/opencode/t5_rr_smoke.log /
  t5_rr_local.log.
"""
    with open(f"{REPORT_DIR}/rank_results.md", "w") as f:
        f.write(md)
    print(f"  [report] wrote {REPORT_DIR}/rank_results.md", flush=True)

    # ==================================================================
    # STEP 10 — GCS upload + verify (full run only)
    # ==================================================================
    if SMOKE:
        banner("STEP 10: SMOKE — NO GCS WRITES")
        print(f"  (GCS writes are full-run only; inspect partials under "
              f"{PARTIALS})", flush=True)
    else:
        banner("STEP 10: GCS UPLOAD + VERIFY (rr_t5_* only)")

        def gsutil(*a, allow_empty=False):
            # BUG fixed 2026-12-06 (bug 26): `gsutil ls` on a prefix with NO
            # objects exits 1 with "One or more URLs matched no objects" —
            # which is exactly what the pre-check must accept. Only genuine
            # failures raise; allow_empty maps the no-objects state to "".
            r = subprocess.run(["gsutil", *a], capture_output=True,
                               text=True, timeout=3600)
            if r.returncode != 0:
                if allow_empty and "matched no objects" in \
                        (r.stdout + r.stderr):
                    return ""
                raise RuntimeError(f"gsutil {' '.join(a)} failed:\n"
                                   f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            return r.stdout

        # BUG fixed 2026-12-06 (bug 26, part 2): a BARE url
        # (gs://.../rr_t5_) is an exact-object-name lookup in gsutil, NOT a
        # prefix scan — it returns "no objects" even with 224 objects under
        # it, so the old pre-check was a silent no-op that would always
        # "pass" (and the post-upload verify could never succeed). Wildcard
        # + -r is the real prefix scan in both places.
        pre = gsutil("ls", "-r", f"{GCS_ROOT}/rr_t5_*", allow_empty=True)
        if pre.strip():
            raise RuntimeError("existing rr_t5_* objects on GCS — aborting "
                               "to avoid overwrite:\n" + pre[:2000])
        for vname in all_vnames:
            # gsutil appends the source directory basename to the dest
            # (verified 2026-12-06 with a layout probe), so dest = GCS_ROOT/
            # and the folder name comes from the local dir name
            gsutil("cp", "-r", f"{PARTIALS}/{vname}", f"{GCS_ROOT}/")
            print(f"  uploaded {vname}/ ({n_chunks} parts)", flush=True)
        out = gsutil("ls", "-L", "-r", f"{GCS_ROOT}/rr_t5_*")
        # BUG fixed 2026-12-06 (bug 26, part 3): this gsutil version emits
        # per-object METADATA BLOCKS for ls -L —
        #   gs://.../part-00000.parquet:\n    Content-Length:  11153978
        # — not "SIZE URI" lines (the old parser read the token before the
        # URL and parsed the pseudo-dir headers too). Parse the blocks:
        # top-level "gs://...:" headers, object = header not ending in "/",
        # size = Content-Length of the following indented block.
        remote = {}
        lines = out.splitlines()
        pending = None
        for line in lines:
            if line.startswith("gs://") and line.endswith(":"):
                url = line[:-1]
                pending = None if url.endswith("/") else url
            elif pending is not None and "Content-Length:" in line:
                remote[pending] = int(line.split()[-1])
                pending = None
        local = {}
        for vname in all_vnames:
            for f in sorted(glob.glob(f"{PARTIALS}/{vname}/part-*.parquet")):
                key = GCS_ROOT + "/" + os.path.relpath(f, PARTIALS)
                local[key] = os.path.getsize(f)
        n_bad = 0
        for k, sz in local.items():
            if k not in remote or remote[k] != sz:
                n_bad += 1
                print(f"  MISMATCH {k}: local={sz} remote={remote.get(k)}",
                      flush=True)
        if n_bad or len(remote) != len(local):
            raise RuntimeError(f"GCS verify failed: {len(remote)}/{len(local)}"
                               f" objects, {n_bad} size mismatches")
        print(f"  [verify] {len(remote)} objects on GCS, all sizes match "
              f"local", flush=True)
        os.makedirs(READBACK, exist_ok=True)
        for vname, part in GCS_READBACK_FILES:
            dest = f"{READBACK}/{vname}_part{part}.parquet"
            gsutil("cp", f"{GCS_ROOT}/{vname}/part-{part:05d}.parquet",
                   dest)
            t = pq.read_table(dest)
            exp_rows = min(CHUNK, n_pool - part * CHUNK)
            if len(t) != exp_rows:
                raise RuntimeError(f"read-back {vname} part{part}: "
                                   f"{len(t)} != {exp_rows}")
            off_r, vals_r = list_col(t, "predicted_items")
            wd = np.diff(off_r)
            if int(wd.min()) != K_NOVEL or int(wd.max()) != K_NOVEL:
                raise RuntimeError(f"read-back {vname} part{part}: width "
                                   f"!= {K_NOVEL}")
            print(f"  [readback] {vname} part-{part:05d}: rows="
                  f"{len(t):,} width={K_NOVEL} OK", flush=True)

    print(f"\nTOTAL elapsed: {time.time() - t_start:.0f}s ({MODE}) — DONE",
          flush=True)


if __name__ == "__main__":
    main()
