# ALS vs Apriori — How the Comparison Works, End to End

Companion to `pipeline_flowcharts.md`. This doc walks the code in execution
order — from the first config dict down to the head-to-head in
`compare_models.ipynb` — and then gives a deep, block-by-block breakdown of
the two files most readers find opaque: **`utils/AprioriModelPipeline.py`**
(the "no-training" engine) and **`utils/RecommendationEvaluator.py`** (the
referee). Every claim cites file + line range.

> Note on numbers: metric values quoted here are either from the
> 2026-12-01 anchor snapshot (run 2026-12-02 — the current valid
> same-snapshot record) or from the stored outputs inside
> `compare_models.ipynb` (2026-09-06 anchor run — clearly labeled where used).
> Canonical numbers live in `ALS_Journal.ipynb` and the tracker's integrity
> ledger.

---

## 0. The big picture

Two different engines each produce, for every user, two tables:

| Table | Meaning |
|---|---|
| `*_raw_recs` | Top-K candidate list, **before** novelty filtering — used only for the coverage metric |
| `*_novel` | Top-15 **never-watched** items — what Precision/Recall/MAP are scored on |

Both models' tables are precomputed and live on GCS. The comparison never
retrains anything: it loads both pairs of tables that were built from the
**same data build** (one shared `DataPreparation` → one set of integer user/item
indices) and runs one shared, model-agnostic evaluation on both. That single
shared data build is what makes the comparison valid.

```
GCS raw history ──► DataPreparation ──► default_checkpoint (indices + ground truth)
                              │
          ┌───────────────────┴───────────────────┐
          ▼                                       ▼
   ALSModelPipeline                        AprioriModelPipeline
   (train + post-process)                  (no training; consumes precomputed
          │                                item-item sims from an upstream job)
          ▼                                       ▼
   als_checkpoint: raw+novel             apriori_checkpoint: raw+novel
          │                                       │
          └───────────────────┬───────────────────┘
                              ▼
              RecommendationEvaluator (one model-agnostic suite)
                              ▼
              compare_models.ipynb (load both → same suite → diff)
```

---

## 1. Where the code starts: config + one Spark session

`utils/config.py` is a plain dict — every path, window and threshold lives here:

```python
CONFIG = {
    "base_date_str": "2026-12-01",     # anchor; test = last 30 days, train = the 90 before
    "db_path": ".../catalog-db/",
    "temp_path": "gs://wynk-ml-workspace/_temp/harshith/als",   # all checkpoints
    "test_days": 30, "train_days": 90,
    "playtime_history_path": "gs://.../daily_user_watch_history_new",
    "click_history_path":    "gs://.../daily_user_click_watch_history_new",
    "apriori_results_path":  "gs://.../xstream/clickApriori/",
    "apriori_results_day":   "2026-12-01",   # the ONE precomputed sim day used
    "distinct_user_content_threshold": 3
}

ALS_MODEL_PARAMS = {
    "maxIter": 15, "coldStartStrategy": "drop",
    "rank": 50,        # factor count
    "alpha": 10.0,     # confidence offset (implicit-preference regularization)
    "k_novel": 15,     # final list length
    "k_raw_recs": 100, # raw pool size before novelty filtering
    "implicitPrefs": True,
    "regParam": 0.05   # (1/20th of Spark's default 1.0 — a deliberate choice)
}
```

`connect_spark_session()` (`utils/dataPipeline.py:12-38`) is the single entry
point to Spark (PySpark 3.5 on YARN; note the one-line `deployMode=client`
fix, BUG #5). The workflow notebook `trainAndLoad.ipynb` drives everything:
**Scenario A** = full training run (data prep → save data checkpoint →
`train_ALS` → save model checkpoint); **Scenario B** = load + evaluate.
`compare_models.ipynb` assumes both checkpoints already exist on GCS.

---

## 2. The shared foundation: `DataPreparation` (utils/dataPipeline.py)

Both models hang off this object, so one build = one consistent world.

**a) Read history, keep only users present in both windows** —
`_read_and_filter_data()` (dataPipeline.py:103-132) reads the daily GCS
parquet partitions, splits test (0–29 days before anchor) vs train
(90–29 days before), then:

```python
common_users = train_users.join(test_users, on="userId", how="inner")
```

Only users who exist in **both** windows survive — every evaluated user has
real ground truth by construction.

**b) Turn watching into "confidence"** — playtime per (user, item) is summed
(`_aggregate_user_playtime`, :134-146); items seen by <5 users are dropped,
then within each item the users are `percent_rank`ed and bucketed
(`_assign_confidence_scores`, :148-171):

```python
F.when(F.col("rank") <= 0.20, 0.2)
 .when(F.col("rank") <= 0.40, 1.0)
 .when(F.col("rank") <= 0.60, 2.0)
 .when(F.col("rank") <= 0.80, 3.0)
 .otherwise(4.0)
```

i.e. "how hard did this user watch this item, relative to everyone else who
watched it" → 0.2 (lightest 20%) … 4.0 (hardest 20%). Clicks are unioned in
at a flat `confidence = 2.0` (only `quality_click_flag == 1`);
`MATCH`/`HIGHLIGHTS` ids are filtered; the catalog metadata (TV + movie
parquets, `published == True`, `XstreamContentIds` exploded) is loaded
(`prepare_features_and_metadata`, :188-252).

**c) `build_indices_and_ground_truth()`** (dataPipeline.py:315-388) — the
critical step:

```python
# STEP 1 — cap power users at 40 items (keep highest-confidence)
train_data = train_data.withColumn("row_num", F.row_number().over(whale_window)) \
    .filter(F.col("row_num") <= 40)
# STEP 2 — item popularity stats (kept for inference; NOT applied to training)
item_popularity = item_popularity.withColumn("popularity_penalty",
    1.0 / F.log10(F.col("user_count") + 10.0))
# activity threshold — users with < 3 distinct items dropped
als_input_base = train_data.filter(F.col("distinct_content_count") >= 3)
# BUILD LOOKUPS — deterministic id → index
distinct_users = self._build_index_lookup(valid_users, "userId", "userIndex")
distinct_items = self._build_index_lookup(als_input_base, "item_id", "itemIndex")
```

`_build_index_lookup` (:299-313) is the **BUG #1 fix**: `distinct → sortBy →
zipWithIndex`. Sorting before `zipWithIndex` makes the id→index mapping a pure
function of the id set, so rebuilding the same data always yields the same
integer indices. Without it, a rebuilt data checkpoint silently permuted every
index, and a model checkpoint from the older build evaluated to ~0.0002
precision (the 250× collapse, Jul 13).

Outputs:
- `indexed_train` = `(userIndex, itemIndex, confidence)` — the training matrix
- `ground_data` = per user, `collect_set(itemIndex)` over the **test window**
  — the actual future watches the evaluator scores against (dataPipeline.py:388)

All of it is written to GCS as `default_checkpoint/` (`save_data_checkpoint`,
:394-424).

---

## 3. Engine A: ALS (utils/ALSModelPipeline.py)

**Training** — `train_ALS()` (:99-125) is plain PySpark implicit ALS:

```python
als = ALS(userCol="userIndex", itemCol="itemIndex", ratingCol="confidence",
          implicitPrefs=True, maxIter=15, rank=50, alpha=10.0, regParam=0.05)
self.als_model = als.fit(train_data)
self.als_raw_recs = self.als_model.recommendForAllUsers(k_raw_recs)   # top-100, UNFILTERED
```

**Post-processing** — `_generate_novel_recommendations()` (:23-97) turns the
top-100 raw into the scored top-15, in three operations:

```python
# 1) novelty: drop everything the user already watched
#    (watched set taken straight from indexed_train — the BUG #2 fix)
.filter(~F.expr("array_contains(coalesce(watched_items, array()), itemIndex)"))
# 2) popularity penalty: damp blockbusters
.withColumn("base_score", F.col("als_rating") / F.log10(F.col("user_count") + 10.0))
# 3) genre boost: reward items sharing genres with the user's history
.withColumn("final_score", F.col("base_score") * (1.0 + (0.15 * F.col("genre_overlap_count"))))
# row_number() per user on final_score desc → top 15
# → als_novel (userIndex, predicted_items, genre_scores)
```

`save_model_checkpoint()` (:127-138) writes `als_checkpoint/` on GCS:
`als_model` (weights) + `als_raw_recs` + `als_novel`.

---

## 4. Engine B — DEEP DIVE: `AprioriModelPipeline.py`

This pipeline has **no training step at all**. It consumes a precomputed
item↔item similarity matrix that an upstream job (Apriori association mining
over click data) refreshes daily on GCS under `xstream/clickApriori/`, pinned
to one day via `apriori_results_day`. The "model" is that static matrix; this
class only maps it onto our users and scores them.

The one public method that matters for the comparison is
`generate_recommendations(k_novel=15, k_raw=50)` (:19-123). Block by block:

### Block 0 — session side effect (:23)

```python
self.spark.conf.set("spark.sql.shuffle.partitions", "200")
```

A **global** session mutation (comment: reduced from 2000 to cut task
overhead on shuffles). It affects every job run in the same session after
this line — flagged as refactor option B5 (a latent side effect), so far
harmless.

### Block 1 — read ONE pinned sim partition (:31-45)

```python
apriori_df = self.spark.read.parquet(
    f"{self.config['apriori_results_path']}day={self.config['apriori_results_day']}")
```

Each `day=` partition is a full snapshot: one row per click-active item
(18,241 rows for day=2026-12-01), with a pre-ranked array
`similar_items: array<struct<item_id: string, score: double>>` — the anchor
item's top similar items. Reading only the pinned partition is the **BUG #6
fix**: the upstream job changed its schema on 2026-11-09 (score FLOAT→DOUBLE
plus side fields), and Spark 3.5 cannot merge the two schema families across
the 757 partitions — a directory-level read dies with
`CANNOT_MERGE_INCOMPATIBLE_DATA_TYPE`. Fail-fast `ValueError` if the pinned
day is empty.

**Provenance caveat:** the sims were mined by an upstream team's job on click
data; the training window of that job is not ours. That's why the comparison
records the sim day explicitly (see `apriori.info()`).

### Block 2 — slice to top-20, explode into edges (:47-58)

```python
exploded_sim = apriori_df.withColumn("top_sim_items",
        F.expr("slice(similar_items, 1, 20)")) \
    .select(F.col("item_id"), F.explode("top_sim_items").alias("sim_item")) \
    .select(F.col("item_id").alias("source_item_id"),
            F.col("sim_item.item_id").alias("rec_item_id"),
            F.col("sim_item.score").alias("raw_score"))
```

`slice(..., 1, 20)` keeps only the first 20 similar items per anchor (the
array is already ranked descending upstream), capping the edge count at
~items × 20 (~365k edges before index filtering). Explode turns each
(anchor, similar) pair into one row: a directed **edge** `source_item →
rec_item` with weight `raw_score`.

### Block 3 — map string IDs to integer indices, broadcast (:60-66)

```python
item_lookup = F.broadcast(self.data_prep.item_lookup.cache())
indexed_sim = exploded_sim.join(item_lookup, exploded_sim.source_item_id == item_lookup.item_id, "inner") \
    .select(F.col("itemIndex").alias("source_itemIndex"), "rec_item_id", "raw_score") \
    .join(item_lookup, F.col("rec_item_id") == item_lookup.item_id, "inner") \
    .select("source_itemIndex", F.col("itemIndex").alias("rec_itemIndex"), "raw_score")
```

Two **inner** joins against the ~37k-row item index (broadcast → no shuffle).
Two things happen at once:
1. IDs are translated into the same `itemIndex` integers our training matrix
   uses (so everything downstream joins on ints, not strings).
2. Any edge whose source **or** target is not in the training item index is
   **silently dropped** — the sims were computed on the click-active catalog,
   our index applies the activity-threshold filter, so the effective sim
   matrix is "edges with both ends in our index". This is why Apriori
   slightly under-covers users (see Block 5).

### Block 4 — broadcast the whole sim matrix (:69)

```python
indexed_sim = F.broadcast(indexed_sim)
```

The entire edge table (~hundreds of thousands of small rows) is broadcast to
every executor. The next join — user histories (2.6M+ rows) against the sim
matrix — becomes a broadcast hash join, so the user side is never shuffled.
Comment in the code: "Broadcast the similarity matrix to kill the first
shuffle".

### Block 5 — the actual scoring: join history, SUM the sims (:71-77)

```python
user_hist = self.data_prep.indexed_train.select("userIndex", F.col("itemIndex").alias("source_itemIndex"))
user_scores = user_hist.join(indexed_sim, on="source_itemIndex", how="inner") \
    .groupBy("userIndex", "rec_itemIndex") \
    .agg(F.sum("raw_score").alias("total_score"))
```

This one block **is** the model. For every user, each watched item becomes an
anchor; every anchor drags in its top-20 similar items as candidates; then
for each candidate, the similarity contributions of **all** watched anchors
that point at it are summed:

```
score(user, item) = Σ  sim(watched w, item)   over the user's watched items w
```

Consequences worth knowing:
- **Local-association reinforcement.** If 3 of a user's watched items all
  point at the same candidate, its score accumulates — the mechanism that
  makes Apriori good at "next in the same series / same world" transitions.
- **Inner join drops users.** A user whose watched items have no surviving
  sim edges gets no row at all → Apriori's rec table has slightly fewer
  users than ALS (2,662,714 vs 2,665,624 rows on the 12-01 snapshot), and
  this is also why 1,176 users (0.044%) end up with <15 novel recs: their
  watched items' top-20 sims are all already watched.
- The pool is **deep**: up to 40 watched items × 20 sims = ≤800 candidate
  edges per user (≤800 distinct items) — versus ALS's fixed top-100 pool.
  This depth asymmetry is the structural reason behind the recall gap
  (measured in E0: ALS Reach@100 = 0.2760 vs Reach@1000 = 0.5118).

### Block 6 — in-memory per-user sort (:79-98)

```python
watched_arrays = self.data_prep.indexed_train.groupBy("userIndex").agg(
    F.collect_set("itemIndex").alias("watched_items"))

packed_candidates = user_scores.withColumn("sort_struct",
    F.struct((F.col("total_score") * -1).alias("neg_score"),
             F.col("rec_itemIndex"), F.col("total_score")))

user_candidates = packed_candidates.groupBy("userIndex").agg(
    F.array_sort(F.collect_list("sort_struct")).alias("sorted_candidates"))
```

Instead of a windowed `orderBy score desc` (another shuffle + sort), the
whole candidate pool for one user is packed into a **single row** as an array
of structs, and `array_sort` does the ordering in memory. The struct field
order is the trick:
1. `neg_score = -total_score` first → ascending struct sort = **descending
   score** (negation because arrays sort ascending);
2. `rec_itemIndex` second → score ties are broken by item index, **making
   Apriori's output order fully deterministic** (no float tie ambiguity).

The `groupBy(userIndex).agg(collect_list(...))` also means the per-user pool
must fit in one array — bounded here by the top-20 slice (≤800 structs), so
this is safe; it would not be a pattern to copy for unbounded pools.

#### Why not "just sort descending"? (window sort vs in-row array sort)

The naive alternative is `row_number().over(Window.partitionBy("userIndex")
.orderBy(total_score.desc()))`. Three reasons it can't be the last step:

1. **Aggregation destroys row order.** You still must produce one array per
   user via `groupBy(userIndex).agg(collect_list(...))`, and `collect_list`
   does NOT preserve input row order within a group — the window-sorted rows
   get re-scrambled by the aggregation itself. An ordered array only comes
   from sorting the array in-row (sort key carried inside each struct +
   `array_sort`) — i.e. this pattern. The window approach does the same
   aggregation plus a sort that gets discarded.
2. **The novelty filter lands AFTER ranking.** Survivors are not "top-K
   before the filter": watched items are removed at arbitrary positions, so
   the final top-15 must be re-ranked from the survivors. Array world: one
   row-local `filter(...)` + slice on the already-sorted array. Window
   world: a second full shuffle + window sort on the filtered rows.
3. **Tie determinism.** `row_number` among equal scores assigns arbitrary,
   non-reproducible ranks (tied candidates can flip in/out of the top-15
   between runs). `array_sort` over `(-score, rec_itemIndex, total_score)`
   is a total order: score desc, ties by item index → byte-reproducible
   output, which the comparison gates rely on.

Direct evidence from this repo: `ALSModelPipeline._generate_novel_
recommendations` (utils/ALSModelPipeline.py:87-95) uses exactly the naive
window pattern (`row_number` over `orderBy(final_score desc)`, then
`collect_list` with no `orderBy(rank)`). The E1 sweep (2026-12-06) proved the
saved order is not guaranteed: 99.9785% of the 2.66M rows happened to arrive
score-ordered (shuffle coincidentally preserved local order) and exactly 572
rows had one adjacent inversion (570 = unique max appended in the last slot;
2 = exact max ties at slots 0+14). The E1 gates had to be built order-aware
(content/score multiset + "top-1 = max-score item") because positional
top-1 was structurally unachievable. The Apriori side pays none of that.

Cost note: the in-array sort is not cheaper than a window sort per se — the
win is that the ordering survives the aggregation, the filter + both slices
stay row-local, and it all happens once. The pattern is only safe because the
pool is bounded (whale cap 40 × top-20 slice → ≤ ~800 candidates); with an
unbounded pool, `collect_list` risks executor OOM and a window sort would
scale better.

### Block 7 — row-level novelty filter + the two output tables (:100-119)

```python
filtered_users = user_candidates.join(watched_arrays, on="userIndex", how="inner") \
    .withColumn("novel_candidates",
        F.expr("filter(sorted_candidates, x -> not array_contains(watched_items, x.rec_itemIndex))"))
```

The novelty filter runs **inside the row**: `array_contains` over the ~40-item
watched set for each candidate — no network shuffle at all (code comment:
"completely destroys the need for a billion-row left_anti network shuffle").

#### Why Block 7 exists, and why it's shaped this way

1. **The filter must exist.** The candidate pool is sim-neighbors of watched
   items, and watched items are each other's closest neighbors (every episode
   of a series sits in every other episode's neighborhood) — so the pre-filter
   pool is full of already-watched content. The evaluator, the amnesia QA test
   (target 0), and product intent all require novel lists. Observable effect:
   1,176 users (0.044%) end with <15 recs because their watched items' top-20
   sims are *all* already watched — direct proof the filter works.
2. **Row-level `filter`, not a left_anti join.** The textbook alternative is
   exploding (user, candidate) into rows and `left_anti`-joining the watched
   (user, item) pairs — a network shuffle of up to 2.6M users × ~800
   candidates (~0.5–2B rows). Instead, `array_contains(watched_items,
   x.rec_itemIndex)` tests each candidate against the ~40-element watched set
   in memory, per row. The join on `userIndex` sits between two frames both
   produced by `groupBy("userIndex")` (co-partitioned → effectively local).
   Inner join is safe: every user in `user_scores` has watched items by
   construction (the pool was built from them).
3. **`filter` then `slice`, in that order.** The filter runs on the *sorted*
   array and preserves relative order, so `slice(novel_candidates, 1, 15)` =
   top-15 by score among NOVEL candidates. This completes the rank → filter →
   slice sequence of Block 6's "why not just sort": filtering before the sort
   (on exploded rows) would have forced a second full sort of the survivors.
4. **Two tables, exact schema mirrors of the ALS tables.**
   `apriori_novel_recs` (userIndex + `predicted_items` array<int>) mirrors
   `als_novel`; `apriori_raw_recs` (userIndex + `recommendations`
   array<struct<itemIndex, rating>>) mirrors `als_raw_recs`. That symmetry is
   what lets `RecommendationEvaluator.evaluate_model` and `model_serving`
   consume both models with zero model-specific code. The raw table keeps
   `total_score` as `rating` so scores survive to serving/inspection;
   coverage only needs `itemIndex`.
5. **Structural contrast with ALS.** The ALS pipeline filters on *exploded
   rows* (ALSModelPipeline.py:58-59, join + `~array_contains`) because
   per-item joins follow (popularity penalty, genre boost) — candidates must
   be rows anyway. Apriori has no per-item work after the sim-sum, so the
   array form is free and skips the shuffle.

Then the two outputs are just slices of the filtered array:

```python
# novel: top-15, bare item list
F.expr(f"transform(slice(novel_candidates, 1, {k_novel}), x -> x.rec_itemIndex)")
# raw: top-50, scored structs
F.expr(f"transform(slice(novel_candidates, 1, {k_raw}), x -> struct(x.rec_itemIndex as itemIndex, x.total_score as rating))")
```

⚠️ **Definition note (BUG #4):** `apriori_raw_recs` is sliced from the
**novel-filtered** list, while `als_raw_recs` is the **unfiltered** top-100.
The evaluator's coverage metric runs on whatever "raw" table each model
hands it, so the Coverage column compares different things (see §6,
Fairness). P/R/MAP are unaffected (both use `*_novel`).

### What the comparison is actually contrasting (mechanism summary)

| | ALS | Apriori |
|---|---|---|
| Score source | learned latent factors (rank-50), per-user rating | static sim matrix, per-user **sum over watched anchors** |
| Candidate pool | fixed top-100 from `recommendForAllUsers` | full watched × top-20-sims (up to ~800) |
| Novel top-15 drawn from | the top-100 pool, after penalty × genre-boost re-rank | the full pool, exact in-memory sort |
| Order determinism | float ratings (ties possible) | exact (score desc, itemIndex tiebreak) |
| Users served | all training-index users | users with ≥1 surviving sim edge |

`get_recommendations_userId()` (:125-175) is a read-only inspector (prints a
user's top-k with titles); note it reads `user_lookup` from the **GCS root
path** (`temp_path/user_lookup`), not from `default_checkpoint` — the
stray-copies pitfall (instructor §6.4). `save/load_model_checkpoint`
(:177-204) just parquet to/from `apriori_checkpoint/` — there are no weights
to save; the "model state" is the rec tables themselves.

---

## 5. The referee — DEEP DIVE: `RecommendationEvaluator.py`

Model-agnostic by design: every method takes prediction DataFrames
(`(userIndex, predicted_items)` for novel, `(userIndex, recommendations)` for
raw) and reads everything else from `data_prep`. That's exactly what
`utils/model_serving.py` exploits — the same methods serve both models.

### 5.1 `evaluate_model(raw_recs_df, novel_recs_df, k_novel=15)` — :14-94

The four headline metrics. Three of them are apples-to-apples across models;
the fourth (coverage) is not (BUG #4).

#### Metric 1 — Coverage @ raw (:22-36)

```python
exploded_recs = raw_recs_df.select("userIndex", F.explode("recommendations").alias("rec")) \
    .select("userIndex", F.col("rec.itemIndex").alias("itemIndex"))
item_counts = exploded_recs.groupBy("itemIndex").agg(F.count("userIndex").alias("times_recommended"))
final_counts_df = self.data_prep.item_lookup.join(item_counts, on="itemIndex", how="left") \
    .fillna({"times_recommended": 0})
coverage = covered_items / total_items      # items rec'd ≥1 time / catalog size
```

How many distinct catalog items does this model ever recommend? The left
join + fillna guarantees the denominator is the **full** catalog, including
never-recommended items.
On the 12-01 snapshot: ALS 0.0866 (2,075 items) vs Apriori 0.3413 (9,244
items) — but remember the two "raw" tables are defined differently
(§4, Block 7), so read this column with the BUG #4 caveat.

#### Metric 2 — recommendation-frequency percentiles (:38-60)

`times_recommended` is min-max normalized to a 1–100 "rec_frequency_score"
and quantiles (25th…99th) are printed. Pure diagnostics: how concentrated the
output is on a few items (ALS's 99th percentile rec frequency is much higher
than Apriori's — the popularity-core signature).

#### Metric 3 — Precision@15 / Recall@15 / MAP on the NOVEL lists (:62-91)

```python
ground_truth = self.data_prep.ground_data
train_users = self.data_prep.indexed_train.select("userIndex").distinct()
valid_ground_truth = ground_truth.join(train_users, on="userIndex", how="inner")
joined_data = novel_recs_df.join(valid_ground_truth, "userIndex").dropna()

eval_df = joined_data \
    .withColumn("hits", F.size(F.array_intersect(F.col("predicted_items"), F.col("actual_items")))) \
    .withColumn("actual_count", F.size(F.col("actual_items"))) \
    .withColumn("recall", F.col("hits") / F.col("actual_count"))
avg_recall = eval_df.select(F.mean("recall")).collect()[0][0]

rdd_data = joined_data.select("predicted_items", "actual_items").rdd.map(tuple)
metrics = RankingMetrics(rdd_data)
precision_k = metrics.precisionAt(15)
map = metrics.meanAveragePrecision
```

Step by step:

1. **Eval user set.** `novel ⋈ ground_truth ⋈ train_users` (all inner joins).
   A user is evaluated only if they have both a rec list and real test-window
   watches. This is the *same definition for both models*, and the user set
   is identical code — but note each model is scored on **its own** set:
   ~2.357M users for ALS vs ~2.356M for Apriori on the 12-01 snapshot (the
   ~1,589-user difference = ground-truth users with no Apriori recs, i.e. the
   Block-5 inner-join drops; the strict cross-model intersection measured by
   E0 is 2,355,877 users).
2. **Hits.** `array_intersect(predicted_items, actual_items)` — **set
   semantics**: duplicate slots inside `predicted_items` cannot inflate hits
   (relevant to BUG #7, the als_novel duplicate-slot defect — it costs rank
   slots, not hits).
3. **Recall.** Per user `hits / |actual_items|`, then `mean` — **equal weight
   per user**. This is identical in form to MLlib's `recallAt(k)`; the
   evaluator just computes it itself so it can be printed alongside the rest.
   (Equal-weight vs volume-weighted matters: a variant that averages
   `Σhits/Σ|actual|` instead gives a materially different number — the E1
   sweep hit exactly this bug in its own port.)
4. **Precision@15 — MLlib `RankingMetrics.precisionAt(15)`.** Verified from
   the Spark 3.5.0 MLlib bytecode (`countRelevantItemRatio`): per user,
   `(#hits among the first min(len(list), 15) predictions) / 15` — the
   denominator is the **raw k=15**, not min(k, |actual|) — then averaged over
   users. Users with <15 predictions (the Apriori <15-rec tail) are
   penalized by the same /15. Users with empty ground truth contribute 0
   (can't happen here — ground truth is non-empty by construction).
5. **MAP — MLlib `meanAveragePrecision`.** Per user: walk the predicted list;
   at every rank r where the item is relevant, add `hits_so_far / r`; sum
   those, divide by the user's |actual items| → that user's AP; then the mean
   across users. It is order-sensitive (a hit at rank 1 counts more than at
   rank 15), unlike P/R.
6. **`dropna()`** on the joined frame is defensive (null `predicted_items`
   would break `array_intersect`); in practice 0 rows.

Returned dict: `{coverage, avg_recall, precision_k, map}` — this dict is what
the side-by-side table in `compare_models.ipynb` prints.

### 5.2 `print_omega_model_diagnostics(novel_recs_df)` — :96-173

Behavior/skew report on the novel lists, four numbered sections:

1. **Catalog coverage & utilization** — total rec slots, unique items
   recommended / catalog size (ALS 5.58% vs Apriori 24.88% on 12-01).
2. **Recommendation skew** — distribution of `times_recommended` (median,
   p95/p99/max); "top 1% of items consume X% of all rec slots"; alarm at
   >30% ("collapsed into a popularity algorithm").
3. **Popularity-bias amplification** — join rec counts with
   `item_popularity` (1–100 scale); weighted mean popularity of recommended
   items = `Σ(times_recommended × popularity_score) / total_recs`; >75 →
   "amplifying popularity bias". (Both models land low here, ~11–14, because
   the mean is dominated by the long tail of rarely-recommended items.)
4. **Catalog resurrection ("niche test")** — bottom-50% training items (by
   user count); what fraction of them got recommended at least once. ALS:
   0% — the "popularity engine" finding; Apriori: ~1.9%.

### 5.3 `run_advocate_qa_suite(novel_recs_df)` — :175-295

The report card, four tests with PASS/FAIL bands:

1. **Formatting & validity** — every user has exactly 15 recs, none null.
   (Apriori 12-01: 1,176 users <15 — the documented novel-candidate tail,
   not an aggregation bug; ALS: 0.)
2. **The amnesia test** — `|predicted_items ∩ watched_items| == 0` for every
   user, where `watched_items` comes from `indexed_train`. Target: 0 users.
   This is the end-to-end check of the BUG #2 fix (the old metadata-join
   leak put watched items into 12,877 users' recs on Jul 13; now 0).
3. **Semantic alignment** — per user, build genre and language sets for
   history vs recs (through `item_lookup ⋈ metadata_df`);
   `genre_overlap_pct = |rec_genres ∩ hist_genres| / max(|rec_genres|,1) ×100`
   (note: denominator = rec genres, so it answers "of the genres we
   recommend, how many match the user's history"); mean over users. Pass
   band 30–85%: below → irrelevant genres; above → "severe echo chamber".
   Judged against the oracle ceiling from 5.4 (natural genre match ~74–84%).
4. **Whale vs newbie gap** — per-user precision = `hits/15`, mean over users
   with <10 history items (newbies) vs ≥30 (whales); gap <0.05 → PASS.
   (Both models pass on 12-01: ALS 0.0432 vs 0.0258; Ap 0.0565 vs 0.0272.)

### 5.4 `analyze_ground_truth_distributions()` — :297-392

The **oracle baseline** — the ground truth itself, analyzed as if it were a
model:
1. Macro distributions: top-10 genres and top-10 languages in the test window
   (share of all test interactions).
2. **Oracle alignment**: the natural overlap between each user's *actual
   future* genre/language set and their *history* set — e.g. natural genre
   match 83.6% / language 83.8% on the 12-01 snapshot. These numbers are the
   **target ceiling** for the semantic-alignment test in 5.3 — a model can't
   meaningfully exceed what the user's own future does.
   (The oracle's own QA "FAIL"s — variable row counts, re-watched items
   failing amnesia — are expected properties of real consumption, not bugs.)

### 5.5 `compute_model_comparison_metrics(model_a_df, model_b_df, k_novel=15)` — :397-479

Direct model-vs-model analysis on the **novel** top-15 lists:
1. **Item overlap** — inner join on `userIndex` (users both models serve);
   per user `|items_a ∩ items_b| / 15 × 100`, averaged. On the 09-06 stored
   run: 33.6% ("distinct — the models surface different items"); on 12-01:
   31.7%.
2. **Semantic Jaccard** — per model and per user, the set of genres and
   languages covered by its 15 recs; Jaccard = `|A∩B| / |A∪B|` per user,
   averaged (12-01: genre 67.5%, language 61.2%).

`print_model_comparison_report` (:481-509) prints it with the
>70%-overlap = "practically identical" verdict band.

---

## 6. The glue: `utils/model_serving.py` (T8)

```python
als     = get_model("als", spark, strict=True)
apriori = get_model("apriori", spark, strict=True)
```

- Both models share **one** `DataPreparation` loaded from the single
  `default_checkpoint` — same indices, same ground truth, guaranteed
  (`_get_shared_data_prep`, model_serving.py:19-25).
- Models serve from their **precomputed rec tables, not weights** (ALS model
  weights are never loaded; `ALSServingModel._load_artifacts` :302-305 reads
  only `als_raw_recs` + `als_novel`).
- **Consistency guard** (BUG #1, automated — `_check_consistency`, :99-118):
  stats GCS mtimes; if a model checkpoint is *older* than the data
  checkpoint (5-min tolerance), the pair is "stale" and `strict=True`
  **raises** — the notebook hard-fails instead of producing 0.0002
  precision.
- One unified interface for any registered model: `.evaluate()`,
  `.diagnostics()`, `.validate()`, `.compare(other)`, `.info()` — thin
  wrappers over the shared `RecommendationEvaluator`.

---

## 7. The comparison script: `compare_models.ipynb` (13 cells)

| Cells | What happens |
|---|---|
| 1 (code) | Connect Spark; `get_model("als", strict=True)` + `get_model("apriori", strict=True)`; `data_prep = als.data_prep` — both models provably share one data snapshot; BUG #1 guard fires here |
| 2 (code) | **Provenance**: `als.info()` / `apriori.info()` print checkpoint paths, mtimes, pair-consistency, window config, user counts, ALS hyperparams, Apriori sim day; plus `print_individual_data_diagnostics()` (matrix sizes/sparsity) and `analyze_user_overlap()` (playtime-only vs click-only vs both user shares) |
| 3–4 | **Oracle baseline** (once per snapshot): ground truth renamed to `predicted_items`, run through the *same* diagnostics + QA + ground-truth-distribution code → ceiling reference for semantic alignment |
| 5–6 | **ALS suite**: `als_metrics = als.evaluate(k_novel=15)`; `als.diagnostics()`; `als.validate()` |
| 7–8 | **Apriori suite**: the *identical three calls* with `apriori` swapped in — same code path, same ground truth, same k |
| 9–10 | **Head-to-head**: `comparison = als.compare(apriori)` (item overlap + semantic Jaccard); side-by-side table with per-metric delta (ALS−Ap) and winner; explicit BUG #4 coverage caveat printed under the table; journal-ready summary block (snapshot config + both models' P/R/MAP/coverage + overlap stats) for `ALS_Journal.ipynb` |
| 11–12 | **Optional, production-only**: regenerate Apriori recs against the current data checkpoint and **overwrite** `apriori_checkpoint` on GCS — explicitly "do NOT run as part of the evaluation flow" |

The old pre-unification version (asymmetric loads, no guard, no provenance)
is preserved at
`Old_Codes/compare_models_pre_unified_eval_20261202.ipynb`.

---

## 8. Fairness audit — what is identical, what is not

**Fair (identical for both models):**
- One data build → identical `userIndex`/`itemIndex` integers
- Same `evaluate_model` code, same `ground_data`, same `k_novel=15`
- Same eval-user *definition* (novel ⋈ ground truth ⋈ train users)
- Strict load-time consistency guard against cross-rebuild index mismatch
- Provenance printed before any number is quoted

**Not fully comparable (known, labeled in the notebook):**
- **BUG #4 — the Coverage column.** ALS raw = top-100 *unfiltered* (includes
  watched items); Apriori raw = top-50 *novel-filtered*. P/R/MAP are
  apples-to-apples; coverage is only partly comparable. Fix options pending
  (see tracker, Loose Ends).
- **User sets differ by ~0.07%** (~1,589 users on the 12-01 snapshot) because
  Apriori's inner joins drop users with no sim edges. The strict
  same-intersection evaluation (E0, 2,355,877 users) reproduces the headline
  gap, so the conclusion is robust to it.
- **Apriori provenance.** Its sims come from an upstream job on click data,
  pinned to one day (2026-12-01). The old ~450-day-union definition is not
  comparable to current numbers.

**Canonical latest result** (first valid same-snapshot head-to-head, anchor
2026-12-01, run 2026-12-02):

| Metric | ALS | Apriori | Note |
|---|---|---|---|
| Precision@15 | 0.0321 | **0.0359** | same code path |
| Recall@15 | 0.0989 | **0.1117** | same code path |
| MAP | 0.0319 | **0.0367** | same code path |
| Coverage@raw | 0.0866 | 0.3413 | BUG #4 — not apples-to-apples |

Follow-on experiments (T5) since then: the re-rank ablation grid (J6) found
an ALS variant (penalty off + genre off + no dedup) at
0.0378 / 0.1149 / 0.0398 — the first to beat the Apriori bar on all three
metrics; the production penalty+genre re-rank alone costs −0.0160 R@15, i.e.
the entire production gap. Details in `T5_EXPERIMENT_TRACKER.md`.

---

## 9. Quick reference — files & line ranges

| Concern | Where |
|---|---|
| Config / ALS params | `utils/config.py:5-27` |
| Spark session | `utils/dataPipeline.py:12-38` |
| Window split / common users | `utils/dataPipeline.py:103-132` |
| Confidence buckets | `utils/dataPipeline.py:148-171` |
| Whale cap / threshold / indices / ground truth | `utils/dataPipeline.py:315-388` (indices :299-313) |
| Data checkpoint | `utils/dataPipeline.py:394-471` |
| ALS train + post-processing | `utils/ALSModelPipeline.py:99-125` / :23-97 |
| Apriori sim read (BUG #6 fix) | `utils/AprioriModelPipeline.py:31-45` |
| Apriori top-20 slice / explode | `utils/AprioriModelPipeline.py:47-58` |
| Apriori index mapping + broadcast | `utils/AprioriModelPipeline.py:60-69` |
| Apriori scoring (sim-sum) | `utils/AprioriModelPipeline.py:71-77` |
| Apriori in-memory sort + novelty filter + outputs | `utils/AprioriModelPipeline.py:79-119` |
| Evaluator: coverage / P/R/MAP | `utils/RecommendationEvaluator.py:14-94` |
| Evaluator: omega diagnostics | `utils/RecommendationEvaluator.py:96-173` |
| Evaluator: advocate QA | `utils/RecommendationEvaluator.py:175-295` |
| Evaluator: oracle / GT distributions | `utils/RecommendationEvaluator.py:297-392` |
| Evaluator: model-vs-model overlap | `utils/RecommendationEvaluator.py:397-509` |
| Serving / consistency guard | `utils/model_serving.py:19-25, 99-118, 359-374` |
| Comparison notebook | `compare_models.ipynb` (13 cells; old version in `Old_Codes/`) |
