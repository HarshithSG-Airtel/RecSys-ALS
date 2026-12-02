# Plan: Data Checkpoint Fix + User Overlap Analysis

## Overview
Two changes needed:

### Part A: Fix Checkpoint (dataPipeline.py)
The `save_data_checkpoint()` and `load_data_checkpoint()` methods need to persist and reload `labeled_stats` (playtime data with confidence scores).

### Part B: Add User Overlap Analysis (compare_models.ipynb)
A new cell after checkpoint load that analyzes user-level metrics between playtime and click data sources.

---

## Part A: dataPipeline.py Changes

### Change 1: Add `labeled_stats` to save dict (line ~390)

**File:** `utils/dataPipeline.py`
**Location:** Inside `save_data_checkpoint()` method, in `dfs_to_save` dict

**Add this line inside the dict (after `"click_test": self.click_test,`):**
```python
            "labeled_stats": self.labeled_stats,
```

The current dict should become:
```python
        dfs_to_save = {
            "indexed_test": self.indexed_test,
            "indexed_train": self.indexed_train,
            "ground_data": self.ground_data,
            "item_lookup": self.item_lookup,
            "user_lookup": self.user_lookup,
            "click_train": self.click_train,
            "click_test": self.click_test,
            "labeled_stats": self.labeled_stats,
            "combined_train_df": self.combined_train_df,
            "combined_test_df": self.combined_test_df,
            "metadata_df": self.metadata_df,
            "item_popularity": self.item_popularity
        }
```

### Change 2: Add `labeled_stats` loading in load method (line ~425)

**File:** `utils/dataPipeline.py`
**Location:** Inside `load_data_checkpoint()` method, after the click_test loading block

**Add this block after the click_test try/except:**
```python
            # Optionally load labeled_stats (playtime with confidence scores)
            try:
                self.labeled_stats = self.spark.read.parquet(f"{checkpoint_path}/labeled_stats")
            except Exception:
                self.labeled_stats = None
```

Full context for where to insert (after the existing click loading):
```python
            # Optionally load click_train and click_test if present
            try:
                self.click_train = self.spark.read.parquet(f"{checkpoint_path}/click_train")
            except Exception:
                self.click_train = None
            try:
                self.click_test = self.spark.read.parquet(f"{checkpoint_path}/click_test")
            except Exception:
                self.click_test = None

            # Optionally load labeled_stats (playtime with confidence scores)
            try:
                self.labeled_stats = self.spark.read.parquet(f"{checkpoint_path}/labeled_stats")
            except Exception:
                self.labeled_stats = None
```

---

## Part B: compare_models.ipynb - New Cell

Insert this cell **after** the checkpoint load cell (after `fresh_data_prep.load_data_checkpoint()`).

```python
# ==========================================
# TWO-SOURCE USER OVERLAP ANALYSIS
# ==========================================
from pyspark.sql import functions as F

# --- 1. Extract unique user sets from each source ---
playtime_users = fresh_data_prep.labeled_stats.select("userId").distinct()
click_users = fresh_data_prep.click_train.filter(F.col("quality_click_flag") == 1).select("userId").distinct()

# --- 2. Counts per source ---
playtime_user_count = playtime_users.count()
click_user_count = click_users.count()

# --- 3. Overlap (inner join on userId) ---
common_users = playtime_users.join(click_users, on="userId", how="inner")
common_user_count = common_users.count()

# --- 4. Union (total unique users across both sources) ---
playtime_only = playtime_users.exceptAll(click_users)
click_only = click_users.exceptAll(playtime_users)
total_users = playtime_only.union(click_users).union(playtime_users).distinct()
total_user_count = total_users.count()

# --- 5. Print summary ---
print("=" * 70)
print("DATA SOURCE USER OVERLAP ANALYSIS")
print("=" * 70)
print(f"\n  Playtime (watch history) users:  {playtime_user_count:,}")
print(f"  Click (click history) users:     {click_user_count:,}")
print(f"  Common users (both sources):     {common_user_count:,}")
print(f"  Total unique users (union):      {total_user_count:,}")
print(f"  Users only in playtime:          {playtime_only.count():,}")
print(f"  Users only in clicks:            {click_only.count():,}")
print(f"\n  Overlap rate:                    {(common_user_count / total_user_count * 100):.1f}%")
print(f"  Playtime-only rate:              {(playtime_only.count() / total_user_count * 100):.1f}%")
print(f"  Click-only rate:                 {(click_only.count() / total_user_count * 100):.1f}%")
print("=" * 70)

# --- 6. Average items per user + distribution per source ---
def items_per_user_stats(df, source_name):
    if df is None:
        print(f"\n  [{source_name}] Data not available.")
        return None
    per_user = df.groupBy("userId").count().cache()
    stats = per_user.agg(
        F.mean("count").alias("avg_items"),
        F.min("count").alias("min_items"),
        F.max("count").alias("max_items"),
        F.count("*").alias("user_count")
    ).collect()[0]
    
    # Percentiles
    approx_q = per_user.stat.approxQuantile("count", [0.25, 0.50, 0.75, 0.90, 0.95, 0.99], 0.01)
    
    print(f"\n  [{source_name}]")
    print(f"    Users:                {stats['user_count']:,}")
    print(f"    Avg items/user:       {stats['avg_items']:.1f}")
    print(f"    Median items/user:    {approx_q[1]:.0f}")
    print(f"    P25 / P75:            {approx_q[0]:.0f} / {approx_q[2]:.0f}")
    print(f"    P90 / P95 / P99:      {approx_q[3]:.0f} / {approx_q[4]:.0f} / {approx_q[5]:.0f}")
    print(f"    Max items/user:       {stats['max_items']:,}")
    per_user.unpersist()
    return stats

pt_stats = items_per_user_stats(fresh_data_prep.labeled_stats, "Playtime History")
cl_stats = items_per_user_stats(fresh_data_prep.click_train.filter(F.col("quality_click_flag") == 1), "Click History (Quality)")
```

---

## Execution Steps

1. Make the two changes in `dataPipeline.py` (Part A)
2. Re-run `trainAndLoad.ipynb` (or equivalent) to regenerate the checkpoint with `labeled_stats` saved
3. Re-run the checkpoint load cell in `compare_models.ipynb`
4. Add the new cell from Part B after the load cell
5. Run the new cell to see the user overlap analysis