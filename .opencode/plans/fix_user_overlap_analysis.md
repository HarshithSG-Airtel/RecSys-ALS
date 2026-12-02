# Fix: Use correct data sources + verify cell insertion

## Issue
1. `labeled_stats` was used instead of raw `train_df` (playtime) — should use `self.train_df` and `self.click_train`
2. The new cell may not render — need to verify JSON structure is valid

## Changes needed

### 1. Fix dataPipeline.py checkpoint persistence

In `save_data_checkpoint()`, the dict currently has:
```
"click_train": self.click_train,
"click_test": self.click_test,
"labeled_stats": self.labeled_stats,
```

The user confirmed `click_train` is already being saved. We need to also save the **raw playtime train and test** (`self.train_df` and `self.test_df`), since `labeled_stats` is derived/confidence-scored and not the raw source the user wants to compare.

Add to `dfs_to_save` dict (after `"labeled_stats": self.labeled_stats,`):
```python
            "playtime_train_df": self.train_df,
            "playtime_test_df": self.test_df,
```

In `load_data_checkpoint()`, add after the `labeled_stats` loading block:
```python
            # Optionally load raw playtime train/test
            try:
                self.playtime_train_df = self.spark.read.parquet(f"{checkpoint_path}/playtime_train_df")
            except Exception:
                self.playtime_train_df = None
            try:
                self.playtime_test_df = self.spark.read.parquet(f"{checkpoint_path}/playtime_test_df")
            except Exception:
                self.playtime_test_df = None
```

### 2. Fix compare_models.ipynb analysis cell

Replace the existing `user_overlap_analysis` cell with corrected code using `playtime_train_df` and `click_train`:

```python
# ==========================================
# TWO-SOURCE USER OVERLAP ANALYSIS
# ==========================================
from pyspark.sql import functions as F

# --- 1. Extract unique user sets from each source ---
playtime_users = fresh_data_prep.playtime_train_df.select("userId").distinct()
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

pt_stats = items_per_user_stats(fresh_data_prep.playtime_train_df, "Playtime History")
cl_stats = items_per_user_stats(fresh_data_prep.click_train.filter(F.col("quality_click_flag") == 1), "Click History (Quality)")
```

### 3. Verify cell JSON structure

The existing cell insertion might have a JSON syntax issue. The current end-of-file looks like:
```
}
   },
   {
     "cell_type": "code",
     ...
   }
  ],
  "metadata": {
```

Need to verify the bracket nesting is correct. The `}` at line 1030 closes the previous cell, then `  },` closes the cells array entry, then the new cell object opens with `   {`. Check that indentation and commas are correct.

## Execution Steps

1. Apply the `save_data_checkpoint` and `load_data_checkpoint` changes (add `playtime_train_df`/`playtime_test_df`)
2. Fix the compare_models.ipynb cell — either fix the JSON if broken, or replace with corrected code using `playtime_train_df`/`click_train`
3. Re-run trainAndLoad.ipynb to regenerate checkpoint
4. Run the cell in compare_models.ipynb