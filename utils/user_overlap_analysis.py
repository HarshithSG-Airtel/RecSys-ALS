"""
Two-source user overlap analysis for playtime and click data.

Usage:
    from user_overlap_analysis import analyze_user_overlap
    analyze_user_overlap(fresh_data_prep)
"""

from pyspark.sql import functions as F


def analyze_user_overlap(data_prep):
    """
    Analyze user overlap between playtime and click data sources.

    Parameters
    ----------
    data_prep : DataPreparation
        Instance with playtime_train_df and click_train attributes populated.
    """
    # --- 1. Extract unique user sets from each source ---
    playtime_users = data_prep.playtime_train_df.select("userId").distinct()
    click_users = data_prep.click_train.filter(
        F.col("quality_click_flag") == 1
    ).select("userId").distinct()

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
    pt_stats = _items_per_user_stats(data_prep.playtime_train_df, "Playtime History")
    cl_stats = _items_per_user_stats(
        data_prep.click_train.filter(F.col("quality_click_flag") == 1),
        "Click History (Quality)",
    )

    return pt_stats, cl_stats


def _items_per_user_stats(df, source_name):
    """Compute items-per-user statistics for a DataFrame."""
    if df is None:
        print(f"\n  [{source_name}] Data not available.")
        return None

    per_user = df.groupBy("userId").count().cache()
    stats = per_user.agg(
        F.mean("count").alias("avg_items"),
        F.min("count").alias("min_items"),
        F.max("count").alias("max_items"),
        F.count("*").alias("user_count"),
    ).collect()[0]

    approx_q = per_user.stat.approxQuantile(
        "count", [0.25, 0.50, 0.75, 0.90, 0.95, 0.99], 0.01
    )

    print(f"\n  [{source_name}]")
    print(f"    Users:                {stats['user_count']:,}")
    print(f"    Avg items/user:       {stats['avg_items']:.1f}")
    print(f"    Median items/user:    {approx_q[1]:.0f}")
    print(f"    P25 / P75:            {approx_q[0]:.0f} / {approx_q[2]:.0f}")
    print(f"    P90 / P95 / P99:      {approx_q[3]:.0f} / {approx_q[4]:.0f} / {approx_q[5]:.0f}")
    print(f"    Max items/user:       {stats['max_items']:,}")
    per_user.unpersist()
    return stats