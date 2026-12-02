"""
Regression tests for BUG #1 (non-deterministic index assignment) and
BUG #2 (novelty filter leak for users with missing item metadata).

Runs on local Spark (no YARN, no GCS):

    python3 tests/test_pipeline_fixes.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, ArrayType, StringType, IntegerType, DoubleType,
)

from utils.dataPipeline import DataPreparation
from utils.ALSModelPipeline import ALSModelPipeline


def get_local_spark():
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("recsys-regression-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def _lookup_as_dict(df):
    id_col = df.columns[0]
    return {r[id_col]: r["idx"] for r in df.collect()}


def test_index_determinism(spark):
    """BUG #1: the same id set must map to identical indices across rebuilds,
    regardless of input row order or partitioning."""
    dp = DataPreparation(spark, {}, decay=False)

    base = spark.createDataFrame(
        [("u3",), ("u1",), ("u2",), ("u4",), ("u5",), ("u10",)], ["userId"]
    )

    m1 = dp._build_index_lookup(base, "userId", "idx")
    m2 = dp._build_index_lookup(base.repartition(4), "userId", "idx")
    m3 = dp._build_index_lookup(base.orderBy(F.desc("userId")), "userId", "idx")
    m4 = dp._build_index_lookup(base.unionByName(base).distinct(), "userId", "idx")

    d1, d2, d3, d4 = (
        _lookup_as_dict(m1), _lookup_as_dict(m2), _lookup_as_dict(m3), _lookup_as_dict(m4)
    )

    assert d1 == d2, f"partitioning changed the mapping:\n{d1}\nvs\n{d2}"
    assert d1 == d3, f"row order changed the mapping:\n{d1}\nvs\n{d3}"
    assert d1 == d4, f"duplicate input changed the mapping:\n{d1}\nvs\n{d4}"
    expected = {"u1": 0, "u10": 1, "u2": 2, "u3": 3, "u4": 4, "u5": 5}
    assert d1 == expected, f"expected lexicographic sort order {expected}, got {d1}"

    # Item-style ids (strings like real item_ids) behave the same.
    items = spark.createDataFrame(
        [("A_9",), ("B_1",), ("A_1",), ("C_5",)], ["item_id"]
    )
    id_a = _lookup_as_dict(dp._build_index_lookup(items, "item_id", "idx"))
    id_b = _lookup_as_dict(dp._build_index_lookup(items.orderBy("item_id").repartition(2), "item_id", "idx"))
    assert id_a == id_b, f"item mapping not stable:\n{id_a}\nvs\n{id_b}"

    print("PASS test_index_determinism (5-user + 4-item synthetic rebuilds stable)")


def test_novelty_filter_no_metadata_users(spark):
    """BUG #2: users whose history items lack catalog metadata must still have
    their watched items filtered out of novel recommendations.

    user 0: watched {1,2,3}, all present in metadata.
    user 1: watched {4}, item 4 ABSENT from metadata (the leak trigger).
    Both users' raw top lists include their watched items; none may survive.
    """
    dp = DataPreparation(spark, {}, decay=False)

    indexed_train = spark.createDataFrame(
        [
            (0, 1, 3.0), (0, 2, 4.0), (0, 3, 2.0),
            (1, 4, 3.0),
        ],
        ["userIndex", "itemIndex", "confidence"],
    )
    item_lookup = spark.createDataFrame(
        [(f"item_{i}", i) for i in range(0, 10)], ["item_id", "itemIndex"]
    )
    metadata_df = spark.createDataFrame(
        [
            ("item_1", "T1", "en", ["Drama"]),
            ("item_2", "T2", "en", ["Drama", "Action"]),
            ("item_3", "T3", "hi", ["Comedy"]),
            ("item_5", "T5", "en", ["Action"]),
            ("item_6", "T6", "hi", ["Comedy"]),
            # NOTE: no row for item_4 on purpose
        ],
        StructType([
            StructField("item_id", StringType()),
            StructField("title", StringType()),
            StructField("original_language", StringType()),
            StructField("Genres", ArrayType(StringType())),
        ]),
    )
    item_popularity = spark.createDataFrame(
        [(f"item_{i}", i, 50, 0.3) for i in range(0, 10)],
        ["item_id", "user_count", "popularity_score", "popularity_penalty"],
    )

    dp.indexed_train = indexed_train
    dp.item_lookup = item_lookup
    dp.metadata_df = metadata_df
    dp.item_popularity = item_popularity

    recs_schema = StructType([
        StructField("userIndex", IntegerType()),
        StructField("recommendations", ArrayType(StructType([
            StructField("itemIndex", IntegerType()),
            StructField("rating", DoubleType()),
        ]))),
    ])
    raw_recs = spark.createDataFrame(
        [
            (0, [(1, 5.0), (5, 4.5), (2, 4.0), (6, 3.0), (7, 2.0)]),
            (1, [(4, 9.0), (5, 8.0), (6, 7.0)]),
        ],
        recs_schema,
    )

    pipe = ALSModelPipeline(spark, {}, data_prep=dp)
    novel = pipe._generate_novel_recommendations(raw_recs, k_novel=5)
    rows = {r["userIndex"]: set(r["predicted_items"]) for r in novel.collect()}

    assert 0 in rows and 1 in rows, f"both users must have predictions, got {rows}"
    assert rows[0] & {1, 2, 3} == set(), (
        f"user 0: watched items leaked into novel recs: {rows[0] & {1, 2, 3}}"
    )
    assert rows[1] & {4} == set(), (
        f"user 1 (metadata-missing history): watched item 4 leaked: {rows[1]}"
    )
    assert rows[1], "user 1 must still get recommendations after filtering"

    print(f"PASS test_novelty_filter_no_metadata_users (recs: {rows})")


def main():
    spark = get_local_spark()
    spark.sparkContext.setLogLevel("ERROR")
    test_index_determinism(spark)
    test_novelty_filter_no_metadata_users(spark)
    spark.stop()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
