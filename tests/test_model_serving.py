"""
Tests for the unified model-serving layer (utils/model_serving.py).

Covers: registry resolution, precomputed-recs loading (no model weights),
per-user serving (ok / partial / unknown_user / no_candidates), missing
metadata, batch serving, evaluate/compare contracts, and the
checkpoint-pair consistency guard (BUG #1 detection).

Runs on local Spark (no YARN, no GCS):

    env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf python3 tests/test_model_serving.py
"""
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, ArrayType, StringType, IntegerType, DoubleType,
)

from utils.dataPipeline import DataPreparation
from utils.model_serving import get_model, ALSServingModel, AprioriServingModel

TMP = "/tmp/opencode/serving_test"

RECS_SCHEMA = StructType([
    StructField("userIndex", IntegerType()),
    StructField("recommendations", ArrayType(StructType([
        StructField("itemIndex", IntegerType()),
        StructField("rating", DoubleType()),
    ]))),
])


def get_local_spark():
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("recsys-serving-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def build_world(spark):
    """3 users (u1..u3), 20 items; synthetic data + model checkpoints on local disk."""
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)

    config = {
        "base_date_str": "2026-01-01",
        "temp_path": TMP,
        "train_days": 90,
        "test_days": 30,
        "distinct_user_content_threshold": 3,
        "apriori_results_path": "not-used-in-tests",
        "apriori_results_day": "2026-09-06",
    }

    user_lookup = spark.createDataFrame(
        [("u1", 0), ("u2", 1), ("u3", 2)], ["userId", "userIndex"]
    )
    item_lookup = spark.createDataFrame(
        [(f"item_{i}", i) for i in range(20)], ["item_id", "itemIndex"]
    )
    metadata_df = spark.createDataFrame(
        [(f"item_{i}", f"T{i}", "en" if i % 2 == 0 else "hi", ["Drama"] if i % 3 == 0 else ["Comedy"])
         for i in range(20) if i != 4],  # item_4 deliberately absent from metadata
        ["item_id", "title", "original_language", "Genres"],
    )
    indexed_train = spark.createDataFrame(
        [(0, 0, 3.0), (0, 3, 2.0), (1, 1, 4.0), (2, 2, 1.0)],
        ["userIndex", "itemIndex", "confidence"],
    )
    ground_data = spark.createDataFrame(
        [(0, [2, 5, 6]), (1, [7])],
        StructType([
            StructField("userIndex", IntegerType()),
            StructField("actual_items", ArrayType(IntegerType())),
        ]),
    )
    item_popularity = spark.createDataFrame(
        [(f"item_{i}", 10 + i, 50, 0.3) for i in range(20)],
        ["item_id", "user_count", "popularity_score", "popularity_penalty"],
    )
    combined_train_df = spark.createDataFrame(
        [("u1", "item_0"), ("u2", "item_1")], ["userId", "item_id"]
    )
    combined_test_df = spark.createDataFrame(
        [("u1", "item_2")], ["userId", "item_id"]
    )
    indexed_test = spark.createDataFrame(
        [(0, 2)], ["userIndex", "itemIndex"]
    )

    data = f"{TMP}/default_checkpoint"
    for name, df in {
        "user_lookup": user_lookup, "item_lookup": item_lookup, "metadata_df": metadata_df,
        "indexed_train": indexed_train, "ground_data": ground_data, "item_popularity": item_popularity,
        "combined_train_df": combined_train_df, "combined_test_df": combined_test_df,
        "indexed_test": indexed_test,
    }.items():
        df.write.mode("overwrite").parquet(f"{data}/{name}")

    # ALS: u1 gets 15 (ok), u2 gets 3 (partial), u3 gets nothing (no_candidates).
    als_raw = spark.createDataFrame(
        [
            (0, [(1, 5.0), (2, 4.5), (5, 4.0), (6, 3.0), (7, 2.0)]),
            (1, [(3, 9.0), (6, 8.0), (7, 7.0)]),
        ],
        RECS_SCHEMA,
    )
    als_novel = spark.createDataFrame(
        [
            (0, list(range(1, 16)), [0.9 - 0.01 * i for i in range(15)]),
            (1, [3, 6, 7], [0.8, 0.7, 0.6]),
        ],
        StructType([
            StructField("userIndex", IntegerType()),
            StructField("predicted_items", ArrayType(IntegerType())),
            StructField("genre_scores", ArrayType(DoubleType())),
        ]),
    )
    als_ckpt = f"{TMP}/als_checkpoint"
    als_raw.write.mode("overwrite").parquet(f"{als_ckpt}/als_raw_recs")
    als_novel.write.mode("overwrite").parquet(f"{als_ckpt}/als_novel")

    # Apriori: u1 gets 5 (incl. item_4, which lacks metadata), u2 gets 1, u3 nothing.
    ap_raw = spark.createDataFrame(
        [
            (0, [(4, 0.020), (5, 0.012), (1, 0.011), (2, 0.010), (6, 0.009), (9, 0.005)]),
            (1, [(0, 0.001)]),
        ],
        RECS_SCHEMA,
    )
    ap_novel = spark.createDataFrame(
        [
            (0, [4, 5, 1, 2, 6]),
            (1, [0]),
        ],
        StructType([
            StructField("userIndex", IntegerType()),
            StructField("predicted_items", ArrayType(IntegerType())),
        ]),
    )
    ap_ckpt = f"{TMP}/apriori_checkpoint"
    ap_raw.write.mode("overwrite").parquet(f"{ap_ckpt}/apriori_raw_recs")
    ap_novel.write.mode("overwrite").parquet(f"{ap_ckpt}/apriori_novel_recs")

    return config


def test_registry_and_load(spark, config):
    als = get_model("als", spark, config)
    assert isinstance(als, ALSServingModel)
    assert als.raw_recs is not None and als.novel_recs is not None
    # The ALS weights dir does not exist on disk — loading must not require it.
    assert not os.path.exists(f"{TMP}/als_checkpoint/als_model"), "test world must not contain als_model"
    assert als._consistency == "ok", f"fresh pair must be consistent, got {als._consistency}"

    ap = get_model("apriori", spark, config)
    assert isinstance(ap, AprioriServingModel)
    assert ap.novel_recs.count() == 2

    try:
        get_model("doesnotexist", spark, config)
        raise AssertionError("unknown model name must raise ValueError")
    except ValueError:
        pass

    print("PASS test_registry_and_load (registry resolves, precomputed recs load without weights)")


def test_recommend_user(spark, config):
    als = get_model("als", spark, config)

    ok = als.recommend_user("u1", 15)
    ok_rows = ok.collect()
    assert len(ok_rows) == 15, f"expected 15 recs, got {len(ok_rows)}"
    assert als.last_status == "ok", f"expected 'ok', got {als.last_status}"
    assert ok_rows[0]["itemIndex"] == 1 and ok_rows[0]["item_id"] == "item_1"
    assert ok_rows[0]["title"] == "T1"
    assert abs(ok_rows[0]["score"] - 0.9) < 1e-9
    assert ok_rows[4]["itemIndex"] == 5  # range(1,16) -> 5th is item 5
    ok.show(truncate=False)  # must be show()-ready

    partial = als.recommend_user("u2", 15)
    assert len(partial.collect()) == 3 and als.last_status == "partial"

    unknown = als.recommend_user("u9", 15)
    assert len(unknown.collect()) == 0 and als.last_status == "unknown_user"
    assert unknown.schema.fields == ok.schema.fields, "empty result must keep the full schema"

    no_cand = als.recommend_user("u3", 15)
    assert len(no_cand.collect()) == 0 and als.last_status == "no_candidates"

    print("PASS test_recommend_user (ok / partial / unknown_user / no_candidates)")


def test_apriori_scores_and_missing_metadata(spark, config):
    ap = get_model("apriori", spark, config)
    rows = ap.recommend_user("u1", 15).collect()
    assert len(rows) == 5 and ap.last_status == "partial"
    assert [r["score"] for r in rows] == [0.020, 0.012, 0.011, 0.010, 0.009], (
        f"apriori scores must come from the raw list: {[r['score'] for r in rows]}"
    )
    first = rows[0]
    assert first["itemIndex"] == 4 and first["item_id"] == "item_4"
    assert first["title"] is None, "item_4 has no metadata — title must be null, not an error"

    one = ap.recommend_user("u2", 15).collect()
    assert len(one) == 1 and one[0]["itemIndex"] == 0 and one[0]["score"] == 0.001

    print("PASS test_apriori_scores_and_missing_metadata")


def test_batch_and_eval_contracts(spark, config):
    als = get_model("als", spark, config)
    ap = get_model("apriori", spark, config)

    batch = als.recommend_users(["u1", "u2", "u9", "u3"], 15)
    batch_rows = batch.collect()
    assert len(batch_rows) == 18, f"u1(15)+u2(3)=18, got {len(batch_rows)}"
    assert "userId" in batch.columns
    assert {r["userId"] for r in batch_rows} == {"u1", "u2"}
    assert als.last_status == "batch"

    metrics = als.evaluate()
    assert {"coverage", "avg_recall", "precision_k", "map"} <= set(metrics), f"got {set(metrics)}"

    cmp = als.compare(ap)
    assert cmp["users_compared"] == 2, f"u1+u2 are the common users, got {cmp['users_compared']}"
    assert {"avg_item_overlap", "avg_genre_overlap", "avg_lang_overlap"} <= set(cmp)

    als.info()
    als.validate()

    print("PASS test_batch_and_eval_contracts (batch, evaluate, compare, info, validate)")


def test_consistency_guard(spark, config):
    old = time.time() - 2 * 3600
    for root, _, files in os.walk(f"{TMP}/als_checkpoint"):
        for name in files:
            os.utime(os.path.join(root, name), (old, old))

    als = get_model("als", spark, config)
    assert als._consistency == "stale", f"model ckpt 2h older than data ckpt must be 'stale', got {als._consistency}"

    try:
        get_model("als", spark, config, strict=True)
        raise AssertionError("strict=True must raise on a stale pair")
    except RuntimeError:
        pass

    print("PASS test_consistency_guard (stale pair detected; strict raises)")


def main():
    spark = get_local_spark()
    spark.sparkContext.setLogLevel("ERROR")
    config = build_world(spark)
    test_registry_and_load(spark, config)
    test_recommend_user(spark, config)
    test_apriori_scores_and_missing_metadata(spark, config)
    test_batch_and_eval_contracts(spark, config)
    test_consistency_guard(spark, config)
    spark.stop()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
