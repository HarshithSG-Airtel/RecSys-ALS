"""
BUG #6 — upstream clickApriori schema drift breaks the directory-level read.

Failure mode (2026-12-02 production run): `AprioriModelPipeline.
generate_recommendations` reads the WHOLE partition directory
(`apriori_results_path` = gs://wynk-ml-workspace/xstream/clickApriori/,
757 day= partitions, 2024-05-23 .. 2026-12-01) and filters by day AFTERWARD.
The upstream xstream job switched its output schema on 2026-11-09:

  - day <= 2026-11-08:  similar_items: array<struct<item_id: string,
                       score: FLOAT>>
  - day =  2026-11-09:  similar_items: array<struct<reco: string,
                       score: DOUBLE, ln: array<string>, cp: string,
                       genres: array<string>, type: string>>
                       (the ONE day with the `reco` field name)
  - day >= 2026-11-10:  similar_items: array<struct<item_id: string,
                       score: DOUBLE, ln: array<string>, cp: string,
                       genres: array<string>, type: string>>

Cross-variant schema merge fails: [CANNOT_MERGE_INCOMPATIBLE_DATA_TYPE] —
Spark 3.5's StructType.merge has NO float→double widening (verified against
the v3.5.0 source, sql/api StructType.scala mergeInternal: only exact
equality, decimal precision, intervals; everything else throws). The
`reco` field-name change is a red herring for the merge (name unions are
allowed); the fatal conflict is score FLOAT vs DOUBLE.

Fix (proposed): read ONLY the pinned day partition directly:
    spark.read.parquet(f"{apriori_results_path}day={apriori_results_day}")
One partition = one schema = no merge, immune to upstream drift. Verified
working in production: YARN probe read day=2026-12-01 → 18,241 rows.

Tests (local Spark, synthetic fixtures, no GCS/YARN):
  1. test_direct_schema_merge_raises — the EXACT production error,
     deterministically: Java StructType.merge(old_variant, new_variant)
     must raise CANNOT_MERGE_INCOMPATIBLE_DATA_TYPE (both directions, and
     old vs the clean new variant). This proves the two schema families
     cannot coexist in one merged read.
  2. test_day_partition_read_succeeds — the fix: reading only the pinned
     day partition works, rows intact, and the columns the pipeline
     consumes (item_id, similar_items[].item_id, similar_items[].score)
     are present and typed as expected.
  3. test_fixed_path_expression_resolves — the exact path construction
     the fix uses in AprioriModelPipeline resolves to a clean read, for
     both schema variants (old-style pinned day and new-style pinned day).
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T


def make_spark():
    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("apriori-schema-drift-test")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# --- The three real schema variants (verified on GCS, 2026-12-02) ---------

def old_schema():
    """day <= 2026-11-08."""
    return T.StructType([
        T.StructField("item_id", T.StringType()),
        T.StructField("similar_items", T.ArrayType(T.StructType([
            T.StructField("item_id", T.StringType()),
            T.StructField("score", T.FloatType()),
        ]))),
    ])


def reco_schema():
    """day = 2026-11-09 (the one-day `reco` field-name variant)."""
    return T.StructType([
        T.StructField("item_id", T.StringType()),
        T.StructField("similar_items", T.ArrayType(T.StructType([
            T.StructField("reco", T.StringType()),
            T.StructField("score", T.DoubleType()),
            T.StructField("ln", T.ArrayType(T.StringType())),
            T.StructField("cp", T.StringType()),
            T.StructField("genres", T.ArrayType(T.StringType())),
            T.StructField("type", T.StringType()),
        ]))),
    ])


def new_schema():
    """day >= 2026-11-10 (incl. the pinned 2026-12-01)."""
    return T.StructType([
        T.StructField("item_id", T.StringType()),
        T.StructField("similar_items", T.ArrayType(T.StructType([
            T.StructField("item_id", T.StringType()),
            T.StructField("score", T.DoubleType()),
            T.StructField("ln", T.ArrayType(T.StringType())),
            T.StructField("cp", T.StringType()),
            T.StructField("genres", T.ArrayType(T.StringType())),
            T.StructField("type", T.StringType()),
        ]))),
    ])


BASE = "/tmp/opencode/apriori_drift_test"
DAY_OLD = "2026-11-01"   # old schema
DAY_MID = "2026-11-09"   # reco variant
DAY_NEW = "2026-12-01"   # new schema (the pinned day in config)


def _write_partitions(spark):
    spark.createDataFrame(
        [("A", [("B", 0.5)]), ("C", [("D", 0.25)])], schema=old_schema(),
    ).write.mode("overwrite").parquet(f"{BASE}/day={DAY_OLD}")

    spark.createDataFrame(
        [("A", [("B", 0.5, ["en"], "PROV", ["Drama"], "movie")])],
        schema=reco_schema(),
    ).write.mode("overwrite").parquet(f"{BASE}/day={DAY_MID}")

    spark.createDataFrame(
        [
            ("A", [("B", 0.5, ["en"], "PROV", ["Drama"], "movie")]),
            ("E", [("F", 0.75, ["en"], "PROV", ["Comedy"], "show")]),
        ],
        schema=new_schema(),
    ).write.mode("overwrite").parquet(f"{BASE}/day={DAY_NEW}")


def test_direct_schema_merge_raises(spark):
    """The exact production error, deterministic: StructType.merge across
    the FLOAT-score and DOUBLE-score variants must raise
    CANNOT_MERGE_INCOMPATIBLE_DATA_TYPE (Spark 3.5 has no float→double
    widening in schema merge)."""
    import py4j

    pairs = [
        ("old -> new", old_schema(), new_schema()),
        ("new -> old", new_schema(), old_schema()),
        ("old -> reco", old_schema(), reco_schema()),
        ("reco -> old", reco_schema(), old_schema()),
    ]
    for name, a, b in pairs:
        ja, jb = _to_java(spark, a), _to_java(spark, b)
        try:
            ja.merge(jb)
        except py4j.protocol.Py4JJavaError as e:
            cause = str(e.java_exception)
            assert "CANNOT_MERGE_INCOMPATIBLE_DATA_TYPE" in cause, (
                f"[{name}] expected the schema-merge error, got: {cause[:300]}"
            )
            print(f"  [{name}] raises as expected")
        else:
            raise AssertionError(
                f"[{name}] StructType.merge did NOT raise — the two schema "
                "families are compatible, which contradicts the production "
                "failure; check Spark version semantics."
            )


def _to_ddl(dt):
    """Recursive DDL string for the type subset the test needs (space form,
    the format StructType.fromDDL accepts)."""
    if isinstance(dt, T.StringType):
        return "STRING"
    if isinstance(dt, T.FloatType):
        return "FLOAT"
    if isinstance(dt, T.DoubleType):
        return "DOUBLE"
    if isinstance(dt, T.ArrayType):
        return f"ARRAY<{_to_ddl(dt.elementType)}>"
    if isinstance(dt, T.StructType):
        inner = ", ".join(f"{f.name} {_to_ddl(f.dataType)}" for f in dt.fields)
        return f"STRUCT<{inner}>"
    raise TypeError(f"unsupported type in test: {dt}")


def _to_java(spark, pst):
    """PySpark StructType -> Java StructType via DDL (avoids py4j
    constructor/boxing quirks)."""
    ddl = ", ".join(f"{f.name} {_to_ddl(f.dataType)}" for f in pst.fields)
    return spark._jvm.org.apache.spark.sql.types.StructType.fromDDL(ddl)


def test_day_partition_read_succeeds(spark):
    """The fix: reading only the pinned day partition works and rows are
    intact — including the exact columns the pipeline consumes."""
    df = spark.read.parquet(f"{BASE}/day={DAY_NEW}")
    assert df.count() == 2
    assert {"item_id", "similar_items"} <= set(df.columns)

    # pipeline usage: slice(similar_items, 1, 20) → sim_item.item_id/.score
    sliced = df.withColumn("top_sim_items", F.expr("slice(similar_items, 1, 20)")) \
        .select("item_id", F.explode("top_sim_items").alias("sim_item")) \
        .select(F.col("sim_item.item_id").alias("rec_item_id"),
                F.col("sim_item.score").alias("raw_score"))
    rows = sliced.collect()
    by_src = {r.rec_item_id: r.raw_score for r in rows}
    assert abs(float(by_src["B"]) - 0.5) < 1e-9
    assert abs(float(by_src["F"]) - 0.75) < 1e-9

    # new side-fields present and typed
    sim = df.filter("item_id = 'E'").select("similar_items").first()["similar_items"][0]
    assert list(sim["ln"]) == ["en"]
    assert sim["cp"] == "PROV"
    assert list(sim["genres"]) == ["Comedy"]
    assert sim["type"] == "show"


def test_fixed_path_expression_resolves(spark):
    """The exact path construction the fix uses in AprioriModelPipeline."""
    apriori_results_path = BASE.rstrip("/") + "/"
    # pinned NEW-schema day (production: 2026-12-01)
    df = spark.read.parquet(f"{apriori_results_path}day={DAY_NEW}")
    assert df.count() == 2
    # a pinned OLD-schema day must ALSO be independently readable
    df_old = spark.read.parquet(f"{apriori_results_path}day={DAY_OLD}")
    assert df_old.count() == 2
    assert set(df_old.columns) == {"item_id", "similar_items"}


def main():
    spark = make_spark()
    try:
        if os.path.exists(BASE):
            shutil.rmtree(BASE)
        _write_partitions(spark)

        for name, fn in [
            ("direct schema merge raises (production error)", test_direct_schema_merge_raises),
            ("day partition read succeeds", test_day_partition_read_succeeds),
            ("fixed path expression resolves", test_fixed_path_expression_resolves),
        ]:
            fn(spark)
            print(f"PASS: {name}")
        print("ALL PASSED")
    finally:
        spark.stop()
        shutil.rmtree(BASE, ignore_errors=True)


if __name__ == "__main__":
    main()
