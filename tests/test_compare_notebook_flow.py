"""
Tests for the completed compare_models.ipynb evaluation flow (2026-12-02).

Replays the notebook's exact call sequence on the synthetic 3-user world
from tests/test_model_serving.py, on local Spark (no YARN, no GCS):

  1. oracle baseline path: ground_data renamed -> print_omega_model_diagnostics
     + run_advocate_qa_suite + analyze_ground_truth_distributions (notebook cell 4)
  2. per-model eval suite: get_model(strict=True) -> evaluate / diagnostics /
     validate, for both models (notebook cells 1, 6, 8)
  3. head-to-head: compare() + the side-by-side table logic (delta + winner)
     from notebook cell 10, with expected winners asserted

Run (NO YARN):

    env SPARK_CONF_DIR=/tmp/opencode/empty_spark_conf python3 tests/test_compare_notebook_flow.py
"""
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import SparkSession

from test_model_serving import TMP, build_world, get_local_spark
from utils.model_serving import get_model


def _run_quiet(fn):
    """Run fn (which prints report banners) and capture its stdout."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue()


def test_oracle_baseline_path(spark, config):
    """Notebook cell 4: ground truth plays the 'model' role through the same
    eval scripts; must complete without schema errors and must PASS amnesia
    (no ground-truth user re-watches a training item in this world) and
    report genre distributions."""
    data_prep = get_model("als", spark, config).data_prep
    from utils.RecommendationEvaluator import RecommendationEvaluator

    evaluator = RecommendationEvaluator(spark, data_prep)
    oracle_df = (
        data_prep.ground_data.withColumnRenamed("actual_items", "predicted_items").cache()
    )

    out = _run_quiet(lambda: (
        evaluator.print_omega_model_diagnostics(oracle_df),
        evaluator.run_advocate_qa_suite(oracle_df),
        evaluator.analyze_ground_truth_distributions(),
    ))
    oracle_df.unpersist()

    assert "OMEGA-LEVEL MODEL DIAGNOSTICS" in out
    assert "Novelty filter is working perfectly" in out, (
        "oracle amnesia must PASS: no user's test items overlap their train items"
    )
    assert "Top 10 Genres in Ground Truth" in out
    assert "Drama" in out and "Comedy" in out, "GT genre table must list the synthetic genres"
    assert "ORACLE ALIGNMENT" in out

    print("PASS test_oracle_baseline_path (oracle through the identical eval scripts)")


def test_per_model_eval_suite(spark, config):
    """Notebook cells 1 + 6 + 8: strict load, then the same three calls for
    both models; evaluate() must return the 4-metric dict."""
    als = get_model("als", spark, config, strict=True)
    ap = get_model("apriori", spark, config, strict=True)
    assert als._consistency == "ok" and ap._consistency == "ok"

    als_metrics, ap_metrics = {}, {}
    _run_quiet(lambda: als_metrics.update(als.evaluate(15)))
    _run_quiet(lambda: ap_metrics.update(ap.evaluate(15)))
    for m in (als_metrics, ap_metrics):
        assert {"coverage", "avg_recall", "precision_k", "map"} <= set(m), f"got {set(m)}"

    _run_quiet(als.diagnostics)
    _run_quiet(ap.diagnostics)
    _run_quiet(als.validate)
    _run_quiet(ap.validate)

    print("PASS test_per_model_eval_suite (same 3-call suite, model swapped)")
    return als, ap, als_metrics, ap_metrics


def test_head_to_head_and_side_by_side(als, ap, als_metrics, ap_metrics):
    """Notebook cell 10: compare() + side-by-side table with delta + winner.
    Expected on the synthetic world:
      - ALS wins P/R/MAP (u1's ground truth is item 7: ALS ranks it, Apriori doesn't)
      - Apriori wins coverage (7 unique raw items vs ALS's 6, out of 20)
    """
    comparison = als.compare(ap)
    assert comparison["users_compared"] == 2

    print()
    rows = []
    for key in ("precision_k", "avg_recall", "map", "coverage"):
        a, b = als_metrics[key], ap_metrics[key]
        winner = "ALS" if a > b else ("Apriori" if b > a else "tie")
        delta = a - b
        assert (delta > 0) == (winner == "ALS") and (delta < 0) == (winner == "Apriori")
        rows.append((key, a, b, winner))
        print(f"  {key:<12} ALS={a:.4f} Apriori={b:.4f} delta={delta:+.4f} winner={winner}")

    winners = {k: w for k, _, _, w in rows}
    assert winners["precision_k"] == "ALS", winners
    assert winners["avg_recall"] == "ALS", winners
    assert winners["map"] == "ALS", winners
    assert winners["coverage"] == "Apriori", winners

    print("PASS test_head_to_head_and_side_by_side (delta/winner logic + expected winners)")


def main():
    spark = get_local_spark()
    spark.sparkContext.setLogLevel("ERROR")
    config = build_world(spark)
    test_oracle_baseline_path(spark, config)
    als, ap, als_metrics, ap_metrics = test_per_model_eval_suite(spark, config)
    test_head_to_head_and_side_by_side(als, ap, als_metrics, ap_metrics)
    spark.stop()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
