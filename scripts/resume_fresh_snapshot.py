"""
Resume of the fresh-snapshot run — 2026-12-02 (T3, after BUG #6 fix)

The full run (scripts/run_fresh_snapshot.py) completed on YARN:
  STEP 1  data prep (decay, 3 custom test users) + default_checkpoint WRITTEN
          (GCS 06:34-06:36, anchor 2026-12-01: test 11-02..12-01,
          train 08-04..11-01, threshold 3)
  STEP 2  ALS training + als_checkpoint WRITTEN (als_model 06:43,
          als_raw_recs 06:45, als_novel 06:46)
  STEP 3  Apriori regen FAILED (BUG #6: upstream clickApriori schema drift
          2026-11-09, FLOAT vs DOUBLE score; directory-level read can't
          merge) — now fixed in utils/AprioriModelPipeline.py (read only
          the pinned day partition; user-approved 2026-12-02)
  STEP 4  unified evaluation — not reached

This script resumes at STEP 3 using the fresh checkpoints already on GCS:
  load_data_checkpoint → Apriori regen (sim day 2026-12-01)
  → save apriori_checkpoint → the complete unified head-to-head evaluation
  (compare_models.ipynb cells 1-10 flow: strict get_model loads + BUG #1
  consistency guards, provenance, data diagnostics, oracle baseline,
  per-model evaluate/diagnostics/validate, head-to-head compare,
  side-by-side + journal summary).

No re-prep, no retrain — the data/model checkpoints are the consistent
12-01 snapshot from the first run.

Launch (YARN, no SPARK_CONF_DIR override — this is a cluster run):
    SPARK_DRIVER_MEMORY=8g PYTHONUNBUFFERED=1 python3 scripts/resume_fresh_snapshot.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataPipeline import DataPreparation, connect_spark_session
from utils.AprioriModelPipeline import AprioriModelPipeline
from utils.RecommendationEvaluator import RecommendationEvaluator
from utils.config import CONFIG
from utils.model_serving import get_model
from utils.user_overlap_analysis import analyze_user_overlap


def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80, flush=True)


def main():
    t0 = time.time()
    banner("RESUME RUN — fresh 12-01 snapshot (Apriori regen + unified eval)")
    print(f"base_date_str = {CONFIG['base_date_str']}  (test {CONFIG['test_days']}d / "
          f"train {CONFIG['train_days']}d)")
    print(f"threshold = {CONFIG['distinct_user_content_threshold']}   "
          f"apriori sim day = {CONFIG['apriori_results_day']}")
    print(f"GCS target = {CONFIG['temp_path']}", flush=True)

    spark = connect_spark_session()

    # ------------------------------------------------------------------
    # Load the fresh data checkpoint (written 2026-12-02 by the full run)
    # ------------------------------------------------------------------
    banner("STEP R1: LOAD DATA CHECKPOINT (fresh 12-01 snapshot)")
    dp = DataPreparation(spark, CONFIG)
    dp.load_data_checkpoint()

    # ------------------------------------------------------------------
    # STEP 3 (retry) — Regenerate Apriori recs (BUG #6 fix in place)
    # ------------------------------------------------------------------
    banner("STEP R2: APRIORI REGENERATION (sim day from config, BUG #6 fixed)")
    apriori_pipeline = AprioriModelPipeline(spark, CONFIG, dp)
    apriori_pipeline.generate_recommendations(k_novel=15)
    apriori_pipeline.save_model_checkpoint("apriori_checkpoint")

    # ------------------------------------------------------------------
    # STEP 4 — Unified head-to-head evaluation (compare_models cells 1-10)
    # ------------------------------------------------------------------
    banner("STEP R3: UNIFIED HEAD-TO-HEAD EVALUATION")
    als = get_model("als", spark, CONFIG, strict=True)
    apriori = get_model("apriori", spark, CONFIG, strict=True)

    als.info()
    apriori.info()
    dp.print_individual_data_diagnostics()
    analyze_user_overlap(dp)

    # Oracle baseline: ground truth through the identical eval scripts
    evaluator = RecommendationEvaluator(spark, dp)
    oracle_df = dp.ground_data.withColumnRenamed("actual_items", "predicted_items").cache()
    evaluator.print_omega_model_diagnostics(oracle_df)
    evaluator.run_advocate_qa_suite(oracle_df)
    evaluator.analyze_ground_truth_distributions()
    oracle_df.unpersist()

    banner("EVALUATING: ALS  (checkpoint pair verified consistent above)")
    als_metrics = als.evaluate(k_novel=15)
    als.diagnostics()
    als.validate()

    banner("EVALUATING: APRIORI  (checkpoint pair verified consistent above)")
    apriori_metrics = apriori.evaluate(k_novel=15)
    apriori.diagnostics()
    apriori.validate()

    comparison = als.compare(apriori)

    k = 15
    banner(f"SIDEBY-SIDE @ k={k}  (one consistent data snapshot)")
    print(f"{'Metric':<22}{'ALS':>12}{'Apriori':>12}{'delta (ALS-Ap)':>16}   Winner")
    print("-" * 78)
    for key, label in [("precision_k", f"Precision@{k}"), ("avg_recall", f"Recall@{k}"),
                       ("map", "MAP"), ("coverage", "Coverage@raw")]:
        a, b = als_metrics[key], apriori_metrics[key]
        winner = "ALS" if a > b else ("Apriori" if b > a else "tie")
        print(f"{label:<22}{a:>12.4f}{b:>12.4f}{a - b:>+16.4f}   {winner}")
    print("-" * 78)
    print("NOTE: Coverage is computed on each model's OWN raw table and is only")
    print("partly comparable (BUG #4): ALS raw = top-50 unfiltered (includes")
    print("watched items); Apriori raw = top-50 novel-filtered. Precision/Recall/")
    print("MAP use the IDENTICAL code path, ground truth and user set for both.")

    banner("JOURNAL SUMMARY")
    print(f"Snapshot: base_date_str={CONFIG.get('base_date_str')}, "
          f"train_days={CONFIG.get('train_days')}, test_days={CONFIG.get('test_days')}, "
          f"threshold={CONFIG.get('distinct_user_content_threshold')}")
    print(f"ALS:     P@{k}={als_metrics['precision_k']:.4f}  R@{k}={als_metrics['avg_recall']:.4f}  "
          f"MAP={als_metrics['map']:.4f}  coverage={als_metrics['coverage']:.4f}")
    print(f"Apriori: P@{k}={apriori_metrics['precision_k']:.4f}  R@{k}={apriori_metrics['avg_recall']:.4f}  "
          f"MAP={apriori_metrics['map']:.4f}  coverage={apriori_metrics['coverage']:.4f}")
    print(f"Overlap: users={comparison['users_compared']:,}  item={comparison['avg_item_overlap']:.1f}%  "
          f"genre={comparison['avg_genre_overlap']:.1f}%  lang={comparison['avg_lang_overlap']:.1f}%")
    print(f"Total wall time: {(time.time() - t0) / 60:.1f} min")

    spark.stop()
    print("RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
