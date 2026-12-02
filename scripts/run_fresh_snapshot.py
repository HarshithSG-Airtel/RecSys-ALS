"""
Fresh-snapshot run — 2026-12-02 (T3)

Rebuilds the data checkpoint, retrains ALS, regenerates Apriori recs, and runs
the unified head-to-head evaluation on the LATEST complete window:

    base_date_str = 2026-12-01
    test  = 2026-11-02 .. 2026-12-01 (30 days)
    train = 2026-08-04 .. 2026-11-01 (90 days)

Mirrors the user's notebook flow EXACTLY (same calls, same order):
  trainAndLoad.ipynb Scenario A cells 2-3:
    DataPreparation(decay=True) -> prepare_features_and_metadata()
    -> add_custom_user_data(3 dev test users, confidence 4.0)
    -> build_indices_and_ground_truth(penalize_popularity=False)
    -> save_data_checkpoint()
    -> fresh DataPreparation().load_data_checkpoint()
    -> ALSModelPipeline.train_ALS(ALS_MODEL_PARAMS) -> save_model_checkpoint()
  compare_models.ipynb (unified 2026-12-02) cells 1-10:
    get_model(strict=True) both -> info() -> data diagnostics -> oracle
    baseline -> per-model evaluate/diagnostics/validate -> compare ->
    side-by-side + journal summary
  compare_models.ipynb last section (production):
    AprioriModelPipeline.generate_recommendations(k_novel=15)
    -> save_model_checkpoint("apriori_checkpoint")

Writes to GCS under config['temp_path']. The 2026-09-07 test-run checkpoints
are preserved in gs://.../als/_backup_20261202/ (verified 2026-12-02).

Launch (YARN, no SPARK_CONF_DIR override — this is a cluster run):
    SPARK_DRIVER_MEMORY=8g PYTHONUNBUFFERED=1 python3 scripts/run_fresh_snapshot.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataPipeline import DataPreparation, connect_spark_session
from utils.ALSModelPipeline import ALSModelPipeline
from utils.AprioriModelPipeline import AprioriModelPipeline
from utils.RecommendationEvaluator import RecommendationEvaluator
from utils.config import CONFIG, ALS_MODEL_PARAMS
from utils.model_serving import get_model
from utils.user_overlap_analysis import analyze_user_overlap


def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80, flush=True)


def main():
    t0 = time.time()
    banner("FRESH SNAPSHOT RUN — started")
    print(f"base_date_str = {CONFIG['base_date_str']}  (test {CONFIG['test_days']}d / "
          f"train {CONFIG['train_days']}d)")
    print(f"threshold = {CONFIG['distinct_user_content_threshold']}   "
          f"apriori sim day = {CONFIG['apriori_results_day']}")
    print(f"ALS params = {ALS_MODEL_PARAMS}")
    print(f"GCS target = {CONFIG['temp_path']}", flush=True)

    spark = connect_spark_session()

    # ------------------------------------------------------------------
    # STEP 1 — Data prep (mirror of trainAndLoad Scenario A, cell 2)
    # ------------------------------------------------------------------
    banner("STEP 1: DATA PREP (decay=True — mirror of Scenario A)")
    data_prep = DataPreparation(spark, CONFIG, decay=True)
    data_prep.prepare_features_and_metadata()

    # Same 3 dev test users as the user's Scenario A cell (kept for
    # comparability with prior runs; they only add 3 train users).
    test_users = [
        {"userId": "User_1",
         "watch_history": "HOTSTAR_DTH_TVSHOW_1271337449, HOTSTAR_DTH_MOVIE_1271509950, HOTSTAR_DTH_MOVIE_1271305185"},
        {"userId": "User_2",
         "watch_history": "HOTSTAR_DTH_MOVIE_1271511297, HOTSTAR_DTH_MOVIE_1271527032, HOTSTAR_DTH_TVSHOW_1271419298"},
        {"userId": "User_3",
         "watch_history": ["SHEMAROOME_MOVIE_5f20071fa609d206c800aa88", "HOTSTAR_DTH_MOVIE_3595",
                           "HOTSTAR_DTH_TVSHOW_1271461884", "HOTSTAR_DTH_MOVIE_1442",
                           "HOTSTAR_DTH_TVSHOW_1271406274", "HOTSTAR_DTH_TVSHOW_1271435288",
                           "SONYLIV_VOD_TVSHOW_1700000852"]},
    ]
    data_prep.add_custom_user_data(test_users, confidence_score=4.0)
    data_prep.build_indices_and_ground_truth(penalize_popularity=False)
    data_prep.save_data_checkpoint()
    data_prep.print_data_funnel_metrics()

    # ------------------------------------------------------------------
    # STEP 2 — Train ALS (mirror of Scenario A, cell 3)
    # ------------------------------------------------------------------
    banner("STEP 2: ALS TRAINING (ALS_MODEL_PARAMS)")
    fresh = DataPreparation(spark, CONFIG)
    fresh.load_data_checkpoint()
    als_pipeline = ALSModelPipeline(spark, CONFIG, data_prep=fresh)
    als_pipeline.train_ALS(ALS_MODEL_PARAMS)
    als_pipeline.save_model_checkpoint()

    # ------------------------------------------------------------------
    # STEP 3 — Regenerate Apriori recs (mirror of compare_models last section)
    # ------------------------------------------------------------------
    banner("STEP 3: APRIORI REGENERATION (sim day from config)")
    apriori_pipeline = AprioriModelPipeline(spark, CONFIG, fresh)
    apriori_pipeline.generate_recommendations(k_novel=15)
    apriori_pipeline.save_model_checkpoint("apriori_checkpoint")

    # ------------------------------------------------------------------
    # STEP 4 — Unified head-to-head evaluation (compare_models cells 1-10)
    # ------------------------------------------------------------------
    banner("STEP 4: UNIFIED HEAD-TO-HEAD EVALUATION")
    als = get_model("als", spark, CONFIG, strict=True)
    apriori = get_model("apriori", spark, CONFIG, strict=True)
    dp = als.data_prep  # shared DataPreparation (both models, same snapshot)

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
