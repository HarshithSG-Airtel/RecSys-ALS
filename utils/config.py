from utils.dataPipeline import DataPreparation, connect_spark_session
from utils.ALSModelPipeline import ALSModelPipeline
from utils.RecommendationEvaluator import RecommendationEvaluator

CONFIG = {
    "base_date_str": "2026-12-01",
    "db_path": "gs://wynk-ml-workspace/projects/xstream_nlu/catalog-db/",
    "temp_path": "gs://wynk-ml-workspace/_temp/harshith/als",
    "test_days": 30,
    "train_days": 90,
    "playtime_history_path": "gs://wynk-ml-workspace/projects/rails_reranking/daily_user_watch_history_new",
    "click_history_path": "gs://wynk-ml-workspace/projects/rails_reranking/daily_user_click_watch_history_new",
    "apriori_results_path": "gs://wynk-ml-workspace/xstream/clickApriori/",
    "apriori_results_day": "2026-12-01",
    "distinct_user_content_threshold": 3
}

ALS_MODEL_PARAMS = {
    "maxIter": 15,
    "coldStartStrategy": "drop",
    "rank": 50,          # Drop from 100 to 50 to prevent overfitting sparse data
    "alpha": 10.0,       # Give the implicit signals a bit more weight
    "k_novel": 15,       # Generate more raw recs to filter later
    "k_raw_recs": 100,   # Generate 100 raw recs to filter later
    "implicitPrefs": True,
    "regParam": 0.05     # <-- CRITICAL FIX. Drop this from 1.0.
}