from abc import ABC, abstractmethod
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, ArrayType, StringType, IntegerType, DoubleType,
)

from utils.dataPipeline import DataPreparation, connect_spark_session
from utils.config import CONFIG, ALS_MODEL_PARAMS
from utils.RecommendationEvaluator import RecommendationEvaluator

_K_NOVEL = 15
_CONSISTENCY_TOLERANCE_MS = 5 * 60 * 1000

_DATA_PREP_CACHE = {}


def _get_shared_data_prep(spark, config):
    key = config.get("temp_path")
    if key not in _DATA_PREP_CACHE:
        data_prep = DataPreparation(spark, config)
        data_prep.load_data_checkpoint()
        _DATA_PREP_CACHE[key] = data_prep
    return _DATA_PREP_CACHE[key]


def _dir_mtime(spark, path):
    """Latest modification time (ms) across files up to 2 levels under path."""
    try:
        hadoop_path = spark._jvm.org.apache.hadoop.fs.Path(path)
        fs = hadoop_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
        result = {"mtime": 0}

        def scan(hp, depth):
            for st in fs.listStatus(hp):
                if st.isDirectory():
                    if depth > 0:
                        scan(st.getPath(), depth - 1)
                elif st.getModificationTime() > result["mtime"]:
                    result["mtime"] = st.getModificationTime()

        scan(hadoop_path, 2)
        return result["mtime"] or None
    except Exception:
        return None


def _fmt_ts(ms):
    if not ms:
        return "unknown"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class ServingModel(ABC):
    """
    A completed model, selected by name: its precomputed recommendation
    checkpoints (raw + novel) plus the data context (indices, lookups) they
    were built against. Model weights are NOT loaded — serving is a lookup
    in the precomputed recommendation tables.
    """

    name = None
    checkpoint_folder = None

    def __init__(self, spark, config, data_prep, strict=False):
        self.spark = spark
        self.config = config
        self.data_prep = data_prep
        self.strict = strict
        self.last_status = None
        self.raw_recs = None
        self.novel_recs = None
        self.ckpt_mtime = None
        self.data_ckpt_mtime = None
        self._consistency = "unchecked"
        self._evaluator = RecommendationEvaluator(spark, data_prep)

    @property
    def checkpoint_path(self):
        return f"{self.config['temp_path']}/{self.checkpoint_folder}"

    @abstractmethod
    def _load_artifacts(self):
        """Load this model's precomputed recommendation DataFrames (raw + novel)."""

    @abstractmethod
    def _scores_for(self, ui, items, novel_row, raw_row):
        """Per-item scores aligned to `items` (list, may contain None)."""

    def _model_details(self):
        pass

    def load(self):
        self._load_artifacts()
        self._check_consistency()
        return self

    def _check_consistency(self):
        self.ckpt_mtime = _dir_mtime(self.spark, self.checkpoint_path)
        self.data_ckpt_mtime = _dir_mtime(self.spark, f"{self.config['temp_path']}/default_checkpoint")
        if self.ckpt_mtime is None or self.data_ckpt_mtime is None:
            self._consistency = "unknown"
            print("  [consistency] could not stat checkpoint dirs; pair check skipped")
            return
        self._consistency = "ok"
        if self.ckpt_mtime < self.data_ckpt_mtime - _CONSISTENCY_TOLERANCE_MS:
            self._consistency = "stale"
            msg = (
                f"  [consistency WARNING] {self.checkpoint_folder} (last written "
                f"{_fmt_ts(self.ckpt_mtime)}) is OLDER than default_checkpoint "
                f"({_fmt_ts(self.data_ckpt_mtime)}). The model was trained on a "
                f"pre-rebuild index set — its {self.name} results may be invalid "
                f"(see BUG #1: cross-rebuild index mismatch)."
            )
            if self.strict:
                raise RuntimeError(msg.strip())
            print(msg)

    # ------------------------------------------------------------------
    # Serving
    # ------------------------------------------------------------------

    @staticmethod
    def _serving_schema(with_user=False):
        fields = []
        if with_user:
            fields.append(StructField("userId", StringType(), True))
        fields += [
            StructField("rank", IntegerType(), True),
            StructField("itemIndex", IntegerType(), True),
            StructField("item_id", StringType(), True),
            StructField("title", StringType(), True),
            StructField("Genres", ArrayType(StringType()), True),
            StructField("original_language", StringType(), True),
            StructField("score", DoubleType(), True),
        ]
        return StructType(fields)

    def _empty_result_df(self, with_user=False):
        return self.spark.createDataFrame([], self._serving_schema(with_user))

    def _resolve_user_index(self, user_id):
        rows = self.data_prep.user_lookup.filter(F.col("userId") == user_id).select("userIndex").collect()
        return rows[0]["userIndex"] if rows else None

    def _item_meta(self, item_indexes):
        if not item_indexes:
            return {}
        meta = self.data_prep.item_lookup.filter(F.col("itemIndex").isin(item_indexes))
        if self.data_prep.metadata_df is not None:
            meta = meta.join(self.data_prep.metadata_df, "item_id", "left")
        rows = meta.select("itemIndex", "item_id", "title", "Genres", "original_language").collect()
        return {
            r["itemIndex"]: {
                "item_id": r["item_id"],
                "title": r["title"],
                "Genres": r["Genres"],
                "original_language": r["original_language"],
            }
            for r in rows
        }

    def _assemble(self, rows, with_user=False):
        item_idx = 2 if with_user else 1
        meta = self._item_meta([r[item_idx] for r in rows])
        out = []
        for r in rows:
            m = meta.get(r[item_idx], {})
            tail = (m.get("item_id"), m.get("title"), m.get("Genres"),
                    m.get("original_language"), r[-1])
            if with_user:
                out.append((r[0], r[1], r[2]) + tail)
            else:
                out.append((r[0], r[1]) + tail)
        return self.spark.createDataFrame(out, self._serving_schema(with_user))

    def recommend_user(self, user_id, k=_K_NOVEL):
        """Top-k recommendations for one userId as a small DataFrame (.show()-ready).

        last_status: "ok" (k recs), "partial" (<k), "unknown_user" (not in the
        training index), "no_candidates" (indexed but the model produced none).
        Unknown/no-candidate users return an empty DataFrame with the same schema.
        """
        self.last_status = None
        ui = self._resolve_user_index(user_id)
        if ui is None:
            self.last_status = "unknown_user"
            print(f"No recommendations possible for userId={user_id}: not found in user_lookup (not in the training index).")
            return self._empty_result_df()

        novel_rows = self.novel_recs.filter(F.col("userIndex") == ui).collect()
        if not novel_rows:
            self.last_status = "no_candidates"
            print(f"No recommendations possible for userId={user_id}: model has no candidates for this user.")
            return self._empty_result_df()

        raw_rows = self.raw_recs.filter(F.col("userIndex") == ui).collect()
        raw_row = raw_rows[0] if raw_rows else None

        items = list(novel_rows[0]["predicted_items"])[:k]
        self.last_status = "ok" if len(items) >= k else "partial"
        if self.last_status == "partial":
            print(f"  [note] userId={user_id}: only {len(items)} candidates available (target {k}).")

        scores = self._scores_for(ui, items, novel_rows[0], raw_row)
        rows = [(rank, it, sc) for rank, (it, sc) in enumerate(zip(items, scores), start=1)]
        return self._assemble(rows)

    def recommend_users(self, user_ids, k=_K_NOVEL):
        """Batch version: one lookup fetch per table, result includes userId column."""
        ids = list(dict.fromkeys(user_ids))
        if not ids:
            self.last_status = "batch_empty"
            return self._empty_result_df(with_user=True)

        found = {
            r["userId"]: r["userIndex"]
            for r in self.data_prep.user_lookup.filter(F.col("userId").isin(ids)).collect()
        }
        missing = [u for u in ids if u not in found]
        if missing:
            print(f"  [note] {len(missing)} userId(s) not in user_lookup, skipped: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        if not found:
            self.last_status = "batch_empty"
            return self._empty_result_df(with_user=True)

        uis = list(found.values())
        novel = {r["userIndex"]: r for r in self.novel_recs.filter(F.col("userIndex").isin(uis)).collect()}
        raw = {r["userIndex"]: r for r in self.raw_recs.filter(F.col("userIndex").isin(uis)).collect()}

        rows = []
        no_candidates = []
        for u in ids:
            ui = found.get(u)
            novel_row = novel.get(ui) if ui is not None else None
            if novel_row is None:
                no_candidates.append(u)
                continue
            items = list(novel_row["predicted_items"])[:k]
            scores = self._scores_for(ui, items, novel_row, raw.get(ui))
            for rank, (it, sc) in enumerate(zip(items, scores), start=1):
                rows.append((u, rank, it, sc))
            if len(items) < k:
                print(f"  [note] userId={u}: only {len(items)} candidates available (target {k}).")

        if no_candidates:
            print(f"  [note] {len(no_candidates)} userId(s) have no candidates, skipped: {no_candidates[:5]}{' ...' if len(no_candidates) > 5 else ''}")

        self.last_status = "batch"
        return self._assemble(rows, with_user=True)

    # ------------------------------------------------------------------
    # Evaluation (shared contract — works for any registered model)
    # ------------------------------------------------------------------

    def evaluate(self, k_novel=_K_NOVEL):
        return self._evaluator.evaluate_model(self.raw_recs, self.novel_recs, k_novel=k_novel)

    def diagnostics(self):
        return self._evaluator.print_omega_model_diagnostics(self.novel_recs)

    def validate(self):
        return self._evaluator.run_advocate_qa_suite(self.novel_recs)

    def compare(self, other):
        if not isinstance(other, ServingModel):
            raise TypeError(f"compare() expects a ServingModel, got {type(other).__name__}")
        metrics = self._evaluator.compute_model_comparison_metrics(
            self.novel_recs, other.novel_recs, k_novel=_K_NOVEL
        )
        self._evaluator.print_model_comparison_report(metrics, name_a=self.name, name_b=other.name)
        return metrics

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    def info(self):
        print("\n" + "=" * 80)
        print(f"COMPLETED MODEL INFO: {self.name}")
        print("=" * 80)
        print(f"  Checkpoint:        {self.checkpoint_path}")
        print(f"  Model ckpt mtime:  {_fmt_ts(self.ckpt_mtime)}")
        print(f"  Data ckpt mtime:   {_fmt_ts(self.data_ckpt_mtime)}")
        print(f"  Pair consistency:  {self._consistency}")
        print(
            f"  Window (config):   base_date_str={self.config.get('base_date_str')}, "
            f"train_days={self.config.get('train_days')}, test_days={self.config.get('test_days')}, "
            f"threshold={self.config.get('distinct_user_content_threshold')}"
        )
        print(f"  Users w/ novel recs: {self.novel_recs.count():,}")
        print(f"  Users w/ raw recs:   {self.raw_recs.count():,}")
        self._model_details()
        print("=" * 80 + "\n")


class ALSServingModel(ServingModel):
    name = "als"
    checkpoint_folder = "als_checkpoint"

    def _load_artifacts(self):
        base = self.checkpoint_path
        self.raw_recs = self.spark.read.parquet(f"{base}/als_raw_recs").cache()
        self.novel_recs = self.spark.read.parquet(f"{base}/als_novel").cache()

    def _scores_for(self, ui, items, novel_row, raw_row):
        scores = getattr(novel_row, "genre_scores", None) or []
        if len(scores) < len(items):
            return [None] * len(items)
        return list(scores[:len(items)])

    def _model_details(self):
        p = ALS_MODEL_PARAMS
        print(
            f"  ALS params (utils/config.py): rank={p.get('rank')}, alpha={p.get('alpha')}, "
            f"regParam={p.get('regParam')}, maxIter={p.get('maxIter')}, "
            f"k_novel={p.get('k_novel')}, k_raw_recs={p.get('k_raw_recs')}"
        )
        print("  NOTE: params as configured at load time — verify against the journal entry for this checkpoint.")


class AprioriServingModel(ServingModel):
    name = "apriori"
    checkpoint_folder = "apriori_checkpoint"

    def _load_artifacts(self):
        base = self.checkpoint_path
        self.raw_recs = self.spark.read.parquet(f"{base}/apriori_raw_recs").cache()
        self.novel_recs = self.spark.read.parquet(f"{base}/apriori_novel_recs").cache()

    def _scores_for(self, ui, items, novel_row, raw_row):
        score_map = {}
        if raw_row is not None:
            for rec in raw_row["recommendations"]:
                score_map[rec["itemIndex"]] = rec["rating"]
        return [score_map.get(it) for it in items]

    def _model_details(self):
        print(
            f"  Apriori sim source: {self.config.get('apriori_results_path')} "
            f"(day={self.config.get('apriori_results_day')})"
        )
        print("  Scoring: sum of sim scores over watched items; scores shown from the raw top-50 list (null if item not in it).")


_MODEL_REGISTRY = {
    "als": ALSServingModel,
    "apriori": AprioriServingModel,
}


def register_model(name, model_cls):
    """Register a future model: subclass ServingModel, implement _load_artifacts
    and _scores_for, then register_model("name", MyServingModel)."""
    _MODEL_REGISTRY[name.lower()] = model_cls


def get_model(name, spark=None, config=None, strict=False):
    """Load a completed model by name: shared data checkpoint + the model's
    precomputed recommendation tables (raw + novel). `strict=True` turns the
    checkpoint-pair consistency warning into a hard error."""
    key = name.lower()
    if key not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Registered models: {sorted(_MODEL_REGISTRY)}")
    if config is None:
        config = CONFIG
    if spark is None:
        spark = connect_spark_session()
    data_prep = _get_shared_data_prep(spark, config)
    model = _MODEL_REGISTRY[key](spark, config, data_prep, strict=strict)
    print(f"Loading completed model '{key}' from {model.checkpoint_path} (precomputed recs, no weights)...")
    model.load()
    return model
