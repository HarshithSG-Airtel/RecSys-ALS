from pyspark.mllib.evaluation import RankingMetrics
from pyspark.sql import functions as F

class RecommendationEvaluator:
    """
    A model-agnostic evaluation suite for Recommender Systems.
    Takes prediction DataFrames and benchmarks them using the provided data_prep setup.
    """
    
    def __init__(self, spark, data_prep):
        self.spark = spark
        self.data_prep = data_prep

    def evaluate_model(self, raw_recs_df, novel_recs_df, k_novel=15):
        if raw_recs_df is None or novel_recs_df is None:
            raise ValueError("Prediction DataFrames missing.")

        print("\n" + "="*50)
        print("EVALUATING MODEL METRICS")
        print("="*50)

        # METRIC 1: COVERAGE (@ raw recommendations)
        exploded_recs = raw_recs_df.select(
            "userIndex", 
            F.explode("recommendations").alias("rec")
        ).select("userIndex", F.col("rec.itemIndex").alias("itemIndex"))

        item_counts = exploded_recs.groupBy("itemIndex").agg(F.count("userIndex").alias("times_recommended"))

        final_counts_df = self.data_prep.item_lookup.join(item_counts, on="itemIndex", how="left") \
            .fillna({"times_recommended": 0})

        total_items = final_counts_df.count()
        covered_items = final_counts_df.filter(F.col("times_recommended") > 0).count()
        
        coverage = covered_items / total_items if total_items > 0 else 0.0

        # RECOMMENDATION FREQUENCY SCORE & PERCENTILES
        stats = item_counts.select(
            F.max("times_recommended").alias("max_c"), 
            F.min("times_recommended").alias("min_c")
        ).collect()[0]

        max_c = stats["max_c"] or 1
        min_c = stats["min_c"] or 0

        if max_c > min_c:
            item_counts = item_counts.withColumn(
                "rec_frequency_score", 
                ((F.col("times_recommended") - min_c) / (max_c - min_c)) * 99.0 + 1.0
            )
        else:
            item_counts = item_counts.withColumn("rec_frequency_score", F.lit(1.0))

        quantiles = [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        percentiles = item_counts.stat.approxQuantile("rec_frequency_score", quantiles, 0.001)

        print("\n--- Recommendation Frequency Percentiles ---")
        for q, p in zip(quantiles, percentiles):
            print(f"{int(q * 100)}th Percentile: {p:.1f} rec_frequency_score(1-100)")

        # METRIC 2: RECALL / PRECISION (@ novel recommendations)
        ground_truth = self.data_prep.ground_data
        train_users = self.data_prep.indexed_train.select("userIndex").distinct()
        valid_ground_truth = ground_truth.join(train_users, on="userIndex", how="inner")

        joined_data = novel_recs_df.join(valid_ground_truth, "userIndex").dropna()
        
        eval_df = joined_data \
            .withColumn("hits", F.size(F.array_intersect(F.col("predicted_items"), F.col("actual_items")))) \
            .withColumn("actual_count", F.size(F.col("actual_items"))) \
            .withColumn("recall", F.col("hits") / F.col("actual_count"))
            
        avg_recall = eval_df.select(F.mean("recall")).collect()[0][0] or 0.0
        
        rdd_data = joined_data.select("predicted_items", "actual_items").rdd.map(tuple)
        metrics = RankingMetrics(rdd_data)

        Model_Metrics = {
            "coverage": coverage,
            "avg_recall": avg_recall,
            "precision_k": metrics.precisionAt(k_novel),
            "map": metrics.meanAveragePrecision
        }
        print(f"Catalog Coverage: {Model_Metrics['coverage']:.4f}  ({covered_items} / {total_items} items recommended)")

        print(f"\n[Ranking Performance]")
        print(f"Users Evaluated (Train/Test intersection): {joined_data.count()}")
        print(f"Precision@{k_novel}: {Model_Metrics['precision_k']:.4f}")
        print(f"Recall@{k_novel}:    {Model_Metrics['avg_recall']:.4f}")
        print(f"MAP:             {Model_Metrics['map']:.4f}")
        print("="*50 + "\n")

        return Model_Metrics
    
    def print_omega_model_diagnostics(self, novel_recs_df):
        if novel_recs_df is None:
            print("Error: Novel predictions missing.")
            return

        print("\n" + "="*80)
        print("OMEGA-LEVEL MODEL DIAGNOSTICS: BEHAVIOR & OUTPUT SKEW")
        print("="*80)

        exploded_recs = novel_recs_df.select(
            "userIndex", 
            F.explode("predicted_items").alias("itemIndex")
        ).cache()

        total_recs_given = exploded_recs.count()
        users_evaluated = novel_recs_df.count()

        rec_item_counts = exploded_recs.groupBy("itemIndex").agg(F.count("*").alias("times_recommended")).cache()
        unique_items_recommended = rec_item_counts.count()
        total_catalog_size = self.data_prep.item_lookup.count()
        catalog_coverage_pct = (unique_items_recommended / total_catalog_size) * 100 if total_catalog_size > 0 else 0

        print(f"\n[1. CATALOG COVERAGE & UTILIZATION]")
        print(f"  Users Evaluated:         {users_evaluated:,}")
        print(f"  Total Recs Generated:    {total_recs_given:,}")
        print(f"  Unique Items Suggested:  {unique_items_recommended:,} out of {total_catalog_size:,} ({catalog_coverage_pct:.2f}% Coverage)")

        rec_q = rec_item_counts.stat.approxQuantile("times_recommended", [0.5, 0.90, 0.95, 0.99, 1.0], 0.01)
        
        top_1_threshold = rec_q[3]
        top_1_recs = rec_item_counts.filter(F.col("times_recommended") >= top_1_threshold).agg(F.sum("times_recommended")).collect()[0][0] or 0
        top_1_recs_pct = (top_1_recs / total_recs_given) * 100 if total_recs_given > 0 else 0

        print(f"\n[2. RECOMMENDATION SKEW (Diversity of Output)]")
        print(f"  Median Item Rec'd:       {rec_q[0]:.0f} times")
        print(f"  95th Percentile:         {rec_q[2]:.0f} times")
        print(f"  99th Percentile:         {rec_q[3]:.0f} times")
        print(f"  Max (The Model's Fav):   {rec_q[4]:.0f} times")
        print(f"  -> WARNING ALARM: The top 1% of items consume {top_1_recs_pct:.1f}% of all recommendation slots.")
        if top_1_recs_pct > 30.0:
            print(f"     (Status: CRITICAL. Model has collapsed into a popularity algorithm.)")

        original_pop = self.data_prep.item_popularity \
            .join(self.data_prep.item_lookup, on="item_id", how="inner") \
            .select("itemIndex", "popularity_score")
            
        recs_with_pop = rec_item_counts.join(original_pop, on="itemIndex", how="left")
        
        avg_pop_score = recs_with_pop.withColumn(
            "weighted_pop", 
            F.col("times_recommended") * F.coalesce(F.col("popularity_score"), F.lit(1.0))
        ).agg(F.sum("weighted_pop")).collect()[0][0] / total_recs_given

        print(f"\n[3. POPULARITY BIAS AMPLIFICATION]")
        print(f"  Avg Popularity Score (1-100) of Recommended Items: {avg_pop_score:.2f}")
        if avg_pop_score > 75.0:
            print("  (Model is actively amplifying popularity bias. The rich are getting richer.)")
        else:
            print("  (Model is successfully surfacing middle-tier content.)")

        if self.data_prep.indexed_train:
            train_item_counts = self.data_prep.indexed_train.groupBy("itemIndex").count()
            train_median = train_item_counts.stat.approxQuantile("count", [0.5], 0.01)[0]
            
            bottom_50_items_df = train_item_counts.filter(F.col("count") <= train_median).select("itemIndex")
            bottom_50_recs = rec_item_counts.join(bottom_50_items_df, on="itemIndex", how="inner").count()
            bottom_50_total = bottom_50_items_df.count()
            
            resurrection_rate = (bottom_50_recs / bottom_50_total) * 100 if bottom_50_total > 0 else 0
            
            print(f"\n[4. CATALOG RESURRECTION (The Niche Test)]")
            print(f"  Out of the bottom {bottom_50_total:,} niche items in training...")
            print(f"  The model recommended {bottom_50_recs:,} of them at least once ({resurrection_rate:.1f}% Resurrection Rate).")

        print("\n" + "="*80 + "\n")
        
        exploded_recs.unpersist()
        rec_item_counts.unpersist()
    
    def run_advocate_qa_suite(self, novel_recs_df):
        if novel_recs_df is None or self.data_prep.indexed_train is None:
            print("Error: Required dataframes missing.")
            return

        print("\n" + "="*80)
        print("MODEL QA REPORT CARD: ADVOCATE & DEVIL'S ADVOCATE")
        print("="*80)

        # 1. FORMATTING & VALIDITY CHECK
        total_users = novel_recs_df.count()
        
        validity_check = novel_recs_df.withColumn("rec_count", F.size("predicted_items")) \
            .filter(F.col("rec_count") != F.lit(15)).count()
            
        null_check = novel_recs_df.filter(F.col("predicted_items").isNull()).count()

        print("\n[1. FORMATTING & VALIDITY]")
        print(f"  Total Users Predicted:  {total_users:,}")
        print(f"  Rows with != 15 Recs:   {validity_check} (Target: 0)")
        print(f"  Rows with Null Recs:    {null_check} (Target: 0)")
        if validity_check == 0 and null_check == 0:
            print("  Status: PASS")
        else:
            print("  Status: FAIL (Check array aggregation logic)")

        # 2. THE AMNESIA TEST
        user_history = self.data_prep.indexed_train.groupBy("userIndex").agg(
            F.collect_set("itemIndex").alias("watched_items")
        )
        
        amnesia_df = novel_recs_df.join(user_history, "userIndex", "inner") \
            .withColumn("overlap", F.size(F.array_intersect("predicted_items", "watched_items")))
            
        failed_amnesia = amnesia_df.filter(F.col("overlap") > 0).count()
        
        print("\n[2. THE AMNESIA TEST]")
        print(f"  Users w/ overlapping recs: {failed_amnesia} (Target: 0)")
        if failed_amnesia == 0:
            print("  Status: PASS (Novelty filter is working perfectly)")
        else:
            print("  Status: FAIL (Novelty filter is leaking watched items)")

        # 3. SEMANTIC ALIGNMENT 
        hist_meta = self.data_prep.indexed_train.join(self.data_prep.item_lookup, "itemIndex", "inner") \
            .join(self.data_prep.metadata_df, "item_id", "inner") \
            .select(
                "userIndex", 
                F.explode_outer("Genres").alias("genre"), 
                F.col("original_language").cast("string").alias("lang")
            )
            
        hist_agg = hist_meta.groupBy("userIndex").agg(
            F.collect_set(F.trim("genre")).alias("hist_genres"),
            F.collect_set(F.trim("lang")).alias("hist_langs")
        )

        exploded_recs = novel_recs_df.select("userIndex", F.explode("predicted_items").alias("itemIndex"))
        rec_meta = exploded_recs.join(self.data_prep.item_lookup, "itemIndex", "inner") \
            .join(self.data_prep.metadata_df, "item_id", "inner") \
            .select(
                "userIndex", 
                F.explode_outer("Genres").alias("genre"), 
                F.col("original_language").cast("string").alias("lang")
            )
            
        rec_agg = rec_meta.groupBy("userIndex").agg(
            F.collect_set(F.trim("genre")).alias("rec_genres"),
            F.collect_set(F.trim("lang")).alias("rec_langs")
        )

        alignment_df = rec_agg.join(hist_agg, "userIndex", "inner") \
            .withColumn(
                "genre_overlap_pct", 
                (F.size(F.array_intersect("rec_genres", "hist_genres")) / F.greatest(F.size("rec_genres"), F.lit(1))) * 100.0
            ) \
            .withColumn(
                "lang_overlap_pct", 
                (F.size(F.array_intersect("rec_langs", "hist_langs")) / F.greatest(F.size("rec_langs"), F.lit(1))) * 100.0
            )

        align_stats = alignment_df.select(
            F.mean("genre_overlap_pct").alias("avg_genre_match"),
            F.mean("lang_overlap_pct").alias("avg_lang_match")
        ).collect()[0]

        avg_genre_match = align_stats["avg_genre_match"] or 0.0
        avg_lang_match = align_stats["avg_lang_match"] or 0.0

        print("\n[3. SEMANTIC ALIGNMENT (History vs. Recs)]")
        print(f"  Genre Match Rate:    {avg_genre_match:.1f}% of recommended genres align with user history")
        print(f"  Language Match Rate: {avg_lang_match:.1f}% of recommended languages align with user history")
        
        if avg_genre_match < 30.0:
            print("  Status: FAIL (Model is recommending completely irrelevant genres)")
        elif avg_genre_match > 85.0:
            print("  Status: WARNING (Severe Echo Chamber! Model refuses to show discovery content)")
        else:
            print("  Status: PASS (Healthy balance of personalization and discovery)")

        # 4. WHALE VS. NEWBIE DISCREPANCY
        eval_base = novel_recs_df.join(self.data_prep.ground_data, "userIndex").join(user_history, "userIndex")
        
        eval_base = eval_base.withColumn("history_size", F.size("watched_items")) \
            .withColumn("hits", F.size(F.array_intersect("predicted_items", "actual_items"))) \
            .withColumn("precision", F.col("hits") / F.lit(15.0))
            
        newbie_eval = eval_base.filter(F.col("history_size") < 10).select(F.mean("precision")).collect()[0][0] or 0.0
        whale_eval = eval_base.filter(F.col("history_size") >= 30).select(F.mean("precision")).collect()[0][0] or 0.0
        
        print("\n[4. WHALE VS. NEWBIE GAP]")
        print(f"  Precision@15 for Newbies (<10 items): {newbie_eval:.4f}")
        print(f"  Precision@15 for Whales (>=30 items): {whale_eval:.4f}")
        
        gap = abs(whale_eval - newbie_eval)
        if gap < 0.05:
            print("  Status: PASS (Model serves cold users and power users equally)")
        else:
            print("  Status: FAIL (Model collapses when given small user histories)")

        print("\n" + "="*80 + "\n")

    def analyze_ground_truth_distributions(self):
        """
        Analyzes the actual test data (ground truth) to establish baselines 
        for Genre distribution, Language distribution, and natural Semantic Alignment.
        """
        if self.data_prep.ground_data is None or self.data_prep.indexed_train is None:
            print("Error: Ground truth or train data missing from data_prep.")
            return

        print("\n" + "="*80)
        print("GROUND TRUTH ORACLE: NATURAL CONSUMPTION BASELINES")
        print("="*80)

        # 1. Explode the actual watched items in the test period
        exploded_gt = self.data_prep.ground_data.select(
            "userIndex", 
            F.explode("actual_items").alias("itemIndex")
        ).cache()

        total_test_interactions = exploded_gt.count()

        # 2. Join with metadata to get Genres and Languages
        gt_meta = exploded_gt.join(self.data_prep.item_lookup, "itemIndex", "inner") \
            .join(self.data_prep.metadata_df, "item_id", "inner") \
            .select(
                "userIndex", 
                F.explode_outer("Genres").alias("genre"), 
                F.col("original_language").cast("string").alias("lang")
            ).cache()

        # ---------------------------------------------------------
        # METRIC A: MACRO DISTRIBUTIONS
        # ---------------------------------------------------------
        print(f"\n[1. MACRO DISTRIBUTIONS (Total Test Interactions: {total_test_interactions:,})]")
        
        print("\nTop 10 Genres in Ground Truth:")
        gt_meta.filter(F.col("genre").isNotNull() & (F.col("genre") != "")) \
            .groupBy(F.trim("genre").alias("Genre")).count() \
            .withColumn("Percentage", F.round((F.col("count") / total_test_interactions) * 100, 2)) \
            .orderBy(F.col("count").desc()) \
            .show(10, truncate=False)

        print("\nTop 10 Languages in Ground Truth:")
        gt_meta.filter(F.col("lang").isNotNull() & (F.col("lang") != "")) \
            .groupBy(F.trim("lang").alias("Language")).count() \
            .withColumn("Percentage", F.round((F.col("count") / total_test_interactions) * 100, 2)) \
            .orderBy(F.col("count").desc()) \
            .show(10, truncate=False)

        # ---------------------------------------------------------
        # METRIC B: NATURAL SEMANTIC ALIGNMENT (The Oracle Baseline)
        # ---------------------------------------------------------
        # How much does a user's *actual future* overlap with their *history*?
        
        # 1. Get Historical User Profiles
        hist_meta = self.data_prep.indexed_train.join(self.data_prep.item_lookup, "itemIndex", "inner") \
            .join(self.data_prep.metadata_df, "item_id", "inner") \
            .select(
                "userIndex", 
                F.explode_outer("Genres").alias("genre"), 
                F.col("original_language").cast("string").alias("lang")
            )
            
        hist_agg = hist_meta.groupBy("userIndex").agg(
            F.collect_set(F.trim("genre")).alias("hist_genres"),
            F.collect_set(F.trim("lang")).alias("hist_langs")
        )

        # 2. Get Ground Truth User Profiles
        gt_agg = gt_meta.groupBy("userIndex").agg(
            F.collect_set(F.trim("genre")).alias("gt_genres"),
            F.collect_set(F.trim("lang")).alias("gt_langs")
        )

        # 3. Calculate alignment
        alignment_df = gt_agg.join(hist_agg, "userIndex", "inner") \
            .withColumn(
                "genre_overlap_pct", 
                (F.size(F.array_intersect("gt_genres", "hist_genres")) / F.greatest(F.size("gt_genres"), F.lit(1))) * 100.0
            ) \
            .withColumn(
                "lang_overlap_pct", 
                (F.size(F.array_intersect("gt_langs", "hist_langs")) / F.greatest(F.size("gt_langs"), F.lit(1))) * 100.0
            )

        align_stats = alignment_df.select(
            F.mean("genre_overlap_pct").alias("avg_genre_match"),
            F.mean("lang_overlap_pct").alias("avg_lang_match")
        ).collect()[0]

        print("\n[2. THE ORACLE ALIGNMENT (History vs. Actual Future)]")
        print(f"  Natural Genre Match Rate:    {align_stats['avg_genre_match']:.1f}%")
        print(f"  Natural Language Match Rate: {align_stats['avg_lang_match']:.1f}%")
        print("  -> Use these numbers as the target ceiling for your QA suite's Semantic Alignment test!")

        print("\n" + "="*80 + "\n")
        
        exploded_gt.unpersist()
        gt_meta.unpersist()
    
    def compute_model_comparison_metrics(self, model_a_df, model_b_df, k_novel=15):
        """
        Processes the data to find item overlap and semantic (genre/language) alignment 
        between two models per user. Returns a dictionary of metrics.
        """
        if model_a_df is None or model_b_df is None:
            raise ValueError("Missing DataFrames for comparison.")

        # Rename columns to prevent ambiguity during join
        a_df = model_a_df.select("userIndex", F.col("predicted_items").alias("items_a"))
        b_df = model_b_df.select("userIndex", F.col("predicted_items").alias("items_b"))

        # Inner join to evaluate only users present in both prediction sets
        joined_df = a_df.join(b_df, "userIndex", "inner").cache()
        users_compared = joined_df.count()

        if users_compared == 0:
            joined_df.unpersist()
            raise ValueError("No common users found between the two model prediction sets.")

        # ---------------------------------------------------------
        # 1. DIRECT ITEM OVERLAP
        # ---------------------------------------------------------
        item_overlap = joined_df.withColumn(
            "overlap_count", F.size(F.array_intersect("items_a", "items_b"))
        ).withColumn(
            "overlap_pct", (F.col("overlap_count") / F.lit(k_novel)) * 100.0
        )

        avg_item_overlap = item_overlap.select(F.mean("overlap_pct")).collect()[0][0] or 0.0

        # ---------------------------------------------------------
        # 2. SEMANTIC OVERLAP (Genres & Languages)
        # ---------------------------------------------------------
        def extract_semantics(df, items_col, prefix):
            exploded = df.select("userIndex", F.explode(items_col).alias("itemIndex"))
            
            meta = exploded.join(self.data_prep.item_lookup, "itemIndex", "inner") \
                .join(self.data_prep.metadata_df, "item_id", "inner") \
                .select(
                    "userIndex", 
                    F.explode_outer("Genres").alias("genre"), 
                    F.col("original_language").cast("string").alias("lang")
                )
                
            return meta.groupBy("userIndex").agg(
                F.collect_set(F.trim("genre")).alias(f"{prefix}_genres"),
                F.collect_set(F.trim("lang")).alias(f"{prefix}_langs")
            )

        sem_a = extract_semantics(a_df, "items_a", "a")
        sem_b = extract_semantics(b_df, "items_b", "b")

        sem_joined = sem_a.join(sem_b, "userIndex", "inner")

        # Calculating Jaccard Similarity (Intersection / Union) for sets
        sem_overlap = sem_joined.withColumn(
            "genre_intersect", F.size(F.array_intersect("a_genres", "b_genres"))
        ).withColumn(
            "genre_union", F.size(F.array_union("a_genres", "b_genres"))
        ).withColumn(
            "genre_overlap_pct", (F.col("genre_intersect") / F.greatest(F.col("genre_union"), F.lit(1))) * 100.0
        ).withColumn(
            "lang_intersect", F.size(F.array_intersect("a_langs", "b_langs"))
        ).withColumn(
            "lang_union", F.size(F.array_union("a_langs", "b_langs"))
        ).withColumn(
            "lang_overlap_pct", (F.col("lang_intersect") / F.greatest(F.col("lang_union"), F.lit(1))) * 100.0
        )

        sem_stats = sem_overlap.select(
            F.mean("genre_overlap_pct").alias("avg_genre_overlap"),
            F.mean("lang_overlap_pct").alias("avg_lang_overlap")
        ).collect()[0]

        joined_df.unpersist()

        return {
            "users_compared": users_compared,
            "avg_item_overlap": avg_item_overlap,
            "avg_genre_overlap": sem_stats["avg_genre_overlap"] or 0.0,
            "avg_lang_overlap": sem_stats["avg_lang_overlap"] or 0.0
        }
    
    def print_model_comparison_report(self, comparison_metrics, name_a="ALS", name_b="Apriori"):
        """
        Takes the pre-computed comparison metrics dictionary and prints a formatted report.
        """
        if not comparison_metrics:
            print("Error: No metrics provided to print.")
            return

        print("\n" + "="*80)
        print(f"MODEL COMPARISON: {name_a} vs {name_b}")
        print("="*80)

        # ---------------------------------------------------------
        # REPORTING
        # ---------------------------------------------------------
        print(f"\n[1. EXACT ITEM OVERLAP]")
        print(f"  Users Evaluated (Intersection): {comparison_metrics['users_compared']:,}")
        print(f"  Direct Item Overlap: {comparison_metrics['avg_item_overlap']:.1f}%")
        
        if comparison_metrics['avg_item_overlap'] > 70.0:
            print("  (Status: High Overlap. Models are acting practically identical.)")
        else:
            print("  (Status: Distinct. Models are successfully surfacing different items.)")

        print(f"\n[2. SEMANTIC JACCARD SIMILARITY]")
        print(f"  Genre Set Overlap:    {comparison_metrics['avg_genre_overlap']:.1f}%")
        print(f"  Language Set Overlap: {comparison_metrics['avg_lang_overlap']:.1f}%")
        
        print("\n" + "="*80 + "\n")

    