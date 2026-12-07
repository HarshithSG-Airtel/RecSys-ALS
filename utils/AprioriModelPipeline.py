from pyspark.sql import functions as F
from pyspark.sql.window import Window

class AprioriModelPipeline:
    """
    Handles loading pre-computed Apriori item-item similarities, 
    mapping them to user histories, and generating top-K predictions.
    """
    
    def __init__(self, spark, config, data_prep):
        self.spark = spark
        self.config = config
        self.data_prep = data_prep 
        
        # State variables
        self.apriori_raw_recs = None
        self.apriori_novel_recs = None

    def generate_recommendations(self, k_novel=15, k_raw=50):
        print("Loading, truncating, and mapping Apriori Matrix...")
        
        # Reduced from 2000 to avoid excessive task overhead on shuffles
        self.spark.conf.set("spark.sql.shuffle.partitions", "200")
        
        if self.data_prep.indexed_train is None or self.data_prep.item_lookup is None:
            raise ValueError("DataPreparation object must have indexed_train and item_lookup ready.")

        # 1. Read pre-computed Apriori results for the configured day
        #    (each day= partition is a full snapshot of active items,
        #     recomputed daily — 99.7% item overlap vs previous day)

        
        # BUG #6 fix (2026-12-02, user-approved): read ONLY the pinned
        # partition instead of the whole directory. The upstream job
        # changed its schema on 2026-11-09 (score FLOAT→DOUBLE + ln/cp/
        # genres/type side fields; one day used field name `reco`), and
        # Spark 3.5 cannot merge the FLOAT-score and DOUBLE-score schema
        # families across the 757 partitions — a directory-level read dies
        # with CANNOT_MERGE_INCOMPATIBLE_DATA_TYPE. One partition = one
        # schema. Test: tests/test_apriori_schema_drift.py
        apriori_df = self.spark.read.parquet(
            f"{self.config['apriori_results_path']}day={self.config['apriori_results_day']}")
        if apriori_df.count() == 0:
            raise ValueError(
                f"No Apriori results found for day={self.config['apriori_results_day']} "
                f"under {self.config['apriori_results_path']}"
            )
        
        # 2. Slice to Top 20 first to prevent data explosion, then explode
        exploded_sim = apriori_df.withColumn(
            "top_sim_items", 
            F.expr("slice(similar_items, 1, 20)") 
        ).select(
            F.col("item_id"),
            F.explode("top_sim_items").alias("sim_item")
        ).select(
            F.col("item_id").alias("source_item_id"),
            F.col("sim_item.item_id").alias("rec_item_id"),
            F.col("sim_item.score").alias("raw_score")
        )

        # 3. Map string IDs to integer itemIndexes (broadcast to avoid shuffle on 2.5M users)
        item_lookup = F.broadcast(self.data_prep.item_lookup.cache())
        
        indexed_sim = exploded_sim.join(item_lookup, exploded_sim.source_item_id == item_lookup.item_id, "inner") \
            .select(F.col("itemIndex").alias("source_itemIndex"), "rec_item_id", "raw_score") \
            .join(item_lookup, F.col("rec_item_id") == item_lookup.item_id, "inner") \
            .select("source_itemIndex", F.col("itemIndex").alias("rec_itemIndex"), "raw_score")

        # 4. Broadcast the similarity matrix to kill the first shuffle
        indexed_sim = F.broadcast(indexed_sim)

        print("Cross-referencing with User Watch History...")
        user_hist = self.data_prep.indexed_train.select("userIndex", F.col("itemIndex").alias("source_itemIndex"))
        
        # 5. Join history with similarity matrix and sum the scores
        user_scores = user_hist.join(indexed_sim, on="source_itemIndex", how="inner") \
            .groupBy("userIndex", "rec_itemIndex") \
            .agg(F.sum("raw_score").alias("total_score"))

        # 🔥 OPTIMIZATION 2: Build an array of watched items per user (1 row per user)
        watched_arrays = self.data_prep.indexed_train.groupBy("userIndex").agg(
            F.collect_set("itemIndex").alias("watched_items")
        )

        print(f"Ranking candidates in-memory to generate Top {k_novel} novel and Top {k_raw} raw...")
        
        # 6. Pack candidates into a struct and collect them into a single array per user
        packed_candidates = user_scores.withColumn(
            "sort_struct",
            F.struct(
                (F.col("total_score") * -1).alias("neg_score"), 
                F.col("rec_itemIndex"), 
                F.col("total_score")
            )
        )

        user_candidates = packed_candidates.groupBy("userIndex").agg(
            F.array_sort(F.collect_list("sort_struct")).alias("sorted_candidates")
        )

        # 🔥 OPTIMIZATION 3: In-Memory Array Filtering
        # We join the two arrays and filter out watched items natively inside the row.
        # This completely destroys the need for a billion-row left_anti network shuffle.
        filtered_users = user_candidates.join(watched_arrays, on="userIndex", how="inner") \
            .withColumn(
                "novel_candidates",
                F.expr("filter(sorted_candidates, x -> not array_contains(watched_items, x.rec_itemIndex))")
            )

        # 7. Format Novel Recs: Slice top K from the filtered array
        self.apriori_novel_recs = filtered_users.withColumn(
            "predicted_items",
            F.expr(f"transform(slice(novel_candidates, 1, {k_novel}), x -> x.rec_itemIndex)")
        ).select("userIndex", "predicted_items").cache()

        # 8. Format Raw Recs: Slice top K from the filtered array, format as struct
        self.apriori_raw_recs = filtered_users.withColumn(
            "recommendations",
            F.expr(f"transform(slice(novel_candidates, 1, {k_raw}), x -> struct(x.rec_itemIndex as itemIndex, x.total_score as rating))")
        ).select("userIndex", "recommendations").cache()
        
        print("Apriori recommendations generated successfully!")
        
        return self.apriori_raw_recs, self.apriori_novel_recs
    
    def get_recommendations_userId(self, user_id, k=15):
        """
        Fetches and prints human-readable recommendations with aggregated scores 
        for a specific string userId.
        """
        if self.apriori_raw_recs is None:
            print("Error: Recommendations have not been generated yet. Run generate_recommendations() first.")
            return

        # 1. Load user lookup to map string userId to int userIndex
        user_lookup = self.spark.read.parquet(f"{self.config['temp_path']}/user_lookup")
        user_row = user_lookup.filter(F.col("userId") == user_id).select("userIndex").collect()
        
        if not user_row:
            print(f"User '{user_id}' not found in the training user lookup.")
            return
            
        target_user_index = user_row[0]["userIndex"]

        # 2. Filter raw recommendations for this specific user
        user_recs_df = self.apriori_raw_recs.filter(F.col("userIndex") == target_user_index)
        
        if user_recs_df.count() == 0:
            print(f"No recommendations found for user '{user_id}'.")
            return

        # 3. Explode the recommendations array of structs (captures itemIndex and score)
        exploded_recs = user_recs_df.select(F.explode("recommendations").alias("rec")) \
            .select(F.col("rec.itemIndex").alias("itemIndex"), F.col("rec.rating").alias("apriori_score"))
        
        # 4. Join with item lookup and metadata to get human-readable details
        item_lookup = self.data_prep.item_lookup
        metadata_df = self.data_prep.metadata_df
        
        verbose_recs = exploded_recs.join(item_lookup, "itemIndex", "inner") \
            .join(metadata_df, "item_id", "inner") \
            .select(
                "item_id", 
                "title", 
                F.round("apriori_score", 4).alias("score"), 
                "Genres", 
                "original_language"
            ) \
            .orderBy(F.col("score").desc())
            
        # 5. Output the debugging table
        print("\n" + "="*90)
        print(f"TOP {k} APRIORI RECOMMENDATIONS FOR USER: {user_id} (internal index: {target_user_index})")
        print("="*90)
        verbose_recs.show(k, truncate=False)
        print("="*90 + "\n")
    
    def save_model_checkpoint(self, checkpoint_folder="apriori_checkpoint"):
        """
        Saves the generated 50 raw recommendations and 15 novel recommendations to disk.
        """
        base_path = f"{self.config['temp_path']}/{checkpoint_folder}"
        print(f"Saving Apriori predictions to {base_path}...")
        
        if self.apriori_raw_recs:
            self.apriori_raw_recs.write.mode("overwrite").parquet(f"{base_path}/apriori_raw_recs")
        if self.apriori_novel_recs:
            self.apriori_novel_recs.write.mode("overwrite").parquet(f"{base_path}/apriori_novel_recs")
            
        print("Apriori checkpoint successfully saved!")

    def load_model_checkpoint(self, checkpoint_folder="apriori_checkpoint"):
        """
        Loads the pre-computed Apriori recommendations directly from storage.
        """
        base_path = f"{self.config['temp_path']}/{checkpoint_folder}"
        print(f"Loading Apriori predictions from: {base_path}...")
        
        try:
            self.apriori_raw_recs = self.spark.read.parquet(f"{base_path}/apriori_raw_recs").cache()
            self.apriori_novel_recs = self.spark.read.parquet(f"{base_path}/apriori_novel_recs").cache()
            print("Apriori checkpoint loaded successfully! Ready for inference.")
        except Exception as e:
            print(f"Critical Error loading Apriori checkpoint: {e}")
            raise RuntimeError(f"Failed to load from {base_path}. Ensure you generated and saved the predictions first.")