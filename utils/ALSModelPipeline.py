# PySpark ML Recommendation imports
from pyspark.ml.recommendation import ALS, ALSModel

# Standard SQL Functions
from pyspark.sql import functions as F
from pyspark.sql.window import Window

class ALSModelPipeline:
    """
    Handles training, saving, loading, and inference strictly for the ALS model.
    """
    
    def __init__(self, spark, config, data_prep=None):
        self.spark = spark
        self.config = config
        self.data_prep = data_prep 
        
        # State variables
        self.als_model = None
        self.als_raw_recs = None   
        self.als_novel = None   

    def _generate_novel_recommendations(self, raw_recs_df, k_novel, apply_popularity_penalty=True):
        print(f"Filtering raw recs, applying Popularity Penalty, and Genre Re-ranking to top {k_novel}...")
        
        # Authoritative watched set: straight from indexed_train.
        # (BUG #2: deriving it through the metadata_df inner join dropped
        # items lacking catalog metadata, so those users' watched items
        # leaked back into "novel" recommendations.)
        watched_items_df = self.data_prep.indexed_train.groupBy("userIndex").agg(
            F.collect_set("itemIndex").alias("watched_items")
        )

        hist_df = self.data_prep.indexed_train.join(self.data_prep.item_lookup, "itemIndex", "inner") \
            .join(self.data_prep.metadata_df, "item_id", "inner")

        hist_genres = hist_df.select(
            "userIndex",
            F.explode_outer("Genres").alias("genre")
        ).groupBy("userIndex").agg(
            F.collect_set(F.trim("genre")).alias("hist_genres")
        )

        # Left side MUST be the complete watch set: left-joining from the
        # metadata-filtered side would drop metadata-less users entirely.
        user_profiles = watched_items_df.join(hist_genres, "userIndex", "left") \
            .withColumn("hist_genres", F.coalesce(F.col("hist_genres"), F.array().cast("array<string>")))

        exploded_recs = raw_recs_df.select(
            "userIndex", 
            F.explode("recommendations").alias("rec")
        ).select(
            "userIndex", 
            F.col("rec.itemIndex").alias("itemIndex"),
            F.col("rec.rating").alias("als_rating")
        )

        novel_exploded = exploded_recs.join(user_profiles, "userIndex", "left") \
            .filter(~F.expr("array_contains(coalesce(watched_items, array()), itemIndex)"))

        if apply_popularity_penalty and self.data_prep.item_popularity is not None:
            popularity_idx = self.data_prep.item_popularity.join(
                self.data_prep.item_lookup, on="item_id", how="inner"
            ).select("itemIndex", "user_count")

            penalized_recs = novel_exploded.join(popularity_idx, on="itemIndex", how="left") \
                .fillna({"user_count": 1.0}) \
                .withColumn("base_score", F.col("als_rating") / F.log10(F.col("user_count") + 10.0))
        else:
            penalized_recs = novel_exploded.withColumn("base_score", F.col("als_rating"))

        print("Applying Semantic Genre Boost...")
        item_genres_df = self.data_prep.item_lookup.join(self.data_prep.metadata_df, "item_id", "inner") \
            .select("itemIndex", "Genres")
            
        reranked_recs = penalized_recs.join(item_genres_df, "itemIndex", "left") \
            .withColumn("item_genres", F.coalesce(F.col("Genres"), F.array())) \
            .withColumn(
                "genre_overlap_count", 
                F.size(F.array_intersect(F.col("item_genres"), F.col("hist_genres")))
            ) \
            .withColumn(
                "final_score", 
                F.col("base_score") * (1.0 + (0.15 * F.col("genre_overlap_count")))
            )

        window_spec = Window.partitionBy("userIndex").orderBy(F.col("final_score").desc())
        
        top_k_exploded = reranked_recs.withColumn("rank", F.row_number().over(window_spec)) \
            .filter(F.col("rank") <= k_novel)

        novel_recs_df = top_k_exploded.groupBy("userIndex").agg(
            F.collect_list("itemIndex").alias("predicted_items"),
            F.collect_list(F.round("final_score", 4)).alias("genre_scores")
        )
        
        return novel_recs_df

    def train_ALS(self, als_params):
        train_data = self.data_prep.indexed_train
        k_novel = als_params.get('k_novel', 15)
        k_raw_recs = als_params.get('k_raw_recs', 50) 
        
        print("Training ALS Model...")
        als = ALS(
            userCol="userIndex", 
            itemCol="itemIndex", 
            ratingCol="confidence", 
            implicitPrefs=als_params.get("implicitPrefs", True), 
            maxIter=als_params["maxIter"], 
            coldStartStrategy=als_params["coldStartStrategy"],
            rank=als_params["rank"], 
            alpha=als_params["alpha"],
            regParam=als_params["regParam"], 
        )

        self.als_model = als.fit(train_data)

        print(f"Generating {k_raw_recs} raw recommendations for all users...")
        self.als_raw_recs = self.als_model.recommendForAllUsers(k_raw_recs)

        print(f"Generating {k_novel} novel recommendations for all users...")
        self.als_novel = self._generate_novel_recommendations(self.als_raw_recs, k_novel).cache()
        
        return self.als_raw_recs, self.als_novel

    def save_model_checkpoint(self, checkpoint_folder="als_checkpoint"):
        base_path = f"{self.config['temp_path']}/{checkpoint_folder}"
        print(f"Saving ALL ALS artifacts to {base_path}...")
        
        if self.als_model:
            self.als_model.write().overwrite().save(f"{base_path}/als_model")
        if self.als_raw_recs:
            self.als_raw_recs.write.mode("overwrite").parquet(f"{base_path}/als_raw_recs")
        if self.als_novel:
            self.als_novel.write.mode("overwrite").parquet(f"{base_path}/als_novel")
            
        print("Model checkpoint successfully saved!")

    def load_model_checkpoint(self, checkpoint_folder="als_checkpoint"):
        base_path = f"{self.config['temp_path']}/{checkpoint_folder}"
        print(f"Loading ALS artifacts from: {base_path}...")
        
        try:
            self.als_model = ALSModel.load(f"{base_path}/als_model")
            self.als_raw_recs = self.spark.read.parquet(f"{base_path}/als_raw_recs").cache()
            self.als_novel = self.spark.read.parquet(f"{base_path}/als_novel").cache()
            print("Model checkpoint loaded successfully! Ready for inference.")
        except Exception as e:
            print(f"Critical Error loading model checkpoint: {e}")
            raise RuntimeError(f"Failed to load from {base_path}. Ensure you trained and saved the model first.")

    def get_recommendations_userId(self, userId, show_popularity=True):
        if self.als_novel is None:
            raise ValueError("ALS novel predictions not available. Train or load checkpoint first.")
        
        if self.data_prep.combined_train_df is not None and self.data_prep.metadata_df is not None:
            hist = self.data_prep.combined_train_df.filter(F.col("userId") == userId) \
                .join(self.data_prep.metadata_df, on="item_id", how="left") \
                .select("title", "item_id", "Genres", "original_language")
                
            print(f"\nWatch/Click History for userId {userId}:")
            if hist.count() > 0:
                print("Watch History Count: ", hist.count())
                hist.show(truncate=False)
            else:
                print("  - [No title metadata found for history]")
        else:
            print("\n[Warning: combined_train_df or metadata_df missing. Cannot fetch history.]")
        
        user_index_row = self.data_prep.user_lookup.filter(F.col("userId") == userId).select("userIndex").collect()
        
        if not user_index_row:
            print(f"User ID {userId} not found in user lookup.")
            return []
            
        target_index = user_index_row[0]["userIndex"]
        
        recs = self.als_novel.filter(F.col("userIndex") == target_index)\
            .select("predicted_items", "genre_scores").collect()
            
        item_popularity = self.data_prep.item_popularity.select("item_id", "popularity_score")

        if recs:
            items = recs[0]["predicted_items"]
            scores = recs[0]["genre_scores"]
            
            recs_data = list(zip(items, scores))
            recs_df = self.spark.createDataFrame(recs_data, schema=["itemIndex", "genre_scores"])
            
            print(f"\nTop Novel Recommendations for userId {userId}:")
            
            reco_df = recs_df.join(self.data_prep.item_lookup, on="itemIndex", how="left") \
                .join(self.data_prep.metadata_df, on="item_id", how="left") \
                .join(item_popularity, on="item_id", how="left") \
                .select("title", "Genres", "original_language", "popularity_score", "item_id", "genre_scores") \
                .orderBy(F.col("genre_scores").desc()) 
                
            reco_df.show(truncate=False) 
            return reco_df
        else:
            print(f"No recommendations generated for user index: {target_index}")
            return []

    def get_recommendations_random_user(self, min_content_threshold=1):
        if self.data_prep is None or self.data_prep.combined_train_df is None:
            raise ValueError("Data preparation object or combined_train_df is missing.")

        train_data = self.data_prep.combined_train_df

        valid_users_df = train_data.groupBy("userId") \
            .agg(F.count("item_id").alias("distinct_content_count")) \
            .filter(F.col("distinct_content_count") >= min_content_threshold)

        random_row = valid_users_df.orderBy(F.rand()).first()

        if random_row is None:
            print(f"No users found matching the threshold of {min_content_threshold}.")
            return []

        random_userId = random_row["userId"]
        
        print(f"\n" + "="*50)
        print(f"Randomly Selected User: {random_userId}")
        print(f"User's Historical Item Count: {random_row['distinct_content_count']}")
        print("="*50)

        return self.get_recommendations_userId(random_userId)
    
    def show_all_recos_userId(self, userId):
        if self.als_raw_recs is None:
            raise ValueError("ALS raw recommendations not available. Train or load checkpoint first.")
        
        user_index_row = self.data_prep.user_lookup.filter(F.col("userId") == userId).select("userIndex").collect()
        
        if not user_index_row:
            print(f"User ID {userId} not found in user lookup.")
            return []
            
        target_index = user_index_row[0]["userIndex"]
        
        recs = self.als_raw_recs.filter(F.col("userIndex") == target_index)
        if recs:
            recs.show(truncate=False)
        else:
            print(f"No raw recommendations generated for user index: {target_index}")