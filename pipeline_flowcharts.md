# RecSys-ALS Pipeline Flowcharts

> **Use case:** When adding new functionality, look at the relevant flowchart to find:
> - Which class owns the data you need
> - Where to insert a new transformation (data shape before/after)
> - Which `data_prep` attribute to read from or write to
> - What entry point method to call

---

## 0. High-Level Views (start here)

Simplified, stage-level pictures — one box per stage, no DataFrame plumbing.
For the detailed per-step versions, read on below.

![End-to-End System](./flowcharts/system_highlevel.svg)

| Pipeline | High-level diagram | Detailed diagram |
|---|---|---|
| Data preparation | ![Data Prep (high-level)](./flowcharts/data_preparation_highlevel.svg) | §1 below |
| ALS | ![ALS (high-level)](./flowcharts/als_model_highlevel.svg) | §2 below |
| Apriori | ![Apriori (high-level)](./flowcharts/apriori_model_highlevel.svg) | §3 below |

---

## 1. Data Preparation Pipeline (`DataPreparation`)

This is the **central hub** -- every other class depends on `DataPreparation`. Raw data flows in from GCS, gets transformed through 3 stages, and exits as indexed matrices ready for modeling.

![Data Preparation Pipeline](./flowcharts/data_preparation.svg)

### Data Attributes Dictionary

| Attribute | Produced By | Consumed By | Schema |
|-----------|------------|-------------|--------|
| `playtime_train_df` | `prepare_features_and_metadata` | `print_individual_data_diagnostics` | `userId, item_id, total_play_time_sec [, decay_factor]` |
| `playtime_test_df` | `prepare_features_and_metadata` | `print_individual_data_diagnostics` | `userId, item_id, total_play_time_sec [, decay_factor]` |
| `labeled_stats` | `prepare_features_and_metadata` | `AprioriModelPipeline`, `print_individual_data_diagnostics` | `userId, item_id, confidence [, recent_decay_factor]` |
| `click_train` | `prepare_features_and_metadata` | `print_individual_data_diagnostics`, `user_overlap_analysis` | `userId, item_id, quality_click_flag [, decay_factor]` |
| `click_test` | `prepare_features_and_metadata` | (none currently) | `userId, item_id, quality_click_flag [, decay_factor]` |
| `combined_train_df` | `prepare_features_and_metadata` | `build_indices_and_ground_truth`, `add_custom_user_data` | `userId, item_id, confidence [, recent_decay_factor]` |
| `combined_test_df` | `prepare_features_and_metadata` | `build_indices_and_ground_truth` | `userId, item_id` |
| `metadata_df` | `prepare_features_and_metadata` | ALS, Apriori, Evaluator (joins) | `item_id, title, original_language, Genres` |
| `item_popularity` | `build_indices_and_ground_truth` | ALS (popularity penalty), Evaluator (popularity bias) | `item_id, user_count, popularity_score, popularity_penalty` |
| `user_lookup` | `build_indices_and_ground_truth` | ALS, Apriori (join on userIndex) | `userId, userIndex` |
| `item_lookup` | `build_indices_and_ground_truth` | ALS, Apriori (join on itemIndex) | `item_id, itemIndex` |
| `indexed_train` | `build_indices_and_ground_truth` | ALS (training input), Evaluator (ground truth filter) | `userIndex, itemIndex, confidence` |
| `indexed_test` | `build_indices_and_ground_truth` | Evaluator (ground truth join) | `userIndex, itemIndex` |
| `ground_data` | `build_indices_and_ground_truth` | Evaluator (precision/recall/MAP) | `userIndex, actual_items[]` |

---

## 2. ALS Pipeline (`ALSModelPipeline`)

This pipeline takes `indexed_train` from `DataPreparation`, trains an ALS model, and produces two recommendation streams: raw (unfiltered) and novel (filtered + penalized + reranked).

![ALS Pipeline](./flowcharts/als_model.svg)

### Key Data Shapes

| DataFrame | Columns | Source |
|-----------|---------|--------|
| `als_raw_recs` | `userIndex`, `recommendations[]` | `als_model.recommendForAllUsers()` |
| `als_novel` | `userIndex`, `predicted_items[]`, `genre_scores[]` | Filtered + penalized + reranked |

### Transformation Pipeline (novel recs)

```
als_rating (from ALS model)
    |
    +--> Filter out watched items (novelty)
    |
    +--> Apply popularity penalty: rating / log10(user_count + 10)
    |
    +--> Apply genre boost: score * (1 + 0.15 * genre_overlap_with_history)
    |
    +--> Top-K per user
    |
    v
predicted_items[] + genre_scores[]
```

---

## 3. Apriori Pipeline (`AprioriModelPipeline`)

This pipeline loads a pre-computed item-item similarity matrix and generates recommendations by cross-referencing each user's watch history with similar items.

![Apriori Pipeline](./flowcharts/apriori_model.svg)

### Key Data Shapes

| DataFrame | Columns | Source |
|-----------|---------|--------|
| `apriori_raw_recs` | `userIndex`, `recommendations[]` | Top-K raw (with scores) |
| `apriori_novel_recs` | `userIndex`, `predicted_items[]` | Top-K filtered (no watched items) |

### Bottleneck Summary

| Step | Lines | Why Slow |
|------|-------|----------|
| Main join (user_hist x indexed_sim) | 56-61 | ~100M rows x ~1M similarity pairs -> ~2B+ intermediate rows |
| groupBy with array_sort | 68-82 | Full shuffle of all candidates per user |
| Join with watched_arrays | 84-91 | Another groupBy + join over 2.5M users |

---

## 4. Recommendation Evaluator (`RecommendationEvaluator`)

This is the model-agnostic evaluation suite. It consumes recommendation DataFrames from any model and benchmarks them using `data_prep`'s ground truth.

![Recommendation Evaluator](./flowcharts/recommendation_evaluator.svg)

### Evaluator Method Quick Reference

| Method | Input | Output | What It Measures |
|--------|-------|--------|-----------------|
| `evaluate_model()` | `raw_recs_df`, `novel_recs_df`, `k_novel` | `dict` | Coverage, Precision@k, Recall, MAP |
| `print_omega_model_diagnostics()` | `novel_recs_df` | print | Catalog coverage, recommendation skew, popularity bias, resurrection rate |
| `run_advocate_qa_suite()` | `novel_recs_df` | print | Validity, amnesia, semantic alignment, whale/newbie gap |
| `analyze_ground_truth_distributions()` | (reads data_prep) | print | Top genres/languages, natural alignment baseline |
| `compute_model_comparison_metrics()` | `model_a_df`, `model_b_df`, `k_novel` | `dict` | Item overlap %, genre Jaccard, language Jaccard |
| `print_model_comparison_report()` | `comparison_metrics` | print | Formatted head-to-head comparison |

---

## 5. Full System Architecture

How all pieces connect together:

![System Architecture](./flowcharts/system_architecture.svg)

---

## Adding New Functionality -- Decision Guide

| I want to... | Go to |
|--------------|-------|
| Add a new data source (e.g. search history) | `DataPreparation.prepare_features_and_metadata()` -- add a new `_read_and_filter_data()` call and union |
| Modify how confidence scores are computed | `DataPreparation._assign_confidence_scores()` |
| Change the user/item filtering threshold | `DataPreparation.build_indices_and_ground_truth()` -- `distinct_user_content_threshold` |
| Add a new ranking signal (e.g. recency, diversity) | `ALSModelPipeline._generate_novel_recommendations()` -- insert between popularity penalty and genre boost |
| Change popularity penalty formula | `ALSModelPipeline._generate_novel_recommendations()` line 57: `base_score` calculation |
| Add a new recommendation algorithm | Create a new class in `utils/`, depend on `data_prep`, follow `AprioriModelPipeline` pattern |
| Add a new evaluation metric | `RecommendationEvaluator.evaluate_model()` -- add to the `Model_Metrics` dict |
| Add a new diagnostic check | `RecommendationEvaluator.print_omega_model_diagnostics()` or `run_advocate_qa_suite()` |
| Compare two models head-to-head | `RecommendationEvaluator.compute_model_comparison_metrics()` |
| Inject custom user data | `DataPreparation.add_custom_user_data()` |
| Save/load any pipeline state | Use the `*_checkpoint` methods on each class |