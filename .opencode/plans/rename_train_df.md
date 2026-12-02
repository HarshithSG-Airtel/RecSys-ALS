# Rename `self.train_df` → `self.playtime_train_df` (and test_df)

## Scope

Rename two instance variables across the codebase to make it clear these are **playtime** data, not generic training data:
- `self.train_df` → `self.playtime_train_df`
- `self.test_df` → `self.playtime_test_df`

## Files that must be changed (active codebase)

### 1. `utils/dataPipeline.py` (6 locations)

| Line | Current code | New code |
|------|-------------|----------|
| 55 | `self.train_df = None` | `self.playtime_train_df = None` |
| 56 | `self.test_df = None` | `self.playtime_test_df = None` |
| 174 | `self.train_df = playtime_train` | `self.playtime_train_df = playtime_train` |
| 175 | `self.test_df = playtime_test` | `self.playtime_test_df = playtime_test` |
| ~392 | `dfs_to_save` dict | Add `"playtime_train_df": self.playtime_train_df,` |
| ~438 | `load_data_checkpoint()` | Add try/except load for `playtime_train_df` (and `playtime_test_df`) |

**Note:** Local variable `train_df` in `_read_and_filter_data()` (lines 111, 116, 124, 128) is a function-local variable — NOT affected by this rename. Only `self.train_df` / `self.test_df` are being changed.

### 2. `popularity.ipynb` (2 locations)

| Line | Current code | New code |
|------|-------------|----------|
| 1428 | `data_prep.train_df.groupBy(...)` | `data_prep.playtime_train_df.groupBy(...)` |
| 1587 | `data_prep.train_df.filter(...)` | `data_prep.playtime_train_df.filter(...)` |

## Files that should be changed for consistency (Old_Codes/)

These are old scripts and not actively used. Still rename them so the codebase is consistent if someone references them:

- `Old_Codes/als_hypTun_6m.py` — Lines 61, 62, 91 (init + assignment)
- `Old_Codes/hyperPara_MLFlow.ipynb` — Lines 89, 90, 118, 119, 141, 143, 144, 1129, 1130, 1158, 1159, 1181, 1183, 1184
- `Old_Codes/AprioriReco_tb.ipynb` — Lines 111, 112, 151, 152, 172, 179, 181, 182, 778, 779, 834, 839, 860, 872, 888, 891
- `Old_Codes/ALS_testbench.ipynb` — Lines 82, 83, 111, 112, 134, 136, 137
- `Old_Codes/click_watch_history.ipynb` — Lines 106, 107

## Checklist for correctness

Before declaring done, verify:

1. **No broken references** — grep for any remaining `self.train_df` or `self.test_df` outside Old_Codes
2. **Checkpoint compat** — The `save_data_checkpoint` now persists `playtime_train_df` and `playtime_test_df` as new parquet files. The old checkpoint won't have these — the `try/except` in `load_data_checkpoint` handles this gracefully (sets to `None`).
3. **`compare_models.ipynb` analysis cell** — After the rename, the analysis cell should reference `fresh_data_prep.playtime_train_df` (not `playtime_train_df` from my previous plan). **Update the previously inserted cell.**
4. **`popularity.ipynb`** — Both references updated to `playtime_train_df`
5. **Class `__init__`** — Both new attributes initialized to `None`

## Execution order

1. Rename in `utils/dataPipeline.py` (init + assignment + checkpoint save/load)
2. Rename in `popularity.ipynb`
3. Update the analysis cell in `compare_models.ipynb` (it currently references `playtime_train_df` which is wrong after the rename — should be `playtime_train_df` from `fresh_data_prep`)
4. Rename in Old_Codes/ for consistency
5. Re-run trainAndLoad.ipynb to regenerate checkpoint with new attribute name
6. Run the analysis cell in compare_models.ipynb