# Big Mart Sales Prediction

End-to-end pipeline to predict **Item_Outlet_Sales** for the Analytics Vidhya *Big Mart Sales Prediction* challenge (2013 data).  
This repo includes EDA, feature engineering, imputation, model training with 5-fold CV, and test-time inference to produce `submission.csv`.

---

## 1) Overview

- **Goal:** Predict `Item_Outlet_Sales` for every `(Item_Identifier, Outlet_Identifier)` in the test set.
- **Approach:** EDA → group-aware imputations → compact, high-signal features → **CatBoostRegressor** with **5-fold CV + early stopping** → submit predictions.
- **Why CatBoost?** Native categorical handling (including high-cardinality features like `Item_Identifier`), robust to skew/outliers, fast to train.

---

## 2) Environment

Recommended Python 3.9+

```bash
# create a virtual env (optional)
python -m venv .venv
source .venv/bin/activate   # (Windows) .venv\Scripts\activate

# install core libraries
pip install -U pandas numpy scikit-learn catboost lightgbm matplotlib
```

> GPU is **not required**. CatBoost runs fine on CPU for this dataset.

---

## 3) Data

- **Train:** `train_v9rqX0R.csv`
- **Test:** `test_AbJTz2l.csv`

The notebooks expect the CSVs in the working directory. Column names should match the standard AV BigMart schema.

---

## 4) Notebooks

- **Exploratory Data Analysis.ipynb** — EDA and data-quality checks (target skew, MRP multi-modality, visibility distribution, missingness by groups).
- **Featurization_ModelTraining_Prediction.ipynb** — Feature engineering, CatBoost 5-fold CV training, test-time inference, and `submission.csv` creation.
- (Optional) **End_to_End_pipeline.ipynb** — consolidated run-through.

You can run notebooks top-to-bottom to reproduce results.

---

## 5) Imputation Strategy

All imputations are **fit on the training data only** and **applied** to test (transform, don’t refit). Missingness flags are retained.

1. **Item_Weight** (systematic missingness by store type/size; weight ~constant per item):
   - `item mean` → `Item_Type median` → `global median`  
   - Add flag: `Weight_was_missing`

2. **Item_Visibility** (many zeros which are implausible):
   - `0 → NaN`, then `item mean` → `global mean`  
   - Add flag: `Visibility_was_zero`

3. **Outlet_Size** (≈28% missing; varies by store type):
   - `mode within Outlet_Type` → `global mode`  
   - Add flag: `OutletSize_was_missing`

---

## 6) Feature Engineering

- **Outlet_Age** = `2013 - Outlet_Establishment_Year`  
- **Item_Type_Combined** from item code prefix: `FD/DR/NC → Food/Drinks/Non-Consumable`
- **Item_Fat_Content** normalized (`lf→low fat`, `reg→regular`; `NC` items → `not consumable`)
- **Item_Visibility_imputed** (from above)
- **Item_Visibility_MeanRatio** = `Item_Visibility_imputed / mean_visibility(item)`
- **Item_Weight_imputed** (from above)
- **Price_per_Weight** = `Item_MRP / Item_Weight_imputed` (safe divide)
- **Outlet_Size_imputed** (categorical) and **Outlet_Size_ordinal** (numeric; optional for non-CatBoost models)
- **Flags:** `Weight_was_missing`, `OutletSize_was_missing`, `Visibility_was_zero`
- Keep **`Outlet_Identifier`** and (for CatBoost best score) **`Item_Identifier`** as categoricals

A small helper (class) was used to perform these consistently across train and test.

---

## 7) Training & Validation (CatBoost)

**5-fold CV with early stopping** and a final model trained at the best iteration.

```python
import pandas as pd, numpy as np
from catboost import Pool, cv, CatBoostRegressor
from sklearn.metrics import mean_squared_error

# X, y are the engineered training features/target
cat_cols = [c for c in X.columns if X[c].dtype.name in ("object","category")]
cat_idx  = [X.columns.get_loc(c) for c in cat_cols]
train_pool = Pool(X, y, cat_features=cat_idx)

params = dict(
    loss_function="RMSE", eval_metric="RMSE",
    depth=8, learning_rate=0.05, l2_leaf_reg=3.0,
    iterations=5000, random_seed=42
)

cv_res = cv(params=params, pool=train_pool, fold_count=5, shuffle=True,
            partition_random_seed=42, early_stopping_rounds=200, verbose=False)
best_iter = int(cv_res['test-RMSE-mean'].idxmin()) + 1

final = CatBoostRegressor(**{**params, "iterations": best_iter}, verbose=200)
final.fit(train_pool)
```

> Optional: try a **log1p target** variant or a tiny random search over `depth`, `learning_rate`, `l2_leaf_reg`, `bagging_temperature`, `random_strength`.

---

## 8) Inference & Submission

```python
# Transform test with the SAME FE (transform only)
df_test = fe.transform(test_raw)

# Build features (keep Item_Identifier for CatBoost); align column order
X_test, _, _ = build_training_set(df_test, keep_outlet_identifier=True,
                                  drop_item_identifier=False, include_flags=True, include_size_ordinal=True)
X_test = X_test[X.columns]

# Predict
test_pool = Pool(X_test, cat_features=cat_idx)
pred = final.predict(test_pool).clip(0)  # non-negative

# Submission
sub = test_raw[['Item_Identifier','Outlet_Identifier']].copy()
sub['Item_Outlet_Sales'] = pred
sub.to_csv('submission.csv', index=False)
```

Upload `submission.csv` on the Analytics Vidhya **Submit** tab.

---

## 9) Tips & Notes

- Multicollinearity is **not a concern** for CatBoost; keep both raw and ratio visibility features.
- Do **not** refit imputers/FE on test. Always **transform** using objects fit on train.
- Always ensure **categorical indices** passed to CatBoost and that **train/test columns align** exactly.

---

## 10) Acknowledgements

- Dataset and problem definition from **Analytics Vidhya — Big Mart Sales Prediction**.
- This project uses open-source libraries: pandas, numpy, scikit-learn, catboost, lightgbm, matplotlib.
