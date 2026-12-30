# Bank Marketing — Predicting Term Deposit Subscriptions

Predicting which bank customers will subscribe to a term deposit after a phone
marketing campaign, so the bank can call the right people first.

## Business Problem

Phone campaigns are expensive, and only **11.7%** of contacted customers say "yes".
Calling everyone wastes time and money. A model that ranks customers by their
probability of subscribing lets the marketing team focus on the most promising ones.

## Data

- **Source:** [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro et al., 2014)
- **Size:** 45,211 customers, 16 features + target `y` (yes/no)
- **Imbalance:** 88.3% "no" / 11.7% "yes" — a model that always says "no" is 88% accurate but useless,
  so accuracy is **not** used for evaluation.

## Approach

1. **Leakage-safe split** — stratified 80/20 train/test split *before* any preprocessing.
2. **Removed `duration`** — call duration is only known *after* the call, so it leaks the answer.
3. **One preprocessing pipeline, different settings per model family** (`src/data_prep.py`):
   | Model family | Scaling | Outlier clipping | Missing values | Encoding |
   |---|---|---|---|---|
   | Linear / KNN / NB / LDA | RobustScaler | IQR (3×) | MICE + mode | One-hot |
   | Decision Tree / RF / Extra Trees | – | – | sentinel value | One-hot |
   | AdaBoost | – | IQR (3×) | sentinel value | One-hot |
   | XGBoost / LightGBM | – | – | handled internally | One-hot |
   | CatBoost | – | – | handled internally | native categorical |

   All imputers, scalers and encoders are **fit on the training set only**.
4. **Imbalance handling** — class weights, `scale_pos_weight` (XGBoost), SMOTE and undersampling were compared.
5. **Threshold tuning without leakage** — the F1-optimal threshold is chosen with
   **out-of-fold predictions on the training set**, then applied once to the test set.
6. **Hyperparameter tuning** — GridSearchCV and Bayesian search (`BayesSearchCV`), scored by PR-AUC,
   with a penalty for a large train–test gap.

## Results (test set, 9,043 customers)

| Model | Threshold | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| **CatBoost** | 0.20 | **0.504** | **0.808** | 0.461 |
| LightGBM | 0.21 | 0.495 | 0.805 | **0.464** |
| XGBoost | 0.22 | 0.480 | 0.789 | 0.444 |
| Random Forest | 0.23 | 0.445 | 0.786 | 0.426 |
| Logistic Regression | 0.18 | 0.396 | 0.756 | 0.374 |



![Model comparison](reports/figures/model_comparison.png)

![ROC and PR curves](reports/figures/roc_pr_top3.png)


**Champion:** CatBoost — best F1 and ROC-AUC.
**Challenger:** LightGBM — best PR-AUC, almost the same performance.

## Key Insights

- **Gradient boosting wins.** CatBoost, LightGBM and XGBoost are the top 3, with very small differences.
- **The threshold matters as much as the model.** Moving from the default 0.5 to ~0.20 improved F1 by
  **+0.09 on average**, because positives are rare.
- **Overfitting is visible and fixable.** The default Random Forest reached PR-AUC 1.00 on train but
  0.42 on test; tuning reduced the gap to about 0.04.
- **SMOTE must stay inside cross-validation.** Applying it before CV made the CV score look much better
  (0.78) than the real test score (0.36).

![Top 15 features](reports/figures/feature_importance.png)


## Business Recommendation

Use the CatBoost model and call customers with a predicted probability of **20% or higher** first.

## How to Run

```bash
git clone https://github.com/maryampesaran/bank-marketing-classification.git
cd bank-marketing-classification
pip install -r requirements.txt
jupyter notebook notebooks/modeling.ipynb
```

## Project Structure

```
├── data/            bank-full.csv
├── notebooks/       modeling.ipynb   (training, tuning, evaluation)
├── src/             data_prep.py     (preprocessing pipeline)
└── reports/         results and figures
```

## Next Steps

- Move SMOTE into an `imblearn` Pipeline so CV scores are honest
- Calibrate probabilities (`CalibratedClassifierCV`)
- Explain predictions with SHAP
- Build a Power BI dashboard of the results

## Acknowledgements

The preprocessing pipeline started from a template provided in the DSPP course;
I extended it (cleaning applied to the training reference data, safer outlier handling,
leakage-free threshold selection) and built the modeling and evaluation on top of it.

---
**Author:** Maryam Pesaran · [GitHub](https://github.com/maryampesaran)