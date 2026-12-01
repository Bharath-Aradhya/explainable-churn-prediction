# Explainable Customer Churn Prediction

Predicts which telecom customers are likely to cancel, explains *why*, and turns the
predictions into a cost-optimised retention decision.

**Covers:** complex tabular data · leakage-safe preprocessing · class imbalance ·
model comparison with cross-validation and a paired statistical test · ROC-AUC / PR-AUC /
F1 / calibration · business-cost threshold · SHAP + glass-box EBM · MLflow · FastAPI · pytest + GitHub Actions CI.

## Data
IBM Telco Customer Churn (7,043 customers, 19 features, ~26% churn).
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from
[Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) or
[IBM's GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data),
and save it as `data/telco_churn.csv`.

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train --data data/telco_churn.csv     # ~2-5 min
pytest -q                                           # tests
mlflow ui                                           # optional: browse runs at http://127.0.0.1:5000
uvicorn src.api:app --reload                        # optional: API at http://127.0.0.1:8000/docs
```
Results: `reports/metrics.json`, `reports/confusion_matrix.png`,
`reports/calibration_curve.png`, `reports/shap_summary.png`.

## Method
1. **Cleaning**: `TotalCharges` text → numeric (blanks for tenure-0 customers become NaN);
   `customerID` dropped (an identifier invites memorisation).
2. **Leakage prevention**: an 80/20 stratified split is made first. Imputation, scaling,
   one-hot encoding and SMOTE all live *inside* the sklearn/imblearn pipeline, so they are
   fitted only on training folds.
3. **Imbalance**: class weights (`class_weight="balanced"`, XGBoost `scale_pos_weight`)
   and a SMOTE variant for comparison.
4. **Model comparison**: logistic regression, random forest, XGBoost and LR+SMOTE with stratified
   5-fold CV, plus a paired t-test on per-fold ROC-AUC against the best model.
5. **Quality assessment on the held-out test set**: ROC-AUC, PR-AUC, Brier score, F1,
   confusion matrix, calibration curve.
6. **Business threshold**: chooses the cut-off that minimises
   `500 € × missed churners + 50 € × unnecessary offers` (assumptions in `src/train.py`).
7. **Explainability**: SHAP beeswarm (global + per-customer) and a glass-box Explainable
   Boosting Machine as an interpretable benchmark.

## Results

Dataset: IBM Telco Customer Churn — 7,043 customers, 19 raw features, 26.5% churn.

### Model comparison (stratified 5-fold cross-validation)

| Model | ROC-AUC (mean ± std) | PR-AUC | F1 |
|---|---|---|---|
| **Logistic regression (selected)** | **0.846 ± 0.012** | 0.660 | 0.628 |
| Random forest | 0.846 ± 0.009 | 0.655 | 0.632 |
| XGBoost | 0.841 ± 0.009 | 0.658 | 0.628 |
| Logistic regression + SMOTE | 0.845 ± 0.013 | 0.658 | 0.631 |

Paired t-tests against logistic regression showed no significant differences
(random forest p = 0.98, XGBoost p = 0.12, LR + SMOTE p = 0.18), so the simpler,
interpretable logistic regression was selected.

### Held-out test set

| Metric | Value |
|---|---|
| ROC-AUC | 0.841 |
| PR-AUC | 0.633 |
| Brier score | 0.169 |
| F1 at threshold 0.5 | 0.614 |

### Business-cost threshold

The decision threshold was tuned on expected business cost rather than accuracy,
because missing a churner costs far more than an unnecessary retention offer.

| | Value |
|---|---|
| Business threshold | 0.18 |
| Recall (churners caught) | **97.3%** |
| Precision | 38.2% |
| Expected cost with model | 34,450 |
| Expected cost without model | 187,000 |
| **Cost saving vs. no model** | **81.6%** |

The lower precision is a deliberate trade-off: flagging some customers who would have
stayed is much cheaper than losing customers who leave.

### Explainability

Top drivers by mean |SHAP|: tenure, monthly charges, total charges, fibre-optic
internet, month-to-month contract, DSL internet, two-year contract.
A glass-box Explainable Boosting Machine reached a test ROC-AUC of 0.846,
confirming the drivers with an independently interpretable model.

### Plots

![SHAP summary](reports/shap_summary.png)
![Calibration curve](reports/calibration_curve.png)
