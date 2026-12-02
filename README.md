# Task 3: E-Commerce — Customer Churn Prediction

**Tech Stack:** Python, Pandas, Scikit-Learn (`RandomForestClassifier`, `LogisticRegression`), `XGBoost`

## Objective
Predict which of **5,630** e-commerce users (churn rate **22.4%**) are likely to uninstall the app or cancel their subscription using tenure, order history, complaint logs, cashback, and engagement metrics.

## Implementation Process
1. **Preprocessing:** Imputed missing `Tenure` and `DaySinceLastOrder` values inside a `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) fit strictly on training data.
2. **Class Weighting:** Configured `class_weight='balanced'` for Random Forest/Logistic Regression and `scale_pos_weight` for XGBoost.
3. **Validation:** Evaluated with 5-fold Stratified Cross-Validation and held-out 20% test set.

## Results
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | 5-Fold CV AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy Baseline | 0.7762 | 0.0 | 0.0 | 0.0 | 0.5 | 0.2238 | 0.5 |
| Logistic Regression | 0.762 | 0.4801 | 0.7659 | 0.5902 | 0.8508 | 0.6712 | 0.8407 |
| Random Forest | 0.8215 | 0.597 | 0.623 | 0.6097 | 0.8498 | 0.6463 | 0.8347 |
| XGBoost | 0.8055 | 0.5552 | 0.6587 | 0.6025 | 0.8387 | 0.6515 | 0.821 |

## Screenshots
![Churn EDA](./screenshots/01_churn_eda.png)
![Model Comparison](./screenshots/02_model_comparison.png)
![XGBoost Feature Importance](./screenshots/03_xgboost_feature_importance.png)
