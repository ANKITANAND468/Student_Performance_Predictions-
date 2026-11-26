# Student Performance Prediction

Predicting students' **final exam scores** from study habits, attendance, family background and school factors, using the Kaggle *Student Performance Factors* dataset. The notebook covers the full workflow: EDA, preprocessing, feature engineering, model comparison, hyperparameter tuning, SHAP explainability and model export.

## Dataset

- **Source:** [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) (`lainguyn123/student-performance-factors`), downloaded automatically with `kagglehub`
- **Size:** 6,607 rows, 20 raw columns
- **Target:** `Exam_Score` (regression)
- **Feature types:**
  - Numeric: `Hours_Studied`, `Attendance`, `Sleep_Hours`, `Previous_Scores`, `Tutoring_Sessions`, `Physical_Activity`
  - Ordinal (Low / Medium / High): `Parental_Involvement`, `Access_to_Resources`, `Motivation_Level`, `Family_Income`, `Teacher_Quality`
  - Categorical: `School_Type`, `Peer_Influence`, `Gender`, `Internet_Access`, `Extracurricular_Activities`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`
- **Missing values:** `Teacher_Quality` (78), `Parental_Education_Level` (90), `Distance_from_Home` (67)

## Project workflow

1. **Data loading:** download the dataset via `kagglehub` and load the CSV.
2. **EDA:**
   - Scatter and regression plots of Exam Score against Hours Studied, Attendance, Sleep Hours, Previous Scores and Tutoring Sessions.
   - Correlation heatmap and histograms of the numeric features.
   - Boxplots (outliers) and count plots (category balance).
   - Exam Score distributions split by each categorical feature.
3. **Preprocessing:**
   - Ordinal encoding of Low/Medium/High columns (0/1/2).
   - One-hot encoding (`drop_first=True`) for the other categorical columns.
   - Median imputation for numeric columns.
4. **Feature engineering:**
   - `Study_Efficiency` = Hours Studied / Sleep Hours
   - `Attendance_Study_Ratio` = Attendance / Hours Studied
   - `Effort_Score` = 0.4 × Hours Studied + 0.4 × Attendance + 0.2 × Tutoring Sessions
   - `StandardScaler` on non-binary numeric features (final shape: 6,607 × 26).
5. **Modelling:** 80/20 train/test split (`random_state=42`: 5,285 train, 1,322 test). Seven regressors compared on test RMSE/MAE/R² and 5-fold CV R².
6. **Tuning:** `RandomizedSearchCV` (20 iterations, 5-fold) on XGBoost over `n_estimators`, `max_depth`, `learning_rate` and `subsample`.
7. **Interpretability:** XGBoost feature importances and SHAP summary plots.
8. **Diagnostics and export:** residual plot, actual vs predicted plot, model saved with `joblib`.

## Results

Baseline comparison on the held-out test set (sorted by RMSE):

| Model | RMSE | MAE | R² | CV R² (mean ± std) |
|---|---|---|---|---|
| Ridge Regression | 1.810 | 0.456 | 0.768 | 0.712 ± 0.035 |
| Linear Regression | 1.810 | 0.456 | 0.768 | 0.712 ± 0.035 |
| Lasso Regression | 1.895 | 0.715 | 0.746 | 0.685 ± 0.031 |
| Gradient Boosting | 1.916 | 0.664 | 0.740 | 0.678 ± 0.035 |
| LightGBM | 1.978 | 0.811 | 0.723 | 0.676 ± 0.033 |
| XGBoost | 2.119 | 0.960 | 0.682 | 0.638 ± 0.040 |
| Random Forest | 2.155 | 1.029 | 0.671 | 0.626 ± 0.037 |

**Saved model** (`final_student_performance_model.pkl`): `XGBRegressor` with `n_estimators=100`, `max_depth=3`, `learning_rate=0.1`, `subsample=1.0`, `random_state=42`, trained on 25 features.

> **TODO:** add the tuned XGBoost test-set RMSE / MAE / R² here. The final evaluation cell has no saved output in the notebook; re-run it and paste the numbers.

## Repository contents

```
├── tatta.ipynb                           # Full analysis and modelling notebook
├── final_student_performance_model.pkl   # Saved XGBoost regressor (joblib)
└── README.md
```

## Setup and usage

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm shap kagglehub joblib
jupyter notebook tatta.ipynb
```

`kagglehub` may ask for Kaggle authentication on first download.

### Load the saved model

```python
import joblib

model = joblib.load("final_student_performance_model.pkl")
print(model.feature_names_in_)       # the 25 expected input columns
# preds = model.predict(X_new)       # X_new must be preprocessed exactly like the training data
```

Note: inputs must follow the same encoding and scaling as in the notebook. The scaler is not saved with the model (see below).

## Known limitations and next steps

- **Scaler fitted before the train/test split.** This is mild data leakage. Wrap preprocessing and model in a scikit-learn `Pipeline` and fit it on the training set only.
- **Scaler and encoders are not saved.** The `.pkl` contains only the model, so new data cannot be preprocessed reproducibly. Saving the full pipeline would fix this.
- **Categorical imputation did not take effect.** The notebook reports 235 remaining nulls after the imputation step (the 78 + 90 + 67 missing values in `Teacher_Quality`, `Parental_Education_Level` and `Distance_from_Home`). They are later filled with training medians or end up as all-zero dummy columns, so imputation should use the mode explicitly.
- **Tuned model was not the best baseline.** Ridge/Linear Regression beat every tree model in the baseline comparison, but XGBoost was chosen for tuning and export. Compare the tuned XGBoost against Ridge before calling it final.
- **Engineered ratios** (`Study_Efficiency`, `Attendance_Study_Ratio`) can be unstable when the denominator is small, and the weights in `Effort_Score` are hand-picked rather than learned.
- **Ideas:** add the tuned model to the comparison table, report confidence intervals, and wrap the model in a small Streamlit or Flask app.

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, LightGBM, SHAP, joblib, kagglehub
