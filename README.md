# ⚡ ElectricityTheftDetectionByML

**Course:** CIS-315 – Introduction to Artificial Intelligence (Final Project)
**Domain:** Smart Grid / Energy Analytics / Anomaly Detection
**Group Members:** _Name 1 (Roll No.)_, _Name 2 (Roll No.)_

---

## 1. Summary

### Problem
Electricity theft (meter tampering, bypassing, illegal hooking) causes large non-technical losses for utility companies. Inspecting every consumer by hand is slow and expensive.

### Proposed AI Solution
A supervised Machine Learning system that analyses a consumer's **daily electricity consumption history** and predicts whether the consumer is **Normal (0)** or a **Suspected Thief (1)**. Only about 10.7% of consumers are thieves, so the pipeline is built for an **imbalanced dataset**: class weighting, SMOTE, threshold tuning, and evaluation focused on F1.

### Expected Outcome
A web application where a user uploads or selects a consumer's consumption record and receives:
- Prediction label (Normal / Theft Suspected)
- Theft probability (%) and risk level
- A Matplotlib plot of the consumer's consumption pattern

---

## 2. Technologies Used

| Category            | Tool / Library                         | Purpose                                         |
|---------------------|----------------------------------------|-------------------------------------------------|
| Language            | Python 3.10+                           | Backend and ML                                  |
| Data Handling       | Pandas, NumPy                          | Loading, cleaning, feature engineering          |
| Statistics          | SciPy                                  | Skewness, kurtosis                              |
| Machine Learning    | Scikit-learn                           | Scaling, splitting, models, metrics             |
| Gradient Boosting   | LightGBM / XGBoost                     | Main high-performance classifier                |
| Imbalance Handling  | imbalanced-learn (imblearn)            | SMOTE, SMOTE-Tomek, imblearn Pipeline           |
| Visualization       | Matplotlib, Seaborn                    | Confusion matrix, ROC/PR curves, usage plots    |
| Model Persistence   | Joblib                                 | Saving/loading trained model & preprocessor     |
| Web Interface       | Streamlit                              | Interactive web-based GUI                       |
| Version Control     | Git + GitHub                           | Public repository                               |

---

## 3. Dataset Description

| Property           | Value                                                                  |
|--------------------|------------------------------------------------------------------------|
| Name               | SGCC (State Grid Corporation of China) Electricity Theft Dataset       |
| File               | `sgcc_data.csv`                                                        |
| Records (rows)     | **33,841 consumers**                                                   |
| Columns            | **1,036** → `CONS_NO`, `FLAG`, and **1,034 daily consumption** columns |
| Time Span          | 1 Jan 2014 – 31 Oct 2016 (daily kWh readings)                          |
| Target (`FLAG`)    | `0` = Normal, `1` = Theft                                              |
| Class Distribution | Normal: **30,226 (89.3%)**, Theft: **3,615 (10.7%)** → about 8.4 : 1   |
| Missing Values     | **About 9.01 million cells (~25.7%)** of consumption values are missing |

### Columns
- `CONS_NO`: Consumer ID (used only for lookup/display, **never** as a feature)
- `FLAG`: Target label
- `2014/1/1 … 2016/10/31`: Daily electricity consumption (kWh)

> ⚠️ The date columns in the raw CSV are **not in chronological order** (e.g. `2014/1/1`, `2014/1/10`, `2014/1/11`, …). Parse them as dates and sort them before any time-series processing.

### Sample Row (abbreviated)
| CONS_NO | FLAG | 2014/1/1 | 2014/1/2 | 2014/1/3 | … | 2016/10/31 |
|---------|------|----------|----------|----------|---|------------|
| _(fill from dataset)_ | 1 | NaN | … | … | … | … |

### Train / Test Split
- **80% training / 20% testing**, **stratified** on `FLAG` so both sets keep the 89:11 ratio.
- The training set gets a further **stratified validation split** (or inner CV) for threshold tuning.
- Evaluation is repeated over **5 runs** (5-fold Stratified CV or 5 random seeds).

---

## 4. Complete Pipeline

```
Raw CSV
  │
  ▼
[1] Data Loading ──► [2] Cleaning & Date Sorting ──► [3] Missing Value Imputation
  │
  ▼
[4] Outlier Capping ──► [5] Feature Engineering ──► [6] Stratified Train/Test Split
  │
  ▼
[7] Scaling (fit on train only) ──► [8] Imbalance Handling (train only)
  │
  ▼
[9] Model Training ──► [10] Threshold Tuning ──► [11] Evaluation (5 runs, mean ± std)
  │
  ▼
[12] Save Model (joblib) ──► [13] Streamlit Web App (Input → Prediction → Plot)
```

### Step 1: Data Loading
- Load `sgcc_data.csv` with Pandas.
- Separate: `ids = CONS_NO`, `y = FLAG`, `X = 1,034 daily columns`.
- Remove duplicate consumers (by `CONS_NO`) if any.

### Step 2: Cleaning & Date Sorting
- Convert column names to `datetime` and **sort columns chronologically**.
- Convert all consumption values to numeric (`errors='coerce'`).
- Either drop rows that are almost empty (e.g. > 90% missing), **or** keep them and record their missing ratio as a feature. Pick one and document it in the report.

### Step 3: Missing Value Imputation
- Record each consumer's **missing-value ratio before imputation**. It makes a useful feature, because tampered meters often have gaps.
- Apply **row-wise linear interpolation** across time to fill interior gaps.
- Fill remaining leading/trailing `NaN`s with `0` (or the nearest valid value).
- **Why not fill everything with 0?** Zero-filling creates fake "zero usage" days that look like theft and confuse the model.

### Step 4: Outlier Handling
- For each consumer, cap extreme spikes with the sigma rule:
  `value > mean + 2·std  →  value = mean + 2·std`
- This stops faulty sensor spikes from dominating scaling and learning.

### Step 5: Feature Engineering
Combine two feature groups:

**(a) Raw / aggregated time-series features**
- Option 1: All 1,034 daily values (after cleaning).
- Option 2 (recommended, faster and less noisy): **weekly (148) or monthly (~34) aggregates**, i.e. mean consumption per week or month.

**(b) Statistical / behavioural features per consumer**
| Feature | Why it helps |
|---------|--------------|
| mean, median, std, min, max | Overall consumption level & variability |
| skewness, kurtosis, IQR | Shape of consumption distribution |
| zero-day count / ratio | Thieves often show many zero-usage days |
| missing-value ratio (pre-imputation) | Tampered meters drop readings |
| mean of first year vs last year | Detects a sudden permanent drop in usage |
| recent 90-day mean ÷ overall mean | Detects the drop after tampering starts |
| mean & max of absolute day-to-day difference | Sudden jumps/drops |
| coefficient of variation (std / mean) | Irregular behaviour |

### Step 6: Stratified Train/Test Split
- `train_test_split(..., test_size=0.2, stratify=y, random_state=seed)`
- ⚠️ **Fit everything after this point (scaler, SMOTE, threshold) on the training data only** to avoid data leakage.

### Step 7: Feature Scaling
- `StandardScaler` (or `MinMaxScaler`): **fit on train, transform test**.
- Required for MLP, KNN and Logistic Regression; optional for tree models.

### Step 8: Handling Class Imbalance (Training Data Only)
Compare these approaches and keep the one with the best **F1 on validation**:

| Method | How | Notes |
|--------|-----|-------|
| **Class weights** | `class_weight='balanced'` (RF, LR, SVM) or `scale_pos_weight ≈ 8.36` (XGBoost/LightGBM) | Simple, no synthetic data, usually strong |
| **SMOTE** | `SMOTE(sampling_strategy=0.5)` | Partial oversampling; a full 1:1 ratio often adds noise and hurts precision |
| **SMOTE-Tomek** | `SMOTETomek()` | Oversamples, then removes noisy borderline samples |
| **Random Undersampling** | `RandomUnderSampler()` | Fast, but throws data away; use as a baseline only |

- Use `imblearn.pipeline.Pipeline` so resampling runs **only inside training folds**, never on test data.

### Step 9: Model Training
The rubric needs at least one model; we compare several:

| Model | Role |
|-------|------|
| Logistic Regression | Simple, interpretable baseline |
| Random Forest | Robust ensemble, handles non-linearity |
| **LightGBM / XGBoost** | **Main model**: best performance on tabular, imbalanced data |
| MLP (Multi-Layer Perceptron) | Neural network model (listed in the rubric) |
| KNN (with PCA) | Optional distance-based comparison |

- Tune hyperparameters with `RandomizedSearchCV` / `GridSearchCV` using `StratifiedKFold` and **`scoring='f1'`** (not accuracy).
- Typical LightGBM search space: `n_estimators`, `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `scale_pos_weight`.

### Step 10: Decision Threshold Tuning
- The default 0.5 threshold is rarely the best choice for imbalanced data.
- Run `predict_proba` on the **validation set**, sweep thresholds from 0.05 to 0.95, and pick the threshold `t*` with the **highest F1**.
- Apply `t*` to the test set and save it alongside the model.

### Step 11: Evaluation (Rubric: ≥ 5 runs, mean ± std)
- Run the full pipeline **5 times** (5-fold Stratified CV or 5 seeds).
- Report these metrics for each run and as **mean ± standard deviation**:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC and PR-AUC (extra, and very informative for imbalanced data)

| Metric    | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean ± Std |
|-----------|-------|-------|-------|-------|-------|------------|
| Accuracy  |       |       |       |       |       |            |
| Precision |       |       |       |       |       |            |
| Recall    |       |       |       |       |       |            |
| F1-score  |       |       |       |       |       |            |
| ROC-AUC   |       |       |       |       |       |            |

> ⚠️ Accuracy alone is misleading here. Predicting "Normal" for everyone already scores **89.3% accuracy** with an F1 of **0**. F1, Recall and PR-AUC are the metrics that matter.

**Matplotlib charts for the report and app**
1. Class distribution bar chart (shows the imbalance)
2. Confusion matrix heatmap
3. ROC curve & Precision-Recall curve
4. Bar/box plot of the 5-run metrics (mean ± std error bars)
5. Model comparison bar chart (F1 of each model)
6. Feature importance (top 15 features from LightGBM/RF)
7. Consumption line plot: Normal vs Theft consumer example

### Step 12: Model Saving
- Save the fitted preprocessor, scaler, model and tuned threshold to `models/` with `joblib`.

### Step 13: Web Application (Streamlit)
**Input options**
1. Upload a CSV with one or more consumers' daily readings (same format as the dataset), **or**
2. Select a consumer ID from a sample test file.

**Processing**
- The same preprocessing and feature engineering used in training, loaded from the saved objects.

**Output**
- Prediction: ✅ Normal / 🚨 Theft Suspected
- Theft probability (%) and risk level (Low / Medium / High)
- Matplotlib plot of the consumer's consumption against the average normal consumer
- (Optional) Model performance page with confusion matrix and metrics

---

## 5. Tips for a Good F1 and Accuracy

1. **Never resample before splitting.** Apply SMOTE only to training folds.
2. **Tune on F1, not accuracy,** in GridSearch/RandomizedSearch.
3. **Tune the decision threshold.** This often adds 5–15% F1.
4. **Prefer class weights or partial SMOTE (0.3–0.5)** over full 1:1 oversampling.
5. **Add statistical and behavioural features.** They carry more signal than raw daily values.
6. **Interpolate missing values** instead of filling them with 0.
7. **Cap outliers** before scaling.
8. **Use gradient boosting (LightGBM/XGBoost).** It is consistently the strongest on this dataset.
9. **Use Stratified K-Fold** so every fold keeps the same theft ratio.
10. **Try ensembles,** e.g. soft voting over LightGBM + RF + MLP.

---

## 6. System Architecture

```mermaid
flowchart LR
    A["User Input (CSV upload / Consumer ID)"] --> B["Preprocessing (date sort, interpolation, outlier capping)"]
    B --> C["Feature Engineering (stats + aggregates)"]
    C --> D["Scaler (saved)"]
    D --> E["Trained Model (LightGBM + tuned threshold)"]
    E --> F["Output (label, probability, risk level)"]
    F --> G["Streamlit GUI + Matplotlib Plots"]
```

---

## 7. Project Structure (OOP)

```
ElectricityTheftDetectionByML/
├── data/
│   ├── sgcc_data.csv              # raw dataset (tracked with Git LFS or linked externally)
│   └── sample_input.csv           # small sample for the demo
├── models/
│   ├── model.joblib               # trained model
│   ├── scaler.joblib              # fitted scaler
│   └── threshold.json             # tuned decision threshold
├── src/
│   ├── data_loader.py             # class DataLoader
│   ├── preprocessor.py            # class DataPreprocessor (sort, impute, outliers)
│   ├── feature_engineer.py        # class FeatureEngineer
│   ├── model_trainer.py           # class TheftDetectorModel (train, tune, threshold, save/load)
│   ├── evaluator.py               # class Evaluator (5-run metrics, mean ± std)
│   └── visualizer.py              # class Visualizer (all Matplotlib plots)
├── notebooks/
│   └── EDA.ipynb                  # exploration & experiments
├── app.py                         # Streamlit web app
├── train.py                       # runs the full training pipeline
├── evaluate.py                    # runs the 5-run evaluation & saves charts
├── requirements.txt
└── README.md
```

### Classes Overview
| Class | Responsibility |
|-------|----------------|
| `DataLoader` | Load CSV, split IDs / features / target |
| `DataPreprocessor` | Sort dates, interpolate missing values, cap outliers |
| `FeatureEngineer` | Build statistical, behavioural and aggregated features |
| `TheftDetectorModel` | Imbalance handling, training, hyperparameter tuning, threshold tuning, save/load, predict |
| `Evaluator` | Compute Accuracy/Precision/Recall/F1/AUC over 5 runs, mean ± std |
| `Visualizer` | Confusion matrix, ROC/PR curves, metric charts, consumption plots |

---

## 8. Requirements

### `requirements.txt`
```
pandas>=2.0
numpy>=1.24
scipy>=1.10
scikit-learn>=1.3
imbalanced-learn>=0.11
lightgbm>=4.0
xgboost>=2.0
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
streamlit>=1.30
```

### System Requirements
- Python **3.10 or newer**
- About 4 GB RAM (the dataset is ~140 MB on disk and larger in memory)
- OS: Windows / Linux / macOS

---

## 9. Setup & Run Instructions

```bash
# 1. Clone the repository
git clone https://github.com/<username>/ElectricityTheftDetectionByML.git
cd ElectricityTheftDetectionByML

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place the dataset
#    Put sgcc_data.csv inside the data/ folder

# 5. Train the model
python train.py

# 6. Run the 5-run evaluation and generate charts
python evaluate.py

# 7. Launch the web app
streamlit run app.py
```

---

## 10. Results & Evaluation

### Implemented LightGBM Pipeline (`data_preprocessing_code.ipynb`)
The current repository implements the end-to-end leakage-free pipeline in `data_preprocessing_code.ipynb`:
- **Data & Splits:** `sgcc_data.csv` (33,841 consumers, 1,034 chronologically sorted daily readings) split into **Train (21,657 / 64%)**, **Validation (5,415 / 16%)**, and **Test (6,769 / 20%)** using stratified splits (`random_state=42`).
- **Preprocessing:** Row-wise linear interpolation (`axis=1, limit_area="inside"`) + per-consumer `ffill`/`bfill` edge fill, `SimpleImputer(strategy="median")` fit **only** on training as a fallback for 100%-missing consumers, and per-consumer outlier capping (`mean + 2 * std`).
- **Feature Engineering (210 features):** Pre-imputation missingness (`missing_ratio`, `longest_nan_streak`, `all_nan_flag`), zero-day behavior (`zero_count`, `zero_ratio`, `longest_zero_streak`), log-scale stats (`log1p_mean`, `log1p_median`, `log1p_std`, `log1p_max`, `log1p_iqr`), distribution shape (`cv`, `skewness`, `kurtosis`), temporal drop/volatility ratios, and scale-normalized day-of-week, monthly, and weekly averages.
- **Validation Tuning & Imbalance Handling:** Tuned `scale_pos_weight` and `num_leaves` on validation only (early stopping on `average_precision`), selecting `scale_pos_weight=2.0`, `num_leaves=31`, `min_child_samples=30` (best iteration `903`, validation PR-AUC `0.5177`).
- **Threshold Optimization (Validation Only):** Sweeping `[0.10, 0.90]` yielded an optimal threshold of **`0.25`** (Validation F1 = `0.4946`).

#### Untouched Test Set Results (`n = 6,769`, Threshold = `0.25`)
| Metric | Previous Raw Baseline | Updated Engineered Pipeline |
|---|---|---|
| **Accuracy** | `0.8876` | `0.8861` |
| **Precision** | `0.4718` | `0.4701` |
| **Recall** | `0.4398` | `0.5228` |
| **F1-score** | `0.4553` | `0.4951` |
| **ROC-AUC** | `0.8199` | `0.8348` |
| **PR-AUC (Average Precision)** | `0.4567` | `0.4969` |

- **Confusion Matrix (Updated Pipeline):** `TN = 5,620`, `FP = 426`, `FN = 345`, `TP = 378`.
- **Note on Future Extensions:** The planned 5-run CV, multi-model comparison/ensembling, 2D-CNN, and Streamlit `src/`/`app.py` modules described in Sections 4 and 7 are not yet implemented in code.

---

## 11. Screenshots
_(Add at least 3 annotated screenshots: input screen, processing, result/output.)_

---

## 12. GitHub Repository
`https://github.com/<username>/ElectricityTheftDetectionByML`

---

## 13. References
- SGCC Electricity Theft Detection Dataset, State Grid Corporation of China
- Zheng, Z. et al., "Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to Secure Smart Grids", IEEE Transactions on Industrial Informatics, 2018.
- Scikit-learn, imbalanced-learn and LightGBM documentation.
