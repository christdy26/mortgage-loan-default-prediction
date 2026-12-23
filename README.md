# Mortgage Loan Default Risk Prediction

End-to-end machine learning project predicting mortgage loan default (`Status = 1`) across **148,670** residential mortgage applications. The pipeline moves from raw data cleaning and exploratory analysis to a four-model benchmark, followed by a strictly leak-free XGBoost refinement covering 5-fold stratified cross-validation, bank-aligned threshold tuning, demographic fairness testing, and probability calibration.

---

## Business Problem

In mortgage underwriting, errors are asymmetric:
- **False Negatives (Missed Defaults):** Approving a borrower who defaults creates major principal and foreclosure losses for the lender.
- **False Positives (Overlooked Borrowers):** Flagging a creditworthy applicant costs interest revenue and can turn away qualified homebuyers.

Our goal is to build a transparent, well-calibrated, and fair-lending compliant risk model that maximizes default detection while keeping manual underwriting review rates manageable.

---

## Repository Structure

Files are numbered in workflow order so each stage of the project can be reviewed sequentially:

```text
├── 00_Loan_Default_Final_Report.pdf        # Final Capstone Report (export from Google Docs)
├── 01_Data_Preprocessing.ipynb             # Milestone 1: Raw data audit, cleaning & encoding
├── 02_Exploratory_Data_Analysis.ipynb      # Milestone 2: Distributions, correlations & leakage discovery
├── 03_Initial_Model_Comparison.ipynb       # Milestone 3: 4-model benchmark (LR, RF, MLP, XGBoost)
├── 04_Final_XGBoost_Refinement.ipynb       # Milestone 4: Leak-free 60/20/20 split, CV tuning, thresholds, fairness & calibration
├── images/                                 # Evaluation & diagnostic plots
├── requirements.txt                        # Python dependencies
└── README.md
```

---

## Leak-Free Modeling Pipeline

To prevent any information from the validation or test sets from leaking into preprocessing or model selection, the final pipeline (`04_Final_XGBoost_Refinement.ipynb`) follows strict data separation:

1. **Split First (Stratified 60 / 20 / 20, `random_state=42`):**
   - **Train:** `89,202` loans (`24.64%` defaults)
   - **Validation:** `29,734` loans (`24.65%` defaults) — used strictly for threshold tuning and fairness analysis
   - **Test:** `29,734` loans (`24.65%` defaults) — locked until final one-time evaluation
2. **Leakage & Noise Removal (Verified on Train Only):**
   - Dropped post-origination target leakage columns (`rate_of_interest`, `Interest_rate_spread`, `Upfront_charges`, `property_value`, `LTV`, `credit_type`). Training-set checks confirmed missing `property_value` and `credit_type = EQUI` both carried a **100.00%** default rate.
   - Dropped `Credit_Score`, which was uniformly distributed between 500 and 900 with near-zero correlation to default (`r = 0.0019`).
3. **Train-Only Transformations:** Median/mode imputation, 1.5x IQR outlier capping (`loan_amount`, `income`, `dtir1`), and one-hot encoding (`62` features; `53` features without `Gender` and `age`) were fit exclusively on the training set.

---

## Key Results

### 1. Milestone 3 Four-Model Benchmark (Shared Test Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | False Positive Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7097 | 0.4378 | 0.6265 | 0.5154 | 0.7421 | 0.2631 |
| Random Forest | 0.7530 | 0.4993 | 0.7016 | 0.5834 | 0.8128 | 0.2301 |
| MLP Neural Network | 0.7573 | 0.5052 | 0.7357 | 0.5990 | 0.8300 | 0.2357 |
| **XGBoost (Selected)** | **0.8248** | **0.6299** | **0.7007** | **0.6634** | **0.8595** | **0.1347** |

### 2. Final Milestone 4 Comparison (Untouched Test Set — 29,734 Loans)

5-fold stratified `RandomizedSearchCV` (`20` candidates = `100` fits) selected `n_estimators=500`, `max_depth=6`, `learning_rate=0.03`, `min_child_weight=3`, `subsample=0.9`, `colsample_bytree=0.8` (`CV ROC-AUC = 0.8713`).

| Model Variant | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Initial XGBoost (Oversampled, t = 0.50) | 0.8493 | 0.6936 | 0.6957 | 0.6946 | 0.8713 | 0.1005 | 0.1220 |
| Tuned XGBoost (Natural Prior, t = 0.50) | 0.8753 | 0.8638 | 0.5867 | 0.6987 | 0.8719 | 0.0303 | 0.0994 |
| Tuned XGBoost (Bank Cutoff, t = 0.20) | 0.8153 | 0.6003 | 0.7490 | 0.6665 | 0.8719 | 0.1631 | 0.0994 |
| **Tuned XGBoost No Gender/Age (t = 0.20)** | **0.8175** | **0.6048** | **0.7488** | **0.6691** | **0.8720** | **0.1600** | **0.1001** |

![Final Test-Set Comparison](images/chart4_final_comparison.png)

### 3. Threshold Optimization (Validation Set Only)

Lowering the underwriting review threshold from `0.50` to **`0.20`** raises untouched Test Recall from **69.57% → 74.88%** (catching **389 additional defaults** in the 29,734-loan test cohort) while keeping Precision near **60.5%** and False Positive Rate at **16.0%**.

![Classification Threshold Trade-Off](images/chart1_threshold_tradeoff.png)

### 4. Demographic Fairness (With vs. Without Gender & Age)

Removing all `Gender` and `age` features caused **zero drop in predictive performance** (`ROC-AUC = 0.8720` vs. `0.8719`), improved Accuracy (`81.75%`) and FPR (`16.00%`), and reduced false positive disparities for `<25` borrowers (`21.47% → 18.32%`) and `Male` borrowers (`16.77% → 14.43%`). Because `co-applicant_credit_type` already captures co-borrower status legitimately, the bank can remove protected demographic attributes in compliance with the Equal Credit Opportunity Act (ECOA) at zero accuracy cost.

![Demographic Fairness Comparison](images/chart3_fairness_comparison.png)

### 5. Probability Calibration & Reliability

Training on natural class priors instead of 50/50 oversampling cut the Test **Brier score by 18.5%** (`0.1220 → 0.0994`). In the 30%–40% predicted risk band (mean predicted probability **34.31%**), **33.77%** of borrowers actually defaulted—making the probabilities directly usable for risk-based pricing and loss-reserve planning.

![Probability Calibration Curve](images/chart2_calibration_curve.png)

### 6. Principal Component Analysis (PCA)

To inspect multicollinearity and feature structure across the 62 standardized training predictors (fit strictly on the training set), we ran PCA and analyzed the scree plot and top component loadings:
- **Variance Distribution:** **10 PCs explain 31.80%**, **21 PCs explain 50%**, **39 PCs explain 80%**, and **46 PCs explain 90%** (33 components exceed Kaiser's eigenvalue >= 1.0 threshold).
- **Top Component Interpretation:**
  - **PC1 (4.85% variance) — Collateral & Security Structure:** `Secured_by_land` (-0.540), `construction_type_sb` (+0.540), `Security_Type_direct` (+0.540), confirming exact collinearity among collateral dummies.
  - **PC2 (4.74% variance) — Financial Capacity & Co-Borrowers:** `loan_amount` (+0.383), `income` (+0.361), `submission_of_application_to_inst` (-0.347), `Gender_Joint` (+0.290).
  - **PC3 (3.79% variance) — Loan Product & Term Structure:** `term_360.0` (+0.419), `loan_type_type2` (+0.415), `business_or_commercial_nob/c` (-0.415), `term_180.0` (-0.299).
- **Modeling Decision:** PCA served as a diagnostic dimensionality check while retaining the original features for XGBoost to preserve underwriting interpretability and peak predictive accuracy.

![PCA Scree and Cumulative Variance Plot](images/chart5_pca_scree.png)

---

## Business Recommendations

1. **Deploy the Demographic-Free Tuned XGBoost:** Achieves peak ROC-AUC (`0.8720`) while satisfying ECOA fair-lending standards.
2. **Use a 3-Tier Underwriting Workflow Instead of Auto-Rejection:**
   - **< 20% predicted risk:** Fast-track approval (observed default rate under 10%).
   - **20% – 50% predicted risk:** Route to manual underwriting verification (income, DTI, reserves).
   - **> 50% predicted risk:** Decline or require stronger collateral / co-borrower support.
3. **Monitor & Recalibrate Quarterly:** Track drift in debt-to-income ratios and repayment terms, and integrate verified credit-bureau scores in production.

---

## How to Run Locally

```bash
pip install -r requirements.txt
```

Download the Kaggle `Loan_Default.csv` dataset (`148,670` rows), place it in the path referenced at the top of `04_Final_XGBoost_Refinement.ipynb`, and run the notebooks in numerical order (`01` → `04`).
