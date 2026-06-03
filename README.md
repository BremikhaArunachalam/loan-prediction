# Loan Prediction

A machine learning project to predict loan approval status of applicants based on financial details, demographic attributes, and credit history.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [ML Pipeline](#ml-pipeline)
- [Model Results](#model-results)
- [Author](#author)

---

## Project Overview

This project builds an end-to-end ML classification pipeline to predict whether a loan application will be approved or rejected based on applicant attributes. The dataset contains 3,192 records with features spanning applicant income, co-applicant income, loan amount, loan term, credit history, employment status, property area, and demographic details.

The target variable is `Loan_Status` — a binary label indicating whether the loan was approved or rejected. The pipeline covers the full ML workflow: data loading, missing value handling, categorical encoding, outlier treatment, feature scaling, feature selection, model training, and accuracy evaluation across 7 classification models.

---

## Repository Structure

```
loan-prediction/
├── loan_prediction.ipynb         # End-to-end ML pipeline notebook
└── train_filled.csv              # Dataset (3,192 records)
```

---

## Dataset

**File:** `train_filled.csv`  
**Source:** Kaggle  
**Total Records:** 3,192  
**Target Variable:** `Loan_Status` (Approved / Rejected) — balanced: 1,596 each

| Feature | Type | Description |
|---|---|---|
| `Loan_ID` | Object | Unique loan application identifier |
| `Gender` | Categorical | Gender of the applicant (Male / Female) |
| `Married` | Categorical | Marital status (Yes / No) |
| `Dependents` | Integer | Number of dependents (0 – 3) |
| `Education` | Categorical | Education level (Graduate / Not Graduate) |
| `Employment_Status` | Categorical | Employment type (Salaried / Self-Employed / Unemployed) |
| `Applicant_Income` | Float | Monthly income of the applicant |
| `Coapplicant_Income` | Float | Monthly income of the co-applicant |
| `Loan_Amount` | Float | Loan amount requested |
| `Loan_Term` | Integer | Loan repayment term in months (60 – 360) |
| `Credit_History` | Integer | Credit history record (0 = No, 1 = Yes) |
| `Property_Area` | Categorical | Area of property (Urban / Semiurban / Rural) |
| `Age` | Float | Age of the applicant |
| `Loan_Status` | Categorical | Target — Approved or Rejected |

### Summary Statistics

| Feature | Mean | Std Dev | Min | Max |
|---|---|---|---|---|
| Age | 35.20 | 7.72 | 21.00 | 61.16 |
| Applicant Income | 59,966 | 19,823 | 15,000 | 1,38,524 |
| Dependents | 1.01 | 0.98 | 0 | 3 |
| Credit History | 0.52 | 0.50 | 0 | 1 |

---

## ML Pipeline

### 1. Data Loading and Exploration

- Loaded dataset using `pandas`
- Inspected shape, data types, and missing value counts
- Reviewed feature distributions and target class balance

### 2. Missing Value Handling

- **Numerical columns** — imputed using mean via `SimpleImputer(strategy='mean')`
- **Categorical columns** — imputed using mode via `SimpleImputer(strategy='most_frequent')`

### 3. Categorical Encoding

- Applied **Label Encoding** on binary columns (`Gender`, `Married`, `Education`, `Credit_History`, `Loan_Status`) using `LabelEncoder`
- Applied **One-Hot Encoding** on multi-class columns (`Employment_Status`, `Property_Area`) using `pd.get_dummies()` with `drop_first=True` to avoid multicollinearity

### 4. Outlier Treatment

- Used **IQR (Interquartile Range)** method for all numerical columns
- Capped values below `Q1 - 1.5 * IQR` to the lower bound
- Capped values above `Q3 + 1.5 * IQR` to the upper bound

### 5. Feature Selection

- Applied `SelectKBest` with `f_classif` (ANOVA F-score) to identify the top 10 most relevant features correlated with `Loan_Status`
- Visualized feature correlations using a heatmap (`seaborn`)

### 6. Feature Scaling

- Applied `StandardScaler` to normalize all feature values to zero mean and unit variance before model training

### 7. Train-Test Split

| Parameter | Value |
|---|---|
| Test size | 30% (958 records) |
| Train size | 70% (2,234 records) |
| Random state | 100 |

---

## Model Results

All 7 classification models were trained on the same preprocessed dataset and evaluated using **Accuracy Score**.

| # | Model | Accuracy |
|---|---|---|
| 1 | Logistic Regression | 98.33% |
| 2 | **K-Nearest Neighbors** | **98.43%** |
| 3 | Decision Tree | 98.33% |
| 4 | Random Forest | 98.33% |
| 5 | Support Vector Machine | 98.33% |
| 6 | Gradient Boosting | 98.33% |
| 7 | Naive Bayes | 98.33% |

**Best performing model: K-Nearest Neighbors — 98.43% accuracy**

---

## Author

**Bremikha Arunachalam**  
GitHub: [github.com/BremikhaArunachalam](https://github.com/BremikhaArunachalam)
