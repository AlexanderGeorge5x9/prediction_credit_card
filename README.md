# Predicting Credit Card Approvals

> A supervised-learning model that predicts whether a credit-card application will be **approved or denied** — the kind of automated screening real banks use.

## Problem
Banks receive many credit-card applications and reject some for reasons like high loan balances, low income, or too many credit inquiries. Reviewing them by hand is slow and error-prone. The goal: build a classifier that predicts approval from applicant attributes, mirroring an automated underwriting step.

## Approach
1. **Clean** — handle missing values, mixed numeric/categorical fields, and inconsistent formats.
2. **Preprocess** — encode categoricals (label/one-hot), scale numeric features.
3. **Model** — train a **logistic regression** classifier and tune it with **GridSearchCV** (cross-validated hyperparameter search).
4. **Evaluate** — report accuracy and a confusion matrix on a held-out test set.

## Tech stack
`scikit-learn` (LogisticRegression, GridSearchCV, preprocessing, metrics) · `pandas` · `NumPy`

## How to run
```bash
pip install scikit-learn pandas numpy
jupyter notebook notebook.ipynb   # [verify filename]
```

## Results
- Test accuracy: `[fill: e.g. ~0.8x]` after tuning. `[verify]`
- Demonstrates an end-to-end classification workflow: clean → encode → scale → model → tune → evaluate.

## Data
UCI Credit Approval dataset (anonymized applicant features + approval label). `[verify path]`
