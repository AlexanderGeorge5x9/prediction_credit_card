# 💳 Credit Card Approval Prediction (Updated & Fixed)

> Leak-free Logistic Regression + GridSearchCV classifier on UCI credit card applications.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white) ![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Logistic_Regression-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Accuracy](https://img.shields.io/badge/Test_Accuracy-85.53%25-22C55E?style=flat-square)

![💳 Credit Card Approval Prediction (Updated & Fixed)](assets/hero_visual.png)

## 📌 Overview
Predicts whether a credit card application will be approved or denied using a clean, leak-free preprocessing and Logistic Regression pipeline on the UCI Credit Approval dataset.

## 📊 Key Metrics & Findings
| Metric | Value |
| :--- | :--- |
| **Dataset Size** | 690 UCI applications |
| **Test Accuracy (Leak-Free)** | 85.53% |
| **5-Fold CV Best** | 86.79% |
| **Note** | Companion to `Predicting_Credit_Card_Approvals` — both are now fully fixed and leak-free |

## 🏗️ Workflow Architecture
```mermaid
flowchart LR
    A[cc_approvals.data] --> B[Clean '?' & Split 67/33]
    B --> C[Separate Target &<br/>Aligned One-Hot Encoding]
    C --> D[MinMaxScaler<br/>fit on train / transform test]
    D --> E[LogisticRegression +<br/>GridSearchCV 86.79% CV]
```

## 🔧 Code Quality & Fixes Applied
- **Fixed `FileNotFoundError`:** Updated data path from `'datasets/cc_approvals.data'` to `'cc_approvals.data'` to match the repository layout.
- **Fixed Target & Scaler Leakage + Cell 19 Crash:** Separated target before one-hot encoding, switched test scaling to `scaler.transform()`, and resolved the saved `ValueError`.

## 📂 Repository Structure
```text
prediction_credit_card/
├── assets/hero_visual.png
├── cc_approvals.data
├── notebook.ipynb
└── README.md
```

## 🚀 Quick Start
```bash
pip install pandas numpy scikit-learn jupyter
jupyter notebook notebook.ipynb
```
