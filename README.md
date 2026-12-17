# Customer Churn Prediction — Machine Learning Term Project

Supervised binary classification on the IBM Telco Customer Churn dataset.
The goal is to predict, from a customer's profile, whether they will leave the
company (churn) or stay.

**Author:** Ali Elbadry

---

## Dataset

**IBM Telco Customer Churn** — a public real-world dataset: 7,043 customers and
21 columns covering account tenure, monthly and total charges, the services each
customer subscribed to, contract type and payment method. The target column
`Churn` records whether the customer left.

The data is genuinely messy: `TotalCharges` arrives as text with blank entries,
11 rows carry a missing value, and the classes are imbalanced (26.6% churners
against 73.4% stayers).

## What the notebook does

| Step | Section |
| --- | --- |
| Problem statement | 1 |
| Load the data and first look | 2 |
| Cleaning: types, missing values, duplicates | 3 |
| Outlier detection and handling | 4 |
| Class imbalance | 5 |
| Encoding categorical columns | 6 |
| Stratified train/test split | 7 |
| Feature scaling | 8 |
| Training every classification model | 9 |
| Comparison table | 10 |
| Choosing the best model | 11 |
| Hyperparameter tuning with GridSearchCV | 12 |
| Final evaluation | 13 |
| What drives churn | 14 |
| Conclusion and limitations | 15 |
| Bonus: GUI | 16 |

## Results

- Rows after cleaning: 7,032 (11 dropped for an unrecoverable `TotalCharges`)
- Features after encoding: 40
- Train / test split: 5,625 / 1,407, stratified
- Models compared: 9

| Metric (tuned model, held-out test set) | Value |
| --- | --- |
| Accuracy | 0.725 |
| Precision (churn) | 0.489 |
| Recall (churn) | 0.794 |
| F1 (churn) | 0.606 |
| ROC-AUC | 0.835 |

The selected model is **Logistic Regression** with `class_weight='balanced'`,
`C=1`, `penalty='l1'` and `solver='liblinear'`, chosen by 5-fold
cross-validated F1 on the training set only (0.6320).

Accuracy is lower than the 73.4% "always predict no churn" baseline on purpose:
that baseline catches no churners at all. Recall and F1 on the churn class are
the metrics that matter here, because a missed churner is a lost customer.

Confusion matrix on the test set: 723 correct stays, 310 false alarms,
77 missed churners, 297 caught churners.

## Files

| File | What it is |
| --- | --- |
| `Churn_Prediction_ML_Project-985a7297.ipynb` | The full notebook, every cell executed with its output |
| `Telco-Customer-Churn-4e4ce036.csv` | The dataset |
| `churn_gui.py` | Bonus: a small desktop app that loads the saved model and predicts for a new customer |
| `churn_model.joblib` | The tuned model with its scaler and feature list, saved for the GUI |

## How to run

1. Open the notebook in Google Colab or Jupyter.
2. Run all cells from top to bottom. Nothing extra needs installing;
   `imbalanced-learn` is optional and the SMOTE comparison is skipped if it is
   missing.
3. For the GUI, put `churn_gui.py` and `churn_model.joblib` in the same folder
   and run `python churn_gui.py`.
