# churn_gui.py - small desktop front end for the saved churn model.
# Run it in the same folder as churn_model.joblib:  python churn_gui.py
import tkinter as tk
from tkinter import ttk

import joblib
import pandas as pd

bundle = joblib.load('churn_model.joblib')
MODEL = bundle['model']
SCALER = bundle['scaler']
FEATURES = bundle['features']
DEFAULTS = bundle['defaults']
ONEHOT = bundle['onehot_cols']
BINCOLS = bundle['binary_cols']
BINMAP = bundle['binary_map']
THRESHOLD = bundle['threshold']

CHOICES = {
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'PaymentMethod': ['Electronic check', 'Mailed check',
                      'Bank transfer (automatic)', 'Credit card (automatic)'],
    'TechSupport': ['No', 'Yes', 'No internet service'],
    'PaperlessBilling': ['Yes', 'No'],
}


def build_features(values):
    # Start from the stored defaults, overwrite with the typed values, then encode and scale.
    row = dict(DEFAULTS)
    row.update(values)
    frame = pd.DataFrame([row])
    for col in BINCOLS:
        if col in frame.columns:
            frame[col] = frame[col].map(BINMAP)
    frame = pd.get_dummies(frame, columns=ONEHOT, dtype=int)
    frame = frame.reindex(columns=FEATURES, fill_value=0)
    return SCALER.transform(frame)


def predict():
    try:
        values = {
            'tenure': float(tenure_var.get()),
            'MonthlyCharges': float(monthly_var.get()),
            'TotalCharges': float(total_var.get()),
            'Contract': contract_var.get(),
            'InternetService': internet_var.get(),
            'PaymentMethod': payment_var.get(),
            'TechSupport': support_var.get(),
            'PaperlessBilling': paper_var.get(),
        }
    except ValueError:
        result_var.set('Please enter numbers for tenure and the two charge fields.')
        return
    proba = MODEL.predict_proba(build_features(values))[0, 1]
    verdict = 'LIKELY TO CHURN' if proba >= THRESHOLD else 'likely to stay'
    result_var.set('Churn probability: {:.1%}  ->  {}'.format(proba, verdict))


root = tk.Tk()
root.title('Customer Churn Predictor')
root.resizable(False, False)

frame = ttk.Frame(root, padding=14)
frame.grid(row=0, column=0)

tenure_var = tk.StringVar(value='12')
monthly_var = tk.StringVar(value='70.0')
total_var = tk.StringVar(value='840.0')
contract_var = tk.StringVar(value='Month-to-month')
internet_var = tk.StringVar(value='Fiber optic')
payment_var = tk.StringVar(value='Electronic check')
support_var = tk.StringVar(value='No')
paper_var = tk.StringVar(value='Yes')
result_var = tk.StringVar(value='Fill the fields and press Predict.')

rows = [
    ('Tenure (months)', ttk.Entry(frame, textvariable=tenure_var, width=28)),
    ('Monthly charges', ttk.Entry(frame, textvariable=monthly_var, width=28)),
    ('Total charges', ttk.Entry(frame, textvariable=total_var, width=28)),
]
for i, (label, widget) in enumerate(rows):
    ttk.Label(frame, text=label).grid(row=i, column=0, sticky='w', pady=3)
    widget.grid(row=i, column=1, sticky='w', pady=3)

combos = [
    ('Contract', contract_var, CHOICES['Contract']),
    ('Internet service', internet_var, CHOICES['InternetService']),
    ('Payment method', payment_var, CHOICES['PaymentMethod']),
    ('Tech support', support_var, CHOICES['TechSupport']),
    ('Paperless billing', paper_var, CHOICES['PaperlessBilling']),
]
start = len(rows)
for j, (label, var, options) in enumerate(combos):
    ttk.Label(frame, text=label).grid(row=start + j, column=0, sticky='w', pady=3)
    ttk.Combobox(frame, textvariable=var, values=options, width=26,
                 state='readonly').grid(row=start + j, column=1, sticky='w', pady=3)

ttk.Button(frame, text='Predict', command=predict).grid(
    row=start + len(combos), column=0, columnspan=2, pady=12, sticky='ew')

ttk.Label(frame, textvariable=result_var, font=('TkDefaultFont', 11, 'bold'),
          wraplength=330).grid(row=start + len(combos) + 1, column=0, columnspan=2)

root.mainloop()
