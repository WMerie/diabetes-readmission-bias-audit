# ============================================================
# Hospital Readmission Prediction — Diabetes 130-US Hospitals Dataset
# Predicts 30-day readmission risk with Logistic Regression, then
# evaluates model performance across demographic subgroups
# (gender, race, age) to check for algorithmic bias.
# ============================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    average_precision_score, recall_score, precision_score
)

# ------------------------------------------------------------
# 1. Load data and create the target column
# ------------------------------------------------------------
df = pd.read_csv("diabetic_data.csv")

# Target: readmitted within 30 days — the outcome CMS penalizes
# hospitals on, and the most clinically urgent case
df["readmitted_binary"] = (df["readmitted"] == "<30").astype(int)

# ------------------------------------------------------------
# 2. Clean missing values
# ------------------------------------------------------------
df = df.replace("?", np.nan)
df = df.drop(columns=["weight"])  # ~97% missing, not usable
df["payer_code"] = df["payer_code"].fillna("Unknown")
df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")
df["race"] = df["race"].fillna("Unknown")

# ------------------------------------------------------------
# 3. Encode demographic features (gender, race, age)
# ------------------------------------------------------------
df = df[df["gender"] != "Unknown/Invalid"]
df = pd.get_dummies(df, columns=["gender", "race"], drop_first=True)

age_order = {
    "[0-10)": 0, "[10-20)": 1, "[20-30)": 2, "[30-40)": 3,
    "[40-50)": 4, "[50-60)": 5, "[60-70)": 6, "[70-80)": 7,
    "[80-90)": 8, "[90-100)": 9
}
df["age"] = df["age"].map(age_order)

# ------------------------------------------------------------
# 4. Encode medications, binary flags, and lab results
# ------------------------------------------------------------
medication_cols = [
    'metformin', 'repaglinide', 'nateglinide', 'chlorpropamide',
    'glimepiride', 'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide',
    'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone',
    'tolazamide', 'examide', 'citoglipton', 'insulin', 'glyburide-metformin',
    'glipizide-metformin', 'glimepiride-pioglitazone', 'metformin-rosiglitazone',
    'metformin-pioglitazone'
]
med_order = {'No': 0, 'Down': 1, 'Steady': 2, 'Up': 3}
for col in medication_cols:
    df[col] = df[col].map(med_order)

df['change'] = df['change'].map({'No': 0, 'Ch': 1})
df['diabetesMed'] = df['diabetesMed'].map({'No': 0, 'Yes': 1})

df['max_glu_serum'] = df['max_glu_serum'].map({'Norm': 0, '>200': 1, '>300': 2})
df['max_glu_serum'] = df['max_glu_serum'].fillna(-1)  # -1 = test not performed

df['A1Cresult'] = df['A1Cresult'].map({'Norm': 0, '>7': 1, '>8': 2})
df['A1Cresult'] = df['A1Cresult'].fillna(-1)

# ------------------------------------------------------------
# 5. Group diagnosis codes (diag_1/2/3) into broad clinical categories
# ------------------------------------------------------------
def categorize_diagnosis(code):
    """Map an ICD-9 diagnosis code to a broad clinical category."""
    if pd.isnull(code):
        return "Missing"
    code_str = str(code)
    if code_str.startswith('V') or code_str.startswith('E'):
        return "Other"
    code_num = float(code_str)
    if 250 <= code_num < 251:
        return "Diabetes"
    elif 390 <= code_num <= 459:
        return "Circulatory"
    elif 460 <= code_num <= 519:
        return "Respiratory"
    elif 520 <= code_num <= 579:
        return "Digestive"
    elif 800 <= code_num <= 999:
        return "Injury"
    elif 710 <= code_num <= 739:
        return "Musculoskeletal"
    elif 580 <= code_num <= 629:
        return "Genitourinary"
    else:
        return "Other"

df["diag_1_category"] = df["diag_1"].apply(categorize_diagnosis)
df["diag_2_category"] = df["diag_2"].apply(categorize_diagnosis)
df["diag_3_category"] = df["diag_3"].apply(categorize_diagnosis)

df = df.drop(columns=["diag_1", "diag_2", "diag_3"])
df = pd.get_dummies(
    df,
    columns=["diag_1_category", "diag_2_category", "diag_3_category"],
    drop_first=True
)

# ------------------------------------------------------------
# 6. Simplify medical_specialty (keep top 10) and encode
# ------------------------------------------------------------
top_specialties = df["medical_specialty"].value_counts().nlargest(10).index
df["medical_specialty"] = df["medical_specialty"].apply(
    lambda x: x if x in top_specialties else "Other"
)
df = pd.get_dummies(df, columns=["payer_code", "medical_specialty"], drop_first=True)

# ------------------------------------------------------------
# 7. Drop the original text target + non-predictive identifiers
# ------------------------------------------------------------
df = df.drop(columns=["readmitted", "patient_nbr", "encounter_id"])

print("Remaining text columns:", df.select_dtypes(include="object").columns.tolist())
print("Final table shape:", df.shape)

# ------------------------------------------------------------
# 8. Train / test split (stratified to preserve class balance)
# ------------------------------------------------------------
X = df.drop(columns=["readmitted_binary"])
y = df["readmitted_binary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------
# 9. Feature scaling + model training
# ------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=300, class_weight='balanced', random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# ------------------------------------------------------------
# 10. Overall performance
# ------------------------------------------------------------
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_proba))
print("PR-AUC:", average_precision_score(y_test, y_pred_proba))
print("Positive class baseline rate:", y_test.mean())

# ------------------------------------------------------------
# 11. Fairness evaluation: performance across demographic subgroups
# ------------------------------------------------------------
race_cols = ["race_Asian", "race_Caucasian", "race_Hispanic", "race_Other", "race_Unknown"]
african_american_mask = ~(X_test[race_cols].any(axis=1))
male_mask = (X_test["gender_Male"] == True)

group_masks = {
    "Male": male_mask,
    "Female": ~male_mask,
    "Caucasian": (X_test["race_Caucasian"] == True),
    "AfricanAmerican": african_american_mask,
    "Hispanic": (X_test["race_Hispanic"] == True),
    "Asian": (X_test["race_Asian"] == True),
    "Other": (X_test["race_Other"] == True),
    "Elderly (70+)": (X_test["age"] >= 7),
    "Younger (<70)": (X_test["age"] < 7),
}

print(f"{'Group':<18}{'N':>8}{'Positives':>12}{'Recall':>10}{'Precision':>12}")
for name, mask in group_masks.items():
    y_t = y_test[mask]
    y_p = y_pred[mask.values]
    print(
        f"{name:<18}{mask.sum():>8}{y_t.sum():>12}"
        f"{recall_score(y_t, y_p):>10.3f}{precision_score(y_t, y_p):>12.3f}"
    )
