# diabetes-readmission-bias-audit
# Hospital Readmission Risk Prediction & Fairness Audit

Predicting 30-day hospital readmission risk with Logistic Regression, then auditing the model for algorithmic bias across patient demographics — gender, race, and age.

## Motivation

A model can look statistically "good" overall while still performing unevenly across patient groups. This project was built to explore that gap directly: train a realistic clinical prediction model, then evaluate not just *how well* it performs, but *how fairly*.

Full write-up: [ https://www.linkedin.com/posts/wroud-mrae-99b857165_github-wmeriediabetes-readmission-bias-audit-activity-7493295073837727745-Q1WS?utm_source=share&utm_medium=member_ios&rcm=ACoAACd1eccB9iIZ6Xdwv5u9u7S1b-TEZuFkYKg ]

## Dataset

[Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI Machine Learning Repository) — ~100,000 hospital encounters for diabetic patients, 1999–2008.

**Target:** readmission within 30 days — the specific window used by CMS's Hospital Readmissions Reduction Program, and the most clinically urgent outcome in this dataset.

## Approach

1. **Data cleaning** — handled two different missing-value encodings ("?" and implicit `None`), dropped an unusable feature (97% missing), imputed remaining categorical gaps as "Unknown".
2. **Feature engineering** — one-hot encoding for nominal features (gender, race), ordinal encoding for age and medication dosage columns, and grouped 716 raw ICD-9 diagnosis codes into 9 broad clinical categories.
3. **Modeling** — Logistic Regression with `class_weight='balanced'` to address ~11% class imbalance, features standardized with `StandardScaler`.
4. **Evaluation** — beyond accuracy: Precision, Recall, ROC-AUC, and PR-AUC (the more informative metric under class imbalance).
5. **Fairness audit** — Recall and Precision recomputed separately for each demographic subgroup, with sample sizes reported alongside every metric to flag when a result is too small to be reliable.

## Key results

| Metric | Value |
|---|---|
| Recall (readmitted class) | 0.54 |
| Precision (readmitted class) | 0.17 |
| ROC-AUC | 0.65 |
| PR-AUC | 0.20 |

**Fairness findings:**
- No meaningful performance gap by gender or between the two largest race groups (Caucasian, African American).
- A real ~6.5-point Recall gap between patients 70+ and under 70 — expected, since age is a direct model feature.
- Asian and "Other" race categories had too few positive cases in the test set (10 and 20 respectively) for any reliable conclusion — a data representation gap worth flagging on its own, independent of model performance.

## Why this matters

This mirrors the kind of evaluation called for in the FDA's AI/ML-Based SaMD Action Plan, which names algorithmic bias assessment and health equity as core to responsible AI development in healthcare — including the principle that insufficient data for a subgroup is itself a finding, not something to paper over.

## Repository contents

- `readmission_bias_audit.py` — full pipeline: cleaning, encoding, model training, evaluation, and fairness audit.

## Author

[ًWroud Mrae] — Licensed Pharmacist (Germany), transitioning into Regulatory Affairs, Pharmacovigilance, and AI in Healthcare.
