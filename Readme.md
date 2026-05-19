# 🧠 Student Mental Health Risk Predictor

A machine learning system that predicts depression risk in university students using academic and lifestyle features — with full model explainability via SHAP.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.6.1-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red) ![SHAP](https://img.shields.io/badge/SHAP-Explainability-green)

---

## 📌 Project Overview

Mental health among university students is a growing concern. This project builds a supervised ML pipeline to predict whether a student is at risk of depression — using survey data covering gender, age, CGPA, anxiety, panic attacks, marital status, and year of study.

The key finding: **marital status (SHAP=0.40) is a stronger predictor of student depression than academic performance (CGPA SHAP=0.06)** — suggesting mental health interventions should prioritize life circumstances over grades.

---

## 🎯 Problem Statement

Given a student's demographic and academic profile, predict:
- **Target (y):** Whether the student has depression (Yes/No)
- **Type:** Binary classification
- **Dataset:** 101 student survey responses from a Malaysian university

---

## 📁 Project Structure

```
Student-Mental-Health-Risk-Predictor/
├── app.py                          # Streamlit web application
├── model.pkl                       # Trained Random Forest model
├── requirements.txt                # Python dependencies
├── Student_Mental_Health.csv       # Dataset
├── notebook.ipynb                  # Full ML pipeline notebook
└── README.md
```

---

## 🔬 ML Pipeline

### 1. Exploratory Data Analysis
- Analyzed distribution of all 10 features
- Identified mild class imbalance: 66% No Depression / 34% Depression
- Identified data leakage risk in `treatment` column (consequence, not cause)

### 2. Feature Engineering
Created 4 new features from existing columns:

| Feature | Formula | Insight |
|---|---|---|
| `mental_health_score` | anxiety + panic_attack | Combined mental burden |
| `at_risk` | anxiety OR panic_attack | Any condition flag |
| `gender_marital` | gender × marital_status | Married female interaction |
| `academic_pressure` | year × (6 - cgpa) | High year + low CGPA |
| `is_senior` | year >= 3 | Final year pressure flag |

### 3. Data Preprocessing
- Ordinal encoding for CGPA ranges (1–5 scale)
- Binary encoding for Yes/No columns
- Label encoding for course names
- Mean imputation for missing age values
- Removed data leakage features (`treatment`, `mental_health_score`)

### 4. Model Comparison (5 models via Cross Validation)

| Model | Mean F1 | Std |
|---|---|---|
| **Random Forest** | **0.70** | ±0.11 |
| Logistic Regression | 0.63 | ±0.12 |
| Naive Bayes | 0.62 | ±0.10 |
| Decision Tree | 0.58 | ±0.08 |
| KNN | 0.35 | ±0.11 |

### 5. Hyperparameter Tuning (GridSearchCV)

Best Random Forest parameters:
```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    class_weight='balanced'
)
```

### 6. Final Evaluation (Stratified 5-Fold Cross Validation)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| No Depression | 0.82 | 0.86 | 0.84 |
| Depression | 0.72 | 0.66 | 0.69 |
| **Overall Accuracy** | | | **0.79** |

### 7. SHAP Explainability

Top features by SHAP importance:

| Rank | Feature | SHAP Value | Insight |
|---|---|---|---|
| 1 | marital_status | 0.40 | Married students significantly more at risk |
| 2 | anxiety | 0.09 | Anxiety strongly co-occurs with depression |
| 3 | gender_marital | 0.07 | Married females most vulnerable group |
| 4 | cgpa | 0.06 | Academic pressure has moderate effect |
| 5 | age | 0.05 | Younger students slightly more at risk |

![SHAP Explainability](images/shap.png)
---

## 🚀 Running the App

```bash
# Clone the repo
git clone https://github.com/yourusername/student-mental-health-predictor

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py
```

---

## 📦 Requirements

```
streamlit
numpy
pandas
scikit-learn==1.6.1
joblib
shap
matplotlib
seaborn
```

---

## 💡 Key Insights

1. **Marital status dominates** — far stronger predictor than CGPA, challenging the common assumption that academic performance drives student mental health
2. **Anxiety is the strongest symptom predictor** — students with anxiety are at 2.7× higher depression risk
3. **CGPA matters less than expected** — academic performance alone is a poor predictor of depression
4. **Gender interaction matters** — married female students form the highest-risk subgroup

---

## 🛠️ Tech Stack

- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **ML:** Scikit-learn (Random Forest, Logistic Regression, KNN, Naive Bayes, Decision Tree)
- **Explainability:** SHAP (TreeExplainer)
- **Tuning:** GridSearchCV with StratifiedKFold
- **Deployment:** Streamlit

---

## 📊 Dataset

- **Source:** [Kaggle — Student Mental Health](https://www.kaggle.com/datasets/shariful07/student-mental-health)
- **Size:** 101 responses
- **Origin:** University survey, Malaysia
- **License:** Open

---

## 👤 Author

**Muchkund** — B.Tech AI & Data Science, YCCE Nagpur