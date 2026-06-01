# 🫀 Task 5: Train-Test Split & Evaluation Metrics
### AI & ML Internship — EduTech Solutions

---

## 📌 Objective
Understand and implement the fundamental model evaluation pipeline: split data, train a Logistic Regression model, and evaluate using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

---

## 📂 Repository Structure

```
├── train_test_evaluation.py       ← Main Python script
├── heart_disease.csv              ← Heart Disease dataset
├── logistic_regression_model.pkl  ← Trained model (pickle)
├── evaluation_results.json        ← Metrics summary (JSON)
├── evaluation_metrics.png         ← All evaluation visualizations
├── Task-5-Documentation.pdf       ← Detailed report with Q&A
└── README.md                      ← This file
```

---

## 📊 Dataset — Heart Disease (UCI)
- **303 samples**, 13 features + 1 binary target
- Target: `0` = No Heart Disease, `1` = Heart Disease Present
- Features: age, sex, chest pain type, blood pressure, cholesterol, etc.

---

## 🛠️ Tools & Libraries
| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| Pandas / NumPy | Data handling |
| Scikit-learn | Model training & evaluation |
| Matplotlib / Seaborn | Visualizations |

---

## 🔄 Steps Performed

### Step 1 — Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```
| Set | Samples | Purpose |
|-----|---------|---------|
| Training (80%) | 242 | Model learns patterns |
| Testing  (20%) | 61  | Evaluate on unseen data |

`stratify=y` ensures both sets have the same class ratio.

### Step 2 — Train Logistic Regression
- Applied `StandardScaler` (fit on train only — prevents data leakage)
- Trained `LogisticRegression(max_iter=1000, random_state=42)`

### Step 3 — Evaluation Metrics

| Metric | Score | Meaning |
|--------|-------|---------|
| **Accuracy** | 0.7869 | 78.7% predictions correct |
| **Precision** | 0.6667 | 66.7% of predicted-positive truly positive |
| **Recall** | 0.4706 | 47.1% of actual disease cases caught |
| **F1 Score** | 0.5517 | Harmonic mean of Precision & Recall |
| **ROC AUC** | 0.7767 | Strong discriminating ability |

### Step 4 — Confusion Matrix
```
                   Pred: No Disease   Pred: Disease
Actual: No Disease     TN = 40           FP = 4
Actual: Disease        FN = 9            TP = 8
```

---

## 📸 Visualizations
![Evaluation Metrics](evaluation_metrics.png)

---

## 💡 Interview Q&A

**What is Overfitting?** — Model memorises training data and fails on new data. High train accuracy, low test accuracy.

**Accuracy vs Precision?** — Accuracy = overall correctness; Precision = of predicted positives, how many are truly positive. Precision matters when FP is costly.

**What is Recall?** — TP/(TP+FN). Of all actual positives, how many were detected? Critical in medical diagnosis.

**What is a Confusion Matrix?** — Table of TP/TN/FP/FN showing where the model is right and wrong.

**Why split data?** — To evaluate on unseen data, prevent overfitting, and detect data leakage.

---

## ▶️ How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python train_test_evaluation.py
```

---
*EduTech Solutions — AI & ML Internship | Task 5*
