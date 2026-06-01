# ============================================================
# Task 5: Train-Test Split & Evaluation Metrics
# AI & ML Internship - EduTech Solutions
# Dataset: Heart Disease Dataset (UCI)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc
)
import warnings, pickle, json
warnings.filterwarnings('ignore')

print("=" * 60)
print("TASK 5: TRAIN-TEST SPLIT & EVALUATION METRICS")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
columns = ['age','sex','cp','trestbps','chol','fbs','restecg',
           'thalach','exang','oldpeak','slope','ca','thal','target']

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
try:
    df = pd.read_csv(url, names=columns, na_values='?')
    df.dropna(inplace=True)
    df['target'] = (df['target'] > 0).astype(int)
    print("\n✅ Heart Disease Dataset loaded from UCI repository.")
except Exception:
    df = pd.read_csv('heart_disease.csv')
    print("\n⚠️  Using locally generated representative Heart Disease dataset.")

print(f"\nDataset shape : {df.shape}")
print(f"Target distribution:\n{df['target'].value_counts().to_string()}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values : {df.isnull().sum().sum()} total")

# ─────────────────────────────────────────────
# 2. FEATURES & TARGET
# ─────────────────────────────────────────────
X = df.drop('target', axis=1)
y = df['target']

print("\n" + "=" * 60)
print("STEP 1: TRAIN-TEST SPLIT (80/20, stratified)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTotal samples  : {len(df)}")
print(f"Training set   : {len(X_train)} samples ({len(X_train)/len(df)*100:.0f}%)")
print(f"Test set       : {len(X_test)}  samples ({len(X_test)/len(df)*100:.0f}%)")
print(f"\nPurpose: Training set = model learns; Test set = unbiased evaluation")
print(f"stratify=y ensures equal class ratio in both splits.")

# ─────────────────────────────────────────────
# 3. SCALE & TRAIN
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("\n" + "=" * 60)
print("STEP 2: TRAIN LOGISTIC REGRESSION MODEL")
print("=" * 60)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_sc, y_train)
print("✅ Logistic Regression trained successfully.")

coef_df = pd.DataFrame({'feature': X.columns, 'coefficient': model.coef_[0]})
coef_df['abs_coef'] = coef_df['coefficient'].abs()
coef_df = coef_df.sort_values('abs_coef', ascending=False)
print(f"\nTop 5 influential features:\n{coef_df[['feature','coefficient']].head()}")

# ─────────────────────────────────────────────
# 4. PREDICT & EVALUATE
# ─────────────────────────────────────────────
y_pred      = model.predict(X_test_sc)
y_pred_prob = model.predict_proba(X_test_sc)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
cm        = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
fpr, tpr, _    = roc_curve(y_test, y_pred_prob)
roc_auc        = auc(fpr, tpr)

print(f"""
{'=' * 60}
EVALUATION RESULTS
{'=' * 60}
  Accuracy   = {accuracy:.4f}  ({accuracy*100:.1f}%)
  Precision  = {precision:.4f}
  Recall     = {recall:.4f}
  F1 Score   = {f1:.4f}
  ROC AUC    = {roc_auc:.4f}

Confusion Matrix:
  TP = {tp},  TN = {tn},  FP = {fp},  FN = {fn}
""")
print(classification_report(y_test, y_pred,
      target_names=['No Disease (0)', 'Heart Disease (1)']))

print(f"""
Confusion Matrix Explanation:
  TP = {tp}: Correctly identified Heart Disease
  TN = {tn}: Correctly identified No Disease
  FP = {fp}: False alarm — predicted Disease in healthy patient (Type I)
  FN = {fn}: Missed disease — predicted Healthy in sick patient (Type II ⚠️)

  In medical diagnosis, RECALL matters most — a missed diagnosis (FN) 
  is far more dangerous than a false alarm (FP).
""")

# ─────────────────────────────────────────────
# 5. VISUALIZATIONS
# ─────────────────────────────────────────────
NAVY = '#0D2B55'; ORANGE = '#E87722'; GREEN = '#2ecc71'; RED = '#e74c3c'

fig = plt.figure(figsize=(18, 12))
fig.suptitle("Task 5 — Train-Test Split & Evaluation Metrics\nHeart Disease Dataset · Logistic Regression",
             fontsize=14, fontweight='bold')

# Plot 1: Split Pie
ax1 = fig.add_subplot(2, 3, 1)
ax1.pie([len(X_train), len(X_test)],
        labels=[f'Train\n{len(X_train)} ({len(X_train)/len(df)*100:.0f}%)',
                f'Test\n{len(X_test)} ({len(X_test)/len(df)*100:.0f}%)'],
        colors=[NAVY, ORANGE], autopct='%1.0f%%', startangle=90,
        wedgeprops={'edgecolor':'white','linewidth':2})
ax1.set_title("Train-Test Split", fontweight='bold')

# Plot 2: Confusion Matrix
ax2 = fig.add_subplot(2, 3, 2)
annot = np.array([[f'TN\n{tn}', f'FP\n{fp}'], [f'FN\n{fn}', f'TP\n{tp}']])
sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=ax2,
            xticklabels=['Pred: No Disease','Pred: Disease'],
            yticklabels=['Actual: No Disease','Actual: Disease'],
            linewidths=2, linecolor='white',
            annot_kws={'size':12,'weight':'bold'})
ax2.set_title("Confusion Matrix", fontweight='bold')

# Plot 3: Metrics Bar
ax3 = fig.add_subplot(2, 3, 3)
vals = [accuracy, precision, recall, f1]
bars = ax3.bar(['Accuracy','Precision','Recall','F1'],
               vals, color=[NAVY, ORANGE, GREEN, RED], edgecolor='white', lw=1.5)
ax3.set_ylim(0, 1.15)
ax3.axhline(0.8, color='gray', ls='--', alpha=0.5, label='0.8 line')
ax3.set_title("Evaluation Metrics", fontweight='bold')
for b, v in zip(bars, vals):
    ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.02,
             f'{v:.3f}', ha='center', fontweight='bold', fontsize=11)
ax3.legend()

# Plot 4: ROC Curve
ax4 = fig.add_subplot(2, 3, 4)
ax4.plot(fpr, tpr, color=NAVY, lw=2.5, label=f'AUC = {roc_auc:.3f}')
ax4.plot([0,1],[0,1], 'gray', ls='--', lw=1.5, label='Random')
ax4.fill_between(fpr, tpr, alpha=0.1, color=NAVY)
ax4.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
        title='ROC Curve', xlim=[0,1], ylim=[0,1.05])
ax4.legend(); ax4.set_title("ROC Curve", fontweight='bold')

# Plot 5: Feature Coefficients
ax5 = fig.add_subplot(2, 3, 5)
c_plot = coef_df.sort_values('coefficient')
ax5.barh(c_plot['feature'], c_plot['coefficient'],
         color=[RED if v<0 else GREEN for v in c_plot['coefficient']], edgecolor='white')
ax5.axvline(0, color='black', lw=0.8)
ax5.set_title("Feature Coefficients", fontweight='bold')
ax5.legend(handles=[mpatches.Patch(color=GREEN, label='↑ Risk'),
                    mpatches.Patch(color=RED, label='↓ Risk')], fontsize=8)

# Plot 6: Class distribution
ax6 = fig.add_subplot(2, 3, 6)
x_pos = np.arange(3)
w = 0.35
for i, (label, yset) in enumerate(zip(
    ['No Disease','Has Disease'],
    [[(y==0).sum(),(y_train==0).sum(),(y_test==0).sum()],
     [(y==1).sum(),(y_train==1).sum(),(y_test==1).sum()]])):
    bars2 = ax6.bar(x_pos + (i-0.5)*w, yset, w,
                    label=label, color=[NAVY,ORANGE][i], edgecolor='white')
    ax6.bar_label(bars2, fontsize=9, fontweight='bold')
ax6.set_xticks(x_pos); ax6.set_xticklabels(['Full','Train','Test'])
ax6.set_title("Class Distribution", fontweight='bold')
ax6.legend()

plt.tight_layout()
plt.savefig("evaluation_metrics.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: evaluation_metrics.png")

# ─────────────────────────────────────────────
# 6. SAVE MODEL & JSON RESULTS
# ─────────────────────────────────────────────
with open("logistic_regression_model.pkl", "wb") as f:
    pickle.dump({'model': model, 'scaler': scaler}, f)
print("✅ Saved: logistic_regression_model.pkl")

json.dump({
    "model":"Logistic Regression","dataset":"Heart Disease",
    "train_size":int(len(X_train)),"test_size":int(len(X_test)),
    "accuracy":round(float(accuracy),4),"precision":round(float(precision),4),
    "recall":round(float(recall),4),"f1_score":round(float(f1),4),
    "roc_auc":round(float(roc_auc),4),
    "confusion_matrix":{"TP":int(tp),"TN":int(tn),"FP":int(fp),"FN":int(fn)}
}, open("evaluation_results.json","w"), indent=2)
print("✅ Saved: evaluation_results.json")
print("\n✅ Task 5 Complete!")
