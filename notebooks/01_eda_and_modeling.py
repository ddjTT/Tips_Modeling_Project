# notebooks/01_eda_and_modeling.py  ← FINAL 100% WORKING VERSION
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.express as px
import warnings, os, joblib
from math import pi

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==================== CREATE FOLDERS ====================
for folder in ["../results/figures", "../results/confusion_matrices", "../models"]:
    os.makedirs(folder, exist_ok=True)

# ==================== 1. LOAD & ENGINEER ====================
df = pd.read_csv("../data/tip.csv")
df['tip_percentage'] = (df['tip'] / df['total_bill'] * 100).round(2)
df['bill_per_person'] = (df['total_bill'] / df['size']).round(2)
df['tip_per_person'] = (df['tip'] / df['size']).round(2)
df['is_weekend'] = df['day'].isin(['Sat', 'Sun']).astype(int)


def tip_quality(pct):
    if pct < 10:
        return "Low (<10%)"
    elif pct <= 20:
        return "Standard (10–20%)"
    else:
        return "Generous (>20%)"


df['tip_quality'] = df['tip_percentage'].apply(tip_quality)
print("Target distribution:\n", df['tip_quality'].value_counts())

# ==================== 2. VIF + Plot ====================
numeric_cols = ['total_bill', 'size', 'bill_per_person', 'tip_per_person']
vif = pd.DataFrame()
vif["Feature"] = numeric_cols
vif["VIF"] = [variance_inflation_factor(df[numeric_cols].values, i) for i in range(len(numeric_cols))]
vif = vif.sort_values("VIF", ascending=False)

plt.figure(figsize=(9, 5))
bars = plt.bar(vif["Feature"], vif["VIF"],
               color=['#e74c3c' if x > 5 else '#3498db' for x in vif["VIF"]])
plt.title("Variance Inflation Factor (VIF)", fontsize=16, fontweight='bold')
plt.ylabel("VIF Score")
plt.axhline(5, color='red', linestyle='--', label="Threshold = 5")
plt.legend()
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h + 0.3, round(h, 2), ha='center', fontsize=11)
plt.tight_layout()
plt.savefig("../results/figures/00_VIF_analysis.png", dpi=300, bbox_inches='tight')
plt.savefig("../results/figures/00_VIF_analysis.pdf", bbox_inches='tight')
plt.show()

# ==================== 3. Modeling + Full Results ====================
features = ['total_bill', 'size', 'day', 'time', 'sex', 'smoker', 'is_weekend', 'bill_per_person']
X = df[features]
le = LabelEncoder()
y = le.fit_transform(df['tip_quality'])
class_names = le.classes_

preprocessor = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), ['day', 'time', 'sex', 'smoker'])],
    remainder='passthrough'
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced'),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42),
    "LightGBM": LGBMClassifier(random_state=42, class_weight='balanced')
}

results_df = []

print("\n" + "=" * 90)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 90)

best_f1 = 0
champion_pipeline = None
champion_name = ""

for name, model in models.items():
    pipe = Pipeline([('prep', preprocessor), ('clf', model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = pipe.score(X_test, y_test)
    f1_per_class = f1_score(y_test, y_pred, average=None)
    f1_macro = f1_score(y_test, y_pred, average='macro')

    results_df.append({
        'Model': name,
        'Accuracy': round(acc, 3),
        'F1 Low': round(f1_per_class[0], 3),
        'F1 Standard': round(f1_per_class[1], 3),
        'F1 Generous': round(f1_per_class[2], 3),
        'F1 Macro': round(f1_macro, 3)
    })

    # Correct confusion matrix with class names
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap='Blues', values_format='d')
    plt.title(f"Confusion Matrix — {name}")
    plt.savefig(f"../results/confusion_matrices/cm_{name.lower().replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"../results/confusion_matrices/cm_{name.lower().replace(' ', '_')}.pdf", bbox_inches='tight')
    plt.show()

    if f1_macro > best_f1:
        best_f1 = f1_macro
        champion_pipeline = pipe
        champion_name = name

# ==================== 4. Final Comparison Charts ====================
results_df = pd.DataFrame(results_df)
print(results_df)

# Bar chart
plt.figure(figsize=(12, 6))
melted = results_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
sns.barplot(data=melted, x='Metric', y='Score', hue='Model', palette="viridis")
plt.title("Model Performance Comparison", fontsize=16, fontweight='bold')
plt.ylabel("Score")
plt.xticks(rotation=30)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.savefig("../results/figures/model_comparison_bar.png", dpi=300, bbox_inches='tight')
plt.show()

# Radar chart
categories = ['F1 Low', 'F1 Standard', 'F1 Generous', 'F1 Macro']
fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(projection='polar'))
for _, row in results_df.iterrows():
    values = row[categories].tolist() + [row[categories[0]]]
    angles = [n / float(len(categories)) * 2 * pi for n in range(len(categories))]
    angles += angles[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'])
    ax.fill(angles, values, alpha=0.15)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)
ax.set_ylim(0, 1)
plt.legend(loc='upper right', bbox_to_anchor=(.3, .1))
plt.title("Model Performance Radar", fontsize=16, pad=20)
plt.savefig("../results/figures/model_radar_chart.png", dpi=300, bbox_inches='tight')
plt.show()

# ==================== 5. Save Champion ====================
joblib.dump(champion_pipeline, "../experiments/_V1/models/best_tip_classifier.pkl")
joblib.dump(le, "../experiments/_V1/models/label_encoder.pkl")

print(f"\nCHAMPION: {champion_name} → F1-macro = {best_f1:.3f}")
print("All figures & matrices saved → check ../results/ folder!")