# notebooks/01_eda_and_modeling_v2.py  ← CLEAN V2 WITH DEDICATED FOLDER
#Removal of largest VIF (total_bill) and rerun
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.express as px
import warnings, os, joblib

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==================== FIXED FOLDER: _v2 ====================
base = "../experiments/_v2"
os.makedirs(f"{base}/figures", exist_ok=True)
os.makedirs(f"{base}/confusion_matrices", exist_ok=True)
os.makedirs(f"{base}/models", exist_ok=True)

print("Saving all results to: experiments/_v2")

# ==================== 1. LOAD & ENGINEER (no total_bill!) ====================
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

# ==================== 2. VIF ====================
numeric_cols = ['bill_per_person', 'size', 'tip_per_person']
vif = pd.DataFrame()
vif["Feature"] = numeric_cols
vif["VIF"] = [variance_inflation_factor(df[numeric_cols].values, i) for i in range(len(numeric_cols))]

plt.figure(figsize=(8, 5))
bars = plt.bar(vif["Feature"], vif["VIF"], color=['#e74c3c' if x > 5 else '#2ecc71' for x in vif["VIF"]])
plt.title("VIF — Clean Features (total_bill removed)", fontweight='bold')
plt.ylabel("VIF");
plt.axhline(5, color='red', ls='--')
for b in bars: plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, round(b.get_height(), 2), ha='center')
plt.tight_layout()
plt.savefig(f"{base}/figures/00_VIF_v2.png", dpi=300, bbox_inches='tight')
plt.savefig(f"{base}/figures/00_VIF_v2.pdf", bbox_inches='tight')
plt.show()

# ==================== 3. MODELING ====================
features = ['bill_per_person', 'size', 'day', 'time', 'sex', 'smoker', 'is_weekend']
X = df[features]
le = LabelEncoder()
y = le.fit_transform(df['tip_quality'])
class_names = le.classes_

preprocessor = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(drop='first'), ['day', 'time', 'sex', 'smoker'])],
    remainder='passthrough'
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced'),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42),
    "LightGBM": LGBMClassifier(random_state=42, class_weight='balanced')
}

results = []
best_f1 = 0
champion = None
champion_name = ""

for name, model in models.items():
    pipe = Pipeline([('prep', preprocessor), ('clf', model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = pipe.score(X_test, y_test)
    f1_macro = f1_score(y_test, y_pred, average='macro')

    results.append({'Model': name, 'Accuracy': round(acc, 4), 'F1_Macro': round(f1_macro, 4)})

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(cmap='Blues')
    plt.title(f"Confusion Matrix — {name} (v2)")
    plt.savefig(f"{base}/confusion_matrices/cm_{name.lower().replace(' ', '_')}_v2.png", dpi=300, bbox_inches='tight')
    plt.show()

    if f1_macro > best_f1:
        best_f1 = f1_macro
        champion = pipe
        champion_name = name

# ==================== 4. SAVE EVERYTHING TO _v2 ====================
pd.DataFrame(results).to_csv(f"{base}/model_comparison_v2.csv", index=False)
print("\nModel Results (v2):")
print(pd.DataFrame(results))

joblib.dump(champion, f"{base}/models/best_tip_classifier_v2.pkl")
joblib.dump(le, f"{base}/models/label_encoder_v2.pkl")

print(f"\nCHAMPION v2: {champion_name} → F1-macro = {best_f1:.4f}")
print("Everything saved in experiments/_v2 — ready for comparison!")