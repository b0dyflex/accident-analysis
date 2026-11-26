import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import lightgbm as lgb
import joblib
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv("D:/accident-analysis/accident_data.csv")
df = df.drop(columns=["Index"])

df['Accident Date'] = pd.to_datetime(df['Accident Date'], dayfirst=True)
df['Year'] = df['Accident Date'].dt.year
df['Month'] = df['Accident Date'].dt.month
df['DayOfWeek'] = df['Accident Date'].dt.dayofweek
df['Is_Weekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
df = df.drop(columns=["Accident Date"])

y = df["Accident_Severity"]

cat_features = [
    "Light_Conditions", "District Area", "Road_Surface_Conditions",
    "Road_Type", "Urban_or_Rural_Area", "Weather_Conditions", "Vehicle_Type"
]
num_features = [
    "Number_of_Vehicles", "Year", "Month", "DayOfWeek", "Is_Weekend"
]

X = df[num_features + cat_features]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=30), cat_features)
    ])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)

class_weights = {'Slight': 1.0, 'Serious': 3.0, 'Fatal': 10.0}

clf_model = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=100,
    reg_alpha=0.1,
    reg_lambda=0.1,
    class_weight=class_weights,
    random_state=42,
    verbose=-1
)

clf_model.fit(
    X_train_prep, y_train,
    eval_set=[(X_train_prep, y_train), (X_test_prep, y_test)],
    eval_names=['Train', 'Test'],
    eval_metric='multi_logloss',
    callbacks=[
        lgb.early_stopping(stopping_rounds=50, verbose=True),
        lgb.log_evaluation(period=100)
    ]
)

y_proba = clf_model.predict_proba(X_test_prep)
classes = clf_model.classes_

fatal_idx = list(classes).index('Fatal')
serious_idx = list(classes).index('Serious')
slight_idx = list(classes).index('Slight')

y_pred_custom = []
for probas in y_proba:
    if probas[fatal_idx] > 0.35:
        y_pred_custom.append('Fatal')
    elif probas[serious_idx] > 0.45:
        y_pred_custom.append('Serious')
    else:
        y_pred_custom.append('Slight')

y_pred_custom = np.array(y_pred_custom)

print("\n=== ОТЧЕТ ПО КЛАССИФИКАЦИИ (Кастомные пороги) ===")
print(classification_report(y_test, y_pred_custom))

print(f"\nЛучшая итерация: {clf_model.best_iteration_}")
print(f"Accuracy (с кастомными порогами): {accuracy_score(y_test, y_pred_custom):.4f}")

plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_custom)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes)
plt.title("Матрица ошибок (Кастомные пороги)")
plt.ylabel("Реальность")
plt.xlabel("Предсказание")
plt.tight_layout()
plt.show()

feature_names = preprocessor.get_feature_names_out()
importances = clf_model.feature_importances_

imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
imp_df = imp_df.sort_values(by="Importance", ascending=False).head(15)
imp_df["Feature"] = imp_df["Feature"].str.replace("num__", "").str.replace("cat__", "")

plt.figure(figsize=(10, 6))
sns.barplot(data=imp_df, x="Importance", y="Feature", palette="viridis")
plt.title("Топ-15 самых важных признаков для тяжести ДТП")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))
sns.countplot(data=df, y='Weather_Conditions', hue='Accident_Severity', palette="Set2")
plt.title("Влияние погоды на тяжесть ДТП")
plt.tight_layout()
plt.show()

joblib.dump(clf_model, "accident_severity_model.joblib")
joblib.dump(preprocessor, "accident_preprocessor.joblib")