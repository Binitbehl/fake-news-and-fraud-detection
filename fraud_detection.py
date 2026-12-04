"""Project 10: Fraud Detection System (SMOTE + Random Forest / Logistic Regression / Isolation Forest)."""
import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up window
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, average_precision_score,
                             classification_report, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load data
df = pd.read_csv("creditcard.csv").drop_duplicates()
print("Shape:", df.shape)
print(df["Class"].value_counts())

X = df.drop(columns="Class")
y = df["Class"].astype(int)

# 2. Split BEFORE SMOTE, so the test data stays real
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

results = {}


def report(name, pred, score):
    results[name] = {"F1": f1_score(y_test, pred),
                     "ROC-AUC": roc_auc_score(y_test, score),
                     "PR-AUC": average_precision_score(y_test, score)}
    print(f"\n=== {name} ===")
    print(classification_report(y_test, pred, target_names=["Normal", "Fraud"], digits=4))


# 3. Supervised models with SMOTE
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
}
fitted = {}
for name, clf in models.items():
    print(f"\nTraining {name} (this can take a few minutes)...")
    pipe = Pipeline([("scale", StandardScaler()),
                     ("smote", SMOTE(sampling_strategy=0.1, random_state=42)),
                     ("clf", clf)])
    pipe.fit(X_train, y_train)
    report(name, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1])
    fitted[name] = pipe

# 4. Anomaly detection: Isolation Forest (does not use labels to train)
iso = IsolationForest(n_estimators=200, contamination=float(y_train.mean()), random_state=42)
iso.fit(X_train)
report("Isolation Forest", (iso.predict(X_test) == -1).astype(int), -iso.score_samples(X_test))

# 5. Compare and save
table = pd.DataFrame(results).T.round(4)
print("\n", table)
table.to_csv("fraud_model_comparison.csv")

best = max(fitted, key=lambda n: results[n]["F1"])
ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test, display_labels=["Normal", "Fraud"])
plt.title(best)
plt.savefig("fraud_confusion_matrix.png", bbox_inches="tight")

ax = plt.figure().gca()
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
plt.title("ROC curve")
plt.savefig("fraud_roc_curve.png", bbox_inches="tight")

joblib.dump(fitted[best], "fraud_model.pkl")
print("\nBest model:", best)
