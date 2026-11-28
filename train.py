"""Train, evaluate and save the model. Uses sklearn's built-in breast cancer data so it runs
immediately. To use your own dataset, replace the load section with pd.read_csv(...)
and set TARGET."""
import joblib, pandas as pd, numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# EDA quick checks
print("Shape:", X.shape, "| class balance:\n", y.value_counts(normalize=True).round(3))
print("Missing values:", int(X.isna().sum().sum()))

# Compare models with 5-fold cross-validation
models = {
    "LogReg": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=1000))]),
    "SVM": Pipeline([("s", StandardScaler()), ("m", SVC(probability=True))]),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
}
for name, m in models.items():
    s = cross_val_score(m, X_tr, y_tr, cv=5, scoring="accuracy")
    print(f"{name}: CV acc {s.mean():.3f} +/- {s.std():.3f}")

# Hyperparameter tuning on the best candidate (XGBoost here)
grid = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42),
    {"max_depth": [2, 3, 4], "n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
     "subsample": [0.8, 1.0]}, cv=5, scoring="accuracy", n_jobs=1)
grid.fit(X_tr, y_tr)
best = grid.best_estimator_
print("Best params:", grid.best_params_)

# Overfitting check: report the train-test gap
tr_acc, te_acc = accuracy_score(y_tr, best.predict(X_tr)), accuracy_score(y_te, best.predict(X_te))
print(f"Train acc {tr_acc:.3f} | Test acc {te_acc:.3f} | Gap {100*(tr_acc-te_acc):.1f} pts")
print(classification_report(y_te, best.predict(X_te)))
print("Confusion matrix:\n", confusion_matrix(y_te, best.predict(X_te)))
print("Recall (catching disease cases):", round(recall_score(y_te, best.predict(X_te), pos_label=0), 3))

joblib.dump({"model": best, "features": list(X.columns),
             "means": X.mean().to_dict(), "mins": X.min().to_dict(), "maxs": X.max().to_dict()},
            "model.joblib")
print("Saved model.joblib")
