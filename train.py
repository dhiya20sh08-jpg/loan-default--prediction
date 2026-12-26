import json, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn import metrics as m
from xgboost import XGBClassifier
from preprocess import load, add_features, IQRCapper

X, y = load("data/data_for_training.csv")
print("Rows:", len(X), "| Features:", list(X.columns), "| Default rate:", round(y.mean(), 3))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), IQRCapper(), StandardScaler()),
     sel(dtype_include="number")),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), sel(dtype_exclude="number"))],
    sparse_threshold=0)

models = {
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
        min_samples_leaf=2, class_weight="balanced", random_state=42),
    "xgboost": XGBClassifier(n_estimators=200, max_depth=10, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(), random_state=42)}

results, fitted = {}, {}
_, ax = plt.subplots(figsize=(6, 5))
for name, clf in models.items():
    pipe = Pipeline([("features", FunctionTransformer(add_features)), ("prep", prep),
                     ("smote", SMOTE(random_state=42)), ("model", clf)])
    cv = cross_val_score(pipe, Xtr, ytr, scoring="roc_auc",
                         cv=StratifiedKFold(3, shuffle=True, random_state=42))
    pipe.fit(Xtr, ytr)
    pred, prob = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
    results[name] = {"accuracy": m.accuracy_score(yte, pred), "precision": m.precision_score(yte, pred),
        "recall": m.recall_score(yte, pred), "f1": m.f1_score(yte, pred),
        "roc_auc": m.roc_auc_score(yte, prob), "cv_auc_mean": cv.mean(), "cv_auc_std": cv.std()}
    fitted[name] = pipe
    joblib.dump(pipe, f"models/{name}.pkl")
    m.RocCurveDisplay.from_predictions(yte, prob, ax=ax, name=name)
    print(name, "\n", m.classification_report(yte, pred))
    f, a = plt.subplots()
    sns.heatmap(m.confusion_matrix(yte, pred), annot=True, fmt="d", cmap="Blues", ax=a)
    a.set(title=name, xlabel="Predicted", ylabel="Actual")
    f.savefig(f"outputs/charts/cm_{name}.png", dpi=200)
ax.figure.savefig("outputs/charts/roc_curves.png", dpi=200)

table = pd.DataFrame(results).T
print(table.round(4))
table[["accuracy", "precision", "recall", "f1", "roc_auc"]].T.plot.bar(title="Model comparison")
plt.tight_layout(); plt.savefig("outputs/charts/comparison.png", dpi=200)
y.value_counts().sort_index().rename({0: "No default", 1: "Default"}).plot.pie(
    autopct="%1.1f%%", figsize=(5, 5), title="Target distribution", ylabel="")
plt.savefig("outputs/charts/target_pie.png", dpi=200)

# chosen by cross-validation, so the test set stays untouched for selection
best = table["cv_auc_mean"].idxmax()
joblib.dump({"pipeline": fitted[best], "name": best, "columns": list(X.columns),
             "medians": Xtr.median(numeric_only=True).to_dict()}, "models/best_model.pkl")
json.dump({"best": best, "models": results}, open("outputs/metrics.json", "w"), indent=2)
print("Best model:", best)
