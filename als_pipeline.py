"""
An Optimized Machine Learning Framework for Early Detection of
Amyotrophic Lateral Sclerosis Using a Public Clinical Dataset

Dataset : Minsk2020 ALS acoustic dataset (n = 64, 131 acoustic features)

Pipeline (matches the Phase-I report):
  Stage 1  Model comparison - LogReg, Random Forest, SVM, KNN, each inside
           a leakage-safe Pipeline (StandardScaler -> RFE -> classifier),
           scored with repeated Stratified 5-fold CV (mean +/- std).
  Stage 2  Hyperparameter tuning of the best family (Random Forest) with
           GridSearchCV over class_weight, max_depth, n_estimators and the
           number of RFE-selected features.
  Stage 3  Final evaluation of the tuned model with repeated Stratified CV,
           then nested CV (tuning repeated inside every outer fold) for an
           unbiased estimate, plus hyperparameter and RFE-feature stability.
  Stage 4  Fit the final model on all 64 subjects and save it
           (als_rf_model.joblib) together with the selected features.
  Stage 5  RFE ranking, Random Forest feature importance and SHAP summary.

Outputs (all written to ./outputs):
  table_4_1_cv_roc_auc.csv          mean / std ROC-AUC per model
  table_4_4_model_comparison.csv    accuracy, precision, recall, F1, ROC-AUC
  fig_4_1_cv_roc_auc.png            ROC-AUC comparison bar chart
  best_params.json                  tuned Random Forest configuration
  final_model_cv_metrics.csv        tuned model, repeated CV metrics
  table_nested_vs_non_nested.csv    non-nested vs nested CV metrics
  nested_cv_fold_params.csv         params chosen in each outer fold
  table_rfe_selection_stability.csv how often each feature was selected
  table_4_2_rfe_ranking.csv         full RFE ranking (rank 1 = selected)
  table_4_3_feature_importance.csv  RF importance of selected features
  fig_4_2_feature_importance.png    feature importance chart
  fig_4_3_shap_summary.png          SHAP summary plot
  als_rf_model.joblib               trained final model (full pipeline)

Run in Google Colab:
  !pip install shap
  Upload Minsk2020_ALS_dataset.csv, then:  !python als_pipeline.py
"""

import json
import os
import warnings

warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
DATA_PATH = "Minsk2020_ALS_dataset.csv"
OUT_DIR = "outputs"
RANDOM_STATE = 42
N_SPLITS = 5          # 5-fold stratified CV
N_REPEATS = 10        # repeated 10 times with different shuffles
N_FEATURES = 10       # RFE features used in the Stage 1 comparison
N_JOBS = -1

SCORING = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1",
    "ROC-AUC": "roc_auc",
}

os.makedirs(OUT_DIR, exist_ok=True)


def out(name):
    return os.path.join(OUT_DIR, name)


# ----------------------------------------------------------------------
# 1. Load and prepare data
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
if df.shape[1] == 1:  # some copies of the file use ';' and decimal commas
    df = pd.read_csv(DATA_PATH, sep=";", decimal=",")

TARGET = "Diagnosis (ALS)"
y = df[TARGET].astype(int)
X = df.drop(columns=[c for c in ["ID", TARGET] if c in df.columns])

if not pd.api.types.is_numeric_dtype(X["Sex"]):
    X["Sex"] = X["Sex"].str.strip().str.upper().map({"F": 0, "M": 1})

X = X.apply(pd.to_numeric, errors="coerce")
if X.isna().any().any():
    raise ValueError("Non-numeric or missing values found in features.")

print(f"Dataset shape      : {df.shape}")
print(f"Features / samples : {X.shape[1]} / {X.shape[0]}")
print(f"Class counts       : Non-ALS={int((y == 0).sum())}, ALS={int((y == 1).sum())}")

rep_cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                 random_state=RANDOM_STATE)
tune_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                          random_state=RANDOM_STATE)


def make_pipeline(clf, n_features=N_FEATURES):
    """Scaler -> RFE -> classifier. RFE is refit inside every CV fold,
    so feature selection never sees the validation data."""
    rfe_base = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rfe", RFE(estimator=rfe_base, n_features_to_select=n_features, step=5)),
        ("clf", clf),
    ])


def summarise(cv_result):
    row = {}
    for metric in SCORING:
        scores = cv_result[f"test_{metric}"]
        row[f"{metric} Mean"] = scores.mean()
        row[f"{metric} Std"] = scores.std()
    return row


# ----------------------------------------------------------------------
# 2. Stage 1 - compare four models with repeated stratified CV
# ----------------------------------------------------------------------
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

print(f"\n=== Stage 1: {N_REPEATS}x repeated {N_SPLITS}-fold stratified CV ===")
comparison = {}
for name, clf in candidates.items():
    res = cross_validate(make_pipeline(clf), X, y, cv=rep_cv,
                         scoring=SCORING, n_jobs=N_JOBS, error_score="raise")
    comparison[name] = summarise(res)
    print(f"{name:<20} ROC-AUC = {comparison[name]['ROC-AUC Mean']:.3f} "
          f"+/- {comparison[name]['ROC-AUC Std']:.3f}")

comp_df = (pd.DataFrame(comparison).T
           .sort_values("ROC-AUC Mean", ascending=False))
comp_df.round(3).to_csv(out("table_4_4_model_comparison.csv"))
comp_df[["ROC-AUC Mean", "ROC-AUC Std"]].round(3).to_csv(out("table_4_1_cv_roc_auc.csv"))

print("\nModel comparison (Table 4.4):")
print(comp_df.round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(comp_df.index, comp_df["ROC-AUC Mean"], yerr=comp_df["ROC-AUC Std"],
       capsize=6, color=["#2E7D32" if i == 0 else "#90A4AE" for i in range(len(comp_df))])
for i, v in enumerate(comp_df["ROC-AUC Mean"]):
    ax.text(i, v / 2, f"{v:.3f}", ha="center", color="white", fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Mean ROC-AUC (+/- std)")
ax.set_title("Cross-Validation ROC-AUC Comparison")
plt.tight_layout()
plt.savefig(out("fig_4_1_cv_roc_auc.png"), dpi=200)
plt.close()

best_family = comp_df.index[0]
print(f"\nBest model family: {best_family}")

# ----------------------------------------------------------------------
# 3. Stage 2 - tune Random Forest (class_weight, max_depth,
#    n_estimators, number of RFE features)
# ----------------------------------------------------------------------
print("\n=== Stage 2: tuning Random Forest with GridSearchCV ===")
rf_pipe = make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE))
rf_grid = {
    "rfe__n_features_to_select": [10, 20],
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [3, 5, None],
    "clf__class_weight": [None, "balanced"],
}
grid = GridSearchCV(rf_pipe, rf_grid, cv=tune_cv, scoring="roc_auc",
                    n_jobs=N_JOBS, refit=True)
grid.fit(X, y)

best_params = {k: (v if v is not None else "None") for k, v in grid.best_params_.items()}
print(f"Best params      : {best_params}")
print(f"Tuning CV ROC-AUC: {grid.best_score_:.3f}")
with open(out("best_params.json"), "w") as f:
    json.dump({"best_params": best_params,
               "tuning_cv_roc_auc": round(float(grid.best_score_), 4)}, f, indent=2)

# ----------------------------------------------------------------------
# 4. Stage 3 - evaluate the tuned model with repeated stratified CV
#    (same protocol as Stage 1, so the numbers are comparable)
# ----------------------------------------------------------------------
print("\n=== Stage 3: tuned Random Forest, repeated stratified CV ===")
final_pipe = grid.best_estimator_
final_res = cross_validate(final_pipe, X, y, cv=rep_cv, scoring=SCORING,
                           n_jobs=N_JOBS)
final_metrics = pd.DataFrame([summarise(final_res)], index=["Tuned Random Forest"])
final_metrics.round(3).to_csv(out("final_model_cv_metrics.csv"))
print(final_metrics.round(3).T.to_string())
print("Note: hyperparameters were chosen on the same data, so these scores are\n"
      "slightly optimistic. The nested CV below gives the unbiased estimate.")

# ----------------------------------------------------------------------
# 4b. Nested cross-validation (Phase-II)
#     Outer loop: repeated stratified 5-fold CV, used only for scoring.
#     Inner loop: the full GridSearchCV, rerun from scratch inside every
#     outer training fold. The outer test fold is never seen by tuning or
#     feature selection, so this is an unbiased performance estimate.
# ----------------------------------------------------------------------
N_OUTER_REPEATS = 3
print(f"\n=== Nested CV: {N_OUTER_REPEATS}x repeated {N_SPLITS}-fold outer, "
      f"{N_SPLITS}-fold inner ===")
outer_cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_OUTER_REPEATS,
                                   random_state=RANDOM_STATE + 1)
inner_search = GridSearchCV(
    make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
    rf_grid, cv=tune_cv, scoring="roc_auc", n_jobs=1, refit=True,
)
nested_res = cross_validate(inner_search, X, y, cv=outer_cv, scoring=SCORING,
                            n_jobs=N_JOBS, return_estimator=True)

nested_metrics = pd.DataFrame([summarise(nested_res)],
                              index=["Random Forest (nested CV)"])
compare_bias = pd.concat([final_metrics, nested_metrics])
compare_bias.round(3).to_csv(out("table_nested_vs_non_nested.csv"))
print(compare_bias.round(3).T.to_string())

# How stable were the chosen hyperparameters across outer folds?
chosen = pd.DataFrame([
    {k: (v if v is not None else "None") for k, v in est.best_params_.items()}
    for est in nested_res["estimator"]
])
chosen.insert(0, "Outer fold", range(1, len(chosen) + 1))
chosen["Outer ROC-AUC"] = nested_res["test_ROC-AUC"].round(3)
chosen.to_csv(out("nested_cv_fold_params.csv"), index=False)
print("\nMost frequently selected configuration across outer folds:")
print(chosen.drop(columns=["Outer fold", "Outer ROC-AUC"])
      .astype(str).value_counts().head(3).to_string())

# How often was each feature selected across outer folds? (RFE stability)
feat_counts = pd.Series(0, index=X.columns)
for est in nested_res["estimator"]:
    support = est.best_estimator_.named_steps["rfe"].support_
    feat_counts[support] += 1
stability = (pd.DataFrame({
    "Feature": feat_counts.index,
    "Times selected": feat_counts.values,
    "Selection rate": (feat_counts.values / len(nested_res["estimator"])).round(3),
}).query("`Times selected` > 0").sort_values("Times selected", ascending=False))
stability.to_csv(out("table_rfe_selection_stability.csv"), index=False)
print("\nTop 10 most consistently selected features:")
print(stability.head(10).to_string(index=False))

# ----------------------------------------------------------------------
# 5. Stage 4 - final model on all subjects, saved to disk
# ----------------------------------------------------------------------
# grid.best_estimator_ is already refit on all 64 subjects.
final_model = grid.best_estimator_
rfe = final_model.named_steps["rfe"]
rf = final_model.named_steps["clf"]
selected = list(X.columns[rfe.support_])

joblib.dump({
    "model": final_model,
    "feature_columns": list(X.columns),
    "selected_features": selected,
    "best_params": best_params,
    "sex_encoding": {"F": 0, "M": 1},
}, out("als_rf_model.joblib"))
print(f"\nSaved final model -> {out('als_rf_model.joblib')}")

# ----------------------------------------------------------------------
# 6. Stage 5 - RFE ranking, feature importance, SHAP
# ----------------------------------------------------------------------
ranking = (pd.DataFrame({"Feature": X.columns, "RFE Ranking": rfe.ranking_})
           .assign(Selected=lambda d: np.where(d["RFE Ranking"] == 1, "Yes", "No"))
           .sort_values(["RFE Ranking", "Feature"]))
ranking.to_csv(out("table_4_2_rfe_ranking.csv"), index=False)

importance = (pd.DataFrame({"Feature": selected, "Importance": rf.feature_importances_})
              .sort_values("Importance", ascending=False))
importance.round(4).to_csv(out("table_4_3_feature_importance.csv"), index=False)

print(f"\nRFE selected {len(selected)} features:")
print(importance.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4.5))
imp_plot = importance.sort_values("Importance")
ax.barh(imp_plot["Feature"], imp_plot["Importance"], color="#2E7D32")
ax.set_xlabel("Random Forest feature importance")
ax.set_title("RFE-Selected Acoustic Feature Importance")
plt.tight_layout()
plt.savefig(out("fig_4_2_feature_importance.png"), dpi=200)
plt.close()

try:
    import shap

    X_sel = pd.DataFrame(
        rfe.transform(final_model.named_steps["scaler"].transform(X)),
        columns=selected,
    )
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_sel)

    # Handle both old (list per class) and new (3-D array) SHAP formats
    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif np.ndim(shap_values) == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    shap.summary_plot(sv, X_sel, show=False)
    plt.title("SHAP Summary - Tuned Random Forest (ALS class)")
    plt.tight_layout()
    plt.savefig(out("fig_4_3_shap_summary.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP plot -> {out('fig_4_3_shap_summary.png')}")
except ImportError:
    print("\n[SHAP not installed] Run: pip install shap  then re-run this script.")

print("\n===== DONE =====")
