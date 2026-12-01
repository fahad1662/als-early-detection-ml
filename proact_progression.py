"""
ALS Progression Prediction - PRO-ACT database (Phase-II extension)

Task   : predict whether a patient will be a FAST or SLOW progressor,
         using only data from the first 3 months of their trial.
Target : ALSFRS(-R) slope (points per month) between month 3 and month 12.
         Patients with a slope below the cohort median = fast progressor (1).
Model  : same framework as als_pipeline.py
         (impute -> scale -> RFE -> Random Forest, repeated stratified CV,
         GridSearchCV tuning, nested CV, SHAP).

Files expected in ./proact (names as downloaded from PRO-ACT; rename if needed):
  PROACT_ALSFRS.csv            required
  PROACT_DEMOGRAPHICS.csv      optional
  PROACT_ALSHISTORY.csv        optional
  PROACT_FVC.csv               optional
  PROACT_VITALSIGNS.csv        optional
  PROACT_RILUZOLE.csv          optional
Edit FILES below if your file names differ.

Run in Colab:
  !pip install shap
  !python proact_progression.py
Outputs go to ./outputs_proact
"""

import json
import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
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
DATA_DIR = "proact"
OUT_DIR = "outputs_proact"
FILES = {
    "alsfrs": "PROACT_ALSFRS.csv",
    "demo": "PROACT_DEMOGRAPHICS.csv",
    "history": "PROACT_ALSHISTORY.csv",
    "fvc": "PROACT_FVC.csv",
    "vitals": "PROACT_VITALSIGNS.csv",
    "riluzole": "PROACT_RILUZOLE.csv",
}
BASELINE_END = 91        # days: features use visits on days 0..91
TARGET_END = 365         # days: slope measured on visits on days 92..365
MIN_TARGET_VISITS = 2
RANDOM_STATE = 42
N_SPLITS, N_REPEATS, N_OUTER_REPEATS = 5, 5, 2
N_JOBS = -1
SCORING = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
           "F1": "f1", "ROC-AUC": "roc_auc"}

os.makedirs(OUT_DIR, exist_ok=True)
out = lambda name: os.path.join(OUT_DIR, name)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def read(key, required=False):
    path = os.path.join(DATA_DIR, FILES[key])
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"Required file not found: {path}")
        print(f"  [skip] {path} not found")
        return None
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    print(f"  loaded {path}: {df.shape}")
    return df


def col(df, *candidates, required=True):
    """Find a column by exact name or case-insensitive match."""
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        raise KeyError(f"None of {candidates} found. Columns: {list(df.columns)}")
    return None


def delta_col(df):
    """PRO-ACT stores visit time as '<Form>_Delta' (days from trial start)."""
    for c in df.columns:
        if c.lower().endswith("_delta") and "onset" not in c.lower() \
                and "diagnosis" not in c.lower():
            return c
    raise KeyError(f"No *_Delta column. Columns: {list(df.columns)}")


def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def slope_per_month(g, tcol, vcol):
    g = g.dropna(subset=[tcol, vcol])
    if len(g) < 2 or g[tcol].nunique() < 2:
        return np.nan
    return np.polyfit(g[tcol] / 30.44, g[vcol], 1)[0]


def baseline_numeric(df, sid, cols, name):
    """First value in the baseline window for each numeric column."""
    t = delta_col(df)
    d = df[[sid, t] + cols].copy()
    d[t] = to_num(d[t])
    for c in cols:
        d[c] = to_num(d[c])
    d = d[(d[t] >= 0) & (d[t] <= BASELINE_END)].sort_values([sid, t])
    first = d.groupby(sid)[cols].first()
    first.columns = [f"{name}_{c}" for c in cols]
    return first


# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
print("Loading PRO-ACT files...")
alsfrs = read("alsfrs", required=True)
SID = col(alsfrs, "subject_id", "SubjectID", "subject id")
T = delta_col(alsfrs)
alsfrs[T] = to_num(alsfrs[T])

# Prefer the revised scale (ALSFRS-R, 0-48); fall back to original (0-40)
total_col = col(alsfrs, "ALSFRS_R_Total", required=False)
if total_col and alsfrs[total_col].notna().sum() > 0.5 * len(alsfrs):
    scale = "ALSFRS-R"
else:
    total_col = col(alsfrs, "ALSFRS_Total")
    scale = "ALSFRS"
alsfrs[total_col] = to_num(alsfrs[total_col])
alsfrs = alsfrs.dropna(subset=[T, total_col])
print(f"Using {scale} total score: column '{total_col}'")

# Bulbar items (speech, salivation, swallowing): link to the voice work
bulbar_items = [c for c in [col(alsfrs, n, required=False)
                            for n in ("Q1_Speech", "Q2_Salivation", "Q3_Swallowing")] if c]
for c in bulbar_items:
    alsfrs[c] = to_num(alsfrs[c])

# ----------------------------------------------------------------------
# 2. Build target: slope between month 3 and month 12
# ----------------------------------------------------------------------
target_window = alsfrs[(alsfrs[T] > BASELINE_END) & (alsfrs[T] <= TARGET_END)]
counts = target_window.groupby(SID).size()
eligible = counts[counts >= MIN_TARGET_VISITS].index
target_slope = (target_window[target_window[SID].isin(eligible)]
                .groupby(SID).apply(lambda g: slope_per_month(g, T, total_col))
                .dropna().rename("target_slope"))

# ----------------------------------------------------------------------
# 3. Build features from the first 3 months only
# ----------------------------------------------------------------------
base = alsfrs[(alsfrs[T] >= 0) & (alsfrs[T] <= BASELINE_END)].sort_values([SID, T])
grp = base.groupby(SID)
feats = pd.DataFrame({
    "alsfrs_first": grp[total_col].first(),
    "alsfrs_last": grp[total_col].last(),
    "alsfrs_mean": grp[total_col].mean(),
    "alsfrs_min": grp[total_col].min(),
    "alsfrs_baseline_slope": grp.apply(lambda g: slope_per_month(g, T, total_col)),
    "n_baseline_visits": grp.size(),
})
if bulbar_items:
    bulbar = base.assign(bulbar=base[bulbar_items].sum(axis=1, min_count=1))
    feats["bulbar_subscore_first"] = bulbar.groupby(SID)["bulbar"].first()
    for c in bulbar_items:
        feats[f"{c}_first"] = grp[c].first()

# Demographics
demo = read("demo")
if demo is not None:
    sid_d = col(demo, SID)
    age = col(demo, "Age", required=False)
    sex = col(demo, "Sex", "Gender", required=False)
    d = demo[[sid_d]].copy()
    if age:
        d["age"] = to_num(demo[age])
    if sex:
        d["sex_male"] = demo[sex].astype(str).str.strip().str.lower() \
            .map({"male": 1, "m": 1, "1": 1, "female": 0, "f": 0, "2": 0})
    feats = feats.join(d.drop_duplicates(sid_d).set_index(sid_d), how="left")

# ALS history: onset site and time since onset / diagnosis
hist = read("history")
if hist is not None:
    sid_h = col(hist, SID)
    h = pd.DataFrame(index=hist[sid_h].drop_duplicates())
    onset = col(hist, "Onset_Delta", required=False)
    diag = col(hist, "Diagnosis_Delta", required=False)
    site = col(hist, "Site_of_Onset", "Site_of_Onset___Bulbar", required=False)
    hg = hist.groupby(sid_h)
    if onset:
        h["months_since_onset"] = -to_num(hist[onset]).groupby(hist[sid_h]).min() / 30.44
    if diag:
        h["months_since_diagnosis"] = -to_num(hist[diag]).groupby(hist[sid_h]).min() / 30.44
    if site:
        s = hist[site].astype(str).str.lower()
        h["bulbar_onset"] = (s.str.contains("bulbar") | (s == "1")) \
            .groupby(hist[sid_h]).max().astype(float)
    feats = feats.join(h, how="left")
    if "months_since_onset" in feats and "alsfrs_first" in feats:
        max_score = 48 if scale == "ALSFRS-R" else 40
        # Pre-trial progression rate: points lost per month since symptom onset
        feats["pre_slope"] = (max_score - feats["alsfrs_first"]) / \
            feats["months_since_onset"].where(feats["months_since_onset"] > 0)

# FVC
fvc = read("fvc")
if fvc is not None:
    sid_f = col(fvc, SID)
    cols = [c for c in [col(fvc, "pct_of_Normal_Trial_1", required=False),
                        col(fvc, "Subject_Liters_Trial_1", required=False)] if c]
    if cols:
        feats = feats.join(baseline_numeric(fvc.rename(columns={sid_f: SID}),
                                            SID, cols, "fvc"), how="left")

# Vital signs
vit = read("vitals")
if vit is not None:
    sid_v = col(vit, SID)
    cols = [c for c in [col(vit, n, required=False) for n in
                        ("Weight", "BMI", "Pulse", "Respiratory_Rate",
                         "Blood_Pressure_Systolic", "Blood_Pressure_Diastolic")] if c]
    if cols:
        feats = feats.join(baseline_numeric(vit.rename(columns={sid_v: SID}),
                                            SID, cols, "vital"), how="left")

# Riluzole
ril = read("riluzole")
if ril is not None:
    sid_r = col(ril, SID)
    used = col(ril, "Subject_used_Riluzole", required=False)
    if used:
        r = ril[[sid_r, used]].drop_duplicates(sid_r).set_index(sid_r)
        feats["riluzole"] = r[used].astype(str).str.lower() \
            .map({"yes": 1, "1": 1, "true": 1, "no": 0, "0": 0, "false": 0})

# ----------------------------------------------------------------------
# 4. Final modelling table
# ----------------------------------------------------------------------
data = feats.join(target_slope, how="inner")
data = data[data["n_baseline_visits"] >= 1]
# Drop features that are missing for more than half of the patients
keep = [c for c in data.columns if c != "target_slope" and data[c].notna().mean() >= 0.5]
dropped = [c for c in data.columns if c not in keep + ["target_slope"]]
if dropped:
    print(f"Dropped (>50% missing): {dropped}")

threshold = data["target_slope"].median()
y = (data["target_slope"] < threshold).astype(int)   # 1 = fast progressor
X = data[keep]

summary = {
    "scale": scale,
    "patients": int(len(data)),
    "features": int(X.shape[1]),
    "fast_threshold_points_per_month": round(float(threshold), 3),
    "fast": int(y.sum()), "slow": int((1 - y).sum()),
    "target_slope_mean": round(float(data["target_slope"].mean()), 3),
    "target_slope_std": round(float(data["target_slope"].std()), 3),
}
print("\nCohort summary:", json.dumps(summary, indent=2))
data.to_csv(out("modelling_table.csv"))
X.describe().T.round(3).to_csv(out("feature_summary.csv"))

if len(data) < 50:
    raise SystemExit("Too few eligible patients - check file names and columns.")

# ----------------------------------------------------------------------
# 5. Model comparison (repeated stratified CV)
# ----------------------------------------------------------------------
n_feat = X.shape[1]
rfe_default = max(3, min(10, n_feat // 2))


def make_pipeline(clf, n_features=rfe_default):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("rfe", RFE(LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
                    n_features_to_select=n_features)),
        ("clf", clf),
    ])


def summarise(res):
    row = {}
    for m in SCORING:
        row[f"{m} Mean"] = res[f"test_{m}"].mean()
        row[f"{m} Std"] = res[f"test_{m}"].std()
    return row


rep_cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                 random_state=RANDOM_STATE)
tune_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

candidates = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM": SVC(probability=True, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=15),
}
print(f"\n=== Model comparison: {N_REPEATS}x repeated {N_SPLITS}-fold CV ===")
comparison = {}
for name, clf in candidates.items():
    res = cross_validate(make_pipeline(clf), X, y, cv=rep_cv,
                         scoring=SCORING, n_jobs=N_JOBS)
    comparison[name] = summarise(res)
    print(f"{name:<20} ROC-AUC = {comparison[name]['ROC-AUC Mean']:.3f} "
          f"+/- {comparison[name]['ROC-AUC Std']:.3f}")
comp_df = pd.DataFrame(comparison).T.sort_values("ROC-AUC Mean", ascending=False)
comp_df.round(3).to_csv(out("table_model_comparison.csv"))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(comp_df.index, comp_df["ROC-AUC Mean"], yerr=comp_df["ROC-AUC Std"], capsize=6,
       color=["#2E7D32" if i == 0 else "#90A4AE" for i in range(len(comp_df))])
for i, v in enumerate(comp_df["ROC-AUC Mean"]):
    ax.text(i, v / 2, f"{v:.3f}", ha="center", color="white", fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Mean ROC-AUC (+/- std)")
ax.set_title("PRO-ACT: Fast vs Slow Progressor - Model Comparison")
plt.tight_layout()
plt.savefig(out("fig_model_comparison.png"), dpi=200)
plt.close()

# ----------------------------------------------------------------------
# 6. Tune Random Forest + nested CV
# ----------------------------------------------------------------------
feat_options = sorted({max(3, n_feat // 3), rfe_default, n_feat})
rf_grid = {
    "rfe__n_features_to_select": feat_options,
    "clf__n_estimators": [200],
    "clf__max_depth": [5, 10, None],
    "clf__min_samples_leaf": [1, 5],
    "clf__class_weight": [None, "balanced"],
}
print("\n=== Tuning Random Forest ===")
grid = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
                    rf_grid, cv=tune_cv, scoring="roc_auc", n_jobs=N_JOBS)
grid.fit(X, y)
best_params = {k: (v if v is not None else "None") for k, v in grid.best_params_.items()}
print(f"Best params: {best_params}  (tuning ROC-AUC {grid.best_score_:.3f})")

print(f"\n=== Nested CV: {N_OUTER_REPEATS}x repeated {N_SPLITS}-fold outer ===")
inner = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
                     rf_grid, cv=tune_cv, scoring="roc_auc", n_jobs=1)
outer_cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_OUTER_REPEATS,
                                   random_state=RANDOM_STATE + 1)
nested = cross_validate(inner, X, y, cv=outer_cv, scoring=SCORING, n_jobs=N_JOBS)
nested_df = pd.DataFrame([summarise(nested)], index=["Random Forest (nested CV)"])
nested_df.round(3).to_csv(out("table_nested_cv.csv"))
print(nested_df.round(3).T.to_string())

with open(out("summary.json"), "w") as f:
    json.dump({**summary, "best_params": best_params,
               "tuning_cv_roc_auc": round(float(grid.best_score_), 4),
               "nested_cv_roc_auc_mean": round(float(nested["test_ROC-AUC"].mean()), 4),
               "nested_cv_roc_auc_std": round(float(nested["test_ROC-AUC"].std()), 4)},
              f, indent=2)

# ----------------------------------------------------------------------
# 7. Feature importance + SHAP on the final model
# ----------------------------------------------------------------------
final = grid.best_estimator_
rfe = final.named_steps["rfe"]
rf = final.named_steps["clf"]
selected = list(X.columns[rfe.support_])
importance = (pd.DataFrame({"Feature": selected, "Importance": rf.feature_importances_})
              .sort_values("Importance", ascending=False))
importance.round(4).to_csv(out("table_feature_importance.csv"), index=False)
print("\nSelected features by importance:")
print(importance.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 0.4 * len(selected) + 1.5))
imp = importance.sort_values("Importance")
ax.barh(imp["Feature"], imp["Importance"], color="#2E7D32")
ax.set_xlabel("Random Forest feature importance")
ax.set_title("PRO-ACT: Predictors of Fast Progression")
plt.tight_layout()
plt.savefig(out("fig_feature_importance.png"), dpi=200)
plt.close()

try:
    import shap
    Xt = final.named_steps["scaler"].transform(final.named_steps["imputer"].transform(X))
    X_sel = pd.DataFrame(rfe.transform(Xt), columns=selected)
    sv = shap.TreeExplainer(rf).shap_values(X_sel)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    shap.summary_plot(sv, X_sel, show=False)
    plt.title("SHAP Summary - Fast Progressor class")
    plt.tight_layout()
    plt.savefig(out("fig_shap_summary.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP plot -> {out('fig_shap_summary.png')}")
except ImportError:
    print("[SHAP not installed] Run: pip install shap")

print("\n===== DONE =====")
