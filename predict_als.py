"""
Predict ALS from acoustic features using the trained model
(outputs/als_rf_model.joblib, produced by als_pipeline.py).

Usage:
  python predict_als.py new_subjects.csv

The CSV must have the same feature columns as the Minsk2020 dataset
(ID and Diagnosis columns are ignored if present). Sex can be M/F or 1/0.
Writes predictions to predictions.csv and prints them.
"""

import sys

import joblib
import pandas as pd

MODEL_PATH = "outputs/als_rf_model.joblib"


def load_features(path, feature_columns, sex_encoding):
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=";", decimal=",")
    ids = df["ID"] if "ID" in df.columns else pd.Series(range(1, len(df) + 1), name="ID")

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing[:10]}"
                         f"{' ...' if len(missing) > 10 else ''}")

    X = df[feature_columns].copy()
    if not pd.api.types.is_numeric_dtype(X["Sex"]):
        X["Sex"] = X["Sex"].str.strip().str.upper().map(sex_encoding)
    return ids, X.apply(pd.to_numeric, errors="raise")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    bundle = joblib.load(MODEL_PATH)
    ids, X = load_features(sys.argv[1], bundle["feature_columns"], bundle["sex_encoding"])

    model = bundle["model"]
    proba = model.predict_proba(X)[:, 1]
    result = pd.DataFrame({
        "ID": ids.values,
        "ALS Probability": proba.round(3),
        "Prediction": ["ALS" if p >= 0.5 else "Non-ALS" for p in proba],
    })
    result.to_csv("predictions.csv", index=False)
    print(result.to_string(index=False))
    print("\nSaved: predictions.csv")
    print("Screening aid only, not a clinical diagnosis.")


if __name__ == "__main__":
    main()
