"""
Train the baseline classifier and save it to model.joblib.

    python train.py
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import HIGH_COST_THRESHOLD_USD
from features import model_features

DATA_PATH = Path("data/member_summary.csv")

CATEGORICAL_FEATURES = ["age_bucket", "sex", "region"]

# The numeric features come from the feature audit in features.py, so changing a
# verdict there changes what the model trains on. The original list held every
# numeric column, including total_plan_paid_cents (which defines the label) and
# total_allowed_cents, both of which restate the outcome.
NUMERIC_FEATURES = [c for c in model_features() if c not in CATEGORICAL_FEATURES]
TARGET = "is_high_cost"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        print("data/member_summary.csv not found — generating synthetic data first.")
        from generate_claims_data import generate

        generate()
    return pd.read_csv(DATA_PATH)


def build_pipeline() -> Pipeline:
    """One-hot encode categoricals, scale numerics, then fit a class-weighted random forest."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",  # positives are rare; weight them up
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def main():
    df = load_data()
    print(f"High-cost threshold: ${HIGH_COST_THRESHOLD_USD:,} in plan-paid claims")
    print(f"Prevalence in this cohort: {100 * df[TARGET].mean():.1f}%")

    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE,stratify=y,random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("\n=== Test Set Results ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "High Cost"]))

    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    feature_names = pipeline["preprocessor"].get_feature_names_out()
    importances = pipeline["classifier"].feature_importances_
    order = np.argsort(importances)[::-1][:5]
    print("\nTop 5 features:")
    for i in order:
        print(f"  {feature_names[i]:35s} {importances[i]:.4f}")

    joblib.dump(pipeline, "model.joblib")
    print("\nModel saved to model.joblib")


if __name__ == "__main__":
    main()
