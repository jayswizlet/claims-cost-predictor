"""
Build the member-level feature table from claims and audit each column for leakage.

Keeps approved claims, aggregates them to one row per member, adds the
is_high_cost label and writes data/member_features.csv.

    python features.py
"""

import pandas as pd
from pathlib import Path

from config import HIGH_COST_THRESHOLD_CENTS, HIGH_COST_THRESHOLD_USD

MEMBERS_PATH = Path("data/members.csv")
CLAIMS_PATH = Path("data/claims.csv")
OUT_PATH = Path("data/member_features.csv")

# Every non-identifier column in the feature table, classified in FEATURE_AUDIT.
AUDITABLE_COLUMNS = [
    "age_bucket",
    "sex",
    "region",
    "total_claims",
    "medical_claims",
    "pharmacy_claims",
    "specialty_drug_fills",
    "total_billed_cents",
    "total_allowed_cents",
    "total_plan_paid_cents",
    "total_oop_cents",
    "unique_diagnosis_codes",
    "inpatient_claims",
    "has_specialty_drug",
    "is_high_cost",
]

VALID_VERDICTS = ("safe", "leaky", "debatable", "not_a_feature")

# Verdict and justification for each column, judged by one question: "On the day
# I need this prediction, do I already know this number?"
#   "safe"           observable at prediction time
#   "leaky"          a restatement of the outcome
#   "debatable"      observable in principle, but arguably inside the outcome window
#   "not_a_feature"  real column, but not a model input
FEATURE_AUDIT: dict[str, tuple[str, str]] = {
    "age_bucket": ("safe", "Part of the client data, precursor information to be a client. Known at enrollment before the year begins"),
    "sex": ("safe", "Part of the client data, precursor information to be a client. Known at enrollment before the year begins"),
    "region": ("safe", "Part of the client data, precursor information to be a client. Known at enrollment before the year begins"),
    "total_claims": ("debatable", "would have partially filled information for the year, doesn't exactly restate the outcome, so on prediction day, there would be a gap from now til the EOY. However I would include it because it could be a strong pattern/signal of someone how is higher risk when the data is avaiable."),
    "medical_claims": ("debatable", "similarly to total_claims, there still lies a gap from prediction day to EOY, where we won't know the full count til EOY, thus can be excluded because it'll be a subset of total_claims (tells which of claim is in pharmacy or not) and we would lean toward using total claims (so it would be a bit leaky/double count)"),
    "pharmacy_claims": ("debatable", "similarly to total_claims, there still lies a gap from prediction day to EOY, where we won't know the full count til EOY, thus can be excluded because it'll be a subset of total_claims (tells which of claim is in pharmacy or not) and we would lean toward using total claims (so it would be a bit leaky/double count)"),
    "specialty_drug_fills": ("debatable", "would lean toward using because specialty drugs would be more expensive than a normal medication, thus could be an indicator of potential high cost individuals due to their medication"),
    "total_billed_cents": ("leaky", "Directly the plan paid by the members themselves -> could be a restatement of the outcome of the cost of the individual"),
    "total_allowed_cents": ("leaky", "Directly the plan paid by the members themselves -> could be a restatement of the outcome of the cost of the individua"),
    "total_plan_paid_cents": ("leaky", "Directly the plan paid by the members themselves -> could be a restatement of the outcome of the cost of the individua"),
    "total_oop_cents": ("leaky", "Directly the plan paid by the members themselves -> could be a restatement of the outcome of the cost of the individua"),
    "unique_diagnosis_codes": ("debatable", "could be a signal for their health condition, however it only shows what has been seen this year. Last year's data should be a stronger signal. Would lean toward excluding in the model, as it doesn't entirely give a strong signal for our model due the possibility of incomplete the weight of each possible diagnosis (not all codes are weighted equally) "),
    "inpatient_claims": ("debatable", "would be good to use, as inpatient care (i.e hospital visits) are generally high-cost and thus having a count of these claims is a strong signal we can use for the model"),
    "has_specialty_drug": ("debatable", "modeled as a boolean value, specialty drugs is generally more expensive thus could be a useful signal for an individual being more expensive"),
    "is_high_cost": ("not_a_feature", "this is the label we are trying to predict; it can't be known on prediction day, so it can never be an input."),
}


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the members and claims tables, generating them if missing."""
    if not CLAIMS_PATH.exists() or not MEMBERS_PATH.exists():
        print("Source CSVs not found — running the generator first.")
        from generate_claims_data import generate

        generate()
    return pd.read_csv(MEMBERS_PATH), pd.read_csv(CLAIMS_PATH)


def approved_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Keep only approved claims; denied claims were never paid by the plan."""
    approvedClaims = claims[claims["adjudication_status"] == "approved"]
    return approvedClaims


def build_member_features(members: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate claims to one row per member, merged onto `members`.

    Members with no approved claims keep a row, with zero counts and amounts.
    """
    groupedClaims = claims.groupby("member_id").agg(total_claims=("claim_id", "count"), total_billed_cents=("billed_cents", "sum")
                                                    ,total_allowed_cents=("allowed_cents", "sum"), total_plan_paid_cents=("plan_paid_cents", "sum")
                                                    ,total_oop_cents=("out_of_pocket_cents", "sum"), medical_claims=("is_pharmacy", lambda a: (a == False).sum())
                                                    ,pharmacy_claims=("is_pharmacy", lambda b: (b == True).sum()), specialty_drug_fills=("is_specialty_drug", lambda c: (c == True).sum())
                                                    ,has_specialty_drug=("is_specialty_drug", lambda d: d.any()), inpatient_claims=("claim_type", lambda e: (e == "Institutional").sum())
                                                    ,unique_diagnosis_codes=("diagnosis_code", lambda f: f[f != ""].nunique()))
    groupedClaims = groupedClaims.reset_index()
    groupedMembers = members.merge(groupedClaims, on="member_id", how="left")
    count_and_money = [
    "total_claims", "medical_claims", "pharmacy_claims", "specialty_drug_fills",
    "inpatient_claims", "unique_diagnosis_codes",
    "total_billed_cents", "total_allowed_cents", "total_plan_paid_cents", "total_oop_cents",
    ]
    groupedMembers[count_and_money] = groupedMembers[count_and_money].fillna(0).astype(int)
    groupedMembers["has_specialty_drug"] = groupedMembers["has_specialty_drug"].fillna(False).astype(bool)
    return groupedMembers


def add_label(features: pd.DataFrame) -> pd.DataFrame:
    """Add is_high_cost (0/1): plan-paid total over the threshold, in cents."""
    features["is_high_cost"] = (features["total_plan_paid_cents"] > HIGH_COST_THRESHOLD_CENTS).astype(int)
    return features


def model_features() -> list[str]:
    """Columns the model trains on: every "safe" column plus the accepted debatable ones."""
    debatableAccepted = ["total_claims", "specialty_drug_fills", "inpatient_claims", "has_specialty_drug"]
    featureList = [] + debatableAccepted
    for features in FEATURE_AUDIT:
        if FEATURE_AUDIT[features][0] == "safe":
            featureList.append(features)
    return featureList


def print_audit() -> None:
    print(f"\n=== Feature audit (threshold ${HIGH_COST_THRESHOLD_USD:,}) ===")
    for col in AUDITABLE_COLUMNS:
        verdict, why = FEATURE_AUDIT.get(col, ("MISSING", ""))
        print(f"  {col:24s} {verdict:14s} {why}")


def main() -> None:
    members, claims = load_raw()
    features = add_label(build_member_features(members, approved_claims(claims)))

    OUT_PATH.parent.mkdir(exist_ok=True)
    features.to_csv(OUT_PATH, index=False)

    print(f"Wrote {len(features)} member rows to {OUT_PATH}")
    print(f"High-cost prevalence: {100 * features['is_high_cost'].mean():.1f}%")
    print_audit()
    print(f"\nTraining on {len(model_features())} features: {model_features()}")


if __name__ == "__main__":
    main()
