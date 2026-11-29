"""Request and response contract for the API."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Generous ceiling on a member's yearly claim count. The training data tops out
# around 40; far beyond that the model is extrapolating and its probability
# means nothing, so refuse rather than answer.
MAX_CLAIMS = 200


class MemberFeatures(BaseModel):
    """One member's features, named to match the columns the model was trained on."""

    model_config = ConfigDict(extra="forbid")

    age_bucket: Literal["18-29", "30-39", "40-49", "50-59", "60-64"]
    sex: Literal["F", "M"]
    region: Literal["Midwest", "Northeast", "Southeast", "Southwest", "West"]
    total_claims: int = Field(ge=0, le=MAX_CLAIMS, description="Approved claims so far this plan year")
    specialty_drug_fills: int = Field(ge=0, le=MAX_CLAIMS, description="Approved specialty-drug fills")
    inpatient_claims: int = Field(ge=0, le=MAX_CLAIMS, description="Approved institutional (inpatient) claims")
    has_specialty_drug: bool

    @model_validator(mode="after")
    def check_consistency(self):
        # Cross-field rules that Field() alone cannot express. Raising here
        # turns into a 422 instead of a confident probability for nonsense.
        # Specialty fills are pharmacy claims and inpatient claims are
        # institutional, so the two never overlap and must fit inside the total.
        if self.inpatient_claims + self.specialty_drug_fills > self.total_claims:
            raise ValueError("inpatient_claims + specialty_drug_fills cannot exceed total_claims")
        if self.has_specialty_drug != (self.specialty_drug_fills > 0):
            raise ValueError("has_specialty_drug must be true exactly when specialty_drug_fills > 0")
        return self


class PredictionResponse(BaseModel):
    """The decision, its probability, and the dollar threshold it is relative to."""

    is_high_cost: bool
    probability: float = Field(ge=0.0, le=1.0)
    threshold_dollars: int
