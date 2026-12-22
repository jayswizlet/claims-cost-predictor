# Healthcare Claims Cost Predictor

**Live API docs:** [claims-risk-api-mc0u.onrender.com/docs](https://claims-risk-api-mc0u.onrender.com/docs) (free tier — first request may take ~30s to wake up).

This project predicts which health plan members are likely to cost their plan more than $25,000 in a year, so a care management team can contact them. It trains a random forest on claims data, audits it for leakage and fairness, and serves it through a REST API.

All data is synthetic. The repo contains no patient information.

## Results

These numbers are for the default cohort (seed 4): 2,000 members, of whom 134 (6.7%) are high-cost.

**Model performance** (400 held-out members, 27 of them high-cost)

| Metric | Value |
|---|---|
| ROC-AUC | 0.937 |
| Average precision | 0.570 |
| Recall at 0.15 | 0.81 (22 of 27) |
| Precision at 0.15 | 0.35 (22 of 63 flagged) |

**Decision threshold: 0.15.** Each outreach is assumed to cost $250, and each high-cost member reached is assumed to save $4,000.

| Threshold | Flagged | High-cost found | Net value |
|---|---|---|---|
| 0.05 | 92 | 24 | $73,000 |
| 0.10 | 73 | 22 | $69,750 |
| **0.15** | **63** | **22** | **$72,250** |
| 0.20 | 55 | 20 | $66,250 |

A threshold of 0.05 nets $750 more but needs 29 more calls. Nurse time is limited, so the project uses 0.15.

**Fairness** (all 2,000 members, including training rows)

| Attribute | Lowest flag rate | Highest flag rate | Ratio | Four-fifths rule |
|---|---|---|---|---|
| Sex | 11.0% (M) | 11.7% (F) | 0.941 | Pass |
| Age | 5.4% (18-29) | 21.5% (60-64) | 0.250 | **Fail** |

Older members are flagged more often, and they are also high-cost more often: 10.7% of ages 60-64, against 2.5% of ages 18-29. Retraining without age and sex barely changes the age ratio (0.256).

## How it works

1. [`generate_claims_data.py`](generate_claims_data.py) creates members and claims from a fixed seed, then builds the table used for training.
2. [`features.py`](features.py) records which columns the model may use and why. It also rebuilds the member table from raw claims.
3. [`train.py`](train.py) fits the preprocessing and model as one pipeline and saves it to `model.joblib`.
4. [`evaluate.py`](evaluate.py) scores the held-out members and compares thresholds.
5. [`fairness.py`](fairness.py) compares flag and error rates by sex and age.
6. [`app/main.py`](app/main.py) loads the saved pipeline and serves predictions.

## Techniques worth noting

- **Leakage audit.** Every column in [`features.py`](features.py) has a verdict and a reason. Dollar totals are excluded because they restate the outcome. [`tests/test_leakage.py`](tests/test_leakage.py) checks both the feature list and the saved model.
- **Threshold chosen by dollar value.** [`evaluate.py`](evaluate.py) weighs outreach cost against savings instead of using the default 0.5.
- **Comparison without demographics.** [`fairness.py`](fairness.py) retrains the same pipeline without age and sex to see whether removing them closes the gap.
- **One saved pipeline.** Encoding, scaling and the model are saved together as a scikit-learn [`Pipeline`](https://scikit-learn.org/stable/modules/compose.html), so training and the API prepare data the same way.
- **Checks across fields.** [`app/schemas.py`](app/schemas.py) uses Pydantic [model validators](https://docs.pydantic.dev/latest/concepts/validators/) to reject impossible members, such as one with more inpatient claims than total claims.
- **Reproducible data.** Even the member IDs come from the seeded random generator, so the same seed gives the same dataset.

## Main libraries

- [scikit-learn](https://scikit-learn.org/): preprocessing, the random forest and metrics
- [FastAPI](https://fastapi.tiangolo.com/): the API and its interactive docs
- [Pydantic](https://docs.pydantic.dev/): request validation
- [joblib](https://joblib.readthedocs.io/): saving and loading the model
- [pytest](https://docs.pytest.org/): tests, run by [GitHub Actions](.github/workflows/tests.yml) on each push and pull request

## Project structure

```text
.
├── .github/workflows/
├── app/
├── notebooks/
├── tests/
├── data/                     # generated, gitignored
├── reports/                  # generated, gitignored
├── model.joblib              # generated, gitignored
├── check_env.py
├── config.py
├── evaluate.py
├── fairness.py
├── features.py
├── generate_claims_data.py
├── train.py
├── pytest.ini
├── render.yaml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

- [`app/`](app/): the API and its request and response schemas
- [`notebooks/`](notebooks/): exploratory analysis
- [`tests/`](tests/): tests for the data, features, leakage, model, metrics and API

[`render.yaml`](render.yaml) deploys the API to [Render](https://render.com/docs/blueprint-spec), which regenerates the data and retrains the model on each deploy.

## Quick start

You need Python 3.11.

```bash
git clone https://github.com/jayswizlet/claims-cost-predictor.git
cd claims-cost-predictor
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

python generate_claims_data.py
python train.py
python evaluate.py
python fairness.py
pytest
```

Start the API:

```bash
uvicorn app.main:app --port 8000
```

In another terminal, send a request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age_bucket": "50-59",
    "sex": "F",
    "region": "Northeast",
    "total_claims": 18,
    "specialty_drug_fills": 2,
    "inpatient_claims": 1,
    "has_specialty_drug": true
  }'
```

Response:

```json
{"is_high_cost": true, "probability": 0.3167, "threshold_dollars": 25000}
```

Interactive docs are at `http://localhost:8000/docs`. To use a different cohort, set `STUDENT_SEED`, then regenerate the data and retrain.

## Limitations

- **Synthetic data.** The results show how the method works, not how it would perform on real members.
- **Same-year features.** Claim counts cover the same full year as the cost being predicted. A real early-warning model would need earlier data to predict a later period.
- **Small holdout.** It has only 27 high-cost members, so one or two predictions can noticeably change the results. The threshold was also chosen on this data, so its net value is probably optimistic.
- **Limited fairness evidence.** The audit includes training rows. The holdout has no high-cost members under 40, so it can't show how often the model misses them.
- **Assumed costs.** The $250 and $4,000 figures are rough estimates.
