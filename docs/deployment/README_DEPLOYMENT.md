# Group 22 — Deployment (M6)

Owner: MLOps / Deployment. Covers the live app, how to run and redeploy it, and
what the app may and may not be used for.

## 1. Live demo

| | |
|---|---|
| URL | https://group22-house-price.streamlit.app |
| Host | Streamlit Community Cloud, free tier |
| Source | `ruanwensheng/Introduction-to-BA---Group-22-house-price-prediction-`, branch `feature/deployment` |
| Entry point | `streamlit_app.py` |
| Python | 3.12 (set in the app's Advanced settings, not read from `.python-version`) |

The app sleeps after a period without traffic; the first request afterwards takes
30–60 seconds. Open it a few minutes before a demonstration.

Deployment runs from a **fork** because Streamlit Community Cloud requires GitHub
*admin* on the repository and a personal repository cannot grant admin to a
collaborator. `git push` is configured with two push URLs, so one push updates
both the team repository and the fork:

```powershell
git remote -v        # one fetch line, two push lines
```

## 2. What the app does

```
sidebar input ──► layer 2 validate ──► layer 3 predict ──► layer 4 explain
                        │                                  layer 5 log
                        └── errors stop here
```

| Layer | File | Role |
|---|---|---|
| 1 | `src/app_deploy/contract.py` | the 72 input columns and their statistics, read from `contract.json` |
| 2 | `src/app_deploy/validation.py` | schema, dtype, domain and range checks |
| 3 | `src/app_deploy/inference.py` | cached model load, prediction, timing |
| 4 | `src/app_deploy/explain.py` | per-row SHAP contributions |
| 5 | `src/app_deploy/monitor.py` | request log and PSI drift |

Two ways in, both always available in the sidebar:

- **Upload a CSV** in Ames format with all 72 model columns. `use sample file`
  loads `src/app_deploy/scripts/clean_cases.csv`.
- **Form** — starts from a real house drawn from `sample_houses.csv`, exposes 12
  editable fields, and keeps the other 60 from that house. The sidebar states
  which house is the base. No attribute is invented.

Output: predicted price in USD, the calibrated 90% interval, USD per square metre,
four identifying attributes, and a CSV download. The Feature Importance panel
shows what moved this particular prediction away from the model's base value.

## 3. Run it locally

```powershell
git clone https://github.com/vinhit-e10hust/Introduction-to-BA---Group-22-house-price-prediction-.git
cd Introduction-to-BA---Group-22-house-price-prediction-
git switch feature/deployment

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

`streamlit_app.py` must stay the entry point. It calls
`runpy.run_module("src.app_deploy.app")` rather than importing it: Streamlit
re-executes the entry script on every interaction, and a plain `import` would run
the module only once, leaving a blank page from the second interaction onward.

Confirm the artifact loads correctly before trusting any number:

```powershell
.\.venv\Scripts\python.exe -W ignore -m src.app_deploy.tests.test_2
```

`base_score` must read `1.8088414E5`. See `MODEL_ARTIFACT.md`.

## 4. Redeploy

Streamlit Community Cloud redeploys on every push to `feature/deployment`. Nothing
else is required. Build takes 3–5 minutes.

To rebuild the generated data files after the model or the training data changes:

```powershell
.\.venv\Scripts\python.exe -m src.app_deploy.scripts.build_contract
.\.venv\Scripts\python.exe -m src.app_deploy.scripts.build_reference
```

## 5. Limitations

**Historical data.** The model is trained on residential sales in Ames, Iowa
between 2006 and 2010. It does not reflect any later market, and it has no
information about any other location. House age is computed against a fixed
reference year of 2010 (`REFERENCE_YEAR` in `src/models/features.py`), so a 2026
listing is aged as though the year were 2010.

**The interval is an estimate, not an appraisal.** The 90% interval comes from
conformal calibration on 191 sales from 2009 and is a constant multiplicative
band, roughly 0.82× to 1.22× the predicted price. It is the same relative width
for every house, so it does not widen for unusual properties.

**Accuracy is uneven.** On the 175 held-out 2010 sales reported in
`reports/modeling/holdout_metrics.csv`, interval coverage was 66.7% for houses
under $125k and the model over-predicted them by about $11,500 on average; it
under-predicted houses above $250k by about $19,500. Coverage was 72.7% for houses
flagged as area outliers, against 90.2% elsewhere. Those figures come from a
different training run than the deployed artifact (see `MODEL_ARTIFACT.md`) and
are indicative only.

**Validation blocks only what breaks the pipeline.** Missing values, values outside
the training range, and categories the model has never seen are reported as
warnings, because the fitted imputer and encoder handle them. They still reduce
reliability. A category that is simply invalid, such as `CentralAir = "Z"`, is not
distinguished from a valid Ames code that happened not to appear in training, such
as `MSSubClass = 150`: the contract derives its allowed values from the training
data rather than from `data_description.txt`.

**Synthetic features are excluded.** `DaysOnMarket`, `YrSold`, the simulated
distances and the simulated macroeconomic series are not model inputs. Uploading a
file that contains them is fine; they are reported as unused columns.

**Not an API.** `src/app_deploy/api.py` implements the FastAPI service described in
the project README and runs locally with
`.\.venv\Scripts\python.exe -m uvicorn src.app_deploy.api:api`, but it is not
hosted: Streamlit Community Cloud serves Streamlit apps only. Hosting it would
require a second platform.

## 6. Demonstration

A recorded walkthrough is produced separately and linked from the final report.
The live URL in section 1 is the primary artefact; it needs no screenshots.

Suggested order for a walkthrough, using files already in the repository:

| Step | File | Shows |
|---|---|---|
| 1 | `sample_houses.csv` (50 rows, uploaded) | prediction, interval, USD/m², SHAP, row selector |
| 2 | Monitor view | PSI 3.60 — real drift, concentrated in `Neighborhood` |
| 3 | `test_cleaned.csv` (1,459 rows) | the same features at scale, CSV download |
| 4 | Monitor view again | PSI falls to 0.04 as the pool grows — accumulation at work |
| 5 | `extreme_cases.csv` (8 rows) | validation blocks the submission and reports why |

Steps 2 and 4 are the pair worth showing together: the metric reacts to a batch
drawn from three neighbourhoods, then settles once representative data arrives.

`DEMO_SCRIPT.md` is the timed narration for this sequence.

## 7. Related documents

- `MODEL_ARTIFACT.md` — artifact hash, environment, and the xgboost version incident
- `MONITORING_PLAN.md` — what is logged, drift thresholds and retraining triggers
- `README_DEPLOYMENT_HANDOFF.md` — the brief this work was delivered against
