# Model artifact

Recorded by the deployment owner so the file in use can be identified later. Verify
before deploying: a different hash is a different model, and its numbers below no
longer apply.

## File

| | |
|---|---|
| Path | `models/house_price.joblib` |
| Size | 177,538 bytes |
| SHA-256 | `02FAA7A6F7C067F786B65F1C0A293E691221BA1057EE2D8CBD91AD078C063685` |
| Source | pushed by the Modeling member on branch `docs/ml-handoff` |

```powershell
(Get-FileHash models\house_price.joblib -Algorithm SHA256).Hash
```

```bash
sha256sum models/house_price.joblib
```

## Contents

The artifact is a `dict`, not a bare estimator. `predict_prices()` needs two of its
keys: `estimator` for the point prediction and `log_radius` for the interval.

| Key | Value |
|---|---|
| `model` | XGBoost (USD target) |
| `parameters` | `learning_rate 0.055`, `max_depth 4`, `select__percentile 75` |
| `target_scale` | USD |
| `log_radius` | 0.20294288479910527 |
| `nominal_interval_coverage` | 0.90 |
| `encoded_feature_count` | 274 |
| `selected_feature_count` | 205 |
| `development_rows` | 1091 (`YrSold` < 2009) |
| `calibration_rows` | 191 (`YrSold` = 2009) |
| `holdout_rows` | 175 (`YrSold` = 2010) |

## Environment that loads it correctly

| Package | Version |
|---|---|
| Python | 3.12.10 |
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| xgboost | 3.2.0 |
| joblib | 1.6.0 |

Pinned in `requirements.txt`. These are not interchangeable: the artifact is a
pickle, and a pickle only reconstructs reliably under the versions that wrote it.

## Known incident: xgboost version mismatch

`README_DEPLOYMENT_HANDOFF.md` section 3 suggests `scikit-learn==1.6.1` and
`xgboost==3.0.1`. Both are wrong for this artifact, and `xgboost==3.0.1` fails
silently rather than loudly.

Loaded under xgboost 3.0.1, the booster's `base_score` is reset to its untrained
default of 0.5 instead of the fitted ~180,884. Since `base_score` is the intercept
that the 480 trees add their residuals to, every prediction comes out roughly
$180,000 too low, is then clipped by `np.maximum(..., 0)` in `src/models/predict.py`,
and 60% of rows return exactly $0 — a plausible-looking number, not an error.

The symptom on the training data itself:

| | Actual | Predicted under xgboost 3.0.1 |
|---|---|---|
| Median | $163,000 | $0 |
| Rows under $20k | — | 881 of 1,460 |

Check after any environment change:

```powershell
.\.venv\Scripts\python.exe -W ignore -m src.app_deploy.tests.test_2
```

`base_score` must read `1.8088414E5`, never `5E-1`.

## Discrepancy with reports/modeling/

`reports/modeling/model_metadata.json` on `main` reports `log_radius` 0.20228633,
`development_rows` 947 and `calibration_rows` 338. The artifact reports
0.20294288, 1091 and 191. The two therefore come from different training runs, so
the metrics published in `reports/modeling/` (RMSE $26,695, MAE $15,851, R² 0.8893)
describe a model that is not this file. Treat them as indicative only until the
Modeling member commits an artifact and its reports from a single run.
