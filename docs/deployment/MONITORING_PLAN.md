# Group 22 — Monitoring plan (M7, implementation)

Owner: MLOps / Deployment. Implements section 7 of `README_DEPLOYMENT_HANDOFF.md`.
Code lives in `src/app_deploy/monitor.py`; the dashboard is the **Monitor** view of
the deployed app.

## 1. What can and cannot be measured

No sale price is ever observed after a prediction, so **MAE and RMSE cannot be
computed on live traffic**. Everything below measures the inputs and the service,
not the accuracy of the output. Section 6 states what to add once labels exist.

## 2. What is logged

One JSON line per prediction request, appended to
`reports/monitoring/events.jsonl`:

| Field | Meaning |
|---|---|
| `request_id` | 12 hex characters, unique per request |
| `ts` | UTC timestamp, second resolution |
| `model` | model name read from the artifact |
| `n_rows` | rows submitted |
| `is_valid` | whether validation passed |
| `n_errors`, `n_warnings` | validation outcome |
| `missing_cells` | blank cells in the submission |
| `latency_ms` | time inside `predict_prices` |
| `price_median` | median predicted price |

Failed submissions are logged too, with `is_valid = false` and no prediction
fields, so the error rate is measurable.

Writes are deduplicated: Streamlit re-runs the whole script on every interaction,
so `record_once()` hashes the submitted frame and logs only when the content
actually changes. Without it, changing the row selector would create a new record.

## 3. What is stored for drift

The scored rows themselves are appended to `reports/monitoring/inputs.csv`, 72
columns, capped at the most recent `MAX_INPUTS = 5000` rows.

Storing the rows rather than the request-level summary is deliberate. PSI compares
*distributions*, so it must be computed over accumulated traffic, not per request:
a single-row submission has no distribution, and 200 single-row submissions are
one distribution of 200 houses. Computing PSI per request would discard every
small submission and report meaningless values for the rest.

The handoff advises against storing user-entered detail unnecessarily. The stored
columns are property attributes — floor area, neighbourhood, build year — with no
personal data, no identifiers of the submitter, and no free text.

## 4. Reference distribution

`reports/monitoring/reference_profile.json`, generated once from
`data/processed/train_cleaned.csv` by
`src/app_deploy/scripts/build_reference.py`.

| Part | Content | Used for |
|---|---|---|
| `edges` + `expected` | 10 quantile bins per numeric column | PSI |
| `display` | 40 equal-width bins between p01 and p99 | the distribution chart |
| `cat_cols.expected` | category frequencies | PSI and the chart |

Ten bins for PSI is the usual choice: enough resolution to detect a shift, few
enough that each bin holds a stable count. The 40-bin set exists only so the chart
shows the shape of the distribution rather than a flat line.

This file is separate from `src/app_deploy/contract.json` on purpose.
`contract.json` answers *which values are valid*; `reference_profile.json` answers
*which values are typical*.

## 5. Drift metric and thresholds

Population Stability Index, computed over the accumulated window against the
training reference:

```
PSI = Σ (actual_share − expected_share) × ln(actual_share / expected_share)
```

| PSI | Verdict | Action |
|---|---|---|
| < 0.10 | stable | none |
| 0.10 – 0.25 | moderate | note it; watch whether it grows |
| > 0.25 | significant | investigate the column |

These are the conventional industry bands, not values tuned on this project.

PSI is reported only once at least `MIN_ROWS = 20` rows have accumulated. Below
that the estimate is dominated by sampling noise: a single house produces a PSI
above 12 simply because it occupies one bin and leaves nine empty.

### Escalation rules

| Condition | Action |
|---|---|
| Any model input above 0.25, over at least 200 accumulated rows | Investigate the column against its distribution chart before concluding anything |
| Three or more inputs in the 0.10–0.25 band at once | Treat as a population shift rather than one noisy column |
| Validation error rate above 10% of requests | An upstream data-format problem, not a model problem |
| Latency median above 1000 ms | Platform problem; the model itself predicts in under 150 ms |

Investigation precedes retraining in every case. High PSI on a 50-row batch drawn
from three neighbourhoods is correct behaviour by the metric and says nothing
about the model.

## 6. Retraining triggers

The model cannot be retrained on evidence that does not exist yet. Two conditions
would justify it:

1. **Sustained significant drift.** A model input above 0.25 across more than
   1,000 accumulated rows, confirmed as a real population change rather than a
   batch artefact.
2. **Observed error, once sale prices arrive.** When actual sale prices become
   available for scored properties, compute rolling MAE by price band. Retrain
   when rolling MAE exceeds 1.25× the held-out MAE recorded at selection time.
   That baseline is $15,851 per `reports/modeling/holdout_metrics.csv`, which was
   produced by a different training run than the deployed artifact
   (see `MODEL_ARTIFACT.md`) and must be re-established before it is used as a
   trigger.

Retraining is the Modeling owner's task; this document only defines when to raise it.

## 7. Known limitations

**Storage is not durable.** `events.jsonl` and `inputs.csv` are written to the
container filesystem. Streamlit Community Cloud discards that filesystem when the
app sleeps or redeploys, so both files are lost. History therefore covers the
current container only, which is sufficient for a demonstration and not for
operation. Durable storage — an external database or spreadsheet written through
`st.secrets` — is the upgrade path and is not implemented.

**No labelled performance.** Covered in section 1.

**The window is a count, not a time range.** Drift is computed over the last 5,000
scored rows regardless of when they arrived. A production system would window by
time, for example the last seven days, so a quiet period does not leave stale rows
in the comparison.

**PSI is univariate.** It compares one column at a time and cannot see a change in
the relationship between columns. Two columns can each look stable while their
joint distribution has shifted.

**The reference is fixed.** It describes the 1,460 training sales and is never
updated. That is correct for drift measured against what the model learned, but it
means the baseline ages along with the model.
