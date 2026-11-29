"""
@Thang

layer 5: Monitor the deployed app
Input:
    - log_event: one dict per prediction, built from layer 2's report and layer 3's meta
    - record_inputs: the scored rows, appended to a rolling store
    - drift: the accumulated rows + reference_profile.json
Process:
    - log_event: stamp a request id and a UTC time, append one JSON line
    - record_inputs: append the contract columns, keep the newest MAX_INPUTS rows
    - drift: bin each column the way the training data was binned, then PSI
Output:
    - events (df): one row per prediction
    - inputs (df): every row scored inside the rolling window
    - drift (df): column, psi, verdict

=======note---
** psi compares distributions, so it is computed once over the accumulated
   window, never per request: 200 single-row requests are one distribution
** psi thresholds are the common industry convention, not tuned here:
       < 0.10 stable, 0.10-0.25 moderate, > 0.25 significant
** events.jsonl and inputs.csv live in the container filesystem, so both are
   lost when the cloud app sleeps or redeploys. see MONITORING_PLAN.md
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.data.common import read_housing

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

SERIF = ["Times New Roman", "DejaVu Serif"]

ROOT = Path(__file__).resolve().parents[2]
EVENTS = ROOT / "reports" / "monitoring" / "events.jsonl"
INPUTS = ROOT / "reports" / "monitoring" / "inputs.csv"
REFERENCE = ROOT / "reports" / "monitoring" / "reference_profile.json"
MIN_ROWS = 20
MAX_INPUTS = 5000
MODERATE = 0.10
SIGNIFICANT = 0.25
EPSILON = 1e-4


def load_reference(path=REFERENCE):
    return json.loads(path.read_text(encoding="utf-8"))


def log_event(record, path=EVENTS):
    stamped = {
        "request_id": uuid4().hex[:12],
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **record,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(stamped) + "\n")
    return stamped


def read_events(path=EVENTS):
    if not path.exists():
        return pd.DataFrame()
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame([json.loads(line) for line in lines])


def read_inputs(path=INPUTS):
    return read_housing(path) if path.exists() else pd.DataFrame()


def record_inputs(df, columns, path=INPUTS, limit=MAX_INPUTS):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.loc[:, columns].to_csv(path, mode="a", header=not path.exists(), index=False)
    stored = read_inputs(path)
    if len(stored) > limit:
        stored.tail(limit).to_csv(path, index=False)
    return min(len(stored), limit)


def psi(expected, actual):
    expected = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    actual = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def verdict(value):
    if value < MODERATE:
        return "stable"
    return "moderate" if value < SIGNIFICANT else "significant"


def drift(df, reference):
    rows = []
    for column, spec in reference["num_cols"].items():
        seen = df[column].dropna()
        if seen.empty:
            continue
        edges = spec["edges"]
        counts, _ = np.histogram(np.clip(seen, edges[0], edges[-1]), bins=edges)
        rows.append((column, psi(spec["expected"], counts / max(counts.sum(), 1))))
    for column, spec in reference["cat_cols"].items():
        seen = df[column].dropna()
        if seen.empty:
            continue
        share = seen.astype(str).value_counts(normalize=True)
        keys = list(spec["expected"])
        rows.append(
            (column, psi([spec["expected"][key] for key in keys],
                         [float(share.get(key, 0.0)) for key in keys]))
        )
    frame = pd.DataFrame(rows, columns=["column", "psi"])
    frame["verdict"] = frame["psi"].map(verdict)
    return frame.sort_values("psi", ascending=False).reset_index(drop=True)


def smooth(values, sigma=1.4):
    return gaussian_filter1d(np.asarray(values, dtype=float), sigma=sigma, mode="nearest")


def smooth_curve(spec, seen):
    display = spec.get("display")
    if not display:
        return None
    edges = np.asarray(display["edges"], dtype=float)
    widths = np.diff(edges)
    inside = seen[seen.between(edges[0], edges[-1])]
    counts, _ = np.histogram(inside, bins=edges)
    return pd.DataFrame({
        "x": (edges[:-1] + edges[1:]) / 2,
        "training": smooth(np.asarray(display["expected"]) / widths),
        "incoming": smooth(counts / max(counts.sum(), 1) / widths),
    })


def distribution(column, df, reference):
    if column in reference["num_cols"]:
        spec = reference["num_cols"][column]
        edges = spec["edges"]
        seen = df[column].dropna()
        counts, _ = np.histogram(np.clip(seen, edges[0], edges[-1]), bins=edges)
        labels = [f"{edges[i]:,.0f} - {edges[i + 1]:,.0f}" for i in range(len(edges) - 1)]
        expected = spec["expected"]
        actual = counts / max(counts.sum(), 1)
        curve = smooth_curve(spec, seen)
    else:
        curve = None
        spec = reference["cat_cols"][column]
        share = df[column].dropna().astype(str).value_counts(normalize=True)
        labels = list(spec["expected"])
        expected = [spec["expected"][key] for key in labels]
        actual = [float(share.get(key, 0.0)) for key in labels]
    frame = pd.DataFrame({
        "bin": labels,
        "training_pct": [round(100 * value, 2) for value in expected],
        "incoming_pct": [round(100 * value, 2) for value in actual],
    })
    return frame, curve


def numeric_figure(curve, column):
    fig, axes = plt.subplots(figsize=(6.4, 3.4))
    axes.plot(curve["x"], curve["training"], color="black", linewidth=1.4,
              linestyle=(0, (6, 3)), label="training")
    axes.plot(curve["x"], curve["incoming"], color="black", linewidth=2.2,
              label="incoming")
    axes.set_xlim(curve["x"].iloc[0], curve["x"].iloc[-1])
    axes.set_ylim(bottom=0)
    axes.set_xlabel(column, fontsize=9)
    axes.set_ylabel("density", fontsize=9)
    axes.set_yticks([])
    return fig, axes


def categorical_figure(frame, column):
    slots = np.arange(len(frame))
    fig, axes = plt.subplots(figsize=(6.4, 3.4))
    axes.bar(slots - 0.2, frame["training_pct"], width=0.38, facecolor="white",
             hatch="////", edgecolor="black", linewidth=0.8, label="training")
    axes.bar(slots + 0.2, frame["incoming_pct"], width=0.38, facecolor="black",
             edgecolor="black", linewidth=0.8, label="incoming")
    axes.set_xticks(slots, frame["bin"], rotation=90, fontsize=8)
    axes.set_xlabel(column, fontsize=9)
    axes.set_ylabel("% of rows", fontsize=9)
    return fig, axes


def distribution_figure(frame, curve, column):
    plt.rc("font", family="serif", serif=SERIF)
    fig, axes = (
        categorical_figure(frame, column) if curve is None
        else numeric_figure(curve, column)
    )
    axes.tick_params(axis="both", length=0, labelsize=8)
    axes.legend(frameon=False, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    fig.tight_layout()
    return fig
