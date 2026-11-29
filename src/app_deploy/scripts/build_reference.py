"""Run: .\\.venv\\Scripts\\python.exe -m src.app_deploy.scripts.build_reference"""

import json
from datetime import date
from pathlib import Path

import numpy as np

from src.data.common import read_housing
from src.models.features import CATEGORICAL_INPUTS, NUMERIC_INPUTS

TRAIN_DATA = Path("data/processed/train_cleaned.csv")
OUTPUT = Path("reports/monitoring/reference_profile.json")
BINS = 10
DISPLAY_BINS = 40


def display_reference(series):
    seen = series.dropna()
    low, high = np.quantile(seen, [0.01, 0.99])
    if high <= low:
        return None
    edges = np.linspace(low, high, DISPLAY_BINS + 1)
    counts, _ = np.histogram(seen, bins=edges)
    if counts.sum() == 0:
        return None
    return {
        "edges": [float(edge) for edge in edges],
        "expected": [float(share) for share in counts / counts.sum()],
    }


def numeric_reference(series):
    seen = series.dropna()
    edges = np.unique(np.quantile(seen, np.linspace(0, 1, BINS + 1)))
    if len(edges) < 2:
        return None
    counts, _ = np.histogram(seen, bins=edges)
    return {
        "edges": [float(edge) for edge in edges],
        "expected": [float(share) for share in counts / counts.sum()],
        "display": display_reference(series),
    }


def categorical_reference(series):
    seen = series.dropna()
    if seen.empty:
        return None
    share = seen.value_counts(normalize=True)
    return {"expected": {str(key): float(value) for key, value in share.items()}}


def main():
    data = read_housing(TRAIN_DATA)
    numeric = {name: numeric_reference(data[name]) for name in NUMERIC_INPUTS}
    categorical = {name: categorical_reference(data[name]) for name in CATEGORICAL_INPUTS}
    profile = {
        "generated_on": date.today().isoformat(),
        "source_data": TRAIN_DATA.as_posix(),
        "source_rows": len(data),
        "bins": BINS,
        "num_cols": {name: spec for name, spec in numeric.items() if spec},
        "cat_cols": {name: spec for name, spec in categorical.items() if spec},
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    skipped = [name for name, spec in {**numeric, **categorical}.items() if not spec]
    print(f"{OUTPUT}: {len(profile['num_cols'])} numeric, {len(profile['cat_cols'])} categorical")
    print(f"skipped (constant column): {skipped}")


if __name__ == "__main__":
    main()
