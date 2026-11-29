"""
@Thang

layer 4: Explain one prediction
Input:
    - bundle (dict): the loaded model, same as layer 3
    - row (df): exactly one row, already validated
Process:
    - run the fitted pipeline, then xgboost pred_contribs (TreeSHAP)
    - fold the 205 encoded features back onto the original Ames columns
    - keep the strongest ones, collapse the rest into "other"
Output:
    - frame (df): feature, usd
    - base (float): the model base_score, in USD
    - figure: horizontal bar chart, black and white only

=======note
** base + sum(usd) == PredictedSalePrice, exactly
** this attributes the model's output. it is not a causal claim about prices.
"""

import matplotlib
import pandas as pd
import xgboost as xgb

from src.models.features import CATEGORICAL_INPUTS

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

TOP_N = 10
SERIF = ["Times New Roman", "DejaVu Serif"]


def origin(name):
    body = name.split("__", 1)[-1]
    for column in CATEGORICAL_INPUTS:
        if body == column or body.startswith(column + "_"):
            return column
    return body


def feature_names(estimator):
    encoded = estimator["preprocess"].get_feature_names_out()
    return encoded[estimator["select"].get_support()]


def contributions(bundle, row, top=TOP_N):
    estimator = bundle["estimator"]
    matrix = estimator[:-1].transform(row)
    booster = estimator["model"].regressor_.get_booster()
    values = booster.predict(xgb.DMatrix(matrix), pred_contribs=True)[0]

    totals = {}
    for name, value in zip(feature_names(estimator), values[:-1]):
        key = origin(name)
        totals[key] = totals.get(key, 0.0) + float(value)

    ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
    kept = ranked[:top]
    rest = sum(value for _, value in ranked[top:])
    if abs(rest) > 0.5:
        kept.append(("other", rest))
    return pd.DataFrame(kept, columns=["feature", "usd"]), float(values[-1])


def figure(frame, labeller=str):
    plt.rc("font", family="serif", serif=SERIF)
    order = frame.iloc[::-1].reset_index(drop=True)
    span = max(order["usd"].abs().max(), 1.0)

    fig, axes = plt.subplots(figsize=(6.2, 0.5 + 0.34 * len(order)))
    bars = axes.barh(
        [labeller(name) for name in order["feature"]],
        order["usd"],
        height=0.62,
        color="black",
        edgecolor="black",
        linewidth=0.9,
    )
    for bar, value in zip(bars, order["usd"]):
        if value < 0:
            bar.set_facecolor("white")
            bar.set_hatch("////")
        offset = span * 0.03
        axes.text(
            bar.get_width() + (offset if value >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2,
            f"{value:+,.0f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
        )

    axes.axvline(0, color="black", linewidth=1.0)
    axes.set_xlim(-span * 1.5, span * 1.5)
    axes.set_xticks([])
    axes.tick_params(axis="y", length=0, labelsize=9)
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    fig.tight_layout()
    return fig
