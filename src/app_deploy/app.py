"""
@Thang

Streamlit app:
- the app includes 3 main layers: contract -> validation -> inference.
- the description of each layer is in the comment of each .py file

the app flow:
    1. Init app (runnable)
    2. csv_uploader (to upload input)
    3. call validation (layer 2)
    4. call inference (layer 3)
    5. export results !

"""


from hashlib import md5
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.app_deploy.contract import load_contract
from src.app_deploy.explain import contributions, figure
from src.app_deploy.inference import load_model, predict
from src.app_deploy.monitor import (
    MIN_ROWS,
    distribution,
    distribution_figure,
    drift,
    load_reference,
    log_event,
    read_events,
    read_inputs,
    record_inputs,
)
from src.app_deploy.validation import validate
from src.data.common import read_housing



#  the information to describe a house
INFO_COLUMNS = ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt"]

FORM_FIELDS = [
    "OverallQual", "GrLivArea", "Neighborhood", "YearBuilt",
    "TotalBsmtSF", "GarageCars", "FullBath", "BedroomAbvGr",
    "LotArea", "YearRemodAdd", "KitchenQual", "1stFlrSF",
]
LABELS = {
    "GrLivArea": "Living Area (sqft)",
    "OverallQual": "Quality (1-10)",
    "YearBuilt": "Year Built",
    "YearRemodAdd": "Year Remodelled",
    "TotalBsmtSF": "Basement Area (sqft)",
    "1stFlrSF": "First Floor (sqft)",
    "GarageCars": "Garage Cars",
    "FullBath": "Full Bathrooms",
    "BedroomAbvGr": "Bedrooms",
    "LotArea": "Lot Area (sqft)",
    "KitchenQual": "Kitchen Quality",
}
SCRIPTS = Path(__file__).parent / "scripts"
SAMPLE_CSV = SCRIPTS / "clean_cases.csv"
SAMPLE_HOUSES = SCRIPTS / "sample_houses.csv"
BANNER = Path(__file__).resolve().parents[2] / "reports" / "figures" / "banner.jpg"
BANNER_RATIO = 6.0  #  width : height, the middle band is kept
CSS = """
<style>
.stApp, .stApp button, .stApp input, .stApp select, .stApp textarea {
    font-family: "Times New Roman", Times, serif;
}
.stApp [data-testid="stIconMaterial"],
.stApp span[class*="material-symbols"],
.stApp span[class*="material-icons"],
.stApp [class*="icon"] {
    font-family: "Material Symbols Rounded", "Material Icons" !important;
}
.block-container,
[data-testid="stMainBlockContainer"],
[data-testid="stAppViewBlockContainer"],
section[data-testid="stMain"] .block-container {
    padding: 0 3rem 4rem 3rem !important;
    max-width: 100% !important;
}
* { border-radius: 0 !important; }
</style>
"""

st.set_page_config(page_title="House Price", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


def label(column):
    return LABELS.get(column, column)


def money(series):
    return series.map(lambda value: "" if pd.isna(value) else f"{value:,.0f}")


@st.cache_data
def houses():
    return read_housing(SAMPLE_HOUSES)


@st.cache_data
def banner(path, mtime, ratio=BANNER_RATIO):
    image = Image.open(path)
    keep = image.width / ratio
    if image.height > keep:
        top = round((image.height - keep) / 2)
        image = image.crop((0, top, image.width, top + round(keep)))
    return image


def field_widget(column, spec, value, numeric):
    if numeric:
        step = 1.0 if spec["max"] - spec["min"] < 100 else 10.0
        return st.number_input(
            label(column),
            min_value=float(spec["min"]),
            max_value=float(spec["max"]),
            value=float(value),
            step=step,
        )
    options = spec["allowed"]
    return st.selectbox(
        label(column), options, index=options.index(value) if value in options else 0
    )


def manual_row(contract):
    pool = houses()
    if "base_id" not in st.session_state:
        st.session_state.base_id = int(pool["Id"].iloc[0])
    if st.button("random house", width="stretch"):
        st.session_state.base_id = int(pool["Id"].sample(1).iloc[0])

    base = pool.loc[pool["Id"].eq(st.session_state.base_id)].copy().reset_index(drop=True)
    st.caption(f"base house Id {st.session_state.base_id}, {len(contract['columns']) - len(FORM_FIELDS)} other fields kept from it")

    with st.form("house"):
        edited = {}
        for column in FORM_FIELDS:
            numeric = column in contract["num_cols"]
            spec = contract["num_cols"][column] if numeric else contract["cat_cols"][column]
            edited[column] = field_widget(column, spec, base.at[0, column], numeric)
        if not st.form_submit_button("predict", width="stretch"):
            return None

    for column, value in edited.items():
        base.at[0, column] = value
    return base


def issue_table(issues):
    return pd.DataFrame(
        [(i.level, i.code, i.column, ", ".join(map(str, i.rows))) for i in issues],
        columns=["level", "code", "column", "rows"],
    )


def result_view(table):
    view = pd.DataFrame(index=table.index)
    if "Id" in table:
        view["Id"] = table["Id"]
    view["Price (USD)"] = money(table["PredictedSalePrice"])
    view["90% Interval"] = money(table["LowerPrice"]) + " - " + money(table["UpperPrice"])
    view["USD/m2"] = money(table["PredictedUSDPerSquareMeter"])
    for column in INFO_COLUMNS:
        view[label(column)] = table[column]
    return view


def record_once(df, report, meta, contract):
    fingerprint = md5(df.to_csv(index=False).encode()).hexdigest()
    if st.session_state.get("logged") == fingerprint:
        return
    st.session_state.logged = fingerprint
    if meta is not None:
        record_inputs(df, contract["columns"])
    log_event({
        "model": None if meta is None else meta["model"],
        "n_rows": report.n_rows,
        "is_valid": report.is_valid,
        "n_errors": len(report.errors),
        "n_warnings": len(report.warnings),
        "missing_cells": report.n_missing_cells,
        "latency_ms": None if meta is None else meta["latency_ms"],
        "price_median": None if meta is None else meta["price_median"],
    })


def monitor_view():
    events = read_events()
    if events.empty:
        st.text("no events logged yet")
    else:
        st.text(
            f"requests={len(events)}  "
            f"invalid={int((~events['is_valid']).sum())}  "
            f"rows_scored={int(events['n_rows'].sum())}  "
            f"median_latency_ms={events['latency_ms'].median():.0f}"
        )
        st.dataframe(events.iloc[::-1], hide_index=True)

    inputs = read_inputs()
    if inputs.empty:
        return

    reference = load_reference()
    st.subheader("Drift")
    if len(inputs) < MIN_ROWS:
        st.text(f"accumulated={len(inputs)} rows, psi needs at least {MIN_ROWS}")
    else:
        st.text(
            f"accumulated={len(inputs)} rows scored so far  |  "
            f"psi: <0.10 stable, 0.10-0.25 moderate, >0.25 significant"
        )
        st.dataframe(drift(inputs, load_reference()), hide_index=True)

    st.subheader("Distribution")
    column = st.selectbox(
        "column", sorted(reference["num_cols"]) + sorted(reference["cat_cols"])
    )
    frame, curve = distribution(column, inputs, reference)
    st.pyplot(distribution_figure(frame, curve, column))
    with st.expander("values"):
        st.dataframe(frame, hide_index=True)


contract = load_contract()
with st.sidebar:
    page = st.radio("view", ["Predict", "Monitor"], horizontal=True, label_visibility="collapsed")
    st.divider()
    if page == "Predict":
        st.subheader("How to use")
        st.write("1. Upload an Ames-format CSV, or")
        st.write("2. Open the form and edit a real house")

    use_sample = st.checkbox("use sample file")
    uploaded = st.file_uploader(
        "Ames-format CSV, 72 columns", type="csv", disabled=use_sample
    )
    source = SAMPLE_CSV if use_sample else uploaded
    token = None if source is None else (getattr(uploaded, "name", "sample"),
                                         getattr(uploaded, "size", 0))

    with st.expander("form"):
        row = manual_row(contract)

if token != st.session_state.get("csv_token"):
    st.session_state.csv_token = token
    if token is None:
        st.session_state.pop("df", None)
    else:
        if uploaded is not None and not use_sample:
            uploaded.seek(0)
        st.session_state.df = read_housing(source)

if row is not None:
    st.session_state.df = row

df = st.session_state.get("df")

if BANNER.exists():
    st.image(banner(BANNER, BANNER.stat().st_mtime), width="stretch")
st.title("House Price Prediction")

if page == "Monitor":
    st.subheader("Monitor")
    monitor_view()
elif df is not None:
    importance_panel, prediction_panel = st.columns(2)
    importance_panel.subheader("Feature Importance")
    prediction_panel.subheader("Prediction")

    report = validate(df, contract)
    issues = report.errors + report.warnings

    with prediction_panel:
        st.text(
            f"rows={report.n_rows}  missing_cells={report.n_missing_cells}  "
            f"errors={len(report.errors)}  warnings={len(report.warnings)}"
        )
        if issues:
            with st.expander(f"issues ({len(issues)})", expanded=bool(report.errors)):
                st.dataframe(issue_table(issues), hide_index=True)

    if report.errors:
        record_once(df, report, None, contract)
    else:
        bundle = load_model()
        result, meta = predict(bundle, df)
        table = pd.concat([result, df[INFO_COLUMNS]], axis=1)
        record_once(df, report, meta, contract)

        with prediction_panel:
            st.dataframe(result_view(table), hide_index=True)
            st.text("\n".join(f"{key}={value}" for key, value in meta.items()))
            st.download_button(
                "download csv", table.to_csv(index=False), "predictions.csv", "text/csv"
            )

        with importance_panel:
            position = 0
            if len(df) > 1:
                keys = table["Id"].tolist() if "Id" in table else list(range(len(df)))
                position = keys.index(st.selectbox("row", keys))

            frame, base = contributions(bundle, df.iloc[[position]])
            price = float(result["PredictedSalePrice"].iloc[position])
            st.text(
                f"base={base:,.0f}  contributions={frame['usd'].sum():+,.0f}  price={price:,.0f}"
            )
            st.pyplot(figure(frame, labeller=label))
            with st.expander("values"):
                st.dataframe(
                    pd.DataFrame(
                        {"feature": frame["feature"].map(label), "usd": money(frame["usd"])}
                    ),
                    hide_index=True,
                )
