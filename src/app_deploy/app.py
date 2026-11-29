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


import pandas as pd
import streamlit as st

from src.app_deploy.contract import load_contract
from src.app_deploy.inference import load_model, predict
from src.app_deploy.validation import validate
from src.data.common import read_housing



#  the information to describe a house
INFO_COLUMNS = ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt"]
LABELS = {
    "GrLivArea": "Living Area (sqft)",
    "OverallQual": "Quality (1-10)",
    "YearBuilt": "Year Built",
}
SAMPLE = "src/app_deploy/scripts/clean_cases.csv"
CSS = """
<style>
html, body, [class*="st-"], .stMarkdown, .stText { font-family: "Courier New", monospace; }
* { border-radius: 0 !important; }
</style>
"""

st.set_page_config(page_title="House Price", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)


def money(series):
    return series.map(lambda value: "" if pd.isna(value) else f"{value:,.0f}")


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
        view[LABELS.get(column, column)] = table[column]
    return view


use_sample = st.checkbox("use sample file")
uploaded = st.file_uploader("Ames-format CSV, 72 columns", type="csv", disabled=use_sample)
source = SAMPLE if use_sample else uploaded

if source is not None:
    if uploaded is not None and not use_sample:
        uploaded.seek(0)
    df = read_housing(source)
    report = validate(df, load_contract())
    issues = report.errors + report.warnings

    st.text(
        f"rows={report.n_rows}  missing_cells={report.n_missing_cells}  "
        f"errors={len(report.errors)}  warnings={len(report.warnings)}"
    )
    if issues:
        with st.expander(f"issues ({len(issues)})", expanded=bool(report.errors)):
            st.dataframe(issue_table(issues), hide_index=True)

    if not report.errors:
        result, meta = predict(load_model(), df)
        table = pd.concat([result, df[INFO_COLUMNS]], axis=1)
        st.text("\n".join(f"{key}={value}" for key, value in meta.items()))
        st.dataframe(result_view(table), hide_index=True)
        st.download_button(
            "download csv", table.to_csv(index=False), "predictions.csv", "text/csv"
        )
