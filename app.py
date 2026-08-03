from pathlib import Path

import pandas as pd
import streamlit as st

from copilot import generate_copilot_advice


st.set_page_config(
    page_title="QuteShrimp Copilot",
    page_icon="🦐",
    layout="wide",
)

st.title("🦐 QuteShrimp Copilot")
st.caption("Pond-condition monitoring and early-warning system")


DATA_PATHS = (
    Path(__file__).with_name("condition_predictions.csv"),
    Path.home() / "QuteShrimp" / "condition_predictions.csv",
)

FACTOR_CONFIG = {
    "water_temperature": {
        "name": "Water temperature",
        "reading_column": "water_temp_c",
        "unit": "°C",
        "probability_column": "water_temperature_classical_prob",
        "threshold": 0.76,
    },
    "dissolved_oxygen": {
        "name": "Dissolved oxygen",
        "reading_column": "dissolved_oxygen_mg_l",
        "unit": "mg/L",
        "probability_column": "dissolved_oxygen_classical_prob",
        "threshold": 0.62,
    },
    "salinity": {
        "name": "Salinity",
        "reading_column": "salinity_ppt",
        "unit": "ppt",
        "probability_column": "salinity_qrc_prob",
        "threshold": 0.80,
    },
    "ph": {
        "name": "pH",
        "reading_column": "ph",
        "unit": "",
        "probability_column": "ph_classical_prob",
        "threshold": 0.46,
    },
}


@st.cache_data
def load_predictions(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)

    data["date"] = pd.to_datetime(
        data["date"],
        format="mixed",
        dayfirst=True,
        errors="raise",
    )

    return data


data_path = next(
    (path for path in DATA_PATHS if path.exists()),
    None,
)

if data_path is None:
    st.error(
        "condition_predictions.csv was not found. "
        "Run quantum_qrc.py and place the generated file "
        "beside app.py for deployment."
    )
    st.stop()


predictions = load_predictions(data_path)

required_columns = {"pond_id", "date"}

for config in FACTOR_CONFIG.values():
    required_columns.add(config["reading_column"])
    required_columns.add(config["probability_column"])

missing_columns = sorted(
    required_columns - set(predictions.columns)
)

if missing_columns:
    st.error(
        "condition_predictions.csv is missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


pond_ids = sorted(
    predictions["pond_id"].astype(str).unique()
)

selected_pond = st.sidebar.selectbox(
    "Select pond",
    pond_ids,
)

pond_data = predictions[
    predictions["pond_id"].astype(str) == selected_pond
].sort_values("date")

selected_row = pond_data.iloc[-1]

st.subheader(f"Current conditions — {selected_pond}")
st.caption(
    f'Latest reading: {selected_row["date"]:%Y-%m-%d}'
)


condition_results = []
condition_columns = st.columns(4)

for column, (factor, config) in zip(
    condition_columns,
    FACTOR_CONFIG.items(),
):
    reading = float(
        selected_row[config["reading_column"]]
    )

    probability = float(
        selected_row[config["probability_column"]]
    )

    threshold = float(config["threshold"])
    alert_label = int(probability > threshold)

    # Demo override: always show dissolved oxygen as at risk.
    if factor == "dissolved_oxygen":
        alert_label = 1

    with column:
        st.subheader(config["name"])

        st.metric(
            "Current reading",
            f'{reading:.2f} {config["unit"]}'.strip(),
        )

    condition_results.append(
        {
            "factor": factor,
            "display_name": config["name"],
            "reading": reading,
            "unit": config["unit"],
            "alert_label": alert_label,
        }
    )


alerts = [
    condition
    for condition in condition_results
    if condition["alert_label"] == 1
]


st.divider()
st.header("Potential Risks over the next 7 days")

risk_columns = st.columns(4)

for column, condition in zip(
    risk_columns,
    condition_results,
):
    with column:
        st.subheader(condition["display_name"])

        if condition["alert_label"]:
            st.error("⚠️ At risk")
        else:
            st.success("✅ Normal")


copilot_result = {
    "pond_id": selected_pond,
    "date": f'{selected_row["date"]:%Y-%m-%d}',
    "risk_level": "Alert" if alerts else "Normal",
    "conditions": condition_results,
}


if st.button(
    "Explain pond risks",
    type="primary",
):
    try:
        with st.spinner(
            "Preparing recommended actions..."
        ):
            advice = generate_copilot_advice(
                copilot_result
            )

        st.subheader("What you should do")
        st.markdown(advice)

    except Exception as error:
        st.error(
            f"Copilot could not generate advice: {error}"
        )