"""Planner screen and monitoring dashboard for the production LoadLine model."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadline.prepare import FEATURES, load_hourly_series, model_frame, next_hour_row

DATA_PATH = ROOT / "data" / "pjm_api_hourly.csv"
REGISTRY_PATH = ROOT / "model_repository" / "registry.json"
MODEL_PATH = ROOT / "models" / "loadline_api_model.joblib"


@st.cache_data
def load_series():
    return load_hourly_series(DATA_PATH)


@st.cache_data
def load_registry():
    return json.loads(REGISTRY_PATH.read_text())


@st.cache_resource
def load_model():
    import joblib

    return joblib.load(MODEL_PATH)


def scored_history(series, model):
    frame = model_frame(series)
    recent = frame.tail(24 * 14).copy()
    recent["predicted_mwh"] = model.predict(recent[FEATURES])
    recent["abs_error"] = (recent["value"] - recent["predicted_mwh"]).abs()
    return recent


def show_dashboard():
    series = load_series()
    registry = load_registry()
    bundle = load_model()
    model = bundle["model"]
    upcoming = next_hour_row(series)
    prediction = float(model.predict(upcoming[FEATURES])[0])
    observed = float(upcoming["observed_mwh"].iloc[0])
    recent = scored_history(series, model)

    st.title("LoadLine")
    st.caption(
        "Next-hour electricity demand for PJM. Demand values are from the U.S. Energy Information Administration. "
        "The next-hour figure is this project's model, not an EIA forecast."
    )

    prediction_tab, monitor_tab = st.tabs(["Prediction", "Monitoring"])

    with prediction_tab:
        left, middle, right = st.columns(3)
        left.metric("Predicted next hour", f"{prediction:,.0f} MWh")
        middle.metric("Latest observed hour", f"{observed:,.0f} MWh")
        right.metric("Change from latest hour", f"{prediction - observed:,.0f} MWh")
        st.write(
            f"Next hour: {upcoming['period'].iloc[0].strftime('%Y-%m-%d %H:%M UTC')}. "
            f"Based on demand through {upcoming['observed_period'].iloc[0].strftime('%Y-%m-%d %H:%M UTC')}. "
            f"Production model: {registry['production_model']}."
        )
        chart = recent.set_index("period")[["value", "predicted_mwh"]].rename(
            columns={"value": "Actual", "predicted_mwh": "Predicted"}
        )
        st.line_chart(chart, height=320)

    with monitor_tab:
        week = recent.loc[recent["period"] >= recent["period"].max() - pd.Timedelta(days=7)]
        week_mae = float(week["abs_error"].mean())
        validation_mae = next(
            row["mae_mwh"]
            for row in registry["models"]
            if row["name"] == registry["production_model"]
        )
        limit = 1.25 * validation_mae
        status = "Revise the model" if week_mae > limit else "Monitor is quiet"
        st.subheader(status)
        c1, c2, c3 = st.columns(3)
        c1.metric("Last 7 days error", f"{week_mae:,.0f} MWh")
        c2.metric("Validation error", f"{validation_mae:,.0f} MWh")
        c3.metric(
            "Demand vs training average",
            f"{week['value'].mean() - registry['train_mean_mwh']:,.0f} MWh",
        )
        st.write(
            "A week whose error is more than 25 percent above the validation error is marked for revision. "
            f"The line for that check is {limit:,.0f} MWh."
        )
        st.subheader("Models in the repository")
        names = {
            "xgboost": "XGBoost",
            "random_forest": "Random forest",
            "linear": "Linear regression",
            "persistence": "Last hour",
            "same_hour_last_week": "Same hour last week",
        }
        table = pd.DataFrame(registry["models"])
        table["Model"] = table["name"].map(names)
        table["Role"] = table["role"].str.capitalize()
        table["Validation MAE (MWh)"] = table["mae_mwh"].map(lambda value: f"{value:,.1f}")
        table["Validation RMSE (MWh)"] = table["rmse_mwh"].map(lambda value: f"{value:,.1f}")
        show = table[["Model", "Role", "Validation MAE (MWh)", "Validation RMSE (MWh)"]].reset_index(drop=True)
        show.index = [""] * len(show)
        st.table(show)
        daily = week.set_index("period")["abs_error"].resample("D").mean()
        st.subheader("Daily absolute error, last 7 days")
        st.bar_chart(daily, height=240)


def main():
    st.set_page_config(page_title="LoadLine", layout="wide")
    show_dashboard()


if __name__ == "__main__":
    main()
