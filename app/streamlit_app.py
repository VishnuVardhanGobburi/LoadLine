"""LoadLine: project story, next-hour prediction, and monitoring."""

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadline.prepare import DEMAND_CAP_MWH, FEATURES, load_hourly_series, model_frame, next_hour_row

DATA_PATH = ROOT / "data" / "pjm_api_hourly.csv"
COVER_PATH = ROOT / "app" / "loadline_cover.jpg"
REGISTRY_PATH = ROOT / "model_repository" / "registry.json"
MODEL_PATH = ROOT / "models" / "loadline_api_model.joblib"

DIAGRAM = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body { margin: 0; background: #fff; color: #1c2836;
         font-family: "Source Sans 3", "Segoe UI", sans-serif; }
  .panel { padding: 4px 8px 8px; background: #fff; }
  h2 { margin: 0 0 4px; font-size: 20px; letter-spacing: -0.02em; }
  .intro { margin: 0 0 16px; color: #526173; font-size: 14.5px; }
  .lanes { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; align-items: start; }
  .lane h3 { margin: 0 0 14px; font-size: 12px; letter-spacing: 0.14em; text-transform: uppercase; }
  .build h3 { color: #1d4f91; }
  .live h3 { color: #0c6e68; }
  ol { list-style: none; margin: 0; padding: 0; }
  li { display: grid; grid-template-columns: 28px 1fr; gap: 12px; position: relative; padding-bottom: 12px; }
  li:not(:last-child)::before {
    content: ""; position: absolute; left: 13px; top: 28px; bottom: 0; width: 2px;
  }
  .build li:not(:last-child)::before { background: #d5e4f6; }
  .live li:not(:last-child)::before { background: #cfe8e4; }
  .live li:not(:last-child) { padding-bottom: 37px; }
  .n {
    width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-size: 13px; font-weight: 700; color: #fff; position: relative; z-index: 1;
  }
  .build .n { background: #1d4f91; }
  .live .n { background: #0c6e68; }
  .n.ask { background: #b7791f; }
  .body b { display: block; font-size: 14.5px; line-height: 1.3; }
  .body span { display: block; margin-top: 2px; color: #526173; font-size: 13px; line-height: 1.35; }
  .choice { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
  .choice div { border-radius: 8px; padding: 8px 10px; font-size: 12.5px; line-height: 1.35; }
  .yes { background: #e8f6ee; color: #14532d; }
  .no { background: #fdecec; color: #7f1d1d; }
  @media (max-width: 800px) { .lanes { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <div class="panel">
    <h2>How LoadLine runs</h2>
    <div class="lanes">
      <section class="lane build">
        <h3>Build</h3>
        <ol>
          <li><span class="n">1</span><div class="body"><b>Define the question</b><span>Next-hour demand for PJM</span></div></li>
          <li><span class="n">2</span><div class="body"><b>Pull the history</b><span>EIA hourly API, from 2019</span></div></li>
          <li><span class="n">3</span><div class="body"><b>Clean the hours</b><span>Drop bad reports. Keep real gaps empty.</span></div></li>
          <li><span class="n">4</span><div class="body"><b>Build the table</b><span>UTC hour, weekday, month, lags, and rolling means. Target is that hour’s MWh.</span></div></li>
          <li><span class="n">5</span><div class="body"><b>Split by time</b><span>Train, then 14 days validation, then 14 days test</span></div></li>
          <li><span class="n">6</span><div class="body"><b>Fit three models</b><span>Linear regression, random forest, XGBoost</span></div></li>
          <li><span class="n ask">?</span><div class="body"><b>Beats both baselines?</b>
            <div class="choice">
              <div class="yes"><b>Yes.</b> Save the winner. XGBoost is the production model.</div>
              <div class="no"><b>No.</b> Go back to the features. A model that loses to the last hour is not served.</div>
            </div>
          </div></li>
        </ol>
      </section>
      <section class="lane live">
        <h3>When new hours arrive</h3>
        <ol>
          <li><span class="n">7</span><div class="body"><b>Ask EIA for new hours</b><span>A scheduled GitHub Action appends only the hours after the last saved one</span></div></li>
          <li><span class="n">8</span><div class="body"><b>Open the saved file</b><span>Streamlit Cloud updates from Git. Docker is the local package.</span></div></li>
          <li><span class="n">9</span><div class="body"><b>Predict the next hour</b><span>The saved XGBoost model scores one new row</span></div></li>
          <li><span class="n">10</span><div class="body"><b>Watch the week</b><span>Last 7 days of error against the validation line</span></div></li>
          <li><span class="n ask">→</span><div class="body"><b>Quiet week, or past the line?</b>
            <div class="choice">
              <div class="yes"><b>Quiet.</b> Wait for the next refresh.</div>
              <div class="no"><b>Past the line.</b> A person returns to step 6 and fits the model again. The refresh job does not.</div>
            </div>
          </div></li>
        </ol>
      </section>
    </div>
  </div>
</body>
</html>
"""


@st.cache_data
def load_series(source_mtime):
    return load_hourly_series(DATA_PATH)


@st.cache_data
def load_rejected_reports(source_mtime):
    frame = pd.read_csv(DATA_PATH, usecols=["period", "value"])
    frame["period"] = pd.to_datetime(frame["period"], utc=True)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    rejected = frame.loc[frame["value"] > DEMAND_CAP_MWH, ["period", "value"]].copy()
    return rejected.sort_values("value", ascending=False)


@st.cache_data
def load_registry():
    return json.loads(REGISTRY_PATH.read_text())


@st.cache_resource
def load_model():
    import joblib

    return joblib.load(MODEL_PATH)


def mae(registry, name):
    return next(row["mae_mwh"] for row in registry["models"] if row["name"] == name)


def scored_history(series, model):
    frame = model_frame(series)
    recent = frame.tail(24 * 14).copy()
    recent["predicted_mwh"] = model.predict(recent[FEATURES])
    recent["abs_error"] = (recent["value"] - recent["predicted_mwh"]).abs()
    return recent


def latest_prediction_table(recent, upcoming, prediction_mwh):
    past = recent.tail(9).loc[:, ["period", "predicted_mwh", "value"]].iloc[::-1]
    rows = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "period": upcoming["period"].iloc[0],
                        "predicted_mwh": prediction_mwh,
                        "value": pd.NA,
                    }
                ]
            ),
            past,
        ],
        ignore_index=True,
    )
    difference = rows["predicted_mwh"] - rows["value"]
    show = pd.DataFrame(
        {
            "Hour (UTC)": rows["period"].dt.strftime("%Y-%m-%d %H:%M"),
            "Predicted (MWh)": rows["predicted_mwh"].map(lambda value: f"{value:,.0f}"),
            "Actual (MWh)": rows["value"].map(lambda value: "—" if pd.isna(value) else f"{value:,.0f}"),
            "Difference (MWh)": difference.map(lambda value: "—" if pd.isna(value) else f"{value:+,.0f}"),
        }
    )
    show.index = [""] * len(show)
    return show


def prepare():
    series = load_series(DATA_PATH.stat().st_mtime)
    registry = load_registry()
    bundle = load_model()
    model = bundle["model"]
    upcoming = next_hour_row(series)
    prediction = float(model.predict(upcoming[FEATURES])[0])
    observed = float(upcoming["observed_mwh"].iloc[0])
    recent = scored_history(series, model)
    return series, registry, upcoming, prediction, observed, recent


def cover():
    st.image(COVER_PATH, width="stretch")


def overview():
    registry = load_registry()
    last_hour = mae(registry, "persistence")
    last_week = mae(registry, "same_hour_last_week")

    st.title("Why the next hour?")
    st.markdown(
        "A facilities planner sees PJM’s next hour of demand **while that hour can still be planned**."
    )

    st.subheader("The problem")
    st.markdown(
        "PJM demand moves by tens of thousands of megawatthours between the night and late afternoon, "
        "and between a weekday and a weekend. The official number for an hour is published after that "
        f"hour is over, so the decision for it is already made. Guessing from the last hour misses by "
        f"**{last_hour:,.0f} MWh** on the validation window. Repeating the same hour last week misses by "
        f"**{last_week:,.0f} MWh**."
    )

    st.subheader("The benefit")
    st.markdown(
        "A higher next hour is the cue to shift flexible load before the hour starts: ease cooling, "
        "delay a batch of work, or wait to charge equipment. A flat or lower hour means those cuts can wait. "
        "The number is PJM’s total demand, so it times when the regional grid is tightening."
    )

    st.subheader("How it was solved")
    components.html(DIAGRAM, height=500, scrolling=False)


def baseline_table(registry):
    names = {
        "xgboost": "XGBoost",
        "random_forest": "Random forest",
        "linear": "Linear regression",
        "persistence": "Last hour",
        "same_hour_last_week": "Same hour last week",
    }
    table = pd.DataFrame(registry["models"]).sort_values("mae_mwh")
    table["Model"] = table["name"].map(names)
    table["Role"] = table["role"].str.capitalize()
    table["Validation MAE (MWh)"] = table["mae_mwh"].map(lambda value: f"{value:,.1f}")
    table["Validation RMSE (MWh)"] = table["rmse_mwh"].map(lambda value: f"{value:,.1f}")
    show = table[["Model", "Role", "Validation MAE (MWh)", "Validation RMSE (MWh)"]].reset_index(drop=True)
    show.index = [""] * len(show)
    return show


def metric_cards(items):
    for column, (label, value) in zip(st.columns(len(items), gap="medium"), items):
        with column.container(border=True):
            st.metric(label, value)


def prediction():
    _series, registry, upcoming, prediction_mwh, observed, recent = prepare()
    st.title("What is the next hour?")
    st.caption(
        "Demand values are from the U.S. Energy Information Administration. "
        "This figure is the LoadLine model, not an EIA forecast."
    )
    metric_cards(
        [
            ("Predicted next hour", f"{prediction_mwh:,.0f} MWh"),
            ("Latest observed hour", f"{observed:,.0f} MWh"),
            ("Predicted change from last hour", f"{prediction_mwh - observed:,.0f} MWh"),
        ]
    )
    st.write(
        f"Next hour: {upcoming['period'].iloc[0].strftime('%Y-%m-%d %H:%M UTC')}. "
        f"Based on demand through {upcoming['observed_period'].iloc[0].strftime('%Y-%m-%d %H:%M UTC')}. "
        f"Production model: {registry['production_model']}."
    )
    chart = recent.set_index("period")[["value", "predicted_mwh"]].rename(
        columns={"value": "Actual", "predicted_mwh": "Predicted"}
    )
    st.line_chart(
        chart,
        y=["Actual", "Predicted"],
        color=["#F44336", "#FFC107"],
        height=320,
    )
    st.subheader("Which model beat the baselines?")
    st.table(baseline_table(registry))


def monitoring():
    _series, registry, upcoming, prediction_mwh, _observed, recent = prepare()
    week = recent.loc[recent["period"] >= recent["period"].max() - pd.Timedelta(days=7)]
    week_mae = float(week["abs_error"].mean())
    validation_mae = mae(registry, registry["production_model"])
    limit = 1.25 * validation_mae
    st.title("Is the model still inside the line?")
    if week_mae > limit:
        st.subheader("Revise the model")
    metric_cards(
        [
            ("Last 7 days error", f"{week_mae:,.0f} MWh"),
            ("Validation error", f"{validation_mae:,.0f} MWh"),
            (
                "Demand vs training average",
                f"{week['value'].mean() - registry['train_mean_mwh']:,.0f} MWh",
            ),
        ]
    )
    st.write(
        "A week whose error is more than 25 percent above the validation error is marked for revision. "
        f"The line for that check is {limit:,.0f} MWh."
    )
    hourly = week.loc[:, ["period", "abs_error"]].sort_values("period")
    hourly["Hour (UTC)"] = hourly["period"].dt.strftime("%b %-d %H:%M")
    miss_chart = (
        alt.Chart(hourly)
        .mark_line(color="#1565C0")
        .encode(
            x=alt.X(
                "period:T",
                title=None,
                axis=alt.Axis(
                    labelExpr="utcFormat(datum.value, '%b %-d')",
                    tickCount=8,
                    labelAngle=0,
                    labelOverlap=True,
                ),
            ),
            y=alt.Y("abs_error:Q", title="Absolute error (MWh)"),
            tooltip=[
                alt.Tooltip("Hour (UTC):N", title="Hour (UTC)"),
                alt.Tooltip("abs_error:Q", title="Absolute error (MWh)", format=",.0f"),
            ],
        )
        .properties(height=240)
    )
    st.subheader("Where did this week miss?")
    st.altair_chart(miss_chart, use_container_width=True)
    st.subheader("How close were the last 10 calls?")
    st.caption(
        "Newest first. Difference is predicted minus actual. "
        "The top row is still ahead, so its actual is not published yet."
    )
    st.table(latest_prediction_table(recent, upcoming, prediction_mwh))


def _rejected_chart(observed, rejected):
    daily = observed.resample("D").max().dropna().rename("value").reset_index()
    history = alt.Chart(daily).mark_line(color="#1565C0").encode(
        x=alt.X(
            "period:T",
            title="Time (UTC)",
            axis=alt.Axis(labelExpr="utcFormat(datum.value, '%b %Y')"),
        ),
        y=alt.Y("value:Q", title="Megawatthours (log scale)", scale=alt.Scale(type="log")),
        tooltip=[
            alt.Tooltip("period:T", title="Day", format="%Y-%m-%d"),
            alt.Tooltip("value:Q", title="Highest kept hour", format=",.0f"),
        ],
    )
    spikes = alt.Chart(rejected).mark_circle(color="#F44336", size=90).encode(
        x="period:T",
        y=alt.Y("value:Q", scale=alt.Scale(type="log")),
        tooltip=[
            alt.Tooltip("period:T", title="Rejected hour", format="%Y-%m-%d %H:%M UTC"),
            alt.Tooltip("value:Q", title="Published value", format=",.0f"),
        ],
    )
    return (history + spikes).properties(height=320)


def _extreme_chart(frame, order):
    return (
        alt.Chart(frame)
        .mark_bar(color="#F44336")
        .encode(
            x=alt.X("month:N", sort=order, title="Month (UTC)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("hours:Q", title="Hours above the fence"),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("hours:Q", title="Hours", format=","),
            ],
        )
        .properties(height=280)
    )


def _change_chart(frame, order):
    return (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X(
                "hour:N",
                sort=order,
                title="Hour the step lands on (UTC)",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("change:Q", title="Median change (MWh)"),
            color=alt.condition(alt.datum.change < 0, alt.value("#F44336"), alt.value("#1565C0")),
            tooltip=[
                alt.Tooltip("hour:N", title="Hour"),
                alt.Tooltip("change:Q", title="Median change", format=",.0f"),
            ],
        )
        .properties(height=280)
    )


def _average_chart(frame, x_field, x_title, order, mark, color="#1565C0"):
    chart = (
        alt.Chart(frame).mark_line(color=color, point=True)
        if mark == "line"
        else alt.Chart(frame).mark_bar(color=color)
    )
    return chart.encode(
        x=alt.X(f"{x_field}:N", sort=order, title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("demand:Q", title="Average demand (MWh)"),
        tooltip=[
            alt.Tooltip(f"{x_field}:N", title=x_title),
            alt.Tooltip("demand:Q", title="Average demand (MWh)", format=",.0f"),
        ],
    ).properties(height=280)


def eda():
    series = load_series(DATA_PATH.stat().st_mtime)
    observed = series.dropna()

    st.title("What does the history show before a model is allowed to learn from it?")
    published, empty, average, low, high = (
        len(observed),
        int(series.isna().sum()),
        float(observed.mean()),
        float(observed.min()),
        float(observed.max()),
    )
    summary = [
        ("Published hours", f"{published:,}"),
        ("Empty hours", f"{empty:,}"),
        ("Average", f"{average:,.0f} MWh"),
        ("Lowest hour", f"{low:,.0f} MWh"),
        ("Highest hour", f"{high:,.0f} MWh"),
    ]
    metric_cards(summary)

    hour_labels = [f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}" for hour in range(24)]
    by_hour = observed.groupby(observed.index.hour).mean()
    hour_frame = pd.DataFrame({"hour": hour_labels, "demand": by_hour.reindex(range(24)).to_numpy()})
    low_hour = hour_labels[int(by_hour.idxmin())]
    high_hour = hour_labels[int(by_hour.idxmax())]
    st.subheader("Which hour is usually lowest, and which is highest?")
    st.caption(f"Average demand is lowest at {low_hour} UTC and highest at {high_hour} UTC.")
    st.altair_chart(_average_chart(hour_frame, "hour", "Hour (UTC)", hour_labels, "line"), use_container_width=True)

    delta = observed.diff()
    median_change = delta.groupby(delta.index.hour).median()
    down_hour = int(median_change.idxmin())
    up_hour = int(median_change.idxmax())
    down_share = float((delta[delta.index.hour == down_hour] < 0).mean())
    daily = observed.groupby(observed.index.floor("D")).agg(["min", "max", "count"])
    complete = daily.loc[daily["count"] >= 23]
    typical_span = float((complete["max"] - complete["min"]).median())
    st.subheader("When does demand usually jump or drop?")
    st.caption(
        f"The biggest typical drop is the step into {hour_labels[down_hour]} UTC, "
        f"a median of {abs(median_change.min()):,.0f} MWh, and it falls on {down_share:.0%} of those hours. "
        f"The biggest typical rise is the step into {hour_labels[up_hour]} UTC, "
        f"a median of {median_change.max():,.0f} MWh. "
        f"A full day usually covers {typical_span:,.0f} MWh from its lowest hour to its highest."
    )
    change_frame = pd.DataFrame({"hour": hour_labels, "change": median_change.reindex(range(24)).to_numpy()})
    st.altair_chart(_change_chart(change_frame, hour_labels), use_container_width=True)

    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = observed.groupby(observed.index.dayofweek).mean()
    day_frame = pd.DataFrame({"day": day_labels, "demand": by_day.reindex(range(7)).to_numpy()})
    weekday = float(observed[observed.index.dayofweek < 5].mean())
    weekend = float(observed[observed.index.dayofweek >= 5].mean())
    st.subheader("Do weekdays run higher than weekends?")
    st.caption(f"Weekdays average {weekday:,.0f} MWh. Weekends average {weekend:,.0f} MWh.")
    st.altair_chart(_average_chart(day_frame, "day", "Day (UTC)", day_labels, "bar"), use_container_width=True)

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    by_month = observed.groupby(observed.index.month).mean()
    month_frame = pd.DataFrame({"month": month_labels, "demand": by_month.reindex(range(1, 13)).to_numpy()})
    low_month = month_labels[int(by_month.idxmin()) - 1]
    high_month = month_labels[int(by_month.idxmax()) - 1]
    st.subheader("Which month peaks, and does winter keep up?")
    st.caption(
        f"Average demand peaks in {high_month} at {by_month.max():,.0f} MWh and is lowest in {low_month} "
        f"at {by_month.min():,.0f} MWh. January still averages {by_month.loc[1]:,.0f} MWh, close to the summer peak, "
        "so winter is a second high season."
    )
    st.altair_chart(
        _average_chart(month_frame, "month", "Month (UTC)", month_labels, "bar", color="#EF6C00"),
        use_container_width=True,
    )

    rejected = load_rejected_reports(DATA_PATH.stat().st_mtime)
    st.subheader("Which published hours are too wild to trust?")
    largest = rejected.iloc[0]
    st.caption(
        f"{len(rejected)} published hours sit above {DEMAND_CAP_MWH:,.0f} MWh and are removed before modeling. "
        f"The largest is {largest['value']:,.0f} MWh at {largest['period'].strftime('%Y-%m-%d %H:%M')} UTC. "
        f"The highest hour kept in the data is {high:,.0f} MWh."
    )
    st.altair_chart(_rejected_chart(observed, rejected), use_container_width=True)

    q1, q3 = observed.quantile([0.25, 0.75])
    high_fence = float(q3 + 1.5 * (q3 - q1))
    extreme = observed[observed > high_fence]
    extreme_counts = extreme.groupby(extreme.index.month).size().reindex(range(1, 13), fill_value=0)
    winter_counts = extreme_counts.loc[[12, 1, 2]]
    st.subheader("Where do the real high hours gather?")
    st.caption(
        f"{len(extreme):,} kept hours are above {high_fence:,.0f} MWh, the usual high fence. "
        f"Most fall in {month_labels[int(extreme_counts.idxmax()) - 1]}. "
        f"{month_labels[int(winter_counts.idxmax()) - 1]} is the winter cluster. "
        "Every unusual kept hour is on the high side."
    )
    extreme_frame = pd.DataFrame({"month": month_labels, "hours": extreme_counts.to_numpy()})
    st.altair_chart(_extreme_chart(extreme_frame, month_labels), use_container_width=True)


def main():
    st.set_page_config(page_title="LoadLine", layout="wide")
    st.navigation(
        [
            st.Page(cover, title="LoadLine", default=True),
            st.Page(overview, title="Why the next hour?"),
            st.Page(eda, title="What does the history show?"),
            st.Page(prediction, title="What is the next hour?"),
            st.Page(monitoring, title="Is the model inside the line?"),
        ]
    ).run()


if __name__ == "__main__":
    main()
