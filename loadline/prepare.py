"""Shared hourly series, features, and the next-hour row."""

from pathlib import Path

import pandas as pd

FEATURES = ["hour", "dow", "month", "lag_1", "lag_24", "lag_168", "roll_24", "roll_168"]
# PJM hourly demand peaks near 165,000 MWh. Larger published values are bad reports.
DEMAND_CAP_MWH = 180_000
VAL_DAYS = 14
TEST_DAYS = 14


def load_hourly_series(path):
    frame = pd.read_csv(path)
    frame["period"] = pd.to_datetime(frame["period"], utc=True)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame.loc[frame["value"] > DEMAND_CAP_MWH, "value"] = pd.NA
    frame = frame.sort_values("period").drop_duplicates("period", keep="last")
    hours = pd.date_range(frame["period"].min(), frame["period"].max(), freq="h", tz="UTC")
    series = frame.set_index("period")["value"].reindex(hours)
    series.index.name = "period"
    return series


def model_frame(series):
    work = series.to_frame("value")
    work["hour"] = work.index.hour
    work["dow"] = work.index.dayofweek
    work["month"] = work.index.month
    work["lag_1"] = work["value"].shift(1)
    work["lag_24"] = work["value"].shift(24)
    work["lag_168"] = work["value"].shift(168)
    work["roll_24"] = work["value"].shift(1).rolling(24).mean()
    work["roll_168"] = work["value"].shift(1).rolling(168).mean()
    return work.dropna(subset=FEATURES + ["value"]).reset_index()


def time_split(frame):
    test_start = frame["period"].max() - pd.Timedelta(days=TEST_DAYS)
    val_start = test_start - pd.Timedelta(days=VAL_DAYS)
    train = frame.loc[frame["period"] < val_start]
    valid = frame.loc[(frame["period"] >= val_start) & (frame["period"] < test_start)]
    test = frame.loc[frame["period"] >= test_start]
    return train, valid, test


def next_hour_row(series):
    observed = series.dropna()
    latest = observed.index.max()
    next_period = latest + pd.Timedelta(hours=1)
    past = observed.loc[:latest]
    return pd.DataFrame(
        [
            {
                "period": next_period,
                "hour": next_period.hour,
                "dow": next_period.dayofweek,
                "month": next_period.month,
                "lag_1": past.iloc[-1],
                "lag_24": past.iloc[-24],
                "lag_168": past.iloc[-168],
                "roll_24": past.iloc[-24:].mean(),
                "roll_168": past.iloc[-168:].mean(),
                "observed_mwh": float(past.iloc[-1]),
                "observed_period": latest,
            }
        ]
    )


def project_root():
    return Path(__file__).resolve().parents[1]
