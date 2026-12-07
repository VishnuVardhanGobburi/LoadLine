"""Train linear regression, random forest, and XGBoost, and store them in the model repository."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadline.prepare import FEATURES, load_hourly_series, model_frame, next_hour_row, time_split

DATA_PATH = ROOT / "data" / "pjm_api_hourly.csv"
REPO = ROOT / "model_repository"


def scores(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"mae_mwh": round(mae, 1), "rmse_mwh": round(rmse, 1)}


def main():
    series = load_hourly_series(DATA_PATH)
    frame = model_frame(series)
    train, valid, test = time_split(frame)
    x_train, y_train = train[FEATURES], train["value"]
    x_valid, y_valid = valid[FEATURES], valid["value"]

    models = {
        "linear": Pipeline(
            [("scale", StandardScaler()), ("model", LinearRegression())]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=7,
        ),
        "xgboost": XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=7,
            n_jobs=-1,
        ),
    }

    records = []
    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted[name] = model
        row = {"name": name, "role": "candidate", **scores(y_valid, model.predict(x_valid))}
        records.append(row)
        print(f"{name}: validation MAE {row['mae_mwh']:,.1f} MWh")

    records.append({"name": "persistence", "role": "baseline", **scores(y_valid, valid["lag_1"])})
    records.append(
        {
            "name": "same_hour_last_week",
            "role": "baseline",
            **scores(y_valid, valid["lag_168"]),
        }
    )
    candidates = [row for row in records if row["role"] == "candidate"]
    chosen = min(candidates, key=lambda row: row["mae_mwh"])
    baseline_mae = min(row["mae_mwh"] for row in records if row["role"] == "baseline")
    chosen["role"] = "production"
    accepted = chosen["mae_mwh"] < baseline_mae

    test_pred = fitted[chosen["name"]].predict(test[FEATURES])
    test_scores = scores(test["value"], test_pred)
    scored = test[["period", "value"]].copy()
    scored["predicted_mwh"] = test_pred
    scored["abs_error"] = (scored["value"] - scored["predicted_mwh"]).abs()
    scored.to_csv(ROOT / "data" / "api_test_predictions.csv", index=False)

    upcoming = next_hour_row(series)
    prediction = float(fitted[chosen["name"]].predict(upcoming[FEATURES])[0])

    REPO.mkdir(exist_ok=True)
    for name, model in fitted.items():
        folder = REPO / name
        folder.mkdir(exist_ok=True)
        joblib.dump(
            {"model": model, "features": FEATURES, "model_name": name, "region": "PJM"},
            folder / "model.joblib",
        )

    registry = {
        "production_model": chosen["name"],
        "region": "PJM",
        "target": "Next-hour PJM demand in megawatthours",
        "features": FEATURES,
        "accepted": accepted,
        "baseline_mae_mwh": baseline_mae,
        "train_rows": int(len(train)),
        "train_mean_mwh": round(float(train["value"].mean()), 1),
        "train_std_mwh": round(float(train["value"].std()), 1),
        "trained_through_utc": str(train["period"].max()),
        "scored_through_utc": str(test["period"].max()),
        "test": test_scores,
        "next_hour": {
            "period_utc": str(upcoming["period"].iloc[0]),
            "predicted_mwh": round(prediction, 1),
            "observed_period_utc": str(upcoming["observed_period"].iloc[0]),
            "observed_mwh": round(float(upcoming["observed_mwh"].iloc[0]), 1),
        },
        "models": records,
    }
    (REPO / "registry.json").write_text(json.dumps(registry, indent=2))
    joblib.dump(
        {"model": fitted[chosen["name"]], "features": FEATURES, "model_name": chosen["name"], "region": "PJM"},
        ROOT / "models" / "loadline_api_model.joblib",
    )
    (ROOT / "models" / "api_metrics.json").write_text(json.dumps(registry, indent=2))
    print(f"production model: {chosen['name']}")
    print(f"test MAE {test_scores['mae_mwh']:,.1f} MWh")
    print(f"next hour {registry['next_hour']['period_utc']} -> {prediction:,.0f} MWh")


if __name__ == "__main__":
    main()
