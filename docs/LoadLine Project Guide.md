# LoadLine project guide

LoadLine estimates **total electricity demand across the PJM grid for the hour after the latest usable observation from the U.S. Energy Information Administration (EIA)**. A facilities planner can compare the estimate with the latest reported demand and look at how closely recent estimates tracked the grid. The project builds its own forecast from public demand history. Its full workflow includes data collection, time-series feature engineering, model comparison, a Streamlit dashboard, and a check for deteriorating performance. [Project report](../LoadLine_Documentation.docx) · [Dashboard](../app/streamlit_app.py)

## 1. The problem and why the approach fits

PJM Interconnection is a regional transmission organization that coordinates the movement of wholesale electricity in its region. LoadLine’s intended user is a facilities planner who wants a quick regional reference for the next reported hour. For example, the planner can see whether the load level is expected to rise from the latest observation and how large that change might be. The output is a single grid-wide point estimate in **megawatthours (MWh)**, energy over the reporting hour. A plant or building would need its own demand data to estimate its consumption. [About PJM](https://www.pjm.com/about-pjm.aspx) · [EIA Hourly Electric Grid Monitor](https://www.eia.gov/electricity/930-content/about.html)

This is a **supervised regression** problem. Historical demand at the target hour is the label. Demand from earlier hours and the target hour’s calendar fields are the inputs. The series has short-term momentum and recurring hourly and weekly patterns. In the model-building snapshot, average weekday demand was approximately 94,271 MWh in Eastern time, versus 87,702 MWh on weekends. Combining recent measurements with calendar context lets the model learn situations where demand usually rises or falls. The exploratory comparison uses Eastern time, while the code derives model calendar features in UTC. [Project report](../LoadLine_Documentation.docx) · [Feature construction](../loadline/prepare.py)

## 2. Architecture and data flow

```mermaid
flowchart LR
    EIA["EIA actual PJM demand"] --> REF["GitHub Actions refresh"]
    REF --> CSV["Hourly demand CSV"]
    CSV --> FEAT["Clean UTC series and build features"]
    FEAT --> TRAIN["Manual training and evaluation"]
    TRAIN --> ART["Saved winner and model registry"]
    FEAT --> APP["Streamlit dashboard"]
    ART --> APP
    APP --> P["Prediction tab"]
    APP --> M["Monitoring tab"]
```

The **refresh** path updates the observations. The **training** path fits and saves models when someone runs it. The **serving** path reads the observations and saved model, then recalculates the forecasts. New demand can change the answer while the model’s fitted parameters stay fixed. [Refresh workflow](../.github/workflows/refresh_demand.yml) · [Training script](../scripts/register_models.py) · [Dashboard](../app/streamlit_app.py)

## 3. Ingestion and data quality

1. `loadline/ingest.py` calls EIA’s hourly regional data endpoint with respondent `PJM`, type `D` for actual demand, and the `value` field. It sorts by `period` and pages through up to 5,000 records at a time. The API key comes from the `EIA_API_KEY` environment variable or a local `.env` file. [Ingestion code](../loadline/ingest.py) · [EIA API dataset](https://www.eia.gov/opendata/browser/electricity/rto/region-data)
2. For an existing CSV, the incremental job queries from the most recent stored timestamp. It can append new hours or replace a revised value at that timestamp. It keeps the latest record per timestamp, sorts the merged data, and replaces the CSV via a temporary file. A no-change run leaves the CSV alone. The full-pull script fetches all available history and can repeat hourly with `--hourly`. [Incremental refresh](../scripts/update_demand.py) · [Full download](../scripts/pull_demand.py) · [Merge and write](../loadline/ingest.py)
3. `loadline/prepare.py` parses timestamps as UTC and demand as numeric, marks readings above 180,000 MWh as missing, sorts and deduplicates timestamps, and reindexes onto a complete hourly timeline. The CSV remains raw. The cleaned series keeps gaps visible, and an hour becomes eligible for model training or back-scoring when the target and all eight features exist. A gap can remove multiple later examples because the weekly rolling mean needs 168 preceding hourly measurements. [Preparation code](../loadline/prepare.py)

### What is in the checkout

| Measure | Saved model’s data snapshot | Checked-in CSV at `8caf6a8` |
|---|---:|---:|
| First timestamp, UTC | Jan 1, 2019, 00:00 | Jan 1, 2019, 00:00 |
| Last timestamp, UTC | Dec 6, 2026, 22:00 | Dec 7, 2026, 16:00 |
| Raw rows | 69,526 | 69,544 |
| Values above the cap | 10 | 10 |
| Missing hours after cleaning | 127 | 127 |
| Rows with complete model inputs and labels | 66,990 | 67,008 |

The 127 missing hours comprise 116 records with blank values, 10 readings removed by the cap, and one timestamp absent from the CSV. The cleaned demand range in this checkout is 56,260–176,085 MWh, with a median of about 89,646 MWh. These counts describe the local data at the reviewed commit. [Hourly data](../data/pjm_api_hourly.csv) · [Registry](../model_repository/registry.json)

## 4. How one training row works

Let `t` be the hour whose demand the model is learning to predict. The target is `value(t)`. Every demand-derived feature refers to a time before `t`.

| Input | What it means for target hour `t` |
|---|---|
| `hour` | Target’s UTC hour, from 0 to 23 |
| `dow` | Target’s UTC weekday, from 0 for Monday to 6 for Sunday |
| `month` | Target’s UTC month, from 1 to 12 |
| `lag_1` | Actual demand at `t − 1 hour` |
| `lag_24` | Actual demand at `t − 24 hours` |
| `lag_168` | Actual demand at `t − 168 hours`, the same UTC hour one week earlier |
| `roll_24` | Average actual demand from `t − 24` through `t − 1` |
| `roll_168` | Average actual demand from `t − 168` through `t − 1` |

If the forecast is for 17:00 UTC, the first lag uses 16:00 UTC. The daily lag uses 17:00 UTC the previous day, and the weekly lag uses 17:00 UTC the previous week. `shift(1)` before each rolling mean keeps the target’s own demand out of those averages. Each test prediction uses available actuals from prior hours, including earlier hours in the test period. This evaluates repeated one-hour-ahead estimation with fresh observations. [Feature construction](../loadline/prepare.py)

The checkout’s forecast row for **Dec 7, 2026, at 17:00 UTC** contains `hour=17`, `dow=0`, `month=12`, `lag_1=94,418`, `lag_24=89,324`, `lag_168=98,044`, `roll_24=90,262.83`, and `roll_168=93,819.25`. The last 168 hours in this example are complete, so the live inputs match the intended UTC offsets. [Forecast row builder](../loadline/prepare.py#L48) · [Hourly data](../data/pjm_api_hourly.csv)

## 5. Training, model selection, and results

The training script orders examples by time. It fits all candidates on the same training rows and uses validation to choose the candidate with the lowest MAE. The test period comes after validation and is reserved for evaluating the chosen model. A random split could make the evaluation less representative of forecasting later observations. The saved winner is the fitted training model, with no train-plus-validation refit in the script. [Chronological split](../loadline/prepare.py#L39) · [Training script](../scripts/register_models.py#L31)

| Split | Rows | UTC range in the saved run |
|---|---:|---|
| Training | 66,317 | Jan 8, 2019, 00:00 through Nov 8, 2026, 21:00 |
| Validation | 336 | Nov 8, 2026, 22:00 through Nov 22, 2026, 21:00 |
| Held-out test | 337 | Nov 22, 2026, 22:00 through Dec 6, 2026, 22:00 |

The windows are defined using 14-day time offsets. The test includes both endpoint timestamps, which gives it 337 hourly rows in this run. Training begins a week after the raw data starts because of the longest lag. [Split code](../loadline/prepare.py#L39) · [Test predictions](../data/api_test_predictions.csv)

| Model or baseline | How it estimates demand | Validation MAE (MWh) | Validation RMSE (MWh) |
|---|---|---:|---:|
| **XGBoost** | Adds 300 boosted regression trees in sequence, using squared error as the training objective | **626.7** | **857.4** |
| Random forest | Averages 200 regression trees trained with randomized sampling | 678.2 | 904.8 |
| Linear regression | Fits one weighted combination of the eight features after scaling | 1,446.4 | 1,920.8 |
| Persistence | Repeats the latest observed hour using `lag_1` | 1,670.0 | 2,237.3 |
| Same hour last week | Repeats `lag_168` | 4,880.3 | 5,719.8 |

**MAE** is the average absolute difference between prediction and actual. It answers how many MWh the model missed by on average in a specific sample. **RMSE** squares errors before averaging and taking the square root, so larger misses count more. Both are measured in MWh. XGBoost reduced validation MAE by **62.5%** relative to persistence, the stronger baseline, and by **7.6%** relative to the random forest. Its held-out test MAE was **731.7 MWh** and RMSE was **1,003.4 MWh**. On the same 337 test rows, persistence had a MAE of 1,650.1 MWh, making the test reduction **55.7%**. That extra comparison was recomputed from the test timestamps. The reported errors describe these windows, and wider seasonal backtests would establish how stable the gains are. [Model registry](../model_repository/registry.json) · [Scoring code](../scripts/register_models.py#L25) · [Test predictions](../data/api_test_predictions.csv)

The script writes all three fitted candidates under `model_repository/`, writes its metadata to `registry.json`, and copies the winning model into `models/loadline_api_model.joblib` for the app. It also writes an identical metrics JSON to `models/api_metrics.json` and the test forecasts to `data/api_test_predictions.csv`. At the reviewed commit, the two XGBoost bundles match byte for byte, as do the two JSON files. The bundles contain the model, feature names, model identifier, and region. The app reads the production bundle and the registry. [Artifact writes](../scripts/register_models.py#L94) · [App inputs](../app/streamlit_app.py#L15)

## 6. Serving and monitoring

**Prediction tab.** The app loads the demand CSV and XGBoost bundle, finds the most recent valid observation, constructs the inputs for one hour later, and calls `predict`. It shows the predicted demand, observed demand, and `prediction − observed`. That difference is the forecast change from the latest baseline level. Forecast error can be measured when the target hour’s actual demand is available. The chart recomputes actual versus predicted on the latest 336 scorable rows, approximately 14 days when the hourly data are complete. [Prediction tab](../app/streamlit_app.py#L37)

**Monitoring tab.** The app calculates the MAE for rows within seven days of the most recent *scorable* hour, including the boundary. When data are complete this returns 169 rows. It compares that MAE to `1.25 × 626.7 = 783.375 MWh`. If the weekly error is strictly greater, it displays **Revise the model**. Otherwise it displays **Monitor is quiet**. It also shows recent mean actual demand minus the training mean of 92,527.1 MWh, the validation comparison table, and UTC daily averages of absolute error. Demand versus the training average is context for the user. The status rule checks weekly MAE. [Monitoring tab](../app/streamlit_app.py#L78) · [Training statistics](../model_repository/registry.json)

| Reading | Dec 6 modeling snapshot | Dec 7 reviewed checkout |
|---|---:|---:|
| Latest observed UTC hour | Dec 6, 22:00 | Dec 7, 16:00 |
| Target UTC hour | Dec 6, 23:00 | Dec 7, 17:00 |
| Latest observed demand | 94,318 MWh | 94,418 MWh |
| Model forecast, rounded as in the app | 98,878 MWh | 93,906 MWh |
| Forecast change, rounded | +4,560 MWh | −512 MWh |
| Weekly MAE, rounded | 664 MWh | 713 MWh |
| Monitor status | Monitor is quiet | Monitor is quiet |

The Word report rounds the held-out test MAE to 732 MWh. The dashboard’s status comes from the rolling week, which used a different set of hours. The registry’s next-hour example is fixed at training time, and the dashboard recalculates the forecast from the loaded CSV. In December, 16:00 and 17:00 UTC correspond to 11:00 a.m. and noon Eastern Standard Time. [Project report](../LoadLine_Documentation.docx) · [Registry snapshot](../model_repository/registry.json) · [Dashboard formulas](../app/streamlit_app.py#L45)

## 7. Deployment and operating the project

- **GitHub Actions.** The checked-in job is scheduled at minute zero of each hour, with a manual dispatch option. It uses Python 3.11, installs pandas and requests, reads the repository secret, calls `scripts/update_demand.py`, and commits and pushes the demand CSV only when it changed. A concurrency group controls overlapping refresh jobs. GitHub can delay scheduled jobs, especially at the start of an hour. [Workflow](../.github/workflows/refresh_demand.yml) · [GitHub scheduling documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
- **Streamlit Community Cloud.** The intended deployment uses the GitHub repository as the source and `app/streamlit_app.py` as the entry point. Streamlit copies repository changes for a connected deployment. The app needs the committed CSV, registry, and production bundle. The EIA key belongs to the refresh process. The deployed URL and deployed freshness were outside the local verification. [Project report](../LoadLine_Documentation.docx) · [Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/edit-your-app)
- **Docker Compose.** The Dockerfile copies the app and artifacts into a Python 3.11 image, serves Streamlit on port 8501, and Compose mounts the host `data/` directory into the container. The Compose configuration parsed successfully. The local Docker daemon socket was inaccessible during review, so container startup remains unverified. The verified rehearsal path uses Python 3.13 as described in the presentation guide. [Dockerfile](../Dockerfile) · [Compose configuration](../docker-compose.yml)
- **Manual retraining.** Run `python scripts/register_models.py` against the CSV when the team decides to refresh the models. This recalculates the time splits from the latest scorable timestamp and overwrites the model and evaluation files. Run `python scripts/pull_demand.py` first if a fresh full history is needed. The monitoring message and the hourly job leave the retraining decision to the team. [Full pull](../scripts/pull_demand.py) · [Training script](../scripts/register_models.py) · [Workflow](../.github/workflows/refresh_demand.yml)

## 8. Limitations that matter in a presentation

| Finding | Practical consequence and improvement |
|---|---|
| **Forecast time follows the data timestamp.** The next target is the latest valid hour plus one. EIA says demand typically arrives about an hour after the operating hour, and scheduling and deployment add delay. | On screen, point to the observation and target timestamps. Depending on publication time, the result may estimate an hour that is already underway or complete. For a wall-clock lead-time claim, measure publication latency and log forecasts with their issue times. |
| **The local CSV cache can stay stale.** `load_series()` uses `st.cache_data` with no expiry, file fingerprint, or cache key argument. A same-process file update reproduced this. | A warm process can keep the prior series after the file changes. Clear the cache or restart for the rehearsal if the timestamp is stale. A file modification timestamp in the cache key and a freshness indicator would make updates explicit. |
| **Forecast inputs and training inputs handle gaps differently.** Training uses a complete hourly index, while `next_hour_row` drops missing values before counting back by row. | With a recent gap, the 24th or 168th previous observation can refer to the wrong hour. A synthetic gap reproduced this. Build both paths using timestamp offsets and define what to display if the input window is incomplete. |
| **The baseline check is recorded but unenforced.** Validation chooses the best learned model and computes `accepted`, then writes it as the production winner even if `accepted` is false. | Say XGBoost beat the baselines in the saved run. A future run that fails the check can still replace the bundle. Make promotion conditional and keep the previous approved model available. |
| **Monitoring recomputes historical predictions with the currently loaded model.** There is no log of forecasts as originally issued. | The weekly metric is a recent retrospective score. It can differ from real serving performance when the input feed is revised, the forecast inputs had gaps, or a newly trained model is used for back-scoring. Store forecasts with target time, issue time, and model version to measure operational performance. |
| **Validation and test span about one month total.** The demand-only feature set excludes weather, holidays, events, and economic signals. | The results establish performance for the recorded windows. Rolling seasonal evaluations and point-in-time weather forecasts would test performance through heat waves, cold snaps, and holidays. The one-sided cap and absent uncertainty interval also matter when interpreting extreme demand. |
| **Refresh starts at the latest stored timestamp.** EIA can revise older observations. | Old gaps and revisions can persist in the local CSV until a full download. A rolling backfill window could reconcile them while keeping the incremental job small. |
| **Serialization and runtime versions matter.** The production bundle was saved with XGBoost 3.4.1, which requires Python 3.12 or newer. The Dockerfile uses 3.11 and `requirements.txt` is unpinned. | Docker may resolve an older XGBoost version. Compatibility for a serialized XGBoost memory snapshot across versions is uncertain. Match the serving runtime to the model and pin dependencies, or export the fitted XGBoost model in its native format. The local Python 3.13 dashboard check used XGBoost 3.4.1. |

[Data availability and revisions](https://www.eia.gov/electricity/930-content/about.html) · [Streamlit caching](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_data) · [Preparation and forecast](../loadline/prepare.py) · [Selection and promotion](../scripts/register_models.py#L78) · [XGBoost 3.4.1 requirements](https://pypi.org/project/xgboost/3.4.1/) · [XGBoost serialization](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html)

## 9. File map

| Path | Role |
|---|---|
| [`LoadLine_Documentation.docx`](../LoadLine_Documentation.docx) | Original project report with intended user, exploratory results, model scores, and serving description |
| [`loadline/ingest.py`](../loadline/ingest.py) | API key lookup, paginated querying, incremental merge, and file replacement |
| [`loadline/prepare.py`](../loadline/prepare.py) | Cleaned series, shared feature definitions, time split, and upcoming-hour row |
| [`loadline/__init__.py`](../loadline/__init__.py) | Python package marker |
| [`scripts/pull_demand.py`](../scripts/pull_demand.py) | Initial or full historical pull, with an optional loop |
| [`scripts/update_demand.py`](../scripts/update_demand.py) | Incremental refresh entry point for GitHub Actions |
| [`scripts/register_models.py`](../scripts/register_models.py) | Training, validation, test scoring, and artifact writes |
| [`data/pjm_api_hourly.csv`](../data/pjm_api_hourly.csv) | Raw observations and EIA metadata |
| [`data/api_test_predictions.csv`](../data/api_test_predictions.csv) | Held-out timestamps, actuals, predictions, and absolute errors |
| [`model_repository/`](../model_repository/) | Candidate bundles and registry, including the selected XGBoost bundle |
| [`models/`](../models/) | App-facing winner bundle and duplicate metrics JSON |
| [`app/streamlit_app.py`](../app/streamlit_app.py) | Prediction and monitoring UI |
| [Refresh workflow](../.github/workflows/refresh_demand.yml) | Hourly schedule, secret injection, and conditional CSV commit |
| [`requirements.txt`](../requirements.txt), [`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml) | Python dependencies, container image, port, and host data mount |
| [`.gitignore`](../.gitignore) and [`.dockerignore`](../.dockerignore) | Exclude local secrets and development files from Git or Docker build inputs |

## 10. Verification and rehearsal

The saved candidate bundles reproduced all three registry validation scores. The production bundle reproduced every saved test prediction and the report’s forecast example. Running the full training script in a temporary copy, with the CSV cut off at the saved run’s last timestamp, reproduced every registry field as well. A Streamlit AppTest run with the actual bundle verified both tabs, the metrics, model table, and charts on the Dec 7 checkout. Mocked EIA responses exercised pagination, initial download, no-change detection, append, and revision of the latest value. These checks used local files and mocked responses. Live EIA requests, hosted Streamlit behavior, and a running container remain unverified. [Team presentation and demo walkthrough](LoadLine%20Presentation.md)
