# LoadLine 15-minute team presentation

**Opening takeaway.** LoadLine turns publicly reported PJM electricity demand into a one-hour-ahead regional estimate, then shows how well the model has tracked recent demand. XGBoost reduced validation error by **62.5%** compared with reusing the most recent hour.

This is a nine-slide outline and speaker script for **three presenters**. The timing includes the demo, time to point out the visuals, and handoffs. Use the [technical guide](LoadLine%20Project%20Guide.md) for source references, exact calculations, and deeper preparation.

| Presenter | Time | Slides | Focus |
|---|---|---|---|
| Presenter 1 | 0:00–5:00 | 1–3 | Problem, data flow, and data quality |
| Presenter 2 | 5:00–10:00 | 4–6 | Features, model selection, and held-out results |
| Presenter 3 | 10:00–15:00 | 7–9 | Deployment, dashboard demo, and conclusion |

## Presenter 1 · Problem and data

### Slide 1 · When is the next hour likely to use more electricity? · 0:00–1:30

**Put on the slide**

- **User:** Facilities planner looking for regional demand context
- **Question:** How much electricity will the PJM grid use in the hour after the latest published observation?
- **Output:** One grid-wide demand estimate in MWh, with the change from the last observation

**Say**

> Imagine you are a facilities planner and want a quick sense of how electricity demand across the region is changing. You can look up the last reported figure, but you still have to judge whether demand is likely to rise or fall. LoadLine puts the latest observation and an estimate for the following hour on one page. It also shows recent model error so the planner has context for reading the estimate.
>
> We focused on PJM, the organization that coordinates wholesale electricity transmission in the region it serves. Our figure is PJM-wide, so a facility would need its own meter data for a building-level forecast. We report the energy associated with the hour in megawatthours. The U.S. Energy Information Administration supplies the actual historical observations. LoadLine generates the estimate itself.
>
> There are two questions we have to answer for this to help someone. First, can we do better than taking the latest number and assuming it will stay the same? Second, how can a user tell if the model has been making larger errors recently? I’ll start with how the data gets to the screen.

### Slide 2 · From EIA to the planner’s screen · 1:30–3:10

**Put on the slide**

```text
EIA actual demand → hourly refresh → CSV → prepare features → dashboard
                                                 ↓                ↑
                                   train and evaluate → saved model
```

Show the Prediction and Monitoring tabs as two outputs of the dashboard.

**Say**

> There are three jobs in this diagram. First, collecting data. The refresh script asks the EIA API for PJM’s hourly actual demand and updates a CSV, which is the project’s shared source of observations. Second, training. We clean those observations, turn them into examples, fit three candidate models, compare them with simple forecasts, and save the winner. We run this step when we choose to update the model.
>
> Third, serving. Streamlit loads the current CSV and the saved model. It constructs the inputs for one hour after the last valid observation, runs the model, and displays the result. It also uses the model to look back at recent hours where the outcome is already known. The same model can give a different estimate when a new observation arrives. This setup allows the dashboard to operate locally using the files already in the repository.
>
> Follow the lower branch in the diagram for a moment. That path stores the fitted model and its evaluation results. When the upper branch receives a new row, the dashboard can use the new observation right away once it loads the file. The original evaluation results are still available to explain why we selected that model.

### Slide 3 · Make the hourly series usable · 3:10–5:00

**Put on the slide**

- PJM, actual demand (`D`), hourly observations from 2019 onward
- Training snapshot had **69,526 raw rows**, **10 above the cutoff**, and **127 missing hours after cleaning**
- Eastern-time history averaged **94,271 MWh on weekdays** and **87,702 MWh on weekends**

**Say**

> Our starting point was a table of timestamps and demand values. We ask the EIA API for one respondent, PJM, and the actual-demand series. We parse the timestamps in UTC, convert the demand column to numbers, order the records, and create an hourly timeline. That timeline makes it possible to look back exactly 24 or 168 hours even when an observation is missing.
>
> A few historical readings were far outside the range of the series. We treat values above 180,000 MWh as missing. After accounting for those 10 values and the other gaps, we have 127 missing hourly slots in the training snapshot. We leave those gaps visible and train only on rows with a known target and complete inputs. A single gap can make several later rows unusable because a weekly rolling average depends on all 168 prior hours.
>
> To see why the hourly grid matters, imagine 3:00 is missing between 2:00 and 4:00. Three hours are still represented on the timeline. Making 3:00 explicit prevents us from accidentally treating 2:00 as the observation just one hour before 4:00 when we build the training table.
>
> We also saw a clear weekday and weekend difference in the history. That helped motivate the use of calendar context and recent demand. I’ll hand over to explain how we represent both in a model input row.

## Presenter 2 · Modeling and evidence

### Slide 4 · Predict one hour using the history before it · 5:00–6:40

**Put on the slide**

- Calendar fields for the target hour in UTC
- Demand **1**, **24**, and **168** hours before the target
- Mean demand over the preceding **24** and **168** hours
- Target label is actual demand for the hour being predicted

**Say**

> Suppose the model is predicting 17:00 UTC on Monday. The calendar inputs are the target hour, the weekday, and the month. The latest-demand feature uses the actual value at 16:00. The daily lag uses 17:00 on Sunday, and the weekly lag uses 17:00 the previous Monday. Those inputs capture immediate momentum, a typical daily pattern, and a typical weekly pattern.
>
> The two averages tell us whether the surrounding day or week has been generally high or low. The code shifts the data back one hour before computing either average, so the row only includes demand measured before the target. We already know the target’s calendar information. Its demand becomes the label after that hour is reported. Once this table exists, the forecasting task becomes ordinary regression from eight inputs to one continuous demand value.
>
> In the checkout example, the previous-hour reading was 94,418 MWh. Demand at the same hour the day before was 89,324 MWh, and the prior-day average was about 90,263 MWh. Those numbers represent three different aspects of recent demand. The model learns from past rows how to use them together.

### Slide 5 · XGBoost earned the lowest validation error · 6:40–8:45

**Put on the slide**

**Train** 66,317 rows → **Validate** 336 rows → **Test** 337 rows

| Model or baseline | Validation MAE (MWh) |
|---|---:|
| **XGBoost** | **626.7** |
| Random forest | 678.2 |
| Linear regression | 1,446.4 |
| Repeat the latest hour | 1,670.0 |
| Repeat the same hour last week | 4,880.3 |

**Say**

> We split the examples chronologically. Earlier observations train the models. The next 14 days let us choose among the candidates. A second window of about 14 days gives us a held-out result. This mirrors forecasting later hours with a model trained on earlier ones.
>
> Linear regression learns one weighted relationship between the features and demand. A random forest averages the results of many trees. XGBoost builds the trees in sequence, so later trees can improve the existing prediction. We also evaluated two forecasts that require no fitting. The first repeats the most recent demand reading, which is a meaningful benchmark when adjacent hours tend to be similar. The second repeats demand from the same hour a week earlier.
>
> Each candidate sees the same inputs and gets scored on the same validation hours. That makes the table a fair comparison for this period. A 600 MWh average miss by itself is hard to interpret. If repeating the latest reading had achieved the same result, the extra modeling work would have bought us little on this benchmark.
>
> The table uses mean absolute error. Imagine we miss by 200 MWh in one hour and 600 MWh in another. Their average absolute error is 400 MWh. Here, XGBoost came in at 626.7 MWh, the lowest result on validation. That is about 62.5 percent below the strongest baseline, which just repeated the latest observation. Random forest was the closest trained candidate at 678.2 MWh.

### Slide 6 · What we learned from the held-out hours · 8:45–10:00

**Put on the slide**

- Held-out XGBoost **MAE 731.7 MWh** and **RMSE 1,003.4 MWh**
- Same-period persistence MAE **1,650.1 MWh**, recalculated from test observations
- Evaluation reflects repeated one-hour estimates over the saved test window

**Say**

> After selecting XGBoost, we tested it on the later 337 hours. The average absolute miss was 731.7 MWh. The root mean squared error was 1,003.4 MWh. RMSE gives larger misses more weight, so presenting both metrics tells us more than quoting one number. On those same test rows, repeating the previous reading had an average miss of about 1,650 MWh.
>
> These figures summarize all the test hours together. For a specific hour, the estimate could be much closer or farther away. If we want to know when the misses were concentrated, we can inspect the saved actual and predicted values by timestamp.
>
> This is evidence that the model added value in the measured window. Our test repeatedly advances one hour at a time using actual observations from preceding hours. A wider seasonal evaluation would tell us how reliably these gains hold through different demand conditions. XGBoost is the saved model that the dashboard loads. I’ll hand over to show how the model and the updated demand reach the user.

## Presenter 3 · Deployment, demo, and conclusion

### Slide 7 · Updating demand and retraining are two jobs · 10:00–11:30

**Put on the slide**

- GitHub Actions polls EIA on an hourly schedule and commits changed demand data
- Streamlit loads the CSV and the saved XGBoost model
- Team-run training script regenerates the models, registry, and test results

**Say**

> The scheduled GitHub job uses a repository secret to access EIA. It starts from the last timestamp already saved, merges newly published hours, and pushes the CSV if there is a change. In the intended cloud setup, Streamlit takes the source files from the repository. A local app can read the same files. The model has already been fit and stored, so computing an estimate from the new inputs is quick.
>
> If EIA has published nothing new and the latest value is unchanged, the job leaves the file alone. The repository history can show when new demand data was committed, and the dashboard timestamp tells you what the app actually loaded.
>
> The refresh job updates what the model sees. Retraining is the separate step that changes what the model learned. We leave that decision with the team and provide a monitoring view to support it. Also, when we say next hour, we mean the hour after the latest usable EIA reading. During the demo I’ll point out both timestamps, because there can be a delay between an operating hour and publication.

### Slide 8 · Live demo of Prediction and Monitoring · 11:30–13:40

Open the dashboard before the talk. Use the values on your screen if you rehearse with a newer CSV. The figures below are from the verified checkout.

| Time | What to show | What to say |
|---|---|---|
| 11:30–12:05 | **Prediction** tab and timestamp line | “The latest reported demand for this checkout was 94,418 MWh at 16:00 UTC. LoadLine estimates 93,906 MWh for 17:00 UTC. The third card shows an expected drop of 512 MWh from the previous reading. That comparison is available as soon as the forecast runs.” |
| 12:05–12:30 | Hover around one recent point on the actual-versus-predicted line chart | “Here we can compare both lines for hours where the actual is already known. When they move apart, that is a model error for the same hour. The chart is recomputed from recent hours using the saved model.” |
| 12:30–13:15 | Open **Monitoring**. Point to **713**, **627**, and the **783** threshold | “The weekly average absolute error was 713 MWh. The original validation MAE was about 627. Our review rule allows the weekly value to reach 125 percent of the validation MAE, about 783 MWh. This week stayed below that threshold, so the screen says ‘Monitor is quiet.’ A week above the line makes the screen say ‘Revise the model.’” |
| 13:15–13:40 | Point to the model table and daily error bars | “The model table gives us the original comparison. The bars show which recent days contributed to the weekly error. The number for demand versus the training average provides additional context about the demand level.” |

### Slide 9 · What LoadLine delivers and what we would improve · 13:40–15:00

**Put on the slide**

- One short-horizon PJM estimate with an observation timestamp and recent error
- XGBoost beat the strongest validation baseline by **62.5%**
- Next engineering priority is trustworthy hourly inputs and forecast tracking

**Say**

> LoadLine connects a public data feed to a repeatable forecasting workflow. We can trace the estimate from the raw observation through its eight inputs to the saved model, and the dashboard makes the model’s recent performance visible.
>
> The first improvement would be to make the timestamp rules stronger. The app should detect when the input file changes, and the live feature builder should always count back by clock hour even if an observation is missing. We would also record forecasts at the time they are issued so monitoring can compare the prediction the planner actually saw with what happened later. After that, broader seasonal testing and adding weather would help determine where a demand-only model needs more context.
>
> We would keep the same basic comparison as we make those changes. Check the new version on later observations, measure it against a simple baseline, and see how performance changes across the different periods.
>
> Our main result is that a relatively small set of demand and calendar inputs improved on a strong simple baseline in the periods we tested. The dashboard makes that result something a user can inspect. Thank you.

## Rehearsal and fallback

From the project folder, use Python 3.13 for the rehearsal. These commands create a temporary environment and use the verified XGBoost version for the saved model. Initial dependency installation needs network access. Once installed, the app serves the checked-in CSV and model without calling EIA.

```bash
loadline_demo_env=$(mktemp -d)
python3.13 -m venv "$loadline_demo_env"
"$loadline_demo_env/bin/python" -m pip install -r requirements.txt 'xgboost==3.4.1' 'streamlit==1.51.0'
"$loadline_demo_env/bin/python" -m streamlit run app/streamlit_app.py
```

Open [the local dashboard](http://localhost:8501). Check the target timestamp and both tabs before sharing your screen. If you replace the CSV while Streamlit is running, restart the process or clear its cache and check the timestamp again. The Dockerfile uses a different Python version, so this rehearsal follows the native Python path verified with the saved model.

**Backup slide if the demo cannot open.** Use the repository snapshot values below and walk through them in the same order. This also works for a talk recorded after the snapshot has aged.

| Prediction from the Dec 7 checkout | Monitoring from the same checkout |
|---|---|
| Latest observation **94,418 MWh**, 16:00 UTC | **713 MWh** weekly MAE |
| Forecast **93,906 MWh**, 17:00 UTC | **627 MWh** validation MAE, rounded |
| Forecast change **−512 MWh** | **783 MWh** review threshold, rounded |
| Model **XGBoost** | **Monitor is quiet** |

## Questions the team should be ready for

| Question | Suggested answer |
|---|---|
| **Why is this a forecasting project if you already have actual demand?** | The actual reading tells us about a completed reporting hour. The model estimates demand for the following timestamp using what is available. |
| **Why use PJM?** | The project is scoped to one regional series with years of hourly data, so the team could build and evaluate an end-to-end workflow on a consistent target. |
| **What makes this forecast useful to a facilities planner?** | The estimate and change give a quick indication of regional demand direction and scale. A site-specific decision would also use the facility’s meter data and local context. |
| **Why does the dashboard forecast differ from the Word report?** | The report’s 98,878 MWh example uses data through Dec 6 at 22:00 UTC. The reviewed checkout has observations through Dec 7 at 16:00 UTC. Streamlit calculates a fresh forecast from the CSV it loads. |
| **What does 62.5% refer to?** | Validation MAE fell from 1,670.0 MWh with persistence to 626.7 MWh with XGBoost. It is a relative reduction in error on that validation window. |
| **Why did XGBoost perform better?** | Boosted trees can use nonlinear relationships between time and recent load. Their lower validation error is the evidence for selecting them here. The experiment did not isolate which modeling choice caused the gain. |
| **Did you use the test data to choose the model?** | The training script fits on earlier hours and selects on validation. It scores the selected candidate on test afterward. Each test forecast can use actual readings from earlier timestamps in that test window. |
| **What if demand suddenly changes because of weather or a holiday?** | Recent readings may reflect some effects after they begin. The model has no direct weather or holiday input, so a sharp change can cause a large error. Wider backtests and additional features would help evaluate that. |
| **Are these forecasts always one hour into the future?** | The target timestamp is one hour after the latest valid reading. EIA says same-day demand is typically published about an hour after the operating hour. The wall-clock lead time depends on publication and refresh timing. |
| **Is the seven-day error the same as the test error?** | The seven-day metric back-scores the most recent scorable hours with the loaded model. The test score comes from a fixed historical evaluation period. |
| **Does a revision warning retrain the model?** | It displays a status for the team. The training script runs manually. In the current script, the baseline acceptance flag records whether the candidate passed, while promotion itself still happens either way. |
| **Why use a CSV in Git?** | It makes the data easy to share with the deployed app and lets teammates rehearse from the same snapshot. A frequently changing, larger dataset would benefit from a separate data store and explicit timestamps for data freshness. |

**Precision for the whole team.** Say “regional demand,” “MWh,” and “one hour after the latest usable observation.” Keep validation MAE **626.7**, test MAE **731.7**, and the checkout’s weekly MAE **712.7** tied to their respective periods.
