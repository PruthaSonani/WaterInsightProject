# WaterInsight – Water Consumption Prediction and Demand Intelligence

WaterInsight estimates how much **residential water** an area needs from five inputs: total population, number of households, month, temperature and rainfall. It needs **no historical consumption data**.

## 1. Prediction inputs and outputs

| Input | Definition (matches the training data) |
|---|---|
| Total population | Residents of the area |
| Number of households | Occupied households |
| Month | January – December |
| Temperature (°C) | **Monthly mean** air temperature: average of all days and nights of the month (not the daily maximum) |
| Rainfall (mm) | **Monthly total** precipitation (not a daily average) |

| Output | Calculation |
|---|---|
| Average household size | population ÷ households |
| Litres per person per day | model prediction |
| Litres per household per day | per person × household size (an average for a typical household) |
| Total daily requirement (L and m³) | per person × population |
| Total monthly requirement (L and m³) | daily × days in the month (**February = 28 days**, a non-leap year) |

Each output also has an indicative multiplicative range. The nominal central 80% range is calibrated from the 10th and 90th percentiles of grouped out-of-fold log residuals from the 59 development cities. On the separate 15-city held-out test set, observed coverage was 69.9%, below the nominal 80%; therefore the range is indicative, not guaranteed. Inputs that are invalid (e.g. households > population, negative rainfall) are rejected. Valid inputs outside the training range give a prediction with a warning.

## 2. Dataset

| Source | Content |
|---|---|
| Chinnasamy et al. (2021), *Municipal water use dataset for 126 CONUS cities*, HydroShare, CC BY-SA 4.0 – https://www.hydroshare.org/resource/feb5af8990914ce2b28f18b10d65c2a2/ | Actual monthly **billed residential** water use (US gallons) and utility service population |
| U.S. Census Bureau, ACS 5-year table **B11001** – https://data.census.gov/table/ACSDT5Y2017.B11001 | Number of **households** (occupied housing units, not total housing units) per city and year |
| U.S. Census Bureau, ACS 5-year table **B01003** – https://data.census.gov/table/ACSDT5Y2017.B01003 | City population, used only to check service-area compatibility |
| NASA POWER monthly API – https://power.larc.nasa.gov/ | Monthly mean 2 m temperature and precipitation at each city |

**Final dataset:** 6,480 city-months from **74 US cities in 29 states**, 2010–2017. The source files are joined on the Census place ID, year and month. Nothing was imputed: after integration there are no missing values and no duplicate city-months.

Thirty utilities were excluded because their service population differed by more than ±20% from the Census city population. Their Census household counts would describe different people (implied household sizes of up to 17 persons). Another 22 utilities report only total use and are excluded. 215 extreme months (3.3%) are flagged and **kept**.

## 3. Prediction methodology

Four approaches were compared with **grouped cross-validation by city**, where each validation fold contains only cities the model has not seen:

| Approach | Per-capita MAE (L/person/day) | Total-demand MAPE |
|---|---|---|
| **A – per-capita from weather + season, × population** | **87.0 (best model)** | **27.3%** |
| B – per-capita from demographics + weather + season, × population | 90.6 (best model) | 28.9% |
| C – total demand directly from demographics + weather + season | 90.8 (best model) | 29.0% |
| D – per-household from household size + weather + season, × households | 90.6 (best model) | 28.6% |

**Approach A was selected.** Total residential use grows almost exactly in proportion to population (log-log slope 0.96 across cities), so population enters through multiplication. Households determine the per-household output. Adding population, households or household size as *model features* made predictions for unseen cities worse (Gradient Boosting MAE 87 → 111 L). Each city has nearly unique demographic values, so the models used them to memorise cities rather than to learn a transferable effect.

**Final model:** scikit-learn `HistGradientBoostingRegressor` with monotone constraints (more heat → more water, more rain → less water). It predicts log(litres per person per day) from monthly mean temperature, monthly rainfall and month (sine/cosine). The saved `models/best_model.joblib` is a single scikit-learn pipeline (feature selection → model). After model selection and held-out evaluation, the selected pipeline was refitted on all 6,480 city-month records from 74 cities for deployment. The test metrics reported below remain the results from the separate 15-city holdout evaluation.

## 4. Evaluation results (actual results from notebooks 05–07)

Models compared: monthly-median baseline, Linear Regression, Ridge, Random Forest, Extra Trees and Gradient Boosting. XGBoost, LightGBM and CatBoost are not part of the final model comparison; the selected implementation uses scikit-learn components only.

**15 held-out cities (never used for training or model selection):**

| Metric | Gradient Boosting | Baseline (monthly median × population) |
|---|---|---|
| Per-capita MAE | **121.8 L/person/day** | 134.9 |
| Per-capita RMSE | **185.0 L/person/day** | 213.2 |
| Per-capita R² | **0.24** | −0.01 |
| Per-capita MAPE | **30.4%** | 31.6% |
| Monthly total demand, MAE | 566,200 m³ | **551,035 m³** |
| Monthly total demand, R² | 0.68 | **0.71** |
| Monthly total demand, median abs. error | **26.9%** | 28.1% |

Grouped CV on the 59 training cities: MAE 86.9 L/person/day, R² 0.21. Chronological test (train 2010–2015, test 2016–2017): MAE 99.6 L (baseline 106.2).

**Interpretation.** The model improves per-capita accuracy by 10–13%. For monthly totals in m³, population (shared with the baseline) explains most of the variation, and the model and baseline are close. About half of the per-capita differences between cities come from factors that are not inputs (water prices, lot sizes, landscaping, income), and about 60% of the remaining error is a constant per-city offset. R² is explained variance, not an accuracy percentage.

## 5. Project structure

```text
WaterInsight/
├── app/
│   ├── app.py                       Streamlit dashboard (6 pages)
│   └── style.css                    Dashboard styling
├── datasets/
│   ├── raw/                         4 original source files
│   └── processed/
│       ├── water_consumption_cleaned.csv    integrated and cleaned (notebook 03)
│       └── water_consumption_features.csv   features and targets (notebook 04)
├── models/
│   ├── best_model.joblib            final pipeline (preprocessing + model)
│   ├── model_metadata.json          features, ranges, metrics, training environment
│   └── model_comparison.csv         all models: CV, test and future-period metrics
├── notebook/                        01–08, executed in order
├── results/                         evaluation and scenario outputs used by the dashboard
├── src/
│   ├── __init__.py
│   └── waterinsight.py              shared features, validation, prediction and anomaly logic
├── .streamlit/config.toml           dashboard theme
├── .gitignore                       excludes generated cache and local environment files
├── requirements.txt
└── README.md
```

## 6. Notebook execution order

| Notebook | Purpose | Writes |
|---|---|---|
| 01_data_understanding | Sources, structure, quality, suitability | – |
| 02_eda | Exploratory analysis | – |
| 03_data_preprocessing | Integration, validation, units, compatibility filter, outliers | `water_consumption_cleaned.csv` |
| 04_feature_engineering | Features, targets, screening | `water_consumption_features.csv` |
| 05_model_training | Validation design, baseline, approaches A–D, models, tuning | `results/cross_validation_results.csv`, `data_split.csv`, `training_config.json` |
| 06_model_evaluation | Test cities, future period, residuals, importance, segments, anomalies | `results/test_results.csv`, `historical_predictions.csv`, … |
| 07_model_comparison | Comparison, final selection, final model and metadata | `models/*` |
| 08_final_prediction_and_verification | Predictions with the saved model, all checks, scenarios | `results/scenario_results.csv` |

## 7. Installation on Windows (Anaconda Prompt)

Use a **separate** environment so the installed libraries match the versions used to create the saved model.

```bat
conda create -n waterinsight python=3.11 -y
conda activate waterinsight
cd C:\path\to\WaterInsight
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check the installation:

```bat
python -c "import numpy, pandas, sklearn, streamlit; print(numpy.__version__, pandas.__version__, sklearn.__version__, streamlit.__version__)"
```

Expected output: `1.26.4 2.2.3 1.5.2 1.40.2`.

**VS Code:** open the `WaterInsight` folder, press `Ctrl+Shift+P` → *Python: Select Interpreter* → choose `waterinsight`. In each notebook, select the same environment as the kernel. Notebooks must run from the `notebook` folder, which VS Code does by default.

## 8. Run the dashboard

```bat
conda activate waterinsight
cd C:\path\to\WaterInsight
streamlit run app/app.py
```

The dashboard opens at http://localhost:8501. Its six pages, in workspace order, are: Data Overview · Water Demand Prediction · Future Demand Planning · Data Analytics · Anomaly Detection · Model Information.

## 9. Testing status

Tested in this project's build environment (**Linux, Python 3.11.18** with the exact versions in `requirements.txt`):
- All 8 notebooks executed in order from the raw files.
- The model was saved, reloaded and used for real predictions (single inputs and all 6,480 rows).
- Output arithmetic, February days, population, household and weather variations, and 10 invalid-input cases were checked.
- All 6 dashboard pages ran without errors (Streamlit AppTest and a headless Chrome browser).
- Each pinned package was confirmed to have a Windows (win_amd64, Python 3.11) wheel on PyPI.

**Not tested:** running the project on Windows itself. The model uses scikit-learn components only. If the model fails to load on your machine, the dashboard shows the library versions it needs. Re-running notebooks 05–07 rebuilds the model in your environment.

## 10. Limitations

- **Residential demand only:** no commercial or industrial use and no network losses.
- **US cities, 2010–2017.** Use elsewhere needs local validation. Consumption has declined slowly since then.
- **City-specific levels are not captured.** An individual area can differ from its estimate by 30% or more. Small towns (< 20,000 people) and summer months have the largest errors.
- **Household size has no modelled effect on per-person use**, because none could be validated. The per-household figure is an average.
- The temperature response flattens above about 28 °C (few hot months in the data), so warming scenarios for hot climates are conservative.
- Scenario planning gives what-if estimates, not time-series forecasts. Anomalies are statistical deviations, not proof of leaks.
- Weather comes from a ≈ 50 km reanalysis grid. Billed volumes can shift between months.
