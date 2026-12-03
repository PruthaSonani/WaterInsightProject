"""
WaterInsight – residential water demand estimation from population, households and weather.

Run from the project folder:   streamlit run app/app.py
"""
import json
from html import escape
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.waterinsight import (CLEANED_PATH, COMPARISON_PATH, METADATA_PATH, MODEL_PATH, MONTH_NAMES, RESULTS_DIR,
                              predict_demand, validate_inputs)

st.set_page_config(page_title="WaterInsight", page_icon="💧", layout="wide", initial_sidebar_state="expanded")

NAVY, DEEP, BLUE, CYAN, AMBER, GREY = "#123854", "#075f91", "#1688bd", "#13a6c3", "#d99019", "#9fb3c8"
PAGES = ["Data Overview", "Water Demand Prediction", "Future Demand Planning",
         "Data Analytics", "Anomaly Detection", "Model Information"]


# --------------------------------------------------------------------------- UI helpers
def load_css():
    css_file = Path(__file__).with_name("style.css")
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def hero(title, subtitle):
    page_number = PAGES.index(title) + 1 if title in PAGES else 1
    st.markdown(
        f'<div class="wi-hero"><div class="wi-hero-content">'
        f'<div class="wi-eyebrow">WATERINSIGHT / {page_number:02d}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
        '<svg class="wi-hero-art" viewBox="0 0 240 160" aria-hidden="true">'
        '<circle cx="162" cy="80" r="67" fill="none" stroke="white" stroke-opacity=".13" stroke-width="1.5"/>'
        '<circle cx="162" cy="80" r="49" fill="none" stroke="white" stroke-opacity=".17" stroke-width="1.5"/>'
        '<path d="M162 39 C154 53 132 75 132 92 A30 30 0 0 0 192 92 C192 75 170 53 162 39Z" fill="white" fill-opacity=".12" stroke="white" stroke-opacity=".72" stroke-width="2.5"/>'
        '<path d="M142 94 Q153 114 172 106" fill="none" stroke="white" stroke-opacity=".65" stroke-width="2.5" stroke-linecap="round"/>'
        '<path d="M0 137 Q50 117 100 137 T240 137 M0 149 Q50 129 100 149 T240 149" fill="none" stroke="white" stroke-opacity=".12" stroke-width="2"/>'
        '</svg></div>', unsafe_allow_html=True)


def card(label, value, sub="", style=""):
    st.markdown(f'<div class="wi-card {escape(style)}"><div class="wi-label">{escape(str(label))}</div>'
                f'<div class="wi-value">{escape(str(value))}</div>'
                f'<div class="wi-sub">{escape(str(sub))}</div></div>', unsafe_allow_html=True)


def cards(items, style=""):
    cols = st.columns(len(items), gap="medium")
    for col, item in zip(cols, items):
        with col:
            if len(item) == 3:
                card(*item, style=style)
            else:
                card(*item)


def section(title, subtitle=""):
    sub = f'<span>{escape(subtitle)}</span>' if subtitle else ""
    st.markdown(f'<div class="wi-section"><div>{escape(title)}</div>{sub}</div>', unsafe_allow_html=True)


def prediction_step(number, title, subtitle):
    st.markdown(f'<div class="wi-step"><div class="wi-step-number">{number:02d}</div>'
                f'<div><div class="wi-step-title">{escape(title)}</div>'
                f'<div class="wi-step-sub">{escape(subtitle)}</div></div></div>', unsafe_allow_html=True)


def panel(title, body, warn=False):
    st.markdown(f'<div class="wi-panel{" warn" if warn else ""}"><div class="wi-panel-title">{title}</div>{body}</div>',
                unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="wi-insight">{text}</div>', unsafe_allow_html=True)


def fmt(x, d=0):
    return f"{x:,.{d}f}"


def styled_table(df, *, height=None, formatters=None):
    """Render readable, consistently styled tables without changing source data."""
    table_html = df.to_html(
        index=False, escape=True, border=0, classes="wi-table",
        na_rep="—", formatters=formatters,
        float_format=lambda value: f"{value:,.2f}".rstrip("0").rstrip("."),
    )
    # A single HTML block avoids Markdown interpreting indented table markup.
    table_html = "".join(line.strip() for line in table_html.splitlines())
    scroll_style = f' style="max-height:{int(height)}px"' if height else ""
    st.markdown(
        f'<div class="wi-table-frame"><div class="wi-table-scroll"{scroll_style}>'
        f'{table_html}</div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=360, title=None):
    # A common chart theme keeps all six pages visually consistent.
    fig.update_layout(height=height, template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      margin=dict(l=16, r=18, t=58, b=42),
                      title=dict(text=title or fig.layout.title.text, x=0.035, xanchor="left",
                                 font=dict(size=15, color=NAVY, family="Arial, sans-serif")),
                      font=dict(color="#45647e", size=12, family="Arial, sans-serif"),
                      hoverlabel=dict(bgcolor="#123854", font_color="#ffffff", bordercolor="#123854"),
                      legend=dict(orientation="h", yanchor="top", y=-0.19, x=0, title_text=""))
    fig.update_xaxes(showgrid=False, automargin=True, linecolor="#d8e7f1", tickcolor="#d8e7f1", zeroline=False)
    fig.update_yaxes(gridcolor="#e8f0f6", automargin=True, zerolinecolor="#d8e7f1")
    return fig


def chart(fig, height=360, title=None):
    st.plotly_chart(style_fig(fig, height, title), use_container_width=True, theme=None,
                    config={"displaylogo": False, "responsive": True, "scrollZoom": False})


# --------------------------------------------------------------------------- data and model
@st.cache_resource(show_spinner=False)
def load_model():
    import joblib
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_data():
    data = {
        "cleaned": pd.read_csv(CLEANED_PATH, parse_dates=["date"]),
        "history": pd.read_csv(RESULTS_DIR / "historical_predictions.csv", parse_dates=["date"]),
        "comparison": pd.read_csv(COMPARISON_PATH),
        "cv": pd.read_csv(RESULTS_DIR / "cross_validation_results.csv"),
        "importance": pd.read_csv(RESULTS_DIR / "feature_importance.csv"),
    }
    data["meta"] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return data


def load_everything():
    try:
        D = load_data()
    except FileNotFoundError as e:
        st.error(f"Required data file not found: {Path(e.filename).name}. Run the notebooks in the `notebook` folder "
                 "in order (01 → 08) to recreate it.")
        st.stop()
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The trained model `models/best_model.joblib` is missing. Run notebook 07 to recreate it.")
        st.stop()
    except Exception as e:  # e.g. incompatible library versions
        env = D["meta"].get("training_environment", {})
        st.error(f"The model could not be loaded ({type(e).__name__}: {e}). It was trained with scikit-learn "
                 f"{env.get('scikit-learn')}, numpy {env.get('numpy')} and pandas {env.get('pandas')}. Install the "
                 "versions in requirements.txt, or re-run notebooks 05–07 in your environment.")
        st.stop()
    return model, D


# --------------------------------------------------------------------------- page: data overview
def page_overview(model, D):
    hero("Data Overview", "The dataset behind WaterInsight and what the system can estimate")
    c = D["cleaned"]
    weighted_lpcd = c["res_litres"].sum() / (c["population"] * c["days_in_month"]).sum()
    avg_daily_m3 = (c["res_litres"] / c["days_in_month"]).mean() / 1000
    cards([("Total observations", fmt(len(c)), f"city-months from {c['USCensusID'].nunique()} US cities"),
           ("Historical coverage", f"{c['year'].min()} – {c['year'].max()}", "monthly records", "navy"),
           ("Dataset features", fmt(c.shape[1]), "columns · 5 prediction inputs", "blue")])
    cards([("Average water consumption", f"{fmt(avg_daily_m3)} m³/day", "mean residential use per city"),
           ("Average per-capita use", f"{fmt(weighted_lpcd)} L", "per person per day (person-day weighted)", "navy"),
           ("Average household size", f"{c['population'].sum() / c['households'].sum():.2f}", "persons per household", "blue")])

    section("About the dataset", "Purpose, sources and data quality")
    left, right = st.columns([1, 1], gap="medium")
    with left:
        panel("Project objective", "Estimate the <b>residential water requirement</b> of an area from its total population, "
              "number of households, month, monthly mean temperature and monthly rainfall, without needing any "
              "historical consumption data.")
        panel("Dataset description", "Actual monthly <b>billed residential water use</b> of US cities joined with official "
              "Census household counts and NASA satellite-based weather. Each row is one city in one month. Cities were screened for approximate alignment between utility service areas and Census boundaries; "
              "the match is not exact.")
    with right:
        panel("Dataset sources", "<ul>"
              "<li><b>Water use and population:</b> Chinnasamy et al. (2021), HydroShare, CC BY-SA 4.0</li>"
              "<li><b>Households:</b> U.S. Census Bureau, ACS 5-year table B11001</li>"
              "<li><b>City population (service-area check):</b> ACS 5-year table B01003</li>"
              "<li><b>Temperature and rainfall:</b> NASA POWER monthly data (MERRA-2)</li></ul>")
        panel("Data quality", "<ul>"
              f"<li>{int(c.isna().sum().sum()):,} missing cells and "
              f"{int(c.duplicated(['USCensusID', 'date']).sum()):,} duplicate city-months in the cleaned data</li>"
              "<li>30 utilities excluded: service area did not match the Census city</li>"
              f"<li>{int(c['outlier_flag'].sum())} extreme months ({c['outlier_flag'].mean():.1%}) flagged and kept</li>"
              "<li>Residential use only; commercial use and network losses are excluded</li></ul>")

    section("Feature descriptions and units")
    styled_table(pd.DataFrame([
        ["population", "Residents served by the water utility", "persons"],
        ["households", "Occupied households (Census definition)", "households"],
        ["date / month", "Billing month", "–"],
        ["temp_mean_c", "Monthly MEAN air temperature (average of day and night)", "°C"],
        ["precip_mm", "Monthly TOTAL precipitation", "mm"],
        ["res_litres", "Residential water billed in the month", "litres"],
        ["lpcd", "Residential litres per person per day (model target)", "L/person/day"],
        ["outlier_flag", "Extreme value for its city and month (kept)", "–"],
    ], columns=["Feature", "Description", "Unit"]))

    section("Dataset preview", "First rows of datasets/processed/water_consumption_cleaned.csv")
    preview = c[["city", "date", "population", "households", "temp_mean_c", "precip_mm", "res_litres", "lpcd"]].head(8).copy()
    preview["date"] = preview["date"].dt.strftime("%Y-%m")
    preview = preview.round({"temp_mean_c": 1, "precip_mm": 1, "res_litres": 0, "lpcd": 1})
    styled_table(preview, formatters={name: lambda v: f"{v:,.0f}" for name in ("res_litres", "population", "households")})



# --------------------------------------------------------------------------- page: data analytics
def page_analytics(model, D):
    hero("Data Analytics", "Historical patterns in residential water consumption")
    c = D["cleaned"].copy()
    c["per_household_lpd"] = c["lpcd"] * c["population"] / c["households"]
    c["season"] = c["month"].map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                  6: "Summer", 7: "Summer", 8: "Summer"}).fillna("Autumn")
    section("Explore the records", "Filter the historical charts by state and year")
    f1, f2 = st.columns([2, 1], gap="medium")
    states = f1.multiselect("Filter by state", sorted(c["state"].unique()), placeholder="All states")
    years = f2.slider("Years", 2010, 2017, (2010, 2017))
    if states:
        c = c[c["state"].isin(states)]
    c = c[c["year"].between(*years)]
    if c.empty:
        st.warning("No records match the selected filters.")
        return

    st.caption(f"Showing {len(c):,} city-month records from {c['USCensusID'].nunique():,} cities "
               f"· {years[0]}–{years[1]} · {'all states' if not states else ', '.join(states)}")
    section("Historical consumption trend")
    t = c.groupby("date")["lpcd"].median().reset_index()
    t["12-month average"] = t["lpcd"].rolling(12, center=True, min_periods=6).mean()
    fig = px.line(t, x="date", y=["lpcd", "12-month average"], labels={"value": "L / person / day", "date": "", "variable": ""},
                  color_discrete_sequence=[BLUE, AMBER])
    fig.for_each_trace(lambda tr: tr.update(name="monthly median" if tr.name == "lpcd" else tr.name))
    chart(fig, 330, "Median residential use per person across cities")
    insight("Monthly median and a centred 12-month moving average for the selected records.")

    section("Monthly and seasonal patterns")
    a, b = st.columns([1.6, 1])
    with a:
        m = c.assign(month_name=c["month"].map(lambda x: MONTH_NAMES[x - 1][:3]))
        fig = px.box(m, x="month_name", y="lpcd", points=False, color_discrete_sequence=[BLUE],
                     category_orders={"month_name": [x[:3] for x in MONTH_NAMES]}, labels={"lpcd": "L / person / day", "month_name": ""})
        chart(fig, 340, "Per-capita use by month")
    with b:
        s = c.groupby("season")["lpcd"].median().reindex(["Winter", "Spring", "Summer", "Autumn"]).reset_index()
        fig = px.bar(s, x="season", y="lpcd", text_auto=".0f", color_discrete_sequence=[DEEP],
                     labels={"lpcd": "median L / person / day", "season": ""})
        chart(fig, 340, "Median per-capita use by season")
    insight("Compare the distribution and median consumption across the selected months and seasons.")

    section("Population and households versus consumption", "Each point is one city (average over the selected period)")
    city = c.groupby(["USCensusID", "city"]).agg(population=("population", "mean"), households=("households", "mean"),
                                 litres=("res_litres", "sum"), days=("days_in_month", "sum"), lpcd=("lpcd", "mean"),
                                 precip=("precip_mm", "mean")).reset_index()
    city["daily_m3"] = city["litres"] / city["days"] / 1000
    city["hh_size"] = city["population"] / city["households"]
    cols = st.columns(3)
    for col, xcol, title in [(cols[0], "population", "Population vs daily use"), (cols[1], "households", "Households vs daily use")]:
        with col:
            fig = px.scatter(city, x=xcol, y="daily_m3", log_x=True, log_y=True, hover_name="city",
                             color_discrete_sequence=[BLUE], labels={"daily_m3": "m³ per day"})
            if len(city) > 2 and city[xcol].nunique() > 1:
                slope, inter = np.polyfit(np.log10(city[xcol]), np.log10(city["daily_m3"]), 1)
                xs = np.logspace(np.log10(city[xcol].min()), np.log10(city[xcol].max()), 30)
                fig.add_scatter(x=xs, y=10 ** inter * xs ** slope, mode="lines", line=dict(color=AMBER),
                                name=f"log-log slope {slope:.2f}")
            chart(fig, 330, title)
    with cols[2]:
        fig = px.scatter(city, x="hh_size", y="lpcd", hover_name="city", color="precip", color_continuous_scale="Blues",
                         labels={"hh_size": "persons per household", "lpcd": "L / person / day", "precip": "rain mm"})
        chart(fig, 330, "Household size vs per-capita use")
    insight("City-level averages; the first two charts use logarithmic axes. Rainfall is shown by colour in the household-size chart.")

    section("Weather versus consumption")
    a, b = st.columns(2)
    sample = c.sample(min(len(c), 2500), random_state=0)
    rain_band = pd.cut(sample["precip_mm"], [-np.inf, 25, 75, np.inf], labels=["dry ≤ 25 mm", ">25–75 mm", "wet > 75 mm"])
    with a:
        fig = px.scatter(sample.assign(rain=rain_band.astype(str)), x="temp_mean_c", y="lpcd", color="rain", opacity=0.55,
                         log_y=True, color_discrete_map={"dry ≤ 25 mm": AMBER, ">25–75 mm": BLUE, "wet > 75 mm": NAVY},
                         labels={"temp_mean_c": "monthly mean temperature (°C)", "lpcd": "L / person / day"})
        chart(fig, 360, "Temperature vs per-capita use")
    with b:
        fig = px.scatter(sample, x="precip_mm", y="lpcd", opacity=0.5, log_y=True, color_discrete_sequence=[DEEP],
                         labels={"precip_mm": "monthly rainfall (mm)", "lpcd": "L / person / day"})
        chart(fig, 360, "Rainfall vs per-capita use")
    insight("Each point represents a city-month. These charts show associations, not causal effects.")

    section("Distributions and correlations")
    a, b, d = st.columns(3)
    with a:
        chart(px.histogram(c, x="lpcd", nbins=60, color_discrete_sequence=[BLUE], labels={"lpcd": "L / person / day"}),
              320, "Per-capita consumption")
    with b:
        chart(px.histogram(c, x="per_household_lpd", nbins=60, color_discrete_sequence=[CYAN],
                           labels={"per_household_lpd": "L / household / day"}), 320, "Per-household consumption")
    with d:
        corr = c[["lpcd", "temp_mean_c", "precip_mm", "population", "households"]].corr(method="spearman").round(2)
        corr.index = corr.columns = ["per-capita", "temperature", "rainfall", "population", "households"]
        chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1), 320, "Spearman correlations")

    section("Consumption variability", "Average level vs month-to-month variability for each city")
    var = c.groupby(["USCensusID", "city"])["lpcd"].agg(["mean", "std"]).reset_index()
    var["cv"] = 100 * var["std"] / var["mean"]
    fig = px.scatter(var, x="mean", y="cv", hover_name="city", color_discrete_sequence=[DEEP],
                     labels={"mean": "average L / person / day", "cv": "coefficient of variation (%)"})
    chart(fig, 340, "Level and variability of per-capita use by city")
    insight("The coefficient of variation is the standard deviation divided by the mean, expressed as a percentage.")


# --------------------------------------------------------------------------- page: model information
def page_model(model, D):
    hero("Model Information", "How the prediction model was selected and how well it performs")
    meta, comp = D["meta"], D["comparison"]
    test, base = meta["metrics"]["unseen_cities"], meta["metrics"]["baseline_unseen_cities"]
    hp = meta["hyperparameters"]

    cards([("Selected model", "Gradient Boosting", "scikit-learn HistGradientBoosting, monotone", "navy"),
           ("Prediction approach", "Per-capita × population", "approach A of four compared"),
           ("Validation", "15 held-out cities", "59 development cities · grouped 5-fold CV", "blue")])
    deployment = meta.get("training_data", {})
    panel("Evaluation and deployed model",
          f"The performance metrics below come from the separate 15-city held-out evaluation; those cities were not used to fit or select the evaluation model. "
          f"After model selection, the saved deployment pipeline was refitted on all {deployment.get('rows', 6480):,} city-month records from "
          f"{deployment.get('cities', 74)} cities. The displayed test metrics remain the held-out evaluation results, not scores measured on the final all-data fit.")
    section("Per-capita performance", "Litres per person per day, on 15 cities never used for training (baseline in brackets)")
    cards([("MAE", f"{test['MAE']:.0f} L", f"baseline {base['MAE']:.0f} L"),
           ("RMSE", f"{test['RMSE']:.0f} L", f"baseline {base['RMSE']:.0f} L", "navy"),
           ("R² (coefficient of determination)", f"{test['R2']:.2f}", f"baseline {base['R2']:.2f}", "blue"),
           ("MAPE", f"{test['MAPE_pct']:.1f}%", "mean absolute % error", "amber")])
    section("Total water demand performance", "Monthly residential demand of each test city in m³")
    cards([("MAE", f"{fmt(test['Volume_MAE_m3'])} m³", f"baseline {fmt(base['Volume_MAE_m3'])} m³"),
           ("RMSE", f"{fmt(test['Volume_RMSE_m3'])} m³", "per city-month", "navy"),
           ("R² (coefficient of determination)", f"{test['Volume_R2']:.2f}", f"baseline {base['Volume_R2']:.2f}", "blue"),
           ("Median absolute error", f"{test['Volume_MdAPE_pct']:.1f}%", f"baseline {base['Volume_MdAPE_pct']:.1f}%", "amber")])
    mae_gain = 100 * (1 - test["MAE"] / base["MAE"])
    volume_change = 100 * (test["Volume_MAE_m3"] / base["Volume_MAE_m3"] - 1)
    panel("How to read these results", f"Per-capita MAE is {mae_gain:.1f}% lower than the monthly-median baseline. "
          f"Total monthly MAE is {abs(volume_change):.1f}% {'higher' if volume_change >= 0 else 'lower'} than the baseline. "
          "The population scaling helps explain total demand, but the per-person estimates remain uncertain. "
          "R² measures performance relative to a mean-prediction reference; it is not an accuracy percentage.")

    a, b = st.columns([1, 1.25])
    with a:
        section("Methodology")
        st.markdown(
            f"- **Target:** log of residential litres per person per day\n"
            f"- **Features:** monthly mean temperature, monthly rainfall, month (sine and cosine)\n"
            f"- **Demand calculation:** total = per-capita × population; per household = per-capita × household size\n"
            f"- **Validation:** 15 cities held out; grouped 5-fold cross-validation by city on the other 59; "
            f"chronological check (train 2010–2015, test 2016–2017)\n"
            f"- **Settings:** {hp['max_iter']} trees, learning rate {hp['learning_rate']}, {hp['max_leaf_nodes']} leaves, "
            f"min. {hp['min_samples_leaf']} samples per leaf, monotone +temperature / −rainfall")
    with b:
        section("Prediction approaches compared", "Best model per approach, grouped cross-validation")
        cv = D["cv"][D["cv"]["stage"] == "approach"]
        best = cv.loc[cv.groupby("approach")["MAE"].idxmin(), ["approach", "model", "MAE", "Volume_MAPE_%"]].sort_values("MAE")
        best["approach"] = best["approach"].replace({"A": "A: per-capita, weather", "B": "B: + demographics",
                                                     "C": "C: total directly", "D": "D: per household",
                                                     "A + hot_dry_index": "A + hot/dry index"})
        styled_table(best.rename(columns={"MAE": "MAE (L)", "Volume_MAPE_%": "total MAPE (%)"}).round(1))

    section("Model comparison")
    show = comp[["model", "CV_MAE", "CV_R2", "Test_MAE", "Test_RMSE", "Test_R2", "Test_Volume_MAE_m3", "Test_Volume_MdAPE_%"]].copy()
    show["Test_Volume_MAE_m3"] = show["Test_Volume_MAE_m3"].round(0)
    styled_table(show.rename(columns={"CV_MAE": "CV MAE (L)", "CV_R2": "CV R²", "Test_MAE": "test MAE (L)",
                                      "Test_RMSE": "test RMSE (L)", "Test_R2": "test R²", "Test_Volume_MAE_m3": "test total MAE (m³)",
                                      "Test_Volume_MdAPE_%": "test total median error (%)"}).round(2))

    section("Predictions versus actual values", "Out-of-fold: every city predicted by a model that never saw it")
    h = D["history"].sample(min(len(D["history"]), 3000), random_state=1)
    a, b = st.columns(2)
    with a:
        fig = px.scatter(h, x="actual_m3", y="predicted_m3", log_x=True, log_y=True, opacity=0.45, hover_name="city",
                         color_discrete_sequence=[BLUE], labels={"actual_m3": "actual m³ / month", "predicted_m3": "predicted m³ / month"})
        lo, hi = h["actual_m3"].min(), h["actual_m3"].max()
        fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=NAVY, dash="dash"), name="perfect prediction")
        chart(fig, 380, "Monthly total demand")
    with b:
        fig = px.scatter(h, x="lpcd", y="pred_lpcd", opacity=0.45, hover_name="city", color_discrete_sequence=[CYAN],
                         labels={"lpcd": "actual L/person/day", "pred_lpcd": "predicted L/person/day"})
        top = float(max(h["lpcd"].max(), h["pred_lpcd"].max()))
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=NAVY, dash="dash"), name="perfect prediction")
        chart(fig, 380, "Per-capita use")

    section("Residual analysis and feature importance")
    a, b = st.columns(2)
    hist = D["history"].assign(error=lambda x: x["pred_lpcd"] - x["lpcd"])
    with a:
        sample = hist.sample(min(len(hist), 2500), random_state=2)
        fig = px.scatter(sample, x="pred_lpcd", y="error", opacity=0.4, color_discrete_sequence=[DEEP],
                         labels={"pred_lpcd": "predicted L/person/day", "error": "predicted − actual (L)"})
        fig.add_hline(y=0, line_color=NAVY)
        chart(fig, 350, "Residuals vs prediction")
    with b:
        imp = D["importance"].sort_values("importance").copy()
        imp["feature"] = imp["feature"].replace({"temp_mean_c": "temperature", "precip_mm": "rainfall",
                                                 "month_sin": "month (sine)", "month_cos": "month (cosine)"})
        fig = px.bar(imp, x="importance", y="feature", orientation="h", error_x="std", color_discrete_sequence=[DEEP],
                     labels={"importance": "permutation importance", "feature": ""})
        chart(fig, 350, "Feature importance")

    panel("Important limitations", "<ul>"
          "<li>Water prices, landscaping, income and other local factors are not model inputs. Individual estimates may have substantial errors.</li>"
          "<li>Population and household size enter the demand calculation, not the trained per-capita model; the demographic-inclusive approaches did not improve grouped validation.</li>"
          "<li>Validated on historical US city data only; performance outside this geography is unverified.</li>"
          "</ul>", warn=True)

    r = meta["supported_ranges"]
    section("Supported prediction scope", "Typical training range (1st–99th percentile); inputs outside it trigger a warning")
    cards([("Population", f"{fmt(r['population']['min'])} – {fmt(r['population']['max'])}", "residents"),
           ("Household size", f"{r['avg_household_size']['min']:.2f} – {r['avg_household_size']['max']:.2f}", "persons", "navy"),
           ("Temperature", f"{r['temp_mean_c']['min']:.0f} – {r['temp_mean_c']['max']:.0f} °C", "monthly mean", "blue"),
           ("Rainfall", f"{r['precip_mm']['min']:.0f} – {r['precip_mm']['max']:.0f} mm", "monthly total")])


# --------------------------------------------------------------------------- page: prediction
def page_prediction(model, D):
    hero("Water Demand Prediction", "Estimate residential water requirements from population, households and weather")
    meta = D["meta"]
    prediction_step(1, "Enter area details", "Five inputs are enough to estimate residential water requirements.")
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        population = a.number_input("Total population", min_value=0, max_value=50_000_000, value=10_000, step=500)
        households = b.number_input("Number of households", min_value=0, max_value=50_000_000, value=2_500, step=100)
        month = c.selectbox("Month", MONTH_NAMES, index=4)
        d, e = st.columns(2)
        temp = d.number_input("Temperature (°C)", min_value=-60.0, max_value=60.0,
                              value=22.0, step=0.5, format="%.1f", help="Monthly mean air temperature, averaged across days and nights.")
        rain = e.number_input("Rainfall (mm)", min_value=-100.0, max_value=3000.0, value=40.0,
                              step=5.0, format="%.1f", help="Total precipitation for the selected month.")
        st.caption("Temperature: monthly mean (day and night) · Rainfall: monthly total")
        submitted = st.form_submit_button("Generate Prediction", type="primary", use_container_width=True)

    inputs = dict(population=population, households=households, month=MONTH_NAMES.index(month) + 1, temp=temp, rain=rain)
    if submitted:
        errors, warnings = validate_inputs(population, households, inputs["month"], temp, rain, meta["supported_ranges"])
        if errors:
            st.session_state.pop("prediction", None)
            for msg in errors:
                st.error(msg)
            return
        try:
            out = predict_demand(model, population, households, inputs["month"], temp, rain, target=meta["target_column"])
        except Exception as e:
            st.session_state.pop("prediction", None)
            st.error(f"The prediction could not be produced: {e}")
            return
        st.session_state["prediction"] = {"inputs": inputs, "out": out, "warnings": warnings}

    result = st.session_state.get("prediction")
    if not result:
        panel("Your prediction will appear here", "Enter the five inputs above and select <b>Generate Prediction</b> to view daily and monthly water demand, household estimates and result charts.")
        return
    if result["inputs"] != inputs:
        st.info("The inputs have changed. Press **Generate Prediction** to update the results below.")
    i, o = result["inputs"], result["out"]
    for w in result["warnings"]:
        st.warning(w)
    interval_meta = meta["prediction_interval_80"]
    lo_f, hi_f = interval_meta["lower_factor"], interval_meta["upper_factor"]
    mname = MONTH_NAMES[i["month"] - 1]

    prediction_step(2, "Estimated water requirement",
                    f"{fmt(i['population'])} people · {fmt(i['households'])} households · {mname} · {i['temp']:.1f} °C · {i['rain']:.0f} mm")
    # Emphasise the two quantities that are most useful for demand planning.
    cards([("Total daily requirement", f"{fmt(o['total_daily_m3'], 1)} m³",
            f"{fmt(o['total_daily_litres'])} litres per day", "big"),
           ("Total monthly requirement", f"{fmt(o['total_monthly_m3'])} m³",
            f"{fmt(o['total_monthly_litres'])} litres · {o['days_in_month']} days", "big navy")])
    cards([("Per person per day", f"{fmt(o['lpcd'], 1)} L", "estimated residential use"),
           ("Per household per day", f"{fmt(o['per_household_lpd'])} L", "average household estimate", "blue"),
           ("Average household size", f"{o['avg_household_size']:.2f}", "persons per household", "green")])
    coverage = interval_meta.get("test_coverage")
    nominal = interval_meta.get("nominal_coverage", 0.80)
    calibration_cities = interval_meta.get("calibration_cities", 59)
    held_out_cities = interval_meta.get("held_out_test_cities", 15)
    if coverage is not None:
        coverage_text = (f"This is a nominal {nominal:.0%} range calibrated from grouped out-of-fold residuals "
                         f"from {calibration_cities} development cities. Observed coverage on {held_out_cities} "
                         f"held-out cities was {coverage:.1%}, below the nominal level; the range is indicative, not guaranteed.")
    else:
        coverage_text = "This is an indicative range, not a guaranteed prediction interval."
    feb = " February assumes 28 days." if i["month"] == 2 else ""
    panel("Indicative monthly range", f"<b>{fmt(o['total_monthly_m3'] * lo_f)} – {fmt(o['total_monthly_m3'] * hi_f)} m³</b> "
          f"{coverage_text} Residential demand only.{feb}")

    prediction_step(3, "Demand visualisation", "Charts generated from your actual prediction result.")
    a, b = st.columns([1.6, 1])
    with a:
        days = np.arange(0, o["days_in_month"] + 1)
        cum = pd.DataFrame({"day": days, "estimate": o["total_daily_m3"] * days,
                            "lower": o["total_daily_m3"] * lo_f * days, "upper": o["total_daily_m3"] * hi_f * days})
        fig = go.Figure()
        fig.add_scatter(x=cum["day"], y=cum["upper"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=cum["day"], y=cum["lower"], mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor="rgba(19,181,200,0.18)", name="indicative range (nominal 80%)")
        fig.add_scatter(x=cum["day"], y=cum["estimate"], mode="lines", line=dict(color=DEEP, width=3), name="estimate")
        fig.update_layout(xaxis_title=f"day of {mname}", yaxis_title="cumulative demand (m³)")
        chart(fig, 360, f"Cumulative demand through {mname}")
        insight("Assumes a constant average daily demand throughout the month.")
    with b:
        bars = pd.DataFrame({"level": ["Per person", "Per household"], "litres": [o["lpcd"], o["per_household_lpd"]]})
        fig = px.bar(bars, x="level", y="litres", text_auto=",.0f", color="level",
                     color_discrete_map={"Per person": CYAN, "Per household": DEEP}, labels={"litres": "litres per day", "level": ""})
        fig.update_layout(showlegend=False)
        chart(fig, 360, "Daily litres per person and per household")
        insight(f"Per household = per person × {o['avg_household_size']:.2f} persons.")

    download = pd.DataFrame([{
        "population": i["population"], "households": i["households"], "month": mname,
        "temperature_monthly_mean_c": i["temp"], "rainfall_monthly_total_mm": i["rain"],
        "average_household_size": round(o["avg_household_size"], 3), "litres_per_person_per_day": round(o["lpcd"], 2),
        "litres_per_household_per_day": round(o["per_household_lpd"], 2), "total_daily_litres": round(o["total_daily_litres"], 1),
        "total_daily_m3": round(o["total_daily_m3"], 3), "days_in_month": o["days_in_month"],
        "total_monthly_litres": round(o["total_monthly_litres"], 1), "total_monthly_m3": round(o["total_monthly_m3"], 3),
        "approx_range_low_factor": round(lo_f, 3), "approx_range_high_factor": round(hi_f, 3)}])
    section("Export prediction")
    st.download_button("Download prediction (CSV)", download.to_csv(index=False).encode("utf-8"),
                       file_name="waterinsight_prediction.csv", mime="text/csv")


# --------------------------------------------------------------------------- page: planning
def page_planning(model, D):
    hero("Future Demand Planning", "What-if scenarios for population, households and weather")
    meta = D["meta"]
    st.caption("What-if estimates for a selected month, not forecasts of when future conditions will occur.")

    section("Current situation")
    a, b, c = st.columns(3, gap="medium")
    pop = a.number_input("Population", min_value=1, max_value=50_000_000, value=100_000, step=1000)
    hh = b.number_input("Households", min_value=1, max_value=50_000_000, value=38_000, step=500)
    month = c.selectbox("Month", MONTH_NAMES, index=6)
    d, e = st.columns(2, gap="medium")
    temp = d.number_input("Temperature (°C, monthly mean)", min_value=-40.0, max_value=45.0, value=24.0, step=0.5)
    rain = e.number_input("Rainfall (mm, monthly total)", min_value=0.0, max_value=1500.0, value=60.0, step=5.0)
    section("Scenario changes")
    a, b, c, d = st.columns(4)
    pop_change = a.slider("Population change (%)", -50, 100, 20, 5)
    hh_change = b.slider("Households change (%)", -50, 100, 25, 5)
    temp_change = c.slider("Temperature change (°C)", -5.0, 5.0, 1.5, 0.5)
    rain_change = d.slider("Rainfall change (%)", -80, 80, -20, 5)

    m = MONTH_NAMES.index(month) + 1
    pop_s, hh_s = round(pop * (1 + pop_change / 100)), round(hh * (1 + hh_change / 100))
    temp_s, rain_s = temp + temp_change, rain * (1 + rain_change / 100)
    problems = []
    for label, args in [("Current situation", (pop, hh, m, temp, rain)), ("Scenario", (pop_s, hh_s, m, temp_s, rain_s))]:
        errors, warnings = validate_inputs(*args, ranges=meta["supported_ranges"])
        problems += [(label, "error", x) for x in errors] + [(label, "warning", x) for x in warnings]
    for label, kind, msg in problems:
        (st.error if kind == "error" else st.warning)(f"{label}: {msg}")
    if any(kind == "error" for _, kind, _ in problems):
        return

    target = meta["target_column"]
    try:
        now = predict_demand(model, pop, hh, m, temp, rain, target=target)
        fut = predict_demand(model, pop_s, hh_s, m, temp_s, rain_s, target=target)
        demo_only = predict_demand(model, pop_s, hh_s, m, temp, rain, target=target)
    except Exception as e:
        st.error(f"The scenario could not be calculated: {e}")
        return

    section(f"Scenario result for {month}", "Estimated changes relative to the current situation")
    daily_change = fut["total_daily_m3"] - now["total_daily_m3"]
    monthly_change = fut["total_monthly_m3"] - now["total_monthly_m3"]
    percent_change = 100 * daily_change / now["total_daily_m3"]
    cards([("Change in daily demand", f"{daily_change:+,.1f} m³", "additional / reduced daily requirement"),
           ("Change in monthly demand", f"{monthly_change:+,.0f} m³", f"over {fut['days_in_month']} days", "navy"),
           ("Demand change", f"{percent_change:+.1f}%", "relative to current demand", "blue")])

    section("Current vs scenario")
    rows = [("Population", pop, pop_s, 0, "count"), ("Households", hh, hh_s, 0, "count"),
            ("Average household size", now["avg_household_size"], fut["avg_household_size"], 2, "persons"),
            ("Temperature (°C)", temp, temp_s, 1, "°C"), ("Rainfall (mm)", rain, rain_s, 1, "mm"),
            ("Litres per person per day", now["lpcd"], fut["lpcd"], 1, "L"),
            ("Litres per household per day", now["per_household_lpd"], fut["per_household_lpd"], 1, "L"),
            ("Daily demand (m³)", now["total_daily_m3"], fut["total_daily_m3"], 1, "m³"),
            ("Monthly demand (m³)", now["total_monthly_m3"], fut["total_monthly_m3"], 0, "m³")]
    table = pd.DataFrame([{"Measure": n, "Current": fmt(x, d), "Scenario": fmt(y, d),
                           "Change": f"{y-x:+,.{d}f}" + (f" {unit}" if unit != "count" else "")}
                          for n, x, y, d, unit in rows])
    styled_table(table)

    section("What drives the change")
    steps = pd.DataFrame({"step": ["Current", "Population", "Weather", "Scenario"],
                          "value": [now["total_daily_m3"], demo_only["total_daily_m3"] - now["total_daily_m3"],
                                    fut["total_daily_m3"] - demo_only["total_daily_m3"], fut["total_daily_m3"]]})
    fig = go.Figure(go.Waterfall(x=steps["step"], y=steps["value"],
                                 measure=["absolute", "relative", "relative", "total"],
                                 connector={"line": {"color": GREY}}, increasing={"marker": {"color": AMBER}},
                                 decreasing={"marker": {"color": CYAN}}, totals={"marker": {"color": DEEP}},
                                 text=[fmt(v) for v in steps["value"]], textposition="outside"))
    fig.update_layout(yaxis_title="daily demand (m³)")
    chart(fig, 360, "Change in daily demand (m³)")
    insight("Population changes are applied first, then weather changes. Household count changes only the per-household estimate when population and weather are fixed.")

    out = pd.DataFrame([{"case": "current", "population": pop, "households": hh, "month": month, "temperature_c": temp,
                         "rainfall_mm": rain, **{k: round(v, 3) for k, v in now.items()}},
                        {"case": "scenario", "population": round(pop_s), "households": round(hh_s), "month": month,
                         "temperature_c": temp_s, "rainfall_mm": round(rain_s, 1), **{k: round(v, 3) for k, v in fut.items()}}])
    st.download_button("Download scenario (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="waterinsight_scenario.csv", mime="text/csv")


# --------------------------------------------------------------------------- page: anomalies
def page_anomalies(model, D):
    hero("Anomaly Detection", "Historical months whose recorded consumption was unusual for that city")
    h = D["history"]
    counts = h["anomaly_type"].value_counts()
    flagged = h[h["anomaly_type"] != "Normal"]
    cards([("Total anomalies", fmt(len(flagged)), f"of {fmt(len(h))} city-months ({len(flagged) / len(h):.1%})", "navy"),
           ("Unusually high", fmt(counts.get("Unusually high", 0)), "z-score above 3", "amber"),
           ("Unusually low", fmt(counts.get("Unusually low", 0)), "z-score below −3"),
           ("Unexpected change", fmt(counts.get("Unexpected change", 0)), "> ±60% vs same month last year", "blue")])
    panel("Detection method and thresholds", "<b>Expected use</b> = the model's out-of-sample estimate for that month's "
          "weather, adjusted by the city's own typical ratio of actual to predicted use in the same calendar month of other "
          "years. Each month's deviation is turned into a robust z-score within the city (median and median absolute "
          "deviation). Months with <b>z &gt; 3</b> are unusually high, <b>z &lt; −3</b> unusually low, and a change of more "
          "than <b>±60%</b> against the same month of the previous year is an unexpected change.")

    if flagged.empty:
        st.info("No anomalies were flagged in the available historical records.")
        return
    order = flagged["city"].value_counts().index.tolist()
    city = st.selectbox("City to display", order, help="Cities are ordered by number of anomalous months")
    s = h[h["city"] == city].sort_values("date")
    fig = go.Figure()
    fig.add_scatter(x=s["date"], y=s["lpcd"], mode="lines", name="actual", line=dict(color=DEEP, width=2))
    fig.add_scatter(x=s["date"], y=s["expected_lpcd"], mode="lines", name="expected", line=dict(color=GREY, dash="dash"))
    colours = {"Unusually high": "#d62728", "Unusually low": "#7b4fd0", "Unexpected change": AMBER}
    for kind, colour in colours.items():
        q = s[s["anomaly_type"] == kind]
        fig.add_scatter(x=q["date"], y=q["lpcd"], mode="markers", name=kind, marker=dict(size=11, color=colour))
    fig.update_layout(yaxis_title="litres per person per day")
    chart(fig, 400, f"{city}: recorded vs expected consumption")

    section("Anomaly records", "All flagged months, largest deviations first")
    table = flagged[["city", "date", "lpcd", "expected_lpcd", "deviation_pct", "z_score", "anomaly_type"]] \
        .sort_values("z_score", key=np.abs, ascending=False).copy()
    table["date"] = table["date"].dt.strftime("%Y-%m")
    styled_table(table.rename(columns={"lpcd": "actual L/person/day", "expected_lpcd": "expected L/person/day",
                                       "deviation_pct": "deviation (%)", "z_score": "z-score", "anomaly_type": "type"}).round(1), height=320)
    panel("Anomalies are not proof of leakage", "Possible causes include billing periods shifting between months, extreme "
          "weather, watering restrictions or tariff changes, customer reclassification, meter replacement and data errors. "
          "Leaks are possible but usually affect produced water more than billed residential water. Each flagged month "
          "should be checked with the utility.", warn=True)


# --------------------------------------------------------------------------- main
def main():
    load_css()
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = PAGES[0]
    with st.sidebar:
        st.markdown('<div class="wi-brand-wrap"><div class="wi-brand">Water<span>Insight</span></div>'
                    '<div class="wi-tagline">WATER DEMAND INTELLIGENCE</div></div>'
                    '<div class="wi-side-rule"></div><div class="wi-side-label">WORKSPACE</div>', unsafe_allow_html=True)
        for name in PAGES:
            if st.button(name, key=f"nav_{name}", use_container_width=True,
                         type="primary" if st.session_state["page"] == name else "secondary"):
                st.session_state["page"] = name
                st.rerun()
        st.markdown('<div class="wi-side-rule"></div>'
                    '<div class="wi-side-label">PROJECT DETAILS</div>'
                    '<div class="wi-side-info"><b>Scope</b>Residential water demand</div>', unsafe_allow_html=True)

    model, D = load_everything()
    {"Data Overview": page_overview, "Water Demand Prediction": page_prediction,
     "Future Demand Planning": page_planning, "Data Analytics": page_analytics,
     "Anomaly Detection": page_anomalies, "Model Information": page_model}[st.session_state["page"]](model, D)
    st.markdown('<div class="wi-footer">WaterInsight <span>·</span> Water consumption &amp; demand intelligence</div>', unsafe_allow_html=True)


main()
