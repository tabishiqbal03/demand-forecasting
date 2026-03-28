"""
app.py — Streamlit dashboard for Multi-Product Demand Forecasting.

Run with:
    streamlit run app.py

Four pages:
    1. Overview       — dataset summary and demand pattern breakdown
    2. Forecast View  — per-product forecast charts comparing all three models
    3. Model Results  — metric comparison across models and demand segments
    4. Inventory Tool — translates forecast error into business cost estimates
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from utils import (
    load_m5_subset,
    build_features,
    get_feature_columns,
    classify_demand_pattern,
    plot_forecast,
    plot_demand_distribution,
    PALETTE,
)


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Demand Forecasting Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background: #f0f4f8;
        border-radius: 8px;
        padding: 12px 16px;
        border-left: 4px solid #2e86c1;
    }
    .section-header {
        color: #1b4f72;
        border-bottom: 2px solid #2e86c1;
        padding-bottom: 6px;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)


# ── Load everything ───────────────────────────────────────────────────────────

if not os.path.exists("models/results.json"):
    st.error("Models not found. Run `python train.py` first, then relaunch.")
    st.stop()


@st.cache_data(show_spinner=False)
def load_all():
    df = load_m5_subset(data_dir="data", n_stores=3, n_items=50)
    df = build_features(df)

    models = {}
    for name, fname in [("Linear Regression", "linear_regression.pkl"),
                         ("LightGBM", "lightgbm.pkl")]:
        path = os.path.join("models", fname)
        if os.path.exists(path):
            with open(path, "rb") as f:
                models[name] = pickle.load(f)

    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # load pre-computed SARIMA predictions
    sarima_preds = {}
    sarima_path = "models/sarima_preds.pkl"
    if os.path.exists(sarima_path):
        with open(sarima_path, "rb") as f:
            sarima_preds = pickle.load(f)

    with open("models/results.json") as f:
        results = json.load(f)
    with open("models/segment_results.json") as f:
        seg_results = json.load(f)
    with open("models/cost_context.json") as f:
        cost_ctx = json.load(f)
    with open("models/feature_cols.json") as f:
        feature_cols = json.load(f)

    demand_types = pd.read_csv("models/demand_types.csv")
    df = df.merge(demand_types, on=["store_id", "item_id"], how="left")

    return df, models, scaler, sarima_preds, results, seg_results, cost_ctx, feature_cols


with st.spinner("Loading data and models..."):
    df, models, scaler, sarima_preds, results, seg_results, cost_ctx, feature_cols = load_all()

SPLIT_DATE = "2016-03-01"


# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("Demand Forecasting")
st.sidebar.markdown("M5 Walmart dataset — 3 stores, 50 products.")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Forecast View", "Model Results", "Inventory Tool"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Data:** [M5 Forecasting — Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy)  \n"
    "**Models:** Linear Regression · SARIMA · LightGBM"
)


# ── PAGE 1: Overview ──────────────────────────────────────────────────────────

if page == "Overview":
    st.markdown("<h2 class='section-header'>Dataset Overview</h2>", unsafe_allow_html=True)

    n_series  = df.groupby(["store_id", "item_id"]).ngroups
    zero_rate = (df["sales"] == 0).mean() * 100
    avg_sales = df[df["sales"] > 0]["sales"].mean()
    date_range = f"{df['date'].min().strftime('%b %Y')} – {df['date'].max().strftime('%b %Y')}"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demand Series",    f"{n_series}")
    c2.metric("Date Range",        date_range)
    c3.metric("Avg Daily Sales",   f"{avg_sales:.1f} units")
    c4.metric("Zero-Sales Days",   f"{zero_rate:.1f}%")

    st.markdown("---")
    st.subheader("Demand Pattern Breakdown")
    st.markdown(
        "Each product-store series is classified into one of three categories. "
        "Intermittent items — those with many zero-sales days — are the hardest "
        "to forecast and are reported separately in the evaluation."
    )

    if "demand_type" in df.columns:
        counts = (
            df.drop_duplicates(["store_id", "item_id"])["demand_type"]
              .value_counts()
              .reindex(["high", "low", "intermittent"])
              .fillna(0)
        )
        fig_dt, ax_dt = plt.subplots(figsize=(6, 3))
        colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]]
        ax_dt.barh(counts.index, counts.values, color=colors, alpha=0.85)
        for i, v in enumerate(counts.values):
            ax_dt.text(v + 0.3, i, str(int(v)), va="center", fontsize=10)
        ax_dt.set_xlabel("Number of series")
        ax_dt.set_title("Series by Demand Type", color=PALETTE["primary"])
        ax_dt.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig_dt, use_container_width=True)
        plt.close(fig_dt)

    st.markdown("---")
    st.subheader("Sales Distribution")
    fig_dist = plot_demand_distribution(df)
    st.pyplot(fig_dist, use_container_width=True)
    plt.close(fig_dist)

    st.markdown("---")
    st.subheader("Average Sales by Store")
    store_avg = df.groupby("store_id")["sales"].mean().reset_index()
    fig_s, ax_s = plt.subplots(figsize=(6, 3))
    ax_s.bar(store_avg["store_id"], store_avg["sales"],
             color=PALETTE["secondary"], alpha=0.85)
    ax_s.set_ylabel("Avg Daily Sales (units)")
    ax_s.set_title("Average Daily Sales per Store", color=PALETTE["primary"])
    ax_s.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig_s, use_container_width=True)
    plt.close(fig_s)


# ── PAGE 2: Forecast View ─────────────────────────────────────────────────────

elif page == "Forecast View":
    st.markdown("<h2 class='section-header'>Forecast View</h2>", unsafe_allow_html=True)
    st.markdown(
        "Select a store and product to see how each model performs on the held-out test set. "
        "SARIMA is only available for the top-20 items by volume — if it's missing for "
        "your selection, try one of the higher-volume items."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        store_sel = st.selectbox("Store", sorted(df["store_id"].unique()))
    with col_b:
        items_in_store = sorted(df[df["store_id"] == store_sel]["item_id"].unique())
        item_sel = st.selectbox("Item", items_in_store)

    series     = df[(df["store_id"] == store_sel) & (df["item_id"] == item_sel)].copy()
    test_series = series[series["date"] >= SPLIT_DATE]

    if len(test_series) == 0:
        st.warning("No test data available for this selection.")
    else:
        X_test_s  = test_series[feature_cols].fillna(0)
        forecasts = {}

        if "Linear Regression" in models:
            X_sc = scaler.transform(X_test_s)
            forecasts["Linear Regression"] = np.maximum(
                models["Linear Regression"].predict(X_sc), 0
            )

        if "LightGBM" in models:
            forecasts["LightGBM"] = np.maximum(
                models["LightGBM"].predict(X_test_s), 0
            )

        # look up pre-computed SARIMA predictions for this series
        sarima_series = []
        for date in test_series["date"]:
            key = (store_sel, item_sel, pd.Timestamp(date))
            sarima_series.append(sarima_preds.get(key, np.nan))

        sarima_arr = np.array(sarima_series)
        if not np.all(np.isnan(sarima_arr)):
            forecasts["SARIMA"] = sarima_arr

        fig_fc = plot_forecast(
            dates=test_series["date"].values,
            actuals=test_series["sales"].values,
            forecasts_dict=forecasts,
            title=f"{store_sel} / {item_sel} — Test Set Forecast",
        )
        st.pyplot(fig_fc, use_container_width=True)
        plt.close(fig_fc)

        # demand type badge
        if "demand_type" in series.columns:
            dt = series["demand_type"].iloc[0]
            emoji = {"high": "🟢", "low": "🟡", "intermittent": "🔴"}.get(dt, "⚪")
            note = {
                "high":         "regular demand — model should perform well here",
                "low":          "low volume — small absolute errors but high relative error",
                "intermittent": "many zero-sales days — hardest category for any model",
            }.get(dt, "")
            st.caption(f"{emoji} Demand type: **{dt}** — {note}")


# ── PAGE 3: Model Results ─────────────────────────────────────────────────────

elif page == "Model Results":
    st.markdown("<h2 class='section-header'>Model Performance</h2>", unsafe_allow_html=True)
    st.markdown(
        "All models evaluated on a time-based holdout set (March 2016 onwards). "
        "SARIMA results cover the top-20 items only — it's not compared directly "
        "to LightGBM overall but serves as a classical benchmark on high-volume series."
    )

    # overall results table
    st.subheader("Overall Metrics")
    res_df = pd.DataFrame({
        name: {"MAE": m["MAE"], "RMSE": m["RMSE"]}
        for name, m in results.items()
    }).T.reset_index()
    res_df.columns = ["Model", "MAE", "RMSE"]

    st.dataframe(
        res_df.style
              .format({"MAE": "{:.3f}", "RMSE": "{:.3f}"})
              .highlight_min(subset=["MAE", "RMSE"], color="#d6eaf8"),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "* SARIMA is evaluated on the top-20 items by volume only — "
        "fitting one SARIMA model per series across all 150 would take 30+ minutes."
    )

    st.markdown("---")
    st.subheader("Performance by Demand Segment")
    st.markdown(
        "The segment breakdown is where the real insight is. All models "
        "struggle with intermittent items — this is an honest and important "
        "limitation to understand and discuss."
    )

    rows = []
    for model_name, segs in seg_results.items():
        for seg, metrics in segs.items():
            rows.append({
                "Model":   model_name,
                "Segment": seg.title(),
                "MAE":     metrics["MAE"],
                "RMSE":    metrics["RMSE"],
                "N rows":  metrics["n"],
            })
    seg_df = pd.DataFrame(rows)
    st.dataframe(
        seg_df.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("MAE by Demand Segment — Bar Chart")
    seg_plot_data = {
        seg: {m: seg_results[m].get(seg, {"MAE": 0, "RMSE": 0})
              for m in seg_results}
        for seg in ["high", "low", "intermittent"]
    }
    from utils import plot_model_comparison
    fig_cmp = plot_model_comparison(seg_plot_data)
    st.pyplot(fig_cmp, use_container_width=True)
    plt.close(fig_cmp)

    # feature importance
    fi_path = os.path.join("plots", "feature_importance.png")
    if os.path.exists(fi_path):
        st.markdown("---")
        st.subheader("LightGBM Feature Importance")
        st.markdown(
            "Lag features and rolling averages dominate — past sales "
            "are the strongest signal for future demand."
        )
        st.image(fi_path, use_container_width=True)

    st.markdown("---")
    st.subheader("Why SARIMA instead of Prophet?")
    st.markdown("""
    **SARIMA** (Seasonal AutoRegressive Integrated Moving Average) is the
    classical statistical approach to time series. Unlike LightGBM which
    treats forecasting as a regression problem using engineered features,
    SARIMA models the autocorrelation structure of the series directly —
    it learns that sales today depend on sales yesterday, last week,
    and the same day last season.

    The order used here is **SARIMA(1,1,1)(1,1,1,7)**:
    - `(1,1,1)` — one autoregressive lag, first-order differencing for stationarity, one moving average term
    - `(1,1,1,7)` — the same structure repeated for the weekly seasonal cycle (s=7)

    SARIMA tends to work well for clean, regular series. It struggles with
    intermittent demand — where the series has many zero values — which is
    why LightGBM wins overall despite SARIMA's interpretability advantage.
    """)


# ── PAGE 4: Inventory Tool ────────────────────────────────────────────────────

elif page == "Inventory Tool":
    st.markdown("<h2 class='section-header'>Inventory Planning Tool</h2>", unsafe_allow_html=True)
    st.markdown(
        "Forecast error has a direct cost. Over-forecast → excess stock and holding costs. "
        "Under-forecast → stockouts and lost revenue. "
        "Use the sliders to estimate the weekly cost impact of different forecast accuracy levels."
    )

    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.subheader("Your Cost Parameters")
        holding_cost  = st.slider("Holding cost per unit per day (£)", 0.10, 2.00, 0.50, 0.05)
        stockout_cost = st.slider("Lost margin per unit stockout (£)", 0.10, 5.00, 1.00, 0.10)
        n_skus        = st.slider("Number of SKUs in your range", 10, 500, 150, 10)
        horizon_weeks = st.slider("Planning horizon (weeks)", 1, 12, 4)

    with col_r:
        st.subheader("Weekly Cost Estimates")

        best_model = cost_ctx.get("best_model", "LightGBM")
        best_mae   = results.get(best_model, {}).get("MAE", 1.0)
        lr_mae     = results.get("Linear Regression", {}).get("MAE", 2.0)

        weekly_best = (best_mae * 0.5 * holding_cost * 7 * n_skus +
                       best_mae * 0.5 * stockout_cost * 7 * n_skus)
        weekly_lr   = (lr_mae   * 0.5 * holding_cost * 7 * n_skus +
                       lr_mae   * 0.5 * stockout_cost * 7 * n_skus)
        saving      = weekly_lr - weekly_best

        st.metric(f"Est. weekly cost ({best_model})",     f"£{weekly_best:,.0f}")
        st.metric("Est. weekly cost (Linear baseline)",   f"£{weekly_lr:,.0f}")
        st.metric(
            "Weekly saving vs baseline",
            f"£{saving:,.0f}",
            delta=f"£{saving * horizon_weeks:,.0f} over {horizon_weeks} weeks"
        )

        st.markdown("---")
        st.caption(
            "Estimates are based on test-set MAE and assume an even split between "
            "over- and under-forecasting errors. Real inventory optimisation would "
            "incorporate lead times, safety stock, and demand uncertainty — but this "
            "gives a directionally correct picture of why forecast accuracy has real business value."
        )

    st.markdown("---")
    st.subheader("Known Limitations")
    st.markdown("""
    **Intermittent demand** — standard models including SARIMA and LightGBM are
    not well suited to series with many zero values. Croston's method or
    zero-inflated regression would be more appropriate for these items.

    **Cold-start problem** — new products with less than 28 days of history
    cannot use lag features. A fallback using category-level averages is recommended.

    **SARIMA scalability** — SARIMA fits one model per series, which doesn't
    scale to hundreds of products without parallelisation. LightGBM is the
    practical choice for large catalogues.
    """)
