"""
utils.py — data loading, feature engineering, metrics, and plotting.

Everything shared between train.py and app.py lives here.
If you want to experiment with different lag windows or add new
calendar features, this is the only file you need to touch.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import warnings
warnings.filterwarnings("ignore")


# ── Colour palette ────────────────────────────────────────────────────────────

PALETTE = {
    "primary":   "#1b4f72",
    "secondary": "#2e86c1",
    "accent":    "#e74c3c",
    "green":     "#1e8449",
    "amber":     "#d68910",
    "light":     "#d6eaf8",
    "grey":      "#717d7e",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_m5_subset(data_dir="data", n_stores=3, n_items=50, random_state=42):
    """
    Load and reshape a manageable subset of the M5 dataset.

    The full M5 dataset has 30,490 item-store series — far too many to
    run Prophet on every one. We take the top n_stores by total sales
    volume and the top n_items by total sales within those stores.
    This gives us n_stores * n_items = 150 real demand series, which
    is more than enough to demonstrate the multi-series challenge.

    Returns a long-format DataFrame with columns:
        store_id, item_id, date, sales, and sell_price (if available)
    """
    import os

    sales_path = os.path.join(data_dir, "sales_train_validation.csv")
    cal_path   = os.path.join(data_dir, "calendar.csv")
    price_path = os.path.join(data_dir, "sell_prices.csv")

    print("  Reading sales file (this is a large file, give it a moment)...")
    sales = pd.read_csv(sales_path)

    # keep only the 3 store categories we want
    np.random.seed(random_state)
    all_stores = sales["store_id"].unique()
    # pick stores from different states so we get genuine variety
    target_stores = ["CA_1", "TX_1", "WI_1"]
    available = [s for s in target_stores if s in all_stores]
    if len(available) < n_stores:
        available = list(all_stores[:n_stores])

    sales = sales[sales["store_id"].isin(available)].copy()

    # pick the top n_items by total sales so we have a meaningful signal
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    sales["total"] = sales[day_cols].sum(axis=1)
    top_items = (
        sales.groupby("item_id")["total"]
             .sum()
             .nlargest(n_items)
             .index.tolist()
    )
    sales = sales[sales["item_id"].isin(top_items)].copy()
    sales = sales.drop(columns=["total"])

    # melt from wide (one column per day) to long (one row per day)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_long = sales.melt(
        id_vars=id_cols,
        value_vars=day_cols,
        var_name="d",
        value_name="sales",
    )

    # join the calendar to get real dates
    print("  Joining calendar...")
    calendar = pd.read_csv(cal_path, parse_dates=["date"])
    calendar = calendar[["d", "date", "wm_yr_wk", "weekday", "wday",
                          "month", "year", "event_name_1", "event_type_1",
                          "snap_CA", "snap_TX", "snap_WI"]]

    df = sales_long.merge(calendar, on="d", how="left")
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    # join sell prices
    print("  Joining sell prices...")
    prices = pd.read_csv(price_path)
    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    # fill missing prices with item median
    df["sell_price"] = df.groupby("item_id")["sell_price"].transform(
        lambda x: x.fillna(x.median())
    )
    df["sell_price"] = df["sell_price"].fillna(df["sell_price"].median())

    # binary flag for whether a national/regional event is happening
    df["is_event"] = df["event_name_1"].notna().astype(int)

    # SNAP flag for the relevant state (food assistance programme — drives demand spikes)
    state_snap = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
    df["snap"] = df.apply(
        lambda row: row.get(state_snap.get(row["state_id"], "snap_CA"), 0), axis=1
    )

    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def build_features(df):
    """
    Build all model features. Works on the full multi-series DataFrame —
    lag and rolling features are always computed within (store, item) groups
    to avoid leaking sales history from one product into another.
    """
    df = df.copy()

    # ── 1. Calendar ──────────────────────────────────────────────────────
    df["day_of_week"]  = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"]        = df["date"].dt.month
    df["year"]         = df["date"].dt.year
    df["quarter"]      = df["date"].dt.quarter
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    # ── 2. Lag features ──────────────────────────────────────────────────
    # shift within each (store, item) group — critical for correctness
    grp = df.groupby(["store_id", "item_id"])["sales"]
    for lag in [7, 14, 28]:
        df[f"lag_{lag}"] = grp.shift(lag)

    # ── 3. Rolling statistics ─────────────────────────────────────────────
    for window in [7, 28]:
        df[f"rolling_mean_{window}"] = (
            grp.transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"rolling_std_{window}"] = (
            grp.transform(lambda x: x.shift(1).rolling(window, min_periods=1).std().fillna(0))
        )

    # ── 4. Price features ────────────────────────────────────────────────
    df["price_change"] = df.groupby(["store_id", "item_id"])["sell_price"].pct_change().fillna(0)

    # fill NaNs from lagging
    lag_cols = [c for c in df.columns if c.startswith("lag_") or c.startswith("rolling_")]
    df[lag_cols] = df[lag_cols].fillna(0)

    return df


def get_feature_columns():
    """
    The exact feature list passed to the ML models.
    Keeping this centralised means train.py and app.py never disagree.
    """
    return [
        "day_of_week", "day_of_month", "week_of_year", "month", "year",
        "quarter", "is_weekend", "is_month_end",
        "is_event", "snap", "sell_price", "price_change",
        "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_mean_28",
        "rolling_std_7", "rolling_std_28",
    ]


# ── Demand pattern classification ─────────────────────────────────────────────

def classify_demand_pattern(series):
    """
    Classify a demand series into one of three categories:
      - 'intermittent' : more than 40% of days are zero
      - 'low'          : non-zero but average sales under 2 units/day
      - 'high'         : regular demand above 2 units/day

    This classification drives the segment-level evaluation in train.py
    and is used to highlight model limitations for intermittent items.
    """
    zero_rate = (series == 0).mean()
    avg_sales = series[series > 0].mean() if (series > 0).any() else 0

    if zero_rate > 0.40:
        return "intermittent"
    elif avg_sales < 2:
        return "low"
    else:
        return "high"


# ── Metrics ───────────────────────────────────────────────────────────────────

def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))

def mape(y_true, y_pred, eps=1e-8):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true > eps
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_forecast(dates, actuals, forecasts_dict, title="Demand Forecast", ax=None):
    """
    Line chart overlaying actual sales against one or more model forecasts.
    forecasts_dict should be {model_name: array_of_predictions}.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))
    else:
        fig = ax.get_figure()

    ax.plot(dates, actuals, color=PALETTE["primary"], linewidth=1.2,
            label="Actual", zorder=3)

    colors = [PALETTE["secondary"], PALETTE["accent"], PALETTE["green"]]
    styles = ["-", "--", ":"]
    for i, (name, preds) in enumerate(forecasts_dict.items()):
        ax.plot(dates, preds,
                color=colors[i % len(colors)],
                linestyle=styles[i % len(styles)],
                linewidth=1.2, label=name, alpha=0.85)

    ax.set_title(title, fontsize=12, color=PALETTE["primary"])
    ax.set_xlabel("Date")
    ax.set_ylabel("Units Sold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_model_comparison(results_by_segment):
    """
    Grouped bar chart comparing MAE across models and demand segments.
    Makes it easy to see at a glance that all models struggle on intermittent items.
    """
    segments  = ["high", "low", "intermittent"]
    model_names = list(next(iter(results_by_segment.values())).keys())
    x = np.arange(len(segments))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]]

    for i, model in enumerate(model_names):
        maes = [results_by_segment[seg][model]["MAE"] for seg in segments]
        bars = ax.bar(x + i * width, maes, width, label=model,
                      color=colors[i], alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels(["High Demand", "Low Demand", "Intermittent"])
    ax.set_ylabel("MAE (units)")
    ax.set_title("Forecast Error by Demand Segment and Model", color=PALETTE["primary"])
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_demand_distribution(df):
    """
    Histogram of daily sales across all items, with demand segment
    boundaries marked. Gives a feel for how skewed the distribution is.
    """
    fig, ax = plt.subplots(figsize=(9, 3.5))
    non_zero = df[df["sales"] > 0]["sales"]
    ax.hist(non_zero, bins=60, color=PALETTE["secondary"], alpha=0.75, edgecolor="white")
    ax.axvline(2, color=PALETTE["accent"], linestyle="--", linewidth=1.5,
               label="Low / High demand boundary (2 units)")
    ax.set_xlabel("Daily Sales (units)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Non-Zero Daily Sales", color=PALETTE["primary"])
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return fig
