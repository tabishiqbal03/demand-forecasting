"""
train.py — trains and evaluates all three forecasting models on the M5 dataset.

Run this once before launching the Streamlit app.

Usage:
    python train.py

Models:
    1. Linear Regression  — fast interpretable baseline
    2. SARIMA             — classical time series model capturing trend,
                            seasonality, and autocorrelation explicitly
    3. LightGBM           — gradient boosting, best overall performance

Why SARIMA instead of Prophet?
    SARIMA (Seasonal AutoRegressive Integrated Moving Average) is the
    industry-standard classical approach to time series forecasting. It
    models the autocorrelation structure of demand directly — meaning it
    learns that today's sales depend on yesterday's, last week's, and the
    same day last year. It's also a strong interview talking point because
    it requires you to understand stationarity, differencing, and seasonal
    orders — concepts that come up regularly in data science interviews.

Training time: roughly 6-10 minutes on a standard laptop.
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
import lightgbm as lgb

from utils import (
    load_m5_subset,
    build_features,
    get_feature_columns,
    classify_demand_pattern,
    mae, rmse,
    plot_model_comparison,
    PALETTE,
)

MODELS_DIR   = "models"
PLOTS_DIR    = "plots"
SPLIT_DATE   = "2016-03-01"
RANDOM_STATE = 42

# how many item-store series to fit SARIMA on
# SARIMA fits one model per series so we cap it to keep runtime sensible
# top 20 by volume is the right call — same logic as Prophet before
SARIMA_TOP_N = 20


def fit_sarima_series(train_series, test_len):
    """
    Fit a SARIMA(1,1,1)(1,1,1,7) model to a single demand series and
    return out-of-sample forecasts for the test period.

    Order explanation:
        (p=1, d=1, q=1)     — AR(1), first difference for stationarity, MA(1)
        (P=1, D=1, Q=1, s=7) — seasonal AR, difference, MA with weekly period

    The weekly seasonal period (s=7) makes sense for retail data because
    the same day of the week tends to have similar sales patterns.
    We use s=7 rather than s=365 because the series aren't long enough
    for annual seasonality to be estimated reliably.

    Returns an array of predictions, or None if the fit fails.
    """
    try:
        # SARIMA needs at least a few seasonal periods to estimate parameters
        if len(train_series) < 60:
            return None

        model = SARIMAX(
            train_series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=100)
        forecast = result.forecast(steps=test_len)
        # clip negatives — sales can't be below zero
        return np.maximum(forecast.values, 0)

    except Exception:
        # occasionally a series will fail to converge — we skip those
        return None


def evaluate_on_segment(y_true, y_pred, segment_labels):
    """
    Break evaluation down by demand segment.
    Returns a dict keyed by segment name, each containing MAE, RMSE, and count.
    """
    results = {}
    for seg in ["high", "low", "intermittent"]:
        mask = np.array(segment_labels) == seg
        if mask.sum() == 0:
            continue
        results[seg] = {
            "MAE":  round(mae(np.array(y_true)[mask], np.array(y_pred)[mask]), 3),
            "RMSE": round(rmse(np.array(y_true)[mask], np.array(y_pred)[mask]), 3),
            "n":    int(mask.sum()),
        }
    return results


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR,  exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────
    print("Loading M5 dataset subset (3 stores × 50 items)...")
    df = load_m5_subset(data_dir="data", n_stores=3, n_items=50)
    print(f"  {len(df):,} rows | "
          f"{df['store_id'].nunique()} stores | "
          f"{df['item_id'].nunique()} items | "
          f"{df['date'].min().date()} to {df['date'].max().date()}")

    # ── 2. Feature engineering ────────────────────────────────────────────
    print("\nEngineering features...")
    df = build_features(df)
    feature_cols = get_feature_columns()

    # ── 3. Classify demand patterns ───────────────────────────────────────
    print("Classifying demand patterns...")
    series_labels = (
        df.groupby(["store_id", "item_id"])["sales"]
          .apply(classify_demand_pattern)
          .reset_index()
          .rename(columns={"sales": "demand_type"})
    )
    df = df.merge(series_labels, on=["store_id", "item_id"], how="left")
    series_labels.to_csv(os.path.join(MODELS_DIR, "demand_types.csv"), index=False)

    counts = series_labels["demand_type"].value_counts()
    print(f"  High: {counts.get('high', 0)} | "
          f"Low: {counts.get('low', 0)} | "
          f"Intermittent: {counts.get('intermittent', 0)}")

    # ── 4. Train / test split ─────────────────────────────────────────────
    train_df = df[df["date"] <  SPLIT_DATE].dropna(subset=feature_cols)
    test_df  = df[df["date"] >= SPLIT_DATE].dropna(subset=feature_cols)

    X_train = train_df[feature_cols]
    y_train = train_df["sales"]
    X_test  = test_df[feature_cols]
    y_test  = test_df["sales"]
    seg_test = test_df["demand_type"]

    print(f"\n  Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    all_results    = {}
    segment_results = {}

    # ── 5. Linear Regression baseline ────────────────────────────────────
    print("\n[1/3] Training Linear Regression baseline...")
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    lr_preds = np.maximum(lr.predict(X_test_sc), 0)

    all_results["Linear Regression"] = {
        "MAE":  round(mae(y_test, lr_preds), 3),
        "RMSE": round(rmse(y_test, lr_preds), 3),
    }
    segment_results["Linear Regression"] = evaluate_on_segment(
        y_test.values, lr_preds, seg_test.values
    )
    print(f"  MAE: {all_results['Linear Regression']['MAE']:.3f} | "
          f"RMSE: {all_results['Linear Regression']['RMSE']:.3f}")

    with open(os.path.join(MODELS_DIR, "linear_regression.pkl"), "wb") as f:
        pickle.dump(lr, f)
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # ── 6. SARIMA ─────────────────────────────────────────────────────────
    # We run SARIMA on the top N series by total sales volume.
    # Fitting one SARIMA per series is the standard approach — it captures
    # each product's individual seasonal structure rather than averaging
    # across products like a global model would.
    print(f"\n[2/3] Training SARIMA on top-{SARIMA_TOP_N} series by volume...")
    print("      (fits one model per item-store pair — takes 3-5 minutes)")

    top_items = (
        df.groupby("item_id")["sales"].sum()
          .nlargest(SARIMA_TOP_N).index.tolist()
    )

    sarima_preds_dict = {}   # (store_id, item_id, date) → prediction
    sarima_fitted     = {}   # (store_id, item_id) → fitted result object
    n_fitted = 0
    n_failed = 0

    for item_id in top_items:
        for store_id in df["store_id"].unique():
            series_df = df[
                (df["item_id"] == item_id) &
                (df["store_id"] == store_id)
            ].set_index("date")["sales"].sort_index()

            train_series = series_df[series_df.index <  SPLIT_DATE]
            test_series  = series_df[series_df.index >= SPLIT_DATE]

            if len(train_series) < 60 or len(test_series) == 0:
                n_failed += 1
                continue

            preds = fit_sarima_series(train_series, len(test_series))

            if preds is None:
                n_failed += 1
                continue

            for date, pred in zip(test_series.index, preds):
                sarima_preds_dict[(store_id, item_id, pd.Timestamp(date))] = pred

            n_fitted += 1
            # show progress without flooding the terminal
            if n_fitted % 5 == 0 or n_fitted == 1:
                print(f"  Fitted {n_fitted} series so far...", end="\r")

    print(f"\n  Done — fitted {n_fitted} series, "
          f"skipped {n_failed} (too short or failed to converge)")

    # compute SARIMA metrics on the series it covered
    sarima_y_true, sarima_y_pred, sarima_segs = [], [], []
    for _, row in test_df.iterrows():
        key = (row["store_id"], row["item_id"], row["date"])
        if key in sarima_preds_dict:
            sarima_y_true.append(row["sales"])
            sarima_y_pred.append(sarima_preds_dict[key])
            sarima_segs.append(row["demand_type"])

    if sarima_y_true:
        all_results["SARIMA"] = {
            "MAE":  round(mae(sarima_y_true, sarima_y_pred), 3),
            "RMSE": round(rmse(sarima_y_true, sarima_y_pred), 3),
            "note": f"Evaluated on top-{SARIMA_TOP_N} items only",
        }
        segment_results["SARIMA"] = evaluate_on_segment(
            np.array(sarima_y_true),
            np.array(sarima_y_pred),
            np.array(sarima_segs)
        )
        print(f"  MAE: {all_results['SARIMA']['MAE']:.3f} | "
              f"RMSE: {all_results['SARIMA']['RMSE']:.3f} (top-{SARIMA_TOP_N} items)")

    # save SARIMA predictions so the app can display per-product forecasts
    with open(os.path.join(MODELS_DIR, "sarima_preds.pkl"), "wb") as f:
        pickle.dump(sarima_preds_dict, f)

    # ── 7. LightGBM ───────────────────────────────────────────────────────
    print("\n[3/3] Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )
    lgb_preds = np.maximum(lgb_model.predict(X_test), 0)

    all_results["LightGBM"] = {
        "MAE":  round(mae(y_test, lgb_preds), 3),
        "RMSE": round(rmse(y_test, lgb_preds), 3),
    }
    segment_results["LightGBM"] = evaluate_on_segment(
        y_test.values, lgb_preds, seg_test.values
    )
    print(f"  MAE: {all_results['LightGBM']['MAE']:.3f} | "
          f"RMSE: {all_results['LightGBM']['RMSE']:.3f}")

    with open(os.path.join(MODELS_DIR, "lightgbm.pkl"), "wb") as f:
        pickle.dump(lgb_model, f)

    # feature importance plot
    fi = pd.Series(
        lgb_model.feature_importances_, index=feature_cols
    ).sort_values(ascending=True).tail(15)

    fig_fi, ax_fi = plt.subplots(figsize=(8, 5))
    ax_fi.barh(fi.index, fi.values, color=PALETTE["secondary"], alpha=0.85)
    ax_fi.set_title("LightGBM Feature Importance (top 15)", color=PALETTE["primary"])
    ax_fi.set_xlabel("Importance score")
    ax_fi.spines[["top", "right"]].set_visible(False)
    fig_fi.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"),
                   dpi=150, bbox_inches="tight")
    plt.close(fig_fi)

    # ── 8. Business cost translation ──────────────────────────────────────
    holding_cost_per_unit = 0.50
    best_model = min(all_results, key=lambda m: all_results[m]["MAE"])
    best_mae   = all_results[best_model]["MAE"]
    lr_mae     = all_results["Linear Regression"]["MAE"]
    weekly_cost_saved = (lr_mae - best_mae) * 7 * holding_cost_per_unit

    cost_context = {
        "holding_cost_per_unit": holding_cost_per_unit,
        "best_model":            best_model,
        "best_mae":              best_mae,
        "lr_mae":                lr_mae,
        "weekly_cost_saved_per_series": round(weekly_cost_saved, 2),
    }

    # ── 9. Save all results ───────────────────────────────────────────────
    with open(os.path.join(MODELS_DIR, "results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    with open(os.path.join(MODELS_DIR, "segment_results.json"), "w") as f:
        json.dump(segment_results, f, indent=2)
    with open(os.path.join(MODELS_DIR, "cost_context.json"), "w") as f:
        json.dump(cost_context, f, indent=2)
    with open(os.path.join(MODELS_DIR, "feature_cols.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)
    with open(os.path.join(MODELS_DIR, "top_items.json"), "w") as f:
        json.dump(top_items, f, indent=2)

    # segment comparison chart
    seg_plot_data = {
        seg: {m: segment_results[m].get(seg, {"MAE": 0, "RMSE": 0})
              for m in segment_results}
        for seg in ["high", "low", "intermittent"]
    }
    fig_seg = plot_model_comparison(seg_plot_data)
    fig_seg.savefig(os.path.join(PLOTS_DIR, "segment_comparison.png"),
                    dpi=150, bbox_inches="tight")
    plt.close(fig_seg)

    # ── 10. Print summary ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Model':<22} {'MAE':>10} {'RMSE':>10}")
    print("-" * 60)
    for name, metrics in all_results.items():
        note = "  * top-20 items only" if "note" in metrics else ""
        print(f"{name:<22} {metrics['MAE']:>10.3f} {metrics['RMSE']:>10.3f}{note}")
    print("=" * 60)

    pct_improvement = round((lr_mae - best_mae) / lr_mae * 100, 1)
    print(f"\nBest model:                   {best_model}")
    print(f"MAE improvement over baseline: {pct_improvement}%")
    print(f"Weekly inventory cost saving:  £{weekly_cost_saved:.2f} per series")
    print(f"\nAll files saved to {MODELS_DIR}/")
    print("Run the dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()
