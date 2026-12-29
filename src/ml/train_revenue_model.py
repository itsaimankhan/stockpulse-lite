from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_monthly_product_panel(clean_df: pd.DataFrame) -> pd.DataFrame:
    df = clean_df.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["period"] = df["invoice_date"].dt.to_period("M")

    panel = (
        df.groupby(["stockcode", "period"], as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            orders=("invoice", "nunique"),
            avg_price=("price", "mean"),
        )
        .sort_values(["stockcode", "period"])
    )

    all_periods = pd.period_range(panel["period"].min(), panel["period"].max(), freq="M")
    stockcodes = panel["stockcode"].unique()
    grid = pd.MultiIndex.from_product([stockcodes, all_periods], names=["stockcode", "period"]).to_frame(index=False)

    panel = grid.merge(panel, on=["stockcode", "period"], how="left")
    panel["revenue"] = panel["revenue"].fillna(0.0)
    panel["units"] = panel["units"].fillna(0.0)
    panel["orders"] = panel["orders"].fillna(0.0)
    panel["avg_price"] = panel.groupby("stockcode")["avg_price"].ffill().fillna(0.0)

    g = panel.groupby("stockcode", sort=False)
    panel["lag_1_rev"] = g["revenue"].shift(1)
    panel["lag_2_rev"] = g["revenue"].shift(2)
    panel["lag_3_rev"] = g["revenue"].shift(3)
    panel["lag_12_rev"] = g["revenue"].shift(12)
    panel["roll_mean_3_rev"] = g["revenue"].transform(lambda s: s.shift(1).rolling(3).mean())
    panel["lag_1_orders"] = g["orders"].shift(1)
    panel["month_num"] = panel["period"].dt.month.astype(int)
    panel["period_str"] = panel["period"].astype(str)
    panel["target_next_rev"] = g["revenue"].shift(-1)

    panel = panel.dropna(subset=["lag_1_rev", "target_next_rev"]).copy()
    panel["lag_2_rev"] = panel["lag_2_rev"].fillna(0.0)
    panel["lag_3_rev"] = panel["lag_3_rev"].fillna(0.0)
    panel["lag_12_rev"] = panel["lag_12_rev"].fillna(0.0)
    panel["roll_mean_3_rev"] = panel["roll_mean_3_rev"].fillna(panel["lag_1_rev"])
    panel["lag_1_orders"] = panel["lag_1_orders"].fillna(0.0)
    return panel


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_evaluate(input_parquet: Path, out_dir: Path, test_months: int = 3) -> None:
    clean_df = pd.read_parquet(input_parquet)
    panel = build_monthly_product_panel(clean_df)

    periods_sorted = sorted(panel["period"].unique())
    cutoff_periods = set(periods_sorted[-test_months:])

    train_df = panel[~panel["period"].isin(cutoff_periods)].copy()
    test_df = panel[panel["period"].isin(cutoff_periods)].copy()

    feature_cols_num = [
        "lag_1_rev",
        "lag_2_rev",
        "lag_3_rev",
        "lag_12_rev",
        "roll_mean_3_rev",
        "lag_1_orders",
        "avg_price",
    ]
    feature_cols_cat = ["month_num"]

    y_train = train_df["target_next_rev"].to_numpy(dtype=float)
    y_test = test_df["target_next_rev"].to_numpy(dtype=float)

    naive_pred = test_df["lag_1_rev"].to_numpy(dtype=float)
    naive_metrics = evaluate_predictions(y_test, naive_pred)

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                feature_cols_num,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
        ]
    )

    model = Pipeline([("preprocess", preprocess), ("regressor", LinearRegression())])
    model.fit(train_df[feature_cols_num + feature_cols_cat], y_train)

    lr_pred = model.predict(test_df[feature_cols_num + feature_cols_cat])
    lr_metrics = evaluate_predictions(y_test, lr_pred)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "split_strategy": f"chronological_last_{test_months}_periods_test",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_periods": [str(p) for p in sorted(cutoff_periods)],
        "naive_baseline_lag1": naive_metrics,
        "linear_regression": lr_metrics,
        "limitations": [
            "Linear Regression can underfit sharp Q4 holiday spikes and negative/zero-clipped forecasts.",
            "Trained on product-month revenue only; excludes COGS, stock-on-hand, and profit.",
            "Historical transactions do not guarantee future demand.",
        ],
    }

    (out_dir / "ml_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    sample_out = test_df[["stockcode", "period_str", "lag_1_rev", "target_next_rev"]].copy()
    sample_out["naive_pred"] = naive_pred
    sample_out["lr_pred"] = lr_pred
    sample_out["lr_error"] = sample_out["target_next_rev"] - sample_out["lr_pred"]
    sample_out["stockcode"] = sample_out["stockcode"].astype(str)
    sample_out["period_str"] = sample_out["period_str"].astype(str)
    sample_out.to_parquet(out_dir / "test_predictions.parquet", index=False)

    md_lines = [
        "# Phase 3 — Chronological Revenue Forecast Evaluation",
        "",
        f"- **Split:** Chronological (test periods: `{', '.join(metrics_payload['test_periods'])}`, train rows: `{len(train_df):,}`, test rows: `{len(test_df):,}`)",
        f"- **Naive Baseline (`lag_1_rev`):** MAE `{naive_metrics['mae']:.2f}` | RMSE `{naive_metrics['rmse']:.2f}` | R² `{naive_metrics['r2']:.4f}`",
        f"- **Linear Regression:** MAE `{lr_metrics['mae']:.2f}` | RMSE `{lr_metrics['rmse']:.2f}` | R² `{lr_metrics['r2']:.4f}`",
        "",
        "## Limitations & Viva Notes",
        "- Zero future leakage: all lags and rolling means are shifted strictly backward inside each `stockcode`.",
        "- Missing months are filled on a complete monthly grid so lags never jump across inactive periods.",
        "- No profit/margin claims are made because cost data is absent.",
    ]
    (out_dir / "ml_evaluation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(metrics_payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train chronological Linear Regression revenue baseline.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/retail_clean.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/ml"))
    parser.add_argument("--test-months", type=int, default=3)
    args = parser.parse_args()
    train_and_evaluate(args.input, args.out_dir, args.test_months)


if __name__ == "__main__":
    main()