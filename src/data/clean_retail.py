from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def clean_online_retail(
    input_csv: Path,
    clean_parquet: Path,
    returns_parquet: Path,
    report_md: Path,
    report_json: Path,
) -> None:
    df = pd.read_csv(
        input_csv,
        encoding="ISO-8859-1",
        dtype={"Invoice": "string", "StockCode": "string", "Description": "string", "Country": "string"},
    )
    raw_rows = int(len(df))

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    expected = ["invoice", "stockcode", "description", "quantity", "invoicedate", "price", "customer_id", "country"]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    df["invoice"] = df["invoice"].str.strip()
    df["stockcode"] = df["stockcode"].str.strip()
    df["description"] = df["description"].str.strip()
    df["country"] = df["country"].str.strip()
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")

    df["invoice_date"] = pd.to_datetime(df["invoicedate"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    exact_dupes = int(df.duplicated().sum())
    df_dedup = df.drop_duplicates().copy()

    is_cancel = df_dedup["invoice"].str.startswith("C", na=False)
    is_return = is_cancel | (df_dedup["quantity"] < 0)
    bad_date = df_dedup["invoice_date"].isna()
    non_pos_qty = df_dedup["quantity"].isna() | (df_dedup["quantity"] <= 0)
    non_pos_price = df_dedup["price"].isna() | (df_dedup["price"] <= 0)
    missing_desc = df_dedup["description"].isna() | (df_dedup["description"] == "")

    returns_df = df_dedup.loc[is_return & (~bad_date)].copy()
    returns_df["gross_return_value"] = returns_df["quantity"] * returns_df["price"]

    valid_mask = (~bad_date) & (~is_return) & (~non_pos_qty) & (~non_pos_price)
    clean_df = df_dedup.loc[valid_mask].copy()
    clean_df["revenue"] = clean_df["quantity"] * clean_df["price"]
    clean_df["year_month"] = clean_df["invoice_date"].dt.to_period("M").astype(str)
    clean_df["missing_customer_id"] = clean_df["customer_id"].isna()
    clean_df["missing_description"] = clean_df["description"].isna() | (clean_df["description"] == "")

    # Keep customer_id as nullable Int64 for Parquet compatibility
    clean_df["customer_id"] = clean_df["customer_id"].astype("float64")
    returns_df["customer_id"] = returns_df["customer_id"].astype("float64")

    clean_parquet.parent.mkdir(parents=True, exist_ok=True)
    returns_parquet.parent.mkdir(parents=True, exist_ok=True)
    report_md.parent.mkdir(parents=True, exist_ok=True)

    clean_df.to_parquet(clean_parquet, index=False)
    returns_df.to_parquet(returns_parquet, index=False)

    summary = {
        "source_file": str(input_csv),
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_dupes,
        "deduped_rows": int(len(df_dedup)),
        "invalid_or_missing_date_rows": int(bad_date.sum()),
        "cancellation_or_return_rows": int(len(returns_df)),
        "c_prefix_invoices_in_dedup": int(is_cancel.sum()),
        "non_positive_quantity_non_return_rows": int((non_pos_qty & (~is_return) & (~bad_date)).sum()),
        "non_positive_price_non_return_rows": int((non_pos_price & (~is_return) & (~bad_date)).sum()),
        "missing_description_in_dedup": int(missing_desc.sum()),
        "clean_sales_rows": int(len(clean_df)),
        "clean_sales_missing_customer_id": int(clean_df["missing_customer_id"].sum()),
        "clean_sales_total_revenue": float(np.nansum(clean_df["revenue"].to_numpy(dtype=float))),
        "returns_gross_value": float(np.nansum(returns_df["gross_return_value"].to_numpy(dtype=float))),
        "date_min": str(clean_df["invoice_date"].min()),
        "date_max": str(clean_df["invoice_date"].max()),
        "unique_invoices": int(clean_df["invoice"].nunique()),
        "unique_products": int(clean_df["stockcode"].nunique()),
        "unique_customers_known": int(df_dedup.loc[clean_df.index, "customer_id"].dropna().nunique()),
        "unique_countries": int(clean_df["country"].nunique()),
    }

    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Data Reconciliation & Cleaning Report",
        "",
        "## Governance Rules",
        "- **Revenue formula:** `revenue = quantity * price` (using the dataset's `Price` column).",
        "- **Returns & cancellations:** Rows with `Invoice` starting with `C` or negative `Quantity` are separated into `data/processed/retail_returns.parquet` rather than silently mixed into positive sales forecasts.",
        "- **Missing `Customer ID`:** Retained in `retail_clean.parquet` (flagged via `missing_customer_id`) so aggregate revenue/product tables are not distorted; customer-level repeat/cohort views should filter to non-null `customer_id`.",
        "- **Cost & profit limitation:** `online_retail_II.csv` does not include COGS, stock-on-hand, or profit; profit is never calculated or claimed.",
        "",
        "## Row Reconciliation",
        f"- Raw rows: **{summary['raw_rows']:,}**",
        f"- Exact duplicates removed: **{summary['exact_duplicates_removed']:,}**",
        f"- Invalid/unparseable dates: **{summary['invalid_or_missing_date_rows']:,}**",
        f"- Returns/cancellations separated: **{summary['cancellation_or_return_rows']:,}** (gross value: `{summary['returns_gross_value']:,.2f}`)",
        f"- Non-positive `Quantity` (excl. returns): **{summary['non_positive_quantity_non_return_rows']:,}**",
        f"- Non-positive `Price` (excl. returns): **{summary['non_positive_price_non_return_rows']:,}**",
        f"- Final clean sales rows: **{summary['clean_sales_rows']:,}**",
        f"- Clean rows with missing `Customer ID`: **{summary['clean_sales_missing_customer_id']:,}**",
        f"- Clean sales total revenue: **{summary['clean_sales_total_revenue']:,.2f}**",
        f"- Date range: **{summary['date_min']}** to **{summary['date_max']}**",
        f"- Unique countries: **{summary['unique_countries']}** | Unique products (`StockCode`): **{summary['unique_products']:,}**",
    ]
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Online Retail II dataset.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.csv"))
    parser.add_argument("--clean-out", type=Path, default=Path("data/processed/retail_clean.parquet"))
    parser.add_argument("--returns-out", type=Path, default=Path("data/processed/retail_returns.parquet"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/data_reconciliation.md"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/data_reconciliation.json"))
    args = parser.parse_args()

    clean_online_retail(args.input, args.clean_out, args.returns_out, args.report_md, args.report_json)
    print(f"Wrote {args.clean_out}, {args.returns_out}, and {args.report_md}")


if __name__ == "__main__":
    main()