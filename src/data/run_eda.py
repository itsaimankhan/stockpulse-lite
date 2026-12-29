from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

clean_df = pd.read_parquet("data/processed/retail_clean.parquet")
returns_df = pd.read_parquet("data/processed/retail_returns.parquet")

clean_df["invoice_date"] = pd.to_datetime(clean_df["invoice_date"])
clean_df["month"] = clean_df["invoice_date"].dt.to_period("M").astype(str)

print("Clean sales rows:", len(clean_df))
print("Returns rows:", len(returns_df))
print("Total revenue:", round(float(clean_df["revenue"].sum()), 2))
print("Unique invoices:", clean_df["invoice"].nunique())
print("Unique products:", clean_df["stockcode"].nunique())
print("Unique countries:", clean_df["country"].nunique())

# 1. Monthly Revenue & Order Volume
monthly = (
    clean_df.groupby("month", as_index=False)
    .agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"))
    .sort_values("month")
)
fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.bar(monthly["month"], monthly["revenue"], alpha=0.8, label="Revenue")
ax1.set_ylabel("Revenue")
ax1.tick_params(axis="x", rotation=45)
ax2 = ax1.twinx()
ax2.plot(monthly["month"], monthly["orders"], marker="o", linewidth=2, label="Unique Orders")
ax2.set_ylabel("Orders")
plt.title("Monthly Revenue and Order Volume (Clean Sales)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "01_monthly_revenue_orders.png", dpi=150)
plt.close()

# 2. Top 10 Countries by Revenue
country_rev = (
    clean_df.groupby("country", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=country_rev.head(10), x="revenue", y="country", ax=ax)
ax.set_title("Top 10 Countries by Revenue")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "02_top_countries_revenue.png", dpi=150)
plt.close()

# 3. Top 15 Products by Revenue
prod_rev = (
    clean_df.groupby(["stockcode", "description"], as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=prod_rev.head(15), x="revenue", y="description", ax=ax)
ax.set_title("Top 15 Products by Revenue")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "03_top_products_revenue.png", dpi=150)
plt.close()

# 4. Product Revenue Pareto Curve
prod_sorted = prod_rev["revenue"].sort_values(ascending=False).to_numpy()
cum_share = np.cumsum(prod_sorted) / np.sum(prod_sorted)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(np.linspace(0, 100, len(cum_share)), cum_share * 100)
ax.axhline(80, linestyle="--", linewidth=1)
ax.set_xlabel("Percentage of Products (%)")
ax.set_ylabel("Cumulative Revenue Share (%)")
ax.set_title("Product Revenue Concentration (Pareto Curve)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "04_product_pareto.png", dpi=150)
plt.close()

# 5. Top 10 Non-UK Countries by Revenue
non_uk = (
    clean_df[clean_df["country"] != "United Kingdom"]
    .groupby("country", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=non_uk.head(10), x="revenue", y="country", ax=ax)
ax.set_title("Top 10 Non-UK Countries by Revenue")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "05_top_non_uk_countries.png", dpi=150)
plt.close()

# 6. Top 15 Physical Merchandise Products (excluding service/adjustment codes)
service_codes = {"MANUAL", "POST", "DOT", "M", "BANK CHARGES", "CRUK", "D", "S", "AMAZONFEE"}
merch_df = clean_df[~clean_df["stockcode"].astype(str).str.upper().isin(service_codes)]
merch_rev = (
    merch_df.groupby(["stockcode", "description"], as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=merch_rev.head(15), x="revenue", y="description", ax=ax)
ax.set_title("Top 15 Merchandise Products by Revenue (Excl. Service Codes)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "06_top_merchandise_products.png", dpi=150)
plt.close()

# 7. Slow-Moving / Bottom Revenue Watchlist (among products with >= 5 orders)
prod_stats = (
    merch_df.groupby(["stockcode", "description"], as_index=False)
    .agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"), units=("quantity", "sum"))
)
slow_movers = prod_stats[prod_stats["orders"] >= 5].sort_values("revenue", ascending=True).head(15)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=slow_movers, x="revenue", y="description", ax=ax)
ax.set_title("Slow-Moving Watchlist: Lowest Revenue (>= 5 Orders)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "07_slow_moving_watchlist.png", dpi=150)
plt.close()

# 8. Monthly Average Order Value (AOV)
monthly_aov = monthly.copy()
monthly_aov["aov"] = monthly_aov["revenue"] / monthly_aov["orders"]
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(monthly_aov["month"], monthly_aov["aov"], marker="o", linewidth=2)
ax.set_title("Monthly Average Order Value (AOV)")
ax.set_ylabel("Revenue per Order")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "08_monthly_aov.png", dpi=150)
plt.close()

# 9. Order Value Distribution (Log Scale to Reveal Outliers)
order_totals = clean_df.groupby("invoice")["revenue"].sum()
pos_orders = order_totals[order_totals > 0]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist(np.log10(pos_orders), bins=50)
ax.set_xlabel("log10(Order Revenue)")
ax.set_ylabel("Number of Orders")
ax.set_title("Order Value Distribution (Log10 Scale)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "09_order_value_log_hist.png", dpi=150)
plt.close()

# 10. Monthly Returns vs. Sales Value & Repeat Customer Orders
returns_df["invoice_date"] = pd.to_datetime(returns_df["invoice_date"])
returns_df["month"] = returns_df["invoice_date"].dt.to_period("M").astype(str)
ret_monthly = (
    returns_df.groupby("month", as_index=False)["gross_return_value"]
    .sum()
)
ret_monthly["abs_return_value"] = ret_monthly["gross_return_value"].abs()
ret_merged = monthly[["month", "revenue"]].merge(ret_monthly[["month", "abs_return_value"]], on="month", how="left").fillna(0)

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(ret_merged["month"], ret_merged["revenue"], marker="o", label="Clean Sales Revenue")
ax.plot(ret_merged["month"], ret_merged["abs_return_value"], marker="s", label="Returns / Cancellations (Abs Value)")
ax.set_title("Monthly Clean Sales vs. Returns/Cancellations Magnitude")
ax.tick_params(axis="x", rotation=45)
ax.legend()
plt.tight_layout()
plt.savefig(REPORTS_DIR / "10_monthly_sales_vs_returns.png", dpi=150)
plt.close()

# Chart 11: Repeat vs One-Time Customers (Non-null Customer IDs only)
known_cust = clean_df.dropna(subset=["customer_id"])
cust_orders = known_cust.groupby("customer_id")["invoice"].nunique()
cust_segments = pd.Series(np.where(cust_orders == 1, "One-Time Buyer", "Repeat Buyer")).value_counts()
fig, ax = plt.subplots(figsize=(6.5, 4.5))
sns.barplot(x=cust_segments.index, y=cust_segments.values, ax=ax)
ax.set_title("Customer Order Frequency (Known Customer IDs Only)")
ax.set_ylabel("Customers")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "11_repeat_customers.png", dpi=150)
plt.close()

# Write plain-language EDA summary report
top_prod_share = (prod_sorted[: max(1, int(0.2 * len(prod_sorted)))].sum() / np.sum(prod_sorted)) * 100
missing_cust_pct = (clean_df["customer_id"].isna().mean()) * 100
summary_lines = [
    "# StockPulse Lite — EDA Summary",
    "",
    "- **Seasonality:** Revenue and order volume peak strongly in Q4 (especially November), requiring chronological train/test splits rather than random shuffling.",
    "- **Geographic skew:** United Kingdom dominates total revenue; non-UK comparisons (`05_top_non_uk_countries.png`) are necessary to inspect international demand.",
    f"- **Product concentration:** Top 20% of products account for roughly **{top_prod_share:.1f}%** of clean sales revenue; service/adjustment rows (`Manual`, postage) appear in raw top lists and are separated in `06_top_merchandise_products.png`.",
    "- **Returns & anomalies:** Returns/cancellations are isolated in `retail_returns.parquet` and plotted separately so ML targets are not distorted.",
    f"- **Customer ID coverage:** **{missing_cust_pct:.1f}%** of clean sales rows lack a `Customer ID`; customer repeat-purchase charts filter strictly to known IDs.",
    "- **Scope caveat:** Cost of goods sold (COGS), stock-on-hand, and profit are absent from `online_retail_II.csv`; profit is not reported.",
]
(REPORTS_DIR / "eda_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
print("Saved EDA charts 01-11 and reports/eda_summary.md")
