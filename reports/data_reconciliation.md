# Data Reconciliation & Cleaning Report

## Governance Rules
- **Revenue formula:** `revenue = quantity * price` (using the dataset's `Price` column).
- **Returns & cancellations:** Rows with `Invoice` starting with `C` or negative `Quantity` are separated into `data/processed/retail_returns.parquet` rather than silently mixed into positive sales forecasts.
- **Missing `Customer ID`:** Retained in `retail_clean.parquet` (flagged via `missing_customer_id`) so aggregate revenue/product tables are not distorted; customer-level repeat/cohort views should filter to non-null `customer_id`.
- **Cost & profit limitation:** `online_retail_II.csv` does not include COGS, stock-on-hand, or profit; profit is never calculated or claimed.

## Row Reconciliation
- Raw rows: **1,067,371**
- Exact duplicates removed: **34,335**
- Invalid/unparseable dates: **0**
- Returns/cancellations separated: **22,497** (gross value: `-1,462,050.61`)
- Non-positive `Quantity` (excl. returns): **0**
- Non-positive `Price` (excl. returns): **2,626**
- Final clean sales rows: **1,007,913**
- Clean rows with missing `Customer ID`: **228,488**
- Clean sales total revenue: **20,476,260.45**
- Date range: **2009-12-01 07:45:00** to **2011-12-09 12:50:00**
- Unique countries: **43** | Unique products (`StockCode`): **4,916**
