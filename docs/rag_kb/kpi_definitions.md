# StockPulse Lite — KPI Definitions
- **Revenue:** `quantity * price` on cleaned sales rows (`retail_clean.parquet`).
- **Orders (Invoices):** Count of unique non-cancelled invoices (`invoice`).
- **Average Order Value (AOV):** Total revenue divided by unique orders.
- **Returns / Cancellations:** Tracked separately in `retail_returns.parquet` (`C`-prefixed invoices or negative quantities) so sales totals are not distorted.