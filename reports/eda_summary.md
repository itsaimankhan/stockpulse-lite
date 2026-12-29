# StockPulse Lite — EDA Summary

- **Seasonality:** Revenue and order volume peak strongly in Q4 (especially November), requiring chronological train/test splits rather than random shuffling.
- **Geographic skew:** United Kingdom dominates total revenue; non-UK comparisons (`05_top_non_uk_countries.png`) are necessary to inspect international demand.
- **Product concentration:** Top 20% of products account for roughly **79.4%** of clean sales revenue; service/adjustment rows (`Manual`, postage) appear in raw top lists and are separated in `06_top_merchandise_products.png`.
- **Returns & anomalies:** Returns/cancellations are isolated in `retail_returns.parquet` and plotted separately so ML targets are not distorted.
- **Customer ID coverage:** **22.7%** of clean sales rows lack a `Customer ID`; customer repeat-purchase charts filter strictly to known IDs.
- **Scope caveat:** Cost of goods sold (COGS), stock-on-hand, and profit are absent from `online_retail_II.csv`; profit is not reported.
