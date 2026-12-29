# Online Retail II — Data Dictionary & Caveats
- **Missing Customer ID:** A portion of valid sales rows have null `customer_id`; customer repeat-purchase metrics filter strictly to non-null IDs.
- **Service / Adjustment Codes:** Entries such as `Manual`, `POST`, or `DOT` represent adjustments or postage rather than physical stock.
- **Missing Financial Fields:** Cost of goods sold (COGS), stock-on-hand, and profit are absent from the dataset; profit is never reported.