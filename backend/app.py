from __future__ import annotations

import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.assistant_graph import ask, build_index, INDEX_DIR  # noqa: E402

CLEAN_PARQUET = Path(os.getenv("CLEAN_DATA_PATH") or (ROOT / "data/processed/retail_clean.parquet"))
RETURNS_PARQUET = ROOT / "data/processed/retail_returns.parquet"
ML_METRICS_JSON = ROOT / "reports/ml/ml_metrics.json"
EDA_SUMMARY_MD = ROOT / "reports/eda_summary.md"

raw_origins = (
    os.getenv("CORS_ORIGINS")
    or os.getenv("ALLOWED_ORIGINS")
    or "http://localhost:5173"
)
allow_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
allow_all_origins = allow_origins == ["*"]

app = FastAPI(title="StockPulse Lite API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

_DF_CACHE: Optional[pd.DataFrame] = None


def get_clean_df() -> pd.DataFrame:
    global _DF_CACHE
    if _DF_CACHE is None:
        df = pd.read_parquet(CLEAN_PARQUET)
        df["invoice_date"] = pd.to_datetime(df["invoice_date"])
        df["year_month"] = df["invoice_date"].dt.to_period("M").astype(str)
        df["country"] = df["country"].astype(str)
        df["stockcode"] = df["stockcode"].astype(str)
        df["description"] = df["description"].fillna("Unknown").astype(str)
        _DF_CACHE = df
    return _DF_CACHE


def filter_df(
    country: Optional[str] = None,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    search: Optional[str] = None,
) -> pd.DataFrame:
    df = get_clean_df()
    mask = pd.Series(True, index=df.index)
    if country and country != "ALL":
        mask &= df["country"] == country
    if start_month:
        mask &= df["year_month"] >= start_month
    if end_month:
        mask &= df["year_month"] <= end_month
    if search:
        s = search.strip().lower()
        mask &= (
            df["stockcode"].str.lower().str.contains(s, na=False)
            | df["description"].str.lower().str.contains(s, na=False)
            | df["invoice"].astype(str).str.lower().str.contains(s, na=False)
        )
    return df[mask]


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "clean_parquet_exists": CLEAN_PARQUET.exists(),
        "faiss_index_exists": (INDEX_DIR / "kb.faiss").exists(),
        "notes": ["Cost/COGS/profit fields are not present in Online Retail II."],
    }


@app.get("/meta/filters")
def meta_filters() -> dict[str, object]:
    df = get_clean_df()
    countries = sorted(df["country"].unique().tolist())
    months = sorted(df["year_month"].unique().tolist())
    return {"countries": countries, "months": months}


@app.get("/kpis")
def kpis(
    country: Optional[str] = None,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
) -> dict[str, object]:
    sub = filter_df(country=country, start_month=start_month, end_month=end_month)
    revenue = float(sub["revenue"].sum())
    orders = int(sub["invoice"].nunique())
    units = float(sub["quantity"].sum())
    aov = float(revenue / orders) if orders else 0.0
    active_customers = int(sub["customer_id"].dropna().nunique()) if "customer_id" in sub.columns else 0
    return {
        "revenue": round(revenue, 2),
        "orders": orders,
        "units": round(units, 2),
        "aov": round(aov, 2),
        "active_customers_known_ids_only": active_customers,
        "rows": int(len(sub)),
    }


@app.get("/timeseries")
def timeseries(
    country: Optional[str] = None,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
) -> list[dict[str, object]]:
    sub = filter_df(country=country, start_month=start_month, end_month=end_month)
    grouped = (
        sub.groupby("year_month", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"), units=("quantity", "sum"))
        .sort_values("year_month")
    )
    return [
        {
            "year_month": r.year_month,
            "revenue": round(float(r.revenue), 2),
            "orders": int(r.orders),
            "units": round(float(r.units), 2),
        }
        for r in grouped.itertuples(index=False)
    ]


@app.get("/products")
def products(
    country: Optional[str] = None,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(default=25, ge=1, le=200),
) -> dict[str, object]:
    sub = filter_df(country=country, start_month=start_month, end_month=end_month, search=search)
    grouped = (
        sub.groupby(["stockcode", "description"], as_index=False)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("invoice", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    top = grouped.head(limit)
    slow_watchlist = grouped[grouped["orders"] >= 2].tail(min(15, len(grouped)))
    return {
        "top_products": [
            {
                "stockcode": r.stockcode,
                "description": r.description,
                "revenue": round(float(r.revenue), 2),
                "units": round(float(r.units), 2),
                "orders": int(r.orders),
            }
            for r in top.itertuples(index=False)
        ],
        "slow_watchlist": [
            {
                "stockcode": r.stockcode,
                "description": r.description,
                "revenue": round(float(r.revenue), 2),
                "units": round(float(r.units), 2),
                "orders": int(r.orders),
            }
            for r in slow_watchlist.itertuples(index=False)
        ],
    }


@app.get("/countries")
def countries(
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    limit: int = Query(default=15, ge=1, le=100),
) -> list[dict[str, object]]:
    sub = filter_df(start_month=start_month, end_month=end_month)
    grouped = (
        sub.groupby("country", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"))
        .sort_values("revenue", ascending=False)
        .head(limit)
    )
    return [
        {"country": r.country, "revenue": round(float(r.revenue), 2), "orders": int(r.orders)}
        for r in grouped.itertuples(index=False)
    ]


@app.get("/customers/repeat-summary")
def repeat_summary(
    country: Optional[str] = None,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
) -> dict[str, object]:
    sub = filter_df(country=country, start_month=start_month, end_month=end_month)
    known = sub[sub["customer_id"].notna()]
    if known.empty:
        return {"known_customers": 0, "repeat_customers": 0, "repeat_rate": 0.0, "note": "No non-null customer IDs."}
    orders_per_cust = known.groupby("customer_id")["invoice"].nunique()
    repeat_cnt = int((orders_per_cust >= 2).sum())
    total_cnt = int(len(orders_per_cust))
    return {
        "known_customers": total_cnt,
        "repeat_customers": repeat_cnt,
        "repeat_rate": round(repeat_cnt / total_cnt, 4) if total_cnt else 0.0,
        "note": "Computed strictly on non-null customer_id rows.",
    }


@app.get("/predict/summary")
def predict_summary() -> dict[str, object]:
    if not ML_METRICS_JSON.exists():
        raise HTTPException(status_code=404, detail="ml_metrics.json not found")
    return json.loads(ML_METRICS_JSON.read_text(encoding="utf-8"))


class RagRequest(BaseModel):
    question: str


@app.post("/rag/ask")
def rag_ask(req: RagRequest) -> dict[str, object]:
    if not (INDEX_DIR / "kb.faiss").exists():
        build_index()
    return ask(req.question)


@app.get("/export/summary.csv")
def export_summary_csv(
    country: Optional[str] = None,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
) -> StreamingResponse:
    sub = filter_df(country=country, start_month=start_month, end_month=end_month)
    grouped = (
        sub.groupby(["stockcode", "description"], as_index=False)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("invoice", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["stockcode", "description", "revenue", "units", "orders"])
    for r in grouped.itertuples(index=False):
        writer.writerow([r.stockcode, r.description, round(float(r.revenue), 2), round(float(r.units), 2), int(r.orders)])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=stockpulse_summary.csv"},
    )