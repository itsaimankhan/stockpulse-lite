# StockPulse Lite — Retail Sales & Forecast Intelligence

End-to-end Data Science web application built on the **Online Retail II** Kaggle dataset. Combines data cleaning, exploratory data analysis, chronological ML forecasting, a grounded LangGraph + FAISS RAG assistant, a FastAPI backend, and an interactive React + Recharts dashboard.

## Features
- **Overview KPIs:** Revenue, unique orders, units sold, Average Order Value (AOV), and active known customers.
- **Interactive Filters:** Filter by country, month range, and SKU/description search — all computed live from FastAPI.
- **Visualizations (Recharts):** Monthly revenue trend line chart and top countries bar chart.
- **Product Intelligence:** Top products table, slow-mover watchlist (repeat orders), and CSV summary export.
- **Repeat Customer Cohort Summary:** Tracks known customer IDs and repeat purchase rate (`72.39%` overall).
- **ML Forecasting Evaluation:** Chronological Linear Regression vs. naive lag-1 baseline on `2011-09` to `2011-11`.
  - Naive MAE: `177.42`
  - Linear Regression MAE: `232.69` | RMSE: `1541.70` | R²: `0.1155`
  - *Note:* The simple naive baseline outperforms Linear Regression on MAE; reported honestly without overfitting.
- **Grounded Assistant (LangGraph + FAISS):** Retrieves from `data_dictionary.md` and `kpi_definitions.md` with source citations.
- **Data Limitation:** Cost, COGS, stock-on-hand, and profit fields are not present in Online Retail II; profit is never calculated or reported.

## Tech Stack
- **Data & EDA:** Python, Pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebooks
- **Machine Learning:** Scikit-learn (chronological split, Linear Regression vs. naive baseline)
- **RAG Assistant:** LangChain, LangGraph, FAISS
- **Backend:** FastAPI, Uvicorn
- **Frontend:** React, TypeScript, Vite, Recharts
- **Version Control & Deployment:** Git/GitHub, Docker, Render

## Local Setup

### 1. Backend (FastAPI)
```bash
pip install -r requirements.txt
uvicorn backend.app:app --reload --port 8000