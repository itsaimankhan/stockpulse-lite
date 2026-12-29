from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import TypedDict

import faiss
import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

KB_DIR = Path("docs/rag_kb")
INDEX_DIR = Path("data/faiss_index")
CLEAN_PARQUET = Path("data/processed/retail_clean.parquet")
ML_METRICS_JSON = Path("reports/ml/ml_metrics.json")


def _load_chunks() -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for path in sorted(KB_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            clean = line.strip()
            if clean and not clean.startswith("#"):
                chunks.append({"source": path.name, "content": clean.lstrip("- ").strip()})
    return chunks


def build_index() -> None:
    chunks = _load_chunks()
    texts = [c["content"] for c in chunks]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf = vectorizer.fit_transform(texts)

    n_components = min(32, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=max(2, n_components), random_state=42)
    vectors = normalize(svd.fit_transform(tfidf)).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "kb.faiss"))
    with open(INDEX_DIR / "meta.pkl", "wb") as f:
        pickle.dump({"chunks": chunks, "vectorizer": vectorizer, "svd": svd}, f)
    print(f"Built FAISS index with {len(chunks)} chunks in {INDEX_DIR}")


class AssistantState(TypedDict):
    question: str
    route: str
    answer: str
    sources: list[str]


def _router(state: AssistantState) -> AssistantState:
    q = state["question"].lower()
    numeric_keywords = ("total", "revenue", "top product", "how many", "mae", "rmse", "r2", "orders", "count")
    state["route"] = "analytics" if any(k in q for k in numeric_keywords) else "rag"
    return state


def _analytics_node(state: AssistantState) -> AssistantState:
    q = state["question"].lower()
    if any(k in q for k in ("mae", "rmse", "r2", "model", "linear regression", "baseline")):
        metrics = json.loads(ML_METRICS_JSON.read_text(encoding="utf-8"))
        lr = metrics["linear_regression"]
        nb = metrics["naive_baseline_lag1"]
        state["answer"] = (
            f"Naive Baseline -> MAE: {nb['mae']:.2f}, RMSE: {nb['rmse']:.2f}, R2: {nb['r2']:.4f} | "
            f"Linear Regression -> MAE: {lr['mae']:.2f}, RMSE: {lr['rmse']:.2f}, R2: {lr['r2']:.4f}"
        )
        state["sources"] = [str(ML_METRICS_JSON)]
        return state

    df = pd.read_parquet(CLEAN_PARQUET)
    if "top product" in q:
        top = (
            df.groupby("description", as_index=False)["revenue"]
            .sum()
            .sort_values("revenue", ascending=False)
            .head(3)
        )
        lines = [f"{r.description}: {r.revenue:,.2f}" for r in top.itertuples(index=False)]
        state["answer"] = "Top 3 products by revenue: " + "; ".join(lines)
    else:
        state["answer"] = (
            f"Clean dataset totals -> Revenue: {df['revenue'].sum():,.2f}, "
            f"Unique orders: {df['invoice'].nunique():,}, "
            f"Rows: {len(df):,}."
        )
    state["sources"] = [str(CLEAN_PARQUET)]
    return state


def _rag_node(state: AssistantState) -> AssistantState:
    index = faiss.read_index(str(INDEX_DIR / "kb.faiss"))
    with open(INDEX_DIR / "meta.pkl", "rb") as f:
        meta = pickle.load(f)

    q_vec = meta["vectorizer"].transform([state["question"]])
    q_emb = normalize(meta["svd"].transform(q_vec)).astype("float32")
    scores, idxs = index.search(q_emb, 2)

    hits = []
    sources = []
    for score, idx in zip(scores[0], idxs[0]):
        if score >= 0.15:
            chunk = meta["chunks"][int(idx)]
            hits.append(f"[{chunk['source']}] {chunk['content']}")
            sources.append(chunk["source"])

    if not hits:
        state["answer"] = "I could not find grounded evidence for that question in the knowledge base."
        state["sources"] = []
    else:
        state["answer"] = " | ".join(hits)
        state["sources"] = sorted(set(sources))
    return state


def ask(question: str) -> dict[str, object]:
    graph = StateGraph(AssistantState)
    graph.add_node("router", _router)
    graph.add_node("analytics", _analytics_node)
    graph.add_node("rag", _rag_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", lambda s: s["route"], {"analytics": "analytics", "rag": "rag"})
    graph.add_edge("analytics", END)
    graph.add_edge("rag", END)
    app = graph.compile()
    return app.invoke({"question": question, "route": "", "answer": "", "sources": []})


if __name__ == "__main__":
    build_index()
    print("\nTest 1 (RAG):", ask("How is AOV defined and is profit included?"))
    print("Test 2 (Analytics):", ask("What are the total revenue and orders?"))
    print("Test 3 (ML):", ask("What are the Linear Regression MAE and RMSE?"))