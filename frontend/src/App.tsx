import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

type Kpis = {
  revenue: number;
  orders: number;
  units: number;
  aov: number;
  active_customers_known_ids_only: number;
  rows: number;
};

type TsRow = { year_month: string; revenue: number; orders: number; units: number };
type ProdRow = { stockcode: string; description: string; revenue: number; units: number; orders: number };
type CountryRow = { country: string; revenue: number; orders: number };
type RepeatSummary = { known_customers: number; repeat_customers: number; repeat_rate: number; note: string };
type PredictSummary = {
  test_periods: string[];
  naive_baseline_lag1: { mae: number; rmse: number; r2: number };
  linear_regression: { mae: number; rmse: number; r2: number };
  limitations: string[];
};
type RagResponse = { question: string; route: string; answer: string; sources: string[] };

export function App() {
  const [countriesList, setCountriesList] = useState<string[]>([]);
  const [monthsList, setMonthsList] = useState<string[]>([]);
  const [country, setCountry] = useState("ALL");
  const [startMonth, setStartMonth] = useState("");
  const [endMonth, setEndMonth] = useState("");
  const [search, setSearch] = useState("");

  const [kpis, setKpis] = useState<Kpis | null>(null);
  const [timeseries, setTimeseries] = useState<TsRow[]>([]);
  const [topProducts, setTopProducts] = useState<ProdRow[]>([]);
  const [watchlist, setWatchlist] = useState<ProdRow[]>([]);
  const [countryRows, setCountryRows] = useState<CountryRow[]>([]);
  const [repeatInfo, setRepeatInfo] = useState<RepeatSummary | null>(null);
  const [predictInfo, setPredictInfo] = useState<PredictSummary | null>(null);

  const [question, setQuestion] = useState("How is AOV defined and is profit included?");
  const [ragResult, setRagResult] = useState<RagResponse | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API}/meta/filters`)
      .then((r) => r.json())
      .then((d) => {
        setCountriesList(d.countries ?? []);
        const ms: string[] = d.months ?? [];
        setMonthsList(ms);
        if (ms.length) {
          setStartMonth(ms[0]);
          setEndMonth(ms[ms.length - 1]);
        }
      })
      .catch(() => setError(`Could not reach FastAPI at ${API}`));

    fetch(`${API}/predict/summary`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setPredictInfo(d))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const q = new URLSearchParams();
    if (country !== "ALL") q.set("country", country);
    if (startMonth) q.set("start_month", startMonth);
    if (endMonth) q.set("end_month", endMonth);

    const prodQ = new URLSearchParams(q);
    if (search.trim()) prodQ.set("search", search.trim());
    prodQ.set("limit", "10");

    setError("");
    Promise.all([
      fetch(`${API}/kpis?${q}`).then((r) => r.json()),
      fetch(`${API}/timeseries?${q}`).then((r) => r.json()),
      fetch(`${API}/products?${prodQ}`).then((r) => r.json()),
      fetch(`${API}/countries?${new URLSearchParams({ start_month: startMonth, end_month: endMonth, limit: "8" })}`).then(
        (r) => r.json()
      ),
      fetch(`${API}/customers/repeat-summary?${q}`).then((r) => r.json()),
    ])
      .then(([k, ts, pr, co, rep]) => {
        setKpis(k);
        setTimeseries(ts);
        setTopProducts(pr.top_products ?? []);
        setWatchlist(pr.slow_watchlist ?? []);
        setCountryRows(co);
        setRepeatInfo(rep);
      })
      .catch(() => setError("Error loading dashboard data from backend."));
  }, [country, startMonth, endMonth, search]);

  async function askAssistant(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    const res = await fetch(`${API}/rag/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    setRagResult(await res.json());
  }

  const exportUrl = (() => {
    const q = new URLSearchParams();
    if (country !== "ALL") q.set("country", country);
    if (startMonth) q.set("start_month", startMonth);
    if (endMonth) q.set("end_month", endMonth);
    return `${API}/export/summary.csv?${q}`;
  })();

  return (
    <div style={{ maxWidth: 1200, margin: "0 auto", padding: 24, fontFamily: "system-ui, sans-serif" }}>
      <h1>StockPulse Lite — Retail & Forecast Dashboard</h1>
      <p style={{ color: "#555" }}>
        Note: Cost, COGS, and profit fields are not present in Online Retail II; all figures reflect revenue, orders, and units.
      </p>
      {error && <p style={{ color: "crimson" }}>{error}</p>}

      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 20 }}>
        <select value={country} onChange={(e) => setCountry(e.target.value)}>
          <option value="ALL">All Countries</option>
          {countriesList.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select value={startMonth} onChange={(e) => setStartMonth(e.target.value)}>
          {monthsList.map((m) => (
            <option key={m} value={m}>
              From {m}
            </option>
          ))}
        </select>
        <select value={endMonth} onChange={(e) => setEndMonth(e.target.value)}>
          {monthsList.map((m) => (
            <option key={m} value={m}>
              To {m}
            </option>
          ))}
        </select>
        <input
          placeholder="Search SKU or description..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <a href={exportUrl} download>
          Download CSV Summary
        </a>
      </div>

      {kpis && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 24 }}>
          <div><strong>Revenue</strong><div>{kpis.revenue.toLocaleString()}</div></div>
          <div><strong>Orders</strong><div>{kpis.orders.toLocaleString()}</div></div>
          <div><strong>Units</strong><div>{kpis.units.toLocaleString()}</div></div>
          <div><strong>AOV</strong><div>{kpis.aov.toLocaleString()}</div></div>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 24 }}>
        <div style={{ height: 280 }}>
          <h3>Monthly Revenue Trend</h3>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={timeseries}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="year_month" />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="revenue" stroke="#2563eb" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div style={{ height: 280 }}>
          <h3>Top Countries by Revenue</h3>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={countryRows}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="country" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="revenue" fill="#0f766e" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 24, alignItems: "start" }}>
        <div>
          <h3>Top Products</h3>
          <div style={{ maxHeight: 360, overflowY: "auto", border: "1px solid #e2e8f0", borderRadius: 8 }}>
            <table border={1} cellPadding={6} width="100%">
              <thead><tr><th>SKU</th><th>Description</th><th>Revenue</th><th>Orders</th></tr></thead>
              <tbody>
                {topProducts.map((p) => (
                  <tr key={p.stockcode}>
                    <td>{p.stockcode}</td>
                    <td>{p.description}</td>
                    <td>{p.revenue.toLocaleString()}</td>
                    <td>{p.orders}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div>
          <h3>Slow-Mover Watchlist (Repeat Orders)</h3>
          <div style={{ maxHeight: 360, overflowY: "auto", border: "1px solid #e2e8f0", borderRadius: 8 }}>
            <table border={1} cellPadding={6} width="100%">
              <thead><tr><th>SKU</th><th>Description</th><th>Revenue</th><th>Orders</th></tr></thead>
              <tbody>
                {watchlist.map((p) => (
                  <tr key={p.stockcode}>
                    <td>{p.stockcode}</td>
                    <td>{p.description}</td>
                    <td>{p.revenue.toLocaleString()}</td>
                    <td>{p.orders}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 24 }}>
        <div>
          <h3>Repeat Customer Summary (Known IDs)</h3>
          {repeatInfo && (
            <p>
              Known: {repeatInfo.known_customers} | Repeat: {repeatInfo.repeat_customers} | Rate:{" "}
              {(repeatInfo.repeat_rate * 100).toFixed(2)}%
            </p>
          )}
        </div>

        <div>
          <h3>Phase 3 Forecast Evaluation ({predictInfo?.test_periods?.join(", ")})</h3>
          {predictInfo && (
            <p>
              Naive MAE: {predictInfo.naive_baseline_lag1.mae.toFixed(2)} | LR MAE:{" "}
              {predictInfo.linear_regression.mae.toFixed(2)} | LR RMSE:{" "}
              {predictInfo.linear_regression.rmse.toFixed(2)} | LR R²:{" "}
              {predictInfo.linear_regression.r2.toFixed(4)}
            </p>
          )}
        </div>
      </div>

      <div>
        <h3>Grounded Assistant (LangGraph + FAISS)</h3>
        <form onSubmit={askAssistant} style={{ display: "flex", gap: 8, marginBottom: 10 }}>
          <input
            style={{ flex: 1 }}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask about KPIs, totals, or model metrics..."
          />
          <button type="submit">Ask</button>
        </form>
        {ragResult && (
          <div>
            <div><strong>Route:</strong> {ragResult.route}</div>
            <div><strong>Answer:</strong> {ragResult.answer.replace(/\*\*/g, "")}</div>
            <div><strong>Sources:</strong> {ragResult.sources.join(", ")}</div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;