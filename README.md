# 📊 Multi-Asset Risk Intelligence Dashboard

A production-grade financial risk dashboard built with Streamlit + GPT-4o, covering equities, fixed income, crypto, commodities, and macro.

---

## Features

| Section | What it does |
|---|---|
| **Portfolio** | Aggregate performance vs SPY, allocation pie, rolling Sharpe, GPT portfolio report |
| **Equities** | S&P/ETF performance, drawdown, correlation heatmap, GPT equity risk report |
| **Fixed Income** | Bond ETF risk, yield curve proxy, macro rates strip, GPT credit report |
| **Crypto** | Log-scale performance, rolling vol, SPY correlation, GPT crypto report |
| **Commodities** | Commodity ETF risk metrics, inflation hedge analysis |
| **Macro** | VIX regime bands, yield curve inversion, DXY, cross-asset correlation |

Every section includes:
- 📈 Interactive Plotly charts
- 📊 Risk metrics table (Sharpe, Sortino, Max Drawdown, Calmar, Ann. Return/Vol)
- 🤖 One-click GPT-4o narrative risk report
- 💬 Persistent chat interface with a domain-specialist GPT persona

---

## Quick Start

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Set up your OpenAI key
mkdir .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit secrets.toml and add your key

# 3. Run
streamlit run app.py
```

---

## Portfolio CSV Format

Upload a CSV with these columns:

```csv
ticker,weight,asset_class
SPY,0.30,Equity
AGG,0.20,Fixed Income
BTC-USD,0.08,Crypto
GLD,0.10,Commodity
```

- `weight` can be 0–1 or 0–100 (auto-normalised)
- `asset_class` is optional but enables per-section filtering
- See `sample_portfolio.csv` for a full example

---

## Roadmap: RAG Integration

The sidebar already accepts PDF uploads. The next phase will:

1. Chunk PDFs with `utils/pdf_parser.py::chunk_text()`
2. Embed chunks with `text-embedding-3-small`
3. Store in **ChromaDB** (local) or **Pinecone** (cloud)
4. At GPT query time, retrieve top-k relevant chunks and inject into system prompt

```
pip install chromadb langchain-openai
```

This enables GPT to cite specific passages from your uploaded 10-Ks, Fed minutes, or prospectuses when generating risk reports.

---

## Architecture

```
app.py                          # Streamlit entry point, sidebar, tab routing
utils/
  gpt_client.py                 # OpenAI wrapper (generate_report + stream_chat)
  risk_metrics.py               # Sharpe, Sortino, drawdown, Calmar calculations
  data_fetcher.py               # yfinance price fetching, portfolio weighting
  pdf_parser.py                 # PDF text extraction + chunking (RAG-ready)
  chat_component.py             # Reusable persistent chat widget
sections/
  portfolio.py                  # Aggregate portfolio view
  equities.py                   # Equity risk tab
  fixed_income.py               # Bond/rates tab
  crypto.py                     # Crypto tab
  commodities.py                # Commodities tab
  macro.py                      # Macro environment tab
```