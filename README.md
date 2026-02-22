# Risk Intelligence Dashboard

A multi-asset risk management platform built with Streamlit and GPT-4o. Designed for institutional-grade portfolio analysis across equities, fixed income, digital assets, commodities, and macro.

---

## Overview

This dashboard combines real-time market data, quantitative risk analytics, and AI-generated analysis into a single interface. It is built to reflect the workflows used by risk management teams at hedge funds and investment banks — stress testing, factor decomposition, tail risk measurement, and document-grounded research.

---

## Modules

| Tab | Description |
|---|---|
| Portfolio | Weighted portfolio vs SPY benchmark, allocation breakdown, rolling Sharpe, AI portfolio report |
| Equities | Normalised performance, drawdown, return correlation matrix, AI equity risk report |
| Fixed Income | Bond ETF analytics, yield curve proxy (TLT/SHY), live macro strip (10Y, 2Y, VIX, DXY) |
| Digital Assets | Log-scale performance, rolling 30-day volatility, SPY correlation, AI crypto report |
| Commodities | Commodity ETF risk metrics, inflation hedge analysis |
| Macro | VIX regime bands, yield curve inversion monitor, DXY, cross-asset correlation heatmap |
| Stress Testing | Historical scenario replay across 7 crisis periods with portfolio P&L simulation and attribution |
| Risk Analytics | VaR/CVaR, Fama-French factor decomposition, volatility regime detection (HMM), tail risk diagnostics |
| Research | RAG-powered document Q&A — upload 10-Ks, earnings transcripts, Fed minutes and query them directly |

Every module includes interactive Plotly charts, a risk metrics table, a one-click AI-generated report, an export button, and a persistent analyst chat interface.

---

## Risk Analytics Detail

The Risk Analytics tab implements methods from academic and industry literature:

**Tail Risk**
- Parametric VaR (RiskMetrics, 1996)
- Historical Simulation VaR (Barone-Adesi et al., 1999)
- Cornish-Fisher Adjusted VaR — corrects for skewness and excess kurtosis (Favre & Galeano, 2002)
- CVaR / Expected Shortfall at 95% and 99% — Basel III FRTB standard (Artzner et al., 1999)

**Factor Decomposition**
- Fama-French 4-Factor OLS regression: MKT, SMB, HML, MOM (Fama & French 1993, Carhart 1997)
- Jensen's alpha with t-statistics and p-values
- Rolling 60-day CAPM beta

**Regime Detection**
- Two-state Gaussian Hidden Markov Model via Expectation-Maximisation / Baum-Welch (Hamilton, 1989)
- Stress regime probability time series
- Regime-conditional return and volatility statistics

**Correlation Analysis**
- Conditional correlation: up-market vs down-market asymmetry (Ang & Chen, 2002)
- Full return distribution diagnostics with Jarque-Bera normality test

**Performance Ratios**
- Sharpe, Sortino, Omega (Keating & Shadwick, 2002), Ulcer Index (Martin & McCann, 1987), Calmar, Serenity

---

## Stress Testing Scenarios

| Scenario | Window |
|---|---|
| Global Financial Crisis | Oct 2007 — Mar 2009 |
| COVID Crash | Feb 2020 — Mar 2020 |
| Fed Rate Shock | Jan 2022 — Dec 2022 |
| Dot-Com Bust | Mar 2000 — Oct 2002 |
| European Sovereign Debt Crisis | Jul 2011 — Oct 2011 |
| China / EM Selloff | Aug 2015 |
| Crypto Winter | Nov 2021 — Nov 2022 |

Each scenario shows benchmark asset performance, cross-asset correlation breakdown during the crisis window, portfolio P&L simulation, and weighted return attribution by position.

---

## RAG — Document Research

The Research tab implements Retrieval-Augmented Generation (Lewis et al., 2020) over uploaded financial documents.

**Pipeline:**
1. Upload PDFs (10-Ks, prospectuses, earnings transcripts, Fed minutes, research reports)
2. Text is extracted, cleaned, and split into overlapping 400-word chunks
3. Each chunk is embedded via `text-embedding-3-small` and stored in a ChromaDB in-memory vector store
4. At query time the query is embedded, top-k chunks are retrieved by cosine similarity, and injected into the GPT context window
5. GPT responds with inline source citations including filename and estimated page number

Six pre-built synthesis report types are available: comprehensive risk assessment, key risk factors, macro outlook, credit and liquidity review, management guidance, and regulatory risk scan.

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/NathanKaul0/risk-dashboard.git
cd risk-dashboard

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate        # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API key
mkdir .streamlit
# Create .streamlit/secrets.toml with the following content:
# OPENAI_API_KEY = "sk-proj-..."

# 5. Run
.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Portfolio CSV Format

```csv
ticker,weight,asset_class
SPY,0.30,Equity
AGG,0.20,Fixed Income
TLT,0.10,Fixed Income
GLD,0.10,Commodity
BTC-USD,0.08,Crypto
ETH-USD,0.07,Crypto
QQQ,0.15,Equity
```

- `weight` accepts 0–1 or 0–100 (auto-normalised to sum to 1)
- `asset_class` is optional but enables per-section filtering across tabs
- A sample file is included at `sample_portfolio.csv`

---

## Architecture

```
app.py                          # Entry point — sidebar, tab routing, header, disclaimer
requirements.txt
sample_portfolio.csv

.streamlit/
  secrets.toml                  # API key (not committed)
  secrets.toml.example

utils/
  gpt_client.py                 # OpenAI wrapper — generate_report, stream_chat
  rag_engine.py                 # RAG pipeline — chunking, embedding, ChromaDB, retrieval
  risk_metrics.py               # Core metrics — Sharpe, Sortino, drawdown, Calmar
  advanced_analytics.py         # VaR/CVaR, factor regression, HMM, conditional correlation
  data_fetcher.py               # yfinance price fetching, portfolio weighting, macro data
  pdf_parser.py                 # PDF extraction and text chunking
  report_exporter.py            # HTML report generation and download
  chat_component.py             # Reusable persistent chat widget

sections/
  portfolio.py                  # Aggregate portfolio view
  equities.py                   # Equity risk tab
  fixed_income.py               # Fixed income and rates tab
  crypto.py                     # Digital assets tab
  commodities.py                # Commodities tab
  macro.py                      # Macro environment tab
  stress_test.py                # Historical stress testing tab
  analytics.py                  # Advanced quantitative analytics tab
  research.py                   # RAG document research tab
```

---

## Roadmap

- [ ] Monte Carlo simulation — forward portfolio path distribution, probability of ruin
- [ ] Options Greeks module — delta, gamma, vega, theta with payoff diagrams
- [ ] Brinson-Hood-Beebower performance attribution by sector and asset class
- [ ] Live news sentiment feed with per-holding sentiment scoring
- [ ] Persistent vector store via Pinecone for cross-session document retention
- [ ] FastAPI backend with React frontend for production deployment

---

## Disclaimer

For informational purposes only. Not investment advice. Past performance is not indicative of future results. Market data sourced via yfinance and may be delayed. AI-generated commentary is supplementary and should not be relied upon as the sole basis for investment decisions.