import streamlit as st
import pandas as pd
from datetime import datetime, timezone
from utils.pdf_parser import extract_text
from utils.data_fetcher import parse_holdings_csv

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Risk Intelligence Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Institutional CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #08090a;
    color: #d4d8dc;
    font-size: 14px;
  }

  h1 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.45rem;
    font-weight: 600;
    letter-spacing: -0.3px;
    color: #f0f2f4;
    margin-bottom: 2px;
  }
  h2 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.05rem;
    font-weight: 600;
    color: #f0f2f4;
    border-bottom: 1px solid #1e2227;
    padding-bottom: 10px;
    margin-top: 28px;
  }
  h3, h4 {
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 600;
    font-size: 0.78rem;
    color: #8b96a2;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    margin-top: 22px;
  }

  section[data-testid="stSidebar"] {
    background: #0c0e10;
    border-right: 1px solid #1e2227;
  }
  section[data-testid="stSidebar"] .block-container {
    padding-top: 24px;
  }

  .stTabs [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 1px solid #1e2227;
    gap: 0;
  }
  .stTabs [data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 400;
    color: #4a5260;
    padding: 10px 24px;
    border-radius: 0;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    border-bottom: 2px solid transparent;
    transition: color 0.15s;
  }
  .stTabs [data-baseweb="tab"]:hover { color: #8b96a2; background: transparent; }
  .stTabs [aria-selected="true"] {
    color: #c8d0d8 !important;
    background: transparent !important;
    border-bottom: 2px solid #4a90d9 !important;
  }

  div[data-testid="metric-container"] {
    background: #0e1114;
    border: 1px solid #1e2227;
    border-radius: 3px;
    padding: 14px 18px;
  }
  div[data-testid="metric-container"] label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    color: #4a5260;
    text-transform: uppercase;
    letter-spacing: 0.9px;
  }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.25rem;
    color: #e8ecf0;
  }
  div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
  }

  .stButton > button {
    background: transparent;
    color: #4a90d9;
    border: 1px solid #2a4a6a;
    border-radius: 2px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 8px 20px;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    transition: all 0.15s;
  }
  .stButton > button:hover {
    background: #4a90d9;
    color: #08090a;
    border-color: #4a90d9;
  }

  .stChatMessage {
    background: #0e1114 !important;
    border: 1px solid #1e2227;
    border-radius: 3px;
  }
  .stChatInput > div {
    border: 1px solid #1e2227 !important;
    background: #0e1114 !important;
    border-radius: 3px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.85rem !important;
  }

  .streamlit-expanderHeader {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.7rem !important;
    color: #4a5260 !important;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    background: #0c0e10 !important;
    border: 1px solid #1e2227 !important;
    border-radius: 2px !important;
    padding: 10px 14px !important;
  }
  .streamlit-expanderContent {
    border: 1px solid #1e2227 !important;
    border-top: none !important;
    background: #0c0e10 !important;
    padding: 16px !important;
  }

  .stDataFrame { border: 1px solid #1e2227 !important; border-radius: 3px; }
  .stDataFrame thead th {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.67rem !important;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: #4a5260 !important;
    background: #0c0e10 !important;
  }
  .stDataFrame tbody td {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
  }

  hr { border-color: #1e2227; margin: 14px 0; }

  .stFileUploader {
    background: #0e1114;
    border: 1px dashed #2a3038;
    border-radius: 3px;
  }

  .stSlider label, .stSelectSlider label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #4a5260;
    text-transform: uppercase;
    letter-spacing: 0.7px;
  }

  .stAlert {
    border-radius: 2px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.8rem;
  }

  .block-container { padding: 24px 32px; max-width: 100%; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.62rem; "
        "color:#4a5260; text-transform:uppercase; letter-spacing:1.2px; padding:16px 0 2px 0;'>"
        "Risk Intelligence Platform</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.95rem; "
        "font-weight:600; color:#e8ecf0; padding-bottom:18px; "
        "border-bottom:1px solid #1e2227;'>Multi-Asset Dashboard</div>",
        unsafe_allow_html=True
    )

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
        "color:#4a5260; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:8px;'>"
        "Portfolio Input</div>",
        unsafe_allow_html=True
    )
    uploaded_csv = st.file_uploader(
        "Holdings CSV",
        type=["csv"],
        help="Required columns: ticker, weight (0–1 or 0–100). Optional: asset_class",
        label_visibility="collapsed",
        key="holdings_csv_uploader"
    )

    st.divider()
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
        "color:#4a5260; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:4px;'>"
        "Research Documents</div>"
        "<div style='font-size:0.72rem; color:#3a4048; margin-bottom:8px;'>"
        "Document Q&amp;A enabled</div>",
        unsafe_allow_html=True
    )
    uploaded_docs = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Prospectus, 10-K, earnings transcripts, Fed minutes",
        label_visibility="collapsed",
        key="research_docs_uploader"
    )

    if uploaded_docs:
        st.success(f"{len(uploaded_docs)} document(s) loaded.")
        if "doc_texts" not in st.session_state:
            st.session_state["doc_texts"] = []
            for doc in uploaded_docs:
                try:
                    text = extract_text(doc)
                    st.session_state["doc_texts"].append({"name": doc.name, "text": text[:3000]})
                except Exception:
                    pass

    st.divider()
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
        "color:#4a5260; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:8px;'>"
        "Parameters</div>",
        unsafe_allow_html=True
    )
    rf_rate = st.slider("Risk-Free Rate (%)", 0.0, 8.0, 5.0, 0.25)
    st.session_state["rf_rate"] = rf_rate / 100

    st.divider()
    st.markdown(
        "<div style='font-size:0.65rem; color:#2a3038; font-family:IBM Plex Mono,monospace; line-height:1.6;'>"
        "Engine: GPT-4o / yfinance<br>RAG: ChromaDB (active)</div>",
        unsafe_allow_html=True
    )

# ── Parse holdings ───────────────────────────────────────────────────────────
holdings: pd.DataFrame | None = None
if uploaded_csv is not None:
    try:
        holdings = parse_holdings_csv(uploaded_csv)
        st.sidebar.success(f"Loaded {len(holdings)} positions")
        with st.sidebar.expander("View Holdings"):
            st.dataframe(holdings, use_container_width=True)
    except Exception as e:
        st.sidebar.error(f"Parse error: {e}")

# ── Header ───────────────────────────────────────────────────────────────────
now_utc = datetime.now(timezone.utc)
as_of_str = now_utc.strftime("%d %b %Y  %H:%M UTC")

col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.62rem; "
        "color:#4a5260; text-transform:uppercase; letter-spacing:1.4px; margin-bottom:8px;'>"
        "Multi-Asset Risk Intelligence</div>",
        unsafe_allow_html=True
    )
    st.markdown("# Risk Intelligence Dashboard")
    st.markdown(
        "<div style='font-size:0.78rem; color:#4a5260; margin-top:4px;'>"
        "Real-time risk metrics &nbsp;&mdash;&nbsp; AI-generated analysis &nbsp;&mdash;&nbsp; "
        "Stress testing &nbsp;&mdash;&nbsp; Interactive scenario tools</div>",
        unsafe_allow_html=True
    )
with col_h2:
    st.markdown(
        f"<div style='text-align:right; font-family:IBM Plex Mono,monospace;'>"
        f"<div style='font-size:0.6rem; color:#4a5260; text-transform:uppercase; "
        f"letter-spacing:0.8px; margin-bottom:4px;'>Data As Of</div>"
        f"<div style='font-size:0.85rem; color:#c8d0d8;'>{as_of_str}</div>"
        f"</div>",
        unsafe_allow_html=True
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if holdings is not None:
        st.success(f"Portfolio loaded — {len(holdings)} positions")
    else:
        st.info("Benchmark mode — no portfolio uploaded")

st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
from sections import equities, fixed_income, crypto, commodities, portfolio, macro, stress_test, analytics, research

tab_labels = ["Portfolio", "Equities", "Fixed Income", "Digital Assets", "Commodities", "Macro", "Stress Testing", "Risk Analytics", "Research"]
tabs = st.tabs(tab_labels)

with tabs[0]:
    portfolio.render(holdings)

with tabs[1]:
    equities.render(holdings)

with tabs[2]:
    fixed_income.render(holdings)

with tabs[3]:
    crypto.render(holdings)

with tabs[4]:
    commodities.render(holdings)

with tabs[5]:
    macro.render()

with tabs[6]:
    stress_test.render(holdings)

with tabs[7]:
    analytics.render(holdings)

with tabs[8]:
    research.render(holdings)

# ── Disclaimer footer ─────────────────────────────────────────────────────────
st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
st.markdown(
    "<div style='border-top:1px solid #1e2227; padding-top:14px; "
    "font-family:IBM Plex Mono,monospace; font-size:0.62rem; color:#2e3540; line-height:1.7;'>"
    "FOR INFORMATIONAL PURPOSES ONLY. NOT INVESTMENT ADVICE. &nbsp;|&nbsp; "
    "Past performance is not indicative of future results. &nbsp;|&nbsp; "
    "Market data sourced via yfinance and may be delayed. &nbsp;|&nbsp; "
    "AI-generated commentary is supplementary and should not be relied upon as the sole basis for investment decisions. &nbsp;|&nbsp; "
    f"Generated: {as_of_str}"
    "</div>",
    unsafe_allow_html=True
)