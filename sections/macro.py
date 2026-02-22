import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_fetcher import MACRO_TICKERS, fetch_single, fetch_prices
from utils.risk_metrics import compute_returns
from utils.gpt_client import generate_report
from utils.chat_component import render_section_chat
import numpy as np


CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#08090a",
    plot_bgcolor="#0c0e10",
    font=dict(family="IBM Plex Mono, monospace", size=11, color="#8b96a2"),
    title_font=dict(family="IBM Plex Mono, monospace", size=12, color="#c8d0d8"),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        bordercolor="#1e2227",
        borderwidth=1,
        font=dict(size=10),
    ),
    xaxis=dict(gridcolor="#1e2227", linecolor="#2a3038", tickfont=dict(size=10)),
    yaxis=dict(gridcolor="#1e2227", linecolor="#2a3038", tickfont=dict(size=10)),
    margin=dict(l=0, r=0, t=44, b=0),
)


SYSTEM_PROMPT = """You are a macro strategist at a global hedge fund. You assess cross-asset
macro risk: rate regimes, dollar strength, volatility regime, and their implications for
equities, bonds, and commodities. Be sharp, specific, and forward-looking.

When generating a report, always begin with a RISK SUMMARY block that rates the following dimensions as Severe / Elevated / Moderate / Low: Market Risk, Liquidity Risk, Tail Risk, Correlation Risk. Then provide the narrative analysis. End with KEY RISKS: a numbered list of 3–5 specific, actionable risk management recommendations."""

def render():
    st.markdown("## Macro Environment")

    period = st.select_slider("Lookback period", ["3mo", "6mo", "1y", "2y", "5y"], value="1y", key="macro_period")

    # VIX regime
    with st.spinner("Fetching macro data…"):
        try:
            vix = fetch_single("^VIX", period=period)
            tnx = fetch_single("^TNX", period=period)   # 10Y yield
            irx = fetch_single("^IRX", period=period)   # 2Y yield
            dxy = fetch_single("DX-Y.NYB", period=period)
        except Exception as e:
            st.error(f"Macro data fetch failed: {e}")
            return

    # Latest values
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("VIX", f"{vix.iloc[-1]:.1f}", f"{vix.iloc[-1] - vix.iloc[-30]:.1f} (30d)")
    c2.metric("10Y Yield", f"{tnx.iloc[-1]:.2f}%", f"{tnx.iloc[-1] - tnx.iloc[-30]:.2f}% (30d)")
    c3.metric("2Y Yield", f"{irx.iloc[-1]:.2f}%", f"{irx.iloc[-1] - irx.iloc[-30]:.2f}% (30d)")
    c4.metric("DXY", f"{dxy.iloc[-1]:.1f}", f"{dxy.iloc[-1] - dxy.iloc[-30]:.1f} (30d)")

    # VIX chart with regime bands
    fig_vix = go.Figure()
    fig_vix.add_trace(go.Scatter(x=vix.index, y=vix, name="VIX", line=dict(color="#f59e0b")))
    fig_vix.add_hrect(y0=0,  y1=15, fillcolor="green",  opacity=0.08, line_width=0, annotation_text="Low vol")
    fig_vix.add_hrect(y0=15, y1=25, fillcolor="yellow", opacity=0.08, line_width=0, annotation_text="Normal")
    fig_vix.add_hrect(y0=25, y1=40, fillcolor="orange", opacity=0.08, line_width=0, annotation_text="Elevated")
    fig_vix.add_hrect(y0=40, y1=100,fillcolor="red",    opacity=0.08, line_width=0, annotation_text="Crisis")
    fig_vix.update_layout(**CHART_LAYOUT, title="VIX – Volatility Regime", height=300)
    st.plotly_chart(fig_vix, use_container_width=True)

    # Yield curve (10Y - 2Y spread)
    spread = tnx - irx
    fig_spread = go.Figure()
    fig_spread.add_trace(go.Scatter(x=spread.index, y=spread, name="10Y–2Y Spread",
                                     fill="tozeroy", line=dict(color="#60a5fa")))
    fig_spread.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Inversion")
    fig_spread.update_layout(**CHART_LAYOUT, title="Yield Curve: 10Y–2Y Spread (%)", height=280)
    st.plotly_chart(fig_spread, use_container_width=True)

    # DXY
    fig_dxy = go.Figure()
    fig_dxy.add_trace(go.Scatter(x=dxy.index, y=dxy, name="DXY", line=dict(color="#a78bfa")))
    fig_dxy.update_layout(**CHART_LAYOUT, title="US Dollar Index (DXY)", height=280)
    st.plotly_chart(fig_dxy, use_container_width=True)

    # Cross-asset correlation during high-vol regimes
    try:
        spy = fetch_single("SPY", period=period)
        agg = fetch_single("AGG", period=period)
        btc = fetch_single("BTC-USD", period=period)
        gld = fetch_single("GLD", period=period)
        assets = pd.DataFrame({"SPY": spy, "AGG": agg, "BTC": btc, "GLD": gld, "DXY": dxy}).pct_change().dropna()
        corr = assets.corr()
        import plotly.express as px
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                             title="Cross-Asset Correlation", aspect="auto")
        fig_corr.update_layout(**CHART_LAYOUT, height=380)
        st.plotly_chart(fig_corr, use_container_width=True)
    except Exception:
        pass

    # GPT report
    st.markdown("### AI-Generated Macro Report")
    context = (f"VIX: {vix.iloc[-1]:.1f} | 10Y: {tnx.iloc[-1]:.2f}% | "
               f"2Y: {irx.iloc[-1]:.2f}% | Curve: {spread.iloc[-1]:.2f}% | DXY: {dxy.iloc[-1]:.1f}")
    if st.button("Generate Macro Risk Report", key="macro_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"Macro snapshot:\n{context}\n\n"
                "Write a 3-paragraph macro risk report: "
                "(1) volatility regime & risk appetite, "
                "(2) yield curve dynamics & rate risk, "
                "(3) dollar strength & implications for global assets."
            )
        st.session_state["macro_report"] = report
    if "macro_report" in st.session_state:
        st.markdown(st.session_state["macro_report"])
        from utils.report_exporter import render_download_button
        render_download_button("Macro Environment", st.session_state["macro_report"], context, key="macro_export")

    with st.expander("Analyst Chat — Macro"):
        render_section_chat("macro", SYSTEM_PROMPT, f"Macro data:\n{context}")