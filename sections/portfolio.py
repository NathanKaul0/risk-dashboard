import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils.data_fetcher import build_portfolio_series, fetch_prices, fetch_single
from utils.risk_metrics import build_metrics_dict, drawdown_series, compute_returns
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


SYSTEM_PROMPT = """You are a portfolio risk officer at a multi-asset hedge fund.
Assess aggregate portfolio risk, diversification effectiveness, Sharpe/Sortino quality,
and worst-case drawdown scenarios. Be precise and actionable.

When generating a report, always begin with a RISK SUMMARY block that rates the following dimensions as Severe / Elevated / Moderate / Low: Market Risk, Liquidity Risk, Tail Risk, Correlation Risk. Then provide the narrative analysis. End with KEY RISKS: a numbered list of 3–5 specific, actionable risk management recommendations."""

def render(holdings: pd.DataFrame | None):
    st.markdown("## Portfolio Overview")

    if holdings is None:
        st.info("No portfolio uploaded. Showing a 60/40 benchmark (SPY + AGG).")
        holdings = pd.DataFrame({
            "ticker": ["SPY", "AGG", "GLD", "BTC-USD"],
            "weight": [0.5, 0.3, 0.1, 0.1],
            "asset_class": ["Equity", "Fixed Income", "Commodity", "Crypto"]
        })

    period = st.select_slider("Lookback period", ["3mo", "6mo", "1y", "2y", "5y"], value="1y", key="pf_period")

    # Allocation pie
    fig_pie = px.pie(holdings, values="weight", names="ticker",
                     title="Portfolio Allocation", hole=0.4)
    fig_pie.update_layout(**CHART_LAYOUT, height=320)
    st.plotly_chart(fig_pie, use_container_width=True)

    # By asset class
    if "asset_class" in holdings.columns:
        ac = holdings.groupby("asset_class")["weight"].sum().reset_index()
        fig_ac = px.bar(ac, x="asset_class", y="weight", title="Weight by Asset Class",
                        color="asset_class", text_auto=".1%")
        fig_ac.update_layout(**CHART_LAYOUT, height=300, showlegend=False)
        st.plotly_chart(fig_ac, use_container_width=True)

    # Portfolio performance
    with st.spinner("Building portfolio series…"):
        try:
            pf_series = build_portfolio_series(holdings, period=period)
        except Exception as e:
            st.error(f"Could not build portfolio series: {e}")
            return

    spy = fetch_single("SPY", period=period)
    spy_rebased = spy / spy.iloc[0] * 100

    fig_pf = go.Figure()
    fig_pf.add_trace(go.Scatter(x=pf_series.index, y=pf_series, name="Portfolio", line=dict(width=2.5)))
    fig_pf.add_trace(go.Scatter(x=spy_rebased.index, y=spy_rebased, name="SPY Benchmark",
                                line=dict(dash="dash", color="gray")))
    fig_pf.update_layout(**CHART_LAYOUT, title="Portfolio vs SPY (rebased to 100)", height=380)
    st.plotly_chart(fig_pf, use_container_width=True)

    # Drawdown
    dd = drawdown_series(pf_series) * 100
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Portfolio Drawdown"))
    fig_dd.update_layout(**CHART_LAYOUT, title="Portfolio Drawdown (%)", height=280)
    st.plotly_chart(fig_dd, use_container_width=True)

    # Metrics
    pf_metrics = build_metrics_dict("Portfolio", pf_series)
    spy_metrics = build_metrics_dict("SPY", spy)
    df_cmp = pd.DataFrame([pf_metrics, spy_metrics]).set_index("ticker")
    df_cmp.columns = ["Ann. Return %", "Ann. Vol %", "Sharpe", "Sortino", "Max DD %", "Calmar"]
    st.markdown("### Portfolio vs Benchmark Metrics")
    st.dataframe(df_cmp.style.background_gradient(cmap="RdYlGn").format("{:.2f}"),
                 use_container_width=True)

    # Rolling Sharpe
    returns = compute_returns(pf_series)
    roll_sharpe = (returns.rolling(60).mean() / returns.rolling(60).std()) * np.sqrt(252)
    fig_rs = go.Figure()
    fig_rs.add_trace(go.Scatter(x=roll_sharpe.index, y=roll_sharpe, name="60-day Rolling Sharpe"))
    fig_rs.add_hline(y=1.0, line_dash="dash", annotation_text="Sharpe=1")
    fig_rs.update_layout(**CHART_LAYOUT, title="Rolling 60-Day Sharpe Ratio", height=280)
    st.plotly_chart(fig_rs, use_container_width=True)

    # GPT report
    st.markdown("### AI-Generated Portfolio Risk Report")
    context = df_cmp.to_string() + f"\nHoldings:\n{holdings.to_string()}"
    if st.button("Generate Portfolio Risk Report", key="pf_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"Portfolio data:\n{context}\n\n"
                "Write a comprehensive 4-paragraph portfolio risk report: "
                "(1) overall risk-adjusted performance vs benchmark, "
                "(2) drawdown risk and worst-case scenario, "
                "(3) diversification assessment across asset classes, "
                "(4) key risk concentrations and recommendations."
            )
        st.session_state["pf_report"] = report
    if "pf_report" in st.session_state:
        st.markdown(st.session_state["pf_report"])
        from utils.report_exporter import render_download_button
        render_download_button("Portfolio Risk", st.session_state["pf_report"], context, key="pf_export")

    with st.expander("Analyst Chat — Portfolio"):
        render_section_chat("portfolio", SYSTEM_PROMPT, f"Portfolio data:\n{context}")