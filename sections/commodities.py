import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_fetcher import COMMODITY_BENCHMARKS, fetch_prices
from utils.risk_metrics import build_metrics_dict, drawdown_series, compute_returns
from utils.gpt_client import generate_report
from utils.chat_component import render_section_chat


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


SYSTEM_PROMPT = """You are a commodities risk strategist. You assess inflation hedge effectiveness,
supply-demand dynamics, and correlation with risk-off/risk-on regimes for commodity ETFs.
Be quantitative and specific."""

def render(holdings: pd.DataFrame | None):
    st.markdown("## Commodities Risk")

    tickers = COMMODITY_BENCHMARKS
    if holdings is not None:
        cm = holdings[holdings["asset_class"].str.lower().isin(
            ["commodity", "commodities", "gold", "energy", "metals"]
        )]
        if not cm.empty:
            tickers = cm["ticker"].tolist()

    period = st.select_slider("Lookback period", ["3mo", "6mo", "1y", "2y", "5y"], value="1y", key="cm_period")

    with st.spinner("Fetching commodity data…"):
        try:
            prices = fetch_prices(tickers, period=period).dropna(how="all")
        except Exception as e:
            st.error(f"Data fetch failed: {e}")
            return

    rebased = prices / prices.iloc[0] * 100
    fig = go.Figure()
    for col in rebased.columns:
        fig.add_trace(go.Scatter(x=rebased.index, y=rebased[col], name=col, mode="lines"))
    fig.update_layout(**CHART_LAYOUT, title="Commodity ETF Performance", height=360)
    st.plotly_chart(fig, use_container_width=True)

    fig_dd = go.Figure()
    for col in prices.columns:
        dd = drawdown_series(prices[col].dropna()) * 100
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, name=col, fill="tozeroy"))
    fig_dd.update_layout(**CHART_LAYOUT, title="Drawdown (%)", height=300)
    st.plotly_chart(fig_dd, use_container_width=True)

    metrics = [build_metrics_dict(col, prices[col].dropna()) for col in prices.columns if prices[col].dropna().shape[0] > 5]
    df_m = pd.DataFrame(metrics).set_index("ticker")
    df_m.columns = ["Ann. Return %", "Ann. Vol %", "Sharpe", "Sortino", "Max DD %", "Calmar"]
    st.markdown("### Risk Metrics")
    st.dataframe(
        df_m.style
            .background_gradient(subset=["Sharpe", "Sortino"], cmap="RdYlGn")
            .background_gradient(subset=["Max DD %"], cmap="RdYlGn_r")
            .format("{:.2f}"),
        use_container_width=True,
    )

    st.markdown("### AI-Generated Risk Report")
    context = df_m.to_string()
    if st.button("Generate Commodities Risk Report", key="cm_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"Commodity metrics:\n{context}\n\n"
                "Write a 3-paragraph report covering: (1) inflation hedge effectiveness, "
                "(2) risk/return profile and drawdown severity, (3) role in portfolio diversification."
            )
        st.session_state["cm_report"] = report
    if "cm_report" in st.session_state:
        st.markdown(st.session_state["cm_report"])

    with st.expander("Analyst Chat — Commodities"):
        render_section_chat("commodities", SYSTEM_PROMPT, f"Commodity metrics:\n{context}")