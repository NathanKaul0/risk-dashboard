import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils.data_fetcher import EQUITY_BENCHMARKS, fetch_prices, fetch_single
from utils.risk_metrics import (
    compute_returns, build_metrics_dict, drawdown_series, annualized_volatility
)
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


SYSTEM_PROMPT = """You are a senior equity risk analyst at a top-tier hedge fund.
You provide concise, insight-driven analysis focused on drawdown risk, Sharpe/Sortino ratios,
and regime context. Be specific, reference the numbers provided, and flag tail risks."""

def render(holdings: pd.DataFrame | None):
    st.markdown("## Equity Risk")

    tickers = EQUITY_BENCHMARKS
    if holdings is not None:
        eq = holdings[holdings["asset_class"].str.lower().isin(["equity", "equities", "stock", "etf", "unknown"])]
        if not eq.empty:
            tickers = eq["ticker"].tolist()

    period = st.select_slider("Lookback period", ["3mo", "6mo", "1y", "2y", "5y"], value="1y", key="eq_period")

    with st.spinner("Fetching equity data…"):
        try:
            prices = fetch_prices(tickers, period=period).dropna(how="all")
        except Exception as e:
            st.error(f"Data fetch failed: {e}")
            return

    # ── Normalised performance chart ──────────────────────────────────────
    rebased = (prices / prices.iloc[0] * 100)
    fig_perf = go.Figure()
    for col in rebased.columns:
        fig_perf.add_trace(go.Scatter(x=rebased.index, y=rebased[col], name=col, mode="lines"))
    fig_perf.update_layout(
        title="Normalised Performance (rebased to 100)",
        template="plotly_dark", height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_perf, use_container_width=True)

    # ── Drawdown chart ─────────────────────────────────────────────────────
    fig_dd = go.Figure()
    for col in prices.columns:
        dd = drawdown_series(prices[col].dropna()) * 100
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, name=col, fill="tozeroy", mode="lines"))
    fig_dd.update_layout(
        title="Drawdown (%)", template="plotly_dark", height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    # ── Metrics table ──────────────────────────────────────────────────────
    metrics = [build_metrics_dict(col, prices[col].dropna()) for col in prices.columns if prices[col].dropna().shape[0] > 5]
    df_metrics = pd.DataFrame(metrics).set_index("ticker")
    df_metrics.columns = ["Ann. Return %", "Ann. Vol %", "Sharpe", "Sortino", "Max DD %", "Calmar"]

    st.markdown("### Risk Metrics")
    st.dataframe(
        df_metrics.style
            .background_gradient(subset=["Sharpe", "Sortino"], cmap="RdYlGn")
            .background_gradient(subset=["Max DD %"], cmap="RdYlGn_r")
            .format("{:.2f}"),
        use_container_width=True,
    )

    # ── Correlation heatmap ────────────────────────────────────────────────
    returns = compute_returns(prices).dropna()
    corr = returns.corr()
    fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                         title="Return Correlation Matrix", aspect="auto")
    fig_corr.update_layout(**CHART_LAYOUT, height=400)
    st.plotly_chart(fig_corr, use_container_width=True)

    # ── GPT Report ─────────────────────────────────────────────────────────
    st.markdown("### AI-Generated Risk Report")
    context = df_metrics.to_string()
    if st.button("Generate Equity Risk Report", key="eq_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"Here are the equity risk metrics:\n{context}\n\n"
                "Write a 3-paragraph risk report covering: (1) performance & risk-adjusted returns, "
                "(2) drawdown analysis and worst periods, (3) correlation risk and diversification quality."
            )
        st.session_state["eq_report"] = report

    if "eq_report" in st.session_state:
        st.markdown(st.session_state["eq_report"])
        from utils.report_exporter import render_download_button
        render_download_button("Equity Risk", st.session_state["eq_report"], context, key="eq_export")

    # ── Section Chat ───────────────────────────────────────────────────────
    with st.expander("Analyst Chat — Equities"):
        render_section_chat(
            "equities",
            SYSTEM_PROMPT,
            f"Current equity metrics:\n{context}"
        )