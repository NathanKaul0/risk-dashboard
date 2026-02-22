import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils.data_fetcher import CRYPTO_BENCHMARKS, fetch_prices
from utils.risk_metrics import build_metrics_dict, drawdown_series, compute_returns, annualized_volatility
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


SYSTEM_PROMPT = """You are a crypto risk analyst who covers digital assets at a quant fund.
You focus on extreme drawdowns, volatility clustering, correlation with risk assets,
and regime analysis. Be direct and quantitative. Reference the specific numbers."""

def render(holdings: pd.DataFrame | None):
    st.markdown("## Digital Assets — Crypto Risk")

    tickers = CRYPTO_BENCHMARKS
    if holdings is not None:
        cr = holdings[holdings["asset_class"].str.lower().isin(
            ["crypto", "cryptocurrency", "digital assets", "defi"]
        )]
        if not cr.empty:
            tickers = cr["ticker"].tolist()

    period = st.select_slider("Lookback period", ["3mo", "6mo", "1y", "2y", "5y"], value="1y", key="cr_period")

    with st.spinner("Fetching crypto data…"):
        try:
            prices = fetch_prices(tickers, period=period).dropna(how="all")
        except Exception as e:
            st.error(f"Data fetch failed: {e}")
            return

    # Performance
    rebased = prices / prices.iloc[0] * 100
    fig = go.Figure()
    for col in rebased.columns:
        fig.add_trace(go.Scatter(x=rebased.index, y=rebased[col], name=col, mode="lines"))
    fig.update_layout(**CHART_LAYOUT, title="Crypto Performance (log scale)", yaxis_type="log", height=380)
    st.plotly_chart(fig, use_container_width=True)

    # Drawdown
    fig_dd = go.Figure()
    for col in prices.columns:
        dd = drawdown_series(prices[col].dropna()) * 100
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, name=col, fill="tozeroy"))
    fig_dd.update_layout(**CHART_LAYOUT, title="Drawdown (%)", height=300)
    st.plotly_chart(fig_dd, use_container_width=True)

    # Rolling 30-day volatility
    returns = compute_returns(prices)
    roll_vol = returns.rolling(30).std() * np.sqrt(252) * 100
    fig_vol = go.Figure()
    for col in roll_vol.columns:
        fig_vol.add_trace(go.Scatter(x=roll_vol.index, y=roll_vol[col], name=col, mode="lines"))
    fig_vol.update_layout(**CHART_LAYOUT, title="Rolling 30-Day Annualised Volatility (%)", height=300)
    st.plotly_chart(fig_vol, use_container_width=True)

    # Metrics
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

    # Correlation with SPY
    try:
        from utils.data_fetcher import fetch_single
        spy = fetch_single("SPY", period=period)
        spy_ret = spy.pct_change().dropna()
        corr_dict = {}
        for col in prices.columns:
            cr_ret = prices[col].pct_change().dropna()
            aligned = spy_ret.align(cr_ret, join="inner")
            corr_dict[col] = round(float(aligned[0].corr(aligned[1])), 3)
        st.markdown("### Correlation with SPY")
        st.dataframe(pd.DataFrame.from_dict(corr_dict, orient="index", columns=["SPY Correlation"]),
                     use_container_width=True)
    except Exception:
        pass

    # GPT report
    st.markdown("### AI-Generated Risk Report")
    context = df_m.to_string()
    if st.button("Generate Crypto Risk Report", key="cr_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"Crypto metrics:\n{context}\n\n"
                "Write a 3-paragraph report: (1) return profile and volatility regime, "
                "(2) drawdown severity and recovery analysis, (3) portfolio risk from crypto allocation."
            )
        st.session_state["cr_report"] = report
    if "cr_report" in st.session_state:
        st.markdown(st.session_state["cr_report"])

    with st.expander("Analyst Chat — Digital Assets"):
        render_section_chat("crypto", SYSTEM_PROMPT, f"Crypto metrics:\n{context}")