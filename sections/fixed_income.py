import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils.data_fetcher import FIXED_INCOME_BENCHMARKS, fetch_prices, fetch_single, fetch_macro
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


SYSTEM_PROMPT = """You are a fixed income risk strategist at a macro hedge fund.
Analyse duration risk, credit risk, yield curve dynamics, and drawdown behavior for the provided bonds/ETFs.
Reference the specific metrics. Be concise and actionable."""

def render(holdings: pd.DataFrame | None):
    st.markdown("## Fixed Income Risk")

    tickers = FIXED_INCOME_BENCHMARKS
    if holdings is not None:
        fi = holdings[holdings["asset_class"].str.lower().isin(
            ["fixed income", "bond", "bonds", "fi", "credit", "rates"]
        )]
        if not fi.empty:
            tickers = fi["ticker"].tolist()

    period = st.select_slider("Lookback period", ["3mo", "6mo", "1y", "2y", "5y"], value="1y", key="fi_period")

    # Macro context strip
    with st.spinner("Fetching macro indicators…"):
        macro = fetch_macro()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("10Y Yield", f"{macro.get('10Y', 'N/A')}%")
    c2.metric("2Y Yield", f"{macro.get('2Y', 'N/A')}%")
    c3.metric("VIX", macro.get('VIX', 'N/A'))
    c4.metric("DXY", macro.get('DXY', 'N/A'))

    with st.spinner("Fetching bond data…"):
        try:
            prices = fetch_prices(tickers, period=period).dropna(how="all")
        except Exception as e:
            st.error(f"Data fetch failed: {e}")
            return

    rebased = prices / prices.iloc[0] * 100
    fig = go.Figure()
    for col in rebased.columns:
        fig.add_trace(go.Scatter(x=rebased.index, y=rebased[col], name=col, mode="lines"))
    fig.update_layout(**CHART_LAYOUT, title="Normalised Bond ETF Performance", height=360)
    st.plotly_chart(fig, use_container_width=True)

    # Drawdown
    fig_dd = go.Figure()
    for col in prices.columns:
        dd = drawdown_series(prices[col].dropna()) * 100
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, name=col, fill="tozeroy", mode="lines"))
    fig_dd.update_layout(**CHART_LAYOUT, title="Drawdown (%)", height=300)
    st.plotly_chart(fig_dd, use_container_width=True)

    # Metrics table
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

    # Yield curve context (TLT vs SHY spread as proxy)
    try:
        tlt = fetch_single("TLT", period=period)
        shy = fetch_single("SHY", period=period)
        spread = (tlt / tlt.iloc[0] - shy / shy.iloc[0]) * 100
        fig_spread = go.Figure()
        fig_spread.add_trace(go.Scatter(x=spread.index, y=spread, name="TLT–SHY Spread", fill="tozeroy"))
        fig_spread.update_layout(**CHART_LAYOUT, title="Duration Curve Proxy: TLT vs SHY Relative Performance", height=280)
        st.plotly_chart(fig_spread, use_container_width=True)
    except Exception:
        pass

    # GPT report
    st.markdown("### AI-Generated Risk Report")
    context = df_m.to_string() + f"\n\nMacro snapshot: {macro}"
    if st.button("Generate Fixed Income Risk Report", key="fi_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"Fixed income metrics:\n{context}\n\n"
                "Write a 3-paragraph report: (1) yield environment & duration risk, "
                "(2) credit spread risk and drawdown exposure, (3) diversification vs rate sensitivity."
            )
        st.session_state["fi_report"] = report
    if "fi_report" in st.session_state:
        st.markdown(st.session_state["fi_report"])

    with st.expander("Analyst Chat — Fixed Income"):
        render_section_chat("fixed_income", SYSTEM_PROMPT, f"Fixed income metrics:\n{context}")