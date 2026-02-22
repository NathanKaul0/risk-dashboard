import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.data_fetcher import fetch_prices, fetch_single, build_portfolio_series
from utils.risk_metrics import compute_returns, max_drawdown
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

SYSTEM_PROMPT = """You are a senior risk officer at a global macro hedge fund specialising in
historical stress testing and tail risk analysis. You explain how specific crisis periods
affected different asset classes, why correlations behaved as they did, and what the
implications are for a given portfolio. Be precise, cite the specific return figures provided,
and give actionable risk management conclusions."""

# ── Historical scenario definitions ──────────────────────────────────────────
# Each scenario defines: display name, start date, end date, description, and
# a dict of representative tickers with their approximate peak-to-trough returns (%).
# These approximate figures are used as fallback labels; actual returns are calculated
# live from yfinance data.

SCENARIOS = {
    "GFC — Global Financial Crisis (2008–2009)": {
        "start": "2007-10-01",
        "end":   "2009-03-31",
        "description": (
            "The collapse of US housing markets and structured credit products triggered a global "
            "banking crisis. Interbank lending froze, Lehman Brothers filed for bankruptcy in "
            "September 2008, and equity markets fell more than 50% peak-to-trough. Traditional "
            "diversification failed as correlations across risky assets converged to 1."
        ),
        "benchmarks": ["SPY", "AGG", "GLD", "USO", "^VIX"],
    },
    "COVID Crash (Feb–Mar 2020)": {
        "start": "2020-02-19",
        "end":   "2020-03-23",
        "description": (
            "The fastest 30%+ drawdown in S&P 500 history. Global lockdowns triggered simultaneous "
            "selling across equities, credit, commodities, and initially even gold and Treasuries as "
            "investors rushed to cash. The Federal Reserve responded with unlimited QE within weeks."
        ),
        "benchmarks": ["SPY", "AGG", "GLD", "USO", "BTC-USD"],
    },
    "Rate Shock — Fed Tightening Cycle (2022)": {
        "start": "2022-01-03",
        "end":   "2022-12-31",
        "description": (
            "The Federal Reserve raised the fed funds rate by 425bps in a single calendar year — "
            "the most aggressive tightening cycle since the 1980s. Both equities and bonds fell "
            "simultaneously, making 2022 the worst year for the 60/40 portfolio in decades. "
            "Duration-sensitive assets were hardest hit."
        ),
        "benchmarks": ["SPY", "QQQ", "TLT", "AGG", "GLD", "BTC-USD"],
    },
    "Dot-Com Bust (2000–2002)": {
        "start": "2000-03-10",
        "end":   "2002-10-09",
        "description": (
            "The unwinding of the late-1990s technology bubble. The Nasdaq fell 78% peak-to-trough. "
            "Value stocks and bonds held up relatively well. The episode established that growth "
            "and momentum factor exposure creates significant concentration risk in drawdowns."
        ),
        "benchmarks": ["SPY", "QQQ", "AGG", "GLD"],
    },
    "European Sovereign Debt Crisis (2011)": {
        "start": "2011-07-01",
        "end":   "2011-10-03",
        "description": (
            "Fears of sovereign default across peripheral eurozone nations (Greece, Italy, Spain, "
            "Portugal) drove a sharp risk-off move. US equities fell ~20%, credit spreads widened "
            "significantly, and the euro weakened. US Treasuries and gold acted as safe havens."
        ),
        "benchmarks": ["SPY", "VGK", "AGG", "TLT", "GLD"],
    },
    "China / EM Selloff (Aug 2015)": {
        "start": "2015-08-10",
        "end":   "2015-08-26",
        "description": (
            "A surprise devaluation of the Chinese yuan triggered a global risk-off episode. "
            "Emerging market equities and currencies sold off sharply. The VIX spiked above 40 "
            "intraday. The episode highlighted contagion risk from EM macro events into developed "
            "market portfolios."
        ),
        "benchmarks": ["SPY", "EEM", "GLD", "USO", "AGG"],
    },
    "Crypto Winter (Nov 2021 – Nov 2022)": {
        "start": "2021-11-08",
        "end":   "2022-11-21",
        "description": (
            "Bitcoin fell from ~$69k to ~$16k (-77%), Ethereum from ~$4.8k to ~$1.1k (-77%). "
            "The collapse of Terra/LUNA and FTX accelerated the drawdown. High-beta tech equities "
            "fell alongside crypto as the risk-off regime penalised speculative assets broadly."
        ),
        "benchmarks": ["BTC-USD", "ETH-USD", "QQQ", "SPY", "GLD"],
    },
}

# ── Asset class proxy tickers (used for cross-asset heatmap) ─────────────────
CROSS_ASSET_TICKERS = {
    "S&P 500":        "SPY",
    "Nasdaq 100":     "QQQ",
    "Russell 2000":   "IWM",
    "Intl Equities":  "VGK",
    "EM Equities":    "EEM",
    "US Agg Bonds":   "AGG",
    "Long Duration":  "TLT",
    "HY Credit":      "HYG",
    "Gold":           "GLD",
    "Oil":            "USO",
    "Bitcoin":        "BTC-USD",
}


def _label(name: str) -> str:
    """Strip the date suffix from scenario names for compact display."""
    return name.split("(")[0].strip()


def _fetch_scenario_returns(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Return cumulative total return (%) for each ticker over the scenario window."""
    prices = fetch_prices(tickers, period="max")
    prices = prices.loc[start:end].dropna(how="all")
    if prices.empty:
        return pd.DataFrame()
    cum_returns = (prices / prices.iloc[0] - 1) * 100
    return cum_returns


def _compute_scenario_summary(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Return a summary table: total return, max drawdown, ann. vol for each ticker."""
    prices = fetch_prices(tickers, period="max")
    prices = prices.loc[start:end].dropna(how="all")
    if prices.empty:
        return pd.DataFrame()

    rows = []
    for col in prices.columns:
        s = prices[col].dropna()
        if len(s) < 2:
            continue
        total_ret = (s.iloc[-1] / s.iloc[0] - 1) * 100
        mdd = max_drawdown(s) * 100
        rets = compute_returns(s)
        ann_vol = rets.std() * np.sqrt(252) * 100
        rows.append({
            "Asset": col,
            "Total Return (%)": round(total_ret, 2),
            "Max Drawdown (%)": round(mdd, 2),
            "Ann. Vol (%)": round(ann_vol, 2),
        })
    return pd.DataFrame(rows).set_index("Asset")


def _portfolio_scenario_impact(holdings: pd.DataFrame, start: str, end: str) -> dict:
    """Compute weighted portfolio return over a scenario window."""
    tickers = holdings["ticker"].tolist()
    prices = fetch_prices(tickers, period="max")
    prices = prices.loc[start:end].dropna(how="all")
    if prices.empty:
        return {}

    available = [t for t in tickers if t in prices.columns]
    if not available:
        return {}

    # Renormalise weights to available tickers
    sub = holdings[holdings["ticker"].isin(available)].copy()
    sub["weight"] /= sub["weight"].sum()

    total_rets = {}
    for _, row in sub.iterrows():
        t = row["ticker"]
        s = prices[t].dropna()
        if len(s) >= 2:
            total_rets[t] = (s.iloc[-1] / s.iloc[0] - 1) * 100

    portfolio_ret = sum(total_rets[t] * sub.set_index("ticker").loc[t, "weight"]
                        for t in total_rets)
    return {"portfolio_return": round(portfolio_ret, 2), "per_asset": total_rets}


def render(holdings: pd.DataFrame | None):
    st.markdown("## Stress Testing — Historical Scenario Analysis")

    st.markdown(
        "<div style='font-size:0.8rem; color:#5a6370; margin-bottom:20px; line-height:1.6;'>"
        "Replay your portfolio through historical crisis periods to measure drawdown exposure, "
        "cross-asset correlation breakdown, and portfolio-level P&amp;L impact. "
        "Select a scenario below to begin."
        "</div>",
        unsafe_allow_html=True
    )

    # ── Scenario selector ─────────────────────────────────────────────────
    scenario_name = st.selectbox(
        "Select Historical Scenario",
        list(SCENARIOS.keys()),
        label_visibility="collapsed"
    )
    scenario = SCENARIOS[scenario_name]

    # Scenario description card
    st.markdown(
        f"<div style='background:#0e1114; border:1px solid #1e2227; border-left:3px solid #4a90d9; "
        f"border-radius:3px; padding:16px 20px; margin:16px 0; "
        f"font-size:0.82rem; color:#8b96a2; line-height:1.65;'>"
        f"<span style='font-family:IBM Plex Mono,monospace; font-size:0.68rem; "
        f"color:#4a90d9; text-transform:uppercase; letter-spacing:0.8px;'>"
        f"Scenario Context</span><br><br>"
        f"{scenario['description']}"
        f"</div>",
        unsafe_allow_html=True
    )

    col_a, col_b = st.columns(2)
    col_a.markdown(
        f"<div style='font-family:IBM Plex Mono,monospace; font-size:0.72rem; color:#5a6370;'>"
        f"WINDOW START &nbsp; <span style='color:#c8d0d8'>{scenario['start']}</span></div>",
        unsafe_allow_html=True
    )
    col_b.markdown(
        f"<div style='font-family:IBM Plex Mono,monospace; font-size:0.72rem; color:#5a6370;'>"
        f"WINDOW END &nbsp; <span style='color:#c8d0d8'>{scenario['end']}</span></div>",
        unsafe_allow_html=True
    )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Section 1: Benchmark asset performance ────────────────────────────
    st.markdown("### Benchmark Asset Performance")

    with st.spinner("Fetching historical data…"):
        bench_tickers = scenario["benchmarks"]
        cum_rets = _fetch_scenario_returns(bench_tickers, scenario["start"], scenario["end"])
        summary_df = _compute_scenario_summary(bench_tickers, scenario["start"], scenario["end"])

    if not cum_rets.empty:
        fig_perf = go.Figure()
        for col in cum_rets.columns:
            fig_perf.add_trace(go.Scatter(
                x=cum_rets.index, y=cum_rets[col],
                name=col, mode="lines",
            ))
        fig_perf.add_hline(y=0, line_dash="dot", line_color="#2a3038")
        fig_perf.update_layout(
            **CHART_LAYOUT,
            title=f"Cumulative Return During {_label(scenario_name)} (%)",
            height=400,
            yaxis_title="Return (%)",
        )
        st.plotly_chart(fig_perf, use_container_width=True)

    if not summary_df.empty:
        st.markdown("#### Scenario Return Summary")

        def _color_ret(val):
            if val < -20:  return "color: #f87171"
            if val < -10:  return "color: #fb923c"
            if val < 0:    return "color: #fbbf24"
            if val > 10:   return "color: #34d399"
            return "color: #6ee7b7"

        styled = (
            summary_df.style
            .applymap(_color_ret, subset=["Total Return (%)", "Max Drawdown (%)"])
            .format("{:.2f}")
        )
        st.dataframe(styled, use_container_width=True)

    # ── Section 2: Cross-asset correlation heatmap ────────────────────────
    st.markdown("### Cross-Asset Correlation During Crisis")
    st.markdown(
        "<div style='font-size:0.78rem; color:#5a6370; margin-bottom:12px;'>"
        "Correlation matrices during stress periods frequently diverge from long-run averages. "
        "Assets that appear diversified under normal conditions often converge toward 1 in a risk-off event."
        "</div>",
        unsafe_allow_html=True
    )

    with st.spinner("Computing correlations…"):
        all_tickers = list(CROSS_ASSET_TICKERS.values())
        try:
            cross_prices = fetch_prices(all_tickers, period="max")
            cross_window = cross_prices.loc[scenario["start"]:scenario["end"]].dropna(how="all")
            cross_rets = compute_returns(cross_window).dropna()

            # rename columns to readable names
            inv_map = {v: k for k, v in CROSS_ASSET_TICKERS.items()}
            cross_rets = cross_rets.rename(columns=inv_map)
            cross_rets = cross_rets[[c for c in inv_map.values() if c in cross_rets.columns]]

            corr = cross_rets.corr()
            fig_corr = px.imshow(
                corr, text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                title=f"Cross-Asset Correlation — {_label(scenario_name)}",
                aspect="auto",
            )
            fig_corr.update_layout(**CHART_LAYOUT, height=440)
            st.plotly_chart(fig_corr, use_container_width=True)
        except Exception as e:
            st.warning(f"Correlation data unavailable for this window: {e}")

    # ── Section 3: Portfolio impact ───────────────────────────────────────
    st.markdown("### Portfolio Impact Simulation")

    if holdings is None:
        default_holdings = pd.DataFrame({
            "ticker":      ["SPY", "AGG", "GLD", "BTC-USD"],
            "weight":      [0.50,  0.30,  0.10,  0.10],
            "asset_class": ["Equity", "Fixed Income", "Commodity", "Crypto"],
        })
        st.info("No portfolio uploaded — using default 50/30/10/10 benchmark allocation.")
        sim_holdings = default_holdings
    else:
        sim_holdings = holdings

    with st.spinner("Simulating portfolio impact…"):
        impact = _portfolio_scenario_impact(sim_holdings, scenario["start"], scenario["end"])

    if impact:
        pf_ret = impact["portfolio_return"]
        ret_color = "#f87171" if pf_ret < -10 else "#fbbf24" if pf_ret < 0 else "#34d399"

        st.markdown(
            f"<div style='background:#0e1114; border:1px solid #1e2227; border-radius:3px; "
            f"padding:20px 24px; margin:12px 0;'>"
            f"<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
            f"color:#4a5260; text-transform:uppercase; letter-spacing:0.8px;'>Simulated Portfolio Return</div>"
            f"<div style='font-family:IBM Plex Mono,monospace; font-size:2.2rem; "
            f"font-weight:600; color:{ret_color}; margin-top:6px;'>"
            f"{pf_ret:+.2f}%</div>"
            f"<div style='font-size:0.72rem; color:#4a5260; margin-top:4px;'>"
            f"Over the scenario window: {scenario['start']} to {scenario['end']}</div>"
            f"</div>",
            unsafe_allow_html=True
        )

        # Waterfall chart: contribution by asset
        per_asset = impact["per_asset"]
        weights   = sim_holdings.set_index("ticker")["weight"]
        contribs  = {
            t: round(per_asset[t] * weights.get(t, 0), 2)
            for t in per_asset
        }
        contrib_df = pd.DataFrame.from_dict(
            contribs, orient="index", columns=["Contribution (%)"]
        ).sort_values("Contribution (%)")

        colors = ["#f87171" if v < 0 else "#34d399" for v in contrib_df["Contribution (%)"]]
        fig_contrib = go.Figure(go.Bar(
            x=contrib_df["Contribution (%)"],
            y=contrib_df.index,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in contrib_df["Contribution (%)"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=10),
        ))
        fig_contrib.update_layout(
            **CHART_LAYOUT,
            title="Attribution — Return Contribution by Asset",
            height=max(280, len(contrib_df) * 44),
            xaxis_title="Weighted Contribution (%)",
        )
        st.plotly_chart(fig_contrib, use_container_width=True)

    # ── Section 4: Scenario comparison table ─────────────────────────────
    st.markdown("### All-Scenario Portfolio Impact")
    st.markdown(
        "<div style='font-size:0.78rem; color:#5a6370; margin-bottom:12px;'>"
        "Simulated portfolio return across all historical stress scenarios. "
        "Data availability varies — earlier scenarios may have partial coverage."
        "</div>",
        unsafe_allow_html=True
    )

    if st.button("Run All Scenarios", key="run_all_scenarios"):
        rows = []
        prog = st.progress(0, text="Running scenarios…")
        for i, (sname, sdata) in enumerate(SCENARIOS.items()):
            try:
                imp = _portfolio_scenario_impact(sim_holdings, sdata["start"], sdata["end"])
                rows.append({
                    "Scenario":           sname,
                    "Window":             f"{sdata['start']} → {sdata['end']}",
                    "Portfolio Return (%)": imp.get("portfolio_return", "N/A"),
                })
            except Exception:
                rows.append({"Scenario": sname, "Window": "—", "Portfolio Return (%)": "N/A"})
            prog.progress((i + 1) / len(SCENARIOS), text=f"Running: {sname[:40]}…")
        prog.empty()

        all_df = pd.DataFrame(rows).set_index("Scenario")
        st.session_state["all_scenarios_df"] = all_df

    if "all_scenarios_df" in st.session_state:
        all_df = st.session_state["all_scenarios_df"]

        numeric = pd.to_numeric(all_df["Portfolio Return (%)"], errors="coerce")
        all_df["Portfolio Return (%)"] = numeric

        def _ret_color(val):
            try:
                v = float(val)
                if v < -20: return "color: #f87171; font-weight: 600"
                if v < -10: return "color: #fb923c"
                if v <   0: return "color: #fbbf24"
                return "color: #34d399"
            except Exception:
                return ""

        styled_all = all_df.style.applymap(_ret_color, subset=["Portfolio Return (%)"]).format(
            {"Portfolio Return (%)": "{:.2f}"}
        )
        st.dataframe(styled_all, use_container_width=True)

        # Bar chart of scenario returns
        plot_df = all_df.dropna(subset=["Portfolio Return (%)"])
        colors_bar = ["#f87171" if v < 0 else "#34d399"
                      for v in plot_df["Portfolio Return (%)"]]
        fig_all = go.Figure(go.Bar(
            x=[s.split("(")[0].strip() for s in plot_df.index],
            y=plot_df["Portfolio Return (%)"],
            marker_color=colors_bar,
            text=[f"{v:+.1f}%" for v in plot_df["Portfolio Return (%)"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=10),
        ))
        fig_all.add_hline(y=0, line_dash="dot", line_color="#2a3038")
        fig_all.update_layout(
            **CHART_LAYOUT,
            title="Portfolio Simulated Return — All Stress Scenarios",
            height=380,
            yaxis_title="Return (%)",
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_all, use_container_width=True)

    # ── GPT Report ────────────────────────────────────────────────────────
    st.markdown("### AI-Generated Stress Test Report")

    context_parts = [
        f"Scenario: {scenario_name}",
        f"Window: {scenario['start']} to {scenario['end']}",
        f"Context: {scenario['description']}",
    ]
    if not summary_df.empty:
        context_parts.append(f"Benchmark returns:\n{summary_df.to_string()}")
    if impact:
        context_parts.append(f"Portfolio simulated return: {impact.get('portfolio_return', 'N/A')}%")
        context_parts.append(f"Per-asset returns: {impact.get('per_asset', {})}")
    context = "\n\n".join(context_parts)

    if st.button("Generate Stress Test Report", key="stress_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"{context}\n\n"
                "Write a structured stress test report with the following sections:\n"
                "1. RISK SUMMARY — a table-style assessment with ratings "
                "(Severe / Elevated / Moderate / Low) for: Equity Risk, Credit Risk, "
                "Liquidity Risk, Correlation Risk, Portfolio Impact\n"
                "2. CRISIS MECHANICS — explain what drove the drawdown and which factors dominated\n"
                "3. PORTFOLIO ATTRIBUTION — which holdings contributed most to losses and why\n"
                "4. CORRELATION REGIME — how did cross-asset correlations behave vs normal\n"
                "5. RISK MANAGEMENT IMPLICATIONS — 3 specific, actionable recommendations"
            )
        st.session_state["stress_report"] = report

    if "stress_report" in st.session_state:
        st.markdown(
            "<div style='background:#0e1114; border:1px solid #1e2227; border-radius:3px; "
            "padding:20px 24px; margin-top:12px; font-size:0.84rem; line-height:1.7;'>",
            unsafe_allow_html=True
        )
        st.markdown(st.session_state["stress_report"])
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Analyst Chat — Stress Testing"):
        render_section_chat("stress_test", SYSTEM_PROMPT, context)