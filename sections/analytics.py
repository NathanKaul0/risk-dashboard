"""
sections/analytics.py
─────────────────────
Deep risk analytics tab: VaR/CVaR, factor decomposition,
regime detection, tail risk diagnostics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats

from utils.data_fetcher import (
    EQUITY_BENCHMARKS, fetch_prices, fetch_single, build_portfolio_series
)
from utils.risk_metrics import compute_returns
from utils.advanced_analytics import (
    var_summary, distribution_stats, cornish_fisher_var,
    historical_var, conditional_var, parametric_var,
    build_factor_proxies, factor_regression, rolling_factor_beta,
    conditional_correlation, detect_volatility_regimes, regime_statistics,
    comprehensive_ratios, omega_ratio, ulcer_index,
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

SYSTEM_PROMPT = """You are a quantitative risk researcher at a top-tier asset manager.
You interpret advanced risk analytics including VaR/CVaR, factor exposures, volatility
regime classifications, and tail risk statistics. You cite relevant academic literature
when appropriate (Fama-French, Basel III, Hamilton HMM, Cornish-Fisher). Be precise,
technically rigorous, and actionable. Reference specific numbers from the data provided.

When generating a report, always begin with a RISK SUMMARY block that rates the following
dimensions as Severe / Elevated / Moderate / Low: Tail Risk, Factor Concentration,
Regime Risk, Distribution Risk (non-normality). End with KEY RISKS: a numbered list of
3-5 specific, actionable risk management recommendations."""


def _section_header(title: str, subtitle: str = ""):
    st.markdown(
        f"<div style='margin:28px 0 8px 0;'>"
        f"<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
        f"color:#4a90d9; text-transform:uppercase; letter-spacing:0.9px;'>{title}</div>"
        f"{'<div style=font-size:0.78rem;color:#5a6370;margin-top:3px;>' + subtitle + '</div>' if subtitle else ''}"
        f"</div>",
        unsafe_allow_html=True
    )


def _literature_note(text: str):
    st.markdown(
        f"<div style='background:#0a0c0f; border-left:2px solid #2a3a4a; "
        f"padding:8px 14px; margin:8px 0 16px 0; font-size:0.72rem; "
        f"color:#4a5260; font-family:IBM Plex Mono,monospace; line-height:1.5;'>"
        f"{text}</div>",
        unsafe_allow_html=True
    )


def render(holdings: pd.DataFrame | None):
    st.markdown("## Advanced Risk Analytics")
    st.markdown(
        "<div style='font-size:0.8rem; color:#5a6370; margin-bottom:20px; line-height:1.6;'>"
        "Quantitative risk decomposition using methods from academic and industry literature. "
        "Select an asset or upload a portfolio to begin."
        "</div>",
        unsafe_allow_html=True
    )

    # ── Asset / period selection ──────────────────────────────────────────
    col1, col2 = st.columns([2, 1])
    with col1:
        if holdings is not None:
            ticker_options = ["Portfolio"] + holdings["ticker"].tolist()
        else:
            ticker_options = ["SPY", "QQQ", "AGG", "TLT", "BTC-USD", "GLD"]
        selected = st.selectbox("Select Asset", ticker_options, key="analytics_asset")
    with col2:
        period = st.select_slider(
            "Lookback", ["1y", "2y", "3y", "5y"], value="2y", key="analytics_period"
        )

    rf = st.session_state.get("rf_rate", 0.05)

    # ── Fetch returns ─────────────────────────────────────────────────────
    with st.spinner("Loading data…"):
        try:
            if selected == "Portfolio" and holdings is not None:
                prices = build_portfolio_series(holdings, period=period)
                prices.name = "Portfolio"
            else:
                prices = fetch_single(selected, period=period)
            returns = compute_returns(prices).dropna()
        except Exception as e:
            st.error(f"Data error: {e}")
            return

    if len(returns) < 60:
        st.warning("Insufficient data for analytics — select a longer lookback period.")
        return

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 1 — RETURN DISTRIBUTION & TAIL RISK
    # ════════════════════════════════════════════════════════════════════════
    _section_header(
        "Return Distribution & Tail Risk",
        "Higher-order moments, normality testing, and VaR/CVaR estimates"
    )
    _literature_note(
        "Normality test: Jarque-Bera (1987). VaR methods: RiskMetrics (1996), "
        "Barone-Adesi et al. (1999). Cornish-Fisher adjustment: Favre & Galeano (2002), "
        "J. Alternative Investments. CVaR / Expected Shortfall: Artzner et al. (1999), "
        "Mathematical Finance — mandated by Basel III FRTB over plain VaR."
    )

    dist = distribution_stats(returns)
    col_d1, col_d2, col_d3, col_d4 = st.columns(4)
    col_d1.metric("Skewness",        f"{dist['Skewness']:.4f}")
    col_d2.metric("Excess Kurtosis", f"{dist['Excess Kurtosis']:.4f}")
    col_d3.metric("JB p-value",      f"{dist['JB p-value']:.4f}")
    col_d4.metric("Normal?",         "No" if dist["Normality Rejected"] == "Yes" else "Yes")

    # Return distribution histogram with fitted normal overlay
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=returns * 100,
        nbinsx=80,
        name="Empirical",
        marker_color="#4a90d9",
        opacity=0.6,
        histnorm="probability density",
    ))
    x_range = np.linspace(returns.min() * 100, returns.max() * 100, 300)
    normal_pdf = stats.norm.pdf(x_range, returns.mean() * 100, returns.std() * 100)
    fig_dist.add_trace(go.Scatter(
        x=x_range, y=normal_pdf,
        name="Normal Fit",
        line=dict(color="#f59e0b", width=1.5, dash="dash"),
    ))
    # Mark VaR levels
    for conf, color in [(0.95, "#fb923c"), (0.99, "#f87171")]:
        cf_var = cornish_fisher_var(returns, conf) * 100
        fig_dist.add_vline(
            x=-cf_var,
            line_dash="dot",
            line_color=color,
            annotation_text=f"CF-VaR {int(conf*100)}%",
            annotation_font_size=10,
        )
    fig_dist.update_layout(
        **CHART_LAYOUT,
        title="Return Distribution — Empirical vs Normal",
        xaxis_title="Daily Return (%)",
        yaxis_title="Density",
        height=340,
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # QQ Plot
    theoretical_q = np.linspace(0.01, 0.99, len(returns))
    theoretical_quantiles = stats.norm.ppf(theoretical_q,
                                            loc=returns.mean(),
                                            scale=returns.std()) * 100
    empirical_quantiles = np.sort(returns.values) * 100
    fig_qq = go.Figure()
    fig_qq.add_trace(go.Scatter(
        x=theoretical_quantiles,
        y=empirical_quantiles,
        mode="markers",
        marker=dict(size=3, color="#4a90d9", opacity=0.5),
        name="Return Quantiles",
    ))
    mn = min(theoretical_quantiles.min(), empirical_quantiles.min())
    mx = max(theoretical_quantiles.max(), empirical_quantiles.max())
    fig_qq.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode="lines",
        line=dict(color="#f59e0b", dash="dash", width=1),
        name="Normal Reference",
    ))
    fig_qq.update_layout(
        **CHART_LAYOUT,
        title="Q-Q Plot vs Normal Distribution",
        xaxis_title="Theoretical Quantiles (%)",
        yaxis_title="Empirical Quantiles (%)",
        height=300,
    )
    st.plotly_chart(fig_qq, use_container_width=True)

    # VaR/CVaR table
    _section_header("VaR / CVaR Summary Table")
    var_df = var_summary(returns)
    st.dataframe(var_df, use_container_width=True)

    st.markdown(
        "<div style='font-size:0.72rem; color:#4a5260; margin-top:8px; line-height:1.5;'>"
        "Cornish-Fisher VaR adjusts the normal quantile for non-zero skewness and excess kurtosis, "
        "producing more accurate tail estimates for fat-tailed return distributions. "
        "CVaR (Expected Shortfall) measures the average loss beyond the VaR threshold — "
        "a coherent risk measure that captures tail shape, unlike plain VaR."
        "</div>",
        unsafe_allow_html=True
    )

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 2 — COMPREHENSIVE RISK RATIOS
    # ════════════════════════════════════════════════════════════════════════
    _section_header(
        "Risk-Adjusted Performance Ratios",
        "Beyond Sharpe: Omega, Ulcer Index, Pain Index, Serenity"
    )
    _literature_note(
        "Omega Ratio: Keating & Shadwick (2002), J. Performance Measurement — "
        "captures full return distribution, not just variance. "
        "Ulcer Index: Martin & McCann (1987) — penalises drawdown depth AND duration. "
        "Sortino Ratio: Sortino & Price (1994) — downside deviation only."
    )

    ratios = comprehensive_ratios(returns, prices, rf=rf)
    cols = st.columns(4)
    ratio_items = list(ratios.items())
    for i, (k, v) in enumerate(ratio_items):
        cols[i % 4].metric(k, str(v))

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 3 — FACTOR DECOMPOSITION
    # ════════════════════════════════════════════════════════════════════════
    _section_header(
        "Fama-French 4-Factor Decomposition",
        "OLS attribution: alpha, market beta, size (SMB), value (HML), momentum (MOM)"
    )
    _literature_note(
        "Fama & French (1993) — 'Common risk factors in the returns on stocks and bonds', "
        "J. Financial Economics. Carhart (1997) — 'On Persistence in Mutual Fund Performance', "
        "J. Finance. Factor proxies: MKT=SPY-SHY, SMB=IWM-SPY, HML=IWD-IWF, MOM=MTUM-USMV."
    )

    with st.spinner("Running factor regression…"):
        try:
            factors = build_factor_proxies(period=period)
            factor_result = factor_regression(returns, factors)
        except Exception as e:
            factor_result = {}
            st.warning(f"Factor data unavailable: {e}")

    if factor_result:
        # Alpha callout
        alpha = factor_result["Alpha (Ann. %)"]
        alpha_p = factor_result["Alpha p-value"]
        alpha_sig = alpha_p < 0.05
        alpha_color = "#34d399" if alpha > 0 else "#f87171"
        sig_label = "statistically significant (p<0.05)" if alpha_sig else "not statistically significant"

        st.markdown(
            f"<div style='background:#0e1114; border:1px solid #1e2227; "
            f"border-left:3px solid {alpha_color}; border-radius:3px; "
            f"padding:16px 20px; margin:12px 0;'>"
            f"<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
            f"color:#4a5260; text-transform:uppercase; letter-spacing:0.8px;'>Jensen's Alpha</div>"
            f"<div style='font-family:IBM Plex Mono,monospace; font-size:1.8rem; "
            f"font-weight:600; color:{alpha_color};'>{alpha:+.2f}%</div>"
            f"<div style='font-size:0.75rem; color:#5a6370; margin-top:4px;'>"
            f"Annualised | t-stat: {factor_result['Alpha t-stat']:.3f} | "
            f"p-value: {alpha_p:.4f} | {sig_label} | R²: {factor_result['R²']:.4f}"
            f"</div></div>",
            unsafe_allow_html=True
        )

        # Factor betas table
        betas_data = factor_result["betas"]
        factor_labels = [k for k in betas_data if k != "Alpha"]
        beta_rows = []
        for label in factor_labels:
            b = betas_data[label]
            beta_rows.append({
                "Factor":    label,
                "Beta":      b["beta"],
                "t-stat":    b["t_stat"],
                "p-value":   b["p_value"],
                "Sig.":      "***" if b["p_value"] < 0.01 else "**" if b["p_value"] < 0.05 else "*" if b["p_value"] < 0.1 else "",
            })
        beta_df = pd.DataFrame(beta_rows).set_index("Factor")

        def _beta_color(val):
            try:
                v = float(val)
                if abs(v) > 2.0: return "color: #f87171"
                if abs(v) > 1.5: return "color: #fb923c"
                return ""
            except Exception:
                return ""

        st.markdown("#### Factor Loadings")
        st.dataframe(
            beta_df.style
                .applymap(_beta_color, subset=["t-stat"])
                .format({"Beta": "{:.4f}", "t-stat": "{:.3f}", "p-value": "{:.4f}"}),
            use_container_width=True
        )

        # Factor beta bar chart
        fig_betas = go.Figure(go.Bar(
            x=factor_labels,
            y=[betas_data[k]["beta"] for k in factor_labels],
            marker_color=["#4a90d9" if betas_data[k]["beta"] >= 0 else "#f87171"
                          for k in factor_labels],
            text=[f"{betas_data[k]['beta']:+.3f}" for k in factor_labels],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=11),
        ))
        fig_betas.add_hline(y=0, line_dash="dot", line_color="#2a3038")
        fig_betas.update_layout(
            **CHART_LAYOUT,
            title="Factor Exposures (Beta Coefficients)",
            yaxis_title="Beta",
            height=300,
        )
        st.plotly_chart(fig_betas, use_container_width=True)

    # Rolling beta vs SPY
    _section_header("Rolling 60-Day CAPM Beta", "Time-varying market sensitivity")
    with st.spinner("Computing rolling beta…"):
        try:
            spy_returns = compute_returns(fetch_single("SPY", period=period)).dropna()
            roll_beta = rolling_factor_beta(returns, spy_returns, window=60)
            fig_rb = go.Figure()
            fig_rb.add_trace(go.Scatter(
                x=roll_beta.index, y=roll_beta,
                name="Rolling Beta (60d)",
                line=dict(color="#4a90d9", width=1.5),
            ))
            fig_rb.add_hline(y=1.0, line_dash="dash", line_color="#5a6370",
                             annotation_text="Beta = 1")
            fig_rb.add_hline(y=0.0, line_dash="dot", line_color="#2a3038")
            fig_rb.update_layout(
                **CHART_LAYOUT,
                title="Rolling 60-Day Beta vs SPY",
                yaxis_title="Beta",
                height=300,
            )
            st.plotly_chart(fig_rb, use_container_width=True)
        except Exception as e:
            st.warning(f"Rolling beta unavailable: {e}")

    # Conditional correlation (asset vs SPY)
    if selected != "SPY":
        _section_header(
            "Conditional Correlation vs S&P 500",
            "Up-market vs down-market asymmetry (Ang & Chen, 2002)"
        )
        _literature_note(
            "Ang & Chen (2002) — 'Asymmetric correlations of equity portfolios', "
            "J. Financial Economics. Down-market correlation systematically exceeds "
            "up-market correlation for most risky assets, undermining naive diversification."
        )
        try:
            cc = conditional_correlation(returns, spy_returns, spy_returns)
            c1, c2, c3 = st.columns(3)
            c1.metric("Full Sample Corr.", f"{cc['full_sample']:.4f}")
            c2.metric("Up-Market Corr.",   f"{cc['up_market']:.4f}"   if cc['up_market'] else "N/A")
            c3.metric("Down-Market Corr.", f"{cc['down_market']:.4f}" if cc['down_market'] else "N/A")
            if cc["up_market"] and cc["down_market"]:
                asym = cc["down_market"] - cc["up_market"]
                asym_color = "#f87171" if asym > 0.1 else "#fbbf24" if asym > 0.05 else "#34d399"
                st.markdown(
                    f"<div style='font-size:0.78rem; color:{asym_color}; "
                    f"font-family:IBM Plex Mono,monospace; margin-top:8px;'>"
                    f"Correlation asymmetry (down - up): {asym:+.4f} — "
                    f"{'Significant tail correlation increase in down markets.' if asym > 0.1 else 'Moderate asymmetry.' if asym > 0.05 else 'Low asymmetry.'}"
                    f"</div>",
                    unsafe_allow_html=True
                )
        except Exception as e:
            st.warning(f"Conditional correlation unavailable: {e}")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 4 — VOLATILITY REGIME DETECTION
    # ════════════════════════════════════════════════════════════════════════
    _section_header(
        "Volatility Regime Detection — Gaussian HMM",
        "Two-state Hidden Markov Model: low-vol (normal) vs high-vol (stress)"
    )
    _literature_note(
        "Hamilton (1989) — 'A new approach to the economic analysis of nonstationary "
        "time series and the business cycle', Econometrica 57(2). "
        "Ang & Bekaert (2002) — 'Regime Switches in Interest Rates', "
        "J. Business & Economic Statistics. Estimated via Expectation-Maximisation (Baum-Welch)."
    )

    with st.spinner("Fitting HMM regime model…"):
        try:
            regimes, mu_states, sigma_states, gamma = detect_volatility_regimes(returns)

            # Align regimes with prices for plotting
            prices_aligned = prices[prices.index.isin(regimes.index)]
            regime_stats_df = regime_statistics(returns, regimes)

            # Price chart with regime shading
            fig_regime = go.Figure()
            fig_regime.add_trace(go.Scatter(
                x=prices_aligned.index,
                y=prices_aligned / prices_aligned.iloc[0] * 100,
                name=selected,
                line=dict(color="#c8d0d8", width=1.5),
                zorder=2,
            ))

            # Shade high-vol (stress) periods
            stress_mask = regimes == 1
            in_stress = False
            stress_start = None
            for date, is_stress in stress_mask.items():
                if is_stress and not in_stress:
                    stress_start = date
                    in_stress = True
                elif not is_stress and in_stress:
                    fig_regime.add_vrect(
                        x0=stress_start, x1=date,
                        fillcolor="#f87171", opacity=0.12,
                        layer="below", line_width=0,
                    )
                    in_stress = False
            if in_stress:
                fig_regime.add_vrect(
                    x0=stress_start, x1=regimes.index[-1],
                    fillcolor="#f87171", opacity=0.12,
                    layer="below", line_width=0,
                )

            fig_regime.update_layout(
                **CHART_LAYOUT,
                title="Price (rebased 100) with Stress Regime Shading",
                yaxis_title="Rebased Price",
                height=380,
            )
            st.plotly_chart(fig_regime, use_container_width=True)

            # Regime probability chart
            stress_prob = pd.Series(gamma[:, 1], index=returns.dropna().index)
            fig_prob = go.Figure()
            fig_prob.add_trace(go.Scatter(
                x=stress_prob.index,
                y=stress_prob,
                fill="tozeroy",
                name="P(Stress Regime)",
                line=dict(color="#f87171", width=1),
                fillcolor="rgba(248,113,113,0.2)",
            ))
            fig_prob.add_hline(y=0.5, line_dash="dash", line_color="#5a6370",
                               annotation_text="50% threshold")
            fig_prob.update_layout(
                **CHART_LAYOUT,
                title="Probability of Stress Regime (HMM Posterior)",
                yaxis_title="P(Stress)",
                yaxis=dict(range=[0, 1], gridcolor="#1e2227"),
                height=250,
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            # Regime statistics table
            st.markdown("#### Regime Statistics")
            st.dataframe(
                regime_stats_df.style
                    .background_gradient(subset=["Ann. Vol (%)"], cmap="RdYlGn_r")
                    .format("{:.2f}", subset=["Ann. Return (%)", "Ann. Vol (%)",
                                               "Sharpe", "Max DD (%)"]),
                use_container_width=True
            )

            # State parameter summary
            st.markdown(
                f"<div style='font-family:IBM Plex Mono,monospace; font-size:0.72rem; "
                f"color:#5a6370; margin-top:8px;'>"
                f"HMM estimated state parameters &nbsp;|&nbsp; "
                f"Low-vol: μ={mu_states[0]*100:.3f}%, σ={sigma_states[0]*100:.3f}% daily &nbsp;|&nbsp; "
                f"High-vol: μ={mu_states[1]*100:.3f}%, σ={sigma_states[1]*100:.3f}% daily"
                f"</div>",
                unsafe_allow_html=True
            )

        except Exception as e:
            st.warning(f"Regime detection failed: {e}")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 5 — GPT REPORT
    # ════════════════════════════════════════════════════════════════════════
    _section_header("AI-Generated Quantitative Risk Report")

    context_parts = [f"Asset: {selected}", f"Period: {period}", f"Observations: {len(returns)}"]
    context_parts.append(f"Distribution stats:\n{pd.Series(dist).to_string()}")
    if factor_result:
        context_parts.append(
            f"Factor regression — Alpha: {factor_result['Alpha (Ann. %)']:.2f}% "
            f"(p={factor_result['Alpha p-value']:.4f}), R²={factor_result['R²']:.4f}"
        )
        for fac, vals in factor_result["betas"].items():
            if fac != "Alpha":
                context_parts.append(f"  {fac} beta: {vals['beta']:.4f} (t={vals['t_stat']:.3f})")
    context_parts.append(f"Comprehensive ratios:\n{pd.Series(ratios).to_string()}")
    try:
        context_parts.append(f"VaR table:\n{var_df.to_string()}")
    except Exception:
        pass
    context = "\n\n".join(context_parts)

    if st.button("Generate Quantitative Risk Report", key="analytics_report_btn"):
        with st.spinner("Generating report…"):
            report = generate_report(
                SYSTEM_PROMPT,
                f"{context}\n\nWrite a structured quantitative risk report covering:\n"
                "1. RISK SUMMARY — rate Tail Risk, Factor Concentration, Regime Risk, "
                "Distribution Risk as Severe/Elevated/Moderate/Low\n"
                "2. TAIL RISK ANALYSIS — interpret the VaR/CVaR figures, Cornish-Fisher "
                "adjustment vs parametric, and what the skewness/kurtosis implies\n"
                "3. FACTOR ATTRIBUTION — interpret the alpha, R², and significant factor "
                "betas; what drives this asset's returns\n"
                "4. REGIME ANALYSIS — characterise the detected stress periods and "
                "what the current regime probability implies\n"
                "5. KEY RISKS — 3-5 specific, actionable risk management recommendations"
            )
        st.session_state["analytics_report"] = report

    if "analytics_report" in st.session_state:
        st.markdown(
            "<div style='background:#0e1114; border:1px solid #1e2227; border-radius:3px; "
            "padding:20px 24px; margin-top:12px; font-size:0.84rem; line-height:1.75;'>",
            unsafe_allow_html=True
        )
        st.markdown(st.session_state["analytics_report"])
        st.markdown("</div>", unsafe_allow_html=True)
        from utils.report_exporter import render_download_button
        render_download_button(
            f"Quantitative Analytics — {selected}",
            st.session_state["analytics_report"],
            context,
            key="analytics_export"
        )

    with st.expander("Analyst Chat — Quantitative Risk"):
        render_section_chat("analytics", SYSTEM_PROMPT, context)