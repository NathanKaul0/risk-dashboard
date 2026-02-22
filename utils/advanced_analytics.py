"""
advanced_analytics.py
─────────────────────
Professional-grade risk analytics grounded in financial literature.

Methods implemented:
  - Parametric VaR / CVaR (Basel III / FRTB standard)
  - Historical Simulation VaR / CVaR
  - Cornish-Fisher Adjusted VaR (skewness & kurtosis correction)
  - Fama-French 4-Factor OLS Decomposition (FF 1993, Carhart 1997)
  - Rolling Beta & Conditional Correlation (up/down market asymmetry)
  - Volatility Regime Detection via Gaussian HMM (Hamilton 1989)
  - Omega Ratio, Pain Index, Ulcer Index
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from typing import Tuple


# ── 1. Value at Risk ─────────────────────────────────────────────────────────

def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Variance-Covariance (Parametric) VaR.
    Assumes normally distributed returns.
    Source: RiskMetrics Technical Document (JP Morgan, 1996).
    Returns daily VaR as a positive loss figure.
    """
    mu  = returns.mean()
    sig = returns.std()
    z   = stats.norm.ppf(1 - confidence)
    return float(-(mu + z * sig))


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical Simulation VaR.
    Non-parametric: uses the empirical return distribution directly.
    Source: Barone-Adesi, Giannopoulos & Vosper (1999).
    Returns daily VaR as a positive loss figure.
    """
    return float(-np.percentile(returns.dropna(), (1 - confidence) * 100))


def cornish_fisher_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Cornish-Fisher Expansion Adjusted VaR.
    Corrects the normal quantile for skewness (S) and excess kurtosis (K).
    z_cf = z + (z²-1)*S/6 + (z³-3z)*K/24 - (2z³-5z)*S²/36
    Source: Cornish & Fisher (1937); Favre & Galeano (2002) — 'Mean-Modified
    Value-at-Risk Optimization with Hedge Funds', Journal of Alternative Investments.
    Returns daily VaR as a positive loss figure.
    """
    mu  = returns.mean()
    sig = returns.std()
    S   = stats.skew(returns.dropna())
    K   = stats.kurtosis(returns.dropna())   # excess kurtosis
    z   = stats.norm.ppf(1 - confidence)
    z_cf = (z
            + (z**2 - 1) * S / 6
            + (z**3 - 3*z) * K / 24
            - (2*z**3 - 5*z) * S**2 / 36)
    return float(-(mu + z_cf * sig))


def conditional_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Conditional VaR (Expected Shortfall / CVaR).
    Average loss in the worst (1-confidence) fraction of outcomes.
    Coherent risk measure; mandated by Basel III FRTB over VaR.
    Source: Artzner, Delbaen, Eber & Heath (1999) — 'Coherent Measures of Risk',
    Mathematical Finance.
    Returns daily CVaR as a positive loss figure.
    """
    var = historical_var(returns, confidence)
    tail = returns[returns <= -var]
    if tail.empty:
        return var
    return float(-tail.mean())


def var_summary(returns: pd.Series) -> pd.DataFrame:
    """Return a complete VaR/CVaR table at 95% and 99% confidence."""
    rows = []
    for conf in [0.95, 0.99]:
        pvar  = parametric_var(returns, conf)
        hvar  = historical_var(returns, conf)
        cfvar = cornish_fisher_var(returns, conf)
        cvar  = conditional_var(returns, conf)
        ann   = np.sqrt(252)
        rows.append({
            "Confidence":           f"{int(conf*100)}%",
            "Parametric VaR (1d)":  f"{pvar*100:.3f}%",
            "Historical VaR (1d)":  f"{hvar*100:.3f}%",
            "Cornish-Fisher VaR":   f"{cfvar*100:.3f}%",
            "CVaR / ES (1d)":       f"{cvar*100:.3f}%",
            "Ann. Parametric VaR":  f"{pvar*ann*100:.2f}%",
            "Ann. CVaR":            f"{cvar*ann*100:.2f}%",
        })
    return pd.DataFrame(rows).set_index("Confidence")


# ── 2. Distribution Diagnostics ──────────────────────────────────────────────

def distribution_stats(returns: pd.Series) -> dict:
    """
    Compute higher-order moments and normality tests.
    Jarque-Bera test: Jarque & Bera (1987).
    """
    r = returns.dropna()
    jb_stat, jb_p = stats.jarque_bera(r)
    return {
        "Mean (Ann. %)":        round(r.mean() * 252 * 100, 3),
        "Vol (Ann. %)":         round(r.std() * np.sqrt(252) * 100, 3),
        "Skewness":             round(float(stats.skew(r)), 4),
        "Excess Kurtosis":      round(float(stats.kurtosis(r)), 4),
        "Jarque-Bera Stat":     round(jb_stat, 3),
        "JB p-value":           round(jb_p, 4),
        "Normality Rejected":   "Yes" if jb_p < 0.05 else "No",
    }


# ── 3. Factor Decomposition ───────────────────────────────────────────────────

def build_factor_proxies(period: str = "1y") -> pd.DataFrame:
    """
    Construct Fama-French style factor returns from liquid ETF proxies.

    MKT  = SPY daily excess return (over risk-free proxy SHY)
    SMB  = IWM - SPY  (small-cap minus large-cap, size factor)
    HML  = IWD - IWF  (value minus growth, value factor)
    MOM  = MTUM - USMV (momentum minus min-vol, momentum factor)

    Source: Fama & French (1993) — 'Common risk factors in the returns on
    stocks and bonds', Journal of Financial Economics.
    Carhart (1997) — 'On Persistence in Mutual Fund Performance', Journal of Finance.
    """
    from utils.data_fetcher import fetch_prices
    tickers = ["SPY", "IWM", "IWD", "IWF", "MTUM", "USMV", "SHY"]
    prices  = fetch_prices(tickers, period=period)
    rets    = prices.pct_change().dropna()

    factors = pd.DataFrame(index=rets.index)
    if "SHY" in rets.columns and "SPY" in rets.columns:
        factors["MKT"]  = rets["SPY"] - rets["SHY"]
    if "IWM" in rets.columns and "SPY" in rets.columns:
        factors["SMB"]  = rets["IWM"] - rets["SPY"]
    if "IWD" in rets.columns and "IWF" in rets.columns:
        factors["HML"]  = rets["IWD"] - rets["IWF"]
    if "MTUM" in rets.columns and "USMV" in rets.columns:
        factors["MOM"]  = rets["MTUM"] - rets["USMV"]
    if "SHY" in rets.columns:
        factors["RF"]   = rets["SHY"]

    return factors.dropna()


def factor_regression(portfolio_returns: pd.Series,
                       factors: pd.DataFrame) -> dict:
    """
    OLS regression of portfolio excess returns on risk factors.
    Returns betas, t-stats, R², and annualised alpha.

    Model: R_p - R_f = alpha + β_MKT*MKT + β_SMB*SMB + β_HML*HML + β_MOM*MOM + ε

    Source: Fama & French (1993); Carhart (1997).
    """
    rf = factors["RF"] if "RF" in factors.columns else pd.Series(0, index=factors.index)
    factor_cols = [c for c in ["MKT", "SMB", "HML", "MOM"] if c in factors.columns]

    aligned = factors[factor_cols + (["RF"] if "RF" in factors.columns else [])].join(
        portfolio_returns.rename("PORT"), how="inner"
    ).dropna()

    if aligned.empty or len(aligned) < 30:
        return {}

    rf_aligned = aligned["RF"] if "RF" in aligned.columns else 0
    y = aligned["PORT"] - rf_aligned
    X = aligned[factor_cols]
    X_const = np.column_stack([np.ones(len(X)), X.values])

    # OLS: β = (X'X)^{-1} X'y
    try:
        betas, residuals, rank, sv = np.linalg.lstsq(X_const, y.values, rcond=None)
    except np.linalg.LinAlgError:
        return {}

    y_hat    = X_const @ betas
    resid    = y.values - y_hat
    n, k     = len(y), X_const.shape[1]
    s2       = np.dot(resid, resid) / (n - k)
    var_b    = s2 * np.linalg.pinv(X_const.T @ X_const)
    se       = np.sqrt(np.diag(var_b))
    t_stats  = betas / se
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k))

    ss_res   = np.dot(resid, resid)
    ss_tot   = np.dot(y.values - y.values.mean(), y.values - y.values.mean())
    r2       = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    labels = ["Alpha"] + factor_cols
    result = {
        "n_obs":    n,
        "R²":       round(r2, 4),
        "Alpha (Ann. %)": round(float(betas[0]) * 252 * 100, 3),
        "Alpha t-stat":   round(float(t_stats[0]), 3),
        "Alpha p-value":  round(float(p_values[0]), 4),
        "betas": {
            labels[i]: {
                "beta":    round(float(betas[i]), 4),
                "t_stat":  round(float(t_stats[i]), 3),
                "p_value": round(float(p_values[i]), 4),
            }
            for i in range(len(labels))
        },
    }
    return result


def rolling_factor_beta(portfolio_returns: pd.Series,
                         market_returns: pd.Series,
                         window: int = 60) -> pd.Series:
    """
    Rolling OLS beta of portfolio vs market (CAPM beta).
    Window default 60 days (~3 months).
    """
    aligned = pd.DataFrame({"PORT": portfolio_returns, "MKT": market_returns}).dropna()
    betas = []
    dates = []
    for i in range(window, len(aligned)):
        window_data = aligned.iloc[i - window: i]
        x = window_data["MKT"].values
        y = window_data["PORT"].values
        X = np.column_stack([np.ones(len(x)), x])
        try:
            b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            betas.append(b[1])
        except Exception:
            betas.append(np.nan)
        dates.append(aligned.index[i])
    return pd.Series(betas, index=dates, name="Rolling Beta")


# ── 4. Conditional Correlation ────────────────────────────────────────────────

def conditional_correlation(r1: pd.Series, r2: pd.Series,
                              market: pd.Series) -> dict:
    """
    Compute correlation between two return series conditional on market regime.
    Up-market: market return > 0. Down-market: market return <= 0.

    Captures the asymmetry where diversification fails in drawdowns.
    Source: Ang & Chen (2002) — 'Asymmetric correlations of equity portfolios',
    Journal of Financial Economics.
    """
    df = pd.DataFrame({"r1": r1, "r2": r2, "mkt": market}).dropna()
    up   = df[df["mkt"] > 0]
    down = df[df["mkt"] <= 0]
    return {
        "full_sample":  round(float(df["r1"].corr(df["r2"])), 4),
        "up_market":    round(float(up["r1"].corr(up["r2"])), 4)   if len(up) > 5 else None,
        "down_market":  round(float(down["r1"].corr(down["r2"])), 4) if len(down) > 5 else None,
        "n_up":         len(up),
        "n_down":       len(down),
    }


# ── 5. Volatility Regime Detection (Gaussian HMM) ────────────────────────────

def detect_volatility_regimes(returns: pd.Series,
                               n_states: int = 2,
                               n_iter: int = 100) -> pd.Series:
    """
    Two-state Hidden Markov Model on daily returns to detect
    low-volatility (normal) vs high-volatility (stress) regimes.

    Implemented via Expectation-Maximisation (Baum-Welch).
    Each state is modelled as a univariate Gaussian N(μ_k, σ_k²).

    Source: Hamilton (1989) — 'A new approach to the economic analysis of
    nonstationary time series and the business cycle', Econometrica.
    Also: Ang & Bekaert (2002) — 'Regime Switches in Interest Rates',
    Journal of Business & Economic Statistics.

    Returns a Series of regime labels (0 = low vol, 1 = high vol)
    aligned with the input index.
    """
    r = returns.dropna().values.reshape(-1, 1)
    n = len(r)

    # Initialise parameters
    np.random.seed(42)
    mu    = np.array([r.mean() + 0.001, r.mean() - 0.001])
    sigma = np.array([r.std() * 0.7,   r.std() * 1.4])
    pi    = np.array([0.7, 0.3])        # initial state probs
    A     = np.array([[0.97, 0.03],     # transition matrix
                      [0.05, 0.95]])

    def gauss_pdf(x, m, s):
        return stats.norm.pdf(x.ravel(), m, max(s, 1e-8))

    for _ in range(n_iter):
        # ── E-step: forward-backward ──────────────────────────────────────
        B = np.column_stack([gauss_pdf(r, mu[k], sigma[k]) for k in range(n_states)])
        B = np.clip(B, 1e-300, None)

        # Forward pass
        alpha = np.zeros((n, n_states))
        alpha[0] = pi * B[0]
        alpha[0] /= alpha[0].sum() + 1e-300
        for t in range(1, n):
            alpha[t] = (alpha[t-1] @ A) * B[t]
            s = alpha[t].sum()
            alpha[t] /= s + 1e-300

        # Backward pass
        beta = np.zeros((n, n_states))
        beta[-1] = 1.0
        for t in range(n - 2, -1, -1):
            beta[t] = A @ (B[t+1] * beta[t+1])
            s = beta[t].sum()
            beta[t] /= s + 1e-300

        # Posterior state probabilities (gamma)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

        # Xi: joint posterior for transitions
        xi = np.zeros((n - 1, n_states, n_states))
        for t in range(n - 1):
            xi[t] = (alpha[t][:, None] * A * B[t+1][None, :] * beta[t+1][None, :])
            xi[t] /= xi[t].sum() + 1e-300

        # ── M-step: re-estimate parameters ───────────────────────────────
        pi    = gamma[0] / gamma[0].sum()
        A     = xi.sum(axis=0) / xi.sum(axis=0).sum(axis=1, keepdims=True).clip(1e-300)
        for k in range(n_states):
            g = gamma[:, k]
            mu[k]    = (g * r.ravel()).sum() / (g.sum() + 1e-300)
            sigma[k] = np.sqrt((g * (r.ravel() - mu[k])**2).sum() / (g.sum() + 1e-300))
            sigma[k] = max(sigma[k], 1e-8)

    # Assign state labels: 0 = low vol, 1 = high vol
    labels = gamma.argmax(axis=1)
    # Ensure state 0 is always the low-vol state
    if sigma[0] > sigma[1]:
        labels = 1 - labels

    regime_series = pd.Series(labels, index=returns.dropna().index, name="Regime")
    return regime_series, mu, sigma, gamma


def regime_statistics(returns: pd.Series,
                       regimes: pd.Series) -> pd.DataFrame:
    """Summary statistics for each detected regime."""
    rows = []
    names = {0: "Low Volatility (Normal)", 1: "High Volatility (Stress)"}
    for state in [0, 1]:
        mask = regimes == state
        r    = returns[mask].dropna()
        if len(r) < 2:
            continue
        rows.append({
            "Regime":          names.get(state, f"State {state}"),
            "Days":            len(r),
            "% of Period":     f"{len(r)/len(regimes)*100:.1f}%",
            "Ann. Return (%)": round(r.mean() * 252 * 100, 2),
            "Ann. Vol (%)":    round(r.std() * np.sqrt(252) * 100, 2),
            "Sharpe":          round((r.mean() / r.std()) * np.sqrt(252), 3) if r.std() > 0 else 0,
            "Max DD (%)":      round(float((r.cumsum() - r.cumsum().cummax()).min()) * 100, 2),
        })
    return pd.DataFrame(rows).set_index("Regime")


# ── 6. Additional Risk Ratios ─────────────────────────────────────────────────

def omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    """
    Omega ratio: probability-weighted ratio of gains to losses above threshold.
    Source: Keating & Shadwick (2002) — 'A Universal Performance Measure',
    Journal of Performance Measurement.
    """
    gains  = returns[returns > threshold] - threshold
    losses = threshold - returns[returns <= threshold]
    if losses.sum() == 0:
        return np.inf
    return float(gains.sum() / losses.sum())


def ulcer_index(prices: pd.Series) -> float:
    """
    Ulcer Index: RMS of drawdowns. Penalises depth AND duration of drawdowns.
    Source: Martin & McCann (1987) — 'The Investor's Guide to Fidelity Funds'.
    """
    roll_max = prices.cummax()
    dd_pct   = (prices - roll_max) / roll_max * 100
    return float(np.sqrt((dd_pct**2).mean()))


def pain_index(prices: pd.Series) -> float:
    """
    Pain Index: mean of all drawdown values (depth × duration).
    Source: Zephyr Associates (2006).
    """
    roll_max = prices.cummax()
    dd_pct   = (prices - roll_max) / roll_max * 100
    return float(dd_pct.mean())


def serenity_ratio(returns: pd.Series, prices: pd.Series) -> float:
    """
    Serenity Ratio: annualised return divided by Ulcer Index.
    Higher is better. Rewards smooth compounding.
    """
    ann_ret = returns.mean() * 252
    ui      = ulcer_index(prices)
    return float(ann_ret / ui) if ui != 0 else 0.0


def comprehensive_ratios(returns: pd.Series, prices: pd.Series,
                          rf: float = 0.05) -> dict:
    """All ratio metrics in one dict."""
    daily_rf = rf / 252
    excess   = returns - daily_rf
    ann      = np.sqrt(252)
    downside = excess[excess < 0].std()

    return {
        "Sharpe Ratio":         round((excess.mean() / excess.std()) * ann, 3) if excess.std() > 0 else 0,
        "Sortino Ratio":        round((excess.mean() / downside) * ann, 3) if downside > 0 else 0,
        "Omega Ratio":          round(omega_ratio(returns), 3),
        "Ulcer Index":          round(ulcer_index(prices), 4),
        "Pain Index (%)":       round(pain_index(prices), 4),
        "Serenity Ratio":       round(serenity_ratio(returns, prices), 4),
        "Skewness":             round(float(stats.skew(returns.dropna())), 4),
        "Excess Kurtosis":      round(float(stats.kurtosis(returns.dropna())), 4),
    }