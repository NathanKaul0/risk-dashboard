import numpy as np
import pandas as pd

def compute_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()

def sharpe_ratio(returns: pd.Series, rf: float = 0.05) -> float:
    daily_rf = rf / 252
    excess = returns - daily_rf
    if excess.std() == 0:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(252))

def sortino_ratio(returns: pd.Series, rf: float = 0.05) -> float:
    daily_rf = rf / 252
    excess = returns - daily_rf
    downside = excess[excess < 0].std()
    if downside == 0:
        return 0.0
    return float((excess.mean() / downside) * np.sqrt(252))

def max_drawdown(prices: pd.Series) -> float:
    roll_max = prices.cummax()
    drawdown = (prices - roll_max) / roll_max
    return float(drawdown.min())

def drawdown_series(prices: pd.Series) -> pd.Series:
    roll_max = prices.cummax()
    return (prices - roll_max) / roll_max

def calmar_ratio(prices: pd.Series) -> float:
    returns = compute_returns(prices)
    ann_return = float((1 + returns.mean()) ** 252 - 1)
    mdd = abs(max_drawdown(prices))
    if mdd == 0:
        return 0.0
    return ann_return / mdd

def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(252))

def annualized_return(returns: pd.Series) -> float:
    return float((1 + returns.mean()) ** 252 - 1)

def build_metrics_dict(ticker: str, prices: pd.Series) -> dict:
    returns = compute_returns(prices)
    return {
        "ticker": ticker,
        "ann_return": round(annualized_return(returns) * 100, 2),
        "ann_vol": round(annualized_volatility(returns) * 100, 2),
        "sharpe": round(sharpe_ratio(returns), 3),
        "sortino": round(sortino_ratio(returns), 3),
        "max_drawdown": round(max_drawdown(prices) * 100, 2),
        "calmar": round(calmar_ratio(prices), 3),
    }