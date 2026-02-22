import yfinance as yf
import pandas as pd
import requests
from datetime import datetime, timedelta

# ── Default benchmark tickers per asset class ──────────────────────────────
EQUITY_BENCHMARKS   = ["SPY", "QQQ", "IWM", "VGK", "EEM"]
FIXED_INCOME_BENCHMARKS = ["AGG", "BND", "LQD", "HYG", "TLT", "SHY"]
CRYPTO_BENCHMARKS   = ["BTC-USD", "ETH-USD", "SOL-USD"]
COMMODITY_BENCHMARKS = ["GLD", "SLV", "USO", "DBA"]
MACRO_TICKERS       = {"DXY": "DX-Y.NYB", "VIX": "^VIX", "10Y": "^TNX", "2Y": "^IRX"}

def fetch_prices(tickers: list, period: str = "1y") -> pd.DataFrame:
    """Return adjusted close prices for a list of tickers."""
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]] if "Close" in data.columns else data
    return prices.dropna(how="all")

def fetch_single(ticker: str, period: str = "1y") -> pd.Series:
    df = fetch_prices([ticker], period=period)
    if ticker in df.columns:
        return df[ticker].dropna()
    return df.iloc[:, 0].dropna()

def fetch_macro() -> dict:
    """Fetch macro indicator last values."""
    result = {}
    for label, ticker in MACRO_TICKERS.items():
        try:
            s = fetch_single(ticker, period="5d")
            result[label] = round(float(s.iloc[-1]), 4)
        except Exception:
            result[label] = None
    return result

def parse_holdings_csv(uploaded_file) -> pd.DataFrame:
    """
    Expect CSV with columns: ticker, weight (0-1 or 0-100), asset_class (optional).
    Returns normalised DataFrame.
    """
    df = pd.read_csv(uploaded_file)
    df.columns = [c.strip().lower() for c in df.columns]
    if "ticker" not in df.columns:
        raise ValueError("CSV must contain a 'ticker' column.")
    if "weight" not in df.columns:
        df["weight"] = 1.0 / len(df)
    df["weight"] = df["weight"].astype(float)
    if df["weight"].max() > 1.5:          # assume percentages
        df["weight"] /= 100.0
    df["weight"] /= df["weight"].sum()    # normalise to 1
    if "asset_class" not in df.columns:
        df["asset_class"] = "Unknown"
    return df[["ticker", "weight", "asset_class"]]

def build_portfolio_series(holdings: pd.DataFrame, period: str = "1y") -> pd.Series:
    """Weighted portfolio price index (rebased to 100)."""
    tickers = holdings["ticker"].tolist()
    prices = fetch_prices(tickers, period=period)
    # align
    prices = prices[[t for t in tickers if t in prices.columns]].dropna()
    rebased = prices / prices.iloc[0] * 100
    weights = holdings.set_index("ticker")["weight"]
    weighted = rebased.multiply(weights, axis=1)
    return weighted.sum(axis=1)