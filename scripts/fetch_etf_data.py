"""
scripts/fetch_etf_data.py

Downloads real historical weekly ETF adjusted-close prices and returns
plus CBOE VIX via yfinance and saves an offline CSV bundle in data/.

Tickers:
  - VTI  : Vanguard Total Stock Market ETF (US Equity)
  - VXUS : Vanguard Total International Stock ETF (Intl Equity)
  - BND  : Vanguard Total Bond Market ETF (Taxable Core Bonds)
  - MUB  : iShares National Muni Bond ETF (Tax-Exempt Municipal Bonds)
  - BIL  : SPDR Bloomberg 1-3 Month T-Bill ETF (Cash / T-Bills)
  - ^VIX : CBOE Volatility Index (Market Stress Indicator)

Usage:
    python scripts/fetch_etf_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


ETF_TICKERS = ["VTI", "VXUS", "BND", "MUB", "BIL"]
VOL_TICKER = "^VIX"
START_DATE = "2018-01-01"
END_DATE = "2025-12-31"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_CSV = DATA_DIR / "etf_weekly_market.csv"


def fetch_and_bundle() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_tickers = ETF_TICKERS + [VOL_TICKER]
    print(f"Downloading {all_tickers} from {START_DATE} to {END_DATE} via yfinance...")

    raw = yf.download(
        tickers=all_tickers,
        start=START_DATE,
        end=END_DATE,
        interval="1wk",
        auto_adjust=True,
        progress=False,
    )

    if raw.empty:
        raise RuntimeError("yfinance returned an empty DataFrame.")

    # Handle both MultiIndex columns and flat columns across yfinance versions
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw.copy()

    close = close[all_tickers].dropna()
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()

    # Compute weekly simple returns for the 5 investable ETFs
    returns = close[ETF_TICKERS].pct_change().dropna()
    vix = close.loc[returns.index, VOL_TICKER]

    # Build clean table with prices, returns, VIX, and rolling 60/40 drawdown
    df = pd.DataFrame(index=returns.index)
    df.index.name = "date"
    for t in ETF_TICKERS:
        df[f"{t}_ret"] = returns[t].astype(float)
    df["VIX"] = vix.astype(float)

    # Reference 60/40 portfolio (42% VTI, 18% VXUS, 40% BND) cumulative wealth & drawdown
    ret_60_40 = 0.42 * df["VTI_ret"] + 0.18 * df["VXUS_ret"] + 0.40 * df["BND_ret"]
    wealth_60_40 = (1.0 + ret_60_40).cumprod()
    peak_60_40 = wealth_60_40.cummax()
    df["dd_60_40"] = (wealth_60_40 / peak_60_40) - 1.0

    # Reference US equity (VTI) drawdown
    wealth_vti = (1.0 + df["VTI_ret"]).cumprod()
    df["dd_vti"] = (wealth_vti / wealth_vti.cummax()) - 1.0

    df.to_csv(OUTPUT_CSV, float_format="%.8f")

    print(
        f"Saved {len(df)} weekly rows ({df.index.min().date()} -> {df.index.max().date()}) "
        f"to {OUTPUT_CSV}"
    )
    print(
        f"VTI max DD: {df['dd_vti'].min():.1%}, "
        f"60/40 max DD: {df['dd_60_40'].min():.1%}, "
        f"Max VIX: {df['VIX'].max():.2f}"
    )
    return df


if __name__ == "__main__":
    fetch_and_bundle()
