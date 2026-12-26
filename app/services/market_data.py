"""Market Data Provider Adapter (yfinance + FRED API + Upstash Redis Cache).

Architected as an isolated provider layer so swapping or adding EODHD / Twelve Data
later requires zero changes to the quantitative engine (`app/quant/`).

Features:
- Per-ticker 6-hour Redis caching of corporate-action adjusted closes (`Adj Close`).
- Automatic multi-currency numeraire conversion into user's `base_currency` (USD/TRY/EUR)
  via aligned FX series (`USDTRY=X`, `EURUSD=X`, `GBPUSD=X`).
- Live risk-free rate from Federal Reserve Economic Data (FRED API `DGS10` / `EFFR`).
- Historical crisis window lookup (2008 GFC, Mar 2020 COVID, 2022 Rate Shock) cached 7 days.
- Transparent `data_meta` tracking exact `last_market_date` and `fetched_at_utc`.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf

from app.config import settings
from app.services.cache import cache

MONOCHROME_PALETTE = [
    "#E4E4E7",
    "#A1A1AA",
    "#71717A",
    "#52525B",
    "#D4D4D8",
    "#8E8E98",
    "#63636B",
    "#B4B4BC",
    "#7C7C85",
    "#46464C",
]

BENCHMARK_TICKERS = {
    "SPX": ("^GSPC", "USD"),
    "XU100": ("XU100.IS", "TRY"),
    "MSCI": ("URTH", "USD"),
}

CRISIS_WINDOWS = {
    "gfc2008": ("2008-08-29", "2008-11-28"),
    "covid2020": ("2020-02-19", "2020-03-23"),
    "rates2022": ("2022-01-03", "2022-10-14"),
}


def infer_asset_currency_and_market(ticker: str) -> Tuple[str, str]:
    """Infer native trading currency and short exchange label from ticker suffix."""
    t = ticker.upper()
    if t == "PPF-TR":
        return "TRY", "TEFAS · TRY"
    if t.endswith(".IS"):
        return "TRY", "BIST · TRY"
    if t.endswith(".DE"):
        return "EUR", "XETRA · EUR"
    if t.endswith(".PA") or t.endswith(".AS") or t.endswith(".MI"):
        return "EUR", "EURONEXT · EUR"
    if t.endswith(".L"):
        return "GBP", "LSE · GBP"
    if t.endswith("-USD"):
        return "USD", "CRYPTO · USD"
    return "USD", "US · USD"


def fetch_fred_risk_free_rate(base_currency: str) -> Tuple[float, str]:
    """Fetch annualized risk-free rate (%) from FRED (cached 12h), with sensible fallbacks."""
    # For TRY base currency, use indicative short-term TRY policy/MMF proxy if no override
    if base_currency == "TRY":
        return 38.0, "TCMB-Proxy"
    if base_currency == "EUR":
        series_id = "ECBDFR"
        fallback = 2.50
    else:
        series_id = "DGS10"
        fallback = 4.25

    cache_key = f"fred:rf:{series_id}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, dict) and "rate" in cached:
        return float(cached["rate"]), str(cached["source"])

    if not settings.fred_api_key:
        return fallback, f"Default ({series_id})"

    url = (
        "https://api.stlouisfed.org/fred/series/observations"
        f"?series_id={series_id}&api_key={settings.fred_api_key}"
        "&file_type=json&sort_order=desc&limit=10"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ThetaPaneQuantEngine/1.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for obs in payload.get("observations", []):
            val = obs.get("value")
            if val and val != ".":
                rate = float(val)
                src = f"FRED:{series_id} ({obs.get('date', '')})"
                cache.set_json(cache_key, {"rate": rate, "source": src}, settings.rf_cache_ttl_sec)
                return rate, src
    except (urllib.error.URLError, ValueError, TimeoutError, OSError):
        pass

    return fallback, f"Fallback ({series_id})"


def _fetch_single_series_cached(ticker: str, calendar_days: int) -> Tuple[pd.Series, str, bool]:
    """Fetch corporate-action Adjusted Close daily series for one ticker with 6h Redis cache.

    Returns:
        (pd.Series indexed by ISO date str, fetched_at_utc, was_cache_hit)
    """
    # Synthetic Turkish Money Market Fund proxy (TEFAS PPF-TR accrues steady TRY daily yield)
    if ticker.upper() == "PPF-TR":
        end_dt = datetime.now(timezone.utc).date()
        start_dt = end_dt - timedelta(days=calendar_days)
        bdays = pd.bdate_range(start=start_dt, end=end_dt)
        daily_rate = (1.0 + 0.42) ** (1.0 / 252.0) - 1.0
        nav = 100.0 * np.power(1.0 + daily_rate, np.arange(len(bdays)))
        ser = pd.Series(nav, index=[d.strftime("%Y-%m-%d") for d in bdays], dtype=float)
        return ser, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), True

    bucket_days = 900 if calendar_days <= 900 else 1900
    cache_key = f"px:v1:{ticker.upper()}:{bucket_days}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, dict) and cached.get("dates") and cached.get("values"):
        ser = pd.Series(cached["values"], index=cached["dates"], dtype=float)
        return ser, str(cached.get("fetched_at_utc", "")), True

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=bucket_days)
    df = yf.download(
        tickers=ticker,
        start=start_dt.strftime("%Y-%m-%d"),
        end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        raise ValueError(f"No historical market data returned for ticker '{ticker}'.")

    # Handle both single-index and MultiIndex columns across yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            close_obj = df["Close"]
            close = close_obj.iloc[:, 0] if isinstance(close_obj, pd.DataFrame) else close_obj
        else:
            close = df.iloc[:, 0]
    else:
        close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]

    close = close.dropna().astype(float)
    close = close[close > 0]
    if len(close) < 25:
        raise ValueError(f"Insufficient price history ({len(close)} days) for ticker '{ticker}'.")

    idx_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in close.index]
    vals = [round(float(v), 6) for v in close.values]
    # Deduplicate identical dates keeping last
    ser = pd.Series(vals, index=idx_dates, dtype=float)
    ser = ser[~ser.index.duplicated(keep="last")].sort_index()

    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cache.set_json(
        cache_key,
        {"dates": list(ser.index), "values": [float(x) for x in ser.values], "fetched_at_utc": fetched_at},
        settings.price_cache_ttl_sec,
    )
    return ser, fetched_at, False


def _fetch_crisis_return_cached(ticker: str, crisis_key: str) -> Optional[float]:
    """Fetch empirical peak-to-trough return during a historical crisis window (cached 7 days)."""
    if ticker.upper() == "PPF-TR":
        return {"gfc2008": 0.03, "covid2020": 0.01, "rates2022": 0.16}.get(crisis_key, 0.0)

    cache_key = f"crisis:v1:{crisis_key}:{ticker.upper()}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, dict) and "ret" in cached:
        return cached["ret"]

    start_s, end_s = CRISIS_WINDOWS[crisis_key]
    try:
        df = yf.download(
            tickers=ticker,
            start=start_s,
            end=end_s,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if df is None or df.empty or len(df) < 5:
            cache.set_json(cache_key, {"ret": None}, settings.crisis_cache_ttl_sec)
            return None
        if isinstance(df.columns, pd.MultiIndex):
            c = df["Close"].iloc[:, 0] if "Close" in df.columns.get_level_values(0) else df.iloc[:, 0]
        else:
            c = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
        c = c.dropna().astype(float)
        if len(c) < 5 or float(c.iloc[0]) <= 0:
            cache.set_json(cache_key, {"ret": None}, settings.crisis_cache_ttl_sec)
            return None
        ret = float((c.iloc[-1] / c.iloc[0]) - 1.0)
        cache.set_json(cache_key, {"ret": ret}, settings.crisis_cache_ttl_sec)
        return ret
    except Exception:
        return None


def _convert_series_to_base(
    series: pd.Series,
    from_ccy: str,
    base_ccy: str,
    fx_usdtry: Optional[pd.Series],
    fx_eurusd: Optional[pd.Series],
    fx_gbpusd: Optional[pd.Series],
) -> pd.Series:
    """Convert a daily price series from `from_ccy` into `base_ccy` using aligned FX rates."""
    if from_ccy == base_ccy:
        return series

    # Step 1: Convert from_ccy -> USD
    if from_ccy == "USD":
        in_usd = series
    elif from_ccy == "TRY" and fx_usdtry is not None:
        aligned_fx = fx_usdtry.reindex(series.index).ffill().bfill()
        in_usd = series / np.maximum(aligned_fx, 1e-6)
    elif from_ccy == "EUR" and fx_eurusd is not None:
        aligned_fx = fx_eurusd.reindex(series.index).ffill().bfill()
        in_usd = series * aligned_fx
    elif from_ccy == "GBP" and fx_gbpusd is not None:
        aligned_fx = fx_gbpusd.reindex(series.index).ffill().bfill()
        in_usd = series * aligned_fx
    else:
        in_usd = series

    # Step 2: Convert USD -> base_ccy
    if base_ccy == "USD":
        return in_usd
    if base_ccy == "TRY" and fx_usdtry is not None:
        aligned_fx = fx_usdtry.reindex(in_usd.index).ffill().bfill()
        return in_usd * aligned_fx
    if base_ccy == "EUR" and fx_eurusd is not None:
        aligned_fx = fx_eurusd.reindex(in_usd.index).ffill().bfill()
        return in_usd / np.maximum(aligned_fx, 1e-6)
    return in_usd


def load_aligned_portfolio_dataset(
    tickers: List[str],
    base_currency: str,
    lookback_days: int,
    benchmark_key: str,
) -> Dict:
    """Fetch, currency-align, and assemble returns matrix, benchmark, stress factors & metadata."""
    # Request extra ~310 trading days so 250D rolling backtest has full prior window
    needed_calendar_days = int((lookback_days + 310) * 1.52)

    bench_ticker, bench_ccy = BENCHMARK_TICKERS.get(benchmark_key, ("^GSPC", "USD"))

    all_asset_ccys = {infer_asset_currency_and_market(t)[0] for t in tickers}
    all_asset_ccys.add(bench_ccy)
    all_asset_ccys.add(base_currency)

    fetched_timestamps: List[str] = []
    cache_hits: List[bool] = []

    def _safe_fx(sym: str) -> Optional[pd.Series]:
        try:
            s, ts, hit = _fetch_single_series_cached(sym, needed_calendar_days)
            if ts:
                fetched_timestamps.append(ts)
            cache_hits.append(hit)
            return s
        except Exception:
            return None

    fx_usdtry = _safe_fx("USDTRY=X") if ("TRY" in all_asset_ccys or True) else None
    fx_eurusd = _safe_fx("EURUSD=X") if "EUR" in all_asset_ccys else None
    fx_gbpusd = _safe_fx("GBPUSD=X") if "GBP" in all_asset_ccys else None

    # Fetch portfolio positions
    price_cols: Dict[str, pd.Series] = {}
    assets_meta: List[Dict] = []
    for idx, t in enumerate(tickers):
        native_ccy, market_label = infer_asset_currency_and_market(t)
        raw_ser, ts, hit = _fetch_single_series_cached(t, needed_calendar_days)
        if ts:
            fetched_timestamps.append(ts)
        cache_hits.append(hit)
        conv_ser = _convert_series_to_base(raw_ser, native_ccy, base_currency, fx_usdtry, fx_eurusd, fx_gbpusd)
        price_cols[t] = conv_ser
        assets_meta.append(
            {
                "ticker": t,
                "name": t,
                "market": market_label,
                "nativeCurrency": native_ccy,
                "color": MONOCHROME_PALETTE[idx % len(MONOCHROME_PALETTE)],
            }
        )

    # Fetch benchmark & stress proxy factors
    bench_raw, b_ts, b_hit = _fetch_single_series_cached(bench_ticker, needed_calendar_days)
    if b_ts:
        fetched_timestamps.append(b_ts)
    cache_hits.append(b_hit)
    bench_conv = _convert_series_to_base(bench_raw, bench_ccy, base_currency, fx_usdtry, fx_eurusd, fx_gbpusd)

    def _safe_factor(sym: str, ccy: str) -> Optional[pd.Series]:
        try:
            s, _, _ = _fetch_single_series_cached(sym, needed_calendar_days)
            return _convert_series_to_base(s, ccy, base_currency, fx_usdtry, fx_eurusd, fx_gbpusd)
        except Exception:
            return None

    fac_spx = bench_conv if bench_ticker == "^GSPC" else _safe_factor("^GSPC", "USD")
    fac_bist = bench_conv if bench_ticker == "XU100.IS" else _safe_factor("XU100.IS", "TRY")
    fac_tlt = _safe_factor("TLT", "USD")

    # Align portfolio prices on common business calendar (ffill exchange holidays up to 3 days)
    price_df = pd.DataFrame(price_cols).sort_index()
    price_df = price_df.ffill(limit=3).dropna()

    if len(price_df) < 40:
        raise ValueError(
            "Insufficient overlapping trading days across selected tickers to compute covariance."
        )

    # Compute exact simple discrete daily returns
    full_ret_df = price_df.pct_change().dropna()
    # Active lookback slice for core metrics / VaR / correlation
    active_len = min(lookback_days, len(full_ret_df))
    active_ret_df = full_ret_df.iloc[-active_len:]

    # Align benchmark & factor returns to active window
    bench_ret = bench_conv.reindex(price_df.index).ffill(limit=3).pct_change().reindex(active_ret_df.index).fillna(0.0)

    def _align_factor(ser: Optional[pd.Series]) -> np.ndarray:
        if ser is None:
            return np.zeros(len(active_ret_df), dtype=float)
        r = ser.reindex(price_df.index).ffill(limit=3).pct_change().reindex(active_ret_df.index).fillna(0.0)
        return r.values.astype(float)

    factor_returns = {
        "spx": _align_factor(fac_spx),
        "bist": _align_factor(fac_bist),
        "tlt": _align_factor(fac_tlt),
        "fx": _align_factor(fx_usdtry),
    }

    # Fetch empirical crisis peak-to-trough returns (cached 7d per ticker)
    empirical_crisis_shocks: Dict[str, Dict[str, Optional[float]]] = {
        "gfc2008": {},
        "covid2020": {},
        "rates2022": {},
    }
    for c_key in CRISIS_WINDOWS:
        for t in tickers:
            empirical_crisis_shocks[c_key][t] = _fetch_crisis_return_cached(t, c_key)

    rf_pct, rf_source = fetch_fred_risk_free_rate(base_currency)

    last_market_date = str(full_ret_df.index[-1])
    latest_fetched_utc = (
        max(fetched_timestamps)
        if fetched_timestamps
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    return {
        "assets_meta": assets_meta,
        "full_returns_matrix": full_ret_df[tickers].values.astype(float),
        "full_dates": [str(d) for d in full_ret_df.index],
        "active_returns_matrix": active_ret_df[tickers].values.astype(float),
        "active_dates": [str(d) for d in active_ret_df.index],
        "benchmark_returns": bench_ret.values.astype(float),
        "factor_returns": factor_returns,
        "empirical_crisis_shocks": empirical_crisis_shocks,
        "rf_pct": rf_pct,
        "rf_source": rf_source,
        "data_meta": {
            "source": f"yfinance (Adj Close) + {rf_source}",
            "last_market_date": last_market_date,
            "fetched_at_utc": latest_fetched_utc,
            "cache_hit": all(cache_hits) if cache_hits else False,
            "rf_rate_pct": round(rf_pct, 2),
            "rf_source": rf_source,
            "observations_used": int(len(active_ret_df)),
        },
    }
