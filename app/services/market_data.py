"""Market Data Provider Adapter (yfinance + FRED API + Upstash Redis Cache).

Architected as an isolated provider layer so swapping or adding EODHD / Twelve Data
later requires zero changes to the quantitative engine (`app/quant/`).

Features:
- Per-ticker 6-hour Redis caching of corporate-action adjusted closes (`Adj Close`).
- Strict multi-currency numeraire conversion into user's `base_currency` (USD/TRY/EUR)
  with real ticker currency detection (including USD-quoted LSE ETFs) and global FX pairs
  (TRY, EUR, GBP, JPY, CHF, CAD, HKD, AUD). Never silently skips FX conversion.
- Maturity-aligned short-term overnight risk-free rates from FRED (`EFFR` for USD,
  `ECBDFR` for EUR, short-term TRY proxy for TRY).
- Historical crisis cumulative window returns (2008 GFC, Mar 2020 COVID, Jan–Oct 2022
  Rate Shock) with inclusive end dates, full-window coverage checks, and base-currency FX.
- Transparent `data_meta` tracking `last_market_date`, `fetched_at_utc`, and `synthetic_assets`.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import re
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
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

# Supported FX pairs to USD: (yahoo_symbol, mode) where "mul" => USD = local*fx, "div" => USD = local/fx
FX_TO_USD_SPEC: Dict[str, Tuple[str, str]] = {
    "TRY": ("USDTRY=X", "div"),
    "EUR": ("EURUSD=X", "mul"),
    "GBP": ("GBPUSD=X", "mul"),
    "JPY": ("JPY=X", "div"),
    "CHF": ("CHF=X", "div"),
    "CAD": ("CAD=X", "div"),
    "HKD": ("HKD=X", "div"),
    "AUD": ("AUDUSD=X", "mul"),
}

TRY_SHORT_TERM_PROXY_PCT = float(os.getenv("TRY_RISK_FREE_RATE_PCT", "36.0"))
_PLAIN_US_RE = re.compile(r"^[A-Z]{1,5}(-[A-Z])?$")
_CRYPTO_PAIR_RE = re.compile(r"-(USD|EUR|TRY|GBP)$")


def infer_asset_currency_and_market(ticker: str) -> Tuple[str, str]:
    """Infer default trading currency and exchange label from ticker suffix."""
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
    if t.endswith(".T"):
        return "JPY", "TYO · JPY"
    if t.endswith(".HK"):
        return "HKD", "HKEX · HKD"
    if t.endswith(".SW"):
        return "CHF", "SIX · CHF"
    if t.endswith(".TO"):
        return "CAD", "TSX · CAD"
    if t.endswith(".AX"):
        return "AUD", "ASX · AUD"
    m_crypto = _CRYPTO_PAIR_RE.search(t)
    if m_crypto:
        ccy = m_crypto.group(1)
        return ccy, f"CRYPTO · {ccy}"
    return "USD", "US · USD"


def resolve_asset_currency_and_market(ticker: str) -> Tuple[str, str]:
    """Resolve actual trading currency using cached Yahoo metadata for ambiguous tickers/exchanges."""
    t = ticker.upper()
    inferred_ccy, inferred_mkt = infer_asset_currency_and_market(t)
    # Fast path only for unambiguous assets (TEFAS, BIST, crypto pairs, plain US tickers like NVDA/BRK-B)
    if (
        t == "PPF-TR"
        or t.endswith(".IS")
        or inferred_mkt.startswith("CRYPTO")
        or _PLAIN_US_RE.match(t)
    ):
        return inferred_ccy, inferred_mkt

    cache_key = f"ccy:v1:{t}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, dict) and cached.get("ccy"):
        ccy = str(cached["ccy"])
        exch_prefix = inferred_mkt.split("·")[0].strip()
        return ccy, f"{exch_prefix} · {ccy}"

    try:
        info = yf.Ticker(t).fast_info
        raw_ccy = info.get("currency") if hasattr(info, "get") else getattr(info, "currency", None)
        if raw_ccy:
            norm = str(raw_ccy).strip().upper()
            if norm in ("GBP", "GBX"):
                norm = "GBP"
            cache.set_json(cache_key, {"ccy": norm}, settings.crisis_cache_ttl_sec)
            exch_prefix = inferred_mkt.split("·")[0].strip()
            return norm, f"{exch_prefix} · {norm}"
    except Exception:
        pass

    # For unambiguous regional exchanges (not .L which mixes USD/GBP ETFs, and not unknown non-US symbols like ^GDAXI)
    if inferred_mkt != "US · USD" and not t.endswith(".L"):
        return inferred_ccy, inferred_mkt
    raise ValueError(f"Could not verify trading currency for ticker '{t}'.")


def fetch_fred_risk_free_rate(base_currency: str) -> Tuple[float, str]:
    """Fetch maturity-aligned short-term overnight risk-free rate (%) from FRED (cached 12h)."""
    if base_currency == "TRY":
        return TRY_SHORT_TERM_PROXY_PCT, "TCMB-Overnight-Proxy"
    if base_currency == "EUR":
        series_id = "ECBDFR"  # ECB Deposit Facility Rate (overnight)
        fallback = 2.50
    else:
        series_id = "EFFR"    # Effective Federal Funds Rate (overnight, matches ECBDFR maturity)
        fallback = 4.33

    cache_key = f"fred:rf:v2:{series_id}"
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
    # Synthetic Turkish Money Market Fund proxy aligned to TRY short-term proxy rate
    if ticker.upper() == "PPF-TR":
        bucket_days = 900 if calendar_days <= 900 else 1900
        end_dt = datetime.now(timezone.utc).date()
        start_dt = end_dt - timedelta(days=bucket_days)
        bdays = pd.bdate_range(start=start_dt, end=end_dt)
        daily_rate = (1.0 + TRY_SHORT_TERM_PROXY_PCT / 100.0) ** (1.0 / 252.0) - 1.0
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


def _fetch_crisis_series(ticker: str, start_s: str, end_s: str) -> Optional[pd.Series]:
    """Download adjusted close series over [start_s, end_s] INCLUSIVE (yfinance `end` is exclusive)."""
    try:
        end_inclusive = (pd.Timestamp(end_s) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        df = yf.download(
            tickers=ticker,
            start=start_s,
            end=end_inclusive,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if df is None or df.empty or len(df) < 3:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            c = df["Close"].iloc[:, 0] if "Close" in df.columns.get_level_values(0) else df.iloc[:, 0]
        else:
            c = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
        c = c.dropna().astype(float)
        c = c[c > 0]
        if len(c) < 3:
            return None
        ser = pd.Series(c.values, index=[pd.Timestamp(d).strftime("%Y-%m-%d") for d in c.index], dtype=float)
        return ser[~ser.index.duplicated(keep="last")].sort_index()
    except Exception:
        return None


def _convert_series_to_base(
    series: pd.Series,
    from_ccy: str,
    base_ccy: str,
    fx_map: Dict[str, Optional[pd.Series]],
) -> pd.Series:
    """Strictly convert a daily price series from `from_ccy` into `base_ccy` using aligned FX rates.

    Raises ValueError if required FX data is missing or currency is unsupported — never silently
    skips conversion.
    """
    src = from_ccy.upper()
    dst = base_ccy.upper()
    if src == dst:
        return series

    # Step 1: Convert from_ccy -> USD
    if src == "USD":
        in_usd = series
    else:
        spec = FX_TO_USD_SPEC.get(src)
        if spec is None:
            raise ValueError(f"Unsupported asset currency for FX conversion: {src}")
        fx_sym, mode = spec
        fx_ser = fx_map.get(fx_sym)
        if fx_ser is None or fx_ser.empty:
            raise ValueError(f"FX rate series unavailable for {src} -> USD ({fx_sym})")
        aligned_fx = (
            fx_ser.reindex(fx_ser.index.union(series.index))
            .sort_index()
            .ffill(limit=5)
            .bfill(limit=3)
            .reindex(series.index)
        )
        if aligned_fx.isna().any():
            raise ValueError(f"Incomplete FX rate alignment for {src} -> USD ({fx_sym})")
        in_usd = (series * aligned_fx) if mode == "mul" else (series / np.maximum(aligned_fx, 1e-6))

    # Step 2: Convert USD -> base_ccy
    if dst == "USD":
        return in_usd

    dst_spec = FX_TO_USD_SPEC.get(dst)
    if dst_spec is None:
        raise ValueError(f"Unsupported base currency for FX conversion: {dst}")
    dst_sym, dst_mode = dst_spec
    dst_fx = fx_map.get(dst_sym)
    if dst_fx is None or dst_fx.empty:
        raise ValueError(f"FX rate series unavailable for USD -> {dst} ({dst_sym})")
    aligned_dst = (
        dst_fx.reindex(dst_fx.index.union(in_usd.index))
        .sort_index()
        .ffill(limit=5)
        .bfill(limit=3)
        .reindex(in_usd.index)
    )
    if aligned_dst.isna().any():
        raise ValueError(f"Incomplete FX rate alignment for USD -> {dst} ({dst_sym})")
    return (in_usd / np.maximum(aligned_dst, 1e-6)) if dst_mode == "mul" else (in_usd * aligned_dst)


def _fetch_crisis_return_cached(
    ticker: str,
    crisis_key: str,
    native_ccy: str,
    base_ccy: str,
    crisis_fx_map: Dict[str, Optional[pd.Series]],
) -> Optional[float]:
    """Fetch empirical cumulative window return (start-to-end) over a historical crisis, converted to base_ccy.

    Verifies full-window coverage (rejects mid-crisis IPOs) and never caches unconverted FX failures.
    """
    cache_key = f"crisis:v3:{crisis_key}:{ticker.upper()}:{base_ccy}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, dict) and "ret" in cached:
        return cached["ret"]

    start_s, end_s = CRISIS_WINDOWS[crisis_key]
    start_dt = pd.Timestamp(start_s)
    end_dt = pd.Timestamp(end_s)

    if ticker.upper() == "PPF-TR":
        # Historical TRY money-market cumulative accrual for each window
        # (2022 Jan–Oct 14: TCMB policy rate moved 14% -> 12%, ~9.5m TRY accrual ≈ 14%)
        local_ret = {"gfc2008": 0.04, "covid2020": 0.01, "rates2022": 0.14}.get(crisis_key, 0.0)
        if base_ccy == "TRY":
            cache.set_json(cache_key, {"ret": local_ret}, settings.crisis_cache_ttl_sec)
            return local_ret
        ser = pd.Series([100.0, 100.0 * (1.0 + local_ret)], index=[start_s, end_s], dtype=float)
    else:
        ser = _fetch_crisis_series(ticker, start_s, end_s)
        if ser is None or len(ser) < 5:
            # Short 1-hour TTL so transient upstream network hiccups are not cached for 7 days
            cache.set_json(cache_key, {"ret": None}, ttl_sec=3600)
            return None
        # Reject mid-crisis IPOs or early delistings: asset must span both start and end of regime
        first_dt = pd.Timestamp(ser.index[0])
        last_dt = pd.Timestamp(ser.index[-1])
        if first_dt > start_dt + pd.Timedelta(days=10) or last_dt < end_dt - pd.Timedelta(days=10):
            cache.set_json(cache_key, {"ret": None}, settings.crisis_cache_ttl_sec)
            return None

    if native_ccy != base_ccy:
        try:
            ser = _convert_series_to_base(ser, native_ccy, base_ccy, crisis_fx_map)
        except ValueError:
            # Missing crisis FX data: do NOT cache bogus unconverted return; fall back to OLS imputation
            return None

    if len(ser) < 2 or float(ser.iloc[0]) <= 0:
        cache.set_json(cache_key, {"ret": None}, settings.crisis_cache_ttl_sec)
        return None

    ret = float((ser.iloc[-1] / ser.iloc[0]) - 1.0)
    cache.set_json(cache_key, {"ret": ret}, settings.crisis_cache_ttl_sec)
    return ret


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

    resolved_info = [resolve_asset_currency_and_market(t) for t in tickers]
    all_asset_ccys = {ccy for ccy, _ in resolved_info}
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

    # Fetch all required FX pairs (+ USDTRY=X for FX stress factor)
    needed_fx_syms = {"USDTRY=X"}
    for ccy in all_asset_ccys:
        if ccy != "USD" and ccy in FX_TO_USD_SPEC:
            needed_fx_syms.add(FX_TO_USD_SPEC[ccy][0])
    fx_map: Dict[str, Optional[pd.Series]] = {sym: _safe_fx(sym) for sym in needed_fx_syms}

    # Fetch portfolio positions and strictly convert to base_currency
    price_cols: Dict[str, pd.Series] = {}
    assets_meta: List[Dict] = []
    synthetic_assets: List[str] = []
    for idx, (t, (native_ccy, market_label)) in enumerate(zip(tickers, resolved_info)):
        if t.upper() == "PPF-TR":
            synthetic_assets.append("PPF-TR")
        raw_ser, ts, hit = _fetch_single_series_cached(t, needed_calendar_days)
        if ts:
            fetched_timestamps.append(ts)
        cache_hits.append(hit)
        conv_ser = _convert_series_to_base(raw_ser, native_ccy, base_currency, fx_map)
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

    # Fetch benchmark (converted to base_currency)
    bench_raw, b_ts, b_hit = _fetch_single_series_cached(bench_ticker, needed_calendar_days)
    if b_ts:
        fetched_timestamps.append(b_ts)
    cache_hits.append(b_hit)
    bench_conv = _convert_series_to_base(bench_raw, bench_ccy, base_currency, fx_map)

    # Fetch stress factors in NATIVE currency so OLS betas never double-count FX when base_currency != USD
    def _safe_native_factor(sym: str) -> Optional[pd.Series]:
        try:
            s, _, _ = _fetch_single_series_cached(sym, needed_calendar_days)
            return s
        except Exception:
            return None

    fac_spx = bench_raw if bench_ticker == "^GSPC" else _safe_native_factor("^GSPC")
    fac_bist = bench_raw if bench_ticker == "XU100.IS" else _safe_native_factor("XU100.IS")
    fac_tlt = _safe_native_factor("TLT")

    # Detect pure-crypto vs equity/mixed calendar to avoid artificial 0% weekend equity returns
    is_all_crypto = all(
        mkt.startswith("CRYPTO") for _, mkt in resolved_info
    )
    ann_days = 365.0 if is_all_crypto else 252.0

    # Align portfolio prices on common calendar:
    # - Mixed/equity portfolios drop Sat/Sun BEFORE ffill so crypto weekend moves compound into Monday
    #   without injecting artificial 0.0% weekend returns into equities (~17% vol distortion fix).
    # - Pure-crypto portfolios preserve 7-day calendar and annualize with sqrt(365).
    price_df = pd.DataFrame(price_cols).sort_index()
    if not is_all_crypto:
        dt_idx = pd.to_datetime(price_df.index)
        price_df = price_df.loc[dt_idx.dayofweek < 5]
    price_df = price_df.ffill(limit=3).dropna()

    if len(price_df) < 61:
        raise ValueError(
            "Insufficient overlapping trading days across selected tickers "
            "(minimum 61 price observations / 60 return days required for risk & backtesting)."
        )

    # Compute exact simple discrete daily returns
    full_ret_df = price_df.pct_change().dropna()
    # Active lookback slice for core metrics / VaR / correlation
    active_len = min(lookback_days, len(full_ret_df))
    active_ret_df = full_ret_df.iloc[-active_len:]

    # Align benchmark & native factor returns to active window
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
        "fx": _align_factor(fx_map.get("USDTRY=X")),
    }

    # Fetch empirical crisis cumulative window returns converted into base_currency (cached 7d)
    crisis_fx_by_key: Dict[str, Dict[str, Optional[pd.Series]]] = {k: {} for k in CRISIS_WINDOWS}
    need_fx_ccys = {m["nativeCurrency"] for m in assets_meta if m["nativeCurrency"] != base_currency}
    if need_fx_ccys:
        crisis_fx_syms = set()
        for ccy in need_fx_ccys | {base_currency}:
            if ccy != "USD" and ccy in FX_TO_USD_SPEC:
                crisis_fx_syms.add(FX_TO_USD_SPEC[ccy][0])
        for c_key, (start_s, end_s) in CRISIS_WINDOWS.items():
            if any(
                cache.get_json(f"crisis:v3:{c_key}:{m['ticker'].upper()}:{base_currency}") is None
                and m["nativeCurrency"] != base_currency
                for m in assets_meta
            ):
                for fx_sym in crisis_fx_syms:
                    crisis_fx_by_key[c_key][fx_sym] = _fetch_crisis_series(fx_sym, start_s, end_s)

    empirical_crisis_shocks: Dict[str, Dict[str, Optional[float]]] = {
        "gfc2008": {},
        "covid2020": {},
        "rates2022": {},
    }
    for c_key in CRISIS_WINDOWS:
        for meta in assets_meta:
            t = meta["ticker"]
            empirical_crisis_shocks[c_key][t] = _fetch_crisis_return_cached(
                t, c_key, meta["nativeCurrency"], base_currency, crisis_fx_by_key[c_key]
            )

    rf_pct, rf_source = fetch_fred_risk_free_rate(base_currency)

    last_market_date = str(full_ret_df.index[-1])
    latest_fetched_utc = (
        max(fetched_timestamps)
        if fetched_timestamps
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    return {
        "assets_meta": assets_meta,
        "ann_days": ann_days,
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
            "synthetic_assets": synthetic_assets,
        },
    }


_SEARCH_TICKER_RE = re.compile(r"^[A-Z0-9.\-^=]{1,16}$")
_ALLOWED_QUOTE_TYPES = {
    "EQUITY",
    "ETF",
    "MUTUALFUND",
    "INDEX",
    "CRYPTOCURRENCY",
    "CURRENCY",
    "FUTURE",
}
_TR_ASCII_MAP = str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU")
_EXCH_DISPLAY_MAP = {
    "IST": "BIST",
    "NMS": "NASDAQ",
    "NGM": "NASDAQ",
    "NCM": "NASDAQ",
    "NYQ": "NYSE",
    "PCX": "NYSE Arca",
    "ASE": "NYSE American",
    "GER": "XETRA",
    "FRA": "Frankfurt",
    "LSE": "LSE",
    "PAR": "Euronext",
    "AMS": "Euronext",
    "MIL": "Milan",
    "TYO": "Tokyo",
    "HKG": "HKEX",
    "CCC": "CRYPTO",
    "CCY": "FX",
}


def _query_yahoo_search(q_str: str, count: int = 12) -> List[Dict[str, object]]:
    encoded = urllib.parse.quote(q_str)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }
    for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        url = (
            f"https://{host}/v1/finance/search"
            f"?q={encoded}&quotesCount={int(count)}&newsCount=0&enableFuzzyQuery=true"
        )
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                quotes = payload.get("quotes")
                if isinstance(quotes, list):
                    return quotes
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            continue
    return []


def search_tickers(query: str, limit: int = 12) -> List[Dict[str, str]]:
    """Search global equities, ETFs, BIST (.IS), crypto, FX & TEFAS supported by the engine."""
    raw = " ".join(str(query or "").strip().split())[:40]
    if not raw:
        return []

    q_ascii = raw.translate(_TR_ASCII_MAP)
    lim = max(1, min(20, int(limit)))
    cache_key = f"search:v1:{q_ascii.lower()}:{lim}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, list):
        return cached

    results: List[Dict[str, str]] = []
    seen: set[str] = set()

    def _append_item(symbol: str, name: str, exchange: str, qtype: str) -> None:
        sym = symbol.strip().upper()
        if not sym or sym in seen or not _SEARCH_TICKER_RE.match(sym):
            return
        seen.add(sym)
        results.append(
            {
                "symbol": sym,
                "name": name.strip() or sym,
                "exchange": exchange.strip() or "GLOBAL",
                "type": qtype.strip() or "EQUITY",
            }
        )

    # Built-in TEFAS money market fund proxy support
    ql = q_ascii.lower()
    if any(tok in ql for tok in ("ppf", "tefas", "para piyasa", "money market")):
        _append_item("PPF-TR", "TEFAS Money Market Fund", "TEFAS", "MUTUALFUND")

    raw_quotes = _query_yahoo_search(q_ascii, count=max(lim, 12))

    # BIST shorthand boost: if user types a 2-6 char code like "halkb" or "sasa" without ".IS",
    # check "<CODE>.IS" when not already present so every BIST equity appears immediately.
    if re.fullmatch(r"[A-Za-z0-9]{2,6}", q_ascii):
        upper_q = q_ascii.upper()
        has_bist_match = any(
            isinstance(item, dict)
            and str(item.get("symbol", "")).upper().endswith(".IS")
            and str(item.get("symbol", "")).upper().startswith(upper_q)
            for item in raw_quotes
        )
        if not has_bist_match:
            bist_quotes = _query_yahoo_search(f"{upper_q}.IS", count=4)
            raw_quotes = bist_quotes + raw_quotes

    for item in raw_quotes:
        if not isinstance(item, dict):
            continue
        qtype = str(item.get("quoteType") or "").upper()
        if qtype and qtype not in _ALLOWED_QUOTE_TYPES:
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym or not _SEARCH_TICKER_RE.match(sym):
            continue
        exch_code = str(item.get("exchange") or "").upper()
        exch = _EXCH_DISPLAY_MAP.get(
            exch_code,
            str(item.get("exchDisp") or exch_code or "GLOBAL"),
        )
        if sym.endswith(".IS"):
            exch = "BIST"
        name = str(item.get("shortname") or item.get("longname") or sym)
        _append_item(sym, name, exch, qtype or "EQUITY")
        if len(results) >= lim:
            break

    if results:
        cache.set_json(cache_key, results, ttl_sec=86400)
    return results
