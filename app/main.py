"""ThetaPane Quantitative Portfolio Risk Engine — FastAPI Service (`api.thetapane.com`)."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from urllib.parse import urlparse
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

logger = logging.getLogger("thetapane.api")

from app.config import settings
from app.quant.attribution import compute_euler_attribution
from app.quant.backtesting import run_rolling_backtest
from app.quant.metrics import compute_core_metrics
from app.quant.stress import compute_stress_suite
from app.quant.var_es import compute_var_es_suite
from app.schemas import RiskSuiteRequest
from app.services.cache import cache
from app.services.market_data import load_aligned_portfolio_dataset, search_tickers
from app.services.rate_limit import enforce_rate_limit, enforce_search_rate_limit

app = FastAPI(
    title="ThetaPane Quantitative Risk API",
    version="1.0.0",
    description=(
        "Institutional multi-asset portfolio risk engine: EWMA volatility, correlation matrix, "
        "Historical/Parametric/Student-t Monte Carlo 99% VaR & FRTB 97.5% Expected Shortfall, "
        "Kupiec/Christoffersen/Basel backtesting, macro stress testing, and Euler Component VaR."
    ),
    docs_url="/docs" if settings.app_env != "production" else None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


def _extract_origin_from_url(url: str) -> str:
    """Parse exact scheme://host[:port] origin so prefix tricks like example.com.evil.com fail."""
    try:
        p = urlparse(url.strip())
        if p.scheme in ("http", "https") and p.netloc:
            return f"{p.scheme.lower()}://{p.netloc.lower()}"
    except ValueError:
        pass
    return ""


def _check_origin_guard(request: Request) -> None:
    """Reject unauthorized third-party or null browser origins when ENFORCE_ORIGIN=true."""
    if not settings.enforce_origin:
        return
    origin_raw = (request.headers.get("origin") or "").strip()
    origin = _extract_origin_from_url(origin_raw) if origin_raw else ""
    referer_raw = (request.headers.get("referer") or "").strip()
    referer_origin = _extract_origin_from_url(referer_raw) if referer_raw else ""
    allowed = {o.lower().rstrip("/") for o in settings.cors_origins}

    # Reject explicit `Origin: null` (sandboxed iframes / file:// / data:) and any non-allowed origin
    if origin_raw and (not origin or origin not in allowed):
        raise HTTPException(status_code=403, detail="Origin not authorized for api.thetapane.com.")
    if not origin_raw and referer_raw:
        if not referer_origin or referer_origin not in allowed:
            raise HTTPException(status_code=403, detail="Referer not authorized for api.thetapane.com.")


@app.get("/")
def root():
    return {
        "service": "ThetaPane Quantitative Risk API",
        "status": "ok",
        "health": "/health",
        "endpoint": "POST /v1/portfolio/risk-suite",
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "thetapane-quant-core-v1",
        "redis_cache": cache.redis_enabled,
        "fred_configured": bool(settings.fred_api_key),
        "server_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


@app.get("/v1/tickers/search")
def search_market_tickers(
    request: Request,
    q: str = Query(..., min_length=1, max_length=40),
    limit: int = Query(12, ge=1, le=20),
):
    _check_origin_guard(request)
    enforce_search_rate_limit(request)
    return {
        "status": "ok",
        "query": q,
        "results": search_tickers(q, limit=limit),
    }


@app.post("/v1/portfolio/risk-suite")
def compute_portfolio_risk_suite(payload: RiskSuiteRequest, request: Request):
    _check_origin_guard(request)
    enforce_rate_limit(request)

    tickers = [p.ticker for p in payload.positions]
    raw_weights = np.array([float(p.weight) for p in payload.positions], dtype=float)
    raw_sum = float(np.sum(raw_weights))
    norm_weights = raw_weights / raw_sum

    try:
        dataset = load_aligned_portfolio_dataset(
            tickers=tickers,
            base_currency=payload.base_currency,
            lookback_days=payload.lookback_days,
            benchmark_key=payload.benchmark,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Upstream market data provider error: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Market data provider temporarily unavailable. Please retry shortly.",
        ) from exc

    rf_pct = (
        float(payload.risk_free_rate_pct)
        if payload.risk_free_rate_pct is not None
        else float(dataset["rf_pct"])
    )

    # 1. Core Risk & Return Metrics (Hist + EWMA Vol, Max DD, Beta, Sharpe, LPM2 Sortino, Calmar, Moments, Corr)
    core = compute_core_metrics(
        returns_matrix=dataset["active_returns_matrix"],
        weights=norm_weights,
        benchmark_returns=dataset["benchmark_returns"],
        dates=dataset["active_dates"],
        ewma_lambda=payload.ewma_lambda,
        rf_annual_pct=rf_pct,
        ann_days=dataset.get("ann_days", 252.0),
    )

    # 2. Tri-Engine VaR (99%) & FRTB Expected Shortfall (97.5%)
    seed_token = "|".join(
        [
            payload.base_currency,
            str(payload.lookback_days),
            str(payload.horizon_days),
            str(payload.ewma_lambda),
            dataset["data_meta"]["last_market_date"],
        ]
        + [f"{t}:{w:.4f}" for t, w in zip(tickers, norm_weights)]
    )
    var_models = compute_var_es_suite(
        port_returns=core["port_returns"],
        weights=norm_weights,
        mean_daily_vec=core["mean_daily_vec"],
        cov_ewma_daily=core["cov_ewma_daily"],
        notional=payload.notional_value,
        horizon_days=payload.horizon_days,
        mc_paths=settings.mc_paths,
        student_t_df=settings.mc_student_t_df,
        seed_token=seed_token,
    )

    # 3. Elliptical Euler Risk Attribution (Component, Marginal & Incremental VaR)
    assets_out = []
    for i, meta in enumerate(dataset["assets_meta"]):
        assets_out.append(
            {
                "ticker": meta["ticker"],
                "name": meta["name"],
                "market": meta["market"],
                "color": meta["color"],
                "rawWeight": float(raw_weights[i]),
                "w": float(norm_weights[i]),
            }
        )

    attribution = compute_euler_attribution(
        assets_meta=dataset["assets_meta"],
        weights=norm_weights,
        cov_ewma_daily=core["cov_ewma_daily"],
        portfolio_var99_pct=float(var_models["mc"]["var99Pct"]),
        notional=payload.notional_value,
        horizon_days=payload.horizon_days,
        mean_daily_vec=core["mean_daily_vec"],
    )
    top_contributor = max(attribution, key=lambda r: r["riskSharePct"])

    # 4. Zero-Lookahead 250-Day Rolling Backtest (matches live VaR engines & lookback window)
    full_port_returns = dataset["full_returns_matrix"] @ norm_weights
    try:
        backtest = run_rolling_backtest(
            full_port_returns=full_port_returns,
            full_dates=dataset["full_dates"],
            ewma_lambda=payload.ewma_lambda,
            test_days=250,
            student_t_df=settings.mc_student_t_df,
            lookback_days=payload.lookback_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # 5. Stress Testing (2008 GFC, Mar 2020 COVID, 2022 Rate Shock + Custom Factor Model)
    stress = compute_stress_suite(
        assets_meta=dataset["assets_meta"],
        weights=norm_weights,
        returns_matrix=dataset["active_returns_matrix"],
        cov_ewma_daily=core["cov_ewma_daily"],
        mc_es975_pct=float(var_models["mc"]["es975Pct"]),
        ewma_vol_ann_pct=float(core["ewma_vol_pct"]),
        notional=payload.notional_value,
        factor_returns=dataset["factor_returns"],
        empirical_crisis_shocks=dataset["empirical_crisis_shocks"],
        custom_stress=payload.custom_stress_vector.model_dump(),
    )

    api_contract = {
        "endpoint": "POST https://api.thetapane.com/v1/portfolio/risk-suite",
        "mode": "LIVE_ENGINE",
        "data_meta": dataset["data_meta"],
        "request": payload.model_dump(),
    }

    return {
        "status": "ok",
        "engine": "thetapane-quant-core-v1 (numpy/pandas/yfinance/fred)",
        "data_meta": dataset["data_meta"],
        "rawSum": round(raw_sum, 4),
        "notional": payload.notional_value,
        "assets": assets_out,
        "corr": [[round(float(v), 4) for v in row] for row in core["corr"]],
        "annDays": int(round(core["ann_days"])),
        "annReturnPct": round(core["ann_return_pct"], 4),
        "calmar": round(core["calmar"], 4) if core["calmar"] is not None else None,
        "histVolPct": round(core["hist_vol_pct"], 4),
        "ewmaVolPct": round(core["ewma_vol_pct"], 4),
        "volRegimeRatio": round(core["vol_regime_ratio"], 4),
        "maxDrawdownPct": round(core["max_drawdown_pct"], 4),
        "portBeta": round(core["port_beta"], 4) if core["port_beta"] is not None else None,
        "sharpe": round(core["sharpe"], 4),
        "sortino": round(core["sortino"], 4),
        "skewness": round(core["skewness"], 4),
        "kurtosis": round(core["kurtosis"], 4),
        "divRatio": round(core["div_ratio"], 4),
        "divBenefitPct": round(core["div_benefit_pct"], 4),
        "enb": round(core["enb"], 4),
        "chartDates": core["chart_dates"],
        "volSeriesHist": core["vol_series_hist"],
        "volSeriesEwma": core["vol_series_ewma"],
        "ddSeries": core["dd_series"],
        "varModels": var_models,
        "attribution": attribution,
        "topContributor": top_contributor,
        "backtest": backtest,
        "stress": stress,
        "apiContract": api_contract,
    }
