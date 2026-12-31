"""Core Portfolio Risk & Return Mathematics.

Mathematical conventions (institutional standard):
- Cross-sectional portfolio returns use exact simple discrete returns:
      R_p,t = sum_i w_i * r_{i,t}
  (simple returns aggregate linearly across assets; log returns do not).
- Sample covariance uses Bessel correction (ddof=1).
- RiskMetrics (1996) EWMA covariance recursion:
      Sigma_t = lambda * Sigma_{t-1} + (1 - lambda) * r_{t-1} r_{t-1}^T
  initialized from the first 20-day sample covariance to avoid cold-start bias.
  By linearity, w^T Sigma_T w identically equals scalar EWMA variance of R_p.
- Sortino Ratio uses exact second-order Lower Partial Moment (LPM2) target
  downside deviation across ALL T periods (not std of negative subset alone):
      TDD = sqrt( (1 / T) * sum_{t=1}^T min(0, R_{p,t} - r_{f,d})^2 )
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np

from app.quant.distributions import sample_excess_kurtosis, sample_skewness

TRADING_DAYS_PER_YEAR = 252.0


def ensure_psd(cov: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Symmetrize covariance matrix and floor eigenvalues to guarantee PSD."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if np.all(eigvals >= floor):
        return sym
    clipped = np.maximum(eigvals, floor)
    rebuilt = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (rebuilt + rebuilt.T)


def compute_sample_covariance(returns: np.ndarray) -> np.ndarray:
    """Sample daily covariance matrix (N x N) with ddof=1."""
    if returns.ndim == 1:
        returns = returns[:, None]
    cov = np.cov(returns, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov).astype(float)
    return ensure_psd(cov)


def compute_ewma_covariance(returns: np.ndarray, lam: float = 0.94) -> Tuple[np.ndarray, np.ndarray]:
    """Compute multivariate RiskMetrics EWMA covariance matrix & EOD daily covariance path.

    Args:
        returns: Array of shape (T, N) of simple daily asset returns.
        lam: Decay factor (e.g., 0.90, 0.94, 0.97).

    Returns:
        cov_T: Final (N, N) daily EWMA covariance matrix at end of sample (post day T-1).
        cov_eod: Array of shape (T, N, N) of end-of-day EWMA covariance matrices aligned
                 so cov_eod[-1] === cov_T (exact match between KPI and chart final point).
                 Recursion starts at t = init_len (matching backtesting.py with zero
                 double-counting of the initial warm-up window).
    """
    T, N = returns.shape
    init_len = min(20, max(2, T // 5))
    sigma = compute_sample_covariance(returns[:init_len])

    cov_eod = np.empty((T, N, N), dtype=float)
    for t in range(T):
        if t >= init_len:
            r_vec = returns[t]
            sigma = lam * sigma + (1.0 - lam) * np.outer(r_vec, r_vec)
        cov_eod[t] = sigma

    cov_T = ensure_psd(sigma)
    cov_eod[-1] = cov_T
    return cov_T, cov_eod


def compute_correlation_matrix(cov: np.ndarray) -> np.ndarray:
    """Convert covariance matrix (N x N) into exact correlation matrix with 1.0 diagonal."""
    std = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    denom = np.outer(std, std)
    corr = cov / denom
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return 0.5 * (corr + corr.T)


def compute_core_metrics(
    returns_matrix: np.ndarray,
    weights: np.ndarray,
    benchmark_returns: np.ndarray,
    dates: List[str],
    ewma_lambda: float = 0.94,
    rf_annual_pct: float = 4.25,
    ann_days: float = TRADING_DAYS_PER_YEAR,
) -> Dict:
    """Compute full suite of portfolio volatility, drawdown, beta, Sharpe/Sortino, Calmar, moments, and ENB."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    T, N = returns_matrix.shape
    ann = float(ann_days) if ann_days and ann_days > 0 else TRADING_DAYS_PER_YEAR

    port_returns = returns_matrix @ w  # Exact linear simple-return aggregation

    # 1. Sample & EWMA daily covariance matrices
    cov_hist_daily = compute_sample_covariance(returns_matrix)
    cov_ewma_daily, cov_ewma_eod = compute_ewma_covariance(returns_matrix, lam=ewma_lambda)

    hist_var_daily = float(w @ cov_hist_daily @ w)
    ewma_var_daily = float(w @ cov_ewma_daily @ w)

    hist_vol_ann = float(np.sqrt(max(hist_var_daily, 1e-16) * ann))
    ewma_vol_ann = float(np.sqrt(max(ewma_var_daily, 1e-16) * ann))

    # 2. Rolling 21D volatility & Underwater Drawdown series across FULL active lookback window
    roll_win = min(21, max(5, T // 4))
    hist_vol_series_all = np.empty(T, dtype=float)
    ewma_vol_series_all = np.empty(T, dtype=float)

    for t in range(T):
        start = max(0, t - roll_win + 1)
        window_slice = port_returns[start : t + 1]
        if len(window_slice) >= 2:
            sd = float(np.std(window_slice, ddof=1))
        else:
            sd = float(np.sqrt(max(hist_var_daily, 1e-16)))
        hist_vol_series_all[t] = sd * np.sqrt(ann) * 100.0
        ewma_vol_series_all[t] = (
            np.sqrt(max(float(w @ cov_ewma_eod[t] @ w), 1e-16) * ann) * 100.0
        )

    # Underwater Drawdown over full active lookback window (anchor initial HWM at 1.0 so Day-1 losses are captured)
    wealth = np.cumprod(1.0 + port_returns)
    running_peak = np.maximum.accumulate(np.maximum(wealth, 1.0))
    dd_all_pct = ((wealth - running_peak) / np.maximum(running_peak, 1e-16)) * 100.0
    max_drawdown_pct = float(np.min(dd_all_pct))  # <= 0.0

    # Full lookback series so chart trough === KPI Max DD and chart end === KPI EWMA Vol
    vol_series_hist = [round(float(x), 4) for x in hist_vol_series_all]
    vol_series_ewma = [round(float(x), 4) for x in ewma_vol_series_all]
    dd_series = [round(float(x), 4) for x in dd_all_pct]
    chart_dates = list(dates)

    # 3. Portfolio Beta vs aligned benchmark (returns None honestly if benchmark is unavailable/flat)
    bench = np.asarray(benchmark_returns, dtype=float)
    if len(bench) == T and T >= 2 and float(np.var(bench, ddof=1)) > 1e-14:
        cov_pb = float(np.cov(port_returns, bench, ddof=1)[0, 1])
        var_b = float(np.var(bench, ddof=1))
        port_beta = float(cov_pb / var_b)
    else:
        port_beta = None

    # 4. Annualized Geometric Return (CAGR), Calmar, Sharpe & Exact LPM2 Sortino
    final_wealth = float(wealth[-1]) if T > 0 else 1.0
    if T > 0 and final_wealth > 0.0:
        ann_return_pct = (math.pow(final_wealth, ann / float(T)) - 1.0) * 100.0
    else:
        ann_return_pct = -100.0

    calmar = (
        float(ann_return_pct / abs(max_drawdown_pct))
        if abs(max_drawdown_pct) >= 1e-4
        else None
    )

    rf_daily = (1.0 + rf_annual_pct / 100.0) ** (1.0 / ann) - 1.0
    excess_daily = port_returns - rf_daily
    mean_excess_daily = float(np.mean(excess_daily))
    std_excess_daily = float(np.std(excess_daily, ddof=1)) if T > 1 else 1e-8

    sharpe = (
        (mean_excess_daily / std_excess_daily) * np.sqrt(ann)
        if std_excess_daily > 1e-12
        else 0.0
    )

    downside_diff = np.minimum(0.0, excess_daily)
    tdd_daily = float(np.sqrt(np.mean(downside_diff ** 2)))  # Exact LPM2 over all T days
    sortino = (
        (mean_excess_daily / tdd_daily) * np.sqrt(ann)
        if tdd_daily > 1e-12
        else sharpe
    )

    # 5. Higher-order Distribution Moments (Unbiased Fisher-Pearson Skewness & Excess Kurtosis)
    skewness = sample_skewness(port_returns) if T >= 3 else 0.0
    excess_kurtosis = sample_excess_kurtosis(port_returns) if T >= 4 else 0.0

    # 6. Correlation Matrix, Diversification Ratio & Effective Number of Bets (ENB)
    # All three use sample covariance (`cov_hist_daily`) consistently over the active lookback window.
    corr = compute_correlation_matrix(cov_hist_daily)
    asset_vols_ann = np.sqrt(np.maximum(np.diag(cov_hist_daily), 1e-16) * ann)
    weighted_standalone_vol = float(np.sum(w * asset_vols_ann))
    div_ratio = weighted_standalone_vol / max(hist_vol_ann, 1e-12)
    div_benefit_pct = max(0.0, (1.0 - 1.0 / max(div_ratio, 1.0)) * 100.0)

    # Risk-contribution Herfindahl ENB using the same sample covariance matrix
    sigma_w = cov_hist_daily @ w
    risk_shares = (w * sigma_w) / max(hist_var_daily, 1e-16)
    hhi = float(np.sum(risk_shares ** 2))
    enb = float(1.0 / max(hhi, 1e-12))

    return {
        "port_returns": port_returns,
        "cov_hist_daily": cov_hist_daily,
        "cov_ewma_daily": cov_ewma_daily,
        "cov_ewma_hist": cov_ewma_eod,
        "mean_daily_vec": np.mean(returns_matrix, axis=0),
        "corr": corr,
        "ann_days": ann,
        "ann_return_pct": float(ann_return_pct),
        "calmar": calmar,
        "hist_vol_ann": hist_vol_ann,
        "ewma_vol_ann": ewma_vol_ann,
        "hist_vol_pct": hist_vol_ann * 100.0,
        "ewma_vol_pct": ewma_vol_ann * 100.0,
        "vol_regime_ratio": ewma_vol_ann / max(hist_vol_ann, 1e-12),
        "max_drawdown_pct": max_drawdown_pct,
        "port_beta": port_beta,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "skewness": skewness,
        "kurtosis": excess_kurtosis,
        "div_ratio": float(div_ratio),
        "div_benefit_pct": float(div_benefit_pct),
        "enb": enb,
        "vol_series_hist": vol_series_hist,
        "vol_series_ewma": vol_series_ewma,
        "dd_series": dd_series,
        "chart_dates": chart_dates,
    }
