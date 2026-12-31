"""Regulatory VaR Backtesting & Model Validation (Zero-Lookahead 250 Trading Days).

Implements:
1. Kupiec (1995) Proportion of Failures (POF) Unconditional Coverage test: LR_uc ~ chi2(1)
2. Christoffersen (1998) First-Order Markov Independence test: LR_ind ~ chi2(1)
   and Joint Conditional Coverage test: LR_cc = LR_uc + LR_ind ~ chi2(2)
3. Basel Committee (BCBS) Traffic Light Framework at 99% VaR over 250 trading days:
   - 0..4 breaches  -> Green Zone  (k = 3.00, +0.00 add-on)
   - 5..9 breaches  -> Yellow Zone (k = 3.40, 3.50, 3.65, 3.75, 3.85)
   - 10+ breaches   -> Red Zone    (k = 4.00, +1.00 add-on)

CRITICAL: Every day t's VaR forecast uses ONLY returns strictly prior to day t (0..t-1),
eliminating all look-ahead bias.
"""
from __future__ import annotations

import math
from typing import Dict, List
import numpy as np

from app.quant.distributions import binom_cdf, chi2_sf_df1, chi2_sf_df2, norm_ppf, student_t_ppf_99


def _safe_xlogp(count: int, prob: float) -> float:
    """Compute count * ln(prob) safely handling 0 * ln(0) = 0."""
    if count <= 0:
        return 0.0
    p = max(float(prob), 1e-15)
    return float(count) * float(np.log(p))


def evaluate_backtest_statistics(
    realized_returns: np.ndarray,
    var_envelopes: np.ndarray,
    alpha: float = 0.01,
) -> Dict:
    """Evaluate Kupiec POF, Christoffersen Independence/CC, and Basel Traffic Light.

    Args:
        realized_returns: 1D array of T daily realized portfolio returns (decimal).
        var_envelopes: 1D array of T positive-convention 1-day VaR forecasts (decimal).
        alpha: Tail exception probability (0.01 for 99% VaR).
    """
    r = np.asarray(realized_returns, dtype=float)
    v = np.asarray(var_envelopes, dtype=float)
    T = len(r)
    hits_arr = (r < -v).astype(int)
    x = int(np.sum(hits_arr))
    p = float(alpha)
    phat = x / float(T) if T > 0 else 0.0

    # 1. Kupiec POF Likelihood Ratio (LR_uc)
    ll_null_uc = _safe_xlogp(T - x, 1.0 - p) + _safe_xlogp(x, p)
    ll_alt_uc = _safe_xlogp(T - x, 1.0 - phat) + _safe_xlogp(x, phat)
    lr_uc = max(0.0, -2.0 * (ll_null_uc - ll_alt_uc))
    p_val_uc = chi2_sf_df1(lr_uc)

    # 2. Christoffersen Markov Transition Matrix & Independence (LR_ind)
    n00 = n01 = n10 = n11 = 0
    for i in range(1, T):
        prev_h = int(hits_arr[i - 1])
        curr_h = int(hits_arr[i])
        if prev_h == 0 and curr_h == 0:
            n00 += 1
        elif prev_h == 0 and curr_h == 1:
            n01 += 1
        elif prev_h == 1 and curr_h == 0:
            n10 += 1
        else:
            n11 += 1

    total_trans = n00 + n01 + n10 + n11
    pi0 = n01 / float(n00 + n01) if (n00 + n01) > 0 else 0.0
    pi1 = n11 / float(n10 + n11) if (n10 + n11) > 0 else 0.0
    pi_all = (n01 + n11) / float(total_trans) if total_trans > 0 else 0.0

    ll_null_ind = _safe_xlogp(n00 + n10, 1.0 - pi_all) + _safe_xlogp(n01 + n11, pi_all)
    ll_alt_ind = (
        _safe_xlogp(n00, 1.0 - pi0)
        + _safe_xlogp(n01, pi0)
        + _safe_xlogp(n10, 1.0 - pi1)
        + _safe_xlogp(n11, pi1)
    )
    lr_ind = max(0.0, -2.0 * (ll_null_ind - ll_alt_ind))
    p_val_ind = chi2_sf_df1(lr_ind)

    # 3. Christoffersen Conditional Coverage (LR_cc = LR_uc + LR_ind ~ chi2(2))
    lr_cc = lr_uc + lr_ind
    p_val_cc = chi2_sf_df2(lr_cc)

    # 4. Exact BCBS Basel Traffic Light Classification via Cumulative Binomial Distribution
    # (BCBS 1996 / MAR30: Green < 95%, Yellow [95%, 99.99%), Red >= 99.99% under X ~ Bin(T, p)).
    # Avoids naive linear scaling (x * 250 / T) which inflates variance by (250/T)^2 when T < 250.
    cdf_val = binom_cdf(x, T, p) if T > 0 else 0.0
    if T == 250 and math.isclose(p, 0.01, abs_tol=1e-9):
        # Official discrete BCBS 250-day lookup (mathematically identical to the Binomial brackets below)
        yellow_table = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
        if x <= 4:
            zone, plus_factor = "green", 0.00
        elif x <= 9:
            zone, plus_factor = "yellow", yellow_table[x]
        else:
            zone, plus_factor = "red", 1.00
    else:
        if cdf_val < 0.95:
            zone, plus_factor = "green", 0.00
        elif cdf_val >= 0.9999:
            zone, plus_factor = "red", 1.00
        else:
            zone = "yellow"
            if cdf_val < 0.985:
                plus_factor = 0.40
            elif cdf_val < 0.995:
                plus_factor = 0.50
            elif cdf_val < 0.9985:
                plus_factor = 0.65
            elif cdf_val < 0.9996:
                plus_factor = 0.75
            else:
                plus_factor = 0.85
    multiplier = 3.00 + plus_factor

    return {
        "T": T,
        "breaches": x,
        "obsRatePct": round(phat * 100.0, 4),
        "expectedBreaches": round(T * p, 2),
        "lrUc": round(lr_uc, 4),
        "pValUc": round(p_val_uc, 4),
        "passUc": bool(p_val_uc > 0.05),
        "lrInd": round(lr_ind, 4),
        "pValInd": round(p_val_ind, 4),
        "passInd": bool(p_val_ind > 0.05),
        "lrCc": round(lr_cc, 4),
        "pValCc": round(p_val_cc, 4),
        "passCc": bool(p_val_cc > 0.05),
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "zone": zone,
        "binomCdf": round(cdf_val, 6),
        "multiplier": f"{multiplier:.2f}",
        "plusFactor": f"{plus_factor:.2f}",
        "hits": [int(h) for h in hits_arr],
    }


def run_rolling_backtest(
    full_port_returns: np.ndarray,
    full_dates: List[str],
    ewma_lambda: float = 0.94,
    test_days: int = 250,
    student_t_df: int = 5,
    lookback_days: int = 252,
) -> Dict:
    """Run strict out-of-sample rolling 1-day 99% VaR backtest matching live `var_es.py` engines.

    Models tested side-by-side (all strictly zero look-ahead using returns 0..t-1):
    - `mc`: EWMA sigma_{t|t-1} + trailing mean, scaled by variance-matched Student-t(df=nu) 99%
            quantile (exact closed-form M -> inf limit of 1D multivariate Student-t Cholesky MC)
    - `hist`: Rolling `lookback_days` Historical Simulation 99% VaR (matching dashboard WINDOW)
    - `param`: EWMA sigma_{t|t-1} + trailing mean Gaussian Parametric 99% VaR (matching live `var_es.py`)
    """
    r = np.asarray(full_port_returns, dtype=float)
    total_len = len(r)
    if total_len < 60:
        raise ValueError(
            f"Insufficient return history ({total_len} trading days) for out-of-sample VaR backtesting "
            "(minimum 60 trading days required)."
        )

    # Guarantee at least 30 warm-up observations (up to 250 when history allows) and zero look-ahead
    min_warmup = min(250, max(30, total_len - test_days))
    T = min(test_days, total_len - min_warmup)
    if T < 20:
        min_warmup = max(30, total_len - 30)
        T = total_len - min_warmup
    start_idx = total_len - T  # Guaranteed >= 30

    # Exact 99% quantile of unit-variance Student-t(nu): t_{0.99, nu} * sqrt((nu - 2) / nu)
    nu = max(3, int(student_t_df))
    z_norm_99 = norm_ppf(0.99)  # 2.326348
    z_t_99 = student_t_ppf_99(nu) * np.sqrt((nu - 2.0) / float(nu))  # ~2.6064 for nu=5

    # Pre-warm scalar EWMA variance strictly inside [0, start_idx - 1] (init_len <= start_idx always)
    init_len = min(20, start_idx)
    ewma_var = float(np.var(r[:init_len], ddof=1))
    for k in range(init_len, start_idx):
        ewma_var = ewma_lambda * ewma_var + (1.0 - ewma_lambda) * (r[k] ** 2)

    env_mc = np.empty(T, dtype=float)
    env_hist = np.empty(T, dtype=float)
    env_param = np.empty(T, dtype=float)
    realized = r[start_idx:]
    bt_dates = full_dates[start_idx:]
    hist_win = max(30, int(lookback_days))

    for i in range(T):
        t = start_idx + i
        # Strictly past rolling window [max(0, t - lookback_days), t - 1]
        win_start = max(0, t - hist_win)
        past = r[win_start:t]
        mu_roll = float(np.mean(past))
        sigma_ewma_t = np.sqrt(max(ewma_var, 1e-12))

        # 1. EWMA + Student-t (matches live MC 1D Student-t Cholesky engine with drift)
        env_mc[i] = max(1e-4, -mu_roll + z_t_99 * sigma_ewma_t)

        # 2. Historical Simulation rolling `lookback_days` 99% VaR (matches live Hist engine)
        env_hist[i] = max(1e-4, float(np.quantile(-past, 0.99, method="linear")))

        # 3. Parametric Gaussian EWMA 99% VaR (matches live Parametric EWMA engine)
        env_param[i] = max(1e-4, -mu_roll + z_norm_99 * sigma_ewma_t)

        # Update EWMA variance AFTER observing realized return r[t] for next day t+1
        ewma_var = ewma_lambda * ewma_var + (1.0 - ewma_lambda) * (r[t] ** 2)

    return {
        "dates": bt_dates,
        "warmupDays": int(start_idx),
        "returnsPct": [round(float(x) * 100.0, 4) for x in realized],
        "envelopesPct": {
            "mc": [round(float(x) * 100.0, 4) for x in env_mc],
            "hist": [round(float(x) * 100.0, 4) for x in env_hist],
            "param": [round(float(x) * 100.0, 4) for x in env_param],
        },
        "stats": {
            "mc": evaluate_backtest_statistics(realized, env_mc, alpha=0.01),
            "hist": evaluate_backtest_statistics(realized, env_hist, alpha=0.01),
            "param": evaluate_backtest_statistics(realized, env_param, alpha=0.01),
        },
    }
