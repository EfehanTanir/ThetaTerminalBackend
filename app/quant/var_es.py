"""Tri-Engine Value-at-Risk (99% VaR) & FRTB Expected Shortfall (97.5% ES).

Implements three distinct quantitative risk engines side-by-side:
1. Historical Simulation (Non-Parametric Empirical):
   - Exact overlapping h-day compounded returns for horizon h.
   - Exact Acerbi–Tasche (2002) continuous interpolation for coherent Expected Shortfall.
2. Parametric Variance-Covariance (Gaussian Closed-Form):
   - Uses active EWMA covariance Sigma_ewma and sample drift mu_p.
   - Exact FRTB Normal formulas:
       VaR_alpha = -mu_p * h + Phi^{-1}(alpha) * sigma_p * sqrt(h)
       ES_alpha  = -mu_p * h + (phi(Phi^{-1}(alpha)) / (1 - alpha)) * sigma_p * sqrt(h)
3. Multivariate Student-t Monte Carlo (10,000 Paths, Cholesky Factorization, df = 5):
   - Exact variance-matched multivariate Student-t scaling:
       L_scaled = sqrt((nu - 2) / nu) * cholesky(Sigma_ewma)
     so simulated innovations have Cov(eps) === Sigma_ewma EXACTLY while preserving fat tails.
   - Antithetic variates (+Z and -Z pairs) for variance reduction & deterministic seeding.
"""
from __future__ import annotations

import hashlib
from typing import Dict
import numpy as np

from app.quant.distributions import norm_pdf, norm_ppf
from app.quant.metrics import ensure_psd


def _acerbi_tasche_var_es(losses: np.ndarray, alpha: float) -> tuple[float, float]:
    """Compute exact empirical VaR and Acerbi–Tasche (2002) continuous Expected Shortfall.

    Args:
        losses: 1D array of positive-convention losses (loss = -return).
        alpha: Confidence level in (0, 1), e.g., 0.99 or 0.975.

    Returns:
        (var_val, es_val) in the same units as `losses` (guaranteed es_val >= var_val).
    """
    x = np.sort(np.asarray(losses, dtype=float))
    n = len(x)
    if n == 0:
        return 0.0, 0.0

    var_val = float(np.quantile(x, alpha, method="linear"))

    # Exact tail integral: ES_alpha = (1 / (1 - alpha)) * integral_alpha^1 F^{-1}(u) du
    tail_mass = 1.0 - alpha
    k_exact = n * tail_mass
    k_floor = int(np.floor(k_exact))
    frac = k_exact - k_floor

    if k_floor <= 0:
        es_val = float(x[-1])
    elif k_floor >= n:
        es_val = float(np.mean(x))
    else:
        top_sum = float(np.sum(x[n - k_floor :]))
        boundary_term = frac * float(x[n - k_floor - 1])
        es_val = (top_sum + boundary_term) / k_exact

    es_val = max(es_val, var_val)
    return max(0.0, var_val), max(0.0, es_val)


def _compound_horizon_returns(daily_returns: np.ndarray, horizon_days: int) -> np.ndarray:
    """Compute overlapping h-day compounded portfolio returns."""
    if horizon_days <= 1:
        return daily_returns
    if len(daily_returns) <= horizon_days:
        raise ValueError(
            f"Insufficient return observations ({len(daily_returns)}) to compound "
            f"{horizon_days}-day horizon returns (need > {horizon_days} days)."
        )
    # Use log1p cumsum for fast, exact O(T) rolling product
    log1p_r = np.log1p(np.clip(daily_returns, -0.9999, None))
    csum = np.concatenate(([0.0], np.cumsum(log1p_r)))
    window_log = csum[horizon_days:] - csum[:-horizon_days]
    return np.expm1(window_log)


def compute_var_es_suite(
    port_returns: np.ndarray,
    weights: np.ndarray,
    mean_daily_vec: np.ndarray,
    cov_ewma_daily: np.ndarray,
    notional: float,
    horizon_days: int = 1,
    mc_paths: int = 10000,
    student_t_df: int = 5,
    seed_token: str = "thetapane",
) -> Dict:
    """Run Historical, Parametric Gaussian, and 10,000-path Student-t Monte Carlo VaR/ES."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    N = len(w)

    # ------------------------------------------------------------------
    # 1. HISTORICAL SIMULATION (Empirical Non-Parametric)
    # ------------------------------------------------------------------
    hist_h_returns = _compound_horizon_returns(port_returns, horizon_days)
    hist_losses = -hist_h_returns
    h_var95, _ = _acerbi_tasche_var_es(hist_losses, 0.95)
    h_var99, h_es99 = _acerbi_tasche_var_es(hist_losses, 0.99)
    _, h_es975 = _acerbi_tasche_var_es(hist_losses, 0.975)

    # ------------------------------------------------------------------
    # 2. PARAMETRIC (VARIANCE-COVARIANCE GAUSSIAN CLOSED-FORM)
    # ------------------------------------------------------------------
    mu_p_daily = float(w @ mean_daily_vec)
    sigma_p_daily = float(np.sqrt(max(float(w @ cov_ewma_daily @ w), 1e-16)))
    mu_h = mu_p_daily * horizon_days
    sigma_h = sigma_p_daily * np.sqrt(horizon_days)

    def _gauss_var_es(alpha: float) -> tuple[float, float]:
        z = norm_ppf(alpha)
        pdf_z = norm_pdf(z)
        v = max(0.0, -mu_h + z * sigma_h)
        e = max(v, -mu_h + (pdf_z / (1.0 - alpha)) * sigma_h)
        return v, e

    p_var95, _ = _gauss_var_es(0.95)
    p_var99, p_es99 = _gauss_var_es(0.99)
    _, p_es975 = _gauss_var_es(0.975)

    # ------------------------------------------------------------------
    # 3. MONTE CARLO (10,000 PATHS · MULTIVARIATE STUDENT-t · CHOLESKY)
    # ------------------------------------------------------------------
    # Deterministic seed per portfolio/parameter combo so UI doesn't jitter randomly
    seed_int = int(hashlib.sha256(seed_token.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)

    cov_psd = ensure_psd(cov_ewma_daily, floor=1e-12)
    chol = np.linalg.cholesky(cov_psd)

    # Exact variance-matching factor for Multivariate Student-t (df = nu > 2):
    # Cov(L Z / sqrt(chi2_nu / nu)) = (nu / (nu - 2)) * Sigma -> scale L by sqrt((nu - 2) / nu)
    nu = max(3, int(student_t_df))
    scale_t = np.sqrt((nu - 2.0) / float(nu))
    chol_t = chol * scale_t

    half_paths = mc_paths // 2
    # Simulate h daily steps with antithetic variates (+Z and -Z)
    cum_wealth = np.ones(half_paths * 2, dtype=float)
    for _ in range(horizon_days):
        z_half = rng.standard_normal(size=(half_paths, N))
        z_full = np.vstack([z_half, -z_half])  # Exact antithetic pairing -> zero sample mean drift error
        chi2_half = rng.chisquare(df=nu, size=(half_paths, 1))
        chi2_full = np.vstack([chi2_half, chi2_half])
        t_scale = np.sqrt(float(nu) / np.maximum(chi2_full, 1e-12))
        innov = (z_full @ chol_t.T) * t_scale
        step_asset_ret = mean_daily_vec[None, :] + innov
        step_port_ret = np.clip(step_asset_ret @ w, -0.99, 5.0)
        cum_wealth *= 1.0 + step_port_ret

    mc_losses = -(cum_wealth - 1.0)
    m_var95, _ = _acerbi_tasche_var_es(mc_losses, 0.95)
    m_var99, m_es99 = _acerbi_tasche_var_es(mc_losses, 0.99)
    _, m_es975 = _acerbi_tasche_var_es(mc_losses, 0.975)

    def _pack(model_id: str, v95: float, v99: float, es975: float, es99: float) -> Dict:
        return {
            "id": model_id,
            "var95Pct": round(v95 * 100.0, 4),
            "var99Pct": round(v99 * 100.0, 4),
            "es975Pct": round(es975 * 100.0, 4),
            "es99Pct": round(es99 * 100.0, 4),
            "var99Amt": round(v99 * notional, 2),
            "es975Amt": round(es975 * notional, 2),
        }

    return {
        "hist": _pack("hist", h_var95, h_var99, h_es975, h_es99),
        "param": _pack("param", p_var95, p_var99, p_es975, p_es99),
        "mc": _pack("mc", m_var95, m_var99, m_es975, m_es99),
        "horizonMeanPct": round(mu_h * 100.0, 4),
        "horizonSigmaPct": round(sigma_h * 100.0, 4),
        "studentTDf": nu,
    }
