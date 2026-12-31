"""Elliptical Euler Risk Decomposition: Component VaR, Marginal VaR & Incremental VaR.

Methodology & Approximation Scope:
- Under an elliptical horizon loss model:
      VaR_p(w) = -w^T mu_h + k_tail * sqrt(w^T Sigma_h w)
  where mu_h = mu_daily * h, Sigma_h = Sigma_ewma * h, and k_tail = (VaR_p + w^T mu_h) / sigma_h.
- Elliptical Marginal VaR:
      mVaR_i = d(VaR_p) / d(w_i) = -mu_{h,i} + k_tail * (Sigma_h w)_i / sigma_h
- Elliptical Component VaR:
      cVaR_i = w_i * mVaR_i
- Additivity Identity:
      sum_{i=1}^N cVaR_i === VaR_p
  Note: This decomposition is exact for elliptical distributions (Gaussian / multivariate
  Student-t with common covariance Sigma_ewma). When scaled to finite-sample Monte Carlo or
  empirical Historical VaR, it serves as a closed-form elliptical approximation to the true
  quantile gradient rather than a finite-difference empirical derivative.
- Cash-Substitution Incremental VaR (elliptical approximation):
      iVaR_i = VaR(w) - VaR(w_{-i, cash})
  where w_{-i, cash} sets position i's weight to 0 (replacing it with risk-free cash).
"""
from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np


def compute_euler_attribution(
    assets_meta: List[Dict],
    weights: np.ndarray,
    cov_ewma_daily: np.ndarray,
    portfolio_var99_pct: float,
    notional: float,
    horizon_days: int = 1,
    mean_daily_vec: Optional[np.ndarray] = None,
) -> List[Dict]:
    """Decompose total portfolio 99% VaR into exact drift-aware Euler Component, Marginal & Incremental VaR."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    N = len(w)
    h = max(1, int(horizon_days))

    # Horizon covariance & drift in percentage units (so VaR_p in % matches directly)
    cov_h = np.asarray(cov_ewma_daily, dtype=float) * float(h)
    port_var_h = max(float(w @ cov_h @ w), 1e-16)
    port_sigma_h_pct = float(np.sqrt(port_var_h)) * 100.0
    sigma_w_h = cov_h @ w

    if mean_daily_vec is not None and len(mean_daily_vec) == N:
        mu_h_pct = np.asarray(mean_daily_vec, dtype=float) * float(h) * 100.0
    else:
        mu_h_pct = np.zeros(N, dtype=float)

    port_mu_h_pct = float(w @ mu_h_pct)

    # Pure tail dispersion multiplier k_tail: VaR_p = -w^T mu_h + k_tail * sigma_h
    k_tail = (portfolio_var99_pct + port_mu_h_pct) / max(port_sigma_h_pct, 1e-12)
    denom_var = max(portfolio_var99_pct, 1e-12)

    rows: List[Dict] = []
    for i in range(N):
        w_i = float(w[i])
        # Exact partial derivative d(VaR_p)/d(w_i)
        marginal_var_pct = float(
            -mu_h_pct[i] + k_tail * (float(sigma_w_h[i]) / max(float(np.sqrt(port_var_h)), 1e-12)) * 100.0
        )
        comp_var_pct = w_i * marginal_var_pct
        pct_contrib = comp_var_pct / denom_var
        comp_var_amt = (comp_var_pct / 100.0) * notional

        # Exact cash-substitution Incremental VaR: remove position i (weight -> 0, replaced by cash)
        w_without = w.copy()
        w_without[i] = 0.0
        var_without_h = max(0.0, float(w_without @ cov_h @ w_without))
        sigma_without_h_pct = float(np.sqrt(var_without_h)) * 100.0
        mu_without_h_pct = float(w_without @ mu_h_pct)
        var_without_pct = max(0.0, -mu_without_h_pct + k_tail * sigma_without_h_pct)
        inc_var_pct = portfolio_var99_pct - var_without_pct

        # Standalone VaR of asset i held in isolation
        asset_sigma_h_pct = float(np.sqrt(max(float(cov_h[i, i]), 1e-16))) * 100.0
        standalone_var_pct = max(0.0, -float(mu_h_pct[i]) + k_tail * asset_sigma_h_pct)

        weight_pct = w_i * 100.0
        risk_share_pct = pct_contrib * 100.0
        conc_ratio = risk_share_pct / max(weight_pct, 0.05)

        meta = assets_meta[i]
        rows.append(
            {
                "ticker": meta["ticker"],
                "name": meta["name"],
                "market": meta["market"],
                "color": meta["color"],
                "weightPct": round(weight_pct, 4),
                "riskSharePct": round(risk_share_pct, 4),
                "compVarPct": round(comp_var_pct, 4),
                "compVarAmt": round(comp_var_amt, 2),
                "marginalVarPct": round(marginal_var_pct, 4),
                "incVarPct": round(inc_var_pct, 4),
                "standaloneVarPct": round(standalone_var_pct, 4),
                "concentrationRatio": round(conc_ratio, 4),
            }
        )

    return rows
