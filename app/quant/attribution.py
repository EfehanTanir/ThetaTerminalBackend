"""Euler Risk Decomposition: Component VaR, Marginal VaR & Incremental VaR.

Exact Mathematical Identities Verified:
- Portfolio variance: sigma_p^2 = w^T Sigma w
- Marginal VaR:   mVaR_i = d(VaR_p) / d(w_i) = VaR_p * (Sigma w)_i / (w^T Sigma w)
- Component VaR:  cVaR_i = w_i * mVaR_i
- Euler Additivity: sum_{i=1}^N cVaR_i === VaR_p  (exact to machine precision)
- Incremental VaR (exact cash-substitution removal):
    iVaR_i = VaR(w) - VaR(w_{-i, cash})
  where w_{-i, cash} sets position i's weight to 0 (replacing it with risk-free cash).
  This accurately yields negative iVaR for risk-reducing hedges (e.g. TLT/GLD).
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np


def compute_euler_attribution(
    assets_meta: List[Dict],
    weights: np.ndarray,
    cov_ewma_daily: np.ndarray,
    portfolio_var99_pct: float,
    notional: float,
    horizon_days: int = 1,
) -> List[Dict]:
    """Decompose total portfolio 99% VaR into exact Euler Component, Marginal, and Incremental VaR."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    N = len(w)

    port_var_daily = max(float(w @ cov_ewma_daily @ w), 1e-16)
    port_sigma_daily = float(np.sqrt(port_var_daily))
    sigma_w = cov_ewma_daily @ w

    # Effective VaR multiplier implied by the active MC 99% VaR engine: VaR_p = k_eff * sigma_p
    k_eff = portfolio_var99_pct / max(port_sigma_daily * 100.0, 1e-12)

    rows: List[Dict] = []
    for i in range(N):
        w_i = float(w[i])
        pct_contrib = float((w_i * sigma_w[i]) / port_var_daily)
        comp_var_pct = portfolio_var99_pct * pct_contrib
        comp_var_amt = (comp_var_pct / 100.0) * notional
        marginal_var_pct = float(portfolio_var99_pct * (sigma_w[i] / port_var_daily))

        # Exact cash-substitution Incremental VaR: remove position i (weight -> 0, replaced by cash)
        w_without = w.copy()
        w_without[i] = 0.0
        var_without_daily = max(0.0, float(w_without @ cov_ewma_daily @ w_without))
        sigma_without_daily = float(np.sqrt(var_without_daily))
        var_without_pct = k_eff * sigma_without_daily * 100.0
        inc_var_pct = portfolio_var99_pct - var_without_pct

        # Standalone VaR of asset i held in isolation
        asset_sigma_daily = float(np.sqrt(max(float(cov_ewma_daily[i, i]), 1e-16)))
        standalone_var_pct = k_eff * asset_sigma_daily * 100.0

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
