"""Portfolio Stress Testing: Historical Crisis Regimes & OLS Custom Factor Model.

Covers:
1. 2008 Global Financial Crisis (Sep–Nov 2008 Lehman Collapse)
2. March 2020 COVID-19 Liquidity Shock (Feb 19 – Mar 23, 2020)
3. 2022 Global Rate & Duration Shock (Jan 3 – Oct 14, 2022 equity trough, Fed +300 bps cumulative)
4. Custom User Factor Scenario (Global Eq, BIST Eq, Yield Curve bps, FX %, Correlation Compression rho -> 1)

For historical crises, real cumulative window returns (start-to-end, converted to base_currency)
are used when the asset traded across the full regime window; for assets listed after or during
the crisis, shocks are imputed transparently via empirical multi-factor OLS sensitivities.
"""
from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from app.quant.metrics import TRADING_DAYS_PER_YEAR, ensure_psd

# Macro benchmark shocks during the 3 historical regimes (fallback for OLS imputation)
# `volMult` is a regime volatility & Expected Shortfall expansion multiplier.
CRISIS_FACTOR_SHOCKS = {
    "gfc2008": {"eqGlobal": -0.46, "eqBist": -0.52, "ratesBps": -180.0, "fxPct": 0.32, "volMult": 1.48},
    "covid2020": {"eqGlobal": -0.34, "eqBist": -0.29, "ratesBps": -110.0, "fxPct": 0.14, "volMult": 1.42},
    "rates2022": {"eqGlobal": -0.24, "eqBist": 0.12, "ratesBps": 300.0, "fxPct": 0.38, "volMult": 1.28},
}


def estimate_ols_factor_betas(
    returns_matrix: np.ndarray,
    factor_returns: Dict[str, np.ndarray],
) -> np.ndarray:
    """Estimate empirical factor sensitivities [beta_spx, beta_bist, beta_tlt_dur, beta_fx] via Ridge-OLS.

    Returns array of shape (N, 4) where columns correspond to:
      0: Global Equity (SPX) beta
      1: BIST Equity (XU100) beta
      2: Bond/Duration (TLT) beta (positive means moves WITH bond prices -> drops when yields rise)
      3: FX (USD/TRY) beta
    """
    T, N = returns_matrix.shape
    cols = []
    for key in ("spx", "bist", "tlt", "fx"):
        arr = factor_returns.get(key)
        if arr is not None and len(arr) == T and float(np.std(arr)) > 1e-10:
            cols.append(arr)
        else:
            cols.append(np.zeros(T, dtype=float))

    X = np.column_stack([np.ones(T)] + cols)  # Intercept + 4 factors
    # Mild Ridge regularization (lambda=1e-4 on slopes) prevents collinearity explosion
    reg = np.diag([0.0, 1e-4, 1e-4, 1e-4, 1e-4])
    XtX_inv = np.linalg.pinv(X.T @ X + reg)
    betas_full = XtX_inv @ (X.T @ returns_matrix)  # Shape (5, N)
    betas = betas_full[1:, :].T  # Shape (N, 4)
    return np.clip(betas, -3.0, 3.0)


def compute_stressed_covariance(
    cov_ewma_daily: np.ndarray,
    corr_stress: float,
) -> np.ndarray:
    """Apply correlation compression toward `corr_stress` (rho -> 1 under crisis panic).

    Sigma_stress = D * ((1 - alpha) * Corr + alpha * J_stress) * D
    where off-diagonals of Corr are pulled smoothly toward corr_stress while keeping diag = 1.
    """
    cov = ensure_psd(cov_ewma_daily)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    corr = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)

    # One-sided upward compression: never reduce an existing correlation already above corr_stress
    floor_rho = float(np.clip(corr_stress, 0.0, 0.99))
    target_corr = np.maximum(corr, floor_rho)
    np.fill_diagonal(target_corr, 1.0)

    # Pull lower off-diagonal correlations smoothly upward toward floor_rho
    alpha = 0.65 * float(np.clip(corr_stress, 0.0, 1.0))
    stressed_corr = (1.0 - alpha) * corr + alpha * target_corr
    np.fill_diagonal(stressed_corr, 1.0)

    stressed_cov = stressed_corr * np.outer(std, std)
    return ensure_psd(stressed_cov)


def compute_stress_suite(
    assets_meta: List[Dict],
    weights: np.ndarray,
    returns_matrix: np.ndarray,
    cov_ewma_daily: np.ndarray,
    mc_es975_pct: float,
    ewma_vol_ann_pct: float,
    notional: float,
    factor_returns: Dict[str, np.ndarray],
    empirical_crisis_shocks: Dict[str, Dict[str, Optional[float]]],
    custom_stress: Dict[str, float],
) -> Dict:
    """Evaluate 2008 GFC, March 2020 COVID, 2022 Rate Shock, and Custom Factor Scenario."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    N = len(w)

    betas = estimate_ols_factor_betas(returns_matrix, factor_returns)

    def _factor_implied_shock(
        i: int,
        eq_global: float,
        eq_bist: float,
        rates_bps: float,
        fx_pct: float,
    ) -> float:
        b_spx, b_bist, b_tlt, b_fx = betas[i]
        # +100 bps rate shock ≈ -12% move in long-duration TLT (~12y modified duration)
        tlt_equiv_shock = -(rates_bps / 100.0) * 0.12
        shock = b_spx * eq_global + b_bist * eq_bist + b_tlt * tlt_equiv_shock + b_fx * fx_pct
        return float(np.clip(shock, -0.85, 0.85))

    def _eval_scenario(key: str) -> Dict:
        rows = []
        total_pct = 0.0

        for i in range(N):
            meta = assets_meta[i]
            ticker = meta["ticker"]
            w_i = float(w[i])

            if key in CRISIS_FACTOR_SHOCKS:
                emp = empirical_crisis_shocks.get(key, {}).get(ticker)
                if emp is not None and np.isfinite(emp):
                    # Realized historical regime return: spot loss cannot exceed -100%, no artificial upside cap
                    asset_shock = float(max(emp, -1.0))
                else:
                    cf = CRISIS_FACTOR_SHOCKS[key]
                    asset_shock = _factor_implied_shock(
                        i,
                        eq_global=cf["eqGlobal"],
                        eq_bist=cf["eqBist"],
                        rates_bps=cf["ratesBps"],
                        fx_pct=cf["fxPct"],
                    )
            else:
                asset_shock = _factor_implied_shock(
                    i,
                    eq_global=float(custom_stress.get("eqGlobal", -18.0)) / 100.0,
                    eq_bist=float(custom_stress.get("eqBist", -22.0)) / 100.0,
                    rates_bps=float(custom_stress.get("ratesBps", 200.0)),
                    fx_pct=float(custom_stress.get("fxPct", 15.0)) / 100.0,
                )

            contrib_pct = w_i * asset_shock * 100.0
            total_pct += contrib_pct
            rows.append(
                {
                    "ticker": ticker,
                    "name": meta["name"],
                    "color": meta["color"],
                    "weightPct": round(w_i * 100.0, 4),
                    "assetShockPct": round(asset_shock * 100.0, 4),
                    "contribPct": round(contrib_pct, 4),
                    "contribAmt": round((contrib_pct / 100.0) * notional, 2),
                }
            )

        rows.sort(key=lambda r: r["contribPct"])

        if key in CRISIS_FACTOR_SHOCKS:
            vol_mult = CRISIS_FACTOR_SHOCKS[key]["volMult"]
            stressed_vol_pct = ewma_vol_ann_pct * vol_mult
            stressed_es_pct = mc_es975_pct * vol_mult
        else:
            corr_stress = float(custom_stress.get("corrStress", 0.85))
            cov_stress = compute_stressed_covariance(cov_ewma_daily, corr_stress)
            base_sigma = float(np.sqrt(max(float(w @ cov_ewma_daily @ w), 1e-16)))
            stress_sigma = float(np.sqrt(max(float(w @ cov_stress @ w), 1e-16)))
            # Include mild shock-magnitude volatility expansion
            shock_amp = 1.0 + min(0.45, abs(total_pct) / 100.0 * 0.8)
            ratio = (stress_sigma / max(base_sigma, 1e-12)) * shock_amp
            stressed_vol_pct = ewma_vol_ann_pct * ratio
            stressed_es_pct = mc_es975_pct * ratio

        return {
            "key": key,
            "totalPct": round(total_pct, 4),
            "totalAmt": round((total_pct / 100.0) * notional, 2),
            "stressedEs975Pct": round(stressed_es_pct, 4),
            "stressedVolPct": round(stressed_vol_pct, 4),
            "rows": rows,
        }

    return {
        "gfc2008": _eval_scenario("gfc2008"),
        "covid2020": _eval_scenario("covid2020"),
        "rates2022": _eval_scenario("rates2022"),
        "custom": _eval_scenario("custom"),
    }
