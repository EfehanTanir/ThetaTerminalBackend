"""Rigorous Mathematical Verification Suite for ThetaPane Quantitative Risk Engine.

Independently verifies every financial formula against analytical textbook results and
structural invariants (Euler additivity, zero look-ahead bias, Student-t covariance
matching, Acerbi–Tasche ES, Kupiec/Christoffersen LR tests, LPM2 Sortino, Basel zones).
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from scipy import stats

from app.quant.attribution import compute_euler_attribution
from app.quant.backtesting import evaluate_backtest_statistics, run_rolling_backtest
from app.quant.distributions import (
    binom_cdf,
    chi2_sf_df1,
    chi2_sf_df2,
    norm_pdf,
    norm_ppf,
    sample_excess_kurtosis,
    sample_skewness,
    student_t_ppf_99,
)
from app.quant.metrics import (
    TRADING_DAYS_PER_YEAR,
    compute_core_metrics,
    compute_ewma_covariance,
    compute_sample_covariance,
)
from app.quant.stress import compute_stress_suite, compute_stressed_covariance
from app.quant.var_es import _acerbi_tasche_var_es, _compound_horizon_returns, compute_var_es_suite
from app.services.market_data import _convert_series_to_base, infer_asset_currency_and_market
from app.services.rate_limit import _extract_client_ip
from app.main import _check_origin_guard, _extract_origin_from_url
from fastapi import HTTPException
import pandas as pd


def test_ewma_multivariate_equals_univariate() -> None:
    rng = np.random.default_rng(42)
    T, N = 300, 4
    R = rng.normal(0.0, 0.015, size=(T, N))
    w = np.array([0.4, 0.3, 0.2, 0.1])
    lam = 0.94

    cov_T, _ = compute_ewma_covariance(R, lam=lam)
    mv_var = float(w @ cov_T @ w)

    # Independent univariate EWMA on scalar R_p = R @ w with identical 20-day init (recursion from t=20)
    rp = R @ w
    init_len = 20
    u_var = float(np.var(rp[:init_len], ddof=1))
    for t in range(init_len, T):
        u_var = lam * u_var + (1.0 - lam) * (rp[t] ** 2)

    assert math.isclose(mv_var, u_var, rel_tol=1e-11, abs_tol=1e-14), (
        f"Multivariate EWMA ({mv_var}) != Univariate EWMA ({u_var})"
    )


def test_lpm2_sortino_and_max_drawdown_exact() -> None:
    # Deterministic 5-day return path: +10%, -20%, +5%, -10%, +15%
    # Wealth: 1.10, 0.88 (DD=-20%), 0.924, 0.8316 (DD=-24.4%), 0.95634
    r = np.array([[0.10], [-0.20], [0.05], [-0.10], [0.15]])
    w = np.array([1.0])
    dates = [f"2026-01-0{i}" for i in range(1, 6)]
    res = compute_core_metrics(r, w, r[:, 0], dates, ewma_lambda=0.94, rf_annual_pct=0.0)

    expected_max_dd = ((0.8316 - 1.10) / 1.10) * 100.0  # -24.40%
    assert math.isclose(res["max_drawdown_pct"], expected_max_dd, abs_tol=1e-9), (
        f"Max DD mismatch: {res['max_drawdown_pct']} vs {expected_max_dd}"
    )

    # Exact LPM2 Sortino (rf=0): TDD = sqrt((0 + 0.04 + 0 + 0.01 + 0) / 5) = sqrt(0.01) = 0.10
    mean_r = float(np.mean(r))
    expected_sortino = (mean_r / 0.10) * math.sqrt(TRADING_DAYS_PER_YEAR)
    assert math.isclose(res["sortino"], expected_sortino, rel_tol=1e-9), (
        f"LPM2 Sortino mismatch: {res['sortino']} vs {expected_sortino}"
    )
    assert math.isclose(res["port_beta"], 1.0, abs_tol=1e-9)

    # Exact CAGR & Calmar Ratio verification (not Sharpe*Vol!)
    final_wealth = 1.10 * 0.80 * 1.05 * 0.90 * 1.15  # 0.95634
    expected_cagr_pct = (final_wealth ** (TRADING_DAYS_PER_YEAR / 5.0) - 1.0) * 100.0
    expected_calmar = expected_cagr_pct / abs(expected_max_dd)
    assert math.isclose(res["ann_return_pct"], expected_cagr_pct, rel_tol=1e-9)
    assert math.isclose(res["calmar"], expected_calmar, rel_tol=1e-9)

    # KPI <-> Chart alignment invariants
    assert math.isclose(res["vol_series_ewma"][-1], res["ewma_vol_pct"], abs_tol=1e-3)
    assert math.isclose(min(res["dd_series"]), res["max_drawdown_pct"], abs_tol=1e-3)

    # Zero-drawdown monotone asset -> Calmar must be None (never Infinity/NaN)
    r_mono = np.full((30, 1), 0.001)
    res_mono = compute_core_metrics(r_mono, np.array([1.0]), r_mono[:, 0], [f"D{i}" for i in range(30)])
    assert res_mono["calmar"] is None
    # Flat benchmark (var == 0) -> Beta must honestly return None, NOT silently 1.0
    assert res_mono["port_beta"] is None

    # Day-1 loss (-10% followed by recoveries) MUST record -10.0% Max Drawdown from initial NAV 1.0
    r_day1 = np.array([[-0.10], [0.04], [0.03], [0.02], [0.02]])
    res_day1 = compute_core_metrics(r_day1, np.array([1.0]), r_day1[:, 0], [f"D{i}" for i in range(5)])
    assert math.isclose(res_day1["max_drawdown_pct"], -10.0, abs_tol=1e-9), (
        f"Day-1 loss drawdown missed: got {res_day1['max_drawdown_pct']}"
    )


def test_acerbi_tasche_continuous_es() -> None:
    # 10 sorted losses: 1..10. At alpha = 0.75 -> tail mass 0.25 -> k_exact = 2.5
    # Exact ES = (10 + 9 + 0.5 * 8) / 2.5 = 23 / 2.5 = 9.2
    losses = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    var_val, es_val = _acerbi_tasche_var_es(losses, alpha=0.75)
    assert math.isclose(es_val, 9.2, abs_tol=1e-12), f"Acerbi-Tasche ES mismatch: {es_val} != 9.2"
    assert es_val >= var_val


def test_var_es_parametric_frtb_and_student_t_mc() -> None:
    rng = np.random.default_rng(7)
    T, N = 500, 3
    cov_true = np.array(
        [
            [0.0004, 0.00012, -0.00005],
            [0.00012, 0.00025, 0.00002],
            [-0.00005, 0.00002, 0.00010],
        ]
    )
    L = np.linalg.cholesky(cov_true)
    R = rng.standard_normal((T, N)) @ L.T
    w = np.array([0.5, 0.3, 0.2])
    port_r = R @ w
    mean_zero = np.zeros(N)

    out = compute_var_es_suite(
        port_returns=port_r,
        weights=w,
        mean_daily_vec=mean_zero,
        cov_ewma_daily=cov_true,
        notional=10_000_000.0,
        horizon_days=1,
        mc_paths=20000,
        student_t_df=5,
        seed_token="unit-test",
    )

    sigma_p = math.sqrt(float(w @ cov_true @ w))
    expected_param_var99 = stats.norm.ppf(0.99) * sigma_p * 100.0
    expected_param_es975 = (stats.norm.pdf(stats.norm.ppf(0.975)) / 0.025) * sigma_p * 100.0

    assert math.isclose(out["param"]["var99Pct"], expected_param_var99, abs_tol=1e-3)
    assert math.isclose(out["param"]["es975Pct"], expected_param_es975, abs_tol=1e-3)

    # Under fat-tailed Student-t(nu=5), MC 97.5% ES MUST exceed Gaussian 97.5% ES
    assert out["mc"]["es975Pct"] > out["param"]["es975Pct"], (
        f"Student-t ES ({out['mc']['es975Pct']}) should exceed Gaussian ES ({out['param']['es975Pct']})"
    )
    # Coherent monotonicity across all three models
    for k in ("hist", "param", "mc"):
        m = out[k]
        assert m["var99Pct"] >= m["var95Pct"]
        assert m["es99Pct"] >= m["es975Pct"]

    # Horizon compounding must raise ValueError when len <= horizon_days (never silently return 1D)
    try:
        _compound_horizon_returns(np.array([0.01, -0.02, 0.005]), horizon_days=10)
        raise AssertionError("Expected ValueError for horizon_days >= len(returns)")
    except ValueError:
        pass


def test_euler_attribution_exact_additivity_and_hedge_sign() -> None:
    # Asset 0 & 1 positively correlated equities; Asset 2 negatively correlated Treasury hedge
    cov = np.array(
        [
            [0.00050, 0.00020, -0.00010],
            [0.00020, 0.00030, -0.00008],
            [-0.00010, -0.00008, 0.00012],
        ]
    )
    w = np.array([0.50, 0.35, 0.15])
    meta = [
        {"ticker": "EQ1", "name": "EQ1", "market": "US", "color": "#E4E4E7"},
        {"ticker": "EQ2", "name": "EQ2", "market": "US", "color": "#A1A1AA"},
        {"ticker": "TLT", "name": "TLT", "market": "US", "color": "#71717A"},
    ]
    var_p = 3.25
    notional = 10_000_000.0

    rows = compute_euler_attribution(meta, w, cov, var_p, notional)
    sum_cvar = sum(r["compVarPct"] for r in rows)
    sum_share = sum(r["riskSharePct"] for r in rows)
    sum_amt = sum(r["compVarAmt"] for r in rows)

    assert math.isclose(sum_cvar, var_p, abs_tol=1e-3), f"Euler sum {sum_cvar} != {var_p}"
    assert math.isclose(sum_share, 100.0, abs_tol=1e-2), f"Risk share sum {sum_share} != 100%"
    assert math.isclose(sum_amt, (var_p / 100.0) * notional, rel_tol=1e-4)

    # Hedge asset TLT must show negative Component VaR, Marginal VaR, and Incremental VaR!
    tlt = next(r for r in rows if r["ticker"] == "TLT")
    assert tlt["compVarPct"] < 0 and tlt["marginalVarPct"] < 0 and tlt["incVarPct"] < 0, (
        f"Expected negative hedge contributions for TLT, got: {tlt}"
    )

    # Drift-aware 10-day Euler attribution must ALSO preserve exact additivity!
    mu_daily = np.array([0.0008, 0.0005, 0.0014])
    rows_10d = compute_euler_attribution(
        meta, w, cov, portfolio_var99_pct=9.80, notional=notional, horizon_days=10, mean_daily_vec=mu_daily
    )
    assert math.isclose(sum(r["compVarPct"] for r in rows_10d), 9.80, abs_tol=1e-3)
    assert math.isclose(sum(r["riskSharePct"] for r in rows_10d), 100.0, abs_tol=1e-2)


def test_kupiec_christoffersen_basel_and_zero_lookahead() -> None:
    T = 250
    env = np.full(T, 0.02)

    # Case A: 0 breaches (boundary 0*ln(0) check -> LR_uc = -2 * 250 * ln(0.99) = 5.025168)
    r_zero = np.zeros(T)
    st0 = evaluate_backtest_statistics(r_zero, env, alpha=0.01)
    expected_lr0 = -2.0 * T * math.log(0.99)
    assert math.isclose(st0["lrUc"], expected_lr0, abs_tol=1e-3)
    assert st0["zone"] == "green" and st0["multiplier"] == "3.00"

    # Case B: 3 dispersed breaches -> Green Zone, Kupiec PASS, Christoffersen Independent PASS
    r_disp = np.zeros(T)
    r_disp[[30, 110, 210]] = -0.04
    st_disp = evaluate_backtest_statistics(r_disp, env, alpha=0.01)
    assert st_disp["breaches"] == 3 and st_disp["n11"] == 0
    assert st_disp["zone"] == "green" and st_disp["passUc"] and st_disp["passInd"] and st_disp["passCc"]

    # Case C: 4 consecutive clustered breaches -> Green on count, but Christoffersen REJECTS independence!
    r_clust = np.zeros(T)
    r_clust[[100, 101, 102, 103]] = -0.04
    st_clust = evaluate_backtest_statistics(r_clust, env, alpha=0.01)
    assert st_clust["breaches"] == 4 and st_clust["n11"] == 3
    assert not st_clust["passInd"], f"Christoffersen must fail on 4 consecutive breaches: {st_clust}"

    # Case D: 7 breaches -> Yellow Zone k = 3.65 (+0.65)
    r_yel = np.zeros(T)
    r_yel[[10, 40, 70, 100, 130, 160, 190]] = -0.04
    st_yel = evaluate_backtest_statistics(r_yel, env, alpha=0.01)
    assert st_yel["zone"] == "yellow" and st_yel["multiplier"] == "3.65"

    # Case E: 11 breaches -> Red Zone k = 4.00 (+1.00)
    r_red = np.zeros(T)
    r_red[list(range(10, 230, 20))] = -0.04
    st_red = evaluate_backtest_statistics(r_red, env, alpha=0.01)
    assert st_red["zone"] == "red" and st_red["multiplier"] == "4.00"

    # Case E2: Short sample (T = 100) exact Binomial BCBS check (no broken linear 250/T scaling!)
    # At T=100, p=0.01: x=2 -> F(2)=92.06% < 95% => GREEN (naive linear scaling gave 5 => Yellow!)
    # x=4 -> F(4)=99.66% => YELLOW (naive linear scaling gave 10 => Red!)
    # x=6 -> F(6)=99.993% >= 99.99% => RED
    env100 = np.full(100, 0.02)
    r100_2 = np.zeros(100); r100_2[[15, 65]] = -0.04
    st100_2 = evaluate_backtest_statistics(r100_2, env100, alpha=0.01)
    assert st100_2["zone"] == "green" and st100_2["multiplier"] == "3.00", f"T=100,x=2 must be green: {st100_2}"

    r100_4 = np.zeros(100); r100_4[[10, 30, 50, 70]] = -0.04
    st100_4 = evaluate_backtest_statistics(r100_4, env100, alpha=0.01)
    assert st100_4["zone"] == "yellow", f"T=100,x=4 must be yellow: {st100_4}"

    r100_6 = np.zeros(100); r100_6[[5, 20, 35, 50, 65, 80]] = -0.04
    st100_6 = evaluate_backtest_statistics(r100_6, env100, alpha=0.01)
    assert st100_6["zone"] == "red" and st100_6["multiplier"] == "4.00", f"T=100,x=6 must be red: {st100_6}"

    # Case F: Zero look-ahead bias check in run_rolling_backtest
    rng = np.random.default_rng(123)
    full_r = rng.normal(0.0, 0.012, size=520)
    full_dates = [f"D{i}" for i in range(520)]
    bt_base = run_rolling_backtest(full_r, full_dates, ewma_lambda=0.94, test_days=250)

    # Perturb the final day (day 519 -> backtest index 249); forecast for index 249 MUST NOT change!
    full_r_mod = full_r.copy()
    full_r_mod[-1] = -0.25
    bt_mod = run_rolling_backtest(full_r_mod, full_dates, ewma_lambda=0.94, test_days=250)
    for model_key in ("mc", "hist", "param"):
        assert bt_base["envelopesPct"][model_key][-1] == bt_mod["envelopesPct"][model_key][-1], (
            f"Look-ahead bias detected in {model_key} backtest!"
        )

    # Case G: Live-aligned backtest check — MC (Student-t + EWMA + drift) >= Param (Gaussian + EWMA + drift)
    for m_v, p_v in zip(bt_base["envelopesPct"]["mc"], bt_base["envelopesPct"]["param"]):
        assert m_v >= p_v - 1e-6, f"Student-t EWMA VaR ({m_v}) < Gaussian EWMA VaR ({p_v})"

    # Case H: Short history (< 60 days) must raise ValueError cleanly (no empty past slice / no look-ahead)
    try:
        run_rolling_backtest(full_r[:50], full_dates[:50], ewma_lambda=0.94, test_days=250)
        raise AssertionError("Expected ValueError for short history (< 60 days)")
    except ValueError:
        pass


def test_stress_correlation_compression_psd_and_vol_increase() -> None:
    cov = np.array([[0.0004, 0.00005], [0.00005, 0.0004]])
    w = np.array([0.5, 0.5])
    cov_s = compute_stressed_covariance(cov, corr_stress=0.90)
    eigvals = np.linalg.eigvalsh(cov_s)
    assert np.all(eigvals > 0), "Stressed covariance must be positive definite"
    assert float(w @ cov_s @ w) > float(w @ cov @ w), "Correlation compression must increase diversified portfolio variance"

    # One-sided upward stress check: existing correlation 0.92 MUST NOT drop when corr_stress=0.85
    cov_hi = np.array([[0.0004, 0.000368], [0.000368, 0.0004]])  # rho = 0.92
    cov_hi_s = compute_stressed_covariance(cov_hi, corr_stress=0.85)
    rho_after = cov_hi_s[0, 1] / math.sqrt(cov_hi_s[0, 0] * cov_hi_s[1, 1])
    assert rho_after >= 0.92 - 1e-9, f"Stress reduced existing high correlation: {rho_after} < 0.92"

    # Realized empirical crisis returns must NOT be artificially clipped at +150%
    rng = np.random.default_rng(11)
    ret_mat = rng.normal(0.0, 0.01, size=(100, 2))
    st_out = compute_stress_suite(
        assets_meta=[
            {"ticker": "THYAO.IS", "name": "THYAO.IS", "color": "#E4E4E7"},
            {"ticker": "NVDA", "name": "NVDA", "color": "#A1A1AA"},
        ],
        weights=np.array([0.5, 0.5]),
        returns_matrix=ret_mat,
        cov_ewma_daily=cov,
        mc_es975_pct=4.0,
        ewma_vol_ann_pct=20.0,
        notional=1_000_000.0,
        factor_returns={},
        empirical_crisis_shocks={
            "gfc2008": {"THYAO.IS": -0.5, "NVDA": -0.5},
            "covid2020": {"THYAO.IS": -0.3, "NVDA": -0.3},
            "rates2022": {"THYAO.IS": 2.15, "NVDA": -0.55},
        },
        custom_stress={"eqGlobal": -18.0, "eqBist": -22.0, "ratesBps": 200.0, "fxPct": 15.0, "corrStress": 0.85},
    )
    thyao_row = next(r for r in st_out["rates2022"]["rows"] if r["ticker"] == "THYAO.IS")
    assert math.isclose(thyao_row["assetShockPct"], 215.0, abs_tol=1e-6), (
        f"Empirical crisis return was clipped: {thyao_row}"
    )


def test_distributions_match_scipy_machine_precision() -> None:
    for p in (0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99, 0.999):
        z_ours = norm_ppf(p)
        z_scipy = float(stats.norm.ppf(p))
        assert math.isclose(z_ours, z_scipy, rel_tol=1e-12, abs_tol=1e-12), (
            f"norm_ppf({p}): {z_ours} vs {z_scipy}"
        )
        assert math.isclose(norm_pdf(z_ours), float(stats.norm.pdf(z_scipy)), rel_tol=1e-12, abs_tol=1e-12)

    for x in (0.0, 0.05, 0.5, 3.841, 5.991, 15.0):
        assert math.isclose(chi2_sf_df1(x), float(stats.chi2.sf(x, df=1)), rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(chi2_sf_df2(x), float(stats.chi2.sf(x, df=2)), rel_tol=1e-12, abs_tol=1e-12)

    for n_b in (50, 100, 250):
        for k_b in range(0, 12):
            assert math.isclose(
                binom_cdf(k_b, n_b, 0.01),
                float(stats.binom.cdf(k_b, n_b, 0.01)),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )

    for df in (3, 4, 5, 6, 8, 10):
        assert math.isclose(student_t_ppf_99(df), float(stats.t.ppf(0.99, df=df)), rel_tol=1e-12, abs_tol=1e-12)

    rng = np.random.default_rng(99)
    sample = rng.standard_t(df=5, size=300)
    assert math.isclose(sample_skewness(sample), float(stats.skew(sample, bias=False)), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        sample_excess_kurtosis(sample),
        float(stats.kurtosis(sample, fisher=True, bias=False)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_fx_strict_conversion_and_security_guards() -> None:
    idx = ["2026-01-01", "2026-01-02"]
    s_try = pd.Series([350.0, 360.0], index=idx)
    fx_usdtry = pd.Series([35.0, 36.0], index=idx)

    # Exact TRY -> USD conversion (10.0 USD both days)
    res_usd = _convert_series_to_base(s_try, "TRY", "USD", {"USDTRY=X": fx_usdtry})
    assert math.isclose(float(res_usd.iloc[0]), 10.0, abs_tol=1e-9)
    assert math.isclose(float(res_usd.iloc[1]), 10.0, abs_tol=1e-9)

    # Missing FX MUST raise ValueError (never silently return unconverted TRY as USD!)
    try:
        _convert_series_to_base(s_try, "TRY", "USD", {"USDTRY=X": None})
        raise AssertionError("Expected ValueError when USDTRY=X is missing")
    except ValueError:
        pass

    # Unsupported currency MUST raise ValueError
    try:
        _convert_series_to_base(s_try, "BRL", "USD", {})
        raise AssertionError("Expected ValueError for unsupported currency BRL")
    except ValueError:
        pass

    # JPY -> USD uses div (JPY=X = JPY per 1 USD)
    s_jpy = pd.Series([15500.0, 15500.0], index=idx)
    fx_jpy = pd.Series([155.0, 155.0], index=idx)
    res_jpy = _convert_series_to_base(s_jpy, "JPY", "USD", {"JPY=X": fx_jpy})
    assert math.isclose(float(res_jpy.iloc[0]), 100.0, abs_tol=1e-9)

    # Origin parsing security check: must reject prefix-spoofed domains & Origin: null
    assert _extract_origin_from_url("https://thetapane.com.evil.com/steal") == "https://thetapane.com.evil.com"
    assert _extract_origin_from_url("https://terminal.thetapane.com/path?a=1") == "https://terminal.thetapane.com"

    # Non-USD crypto pair detection (BTC-TRY, ETH-EUR)
    assert infer_asset_currency_and_market("BTC-TRY") == ("TRY", "CRYPTO · TRY")
    assert infer_asset_currency_and_market("ETH-EUR") == ("EUR", "CRYPTO · EUR")

    # Bounded bfill(limit=3) must reject a 10-day missing FX gap instead of fabricating stale rates
    long_idx = [f"2026-01-{d:02d}" for d in range(1, 15)]
    s_long = pd.Series([100.0] * len(long_idx), index=long_idx)
    fx_short = pd.Series([35.0, 35.1], index=["2026-01-13", "2026-01-14"])
    try:
        _convert_series_to_base(s_long, "TRY", "USD", {"USDTRY=X": fx_short})
        raise AssertionError("Expected ValueError for >3-day missing FX prefix")
    except ValueError:
        pass

    # Origin: null must be rejected with HTTP 403
    class _DummyReq:
        def __init__(self, headers, host="203.0.113.9"):
            self.headers = headers
            self.client = type("C", (), {"host": host})()

    try:
        _check_origin_guard(_DummyReq({"origin": "null"}))
        raise AssertionError("Expected 403 on Origin: null")
    except HTTPException as exc:
        assert exc.status_code == 403

    # Spoofed x-vercel-forwarded-for must be ignored when not running on Vercel (VERCEL env unset)
    prev_vercel = os.environ.pop("VERCEL", None)
    try:
        ip = _extract_client_ip(_DummyReq({"x-vercel-forwarded-for": "1.2.3.4"}, host="198.51.100.7"))
        assert ip == "198.51.100.7", f"Spoofed x-vercel-forwarded-for was trusted outside Vercel: {ip}"
    finally:
        if prev_vercel is not None:
            os.environ["VERCEL"] = prev_vercel

    # Verify exact Student-t(nu=5) PDF formula used in charts.js matches scipy.stats.t.pdf
    sigma = 1.85
    mu = 0.06
    nu = 5
    t_scale = sigma * math.sqrt((nu - 2.0) / nu)
    c_t5 = 8.0 / (3.0 * math.pi * math.sqrt(5.0))
    for x in (-6.0, -3.0, -1.0, 0.0, 0.06, 2.5, 5.0):
        t_val = (x - mu) / t_scale
        ours = (c_t5 / t_scale) * ((1.0 + (t_val * t_val) / nu) ** -3)
        ref = float(stats.t.pdf(x, df=nu, loc=mu, scale=t_scale))
        assert math.isclose(ours, ref, rel_tol=1e-12, abs_tol=1e-14), f"t5 pdf mismatch at {x}: {ours} vs {ref}"


if __name__ == "__main__":
    tests = [
        test_distributions_match_scipy_machine_precision,
        test_ewma_multivariate_equals_univariate,
        test_lpm2_sortino_and_max_drawdown_exact,
        test_acerbi_tasche_continuous_es,
        test_var_es_parametric_frtb_and_student_t_mc,
        test_euler_attribution_exact_additivity_and_hedge_sign,
        test_kupiec_christoffersen_basel_and_zero_lookahead,
        test_stress_correlation_compression_psd_and_vol_increase,
        test_fx_strict_conversion_and_security_guards,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} MATHEMATICAL VERIFICATION TESTS PASSED!")
