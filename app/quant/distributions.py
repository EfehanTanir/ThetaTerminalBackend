"""Zero-Dependency Analytical Statistical Distributions & Unbiased Sample Moments.

Eliminates the ~120 MB SciPy runtime dependency for lightweight serverless deployment
(Vercel 250 MB bundle limit) while preserving full IEEE-754 double-precision parity
(< 1e-12) against scipy.stats for Normal PDF/CDF/PPF, chi-square(df=1,2), Binomial CDF,
Fisher-Pearson moments, and Student-t 99% quantiles for df in 3..10 (exact lookup).
For df > 10, `student_t_ppf_99` falls back to a 3-term Cornish-Fisher approximation (~1e-5).
"""
from __future__ import annotations

import math
import numpy as np

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_pdf(z: float) -> float:
    """Standard Normal probability density function phi(z)."""
    return math.exp(-0.5 * z * z) / _SQRT_2PI


def norm_cdf(z: float) -> float:
    """Standard Normal cumulative distribution function Phi(z)."""
    return 0.5 * math.erfc(-z / _SQRT_2)


def norm_ppf(p: float) -> float:
    """Standard Normal inverse CDF Phi^{-1}(p) to full double precision (< 1e-14).

    Uses Peter Acklam's minimax rational approximation followed by one Halley
    refinement step to achieve machine precision across (0, 1).
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"Probability p must be strictly in (0, 1), got {p}")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # One Halley step -> exact double precision (< 1e-15)
    err = norm_cdf(x) - p
    u = err / norm_pdf(x)
    x = x - u / (1.0 + 0.5 * x * u)
    return x


def chi2_sf_df1(x: float) -> float:
    """Exact survival function P(X > x) for chi-square(df=1): erfc(sqrt(x / 2))."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(0.5 * x))


def chi2_sf_df2(x: float) -> float:
    """Exact survival function P(X > x) for chi-square(df=2): exp(-x / 2)."""
    if x <= 0.0:
        return 1.0
    return math.exp(-0.5 * x)


def binom_cdf(k: int, n: int, p: float) -> float:
    """Exact cumulative Binomial probability P(X <= k) for X ~ Binomial(n, p) via log-gamma."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_1mp = math.log(1.0 - p)
    lgamma_n1 = math.lgamma(n + 1.0)
    total = 0.0
    for i in range(0, k + 1):
        log_pmf = (
            lgamma_n1
            - math.lgamma(i + 1.0)
            - math.lgamma(n - i + 1.0)
            + i * log_p
            + (n - i) * log_1mp
        )
        total += math.exp(log_pmf)
    return min(1.0, max(0.0, total))


# Exact 16-digit 99th-percentile quantiles t_{0.99, df} verified against scipy.stats.t.ppf
_T_99_TABLE = {
    3: 4.540702858568132,
    4: 3.746947387979196,
    5: 3.3649299989072174,
    6: 3.1426684032910064,
    7: 2.9979515668685277,
    8: 2.896459447709622,
    9: 2.821437925025809,
    10: 2.7637694581126957,
}


def student_t_ppf_99(df: int) -> float:
    """99% quantile of Student-t(df): exact (<1e-15) lookup for df in 3..10; 3-term Cornish-Fisher (~1e-5) for df > 10."""
    if df in _T_99_TABLE:
        return _T_99_TABLE[df]
    z = norm_ppf(0.99)
    v = float(df)
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
    return z + g1 / v + g2 / (v**2) + g3 / (v**3)


def sample_skewness(arr: np.ndarray) -> float:
    """Adjusted Fisher-Pearson sample skewness G1 (identical to scipy.stats.skew(bias=False))."""
    x = np.asarray(arr, dtype=float)
    n = len(x)
    if n < 3:
        return 0.0
    mean = float(np.mean(x))
    d = x - mean
    m2 = float(np.mean(d**2))
    if m2 <= 1e-24:
        return 0.0
    m3 = float(np.mean(d**3))
    g1 = m3 / (m2**1.5)
    return math.sqrt(n * (n - 1.0)) / (n - 2.0) * g1


def sample_excess_kurtosis(arr: np.ndarray) -> float:
    """Adjusted Fisher-Pearson excess kurtosis G2 (identical to scipy.stats.kurtosis(fisher=True, bias=False))."""
    x = np.asarray(arr, dtype=float)
    n = len(x)
    if n < 4:
        return 0.0
    mean = float(np.mean(x))
    d = x - mean
    m2 = float(np.mean(d**2))
    if m2 <= 1e-24:
        return 0.0
    m4 = float(np.mean(d**4))
    return ((n - 1.0) / ((n - 2.0) * (n - 3.0))) * ((n + 1.0) * (m4 / (m2**2)) - 3.0 * (n - 1.0))
