# ThetaPane Quantitative Risk Engine (`api.thetapane.com`)

FastAPI + NumPy/SciPy quantitative portfolio risk engine powering `terminal.thetapane.com`.

## Quantitative Modules Verified
- **Core Risk (`app/quant/metrics.py`)**: Exact simple-return portfolio aggregation (`R_p = w'r`), sample & RiskMetrics EWMA covariance (`lambda = 0.90/0.94/0.97`), rolling volatility, underwater max drawdown, aligned benchmark Beta, Sharpe, exact LPM2 Sortino downside deviation, unbiased skewness/excess kurtosis, PSD correlation matrix, Diversification Ratio, and Herfindahl ENB.
- **VaR & FRTB ES (`app/quant/var_es.py`)**: Side-by-side Historical Simulation (Acerbi–Tasche continuous ES tail integral), Parametric Gaussian closed-form, and Antithetic Variance-Matched Multivariate Student-t (`df = 5`, 10,000 Cholesky paths) at **99% VaR** and **97.5% Expected Shortfall (FRTB)**.
- **Regulatory Backtesting (`app/quant/backtesting.py`)**: Zero-lookahead 250-day rolling out-of-sample backtest with exact Kupiec POF (`LR_uc`), Christoffersen Independence (`LR_ind`), Conditional Coverage (`LR_cc`), Markov transition matrix (`n00..n11`), and BCBS Basel Traffic Light zones.
- **Euler Attribution (`app/quant/attribution.py`)**: Exact Component VaR (`sum(cVaR_i) == VaR_p`), Marginal VaR, and Cash-Substitution Incremental VaR.
- **Stress Testing (`app/quant/stress.py`)**: Historical 2008 GFC, March 2020 COVID, 2022 Rate Shock + Ridge-OLS multi-factor Custom Scenario with correlation compression (`rho -> 1`).

## Local Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8000
```

## Mathematical Verification Tests
```bash
python tests/test_quant_math.py
```

## Render + Cloudflare (`api.thetapane.com`) Deploy
1. Push `E:\ThetaPaneBackend` to a GitHub repository.
2. In Render → **New → Web Service** (or Blueprint via `render.yaml`), connect the repo.
3. Add Environment Variables: `FRED_API_KEY`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`.
4. In Render → **Settings → Custom Domains**, add `api.thetapane.com`.
5. In Cloudflare DNS, add a **CNAME** record: `api` → `<your-service>.onrender.com` (Proxied / orange cloud enabled).
