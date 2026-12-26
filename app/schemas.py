"""Strict Pydantic v2 request schemas with anti-abuse compute guardrails."""
from __future__ import annotations

import re
from typing import Literal, List, Optional
from pydantic import BaseModel, Field, field_validator

TICKER_RE = re.compile(r"^[A-Z0-9.\-^=]{1,16}$")


class PositionInput(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=16)
    weight: float = Field(..., gt=0.0, le=10000.0)

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, v: str) -> str:
        clean = v.strip().upper()
        if not TICKER_RE.match(clean):
            raise ValueError(f"Invalid ticker symbol format: {v!r}")
        return clean


class CustomStressInput(BaseModel):
    eqGlobal: float = Field(default=-18.0, ge=-80.0, le=50.0)
    eqBist: float = Field(default=-22.0, ge=-80.0, le=50.0)
    ratesBps: float = Field(default=200.0, ge=-500.0, le=1000.0)
    fxPct: float = Field(default=15.0, ge=-50.0, le=100.0)
    corrStress: float = Field(default=0.85, ge=0.0, le=1.0)


class RiskSuiteRequest(BaseModel):
    base_currency: Literal["USD", "TRY", "EUR"] = "USD"
    notional_value: float = Field(default=10_000_000.0, ge=1_000.0, le=1e12)
    lookback_days: Literal[252, 500, 1000] = 252
    horizon_days: Literal[1, 10] = 1
    ewma_lambda: Literal[0.90, 0.94, 0.97] = 0.94
    benchmark: Literal["SPX", "XU100", "MSCI"] = "SPX"
    risk_free_rate_pct: Optional[float] = Field(default=None, ge=-5.0, le=80.0)
    positions: List[PositionInput] = Field(..., min_length=1, max_length=25)
    custom_stress_vector: CustomStressInput = Field(default_factory=CustomStressInput)

    @field_validator("positions")
    @classmethod
    def merge_or_check_positions(cls, items: List[PositionInput]) -> List[PositionInput]:
        if not items:
            raise ValueError("At least one portfolio position is required.")
        merged = {}
        for item in items:
            merged[item.ticker] = merged.get(item.ticker, 0.0) + float(item.weight)
        result = [PositionInput(ticker=k, weight=w) for k, w in merged.items() if w > 0]
        if not result:
            raise ValueError("Portfolio weights must sum to a positive value.")
        return result
