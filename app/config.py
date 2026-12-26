"""Runtime configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _parse_csv(raw: str, default: List[str]) -> List[str]:
    if not raw or not raw.strip():
        return default
    return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "production")
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("CORS_ORIGINS", ""),
            [
                "https://terminal.thetapane.com",
                "https://thetapane.com",
                "http://localhost:5500",
                "http://127.0.0.1:5500",
                "http://localhost:8000",
            ],
        )
    )
    enforce_origin: bool = os.getenv("ENFORCE_ORIGIN", "true").lower() == "true"

    # External API keys (optional; safe fallbacks exist when absent)
    fred_api_key: str = os.getenv("FRED_API_KEY", "").strip()
    upstash_redis_url: str = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
    upstash_redis_token: str = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()

    # Cache TTLs (seconds)
    price_cache_ttl_sec: int = int(os.getenv("PRICE_CACHE_TTL_SEC", "21600"))   # 6 hours
    rf_cache_ttl_sec: int = int(os.getenv("RF_CACHE_TTL_SEC", "43200"))         # 12 hours
    crisis_cache_ttl_sec: int = int(os.getenv("CRISIS_CACHE_TTL_SEC", "604800"))  # 7 days

    # Rate limits per client IP
    rate_limit_per_min: int = int(os.getenv("RATE_LIMIT_PER_MIN", "25"))
    rate_limit_per_day: int = int(os.getenv("RATE_LIMIT_PER_DAY", "250"))

    # Compute guardrails
    max_positions: int = 25
    mc_paths: int = 10000
    mc_student_t_df: int = 5


settings = Settings()
