"""IP-based Fixed-Window Rate Limiter backed by Upstash Redis (with local fallback)."""
from __future__ import annotations

import hashlib
import os
import time
from fastapi import HTTPException, Request

from app.config import settings
from app.services.cache import cache


def _extract_client_ip(request: Request) -> str:
    """Extract authoritative client IP without trusting spoofable client headers.

    On Vercel Serverless (`api.thetapane.com`, DNS-only), Vercel's edge overwrites
    `x-vercel-forwarded-for` so external callers cannot spoof it. We never blindly
    trust `cf-connecting-ip` on a non-proxied origin.
    """
    vercel_ip = request.headers.get("x-vercel-forwarded-for") if os.getenv("VERCEL") else None
    if vercel_ip:
        return vercel_ip.split(",")[0].strip()

    # Fall back to direct socket peer IP; only inspect x-forwarded-for if behind local proxy
    peer = request.client.host if request.client else ""
    if peer and peer not in ("127.0.0.1", "::1", "localhost"):
        return peer

    xff = request.headers.get("x-forwarded-for")
    if xff:
        # Rightmost entry is appended by the nearest proxy
        return xff.split(",")[-1].strip()
    return peer or "unknown"


def enforce_rate_limit(request: Request) -> None:
    ip = _extract_client_ip(request)
    ip_hash = hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]

    now = int(time.time())
    min_bucket = now // 60
    day_bucket = now // 86400

    min_key = f"rl:m:{ip_hash}:{min_bucket}"
    day_key = f"rl:d:{ip_hash}:{day_bucket}"

    min_count = cache.incr_with_ttl(min_key, ttl_sec=65)
    if min_count > settings.rate_limit_per_min:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded ({settings.rate_limit_per_min} req/min). "
                "Please wait a moment before recalculating."
            ),
        )

    day_count = cache.incr_with_ttl(day_key, ttl_sec=86460)
    if day_count > settings.rate_limit_per_day:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Daily quota exceeded ({settings.rate_limit_per_day} req/day). "
                "Try again tomorrow or contact efehan@thetapane.com for research access."
            ),
        )


def enforce_search_rate_limit(request: Request) -> None:
    """Separate generous rate-limit bucket for live ticker autocomplete."""
    ip = _extract_client_ip(request)
    ip_hash = hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]
    min_bucket = int(time.time()) // 60
    key = f"rl:search:{ip_hash}:{min_bucket}"
    count = cache.incr_with_ttl(key, ttl_sec=65)
    if count > 90:
        raise HTTPException(
            status_code=429,
            detail="Search rate limit exceeded. Please pause briefly.",
        )
