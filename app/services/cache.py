"""Hybrid Upstash Redis REST + In-Memory TTL Cache.

Uses Upstash Redis over HTTPS when UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN
are configured; automatically falls back to a thread-safe local TTL cache for dev/tests.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Optional
import urllib.request
import urllib.error

from app.config import settings


class HybridCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local: dict[str, tuple[float, str]] = {}

    @property
    def redis_enabled(self) -> bool:
        return bool(settings.upstash_redis_url and settings.upstash_redis_token)

    def _redis_cmd(self, command: list[Any]) -> Optional[Any]:
        if not self.redis_enabled:
            return None
        payload = json.dumps(command).encode("utf-8")
        req = urllib.request.Request(
            url=settings.upstash_redis_url,
            data=payload,
            headers={
                "Authorization": f"Bearer {settings.upstash_redis_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("result")
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None

    def get_json(self, key: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            entry = self._local.get(key)
            if entry and entry[0] > now:
                return json.loads(entry[1])
            if entry:
                self._local.pop(key, None)

        if self.redis_enabled:
            raw = self._redis_cmd(["GET", key])
            if isinstance(raw, str):
                try:
                    val = json.loads(raw)
                    with self._lock:
                        self._local[key] = (now + 300.0, raw)
                    return val
                except ValueError:
                    return None
        return None

    def set_json(self, key: str, value: Any, ttl_sec: int) -> None:
        raw = json.dumps(value)
        expires = time.time() + max(1, ttl_sec)
        with self._lock:
            # Keep local cache bounded
            if len(self._local) > 512:
                now = time.time()
                self._local = {k: v for k, v in self._local.items() if v[0] > now}
            self._local[key] = (expires, raw)

        if self.redis_enabled:
            self._redis_cmd(["SET", key, raw, "EX", int(ttl_sec)])

    def incr_with_ttl(self, key: str, ttl_sec: int) -> int:
        if self.redis_enabled:
            count = self._redis_cmd(["INCR", key])
            if isinstance(count, int):
                if count == 1:
                    self._redis_cmd(["EXPIRE", key, int(ttl_sec)])
                return count

        now = time.time()
        with self._lock:
            entry = self._local.get(key)
            if entry and entry[0] > now:
                cnt = int(entry[1]) + 1
                self._local[key] = (entry[0], str(cnt))
                return cnt
            self._local[key] = (now + ttl_sec, "1")
            return 1


cache = HybridCache()
