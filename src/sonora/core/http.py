import atexit
import json
import math
import socket
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from random import SystemRandom
from typing import Any

import httpx

from sonora.core.constants import (
    RATE_LIMIT_DEEZER,
    RATE_LIMIT_DISCOGS_AUTHENTICATED,
    RATE_LIMIT_DISCOGS_UNAUTHENTICATED,
    RATE_LIMIT_FANART,
    RATE_LIMIT_GENIUS,
    RATE_LIMIT_ITUNES,
    RATE_LIMIT_LASTFM,
    RATE_LIMIT_LRCLIB,
    RATE_LIMIT_THEAUDIODB,
    USER_AGENT,
)
from sonora.core.coordination import ProviderDeferredError, wait_for_provider
from sonora.core.logger import LOG
from sonora.core.rate_limit import RateLimiter
from sonora.core.retry import (
    _dns_error,
    _dns_requests_suspended,
    _suspend_dns_requests,
)

API_RESPONSE_ERRORS = (httpx.HTTPError, json.JSONDecodeError, OSError)

_HOST_LIMITERS = {
    "itunes.apple.com": RateLimiter(RATE_LIMIT_ITUNES, provider="itunes.apple.com"),
    "api.deezer.com": RateLimiter(RATE_LIMIT_DEEZER, provider="api.deezer.com"),
    "api.discogs.com": RateLimiter(
        RATE_LIMIT_DISCOGS_AUTHENTICATED, provider="api.discogs.com"
    ),
    "www.theaudiodb.com": RateLimiter(
        RATE_LIMIT_THEAUDIODB, provider="www.theaudiodb.com"
    ),
    "lrclib.net": RateLimiter(RATE_LIMIT_LRCLIB, provider="lrclib.net"),
    "webservice.fanart.tv": RateLimiter(
        RATE_LIMIT_FANART, provider="webservice.fanart.tv"
    ),
    "api.genius.com": RateLimiter(RATE_LIMIT_GENIUS, provider="api.genius.com"),
    "ws.audioscrobbler.com": RateLimiter(
        RATE_LIMIT_LASTFM, provider="ws.audioscrobbler.com"
    ),
}


_MAX_RETRY_DELAY_SECONDS = 3600.0
_MAX_INLINE_RETRY_DELAY_SECONDS = 15.0


def parse_retry_delay(retry_after: str | None, fallback: float) -> float:
    if not retry_after:
        return fallback
    try:
        parsed = float(retry_after)
    except ValueError:
        try:
            deadline = parsedate_to_datetime(retry_after)
        except ValueError:
            return fallback
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        delay = (deadline - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(delay):
            return fallback
        return min(_MAX_RETRY_DELAY_SECONDS, max(0.0, delay))
    if not math.isfinite(parsed):
        return fallback
    return min(_MAX_RETRY_DELAY_SECONDS, max(0.0, parsed))


_retry_delay = parse_retry_delay


def download_image_bytes(url: str | None, *, timeout: float = 10.0) -> bytes | None:
    """Download image bytes from a URL, returning None on empty URL or HTTP failure."""
    if not url:
        return None
    try:
        response = SESSION.get(url, timeout=timeout)
        if response.status_code == 200:
            return response.content
    except API_RESPONSE_ERRORS as error:
        LOG.debug(f"Failed to download image from {url}: {error}")
    return None


class RetryTransport(httpx.HTTPTransport):
    """
    Transparent HTTP transport providing connection pooling and exponential backoff retries for:
    - Transient network drops and socket timeouts (httpx.TransportError, OSError)
    - Rate limit responses (HTTP 429), respecting Retry-After header
    - Server-side transient failures (HTTP 502, 503, 504)
    """

    def __init__(
        self,
        max_retries: int = 3,
        backoff_factor: float = 1.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if max_retries < 1:
            raise ValueError("max_retries must be positive")
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        # Bound concurrent waiters per host: allows polite LRCLIB overlap while
        # preventing slow rate-limited hosts (iTunes/TheAudioDB) from building
        # >60s queues under high -t and hitting ProviderDeferredError.
        self._host_semaphores: dict[str, threading.BoundedSemaphore] = {
            "lrclib.net": threading.BoundedSemaphore(2),
            "itunes.apple.com": threading.BoundedSemaphore(3),
            "www.theaudiodb.com": threading.BoundedSemaphore(3),
        }

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        semaphore = self._host_semaphores.get(request.url.host)
        if semaphore is not None:
            with semaphore:
                return self._handle_request(request)
        return self._handle_request(request)

    def _handle_request(self, request: httpx.Request) -> httpx.Response:
        limiter = _HOST_LIMITERS.get(request.url.host)
        http_retry_limit = (
            min(self.max_retries, 2)
            if request.url.host == "lrclib.net"
            else self.max_retries
        )
        attempt = 0
        while True:
            if _dns_requests_suspended():
                raise httpx.ConnectError(
                    "DNS lookup temporarily suspended after a resolver failure",
                    request=request,
                )
            try:
                if limiter is not None:
                    interval = (
                        RATE_LIMIT_DISCOGS_UNAUTHENTICATED
                        if request.url.host == "api.discogs.com"
                        and "Authorization" not in request.headers
                        else None
                    )
                    limiter.wait(interval)
                    if _dns_requests_suspended():
                        raise httpx.ConnectError(
                            "DNS lookup temporarily suspended after a resolver failure",
                            request=request,
                        )
                response = super().handle_request(request)
                if response.status_code in (429, 502, 503, 504):
                    fallback_delay = (
                        1.0
                        if request.url.host == "lrclib.net"
                        and response.status_code == 503
                        else self.backoff_factor * (2**attempt)
                    )
                    delay = _retry_delay(
                        response.headers.get("Retry-After"),
                        fallback_delay,
                    )
                    if request.url.host == "lrclib.net":
                        delay += SystemRandom().uniform(0.0, delay * 0.3)
                    shared_limiter_active = (
                        limiter is not None and not limiter._disabled
                    )
                    if shared_limiter_active:
                        wait_for_provider(request.url.host, 0, defer_seconds=delay)
                    if attempt >= http_retry_limit - 1:
                        return response
                    if delay > _MAX_INLINE_RETRY_DELAY_SECONDS:
                        if shared_limiter_active:
                            response.close()
                            raise ProviderDeferredError(
                                f"{request.url.host} requested a {delay:.0f}-second cooldown"
                            )
                        return response
                    response.close()
                    LOG.debug(
                        f"HTTP {response.status_code} for {request.url.host}. "
                        f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{http_retry_limit})..."
                    )
                    if not shared_limiter_active:
                        time.sleep(delay)
                    attempt += 1
                    continue
                return response
            except ProviderDeferredError:
                raise
            except (httpx.TransportError, OSError) as exc:
                dns_error = _dns_error(exc)
                if dns_error is not None:
                    if dns_error.errno == socket.EAI_AGAIN:
                        _suspend_dns_requests()
                    raise
                if _dns_requests_suspended():
                    raise
                if attempt >= self.max_retries - 1:
                    raise
                delay = self.backoff_factor * (2**attempt)
                LOG.debug(
                    f"HTTP transport error ({type(exc).__name__}) for {request.url.host}. "
                    f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{self.max_retries})..."
                )
                time.sleep(delay)
                attempt += 1


SESSION = httpx.Client(
    transport=RetryTransport(
        max_retries=3,
        http2=True,
        retries=0,
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=30.0,
        ),
    ),
    timeout=httpx.Timeout(timeout=10.0),
    follow_redirects=True,
    headers={"User-Agent": USER_AGENT},
)

atexit.register(SESSION.close)
