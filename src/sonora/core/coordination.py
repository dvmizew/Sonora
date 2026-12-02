import functools
import hashlib
import inspect
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing, nullcontext
from contextvars import ContextVar
from typing import ParamSpec, TypeVar

from filelock import FileLock

from sonora.core.cache import api_cache_session, get_cache_dir

_P = ParamSpec("_P")
_Result = TypeVar("_Result")
_LOOKUP_LOCK_SHARDS = 4096
_HELD_LOOKUP_LOCKS: ContextVar[frozenset[str]] = ContextVar(
    "held_lookup_locks", default=frozenset()
)
_INITIALIZED_QUOTA_DBS: set[str] = set()
_INITIALIZED_QUOTA_DBS_LOCK = threading.Lock()


class ProviderDeferredError(TimeoutError):
    """Raised when a provider cooldown is too long to wait inside a command."""


def coalesce_lookup(lookup: Callable[_P, _Result]) -> Callable[_P, _Result]:
    """Let duplicate requests reuse the first caller's cache entry across processes."""
    signature = inspect.signature(lookup)

    @functools.wraps(lookup)
    def coordinated(*arguments: _P.args, **keywords: _P.kwargs) -> _Result:
        bound = signature.bind(*arguments, **keywords)
        bound.apply_defaults()
        request_identity = repr(
            (
                lookup.__module__,
                lookup.__qualname__,
                {
                    name: value
                    for name, value in bound.arguments.items()
                    if name not in {"details", "lookup_state"}
                },
            )
        )
        request_digest = hashlib.sha256(request_identity.encode("utf-8")).hexdigest()
        directory = get_cache_dir() / "coordination" / "lookups"
        directory.mkdir(parents=True, exist_ok=True)
        shard = int(request_digest[:8], 16) % _LOOKUP_LOCK_SHARDS
        lock_path = str(directory / f"lookup-{shard:04x}.lock")
        held_locks = _HELD_LOOKUP_LOCKS.get()
        lock = (
            FileLock(lock_path, timeout=180)
            if lock_path not in held_locks
            else nullcontext()
        )
        # shortcut: hash collisions serialize unrelated requests; add shards only if contention is measured.
        # Native OS locks are released on process exit; no expiring lease can overlap a slow request.
        token = _HELD_LOOKUP_LOCKS.set(held_locks | {lock_path})
        try:
            with lock, api_cache_session():
                return lookup(*arguments, **keywords)
        finally:
            _HELD_LOOKUP_LOCKS.reset(token)

    return coordinated


def wait_for_provider(
    provider: str, interval: float, *, defer_seconds: float | None = None
) -> float:
    """Pace actual dispatch across processes, including delayed worker wakeups."""
    directory = get_cache_dir() / "coordination"
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(provider.encode("utf-8")).hexdigest()
    db_path = directory / "rate_limits.db"
    db_key = str(db_path)
    with FileLock(str(directory / f"quota-{digest}.lock"), timeout=180):
        db_exists = db_path.exists() and db_path.stat().st_size > 0
        with _INITIALIZED_QUOTA_DBS_LOCK:
            needs_init = not db_exists or db_key not in _INITIALIZED_QUOTA_DBS
        with closing(sqlite3.connect(db_path, timeout=10)) as connection:
            if needs_init:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS provider_slots (provider TEXT PRIMARY KEY, next_request REAL NOT NULL)"
                )
                with _INITIALIZED_QUOTA_DBS_LOCK:
                    _INITIALIZED_QUOTA_DBS.add(db_key)
            existing = connection.execute(
                "SELECT next_request FROM provider_slots WHERE provider = ?",
                (provider,),
            ).fetchone()
            now = time.time()
            if defer_seconds is not None:
                with connection:
                    connection.execute(
                        "INSERT INTO provider_slots VALUES (?, ?) ON CONFLICT(provider) DO UPDATE SET next_request = MAX(next_request, excluded.next_request)",
                        (provider, now + defer_seconds),
                    )
                return 0.0
            slot_time = max(float(existing[0]), now) if existing else now
            delay = max(0.0, slot_time - now)
            if delay > 60:
                raise ProviderDeferredError(
                    f"{provider} requested a {delay:.0f}-second cooldown"
                )
            with connection:
                connection.execute(
                    "INSERT INTO provider_slots VALUES (?, ?) ON CONFLICT(provider) DO UPDATE SET next_request = excluded.next_request",
                    (provider, slot_time + interval),
                )
    if delay > 0:
        time.sleep(delay)
    return delay
