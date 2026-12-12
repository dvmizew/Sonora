import re
import urllib.error
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import httpx
import musicbrainzngs
from musicbrainzngs import MusicBrainzError, NetworkError, ResponseError
from rich.markup import escape

from sonora import __version__
from sonora.core.api_payloads import require_api_object, require_api_records
from sonora.core.cache import (
    DEFAULT_API_TTL_SECONDS,
    NEGATIVE_API_TTL_SECONDS,
    get_cached_api,
    set_cached_api,
)
from sonora.core.config import get_config
from sonora.core.constants import RATE_LIMIT_MUSICBRAINZ
from sonora.core.coordination import coalesce_lookup
from sonora.core.http import SESSION
from sonora.core.logger import LOG
from sonora.core.rate_limit import RateLimiter
from sonora.core.retry import retry_network_call
from sonora.core.text import (
    is_valid_uuid,
    normalize_country_name,
    normalize_language_name,
    normalize_script_name,
    normalize_str,
    safe_float,
    safe_int,
)
from sonora.core.titles import clean_title, score_artist_title_match

_MB_LIMITER = RateLimiter(
    interval_seconds=RATE_LIMIT_MUSICBRAINZ, provider="musicbrainz.org"
)
_T = TypeVar("_T")


def _is_retryable_mb_error(error: Exception) -> bool:
    if isinstance(error, NetworkError):
        # musicbrainzngs._safe_read already retried 8 times (56s backoff) when its
        # message reports "retried N times"; do not multiply into a 24x retry storm.
        return "retried " not in str(error)
    if isinstance(error, ResponseError):
        cause = getattr(error, "cause", None)
        if isinstance(cause, urllib.error.HTTPError):
            return cause.code not in (400, 404)
        return True
    return isinstance(error, (OSError, TimeoutError))


def _call_musicbrainz(func: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    return retry_network_call(
        lambda: func(*args, **kwargs),
        max_retries=3,
        initial_delay=1.5,
        rate_limiter=_MB_LIMITER,
        transient_exceptions=(
            MusicBrainzError,
            OSError,
            TimeoutError,
        ),
        retry_condition=_is_retryable_mb_error,
    )


def init_musicbrainz(
    app_name: str = "Sonora",
    version: str = __version__,
    contact: str = "https://github.com/dvmizew/Sonora",
) -> None:
    try:
        musicbrainzngs.set_useragent(app_name, version, contact)
        # Disable musicbrainzngs' internal global I/O lock; _MB_LIMITER enforces
        # cross-process 1.1s pacing without holding a mutex across network RTT.
        musicbrainzngs.set_rate_limit(False)
    except ValueError as error:
        LOG.debug(f"MusicBrainz User-Agent initialization failed: {error}")


init_musicbrainz()


@coalesce_lookup
def fetch_artist_discography(artist: str) -> list[dict[str, object]]:
    """
    Fetch and cache up to 100 MusicBrainz release-search candidates for an artist.
    Returns list of release dicts.
    """
    artist_key = normalize_str(artist)
    cache_key = f"mb_discography:{artist_key}"

    cached = get_cached_api(cache_key)
    if isinstance(cached, list):
        return cached

    try:
        result = _call_musicbrainz(
            musicbrainzngs.search_releases, artist=artist, limit=100
        )
        musicbrainz_payload = require_api_object(
            result, "MusicBrainz discography response"
        )
        releases = require_api_records(
            musicbrainz_payload.get("release-list", []),
            "MusicBrainz discography releases",
        )
        set_cached_api(cache_key, releases)
        return releases
    except (
        MusicBrainzError,
        httpx.HTTPError,
        OSError,
    ) as error:
        LOG.debug(f"MusicBrainz discography fetch failed for {artist}: {error}")
        return []


def _score_musicbrainz_candidate(
    release: dict[str, object],
    artist: str,
    album: str,
    expected_track_count: int | None = None,
    expected_medium_count: int | None = None,
    expected_advisory: str | None = None,
) -> float:
    release_title = str(release.get("title", ""))
    release_artist = ""
    artist_credit = release.get("artist-credit", [])
    if (
        isinstance(artist_credit, list)
        and artist_credit
        and isinstance(artist_credit[0], dict)
    ):
        release_artist_credit = require_api_object(
            artist_credit[0].get("artist", {}), "MusicBrainz release artist"
        )
        release_artist = str(release_artist_credit.get("name", ""))

    score = score_artist_title_match(artist, album, release_artist, release_title)
    if score <= 0.0:
        return 0.0

    album_norm = normalize_str(album)
    disambig = str(release.get("disambiguation") or "").strip().lower()
    edition_tokens = set(normalize_str(disambig).split())
    if (
        {"clean", "cleaned", "censored"}.intersection(edition_tokens)
        and "explicit" not in edition_tokens
        and "uncensored" not in edition_tokens
        and (
            expected_advisory == "Explicit"
            or not any(
                marker in album.casefold()
                for marker in ("(clean)", "(clean version)", "(censored)")
            )
        )
    ):
        return 0.0
    if (
        {"explicit", "uncensored"}.intersection(edition_tokens)
        and expected_advisory != "Explicit"
        and not any(
            marker in album.casefold()
            for marker in ("(explicit)", "(uncensored)", "[explicit]", "[uncensored]")
        )
    ):
        return 0.0

    for kw in (
        "chopped",
        "instrumental",
        "karaoke",
        "commentary",
        "acapella",
        "remix",
    ):
        if kw in disambig and kw not in album_norm:
            score -= 50.0

    if not disambig:
        score += 15.0
    elif (
        disambig in ("digital", "deluxe")
        or (disambig == "explicit" and expected_advisory == "Explicit")
        or (disambig == "clean" and expected_advisory != "Explicit")
    ):
        score += 10.0

    if expected_track_count is not None and expected_track_count > 0:
        med_track_count = safe_int(release.get("medium-track-count"))
        if med_track_count is not None:
            if med_track_count == expected_track_count:
                score += 40.0
            else:
                diff = abs(med_track_count - expected_track_count)
                ratio_diff = diff / max(expected_track_count, 1)
                if ratio_diff > 0.25:
                    score -= 60.0
                else:
                    score -= min(40.0, diff * 5.0)

    if expected_medium_count is not None and expected_medium_count > 0:
        candidate_med_count = safe_int(release.get("medium-count"))
        if candidate_med_count is not None:
            if candidate_med_count == expected_medium_count:
                score += 25.0
            else:
                score -= 50.0

    medium_list = release.get("medium-list")
    if isinstance(medium_list, list) and medium_list:
        formats = {
            str(m.get("format") or "").strip().lower()
            for m in medium_list
            if isinstance(m, dict)
        }
        if "digital media" in formats:
            score += 6.0
        elif "cd" in formats:
            score += 4.0
        elif any("vinyl" in f for f in formats):
            score += 1.0

    country = str(release.get("country") or "").upper()
    if country in ("XW", "US", "XE", "GB", "DE"):
        score += 2.0

    status = str(release.get("status") or "").strip().lower()
    if status == "official":
        score += 10.0
    elif status in ("promotion", "bootleg", "pseudo-release"):
        score -= 25.0

    return score


def _tiebreak_same_release_group(
    releases: list[dict[str, object]],
) -> dict[str, object]:
    """Select the most representative release among tied candidates of the same release group."""

    def _rank_key(rel: dict[str, object]) -> tuple[int, int, int]:
        medium_list = rel.get("medium-list")
        formats: set[str] = set()
        if isinstance(medium_list, list):
            formats = {
                str(m.get("format") or "").strip().lower()
                for m in medium_list
                if isinstance(m, dict)
            }
        fmt_priority = (
            3 if "digital media" in formats else (2 if "cd" in formats else 1)
        )
        country = str(rel.get("country") or "").upper()
        country_priority = (
            3
            if country in ("XW", "US")
            else (2 if country in ("XE", "GB", "DE") else 1)
        )
        date_digits = str(rel.get("date") or "").replace("-", "").strip()
        if len(date_digits) == 8 and date_digits.isdigit():
            date_num = int(date_digits)
        elif len(date_digits) == 6 and date_digits.isdigit():
            date_num = int(f"{date_digits}99")
        elif len(date_digits) == 4 and date_digits.isdigit():
            date_num = int(f"{date_digits}9999")
        else:
            date_num = 99999999
        return (fmt_priority, country_priority, -date_num)

    return max(releases, key=_rank_key)


@coalesce_lookup
def search_musicbrainz_release(
    artist: str,
    album: str,
    expected_track_count: int | None = None,
    expected_medium_count: int | None = None,
    *,
    expected_advisory: str | None = None,
) -> dict[str, object] | None:
    """Search MusicBrainz for an album release matching artist and album name."""
    if not album or normalize_str(album) in ["unknown album", "unknown"]:
        return None

    count_suffix = f":{expected_track_count}" if expected_track_count else ""
    med_suffix = f":m{expected_medium_count}" if expected_medium_count else ""
    cache_key = f"mb_release:v6:{normalize_str(artist)}:{normalize_str(album)}{count_suffix}{med_suffix}:{expected_advisory or ''}"
    cached = get_cached_api(cache_key)
    if isinstance(cached, dict):
        return cached
    if cached == "":
        return None

    candidates: dict[str, tuple[float, dict[str, object]]] = {}

    def consider(release: dict[str, object]) -> None:
        release_id = str(release.get("id") or "")
        score = _score_musicbrainz_candidate(
            release,
            artist,
            album,
            expected_track_count,
            expected_medium_count,
            expected_advisory,
        )
        if release_id and score >= get_config().catalog_candidate_rank_threshold:
            previous = candidates.get(release_id)
            if previous is None or score > previous[0]:
                candidates[release_id] = score, release

    album_lower = normalize_str(album)

    def consider_discography(discography_releases: list[dict[str, object]]) -> None:
        for release in discography_releases:
            release_title_value = release.get("title", "")
            release_title = normalize_str(str(release_title_value))
            if release_title == album_lower or (
                album_lower in release_title and len(album_lower) >= 4
            ):
                consider(release)

    cached_discography = get_cached_api(f"mb_discography:{normalize_str(artist)}")
    if isinstance(cached_discography, list):
        consider_discography(cached_discography)

    try:
        result = _call_musicbrainz(
            musicbrainzngs.search_releases, artist=artist, release=album, limit=10
        )
        musicbrainz_payload = require_api_object(
            result, "MusicBrainz release search response"
        )
        releases = require_api_records(
            musicbrainz_payload.get("release-list", []), "MusicBrainz releases"
        )
        for release in releases:
            consider(release)

        cleaned_album = clean_title(album)
        if (
            max((score for score, _ in candidates.values()), default=0.0) < 100.0
            and cleaned_album
            and normalize_str(cleaned_album) != normalize_str(album)
        ):
            alternative_result = _call_musicbrainz(
                musicbrainzngs.search_releases,
                artist=artist,
                release=cleaned_album,
                limit=10,
            )
            alternative_payload = require_api_object(
                alternative_result, "MusicBrainz alternative release response"
            )
            alt_releases = require_api_records(
                alternative_payload.get("release-list", []),
                "MusicBrainz alternative releases",
            )
            for release in alt_releases:
                consider(release)

        if not candidates and not isinstance(cached_discography, list):
            consider_discography(fetch_artist_discography(artist))

        ranked = sorted(candidates.values(), key=lambda entry: entry[0], reverse=True)
        target_release = ranked[0][1] if ranked else None
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            top_score = ranked[0][0]
            tied_releases = [r[1] for r in ranked if r[0] == top_score]
            top_rg_ids: set[str] = set()
            for r in tied_releases:
                rg = r.get("release-group")
                rg_id = str(rg.get("id") or "") if isinstance(rg, dict) else ""
                top_rg_ids.add(rg_id)
            if len(top_rg_ids) == 1 and "" not in top_rg_ids:
                target_release = _tiebreak_same_release_group(tied_releases)
            else:
                LOG.detail(
                    f"Ambiguous MusicBrainz release for {escape(artist)} - {escape(album)}; no edition selected"
                )
                target_release = None
        set_cached_api(cache_key, target_release)
        return target_release
    except (
        MusicBrainzError,
        OSError,
    ) as error:
        LOG.debug(f"MusicBrainz search failed for {artist} - {album}: {error}")
        return None


_NON_CANONICAL_RECORDING_TOKENS = frozenset(
    {
        "djmix",
        "live",
        "karaoke",
        "instrumental",
        "acapella",
        "commentary",
        "chopped",
        "clean",
        "cleaned",
        "censored",
    }
)


def _has_unrequested_recording_disambiguation(disambig: str, title: str) -> bool:
    if not disambig:
        return False
    title_norm = normalize_str(title)
    title_tokens = set(title_norm.split())
    if (
        "dj mix" in disambig
        and "dj mix" not in title_norm
        and "djmix" not in title_tokens
    ):
        return True
    disambig_tokens = set(disambig.split())
    return bool((_NON_CANONICAL_RECORDING_TOKENS & disambig_tokens) - title_tokens)


_ISRC_PATTERN = re.compile(r"[A-Z]{2}[A-Z0-9]{3}[0-9]{7}")


def _normalize_isrc(isrc: str | None) -> str | None:
    if not isrc or not isrc.strip():
        return None
    normalized = "".join(isrc.strip().upper().removeprefix("ISRC").split()).replace(
        "-", ""
    )
    return normalized if _ISRC_PATTERN.fullmatch(normalized) else None


def prefetch_musicbrainz_isrcs(
    isrcs: Sequence[str],
    *,
    batch_size: int = 20,
) -> int:
    """
    Batch-query MusicBrainz recordings by ISRC using Lucene OR clauses and populate
    the exact per-ISRC cache keys read by fetch_track_mbid.
    Returns the number of ISRCs newly cached.
    """
    uncached: list[str] = []
    seen: set[str] = set()
    for raw_isrc in isrcs:
        code = _normalize_isrc(raw_isrc)
        if not code or code in seen:
            continue
        seen.add(code)
        if get_cached_api(f"mb_recording_isrc:v1:{code}") is None:
            uncached.append(code)
    if len(uncached) < 2:
        return 0

    cached_count = 0
    step = max(1, min(batch_size, 40))
    for start in range(0, len(uncached), step):
        chunk = uncached[start : start + step]
        chunk_set = set(chunk)
        lucene_query = " OR ".join(f"isrc:{code}" for code in chunk)
        try:
            result = _call_musicbrainz(
                musicbrainzngs.search_recordings, query=lucene_query, limit=100
            )
            payload = require_api_object(
                result, "MusicBrainz batch ISRC search response"
            )
            records = require_api_records(
                payload.get("recording-list", []), "MusicBrainz batch recordings"
            )
        except (
            MusicBrainzError,
            OSError,
            TimeoutError,
            ValueError,
            TypeError,
        ) as error:
            LOG.debug(f"MusicBrainz batch ISRC prefetch failed: {error}")
            break

        grouped: dict[str, list[dict[str, object]]] = {code: [] for code in chunk}
        for recording in records:
            raw_isrc_list = recording.get("isrc-list")
            if not isinstance(raw_isrc_list, list):
                continue
            for rec_isrc in raw_isrc_list:
                code = _normalize_isrc(str(rec_isrc))
                if code and code in chunk_set:
                    grouped[code].append(recording)

        truncated = len(records) >= 100
        for code, matched_records in grouped.items():
            if matched_records:
                set_cached_api(
                    f"mb_recording_isrc:v1:{code}",
                    {"recording-list": matched_records},
                    expire_seconds=DEFAULT_API_TTL_SECONDS,
                )
                cached_count += 1
            elif not truncated:
                set_cached_api(
                    f"mb_recording_isrc:v1:{code}",
                    {"recording-list": []},
                    expire_seconds=NEGATIVE_API_TTL_SECONDS,
                )
                cached_count += 1

    return cached_count


@coalesce_lookup
def fetch_track_mbid(
    artist: str,
    title: str,
    isrc: str | None = None,
    duration: float | None = None,
) -> str | None:
    cleaned_title = clean_title(title)
    searches = []
    normalized_isrc = _normalize_isrc(isrc)
    if normalized_isrc:
        searches.append(
            (
                f"mb_recording_isrc:v1:{normalized_isrc}",
                {"isrc": normalized_isrc},
            )
        )
    searches.append(
        (
            f"mb_recording_search:v1:{normalize_str(artist)}:{normalize_str(cleaned_title)}",
            {"artist": artist, "recording": cleaned_title},
        )
    )
    duration_tolerance = max(8.0, get_config().single_duration_tolerance_seconds)
    try:
        for cache_key, query in searches:
            cached = get_cached_api(cache_key)
            if cached == "":
                continue
            if cached is None:
                result = _call_musicbrainz(
                    musicbrainzngs.search_recordings, **query, limit=5
                )
                payload = require_api_object(
                    result, "MusicBrainz recording search response"
                )
                set_cached_api(
                    cache_key,
                    payload,
                    expire_seconds=NEGATIVE_API_TTL_SECONDS
                    if not payload.get("recording-list")
                    else DEFAULT_API_TTL_SECONDS,
                )
            else:
                payload = require_api_object(
                    cached, "Cached MusicBrainz recording search"
                )
            records = require_api_records(
                payload.get("recording-list", []), "MusicBrainz recordings"
            )
            if not records:
                continue

            scores: dict[str, tuple[float, int]] = {}
            for recording in records:
                disambig = normalize_str(str(recording.get("disambiguation") or ""))
                if _has_unrequested_recording_disambiguation(disambig, title):
                    continue
                if duration is not None:
                    rec_length_ms = safe_float(recording.get("length"))
                    if (
                        rec_length_ms is not None
                        and rec_length_ms > 0
                        and abs((rec_length_ms / 1000.0) - duration)
                        > duration_tolerance
                    ):
                        continue
                credits = recording.get("artist-credit", [])
                recording_artist = (
                    "".join(
                        str(credit.get("artist", {}).get("name", ""))
                        + str(credit.get("joinphrase", ""))
                        if isinstance(credit, dict)
                        else str(credit)
                        for credit in credits
                    )
                    if isinstance(credits, list)
                    else ""
                )
                score = score_artist_title_match(
                    artist,
                    cleaned_title,
                    recording_artist,
                    str(recording.get("title") or ""),
                )
                recording_id = str(recording.get("id") or "")
                if score > 0 and is_valid_uuid(recording_id):
                    candidate_rank = (score, 1 if not disambig else 0)
                    previous = scores.get(recording_id)
                    if previous is None or candidate_rank > previous:
                        scores[recording_id] = candidate_rank
            ranked = sorted(scores, key=scores.__getitem__, reverse=True)
            if not ranked:
                if query.get("isrc"):
                    return None
                continue
            if len(ranked) > 1 and scores[ranked[0]] == scores[ranked[1]]:
                LOG.detail(
                    f"Ambiguous MusicBrainz recording for {escape(artist)} - {escape(title)}; identity unchanged"
                )
                return None
            return ranked[0]
        return None
    except (
        MusicBrainzError,
        OSError,
    ) as error:
        LOG.debug(f"MusicBrainz track lookup failed for {artist} - {title}: {error}")
        return None


@coalesce_lookup
def fetch_cover_art_archive_url(release_mbid: str) -> str | None:
    """
    Check if Cover Art Archive has front cover art for the given MusicBrainz release MBID.
    Returns front cover image URL or None.
    """
    if not release_mbid or not is_valid_uuid(release_mbid):
        return None
    cache_key = f"caa_url:{release_mbid}"
    cached = get_cached_api(cache_key)
    if cached is not None:
        return str(cached) if cached else None

    url = f"https://coverartarchive.org/release/{release_mbid}/front"
    try:
        response = SESSION.head(url, timeout=5)
        if response.status_code == 200:
            result_url = str(response.url) or url
            set_cached_api(cache_key, result_url)
            return result_url
        if response.status_code == 404:
            set_cached_api(cache_key, None)
    except (httpx.HTTPError, OSError) as error:
        LOG.debug(f"Cover Art Archive lookup failed: {error}")
    return None


def _parse_recording_credits(recording: dict[str, Any]) -> dict[str, object]:
    composers: list[str] = []
    lyricists: list[str] = []
    producers: list[str] = []
    remixers: list[str] = []

    artist_rels = require_api_records(
        recording.get("artist-relation-list", []),
        "MusicBrainz artist relationships",
    )
    for relationship in artist_rels:
        relationship_type = str(relationship.get("type", "")).lower()
        artist = relationship.get("artist")
        artist_name = artist.get("name") if isinstance(artist, dict) else None
        if not artist_name:
            continue
        if relationship_type in ("composer", "writer"):
            composers.append(artist_name)
        if relationship_type in ("lyricist", "writer"):
            lyricists.append(artist_name)
        if "producer" in relationship_type:
            producers.append(artist_name)
        if relationship_type == "remixer":
            remixers.append(artist_name)

    work_rels = require_api_records(
        recording.get("work-relation-list", []),
        "MusicBrainz work relationships",
    )
    work_id = None
    for work_rel in work_rels:
        work = work_rel.get("work")
        if not isinstance(work, dict):
            continue
        if work_id is None and is_valid_uuid(work.get("id")):
            work_id = work.get("id")
        work_artist_rels = require_api_records(
            work.get("artist-relation-list", []),
            "MusicBrainz work artist relationships",
        )
        for relationship in work_artist_rels:
            relationship_type = str(relationship.get("type", "")).lower()
            artist = relationship.get("artist")
            artist_name = artist.get("name") if isinstance(artist, dict) else None
            if not isinstance(artist_name, str) or not artist_name:
                continue
            if relationship_type in ("composer", "writer"):
                composers.append(artist_name)
            if relationship_type in ("lyricist", "writer"):
                lyricists.append(artist_name)

    return {
        "composer": ", ".join(dict.fromkeys(composers)) if composers else None,
        "lyricist": ", ".join(dict.fromkeys(lyricists)) if lyricists else None,
        "producers": ", ".join(dict.fromkeys(producers)) if producers else None,
        "remixer": ", ".join(dict.fromkeys(remixers)) if remixers else None,
        "musicbrainz_workid": str(work_id) if is_valid_uuid(work_id) else None,
    }


@coalesce_lookup
def fetch_musicbrainz_recording_details(
    recording_mbid: str,
) -> dict[str, object] | None:
    """
    Fetch recording credits and relationships from MusicBrainz, including
    composers, lyricists, producers, remixers, and ISRCs.
    """
    if not recording_mbid or not is_valid_uuid(recording_mbid):
        return None

    cache_key = f"mb_rec_details:v2:{recording_mbid}"
    cached = get_cached_api(cache_key)
    if isinstance(cached, dict):
        return cached
    if cached == "":
        return None

    try:
        musicbrainz_payload = _call_musicbrainz(
            musicbrainzngs.get_recording_by_id,
            recording_mbid,
            includes=[
                "artists",
                "releases",
                "isrcs",
                "work-rels",
                "work-level-rels",
                "artist-rels",
                "tags",
            ],
        )
        musicbrainz_payload = require_api_object(
            musicbrainz_payload, "MusicBrainz recording response"
        )
        recording_dict = require_api_object(
            musicbrainz_payload.get("recording"), "MusicBrainz recording"
        )
        if not recording_dict:
            return None

        isrc_list = recording_dict.get("isrc-list", [])
        isrc = str(isrc_list[0]) if isrc_list else None

        artist_credits = recording_dict.get("artist-credit", [])
        artist_id = (
            artist_credits[0].get("artist", {}).get("id")
            if artist_credits
            and isinstance(artist_credits, list)
            and isinstance(artist_credits[0], dict)
            else None
        )

        details: dict[str, object] = {
            "title": recording_dict.get("title"),
            "duration": (safe_float(recording_dict.get("length")) or 0) / 1000 or None,
            "artist": recording_dict.get("artist-credit-phrase"),
            "first-release-date": recording_dict.get("first-release-date"),
            "isrc": isrc,
            "isrcs": isrc_list,
            "disambiguation": recording_dict.get("disambiguation"),
            **_parse_recording_credits(recording_dict),
            "musicbrainz_artistid": str(artist_id)
            if is_valid_uuid(artist_id)
            else None,
        }
        set_cached_api(cache_key, details)
        return details
    except (
        MusicBrainzError,
        OSError,
    ) as error:
        LOG.debug(
            f"MusicBrainz recording details fetch failed for {recording_mbid}: {error}"
        )
        return None


def _release_track_indexes(
    release_dict: dict[str, Any],
    release_artist: str | None,
    album_artist_id: str | None,
) -> dict[str, object]:
    mediums = require_api_records(
        release_dict.get("medium-list", []), "MusicBrainz media"
    )
    media_format = None
    total_tracks = 0
    total_discs = len(mediums) if mediums else 1
    tracks_by_disc_and_position: dict[tuple[int, int], dict[str, object]] = {}
    tracks_by_mbid: dict[str, dict[str, object]] = {}
    repeated_recording_ids: set[str] = set()

    if mediums:
        media_format = mediums[0].get("format")
        for medium_idx, medium in enumerate(mediums, start=1):
            disc_num = safe_int(medium.get("position")) or medium_idx
            track_count_value = medium.get("track-count")
            disc_total_tracks = (
                int(track_count_value)
                if track_count_value and str(track_count_value).isdigit()
                else None
            )
            if disc_total_tracks:
                total_tracks += disc_total_tracks
            disc_subtitle = medium.get("title")

            for track_item in require_api_records(
                medium.get("track-list", []), "MusicBrainz medium tracks"
            ):
                pos_int = safe_int(track_item.get("position"))
                if pos_int is None:
                    continue
                recording = require_api_object(
                    track_item.get("recording", {}), "MusicBrainz track recording"
                )
                recording_id = str(recording.get("id", "")).strip()
                isrc_list = recording.get("isrc-list", [])
                recording_isrc = str(isrc_list[0]) if isrc_list else None

                track_artist = (
                    track_item.get("artist-credit-phrase")
                    or recording.get("artist-credit-phrase")
                    or release_artist
                )
                rec_artist_credits = (
                    track_item.get("artist-credit")
                    or recording.get("artist-credit")
                    or []
                )
                rec_artist_id = (
                    rec_artist_credits[0].get("artist", {}).get("id")
                    if rec_artist_credits
                    and isinstance(rec_artist_credits, list)
                    and isinstance(rec_artist_credits[0], dict)
                    else album_artist_id
                )
                rec_details: dict[str, object] = {
                    "position": pos_int,
                    "disc_number": disc_num,
                    "total_discs": total_discs,
                    "disc_total_tracks": disc_total_tracks,
                    "disc_subtitle": disc_subtitle,
                    "title": track_item.get("title") or recording.get("title"),
                    "duration": (
                        safe_float(track_item.get("length") or recording.get("length"))
                        or 0
                    )
                    / 1000
                    or None,
                    "artist": track_artist,
                    "recording_mbid": recording_id
                    if is_valid_uuid(recording_id)
                    else None,
                    "musicbrainz_artistid": str(rec_artist_id)
                    if is_valid_uuid(rec_artist_id)
                    else None,
                    "musicbrainz_albumartistid": str(album_artist_id)
                    if is_valid_uuid(album_artist_id)
                    else None,
                    "isrc": recording_isrc,
                    "isrcs": isrc_list,
                    "disambiguation": recording.get("disambiguation"),
                    **_parse_recording_credits(recording),
                }
                tracks_by_disc_and_position[(disc_num, pos_int)] = rec_details
                if is_valid_uuid(recording_id):
                    # Recording identifiers identify audio, not a unique release slot.
                    if recording_id in tracks_by_mbid:
                        repeated_recording_ids.add(recording_id)
                        tracks_by_mbid.pop(recording_id)
                    elif recording_id not in repeated_recording_ids:
                        tracks_by_mbid[recording_id] = rec_details

    return {
        "media": media_format,
        "total_tracks": total_tracks if total_tracks > 0 else None,
        "total_discs": total_discs,
        "tracks_by_disc_and_position": tracks_by_disc_and_position,
        "tracks_by_mbid": tracks_by_mbid,
    }


@coalesce_lookup
def fetch_musicbrainz_release_details(
    release_mbid: str,
) -> dict[str, object] | None:
    """
    Fetch release metadata from MusicBrainz, including barcode,
    label, catalog number, media format, country, language, and release group.
    """
    if not release_mbid or not is_valid_uuid(release_mbid):
        return None

    cache_key = f"mb_rel_details:v4:{release_mbid}"
    cached = get_cached_api(cache_key)
    if isinstance(cached, dict) and "tracks_by_disc_and_position" in cached:
        return cached
    if cached == "":
        return None

    try:
        musicbrainz_payload = _call_musicbrainz(
            musicbrainzngs.get_release_by_id,
            release_mbid,
            includes=[
                "recordings",
                "media",
                "artist-credits",
                "release-groups",
                "labels",
                "isrcs",
                "artist-rels",
                "recording-level-rels",
                "work-rels",
                "work-level-rels",
                "tags",
            ],
        )
        musicbrainz_payload = require_api_object(
            musicbrainz_payload, "MusicBrainz release response"
        )
        release_dict = require_api_object(
            musicbrainz_payload.get("release"), "MusicBrainz release"
        )
        if not release_dict:
            return None

        barcode = release_dict.get("barcode")
        country = release_dict.get("country")
        status = release_dict.get("status")

        release_group = release_dict.get("release-group", {})
        release_group_id = release_group.get("id")
        release_type = release_group.get("primary-type")

        label_name = None
        catalog_number = None
        label_mbid = None
        label_info_list = require_api_records(
            release_dict.get("label-info-list", []), "MusicBrainz label credits"
        )
        if label_info_list:
            first_label = label_info_list[0]
            label_name = first_label.get("label", {}).get("name")
            catalog_number = first_label.get("catalog-number")
            raw_label_id = first_label.get("label", {}).get("id")
            if is_valid_uuid(raw_label_id):
                label_mbid = str(raw_label_id)

        release_title = release_dict.get("title")
        release_artist = release_dict.get("artist-credit-phrase")
        artist_credits = release_dict.get("artist-credit", [])
        album_artist_id = None
        artist_sort = None
        if (
            artist_credits
            and isinstance(artist_credits, list)
            and isinstance(artist_credits[0], dict)
        ):
            primary_artist = artist_credits[0].get("artist", {})
            album_artist_id = primary_artist.get("id")
            artist_sort = primary_artist.get("sort-name")
            if not release_artist:
                release_artist = primary_artist.get("name")

        track_indexes = _release_track_indexes(
            release_dict, release_artist, album_artist_id
        )

        text_representation = release_dict.get("text-representation", {})
        language = text_representation.get("language")
        script = text_representation.get("script")

        details: dict[str, object] = {
            "title": release_title,
            "disambiguation": release_dict.get("disambiguation"),
            "album_artist": release_artist,
            "artist": release_artist,
            "barcode": barcode,
            "release_country": normalize_country_name(country),
            "release_status": status,
            "release_type": release_type,
            "musicbrainz_releasegroupid": str(release_group_id)
            if is_valid_uuid(release_group_id)
            else None,
            "musicbrainz_artistid": str(album_artist_id)
            if is_valid_uuid(album_artist_id)
            else None,
            "musicbrainz_albumartistid": str(album_artist_id)
            if is_valid_uuid(album_artist_id)
            else None,
            "label": label_name,
            "label_mbid": label_mbid,
            "catalog_number": catalog_number,
            "language": normalize_language_name(language),
            "script": normalize_script_name(script),
            "artist_sort": artist_sort,
            "date": release_dict.get("date"),
            "original_date": release_group.get("first-release-date")
            or release_dict.get("date"),
        }
        details.update(track_indexes)
        set_cached_api(cache_key, details)
        return details
    except (
        MusicBrainzError,
        OSError,
    ) as error:
        LOG.debug(
            f"MusicBrainz release details fetch failed for {release_mbid}: {error}"
        )
        return None


@coalesce_lookup
def search_musicbrainz_artists(
    query: str, limit: int = 5, *, raise_on_error: bool = False
) -> list[dict[str, Any]]:
    """
    Search MusicBrainz for artists matching query with strict rate limiting and error resilience.
    Returns list of artist dictionaries.
    """
    cache_key = f"mb_artist_search:v1:{query}:{limit}"
    cached = get_cached_api(cache_key)
    if isinstance(cached, list):
        return require_api_records(cached, "Cached MusicBrainz artists")
    try:
        artist_search_payload: Any = _call_musicbrainz(
            musicbrainzngs.search_artists, query=query, limit=limit
        )
        artist_search_payload = require_api_object(
            artist_search_payload, "MusicBrainz artist search response"
        )
        artists = require_api_records(
            artist_search_payload.get("artist-list", []), "MusicBrainz artists"
        )
        set_cached_api(cache_key, artists)
        return artists
    except (
        MusicBrainzError,
        OSError,
    ) as error:
        LOG.debug(f"MusicBrainz artist search failed for '{query}': {error}")
        if raise_on_error:
            raise
        return []
