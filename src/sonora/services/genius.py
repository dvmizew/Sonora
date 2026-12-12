import re

from sonora.core.api_payloads import require_api_object, require_api_records
from sonora.core.artists import extract_featured_artist_tokens
from sonora.core.cache import get_cached_api, set_cached_api
from sonora.core.config import get_config
from sonora.core.coordination import coalesce_lookup
from sonora.core.http import API_RESPONSE_ERRORS, SESSION
from sonora.core.logger import LOG
from sonora.core.text import clean_disambiguation, normalize_str
from sonora.core.titles import clean_title, score_artist_title_match


def score_genius_song_match(
    artist: str,
    title: str,
    song: dict[str, object],
    *,
    album: str | None = None,
) -> float:
    """Validate title and complete collaboration credits regardless of billing order."""
    candidate_title = str(song.get("title") or "")
    norm_title = normalize_str(clean_title(title))
    norm_candidate = normalize_str(clean_title(candidate_title))
    alphanumeric_match = norm_title == norm_candidate or re.sub(
        r"[^a-z0-9]", "", norm_title
    ) == re.sub(r"[^a-z0-9]", "", norm_candidate)
    if not alphanumeric_match:
        return 0.0
    structural_title = norm_title in {
        "intro",
        "introduction",
        "outro",
        "interlude",
    }
    if structural_title and not album:
        return 0.0
    if album:
        candidate_album = str(song.get("album") or "")
        if candidate_album:
            if normalize_str(clean_title(album)) != normalize_str(
                clean_title(candidate_album)
            ) and (
                structural_title
                or normalize_str(clean_title(album))
                != normalize_str(clean_title(title))
            ):
                return 0.0
        elif structural_title:
            # Structural titles recur across one artist's releases.
            return 0.0
    expected_artists = {
        normalize_str(name) for name in extract_featured_artist_tokens(artist)
    }
    candidate_artist = str(song.get("artist") or "")
    if structural_title and not expected_artists.intersection(
        normalize_str(name) for name in extract_featured_artist_tokens(candidate_artist)
    ):
        return 0.0
    if len(expected_artists) > 1:
        credited_artists = {
            normalize_str(name)
            for name in extract_featured_artist_tokens(
                [candidate_artist, str(song.get("featured_artists") or "")]
            )
        }
        if expected_artists != credited_artists:
            return 0.0
        candidate_artist = artist
    return score_artist_title_match(
        artist,
        title,
        candidate_artist,
        title if alphanumeric_match else candidate_title,
    )


def _normalize_genius_description(plain_description: object) -> str | None:
    if plain_description is None:
        return None
    if not isinstance(plain_description, str):
        raise TypeError("Unexpected Genius plain-text description payload")
    song_description = plain_description.strip()
    if (
        song_description in ("", "?")
        or "Lyrics for this song are unavailable" in song_description
    ):
        return None
    return song_description


def _parse_genius_song(song_genius_payload: dict[str, object]) -> dict[str, object]:
    primary_artist = require_api_object(
        song_genius_payload.get("primary_artist"), "Genius song primary artist"
    )
    primary_artists = require_api_records(
        song_genius_payload.get("primary_artists", []), "Genius primary artists"
    ) or [primary_artist]
    credited_names = [
        clean_disambiguation(str(artist["name"]))
        for artist in primary_artists
        if artist.get("name")
    ]
    plain_description = _normalize_genius_description(
        require_api_object(
            song_genius_payload.get("description", {}), "Genius description"
        ).get("plain")
    )

    genius_song_id = song_genius_payload.get("id")

    featured_list = require_api_records(
        song_genius_payload.get("featured_artists", []), "Genius featured_artists"
    )
    featured_names = [
        clean_disambiguation(str(featured["name"]))
        for featured in featured_list
        if featured.get("name")
    ]

    producer_list = require_api_records(
        song_genius_payload.get("producer_artists", []), "Genius producer_artists"
    )
    producer_names = [
        clean_disambiguation(str(producer["name"]))
        for producer in producer_list
        if producer.get("name")
    ]

    writer_list = require_api_records(
        song_genius_payload.get("writer_artists", []), "Genius writer_artists"
    )
    writer_names = [
        clean_disambiguation(str(writer["name"]))
        for writer in writer_list
        if writer.get("name")
    ]

    release_date = song_genius_payload.get("release_date")
    album_payload = song_genius_payload.get("album")
    album_name = (
        require_api_object(album_payload, "Genius song album").get("name")
        if album_payload is not None
        else None
    )
    if album_name is not None and not isinstance(album_name, str):
        raise TypeError("Genius album name must be text")

    return {
        "artist": " & ".join(credited_names),
        "title": str(song_genius_payload.get("title") or ""),
        "genius_song_id": genius_song_id,
        "description": plain_description,
        "featured_artists": ", ".join(featured_names) if featured_names else None,
        "producers": ", ".join(producer_names) if producer_names else None,
        "writers": ", ".join(writer_names) if writer_names else None,
        "release_date": release_date,
        "album": album_name,
    }


@coalesce_lookup
def lookup_genius_song_details(
    song_id: str, api_token: str | None = None
) -> dict[str, object] | None:
    """Fetch a specific Genius song without treating its stored ID as identity proof."""
    if (
        not api_token
        or not song_id.isascii()
        or not song_id.isdigit()
        or int(song_id) <= 0
    ):
        return None
    identifier = int(song_id)
    cache_key = f"genius_recording:v1:{identifier}"
    cached = get_cached_api(cache_key)
    if cached == "":
        return None
    if cached is not None:
        song_payload = require_api_object(cached, "Cached Genius song")
    else:
        try:
            response = SESSION.get(
                f"https://api.genius.com/songs/{identifier}",
                params={"text_format": "plain"},
                headers={"Authorization": f"Bearer {api_token}"},
                timeout=5,
            )
            response.raise_for_status()
            envelope = require_api_object(response.json(), "Genius song response")
            song_payload = require_api_object(
                require_api_object(
                    envelope.get("response"), "Genius song envelope"
                ).get("song"),
                "Genius song",
            )
        except API_RESPONSE_ERRORS as error:
            LOG.debug(f"Genius song lookup failed for {identifier}: {error}")
            return None
    returned_id = song_payload.get("id")
    if (
        isinstance(returned_id, bool)
        or not isinstance(returned_id, int)
        or returned_id <= 0
    ):
        raise TypeError("Genius song id must be a positive integer")
    if returned_id != identifier:
        LOG.warning(
            f"Genius returned song {returned_id} for requested ID {identifier}; result withheld"
        )
        return None
    details = _parse_genius_song(song_payload)
    if cached is None:
        set_cached_api(cache_key, song_payload)
    return details


@coalesce_lookup
def fetch_genius_song_details(
    artist: str,
    title: str,
    api_token: str | None = None,
    *,
    album: str | None = None,
) -> dict[str, object] | None:
    if not api_token or not artist or not title:
        return None

    cleaned_title = clean_title(title)
    normalized_title = normalize_str(cleaned_title)
    cache_key = (
        f"genius_song:v8:{normalize_str(artist)}:{normalize_str(title)}:"
        f"{normalize_str(album or '')}"
    )
    cached = get_cached_api(cache_key)
    if cached == "":
        return None
    if isinstance(cached, dict):
        cached_score = score_genius_song_match(artist, title, cached, album=album)
        cached_title = normalize_str(clean_title(str(cached.get("title") or "")))
        if (
            cached_score <= 0
            or cached_score < get_config().genius_match_threshold
            or (
                cached_title != normalized_title
                and re.sub(r"[^a-z0-9]", "", cached_title)
                != re.sub(r"[^a-z0-9]", "", normalized_title)
            )
        ):
            return None
        return {
            **cached,
            "description": _normalize_genius_description(cached.get("description")),
        }

    try:
        query = f"{artist} {cleaned_title}"
        search_url = "https://api.genius.com/search"
        response = SESSION.get(
            search_url,
            params={"q": query},
            headers={"Authorization": f"Bearer {api_token}"},
            timeout=5,
        )
        response.raise_for_status()
        genius_payload = require_api_object(response.json(), "Genius search response")
        search_results = require_api_object(
            genius_payload.get("response"), "Genius search envelope"
        )
        hits = require_api_records(search_results.get("hits"), "Genius search hits")
        if not hits:
            set_cached_api(cache_key, None)
            return None

        scored_hits: dict[str, tuple[float, dict[str, object]]] = {}
        expected_artists = {
            normalize_str(name) for name in extract_featured_artist_tokens(artist)
        }

        for hit in hits:
            song_candidate = require_api_object(hit.get("result"), "Genius search hit")
            candidate_artist = require_api_object(
                song_candidate.get("primary_artist"), "Genius search primary artist"
            )
            hit_artist = str(candidate_artist.get("name") or "")
            hit_title = str(song_candidate.get("title", ""))

            search_artist = (
                artist
                if len(expected_artists) > 1
                and normalize_str(hit_artist) in expected_artists
                else hit_artist
            )
            score = score_artist_title_match(artist, title, search_artist, hit_title)
            candidate_path = str(song_candidate.get("api_path") or "")
            hit_title_norm = normalize_str(clean_title(hit_title))
            title_matches = hit_title_norm == normalized_title or re.sub(
                r"[^a-z0-9]", "", hit_title_norm
            ) == re.sub(r"[^a-z0-9]", "", normalized_title)
            if (
                candidate_path
                and score > 0
                and score >= get_config().genius_match_threshold
                and title_matches
            ):
                previous_score = scored_hits.get(candidate_path, (0.0, {}))[0]
                if score > previous_score:
                    scored_hits[candidate_path] = (score, song_candidate)

        if not scored_hits:
            set_cached_api(cache_key, None)
            return None
        ranked_hits = sorted(
            scored_hits.values(), key=lambda ranked_hit: ranked_hit[0], reverse=True
        )
        tied = len(ranked_hits) > 1 and ranked_hits[0][0] == ranked_hits[1][0]
        if tied and not album:
            set_cached_api(cache_key, None)
            return None
        accepted: list[tuple[float, dict[str, object]]] = []
        incomplete_details = False
        candidates = ranked_hits[:3] if album else ranked_hits[:1]
        for _, hit in candidates:
            api_path = hit.get("api_path")
            if not isinstance(api_path, str) or not api_path.startswith("/songs/"):
                continue
            song_id = api_path.removeprefix("/songs/")
            result = lookup_genius_song_details(song_id, api_token)
            if result is None:
                incomplete_details = True
                continue
            detail_score = score_genius_song_match(artist, title, result, album=album)
            if (
                detail_score > 0
                and detail_score >= get_config().genius_match_threshold
                and (not tied or bool(result.get("album")))
            ):
                accepted.append((detail_score, result))
        if incomplete_details:
            # An unavailable candidate could be the matching release or a tie.
            return None
        accepted.sort(key=lambda candidate: candidate[0], reverse=True)
        if not accepted or (len(accepted) > 1 and accepted[0][0] == accepted[1][0]):
            set_cached_api(cache_key, None)
            return None
        _, result = accepted[0]
        set_cached_api(cache_key, result)
        return result

    except API_RESPONSE_ERRORS as error:
        LOG.debug(f"Genius song details fetch failed for {artist} - {title}: {error}")
        return None
