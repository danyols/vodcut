"""Twitch Helix API client: just enough to fetch a VOD's viewer-created clips.

Behaviour here follows the Twitch API reference as checked on 2026-11-16 (PLAN.md s.2):

  * Get Clips cannot filter by video. It filters by broadcaster and by clip *creation*
    time, so we sweep time windows and filter to the target VOD afterwards.
  * One query pages through roughly 1,000 results at most, sorted by view count. A slice
    that returns that many may be hiding more, so it is split and re-queried.
  * Rate limiting is a token bucket. The docs give no fixed number, so the client obeys
    the Ratelimit-Reset header when it gets a 429 rather than assuming a rate.
  * An app access token (client-credentials flow) is enough for both endpoints.

Networking is injected (``transport``, ``clock``, ``sleep``) so all of this is tested
against a fake, with no network and no credentials.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

TOKEN_URL = "https://id.twitch.tv/oauth2/token"  # noqa: S105 (a URL, not a secret)
API_URL = "https://api.twitch.tv/helix"
PAGE_SIZE = 100  # the documented maximum for `first`
RESULT_CAP = 900  # the docs say "approximately 1,000" per query, so treat 900 as possibly cut short
MAX_EMPTY_PAGES = 10  # an empty page may be followed by a full one, but not for ever
MAX_RETRIES = 5
MIN_SLICE = timedelta(minutes=1)  # the API truncates started_at/ended_at to the minute


class HelixError(RuntimeError):
    """A Helix request failed in a way retrying will not fix. The message says why."""


@dataclass(frozen=True)
class Response:
    status: int
    json: dict[str, Any]
    headers: dict[str, str]  # keys lower-cased


# (method, url, params, headers) -> Response
Transport = Callable[[str, str, dict[str, Any], dict[str, str]], Response]

# (slices done, slices in total, clips found so far)
Progress = Callable[[int, int, int], None]


@dataclass(frozen=True)
class Video:
    id: str
    broadcaster_id: str
    created_at: datetime
    duration_s: int


_DURATION = re.compile(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")


def parse_twitch_duration(text: str) -> int:
    """Seconds from Twitch's duration format, e.g. "3h8m33s"."""
    match = _DURATION.fullmatch(text)
    if not text or match is None or not any(match.groups()):
        raise HelixError(f"unrecognised video duration: {text!r}")
    hours, minutes, seconds = (int(part) if part else 0 for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def _rfc3339(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def httpx_transport(method: str, url: str, params: dict[str, Any], headers: dict[str, str]) -> Response:
    """The real transport. Imported lazily so tests never need the network stack."""
    import httpx

    try:
        if method == "POST":
            # The token request carries the client secret. httpx logs request URLs, so it
            # goes in the form body, never the query string.
            reply = httpx.request(method, url, data=params, headers=headers, timeout=30.0)
        else:
            reply = httpx.request(method, url, params=params, headers=headers, timeout=30.0)
    except httpx.HTTPError as exc:
        raise HelixError(f"could not reach Twitch: {exc}") from exc
    try:
        body = reply.json()
    except ValueError:
        body = {}
    return Response(reply.status_code, body if isinstance(body, dict) else {}, dict(reply.headers.items()))


class HelixClient:
    def __init__(
        self,
        client_id: str,
        client_secret: str,
        transport: Transport = httpx_transport,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._transport = transport
        self._clock = clock
        self._sleep = sleep
        self._token: str | None = None
        self._token_expires_at = 0.0

    # --- auth -------------------------------------------------------------------------

    def _refresh_token(self) -> None:
        params = {
            "client_id": self._client_id,
            "client_secret": self._client_secret,
            "grant_type": "client_credentials",
        }
        reply = self._transport("POST", TOKEN_URL, params, {})
        token = reply.json.get("access_token")
        if reply.status != 200 or not isinstance(token, str):
            raise HelixError(
                f"Twitch rejected the app credentials (HTTP {reply.status}). "
                "Check TWITCH_CLIENT_ID and TWITCH_CLIENT_SECRET in .env"
            )
        lifetime = reply.json.get("expires_in")
        self._token = token
        # Refresh a minute early so a token never expires mid-request.
        self._token_expires_at = self._clock() + (float(lifetime) if lifetime else 3600.0) - 60.0

    def _auth_headers(self) -> dict[str, str]:
        if self._token is None or self._clock() >= self._token_expires_at:
            self._refresh_token()
        return {"Authorization": f"Bearer {self._token}", "Client-Id": self._client_id}

    # --- requests ---------------------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        refreshed = False
        for attempt in range(MAX_RETRIES):
            reply = self._transport("GET", f"{API_URL}{path}", params, self._auth_headers())
            if reply.status == 200:
                return reply.json
            if reply.status == 401 and not refreshed:
                # Tokens can be revoked early; get a new one and retry once.
                refreshed = True
                self._token = None
                continue
            if reply.status == 429:
                self._sleep(self._wait_for_bucket(reply, attempt))
                continue
            raise HelixError(
                f"Twitch API error on {path}: HTTP {reply.status} {reply.json.get('message', '')}"
            )
        raise HelixError(f"Twitch API rate limit: still refused after {MAX_RETRIES} attempts on {path}")

    def _wait_for_bucket(self, reply: Response, attempt: int) -> float:
        """Seconds to wait after a 429: until the bucket refills, if Twitch said when."""
        reset = reply.headers.get("ratelimit-reset")
        if reset is not None:
            try:
                return max(0.0, float(reset) - self._clock()) + 1.0
            except ValueError:
                pass
        return float(2**attempt)  # no header: exponential backoff

    # --- endpoints --------------------------------------------------------------------

    def get_video(self, video_id: str) -> Video:
        data = self._get("/videos", {"id": video_id}).get("data") or []
        if not data:
            raise HelixError(f"video {video_id} not found (deleted, expired, or the ID is wrong)")
        item = data[0]
        return Video(
            id=str(item["id"]),
            broadcaster_id=str(item["user_id"]),
            created_at=_parse_time(str(item["created_at"])),
            duration_s=parse_twitch_duration(str(item["duration"])),
        )

    def get_clips(
        self,
        broadcaster_id: str,
        start: datetime,
        end: datetime,
        slice_hours: float = 24.0,
        result_cap: int = RESULT_CAP,
        on_progress: Progress | None = None,
    ) -> list[dict[str, Any]]:
        """Every clip of a broadcaster created in [start, end), as raw Helix objects.

        The window is swept in slices. A slice that comes back at the result cap is split
        in half and re-queried, because the API would otherwise silently drop the
        least-viewed clips.
        """
        clips: dict[str, dict[str, Any]] = {}
        step = timedelta(hours=slice_hours)
        total = math.ceil((end - start) / step)
        report = on_progress or (lambda done, total, found: None)
        report(0, total, 0)
        for index in range(total):
            since = start + index * step
            self._collect(broadcaster_id, since, min(since + step, end), result_cap, clips)
            report(index + 1, total, len(clips))
        return list(clips.values())

    def _collect(
        self,
        broadcaster_id: str,
        start: datetime,
        end: datetime,
        result_cap: int,
        into: dict[str, dict[str, Any]],
    ) -> None:
        found = self._query(broadcaster_id, start, end, result_cap)
        if len(found) >= result_cap:
            if end - start <= MIN_SLICE:
                raise HelixError(
                    f"more than {result_cap} clips were created within one minute at {_rfc3339(start)}; "
                    "the API result cap cannot be worked around by narrowing the window further"
                )
            middle = start + (end - start) / 2
            self._collect(broadcaster_id, start, middle, result_cap, into)
            self._collect(broadcaster_id, middle, end, result_cap, into)
            return
        for clip in found:
            into.setdefault(str(clip.get("id")), clip)  # paginated lists can repeat items

    def _query(
        self, broadcaster_id: str, start: datetime, end: datetime, result_cap: int
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "broadcaster_id": broadcaster_id,
            "started_at": _rfc3339(start),
            "ended_at": _rfc3339(end),
            "first": PAGE_SIZE,
        }
        found: list[dict[str, Any]] = []
        empty = 0
        while True:
            body = self._get("/clips", params)
            page = [item for item in body.get("data") or [] if isinstance(item, dict)]
            found.extend(page)
            empty = 0 if page else empty + 1
            if empty > MAX_EMPTY_PAGES:
                raise HelixError(f"Twitch kept returning empty pages of clips from {_rfc3339(start)}")
            cursor = (body.get("pagination") or {}).get("cursor")
            if not cursor or len(found) >= result_cap:
                return found
            params = {**params, "after": cursor}
