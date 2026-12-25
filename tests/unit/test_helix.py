"""Helix client against a fake transport: no network, no credentials.

The fake reproduces the behaviours the Twitch docs describe: cursor pagination, an empty
`pagination` object on the last page, roughly 1,000 results per query at most, 429 with a
Ratelimit-Reset header, and 401 when the app token has expired.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from vodcut.eval.helix import HelixClient, HelixError, Response, httpx_transport, parse_twitch_duration

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


class FakeTwitch:
    """Records every request and answers from scripted handlers."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.sleeps: list[float] = []
        self.now = 1_000_000.0
        self.tokens_issued = 0
        self.clips: list[dict[str, Any]] = []
        self.fail_next: list[Response] = []
        self.page_cap = 1000

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def transport(self, method: str, url: str, params: dict[str, Any], headers: dict[str, str]) -> Response:
        self.calls.append((method, url, dict(params)))
        if url.endswith("/oauth2/token"):
            self.tokens_issued += 1
            return Response(200, {"access_token": f"tok{self.tokens_issued}", "expires_in": 3600}, {})
        if self.fail_next:
            return self.fail_next.pop(0)
        if headers.get("Authorization") != f"Bearer tok{self.tokens_issued}":
            return Response(401, {"message": "invalid token"}, {})
        if url.endswith("/videos"):
            return Response(
                200,
                {
                    "data": [
                        {
                            "id": params["id"],
                            "user_id": "777",
                            "created_at": "2026-11-01T12:00:00Z",
                            "duration": "3h8m33s",
                        }
                    ]
                },
                {},
            )
        if url.endswith("/clips"):
            return self._clips(params)
        return Response(404, {}, {})

    def _clips(self, params: dict[str, Any]) -> Response:
        start = datetime.fromisoformat(params["started_at"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(params["ended_at"].replace("Z", "+00:00"))
        matching = [c for c in self.clips if start <= c["_created"] < end][: self.page_cap]
        offset = int(params.get("after") or 0)
        page = matching[offset : offset + int(params["first"])]
        next_offset = offset + len(page)
        pagination = {"cursor": str(next_offset)} if next_offset < len(matching) else {}
        data = [{k: v for k, v in clip.items() if not k.startswith("_")} for clip in page]
        return Response(200, {"data": data, "pagination": pagination}, {})

    def add_clips(self, count: int, created: datetime, video_id: str = "111") -> None:
        base = len(self.clips)
        for i in range(count):
            self.clips.append(
                {
                    "id": f"clip{base + i}",
                    "video_id": video_id,
                    "vod_offset": 60 * i,
                    "duration": 30.0,
                    "view_count": 1,
                    "_created": created,
                }
            )


def client(fake: FakeTwitch) -> HelixClient:
    return HelixClient("id", "secret", transport=fake.transport, clock=fake.clock, sleep=fake.sleep)


# --- duration format ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("3h8m33s", 11313), ("45m2s", 2702), ("59s", 59), ("2h", 7200), ("1h0m0s", 3600)],
)
def test_parse_twitch_duration(text: str, seconds: int) -> None:
    assert parse_twitch_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "abc", "3x", "1h2"])
def test_parse_twitch_duration_rejects_garbage(text: str) -> None:
    with pytest.raises(HelixError, match="duration"):
        parse_twitch_duration(text)


# --- auth -----------------------------------------------------------------------------


def test_token_is_fetched_once_and_reused() -> None:
    fake = FakeTwitch()
    helix = client(fake)
    helix.get_video("111")
    helix.get_video("111")
    assert fake.tokens_issued == 1


def test_expired_token_is_refreshed_and_the_request_retried_once() -> None:
    fake = FakeTwitch()
    helix = client(fake)
    helix.get_video("111")
    fake.fail_next = [Response(401, {"message": "invalid token"}, {})]
    assert helix.get_video("111").id == "111"
    assert fake.tokens_issued == 2


def test_token_is_refreshed_before_it_expires() -> None:
    fake = FakeTwitch()
    helix = client(fake)
    helix.get_video("111")
    fake.now += 3600  # past expires_in
    helix.get_video("111")
    assert fake.tokens_issued == 2


def test_bad_credentials_are_a_clear_error() -> None:
    fake = FakeTwitch()

    def reject(method: str, url: str, params: dict[str, Any], headers: dict[str, str]) -> Response:
        return Response(400, {"message": "invalid client"}, {})

    helix = HelixClient("id", "wrong", transport=reject, clock=fake.clock, sleep=fake.sleep)
    with pytest.raises(HelixError, match="TWITCH_CLIENT_ID"):
        helix.get_video("111")


def test_client_secret_is_sent_in_the_body_never_in_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """httpx logs every request URL at INFO, so a secret in the query string ends up in logs."""
    seen: list[httpx.Request] = []

    def fake_request(method: str, url: str, **kwargs: Any) -> httpx.Response:
        kwargs.pop("timeout")
        request = httpx.Request(method, url, **kwargs)
        seen.append(request)
        return httpx.Response(200, json={}, headers={"Ratelimit-Reset": "5"}, request=request)

    monkeypatch.setattr(httpx, "request", fake_request)
    httpx_transport("POST", "https://id.example/token", {"client_secret": "s3cret"}, {})
    reply = httpx_transport("GET", "https://api.example/videos", {"id": "1"}, {})
    assert "s3cret" not in str(seen[0].url)
    assert b"client_secret=s3cret" in seen[0].content
    assert str(seen[1].url) == "https://api.example/videos?id=1"
    assert reply.headers["ratelimit-reset"] == "5"


# --- video ----------------------------------------------------------------------------


def test_get_video_parses_owner_start_time_and_duration() -> None:
    video = client(FakeTwitch()).get_video("111")
    assert video.broadcaster_id == "777"
    assert video.created_at == T0
    assert video.duration_s == 11313


def test_get_video_that_does_not_exist() -> None:
    fake = FakeTwitch()

    def empty(method: str, url: str, params: dict[str, Any], headers: dict[str, str]) -> Response:
        if url.endswith("/videos"):
            return Response(200, {"data": []}, {})
        return fake.transport(method, url, params, headers)

    helix = HelixClient("id", "secret", transport=empty, clock=fake.clock, sleep=fake.sleep)
    with pytest.raises(HelixError, match="not found"):
        helix.get_video("999")


# --- rate limiting --------------------------------------------------------------------


def test_429_waits_until_the_bucket_resets_then_retries() -> None:
    fake = FakeTwitch()
    helix = client(fake)
    helix.get_video("111")
    fake.fail_next = [Response(429, {}, {"ratelimit-reset": str(int(fake.now) + 7)})]
    assert helix.get_video("111").id == "111"
    assert fake.sleeps == [pytest.approx(8.0, abs=1.01)]  # until the reset, plus a small margin


def test_429_without_a_reset_header_backs_off() -> None:
    fake = FakeTwitch()
    helix = client(fake)
    helix.get_video("111")
    fake.fail_next = [Response(429, {}, {})]
    helix.get_video("111")
    assert len(fake.sleeps) == 1
    assert fake.sleeps[0] > 0


def test_repeated_429_gives_up_with_an_error() -> None:
    fake = FakeTwitch()
    helix = client(fake)
    helix.get_video("111")
    fake.fail_next = [Response(429, {}, {}) for _ in range(20)]
    with pytest.raises(HelixError, match="rate limit"):
        helix.get_video("111")


def test_server_error_is_reported_with_the_status() -> None:
    fake = FakeTwitch()
    helix = client(fake)
    helix.get_video("111")
    fake.fail_next = [Response(503, {"message": "down"}, {})]
    with pytest.raises(HelixError, match="503"):
        helix.get_video("111")


# --- clips ----------------------------------------------------------------------------


def test_clips_are_paged_with_the_cursor() -> None:
    fake = FakeTwitch()
    fake.add_clips(250, created=T0 + timedelta(hours=1))
    clips = client(fake).get_clips("777", T0, T0 + timedelta(days=1))
    assert len(clips) == 250
    clip_calls = [params for _, url, params in fake.calls if url.endswith("/clips")]
    assert [p.get("after") for p in clip_calls] == [None, "100", "200"]
    assert all(p["first"] == 100 for p in clip_calls)
    assert all(p["broadcaster_id"] == "777" for p in clip_calls)


def test_window_is_sliced_so_no_query_spans_more_than_the_slice() -> None:
    fake = FakeTwitch()
    fake.add_clips(5, created=T0 + timedelta(hours=1))
    fake.add_clips(5, created=T0 + timedelta(days=2, hours=1))
    clips = client(fake).get_clips("777", T0, T0 + timedelta(days=3), slice_hours=24)
    assert len(clips) == 10
    spans = {(p["started_at"], p["ended_at"]) for _, url, p in fake.calls if url.endswith("/clips")}
    assert len(spans) == 3
    assert ("2026-11-01T12:00:00Z", "2026-11-02T12:00:00Z") in spans


def test_progress_is_reported_before_the_first_slice_and_after_each_one() -> None:
    """Before the first request, so a caller can say how long the sweep is going to be."""
    fake = FakeTwitch()
    fake.add_clips(5, created=T0 + timedelta(hours=1))
    seen: list[tuple[int, int, int]] = []

    def progress(done: int, total: int, clips: int) -> None:
        seen.append((done, total, clips))

    client(fake).get_clips("777", T0, T0 + timedelta(days=2, hours=1), on_progress=progress)
    assert seen == [(0, 3, 0), (1, 3, 5), (2, 3, 5), (3, 3, 5)]


def test_a_slice_that_hits_the_result_cap_is_split_in_half() -> None:
    """One query returns ~1,000 results at most, so a full slice may be hiding clips."""
    fake = FakeTwitch()
    fake.page_cap = 300
    fake.add_clips(250, created=T0 + timedelta(hours=2))
    fake.add_clips(250, created=T0 + timedelta(hours=20))
    clips = client(fake).get_clips("777", T0, T0 + timedelta(days=1), slice_hours=24, result_cap=300)
    assert len({c["id"] for c in clips}) == 500


def test_clips_repeated_across_pages_are_returned_once() -> None:
    fake = FakeTwitch()
    fake.add_clips(3, created=T0 + timedelta(hours=1))
    fake.clips.append(dict(fake.clips[0]))
    clips = client(fake).get_clips("777", T0, T0 + timedelta(days=1))
    assert sorted(c["id"] for c in clips) == ["clip0", "clip1", "clip2"]


def test_pages_that_never_end_are_an_error_not_a_hang() -> None:
    fake = FakeTwitch()

    def endless(method: str, url: str, params: dict[str, Any], headers: dict[str, str]) -> Response:
        if url.endswith("/clips"):
            fake.calls.append((method, url, params))
            assert len(fake.calls) < 100, "still paging"
            return Response(200, {"data": [], "pagination": {"cursor": f"c{len(fake.calls)}"}}, {})
        return fake.transport(method, url, params, headers)

    helix = HelixClient("id", "secret", transport=endless, clock=fake.clock, sleep=fake.sleep)
    with pytest.raises(HelixError, match="empty pages"):
        helix.get_clips("777", T0, T0 + timedelta(hours=1))


def test_a_slice_just_under_the_documented_cap_is_still_split() -> None:
    """The docs say "approximately" 1,000, so a query that stops at 980 may be cut short."""
    fake = FakeTwitch()
    fake.page_cap = 980
    fake.add_clips(750, created=T0 + timedelta(hours=2))
    fake.add_clips(750, created=T0 + timedelta(hours=20))
    assert len(client(fake).get_clips("777", T0, T0 + timedelta(days=1))) == 1500


def test_an_unsplittable_full_slice_is_reported_not_silently_truncated() -> None:
    fake = FakeTwitch()
    fake.page_cap = 50
    fake.add_clips(80, created=T0 + timedelta(seconds=30))
    with pytest.raises(HelixError, match="cap"):
        client(fake).get_clips("777", T0, T0 + timedelta(minutes=2), result_cap=50)
