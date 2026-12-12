from __future__ import annotations

import math
import os
import re
import time
from calendar import monthrange
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qsl, urlsplit

import requests

from civitmatrix import __version__
from civitmatrix.download_progress import DownloadProgress
from civitmatrix.http_policy import OriginMismatch, assert_same_origin
from civitmatrix.indexer import FileBinding, file_binding
from civitmatrix.rate_limit import BandwidthLimiter
from civitmatrix.redact import redact_secrets

DownloadEventFn = Callable[[str, dict[str, Any]], None]
StopCheck = Callable[[], bool]
_fetch_stop: ContextVar[StopCheck | None] = ContextVar("fetch_stop", default=None)


class FetchStopped(Exception):
    """Cooperative stop between attempts, not a failed model lookup."""


class FetchControlError(Exception):
    """Keep local control I/O out of the transport exception handlers."""


def controlled_fetch(should_stop: StopCheck | None, fetch: Callable, *args, **kwargs):
    # Scope controls to one lookup, never across a generator yield. Shared
    # clients and old one-argument get_model adapters keep their own business.
    if should_stop is None:
        return fetch(*args, **kwargs)

    def check() -> bool:
        try:
            return should_stop()
        except Exception as exc:
            raise FetchControlError from exc

    token = _fetch_stop.set(check)
    try:
        return fetch(*args, **kwargs)
    finally:
        _fetch_stop.reset(token)


class ListingFetchError(Exception):
    """A controlled page request failed, not validation or a cache callback."""


class _PartialChanged(OSError):
    """A changed partial no longer belongs to this attempt. Don't retry over it."""


class DownloadIntegrityError(ValueError):
    """The response cannot safely complete the requested file."""


def _response_lengths(response: Any, offset: int) -> tuple[int | None, int | None]:
    """Return expected response bytes and final size, validating range semantics."""
    if response.headers.get("Content-Encoding", "identity").lower() not in {"", "identity"}:
        raise DownloadIntegrityError("encoded download response cannot be byte-validated")
    raw_length = response.headers.get("Content-Length")
    length = None
    if raw_length is not None:
        if not re.fullmatch(r"[0-9]+", str(raw_length)):
            raise DownloadIntegrityError("invalid Content-Length")
        length = int(raw_length)
    if response.status_code == 200:
        return length, length
    if response.status_code != 206:
        response.raise_for_status()
        raise DownloadIntegrityError(f"unexpected download status {response.status_code}")
    match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", response.headers.get("Content-Range", ""))
    if match is None:
        raise DownloadIntegrityError("missing or invalid Content-Range")
    start, end, total = map(int, match.groups())
    if start != offset or end < start or end >= total or end != total - 1:
        raise DownloadIntegrityError("Content-Range does not complete the requested range")
    expected = end - start + 1
    if length is not None and length != expected:
        raise DownloadIntegrityError("Content-Length disagrees with Content-Range")
    return expected, total


def _append_existing(path: str, flags: int) -> int:
    # Don't create a missing prefix or block on a swapped FIFO. The handle
    # check below also covers platforms without O_NOFOLLOW.
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    return os.open(path, flags & ~os.O_CREAT)


class CivitClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: int = 120,
        *,
        rate_limit_bytes_per_sec: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        # Shared across concurrent download workers on this client instance.
        self.rate_limiter = BandwidthLimiter(rate_limit_bytes_per_sec)
        ua = f"civitmatrix/{__version__}"
        # API session carries Bearer for list/metadata only.
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "User-Agent": ua,
            }
        )
        # Download session never sends Authorization (CDN / third-party hosts).
        # Same-origin download URLs get ``?token=`` instead (see ``_download_url``).
        self.download_session = requests.Session()
        self.download_session.headers.update({"User-Agent": ua})

    def _download_url(self, url: str) -> str:
        """Attach API token for same-origin download endpoints only (not CDN)."""
        from urllib.parse import parse_qs, urlparse, urlencode, urlunparse

        try:
            assert_same_origin(url, self.base_url)
        except OriginMismatch:
            return url
        if not self.api_key:
            return url
        parsed = urlparse(url)
        qs = parse_qs(parsed.query, keep_blank_values=True)
        if "token" in qs:
            return url
        qs["token"] = [self.api_key]
        return urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        max_retries: int = 5,
        should_stop: StopCheck | None = None,
    ) -> dict[str, Any]:
        """GET JSON with retries on HTTP 429 (honors Retry-After when present)."""
        if should_stop is None:
            should_stop = _fetch_stop.get()
        last: Any = None
        for attempt in range(max_retries + 1):
            if should_stop and should_stop():
                raise FetchStopped
            r = self.session.get(url, params=params, timeout=self.timeout)
            last = r
            if r.status_code == 429 and attempt < max_retries:
                delay = _retry_after_seconds(r, attempt)
                if delay is None:
                    break  # Surface the original 429 rather than retrying early.
                if should_stop is None:
                    time.sleep(delay)
                else:
                    while delay > 0:
                        if should_stop():
                            raise FetchStopped
                        interval = min(delay, 0.5)
                        time.sleep(interval)
                        delay -= interval
                continue
            r.raise_for_status()
            return r.json()
        assert last is not None
        last.raise_for_status()
        return last.json()

    def iter_models(
        self,
        *,
        base_model: str | None = None,
        model_type: str | None = None,
        nsfw: bool = True,
        sort: str = "Highest Rated",
        page_limit: int = 100,
        username: str | None = None,
        tag: str | None = None,
        checkpoint_type: str | None = None,
        on_page: Callable[..., None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[dict[str, Any]]:
        from civitmatrix.model_filters import is_all_filter

        models_url = f"{self.base_url}/api/v1/models"
        url = models_url
        params: dict[str, Any] = {
            "nsfw": "true" if nsfw else "false",
            "limit": page_limit,
            "sort": sort,
        }
        if not is_all_filter(base_model):
            params["baseModels"] = str(base_model).strip()
        if not is_all_filter(model_type):
            params["types"] = str(model_type).strip()
        if not is_all_filter(checkpoint_type):
            params["checkpointType"] = str(checkpoint_type).strip()
        if username:
            params["username"] = username
        if tag:
            params["tag"] = tag
        base_params = dict(params)
        request_params: dict[str, Any] | None = base_params

        def request_key(target, query):
            # Use Requests' own dot-segment normalization. A raw URL can
            # wear a fake moustache and still hit the same damn endpoint.
            prepared = requests.Request("GET", target, params=query).prepare()
            parsed = urlsplit(prepared.path_url)
            return parsed.path, tuple(sorted(parse_qsl(parsed.query, keep_blank_values=True)))

        seen_pages = {request_key(models_url, base_params)}
        page_num = 0
        while True:
            # Empty pages never yield to the pool. Don't crawl the whole
            # damn catalog looking for a chance to notice a stop request.
            if should_stop and should_stop():
                return
            try:
                data = controlled_fetch(should_stop, self.get_json, url, params=request_params)
            except FetchStopped:
                return
            except (TimeoutError, requests.RequestException) as exc:
                # Requests' JSON decoder errors also inherit RequestException.
                # Bad data isn't a timeout, even with that damn family tree.
                if should_stop is None or isinstance(exc, ValueError):
                    raise
                raise ListingFetchError(type(exc).__name__) from exc
            items = data.get("items") if isinstance(data, dict) else None
            if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
                raise ValueError("Invalid models page: expected an items array of objects")
            meta = data.get("metadata", {})
            if not isinstance(meta, dict):
                raise ValueError("Invalid models page metadata")
            next_page = meta.get("nextPage")
            next_cursor = meta.get("nextCursor")
            if any(value is not None and not isinstance(value, str)
                   for value in (next_page, next_cursor)):
                raise ValueError("Invalid models page continuation")
            # Check before handing a looping page to either cache or workers.
            if next_page:
                assert_same_origin(next_page, self.base_url)
                url, request_params = next_page, None
            elif next_cursor:
                url, request_params = models_url, {**base_params, "cursor": next_cursor}
            if next_page or next_cursor:
                page_key = request_key(url, request_params)
                if page_key in seen_pages:
                    raise ValueError("Repeated models page or cursor")
                seen_pages.add(page_key)
            page_num += 1
            if should_stop and should_stop():
                return
            if on_page is not None:
                on_page(page=page_num, next_page=next_page, items=items)
            yield from items
            if not next_page and not next_cursor:
                break
            time.sleep(0.35)

    def get_model(self, model_id: int, *, should_stop: StopCheck | None = None) -> dict[str, Any]:
        return controlled_fetch(should_stop, self.get_json, f"{self.base_url}/api/v1/models/{model_id}")

    def get_version_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        url = f"{self.base_url}/api/v1/model-versions/by-hash/{file_hash}"
        r = self.session.get(url, timeout=self.timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, dict) else None

    def download(
        self,
        url: str,
        dest: Path,
        max_retries: int = 5,
        *,
        resume: bool = True,
        on_event: DownloadEventFn | None = None,
        cli_progress: bool = True,
        stage_only: bool = False,
    ) -> FileBinding | None:
        """
        Download to dest via ``dest.partial``.
        For batch weights, stage_only leaves the bytes at the supplied
        canonical .partial name and returns their binding for verification.
        When resume=True and a partial exists, send HTTP Range and append on 206.
        Network errors keep the partial for a later retry; auth/404 clear it.
        Uses a session without Authorization so redirects cannot leak the API key.
        Same-origin ``/api/download/...`` URLs receive ``?token=`` instead.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be at least one")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest if stage_only else dest.with_suffix(dest.suffix + ".partial")
        url = self._download_url(url)

        def emit(event: str, **fields: Any) -> None:
            if on_event:
                on_event(event, fields)

        partial = file_binding(tmp)
        for attempt in range(1, max_retries + 1):
            # Backoff isn't permission to inherit a different worker's file.
            if attempt > 1 and file_binding(tmp) != partial:
                raise _PartialChanged("Partial changed between attempts")
            opened = None
            if partial is not None and (not resume or not partial.size):
                tmp.unlink()
                partial = None
                if not resume:
                    emit("download_restart", path=str(tmp), reason="no_resume")
            try:
                existing = partial.size if partial else 0
                headers: dict[str, str] = {"Accept-Encoding": "identity"}
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"
                    emit("download_resume", path=str(tmp), offset=existing, attempt=attempt)

                with self.download_session.get(
                    url,
                    stream=True,
                    timeout=self.timeout,
                    allow_redirects=True,
                    headers=headers,
                ) as r:
                    if file_binding(tmp) != partial:
                        raise _PartialChanged("Partial changed during request")
                    if r.status_code in (401, 403):
                        raise PermissionError(
                            f"HTTP {r.status_code} downloading {redact_secrets(url)}"
                        )
                    if r.status_code == 404:
                        raise FileNotFoundError(
                            f"HTTP 404 downloading {redact_secrets(url)}"
                        )

                    if existing > 0 and r.status_code == 416:
                        tmp.unlink(missing_ok=True)
                        partial = None
                        emit("download_restart", path=str(tmp), reason="http_416")
                        if attempt == max_retries:
                            raise DownloadIntegrityError("range rejected and retry budget exhausted")
                        continue

                    if existing > 0 and r.status_code == 200:
                        tmp.unlink(missing_ok=True)
                        partial = None
                        emit("download_restart", path=str(tmp), reason="server_ignored_range")

                    start_offset = existing if partial else 0
                    expected_bytes, total = _response_lengths(r, start_offset)

                    prog = DownloadProgress(
                        path=str(tmp),
                        label=dest.name,
                        emit=lambda ev, fields: emit(ev, **fields),
                        cli=cli_progress,
                    )
                    if start_offset > 0:
                        prog.seed_bytes(start_offset)
                    prog.set_total(total)

                    received = 0
                    # Exclusive create for a fresh payload. For resume, check
                    # the actual descriptor before a single damn byte goes in.
                    with open(tmp, "ab" if partial else "xb", buffering=0,
                              opener=_append_existing if partial else None) as f:
                        opened = os.fstat(f.fileno())
                        if (opened.st_nlink != 1 or not os.path.samestat(opened, tmp.lstat())
                                or (partial and file_binding(tmp) != partial)):
                            raise _PartialChanged("Partial changed while opening")
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                received += len(chunk)
                                if expected_bytes is not None and received > expected_bytes:
                                    raise DownloadIntegrityError("download body exceeds its declared length")
                                self.rate_limiter.acquire(len(chunk))
                                # A slow bucket can leave this handle open for
                                # minutes. Recheck links after waiting, not before.
                                if os.fstat(f.fileno()).st_nlink != 1:
                                    raise _PartialChanged("Partial linked during download")
                                if f.write(chunk) != len(chunk):
                                    raise OSError("Short write to download partial")
                                prog.add(len(chunk))
                    if not received:
                        raise DownloadIntegrityError("empty download body")
                    if expected_bytes is not None and received != expected_bytes:
                        raise DownloadIntegrityError("download body is shorter than its declared length")
                    completed = file_binding(tmp)
                    if not completed or (completed.device, completed.inode) != (opened.st_dev, opened.st_ino):
                        raise _PartialChanged("Partial changed during download")
                    if completed.size != start_offset + received or (total is not None and completed.size != total):
                        raise DownloadIntegrityError("download does not match the complete file size")
                    prog.finish()

                if file_binding(tmp) != completed:
                    raise _PartialChanged("Partial changed before publication")
                if not stage_only:
                    tmp.replace(dest)
            except (OriginMismatch, _PartialChanged):
                raise
            except Exception as exc:
                # Even an error response can outlive our claim on this name.
                current = file_binding(tmp)
                if current is not None:
                    if opened is None:
                        owned = current == partial
                    else:
                        owned = (current.device, current.inode) == (opened.st_dev, opened.st_ino)
                    if not owned:
                        raise _PartialChanged("Partial changed during failure cleanup") from exc
                    if isinstance(exc, (PermissionError, FileNotFoundError, DownloadIntegrityError)):
                        tmp.unlink()
                        current = None
                partial = current
                if isinstance(exc, (PermissionError, FileNotFoundError)) or attempt == max_retries:
                    raise
                time.sleep(min(2**attempt, 30))
            else:
                # Delivery isn't transport. A full event log is a lousy
                # reason to fetch another few gigabytes of the same damn file.
                try:
                    emit("download_complete", path=str(dest), resumed=start_offset > 0,
                         bytes=completed.size)
                except Exception:
                    if stage_only and file_binding(tmp) == completed:
                        tmp.unlink()
                    raise
                return completed if stage_only else None


# The mail parser happily ignores trailing junk and unknown zones. Let's
# not turn a busted header into a damn hour of waiting on the wrong clock.
_HTTP_DATE = re.compile(
    r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d\d [A-Za-z]{3} \d{4} \d\d:\d\d:\d\d GMT|"
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), \d\d-[A-Za-z]{3}-\d\d \d\d:\d\d:\d\d GMT|"
    r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [A-Za-z]{3} [ \d]\d \d\d:\d\d:\d\d \d{4}",
    re.ASCII,
)


def _retry_after_seconds(response: Any, attempt: int) -> float | None:
    """Use backoff for missing or malformed text; None means don't retry."""
    raw = response.headers.get("Retry-After") if response is not None else None
    text = str(raw).strip() if raw is not None else ""
    try:
        delay = float(text)
    except ValueError:
        backoff = float(min(2**attempt, 60))
        if not _HTTP_DATE.fullmatch(text):
            return backoff
        now = time.time()
        # datetime tops out at :59. Carry the extra second through the
        # century check and add it back on the UTC timeline, not local time.
        leap_second = "23:59:60" in text
        try:
            deadline = parsedate_to_datetime(text.replace("23:59:60", "23:59:59"))
            if "-" in text:  # Only RFC 850 has a hyphenated, two-digit year.
                # HTTP's 50-year window rolls; email's damn 1969 pivot doesn't.
                # Compare calendar fields so Feb 29 needs no invented anniversary.
                current = datetime.fromtimestamp(now, timezone.utc)
                latest = current.year + 50
                fields = deadline.timetuple()[1:5] + (deadline.second + leap_second,)
                if fields > current.timetuple()[1:6]:
                    latest -= 1
                deadline = deadline.replace(year=latest - (latest - deadline.year) % 100)
        except (ValueError, OverflowError):
            return backoff
        if leap_second and deadline.day != monthrange(deadline.year, deadline.month)[1]:
            return backoff
        # HTTP's old asctime spelling omits GMT, but still means UTC.
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        delay = deadline.timestamp() + leap_second - now
    # One hour per retry at most. At absurd magnitudes even a half
    # second vanishes in rounding and we'd hold the damn lease forever.
    if not math.isfinite(delay) or delay > 3600:
        return None
    return max(0.0, delay)
