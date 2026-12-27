"""Chunked download with verification.

A file gets its final name only after it has been checked, so an interrupted run or an
unplugged drive leaves at most a `<name>.part`, never a file that looks complete.
"""

from __future__ import annotations

import hashlib
import http.client
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

from tacticalgraph.data.download import (
    BACKOFF_SECONDS,
    MAX_RETRIES,
    USER_AGENT,
    TruncatedDownload,
)
from tacticalgraph.tracking.catalog import RemoteFile

log = logging.getLogger(__name__)

CHUNK_BYTES = 1024 * 1024


def _is_valid(path: Path, remote: RemoteFile) -> bool:
    """A file with neither size nor checksum is trusted if not empty: it was renamed to its
    final name only after matching the server's Content-Length."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if remote.size is not None and path.stat().st_size != remote.size:
        return False
    if remote.checksum is None:
        return True
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, remote.algorithm).hexdigest() == remote.checksum


def _fetch_to(remote: RemoteFile, part: Path, timeout: int) -> None:
    """One attempt: stream into `part` and verify it."""
    digest = hashlib.new(remote.algorithm) if remote.checksum else None
    request = urllib.request.Request(remote.url, headers={"User-Agent": USER_AGENT})
    received = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        announced = response.headers.get("Content-Length")
        if announced is None and remote.size is None and digest is None:
            raise ValueError(f"cannot verify {remote.name}: no length, size or checksum")
        with part.open("wb") as handle:
            while chunk := response.read(CHUNK_BYTES):
                handle.write(chunk)
                received += len(chunk)
                if digest:
                    digest.update(chunk)
    # `http.client` can end a truncated body without raising, so count the bytes.
    for expected in (int(announced) if announced is not None else None, remote.size):
        if expected is None or received == expected:
            continue
        if received < expected:
            raise TruncatedDownload(f"expected {expected} bytes, got {received}")
        raise ValueError(f"wrong size for {remote.name}: expected {expected}, got {received}")
    if not received:
        raise ValueError(f"empty body for {remote.name}")
    if digest and digest.hexdigest() != remote.checksum:
        raise ValueError(
            f"wrong {remote.algorithm} checksum for {remote.name}: {digest.hexdigest()}"
        )


def download_file(remote: RemoteFile, dest: Path, timeout: int = 120) -> bool:
    """Fetch `remote` to `dest`. Returns True if downloaded, False if already valid."""
    if _is_valid(dest, remote):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink(missing_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    try:
        for attempt in range(MAX_RETRIES):
            try:
                _fetch_to(remote, part, timeout)
                part.replace(dest)
                return True
            except (http.client.HTTPException, OSError) as exc:  # URLError is an OSError
                # A 404 is a fact about the data, not a transient glitch: do not retry it.
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                    raise
                last_error = exc
                if attempt + 1 < MAX_RETRIES:
                    sleep_for = BACKOFF_SECONDS * (2**attempt)
                    log.warning("fetch failed (%s), retrying in %.0fs", exc, sleep_for)
                    time.sleep(sleep_for)
        raise RuntimeError(
            f"giving up on {remote.url} after {MAX_RETRIES} attempts: {last_error}"
        ) from last_error
    finally:
        part.unlink(missing_ok=True)
