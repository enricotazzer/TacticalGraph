"""Tracking catalog and verified download. No network: `urlopen` is replaced."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import urllib.error

import pytest

from tacticalgraph.config import REPO_ROOT, clean_glob
from tacticalgraph.tracking import catalog, download
from tacticalgraph.tracking.catalog import RemoteFile, derived_dir, get_match, matches, raw_dir
from tacticalgraph.tracking.download import download_file

BODY = b"tracking data " * 1000
URL = "https://example.test/a.bin"


class Response:
    """What `download_file` uses of an `http.client.HTTPResponse`.

    Like the real one, a truncated body ends with `b""` and raises nothing.
    """

    def __init__(self, body: bytes, length: int | None, error: Exception | None = None):
        self._body = io.BytesIO(body)
        self._error = error
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n: int = -1) -> bytes:
        if self._error:
            raise self._error
        return self._body.read(n)


class Server:
    """Stand-in for `urlopen`: `queue` is served first, then the full body."""

    def __init__(self):
        self.body = BODY
        self.queue: list = []
        self.calls: list[str] = []

    def __call__(self, request, timeout=None):
        self.calls.append(request.full_url)
        answer = self.queue.pop(0) if self.queue else Response(self.body, len(self.body))
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def server(monkeypatch):
    fake = Server()
    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    return fake


def remote_file(**changes) -> RemoteFile:
    fields = {
        "name": "a.bin",
        "url": URL,
        "size": len(BODY),
        "checksum": hashlib.sha256(BODY).hexdigest(),
        "algorithm": "sha256",
    }
    return RemoteFile(**{**fields, **changes})


UNVERIFIABLE = {"size": None, "checksum": None, "algorithm": None}


def test_catalog_has_every_open_match():
    assert len(matches("idsse")) == 7
    assert len(matches("skillcorner")) == 20
    assert len({(m.source, m.match_id) for m in matches()}) == 27


def test_catalog_lists_every_file_once():
    for source, count in (("idsse", 21), ("skillcorner", 80)):
        files = [f for m in matches(source) for f in m.files]
        assert len({f.name for f in files}) == len({f.url for f in files}) == count


def test_only_the_small_skillcorner_files_lack_a_checksum():
    unverified = [f for m in matches() for f in m.files if f.checksum is None]

    assert len(unverified) == 60
    assert all(f.size is None and f.algorithm is None for f in unverified)
    assert not any("tracking" in f.name for f in unverified)


def test_repeated_teams_match_the_research():
    idsse = [t for m in matches("idsse") for t in (m.home, m.away)]
    skillcorner = [t for m in matches("skillcorner") for t in (m.home, m.away)]
    assert idsse.count("Fortuna Düsseldorf") == 5
    assert skillcorner.count("Auckland FC") == 7


def test_get_match_finds_one_and_rejects_the_unknown():
    assert get_match("idsse", "J03WQQ").away == "FC St. Pauli"
    with pytest.raises(KeyError):
        get_match("idsse", "J03WQF")


def test_directories_hang_off_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))

    assert raw_dir("idsse") == tmp_path / "raw" / "tracking" / "idsse"
    assert derived_dir("idsse", "J03WOH") == tmp_path / "tracking" / "idsse" / "J03WOH"


def test_download_writes_the_served_bytes(server, tmp_path):
    dest = tmp_path / "new" / "a.bin"

    assert download_file(remote_file(), dest) is True
    assert dest.read_bytes() == BODY
    assert list(dest.parent.iterdir()) == [dest]


def test_wrong_checksum_leaves_no_file(server, tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        download_file(remote_file(checksum="0" * 64), tmp_path / "a.bin")
    assert list(tmp_path.iterdir()) == []


def test_wrong_size_leaves_no_file(server, tmp_path):
    with pytest.raises(ValueError, match="size"):
        download_file(remote_file(size=len(BODY) - 1, checksum=None, algorithm=None),
                      tmp_path / "a.bin")
    assert list(tmp_path.iterdir()) == []


def test_truncated_body_leaves_no_file(server, tmp_path):
    server.queue = [Response(BODY[:100], len(BODY)) for _ in range(download.MAX_RETRIES)]

    with pytest.raises(RuntimeError, match="giving up"):
        download_file(remote_file(**UNVERIFIABLE), tmp_path / "a.bin")
    assert list(tmp_path.iterdir()) == []


def test_a_file_nothing_can_verify_is_refused(server, tmp_path):
    server.queue = [Response(BODY, None)]

    with pytest.raises(ValueError, match="cannot verify"):
        download_file(remote_file(**UNVERIFIABLE), tmp_path / "a.bin")
    assert list(tmp_path.iterdir()) == []


def test_a_dropped_connection_is_retried(server, tmp_path):
    server.queue = [Response(BODY, len(BODY), ConnectionResetError("dropped"))]

    assert download_file(remote_file(), tmp_path / "a.bin") is True
    assert len(server.calls) == 2


def test_a_404_is_not_retried(server, tmp_path):
    server.queue = [urllib.error.HTTPError(URL, 404, "Not Found", {}, None)]

    with pytest.raises(urllib.error.HTTPError):
        download_file(remote_file(), tmp_path / "a.bin")
    assert len(server.calls) == 1


def test_valid_file_is_not_downloaded_again(server, tmp_path):
    dest = tmp_path / "a.bin"

    assert download_file(remote_file(), dest) is True
    assert download_file(remote_file(), dest) is False
    assert len(server.calls) == 1


def test_corrupt_existing_file_is_replaced(server, tmp_path):
    dest = tmp_path / "a.bin"
    dest.write_bytes(b"x" * len(BODY))

    assert download_file(remote_file(), dest) is True
    assert dest.read_bytes() == BODY


def test_an_empty_existing_file_is_never_valid(server, tmp_path):
    dest = tmp_path / "a.bin"
    dest.touch()

    assert download_file(remote_file(**UNVERIFIABLE), dest) is True
    assert dest.read_bytes() == BODY


def test_a_failed_replacement_leaves_no_corrupt_file(server, tmp_path):
    dest = tmp_path / "a.bin"
    dest.write_bytes(b"x" * len(BODY))
    server.queue = [urllib.error.HTTPError(URL, 404, "Not Found", {}, None)]

    with pytest.raises(urllib.error.HTTPError):
        download_file(remote_file(), dest)
    assert list(tmp_path.iterdir()) == []


def test_an_empty_body_is_refused(server, tmp_path):
    server.queue = [Response(b"", 0)]

    with pytest.raises(ValueError, match="empty"):
        download_file(remote_file(**UNVERIFIABLE), tmp_path / "a.bin")
    assert list(tmp_path.iterdir()) == []


def _script():
    path = REPO_ROOT / "scripts" / "download_tracking.py"
    spec = importlib.util.spec_from_file_location("download_tracking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(monkeypatch, tmp_path, *arguments) -> int:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["download_tracking.py", *arguments])
    return _script().main()


def test_script_names_a_missing_file_goes_on_and_exits_1(server, tmp_path, monkeypatch, capsys):
    one = catalog.TrackingMatch(
        "skillcorner", "1", "2025-01-01", "A", "B",
        tuple(RemoteFile(name, URL, len(BODY), None, None) for name in ("first", "second")),
    )
    monkeypatch.setattr(catalog, "matches", lambda source=None: (one,))
    server.queue = [urllib.error.HTTPError(URL, 404, "Not Found", {}, None)]

    assert _run(monkeypatch, tmp_path, "--source", "skillcorner") == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "first" in lines[0] and "FAILED" in lines[0]
    assert "second" in lines[1] and "downloaded" in lines[1]
    assert [p.name for p in clean_glob(tmp_path / "raw/tracking/skillcorner", "*")] == ["second"]


def test_script_limits_the_download_to_the_named_matches(server, tmp_path, monkeypatch, capsys):
    served = {f.url for f in get_match("skillcorner", "1925299").files}
    monkeypatch.setattr(
        "tacticalgraph.tracking.download.download_file",
        lambda remote, dest: served.remove(remote.url) or True,
    )

    assert _run(monkeypatch, tmp_path, "--source", "all", "--match", "1925299") == 0
    assert served == set()


def test_script_rejects_an_unknown_match(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        _run(monkeypatch, tmp_path, "--source", "idsse", "--match", "nope")
    assert stop.value.code == 2
