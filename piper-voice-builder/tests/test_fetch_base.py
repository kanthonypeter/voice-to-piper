"""The 846 MB base download survives a dropped connection (found in the 2026-12-19 CPU sandbox: a network outage
failed the sha256 check and "nothing kept", so the whole file had to come down again).

fetch_base retries, asks the server for only the missing bytes (HTTP Range), keeps the partial file when the network
fails so running the installer again carries on, and deletes only a file whose checksum is wrong."""
import hashlib
import http.server
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import pvb  # noqa: E402

DATA = bytes(range(256)) * 4096  # 1 MiB


class Server(http.server.BaseHTTPRequestHandler):
    drops = 0       # how many more requests are cut off halfway
    ranges = []     # the Range header of every request, None when absent

    def log_message(self, *a):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        type(self).ranges.append(rng)
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        body = DATA[start:]
        self.send_response(206 if rng else 200)
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{len(DATA)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if type(self).drops > 0:
            type(self).drops -= 1
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.shutdown(2)  # the connection drops mid-file
            return
        self.wfile.write(body)


@pytest.fixture
def base(monkeypatch):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Server.drops, Server.ranges = 0, []
    monkeypatch.setitem(pvb.BASES, "test-base", {
        "url": f"http://127.0.0.1:{srv.server_port}/base.ckpt", "file": "base.ckpt", "bytes": len(DATA),
        "sha256": hashlib.sha256(DATA).hexdigest(), "note": "test"})
    monkeypatch.setattr(pvb, "RETRY_WAIT_S", 0, raising=False)
    yield srv
    srv.shutdown()


def test_a_dropped_connection_resumes_where_it_stopped(tmp_path, base):
    Server.drops = 1
    f = pvb.fetch_base(tmp_path, "test-base")
    assert f.read_bytes() == DATA
    assert Server.ranges[0] is None
    assert Server.ranges[1] and Server.ranges[1] != "bytes=0-", Server.ranges  # asked only for the missing part


def test_a_partial_file_from_an_earlier_run_is_continued(tmp_path, base):
    part = tmp_path / "test-base" / "base.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(DATA[:300_000])
    pvb.fetch_base(tmp_path, "test-base")
    assert Server.ranges == ["bytes=300000-"]
    assert (tmp_path / "test-base" / "base.ckpt").read_bytes() == DATA


def test_a_network_that_stays_down_keeps_the_partial_file(tmp_path, base):
    Server.drops = 99
    with pytest.raises(SystemExit) as e:
        pvb.fetch_base(tmp_path, "test-base")
    assert "again" in str(e.value)  # tells the user that rerunning continues
    part = tmp_path / "test-base" / "base.part"
    assert part.exists() and 0 < part.stat().st_size < len(DATA)


def test_a_wrong_checksum_is_not_kept(tmp_path, base, monkeypatch):
    monkeypatch.setitem(pvb.BASES["test-base"], "sha256", "0" * 64)
    with pytest.raises(SystemExit):
        pvb.fetch_base(tmp_path, "test-base")
    assert not list((tmp_path / "test-base").glob("base.*"))


def test_a_network_down_from_the_start_is_retried(tmp_path, base, monkeypatch):
    """When the very first request failed, no partial file existed yet and the retry loop crashed on it instead of trying again."""
    import urllib.error
    real, calls = pvb.urllib.request.urlopen, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError("network unreachable")
        return real(*a, **k)
    monkeypatch.setattr(pvb.urllib.request, "urlopen", flaky)
    assert pvb.fetch_base(tmp_path, "test-base").read_bytes() == DATA
    assert len(calls) == 2


def test_a_network_that_never_answers_says_to_run_again(tmp_path, base, monkeypatch):
    import urllib.error

    def down(*a, **k):
        raise urllib.error.URLError("network unreachable")
    monkeypatch.setattr(pvb.urllib.request, "urlopen", down)
    with pytest.raises(SystemExit) as e:
        pvb.fetch_base(tmp_path, "test-base")
    assert "again" in str(e.value)
