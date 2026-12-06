"""Run PPDS release integration tests against local files and a range-capable HTTP mirror."""

import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import readdata.release

from ppds import dataset
from ppds.paths import local_data_dir

_SERVER_SCRIPT = r"""
import http.server
import json
import re
import sys
import threading
from pathlib import Path
from urllib.parse import unquote, urlsplit

state_dir = Path(sys.argv[1])
files = {name: Path(path) for name, path in json.loads((state_dir / "files.json").read_text()).items()}
chunked_file = state_dir / "chunked.json"
log_file = state_dir / "events.jsonl"
log_lock = threading.Lock()


class RangeHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self._serve(body=False)

    def do_GET(self):
        self._serve(body=True)

    def _serve(self, body):
        name = unquote(urlsplit(self.path).path).lstrip("/")
        zenodo = re.fullmatch(r"api/records/[0-9]+/files/([^/]+)/content", name)
        if zenodo:
            name = zenodo.group(1)
        path = files.get(name)
        if path is None:
            self.send_error(404)
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match:
            first, last = match.groups()
            start = int(first) if first else max(0, size - int(last))
            end = min(int(last), size - 1) if first and last else size - 1
            if not 0 <= start <= end < size:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        chunked = set(json.loads(chunked_file.read_text())) if chunked_file.is_file() else set()
        if body or name not in chunked:
            self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        if body:
            remaining = end - start + 1
            with log_lock, log_file.open("a", encoding="utf-8") as log:
                log.write(json.dumps([name, remaining, int(bool(match))]) + "\n")
                log.flush()
            with path.open("rb") as stream:
                stream.seek(start)
                while remaining:
                    chunk = stream.read(min(remaining, 256 * 1024))
                    try:
                        self.wfile.write(chunk)
                    except BrokenPipeError:
                        return
                    remaining -= len(chunk)


with http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler) as server:
    print(server.server_address[1], flush=True)
    server.serve_forever()
"""


class _PersistedSet(set):
    def __init__(self, path: Path):
        super().__init__()
        self._path = path
        self._flush()

    def _flush(self):
        self._path.write_text(json.dumps(sorted(self)), encoding="utf-8")

    def add(self, value):
        super().add(value)
        self._flush()


class _ServerStats:
    """Expose request counters and chunked-HEAD flags for the child HTTP range server."""

    def __init__(self, state_dir: Path):
        self._log = state_dir / "events.jsonl"
        self.chunked_head = _PersistedSet(state_dir / "chunked.json")

    def _counts(self):
        sent, ranges = Counter(), Counter()
        if self._log.is_file():
            for line in self._log.read_text(encoding="utf-8").splitlines():
                name, nbytes, is_range = json.loads(line)
                sent[name] += nbytes
                ranges[name] += is_range
        return sent, ranges

    @property
    def sent(self):
        return self._counts()[0]

    @property
    def ranges(self):
        return self._counts()[1]


@contextmanager
def range_server(files):
    # Run the range mirror in a child process so DuckDB 1.5.x builds that hold the GIL
    # during httpfs binding never deadlock against an in-process Python server thread.
    with TemporaryDirectory() as temp:
        state_dir = Path(temp)
        (state_dir / "files.json").write_text(
            json.dumps({name: str(path) for name, path in files.items()}),
            encoding="utf-8",
        )
        stats = _ServerStats(state_dir)
        proc = subprocess.Popen(
            [sys.executable, "-c", _SERVER_SCRIPT, str(state_dir)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            port = int(proc.stdout.readline().strip())
            yield f"http://127.0.0.1:{port}/", stats
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


@pytest.fixture(scope="session")
def data_root():
    root = local_data_dir()
    if not any((root / name).exists() for name in ("metadata.json", "trials.parquet", "pressure.parquet", "scans.zip")):
        message = "requires a prepared PPDS release (set PPDS_DATA to its directory)"
        if os.environ.get("PPDS_REQUIRE_DATA", "").strip().lower() in {"1", "true", "yes"}:
            pytest.fail(f"PPDS_REQUIRE_DATA is set, but {message}")
        pytest.skip(message)
    return root


@pytest.fixture(scope="session")
def http_root(data_root):
    files = {
        "_".join(path.relative_to(data_root).parts): path
        for path in data_root.rglob("*")
        if path.is_file() and path.suffix in {".json", ".parquet", ".zip"}
    }
    with range_server(files) as mirror:
        yield mirror


@pytest.fixture(params=["local", "http"])
def source(request, data_root, monkeypatch):
    if request.param == "http":
        url, _ = request.getfixturevalue("http_root")
        monkeypatch.setattr(readdata.release, "ZENODO_FILES", url + "api/records/{record}/files/")
        dataset.use_zenodo(1234)
    else:
        dataset.use_local(data_root)
    try:
        yield request.param
    finally:
        dataset.use_local()
