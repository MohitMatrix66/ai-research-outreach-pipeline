"""Shared test fixtures: a local copy of a fake university website and a test config."""

from __future__ import annotations

import copy
import functools
import os
import socket
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DEFAULTS  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
SITE = FIXTURES / "site"

# Make sure local test requests never go through a proxy.
for var in ("NO_PROXY", "no_proxy"):
    os.environ[var] = ",".join(filter(None, [os.environ.get(var, ""), "localhost", "127.0.0.1"]))


class _SiteHandler(SimpleHTTPRequestHandler):
    """Serves tests/fixtures/site. '{{EXT}}' in pages becomes http://127.0.0.1:<port>, which counts
    as a different website than http://localhost:<port> (used to test external profile links)."""

    def log_message(self, *args):  # keep test output quiet
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if path.is_file() and path.suffix == ".html":
            html = path.read_text(encoding="utf-8").replace("{{EXT}}", f"http://127.0.0.1:{self.server.server_port}")
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()


class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


@pytest.fixture(scope="session")
def site_url():
    handler = functools.partial(_SiteHandler, directory=str(SITE))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Windows tries IPv6 (::1) first for "localhost" and waits about 2 s per request if nobody answers.
    server6 = None
    try:
        server6 = _IPv6Server(("::1", server.server_port), handler)
        threading.Thread(target=server6.serve_forever, daemon=True).start()
    except OSError:
        pass                                          # no IPv6 on this computer
    yield f"http://localhost:{server.server_port}"
    server.shutdown()
    if server6:
        server6.shutdown()


@pytest.fixture()
def test_cfg(tmp_path):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["paths"].update({
        "interests_file": str(FIXTURES / "interests_test.txt"),
        "output_dir": str(tmp_path / "output"),
        "cache_dir": str(tmp_path / "cache"),
        "log_dir": str(tmp_path / "logs"),
    })
    cfg["crawler"]["request_delay_seconds"] = 0
    cfg["crawler"]["timeout_seconds"] = 5
    cfg["output"]["include_excluded_sheet"] = True
    cfg["publications"]["enabled"] = False       # tests never use the internet
    return cfg


@pytest.fixture()
def resume_path():
    return FIXTURES / "resume_test.txt"
