"""Exercise desktop response handling without launching a browser."""
import io
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

desktop = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/desktop.py"))


def request(path, key="", host="127.0.0.1:8765"):
    handler = object.__new__(desktop["Studio"])
    handler.server = SimpleNamespace(server_port=8765, key="test-session")
    handler.path = path
    handler.request_version = "HTTP/1.1"
    handler.command = "GET"
    handler.requestline = "GET " + path + " HTTP/1.1"
    handler.headers = {"Host": host, "X-Studio-Session": key}
    handler.wfile = io.BytesIO()
    handler.do_GET()
    return handler.wfile.getvalue()


class DesktopTest(unittest.TestCase):
    def test_access(self):
        self.assertIn(b"403 Forbidden", request("/host-sample"))
        self.assertIn(b"403 Forbidden", request("/", host="untrusted.example"))
        self.assertIn(b"404 Not Found", request("/../scripts/desktop.py"))
        self.assertIn(b'"available"', request("/host-sample", "test-session"))

    def test_shell(self):
        page = request("/")
        self.assertIn(b"studio-desktop", page)
        self.assertNotIn(b"analytics-consent.js", page)
        for path in desktop["ASSETS"]:
            self.assertIn(b"200 OK", request("/" + path))

    def test_live_sample(self):
        data = desktop["sample"]()
        self.assertTrue(0 <= data["cpu"] <= 100)
        self.assertTrue(0 <= data["percent"] <= 100)
        self.assertGreaterEqual(data["total"], data["available"])


if __name__ == "__main__":
    unittest.main()
