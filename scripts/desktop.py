"""Run the browser studio with optional host-wide psutil measurements."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import webbrowser

import psutil


ROOT = Path(__file__).resolve().parents[1] / "docs"
ASSETS = {
    "index.html", "wiki.html", "style.css", "icon.svg", "manifest.webmanifest",
    "settings.js", "storage.js", "app.js", "workspace.js", "gallery.js",
    "monitor.js", "studio.js", "tasks.js", "worker.js", "engine.js", "vendor/tf.min.js",
}
ASSETS.add("models/query-10m/model.json")
ASSETS.update(f"models/query-10m/part-{i}.txt" for i in range(14))
TYPES = {
    ".json": "application/json", ".txt": "text/plain",
    ".js": "text/javascript", ".html": "text/html", ".css": "text/css",
    ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json",
}


def sample():
    ram = psutil.virtual_memory()
    return {
        "cpu": psutil.cpu_percent(interval=0.15),
        "total": ram.total,
        "available": ram.available,
        "percent": ram.percent,
    }


class Studio(BaseHTTPRequestHandler):
    def send_bytes(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != "127.0.0.1:" + str(self.server.server_port):
            return self.send_error(403)
        path = self.path.partition("?")[0]
        if path == "/host-sample":
            key = self.headers.get("X-Studio-Session", "")
            if not secrets.compare_digest(key.encode(), self.server.key.encode()):
                return self.send_error(403)
            return self.send_bytes("application/json", json.dumps(sample()).encode())
        name = "index.html" if path == "/" else path[1:]
        if name not in ASSETS:
            return self.send_error(404)
        asset = ROOT / name
        data = asset.read_bytes()
        if asset.suffix == ".html":
            data = data.replace(b'<script defer src="./analytics-consent.js"></script>', b'')
            tag = '<meta name="studio-desktop" content="' + self.server.key + '">'
            data = data.replace(b"<head>", b"<head>" + tag.encode())
        self.send_bytes(TYPES[asset.suffix], data)

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Studio) as server:
        server.key = secrets.token_hex(24)
        url = "http://127.0.0.1:" + str(server.server_port) + "/"
        print("Studio 3.0 at", url, "· Ctrl+C to stop", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
