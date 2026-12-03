"""Loopback browser review servers. Deliver the write capability in the launch URL fragment."""
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, address, handler):
        if address[0] != "127.0.0.1":
            raise ValueError("Review server requires IPv4 loopback")
        self.write_token = secrets.token_hex(32)
        super().__init__(address, handler)

    @property
    def launch_url(self):
        return f"http://127.0.0.1:{self.server_port}/#write={self.write_token}"


class ReviewRequestHandler(BaseHTTPRequestHandler):
    def parse_request(self):
        if not super().parse_request():
            return False
        port = self.server.server_port
        if self.headers.get("Host") not in {f"localhost:{port}", f"127.0.0.1:{port}"}:
            self.send_error(403, "Unexpected review host")
            return False
        self.connection.settimeout(15)
        return True

    def allow_write(self):
        origins = {f"http://{host}:{self.server.server_port}" for host in ("localhost", "127.0.0.1")}
        origin = self.headers.get("Origin")
        if (origin is not None and origin not in origins) or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self.send_error(403, "Cross-origin review write")
            return False
        if self.headers.get_content_type() != "application/json":
            self.send_error(415, "Expected JSON")
            return False
        token = self.headers.get("X-Review-Token", "")
        if not token.isascii() or not secrets.compare_digest(token, self.server.write_token):
            self.send_error(403, "Open the launch URL printed by the reviewer")
            return False
        return True


def review_html(template):
    from pathlib import Path
    bootstrap = Path(__file__).with_name("review_capability.js").read_text(encoding="utf-8")
    return template.replace("/* REVIEW_CAPABILITY */", bootstrap)
