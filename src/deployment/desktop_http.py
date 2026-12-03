"""Local HTTP adapter for the Stage 4 capture engine."""
from __future__ import annotations
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import secrets
import time
from typing import Any, TYPE_CHECKING
from urllib.parse import urlparse
from archive.yolo_legacy.src.recognition.lexicon_lookup.menu_pipeline import MAX_MENU_UPLOAD_BYTES
if TYPE_CHECKING:
    from .desktop_backend import Stage4Engine


def create_stage4_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8790,
    engine: Stage4Engine | None = None,
    session_token: str | None = None,
    web_dir: Path | None = None,
    extra_allowed_origins: tuple[str, ...] = (),
) -> tuple[ThreadingHTTPServer, str]:
    """Create loopback-only HTTP server with session-token auth and strict CORS."""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError(f"Refusing non-loopback bind host={host!r}; Stage 4 desktop backend is loopback-only.")
    bind_host = "127.0.0.1" if host == "localhost" else host
    token = session_token or secrets.token_hex(24)
    if engine is None:
        from .desktop_backend import Stage4Engine
        engine = Stage4Engine()
    eng = engine
    web_root = Path(web_dir).resolve() if (web_dir and Path(web_dir).is_dir()) else None

    allowed_origins = {
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        *extra_allowed_origins,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet structured logs

        def _cors_headers(self) -> None:
            origin = self.headers.get("Origin")
            if origin and origin in allowed_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Stage4-Token, X-Capture-Id, X-Stream-Width, X-Stream-Height, X-Stream-Rotation, X-Capture-Source, X-Filename, X-Confidence, X-Alpha-Lm, X-Decode-Mode")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _require_auth(self) -> bool:
            got = self.headers.get("X-Stage4-Token", "")
            if not secrets.compare_digest(got, token):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized: missing or invalid X-Stage4-Token"})
                return False
            return True

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, eng.health_summary())
                return

            if path == "/api/bootstrap":
                # Loopback same-origin bootstrap so the served Flutter Web app receives its session token cleanly
                host_hdr = (self.headers.get("Host") or "").split(":")[0]
                if host_hdr not in ("127.0.0.1", "localhost"):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Bootstrap allowed on loopback only"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "session_token": token,
                        "backend_id": eng.backend_id,
                        "device": str(eng.device),
                        "device_name": eng.device_name,
                        "bundle_id": eng.bundle["bundle_id"],
                        "ui_mode": "flutter_web_desktop_demo",
                    },
                )
                return

            if path == "/api/bundle":
                if not self._require_auth():
                    return
                self._send_json(HTTPStatus.OK, eng.bundle)
                return

            m_run = re.fullmatch(r"/api/runs/([A-Za-z0-9_.-]+)", path)
            if m_run:
                if not self._require_auth():
                    return
                try:
                    self._send_json(HTTPStatus.OK, eng.get_run(m_run.group(1)))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            m_img = re.fullmatch(r"/api/captures/([A-Za-z0-9_.-]+)/image", path)
            if m_img:
                if not self._require_auth():
                    return
                try:
                    raw = eng.get_capture_image_bytes(m_img.group(1))
                    self.send_response(HTTPStatus.OK)
                    self._cors_headers()
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            # Serve built Flutter web assets strictly inside web_root (path-traversal protected)
            if web_root is not None and not path.startswith("/api/"):
                rel = "index.html" if path in ("", "/") else path.lstrip("/")
                cand = (web_root / rel).resolve()
                if not cand.is_relative_to(web_root) or not cand.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                ctype, _ = mimetypes.guess_type(str(cand))
                raw = cand.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

        def do_POST(self) -> None:
            req_mono = time.perf_counter()
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._require_auth():
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len < 0:
                    raise ValueError()
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            if content_len > MAX_MENU_UPLOAD_BYTES + 4096:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Upload exceeds 16 MB limit"})
                return
            t_read0 = time.perf_counter()
            body = self.rfile.read(content_len) if content_len > 0 else b""
            request_read_ms = round((time.perf_counter() - t_read0) * 1000.0, 2)

            if path == "/api/capture":
                try:
                    sw = self.headers.get("X-Stream-Width")
                    sh = self.headers.get("X-Stream-Height")
                    srot = self.headers.get("X-Stream-Rotation")
                    run = eng.start_capture_job(
                        image_bytes=body,
                        filename=self.headers.get("X-Filename", "capture.png"),
                        capture_id=self.headers.get("X-Capture-Id") or None,
                        stream_width=int(sw) if sw else None,
                        stream_height=int(sh) if sh else None,
                        stream_rotation=int(srot) if srot else 0,
                        capture_source=self.headers.get("X-Capture-Source", "import"),
                        confidence=float(self.headers.get("X-Confidence", "0.35")),
                        alpha_lm=float(self.headers.get("X-Alpha-Lm", "0.30")),
                        decode_mode=self.headers.get("X-Decode-Mode", "charlm_r1"),
                        request_received_mono=req_mono,
                        request_read_ms=request_read_ms,
                    )
                    self._send_json(HTTPStatus.ACCEPTED, run)
                except (ValueError, OverflowError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/reprocess":
                try:
                    obj = json.loads(body.decode("utf-8"))
                    run = eng.start_reprocess_job(
                        capture_id=str(obj["capture_id"]),
                        confidence=float(obj.get("confidence", 0.35)),
                        alpha_lm=float(obj.get("alpha_lm", 0.30)),
                        decode_mode=str(obj.get("decode_mode", "charlm_r1")),
                        request_received_mono=req_mono,
                        request_read_ms=request_read_ms,
                    )
                    self._send_json(HTTPStatus.ACCEPTED, run)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            m_can = re.fullmatch(r"/api/runs/([A-Za-z0-9_.-]+)/cancel", path)
            if m_can:
                try:
                    self._send_json(HTTPStatus.OK, eng.cancel_run(m_can.group(1)))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    srv = ThreadingHTTPServer((bind_host, int(port)), Handler)
    return srv, token


