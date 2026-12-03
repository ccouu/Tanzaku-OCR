"""Shared persistence and HTTP adapter for manual photo ratings."""
from datetime import datetime, timezone
from http import HTTPStatus
import json
import mimetypes
from pathlib import Path
import threading
from typing import Any
from urllib.parse import unquote, urlparse

from src.common.local_review import ReviewRequestHandler, review_html


def load_labels(labels_json: Path) -> dict[str, dict[str, Any]]:
    if not labels_json.exists():
        return {}
    data = json.loads(labels_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("labels"), dict):
        raise ValueError(f"Invalid review ledger: {labels_json}")
    return data["labels"]


def save_labels_atomic(
    labels_json: Path,
    audit_jsonl: Path,
    labels: dict[str, dict[str, Any]],
    audit_entry: dict[str, Any] | None = None,
) -> None:
    labels_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_labeled": sum(
            1
            for v in labels.values()
            if v.get("label") in ("1", "2", "3", "4", "5") or v.get("rotated") or v.get("heavily_handwritten")
        ),
        "labels": labels,
    }
    tmp = labels_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(labels_json)
    if audit_entry is not None:
        with audit_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")


def make_photo_label_handler(scan, labels_json, audit_jsonl, labels, *, raw):
    """Serve a fixed or refreshable photo inventory with the same authenticated review UI."""
    template = Path(__file__).with_name("photo_label_review.html").read_text(encoding="utf-8")
    page = review_html(template.replace("__RAW__", "yes" if raw else "no")).encode("utf-8")
    lock = threading.Lock()
    state: dict[str, Any] = {"items": [], "img_map": {}}

    def refresh() -> tuple[list[dict[str, Any]], dict[str, Path]]:
        items, img_map = scan()
        state["items"] = items
        state["records"] = {item["uid"]: item for item in items}
        state["img_map"] = img_map
        return items, img_map

    refresh()

    class Handler(ReviewRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = page
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/init":
                with lock:
                    items, _ = refresh()
                    snap = dict(labels)
                self._send_json({"total": len(items), "items": items, "labels": snap})
                return

            if parsed.path.startswith("/img/"):
                uid = unquote(parsed.path[len("/img/"):])
                with lock:
                    p = state["img_map"].get(uid)
                    if p is None:
                        _, img_map = refresh()
                        p = img_map.get(uid)
                if p is None or not p.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                    return
                ctype, _ = mimetypes.guess_type(str(p))
                raw = p.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/label":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if not self.allow_write():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= 65536:
                self.send_error(413, "Expected a bounded label record")
                return
            body = self.rfile.read(length)
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json({"error": "invalid json"}, status=400)
                return
            if not isinstance(req, dict):
                self._send_json({"error": "expected a JSON object"}, status=400)
                return
            uid = str(req.get("uid", ""))
            with lock:
                if uid not in state["img_map"]:
                    refresh()
                if uid not in state["img_map"]:
                    self._send_json({"error": "unknown uid"}, status=404)
                    return
                item = state["records"][uid]
            lbl = req.get("label")
            if lbl is not None and str(lbl) not in ("1", "2", "3", "4", "5"):
                self._send_json({"error": "invalid label"}, status=400)
                return
            rot = bool(req.get("rotated", False))
            hw = bool(req.get("heavily_handwritten", False))
            ts = datetime.now(timezone.utc).isoformat()
            rec = {
                "uid": uid,
                **{key: item.get(key) for key in (
                    ("cohort", "page_id", "restaurant_id", "image_rel") if raw
                    else ("cohort", "page_id", "split", "upright_png_rel")
                )},
                "label": str(lbl) if lbl is not None else None,
                "rotated": rot,
                "heavily_handwritten": hw,
                "updated_at_utc": ts,
            }
            with lock:
                if rec["label"] is None and not rec["rotated"] and not rec["heavily_handwritten"]:
                    labels.pop(uid, None)
                else:
                    labels[uid] = rec
                save_labels_atomic(labels_json, audit_jsonl, labels, audit_entry=rec)
            self._send_json({"ok": True, "saved": rec})

    return Handler


