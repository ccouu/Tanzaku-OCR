"""Content-addressed VLM requests/results and conservative visual deduplication."""
from __future__ import annotations

import hashlib
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
import threading
import time
import uuid
from typing import Any

from PIL import Image, ImageOps


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def image_identity(image: Image.Image) -> dict[str, Any]:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    reduced = rgb.convert("L").resize((9, 8))
    small = list(reduced.get_flattened_data() if hasattr(reduced, "get_flattened_data") else reduced.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(small[y * 9 + x] > small[y * 9 + x + 1])
    return {"size": list(rgb.size), "pixels": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "dhash": f"{bits:016x}"}


def near_duplicate_pairs(records: list[dict[str, Any]], distance: int = 3,
                         limit: int = 1000) -> list[dict[str, Any]]:
    """Review candidates only. Perceptual similarity never authorizes label reuse."""
    pairs = []
    if not 0 <= distance <= 3:
        raise ValueError("Four-band candidate index supports distances 0..3")
    bands: dict[tuple[int, int], list[int]] = {}
    for i, a in enumerate(records):
        bits = int(a["visual"]["dhash"], 16)
        keys = [(n, (bits >> (16 * n)) & 65535) for n in range(4)]
        candidates = sorted({j for key in keys for j in bands.get(key, [])})
        for j in candidates:
            b = records[j]
            aw, ah = a["visual"]["size"]
            bw, bh = b["visual"]["size"]
            if abs((aw / ah) / (bw / bh) - 1) > .05:
                continue
            d = (int(a["visual"]["dhash"], 16) ^ int(b["visual"]["dhash"], 16)).bit_count()
            if d <= distance and a["visual"]["pixels"] != b["visual"]["pixels"]:
                pairs.append({"a": a["id"], "b": b["id"], "distance": d,
                              "action": "review_only_no_label_reuse"})
                if len(pairs) >= limit:
                    return pairs
        for key in keys:
            bands.setdefault(key, []).append(i)
    return pairs


class ResultCache:
    """Reject stale/corrupted entries rather than trusting IDs or file size."""
    def __init__(self, root: Path):
        self.root = Path(root)
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @contextmanager
    def lock(self, contract: dict[str, Any]):
        """Serialize identical work across threads AND processes sharing this cache."""
        key = digest(contract)
        with self._guard:
            local_lock = self._locks.setdefault(key, threading.Lock())
        with local_lock:
            path = self.root / "locks" / (key + ".lock")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a+b") as handle:
                if handle.seek(0, 2) == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    acquire = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    release = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    acquire = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    release = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                deadline = time.monotonic() + 180
                while True:
                    try:
                        acquire()
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Another worker still owns this VLM cache request")
                        time.sleep(.1)
                try:
                    yield
                finally:
                    handle.seek(0)
                    release()

    def get(self, namespace: str, contract: dict[str, Any]) -> Any | None:
        path = self.root / namespace / (digest(contract) + ".json")
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if (obj["contract"] == contract and obj["payload_sha256"] == digest(obj["payload"])):
                return obj["payload"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def put(self, namespace: str, contract: dict[str, Any], payload: Any) -> None:
        atomic_json(self.root / namespace / (digest(contract) + ".json"),
                    {"contract": contract, "payload": payload, "payload_sha256": digest(payload)})


class VLMGateway:
    """Lazy SDK client, immutable request cache and usage audit; fake-client injectable."""
    def __init__(self, cache: ResultCache, model: str, client: Any = None, retries: int = 2,
                 thinking_budget: int | None = 0):
        self.cache, self.model, self.client, self.retries = cache, model, client, retries
        self.thinking_budget = thinking_budget
        self.calls = 0

    def request(self, prompt: str, *, image: Image.Image | None = None,
                scope: str, json_output: bool = False, variant: str = "initial") -> str:
        image_bytes = None
        if image is not None:
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            image_bytes = buf.getvalue()
        contract = {"version": 1, "model": self.model, "prompt": prompt, "scope": scope,
                    "image_sha256": hashlib.sha256(image_bytes).hexdigest() if image_bytes else None,
                    "temperature": 0.0, "thinking_budget": self.thinking_budget,
                    "json_output": json_output, "variant": variant}
        with self.cache.lock(contract):
            cached = self.cache.get("requests", contract)
            if cached is not None:
                return cached["text"]
            from google import genai
            from google.genai import types
            if self.client is None:
                key = os.environ.get("GEMINI_API_KEY")
                if not key:
                    raise RuntimeError("GEMINI_API_KEY not found in environment")
                self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=90_000))
            contents: list[Any] = [prompt]
            if image_bytes is not None:
                contents.append(types.Part.from_bytes(data=image_bytes, mime_type="image/png"))
            config: dict[str, Any] = {"temperature": 0.0}
            if self.thinking_budget is not None and hasattr(types, "ThinkingConfig"):
                config["thinking_config"] = types.ThinkingConfig(thinking_budget=int(self.thinking_budget))
            if json_output:
                config["response_mime_type"] = "application/json"
            for attempt in range(self.retries):
                try:
                    response = self.client.models.generate_content(
                        model=self.model, contents=contents,
                        config=types.GenerateContentConfig(**config))
                except Exception as exc:
                    code = getattr(exc, "code", None)
                    if code in (400, 401, 403, 404) or attempt + 1 == self.retries:
                        raise RuntimeError(f"VLM request failed ({type(exc).__name__}); request={digest(contract)}") from None
                    time.sleep(min(20, 2 * (attempt + 1)))
                    continue
                self.calls += 1
                text = (response.text or "").strip()
                usage = getattr(response, "usage_metadata", None)
                usage = usage.model_dump(mode="json") if hasattr(usage, "model_dump") else None
                # Persistence failures are not API failures: never repeat a paid request here.
                self.cache.put("requests", contract, {"text": text, "usage": usage})
                return text
        raise RuntimeError("No VLM attempts configured")
