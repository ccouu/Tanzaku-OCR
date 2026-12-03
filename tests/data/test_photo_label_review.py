import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from scripts.data import menu_2259_label_server, menu_batch6_label_server
from src.common.local_review import ReviewServer


@pytest.mark.parametrize("raw", [True, False])
def test_review_launch_credentials_and_catalog_provenance(tmp_path, raw, monkeypatch):
    ledger, audit = tmp_path / "labels.json", tmp_path / "audit.jsonl"
    photo = tmp_path / "retty_123_456.jpg"
    photo.touch()
    if raw:
        handler = menu_batch6_label_server.make_handler(tmp_path, ledger, audit, {}, cohort="batch7")
    else:
        monkeypatch.setattr(menu_2259_label_server, "LABELS_JSON", ledger)
        monkeypatch.setattr(menu_2259_label_server, "LABELS_AUDIT_JSONL", audit)
        item = {"uid": "one", "page_id": "page", "split": "val", "cohort": "batch5", "upright_png_rel": photo.name}
        handler = menu_2259_label_server.make_handler([item], {"one": photo}, {})
    with ReviewServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = server.launch_url.split("#")[0]
        try:
            with urlopen(base) as response:
                html = response.read().decode()
                assert "X-Review-Token" in html and server.write_token not in html
            with urlopen(base + "api/init") as response:
                item = json.load(response)["items"][0]
            req = Request(base + "api/label", data=json.dumps({
                "uid": item["uid"], "page_id": "incorrect-client-id", "label": "4"
            }).encode(), headers={"Content-Type": "application/json"})
            with pytest.raises(HTTPError) as exc:
                urlopen(req)
            assert exc.value.code == 403 and not ledger.exists()
            req.add_header("X-Review-Token", server.write_token)
            with urlopen(req) as response:
                assert json.load(response)["saved"]["page_id"] == item["page_id"]
            saved = json.loads(ledger.read_text())["labels"][item["uid"]]
            assert saved["label"] == "4" and saved["page_id"] == item["page_id"]
        finally:
            server.shutdown()
            thread.join()
