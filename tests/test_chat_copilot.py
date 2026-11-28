"""Copilot: rotation / auto-orient, policy rules taught in words, explanations, retrieval + packaging, synthetic
masking and the shared orchestrator's privacy guarantees (requires Tesseract with the osd traineddata)."""
import asyncio
import io
import json
import re
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from agent.orchestrator import AgentOrchestrator, ToolOutcome, mask_user_text
from server.image_preprocessing import load_bgr, normalize_angle, rotate_image, rotate_quarter, save_png
from server.ocr_engine import ocr_file
from server.pii_detector import cnp_control_digit, cnp_is_valid, iban_is_valid
from server.pipeline import PrivacyPipeline, _norm
from server.rule_learner import PolicyError, PolicyRule, RuleStore, parse_instruction
from server.synthetic_data import SyntheticFactory, make_iban
from server.vault import IDProfileRecord
from ui import api as ui_api

FONT = "arial.ttf"
CNP_A = "296101233123" + cnp_control_digit("296101233123")
CNP_B = "185030722456" + cnp_control_digit("185030722456")
IBAN = "RO49BTRL0301202S83451XX1"          # shape only; the detector validates real ones via mod-97


@pytest.fixture
def rules_path(tmp_path, monkeypatch):
    path = tmp_path / "learned_rules.json"
    monkeypatch.setenv("LEARNED_RULES_PATH", str(path))
    return path


def _page(lines: list[str], size=(1500, 900), font_px=34) -> Image.Image:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, font_px)
    for i, line in enumerate(lines):
        d.text((60, 60 + i * int(font_px * 2)), line, fill="black", font=f)
    return img


def _person_lines(name: str, cnp: str) -> list[str]:
    return ["CERERE PENTRU ELIBERAREA UNUI CERTIFICAT", f"Subsemnatul {name}, CNP {cnp},",
            "domiciliat in Str. Florilor nr. 3, Iasi, judetul Iasi,", "va rog sa imi eliberati un certificat",
            "de atestare fiscala necesar la banca.", "Data: 12.03.2024", "Semnatura indescifrabila"]


def _text(words) -> str:
    return _norm(" ".join(w.text for w in words))


# ----------------------------------------------------------------------------- 1. rotation + auto-orient
def test_normalize_angle_and_lossless_rotation(tmp_path):
    assert [normalize_angle(a) for a in (0, 90, -90, 180, 270, 450, -270)] == [0, 90, 270, 180, 270, 90, 90]
    with pytest.raises(ValueError):
        normalize_angle(45)
    img = np.zeros((20, 40, 3), np.uint8)
    img[0, 0] = (255, 0, 0)
    r = rotate_quarter(img, 90)
    assert r.shape == (40, 20, 3) and tuple(r[0, -1]) == (255, 0, 0)       # top-left -> top-right (clockwise)
    assert np.array_equal(rotate_quarter(rotate_quarter(img, 90), -90), img)
    path = tmp_path / "x.png"
    save_png(str(path), img)
    assert rotate_image(str(path), 180).shape == img.shape


def test_exif_orientation_is_applied(tmp_path):
    img = Image.new("RGB", (300, 120), "white")
    exif = Image.Exif()
    exif[0x0112] = 6                                   # "rotate 90 CW to display" (phone held upright)
    path = tmp_path / "phone.jpg"
    img.save(path, exif=exif.tobytes())
    assert load_bgr(str(path)).shape[:2] == (300, 120)


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_rotated_scan_recovers_ocr_and_redaction(angle, tmp_path):
    upright = _page(_person_lines("Ionescu Maria Elena", CNP_A))
    path = tmp_path / f"rot{angle}.png"
    Image.fromarray(np.asarray(upright)).rotate(-angle, expand=True).save(path)     # PIL rotates CCW
    sideways = ocr_file(str(path), "doc_side", tmp_path / "w1", auto_orient=False)
    assert CNP_A not in _text(sideways.words)                                       # unreadable as uploaded
    fixed = ocr_file(str(path), "doc_fix", tmp_path / "w2", rotation=(360 - angle) % 360, auto_orient=False)
    assert CNP_A in _text(fixed.words) and fixed.avg_confidence > 80                # manual rotation
    auto = ocr_file(str(path), "doc_auto", tmp_path / "w3")                         # OSD fallback
    assert auto.orientation == (360 - angle) % 360 and CNP_A in _text(auto.words)
    pipe = PrivacyPipeline(output_dir=tmp_path / "out")
    doc = pipe.ocr_document(str(path))
    assert doc["orientation"] == (360 - angle) % 360
    det = pipe.detect_pii(doc["doc_id"])
    assert det["summary"]["CNP"] >= 1
    ver = pipe.verify_redaction(pipe.redact_image(doc["doc_id"], det["detection_id"])["result_id"])
    assert ver["status"] == "PASS"


# ----------------------------------------------------------------------------- 2. policy rules in words
@pytest.mark.parametrize("text,kind,expect", [
    ("Stop blurring invoice series numbers", "allow", "invoice series no"),
    ("Nu mai blura numerele de comandă", "allow", "no order"),
    ("Stop blurring customer numbers", "allow", "customer no"),
    ("stop blurring dates", "allow", "ID_DATE"),
    ("Always blur codes starting with RO-INT-", "deny", "RO-INT-"),
    ("Blurează mereu codurile care încep cu RO-INT-", "deny", "RO-INT-"),
    ("always redact anything containing 'PRJ-X'", "deny", "PRJ-X"),
    ("Raise face detection threshold to 0.85", "threshold", 0.85),
    ("pragul pentru fete la 70%", "threshold", 0.7),
])
def test_parse_instruction(text, kind, expect):
    r = parse_instruction(text)
    assert r.type == kind
    assert expect in (r.label, r.kind, r.text, r.value)


@pytest.mark.parametrize("text", ["stop blurring CNP", "do not blur the IBAN", "stop blurring names",
                                  "nu mai blura adresa", "stop blurring faces", "stop blurring phone numbers",
                                  "set face threshold to 0.95", "always blur codes starting with 1234567",
                                  "hello there", ""])
def test_parse_instruction_refusals(text):
    with pytest.raises(PolicyError):
        parse_instruction(text)


def test_policy_store_validates_on_load(rules_path):
    store = RuleStore.shared()
    good = store.add_policy(parse_instruction("Always blur codes starting with RO-INT-"))
    store.add_policy(parse_instruction("face threshold 0.8"))
    store.add_policy(parse_instruction("face threshold 0.7"))                    # newest threshold wins
    assert store.threshold("face_score", 0.6) == 0.7
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    data["policy"] += [
        {"id": "r_aaaaaaaa", "type": "allow", "kind": "CNP"},                     # protected type
        {"id": "r_bbbbbbbb", "type": "deny", "match": "prefix", "text": "1960524331234"},
        {"id": "r_cccccccc", "type": "threshold", "kind": "face_score", "value": 0.05},
        {"id": "r_dddddddd", "type": "allow", "label": "iban"},
        {"id": "bad id", "type": "deny", "match": "prefix", "text": "AB-"},
    ]
    rules_path.write_text(json.dumps(data), encoding="utf-8")
    ids = {r.id for r in RuleStore.shared().policy()}
    assert good.id in ids and not ids & {"r_aaaaaaaa", "r_bbbbbbbb", "r_cccccccc", "r_dddddddd", "bad id"}


def _detect_words(pipe, doc_id):
    det = pipe.vault.get_detection(pipe.detect_pii(doc_id)["detection_id"])
    doc = pipe.vault.get_document(doc_id)
    covered = {_norm(doc.words[i].text) for e in det.entities for i in e.word_indices}
    return det, covered


def test_deny_and_allow_rules_change_redaction(rules_path, tmp_path):
    iban = make_iban(__import__("random").Random(3))
    lines = ["INVOICE", "Customer no: 4821377", f"IBAN: {iban}", "Cod intern: RO-INT-4471-AB",
             "Total: 120.50 lei"]
    path = tmp_path / "inv.png"
    _page(lines).save(path)
    pipe = PrivacyPipeline(output_dir=tmp_path / "out")
    doc = pipe.ocr_document(str(path))["doc_id"]
    det, covered = _detect_words(pipe, doc)
    assert "4821377" in covered and "ROINT4471AB" not in covered
    store = RuleStore.shared()
    store.add_policy(parse_instruction("Always blur codes starting with RO-INT-"))
    store.add_policy(parse_instruction("Stop blurring customer numbers"))
    det, covered = _detect_words(pipe, doc)
    assert "ROINT4471AB" in covered                                              # denied code is blurred now
    assert "4821377" not in covered and det.policy_allowed >= 1                  # allowed value stays visible
    assert any(e.type == "IBAN" for e in det.entities)                           # protected types untouched
    red = pipe.redact_image(doc, det.detection_id)
    _, words = __import__("server.ocr_engine", fromlist=["ocr_image"]).ocr_image(load_bgr(red["output_path"]),
                                                                                deskew=False)
    text = _text(words)
    assert "ROINT" not in text and "4821377" in text and _norm(iban)[:10] not in text


def test_face_threshold_rule_reaches_yunet(rules_path, monkeypatch):
    from server import pii_detector
    seen = []
    monkeypatch.setattr(pii_detector, "_yunet", lambda img, thr: seen.append(thr) or [])
    RuleStore.shared().add_policy(parse_instruction("Raise face detection threshold to 0.85"))
    import cv2
    path = rules_path.parent / "blank.png"
    cv2.imwrite(str(path), np.full((200, 200, 3), 255, np.uint8))
    pii_detector._face_boxes(str(path), 1)
    assert seen and all(t == 0.85 for t in seen)


# ----------------------------------------------------------------------------- 3. explanations
def test_explain_redaction_and_plan_round_trip(rules_path, tmp_path):
    path = tmp_path / "cnp.png"
    _page(_person_lines("Ionescu Maria Elena", CNP_A)).save(path)
    pipe = PrivacyPipeline(output_dir=tmp_path / "out")
    doc_id = pipe.ocr_document(str(path))["doc_id"]
    det_id = pipe.detect_pii(doc_id)["detection_id"]
    doc = pipe.vault.get_document(doc_id)
    w = next(w for w in doc.words if CNP_A in w.text.replace(" ", ""))
    out = pipe.explain_redaction(det_id, w.x + w.w / 2, w.y + w.h / 2)
    assert out["matched"] >= 1
    top = out["boxes"][0]
    assert top["type"] == "CNP" and top["whitelistable"] is False and top["source"]
    assert CNP_A not in json.dumps(out)                                           # value-free
    summary = pipe.explain_redaction(det_id)
    assert {"CNP", "PERSON_NAME"} <= {t["type"] for t in summary["by_type"]}
    plan = pipe.export_plan(det_id)
    assert len(plan["box_meta"]) == len(plan["boxes"]) and CNP_A not in json.dumps(plan)
    det2 = pipe.import_plan(doc_id, [p.base_image_path for p in doc.pages], plan, extra_boxes=[(1, 5, 5, 20, 20)])
    rel = pipe.explain_redaction(det2, (w.x + w.w / 2) / doc.pages[0].width, (w.y + w.h / 2) / doc.pages[0].height)
    assert rel["boxes"][0]["type"] == "CNP"
    assert pipe.explain_redaction(det2, 10, 10)["boxes"][0]["type"] == "MANUAL"


# ----------------------------------------------------------------------------- 4. synthetic data / enrichment
def test_synthetic_factory_values_are_valid_and_consistent():
    f = SyntheticFactory(7)
    cnp = f.replace("CNP", CNP_A)
    assert cnp_is_valid(cnp) and cnp != CNP_A and cnp[0] in "26"                 # same sex digit family
    assert f.replace("CNP", CNP_A) == cnp                                        # consistent within a document
    iban = f.replace("IBAN", "RO49 AAAA 1B31 0075 9384 0000")
    assert iban_is_valid(iban.replace(" ", "")) and " " in iban
    assert re.fullmatch(r"\d\d\.\d\d\.\d{4}-\d\d\.\d\d\.\d{4}", f.replace("ID_DATE", "05.11.2018-20.05.2033"))
    assert re.fullmatch(r"[A-Z]{2} \d{6}", f.replace("ID_SERIES", "SV 123456"))
    assert f.replace("PERSON_NAME", "POPESCU ION").isupper()


def test_synthetic_mask_replaces_every_value(rules_path, tmp_path):
    path = tmp_path / "cerere.png"
    _page(_person_lines("Ionescu Maria Elena", CNP_A)).save(path)
    pipe = PrivacyPipeline(output_dir=tmp_path / "out")
    doc = pipe.ocr_document(str(path))["doc_id"]
    det = pipe.detect_pii(doc)["detection_id"]
    out = pipe.synthetic_mask(doc, det)
    assert out["verified"] and out["leak_count"] == 0 and out["replaced"].get("CNP") == 1
    from server.ocr_engine import ocr_image
    _, words = ocr_image(load_bgr(out["output_path"]), deskew=False)
    text = _text(words)
    assert CNP_A not in text and "IONESCU" not in text
    fakes = re.findall(r"(?<!\d)\d{13}(?!\d)", text)
    assert fakes and all(cnp_is_valid(c) for c in fakes)                         # a valid synthetic CNP
    assert "CERERE" in text                                                       # non-personal text intact


def test_enrich_profile_derives_from_cnp(tmp_path):
    pipe = PrivacyPipeline(output_dir=tmp_path)
    pipe.vault.put_profile(IDProfileRecord("doc_x", {"last_name": "Pop", "first_name": "Ana", "cnp": CNP_A},
                                           {"cnp": 0.99}, True, True))
    out = pipe.enrich_profile("doc_x")
    assert {"full_name", "birth_date", "sex", "nationality"} <= set(out["enriched_fields"])
    assert "id_series" in out["missing_fields"]
    assert pipe.vault.get_profile("doc_x").fields["birth_date"] == "12.10.1996"


# ----------------------------------------------------------------------------- 5. web UI: chat, rotation, packages
@pytest.fixture
def client(tmp_path, monkeypatch, rules_path):
    monkeypatch.setattr(ui_api, "STORE", ui_api.Store(tmp_path / "ws"))
    monkeypatch.setattr(ui_api, "chat_llm", lambda: None)            # offline unless a test installs a fake LLM
    with TestClient(ui_api.app) as c:
        r = c.post("/api/login", json={"username": ui_api.UI_USERNAME, "passphrase": ui_api.UI_PASSPHRASE})
        assert r.status_code == 200
        yield c


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _wait_idle(c, folder_id, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        docs = c.get(f"/api/folders/{folder_id}/documents").json()["documents"]
        if docs and not any(d["status"] in ("QUEUED", "SCANNING") for d in docs):
            return docs
        time.sleep(0.4)
    raise AssertionError("documents were not processed in time")


def _upload(c, fid, files: dict[str, Image.Image]) -> list[dict]:
    r = c.post(f"/api/folders/{fid}/upload",
               files=[("files", (n, _png(img), "image/png")) for n, img in files.items()])
    assert r.status_code == 200
    return r.json()["added"]


def test_rotate_endpoint_rotates_clean_source_first(client):
    fid = client.post("/api/folders", json={"name": "rot"}).json()["folder_id"]
    doc = _upload(client, fid, {"cerere.png": _page(_person_lines("Ionescu Maria Elena", CNP_A))})[0]
    _wait_idle(client, fid)
    base = f"/api/folders/{fid}/documents/{doc['doc_id']}"
    assert client.post(f"{base}/manual-redact", json={"page": 1, "x": 10, "y": 10, "w": 30, "h": 30}).status_code == 200
    meta = ui_api._doc(fid, doc["doc_id"])
    upload = ui_api.STORE.upload_path(fid, meta)
    stored = upload.read_bytes()
    old_pdoc = meta["pipeline_doc_id"]
    up_w, up_h = Image.open(upload).size
    assert up_w > up_h                                                            # landscape upload
    r = client.post(f"{base}/rotate", json={"angle": 90}).json()
    assert r["rotation"] == 90 and r["manual_boxes_cleared"] == 1 and r["status"] == "QUEUED"
    assert {"type": "refresh_canvas", "doc_id": doc["doc_id"]} in r["ui_actions"]
    assert "active" not in r and "stored" not in r                                # file names stay server-side
    # the clean source is rotated on disk BEFORE the re-scan runs, and the old frame's cache is gone
    active = ui_api.STORE.original_path(fid, ui_api._doc(fid, doc["doc_id"]))
    assert active != upload and active.is_file()
    assert np.array_equal(np.asarray(Image.open(active).convert("RGB")),
                          np.rot90(np.asarray(Image.open(upload).convert("RGB")), k=-1))   # lossless, clockwise
    assert not list((ui_api.STORE.root / fid / "out" / "work").glob(f"{old_pdoc}_*"))
    docs = _wait_idle(client, fid)
    assert docs[0]["rotation"] == 90 and not docs[0].get("manual_boxes") and docs[0]["status"] == "BLURRED"
    w, h = Image.open(io.BytesIO(client.get(f"{base}/image/original").content)).size
    bw, bh = Image.open(io.BytesIO(client.get(f"{base}/image/blurred").content)).size
    assert h > w and bh > bw                                                      # scanned + blurred portrait
    dl = client.get(f"{base}/original")
    assert Image.open(io.BytesIO(dl.content)).size == (up_h, up_w)               # download = rotated clean file
    assert upload.read_bytes() == stored                                          # upload kept for re-rotation
    r = client.post(f"/api/documents/{doc['doc_id']}/rotate", json={"angle": -90}).json()   # alias, cumulative
    assert r["rotation"] == 0
    assert ui_api.STORE.original_path(fid, ui_api._doc(fid, doc["doc_id"])) == upload
    assert not list((ui_api.STORE.root / fid / "original").glob(f"{doc['doc_id']}_active.*"))
    assert _wait_idle(client, fid)[0]["status"] == "BLURRED"
    assert client.post(f"{base}/rotate", json={"angle": 45}).status_code == 422


def test_pipeline_rotate_and_rescan_source_first(tmp_path, rules_path):
    from server.image_preprocessing import rotate_source_file
    upright = _page(_person_lines("Ionescu Maria Elena", CNP_A))
    sideways = upright.rotate(90, expand=True)                                    # counter-clockwise on upload
    src = tmp_path / "scan.jpg"
    sideways.save(src, quality=95)
    pipe = PrivacyPipeline(output_dir=tmp_path / "out")
    res = pipe.rotate_and_rescan(str(src), 90, tmp_path / "rotated")
    assert res["orientation"] == 90 and res["source_path"].endswith(".png")
    assert Image.open(res["source_path"]).size == upright.size                    # rotated file on disk
    assert Path(pipe.vault.get_document(res["doc_id"]).source_path) == Path(res["source_path"])
    assert "CNP" in res["summary"]
    red = pipe.redact_image(res["doc_id"], res["detection_id"])
    assert pipe.verify_redaction(red["result_id"])["verified"]
    # PDFs keep their content: only the page /Rotate changes
    import pymupdf
    pdf = tmp_path / "doc.pdf"
    with pymupdf.open() as d:
        d.new_page(width=600, height=400)
        d.save(str(pdf))
    out = rotate_source_file(str(pdf), str(tmp_path / "doc_rot"), -90)
    with pymupdf.open(out) as d:
        assert d[0].rotation == 270 and (round(d[0].rect.width), round(d[0].rect.height)) == (400, 600)


def test_chat_input_text_is_high_contrast():
    css = (Path(__file__).resolve().parents[1] / "ui" / "static" / "styles.css").read_text(encoding="utf-8")
    assert re.search(r"button, input, textarea[^{]*\{[^}]*color: inherit", css)    # no browser-default black
    rule = re.search(r"#cpInput, \.chat-input[^{]*\{([^}]*)\}", css).group(1)
    assert "color: var(--chat-fg)" in rule and "caret-color" in rule
    assert "--chat-fg: #e6edf3" in css and re.search(r"#cpInput::placeholder[^{]*\{[^}]*#7d8590[^}]*opacity: 1", css)


def test_offline_chat_rotates_explains_and_teaches(client):
    fid = client.post("/api/folders", json={"name": "chat"}).json()["folder_id"]
    upright = _page(_person_lines("Ionescu Maria Elena", CNP_A))
    sideways = Image.fromarray(np.asarray(upright)).rotate(90, expand=True)        # uploaded vertically
    doc = _upload(client, fid, {"scan_vertical.png": sideways})[0]
    d = _wait_idle(client, fid)[0]
    assert d["rotation"] == 90 and d["status"] == "BLURRED"                       # auto-oriented on upload
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": doc["doc_id"],
                                       "message": "Imaginea e verticală, rotește-o la 90 de grade și re-scanează textul"})
    body = r.json()
    assert r.status_code == 200 and body["mode"] == "action" and body["tool"] == "rotate_and_rescan_document"
    assert any(a["type"] == "refresh_canvas" for a in body["ui_actions"])
    assert _wait_idle(client, fid)[0]["rotation"] == 180                          # manual turns are cumulative
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": doc["doc_id"],
                                       "message": "rotește automat pagina"}).json()
    assert r["tool"] == "rotate_and_rescan_document"
    d = _wait_idle(client, fid)[0]
    assert d["rotation"] == 90 and d["status"] == "BLURRED"                       # OSD brings it upright again
    # explain: whole document, then one point (inside the CNP box)
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": doc["doc_id"],
                                       "action": {"type": "explain"}}).json()
    assert "CNP" in r["reply"] and CNP_A not in json.dumps(r)
    plan = json.loads(ui_api.plan_path(fid, ui_api._doc(fid, doc["doc_id"])["pipeline_doc_id"]).read_text())
    i = next(k for k, m in enumerate(plan["box_meta"]) if m["type"] == "CNP")
    _, x, y, w, h = plan["boxes"][i]
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": doc["doc_id"], "action": {"type": "explain"},
                                       "selection": {"page": 1, "x": x + w / 2, "y": y + h / 2}}).json()
    assert "always redacted" in r["reply"]
    hl = next(a for a in r["ui_actions"] if a["type"] == "highlight_boxes")
    assert hl["boxes"][0][1:] == [x, y, w, h]
    # teach: refused for a protected type, stored + rescan otherwise
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": doc["doc_id"],
                                       "message": "stop blurring the CNP"}).json()
    assert "refused" in r["reply"].lower()
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": doc["doc_id"],
                                       "action": {"type": "whitelist", "rule": {"type": "allow", "kind": "ID_DATE"}}}).json()
    assert "+ allow" in r["reply"] and {"type": "update_rules_panel"} in r["ui_actions"]
    rules = client.get("/api/learned-rules").json()["rules"]
    assert any(x["type"] == "allow" and x["shape"] == "ID_DATE" for x in rules)
    _wait_idle(client, fid)
    audit = client.get(f"/api/folders/{fid}/documents/{doc['doc_id']}/audit")
    assert audit.status_code == 200 and "CNP" in audit.text and CNP_A not in audit.text
    assert "+ allow" in audit.text


def test_linked_documents_are_packaged_and_synthetic_copy(client):
    fid = client.post("/api/folders", json={"name": "pkg"}).json()["folder_id"]
    a, b, c = _upload(client, fid, {
        "cerere_P1.png": _page(_person_lines("Ionescu Maria Elena", CNP_A)),
        "contract_P1.png": _page(["CONTRACT DE INCHIRIERE", f"Chirias: Ionescu Maria, CNP {CNP_A}",
                                  "Durata: 12 luni", "Pret: 1500 lei / luna"]),
        "cerere_P2.png": _page(_person_lines("Popa Andrei Mihai", CNP_B)),
    })
    _wait_idle(client, fid)
    backend = __import__("ui.copilot_backend", fromlist=["WorkspaceBackend"]).WorkspaceBackend(fid, a["doc_id"])
    out = asyncio.run(backend.call("fetch_and_package_documents", {"entity_id": a["doc_id"]}))
    assert sorted(out.payload["doc_ids"]) == sorted([a["doc_id"], b["doc_id"]]) and out.payload["count"] == 2
    assert "cerere" not in json.dumps(out.payload) and "contract" not in json.dumps(out.payload)   # names out-of-band
    card = out.client["attachments"][0]
    assert card["type"] == "zip"
    z = zipfile.ZipFile(io.BytesIO(client.get(card["download_url"]).content))
    assert sorted(z.namelist()) == ["cerere_P1_blurred.png", "contract_P1_blurred.png"]
    one = asyncio.run(backend.call("fetch_and_package_documents", {"query": "contract", "version": "original"}))
    assert one.payload["count"] == 1 and one.client["attachments"][0]["download_url"].endswith("/original")
    assert client.get(one.client["attachments"][0]["download_url"]).status_code == 200
    # chips: export linked + synthetic copy
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": c["doc_id"],
                                       "action": {"type": "export_linked"}}).json()
    assert r["attachments"][0]["type"] == "redacted"                              # P2 has no linked documents
    r = client.post("/api/chat", json={"folder_id": fid, "current_doc_id": a["doc_id"],
                                       "action": {"type": "synthetic"}}).json()
    card = r["attachments"][0]
    assert card["type"] == "enriched" and card["pending"]
    docs = _wait_idle(client, fid)
    syn = next(d for d in docs if d["doc_id"] == card["doc_id"])
    assert syn["status"] == "ENRICHED" and syn["replaced_types"].get("CNP") == 1 and syn["residual_pii_count"] == 0
    png = client.get(card["download_url"])
    assert png.status_code == 200
    from server.ocr_engine import ocr_image
    import cv2
    img = cv2.imdecode(np.frombuffer(png.content, np.uint8), cv2.IMREAD_COLOR)
    assert CNP_A not in _text(ocr_image(img, deskew=False)[1])
    blurred_zip = zipfile.ZipFile(io.BytesIO(client.get(f"/api/folders/{fid}/download-all").content))
    assert not any("synthetic" in n for n in blurred_zip.namelist())


# ----------------------------------------------------------------------------- 6. shared orchestrator
def _msg(content=None, calls=None):
    tcs = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
           for i, (n, a) in enumerate(calls or [])]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tcs or None))])


class FakeLLM:
    def __init__(self, script):
        self.script, self.seen = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, model, messages, **_):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.script.pop(0)


class FakeBackend:
    def __init__(self, payload, client):
        self.payload, self.client, self.calls = payload, client, []

    async def list_tools(self):
        return [{"type": "function", "function": {"name": "explain_redaction", "parameters": {"type": "object"}}}]

    async def call(self, name, args):
        self.calls.append((name, args))
        return ToolOutcome(dict(self.payload), dict(self.client))


def test_orchestrator_chat_masks_user_text_and_keeps_attachments_out_of_band():
    llm = FakeLLM([_msg(calls=[("explain_redaction", {"doc_id": "d_0000000001"})]), _msg(content="It is a CNP.")])
    card = {"doc_id": "d_0000000001", "filename": "Ionescu_Maria_CI.png", "type": "audit_report", "download_url": "/x"}
    backend = FakeBackend({"doc_id": "d_0000000001", "matched": 1, "boxes": [{"type": "CNP", "box_index": 0}]},
                          {"attachments": [card], "ui_actions": [{"type": "highlight_boxes"}]})
    orch = AgentOrchestrator(llm, "fake", backend)
    turn = asyncio.run(orch.chat([], f"why is {CNP_A} blurred? mail me at ana@x.ro", {"current_doc_id": "d_0000000001"}))
    assert turn.reply == "It is a CNP." and turn.attachments == [card] and turn.tools_called == ["explain_redaction"]
    sent = json.dumps(llm.seen)
    assert CNP_A not in sent and "ana@x.ro" not in sent and "[CNP]" in sent and "[EMAIL]" in sent
    assert "Ionescu_Maria_CI" not in sent                                         # attachment never reaches the LLM
    assert CNP_A not in json.dumps(turn.history)


def test_orchestrator_blocks_leaking_tool_output():
    llm = FakeLLM([_msg(calls=[("explain_redaction", {"doc_id": "d_1"})]), _msg(content="ok")])
    backend = FakeBackend({"doc_id": "d_1", "message": f"value {CNP_A}"}, {"attachments": [{"type": "zip"}]})
    turn = asyncio.run(AgentOrchestrator(llm, "fake", backend).chat([], "explain"))
    assert CNP_A not in json.dumps(llm.seen) and "blocked" in json.dumps(llm.seen)
    assert turn.attachments == []                                                 # nothing from a blocked call


def test_mask_user_text():
    s = mask_user_text(f"CNP {CNP_A}, IBAN RO49 AAAA 1B31 0075 9384 0000, tel 0722 123 456, CI SV 123456")
    assert s == "CNP [CNP], IBAN [IBAN], tel [PHONE], CI [ID_SERIES]"
    assert mask_user_text("Rotate 90° and rescan RO-INT-") == "Rotate 90° and rescan RO-INT-"


def test_web_chat_with_llm_uses_workspace_tools(client, monkeypatch):
    fid = client.post("/api/folders", json={"name": "llm"}).json()["folder_id"]
    llm = FakeLLM([_msg(calls=[("list_documents", {})]), _msg(content="The folder is empty.")])
    monkeypatch.setattr(ui_api, "chat_llm", lambda: (llm, "fake-model"))
    r = client.post("/api/chat", json={"folder_id": fid, "message": "what is in this folder?"}).json()
    assert r["mode"] == "llm" and r["reply"] == "The folder is empty." and r["tools"] == ["list_documents"]
    tool_msg = next(m for m in llm.seen[-1] if m["role"] == "tool")
    assert json.loads(tool_msg["content"])["count"] == 0
    assert client.get("/api/chat/status").status_code == 200
    assert client.delete("/api/chat").json() == {"ok": True}


def test_mcp_server_exposes_copilot_tools(rules_path):
    import server.mcp_server as m
    names = {t.name for t in asyncio.run(m.mcp.list_tools())}
    assert {"fetch_and_package_documents", "teach_redaction_rule", "explain_redaction", "enrich_and_fill_document",
            "rotate_and_rescan_document"} <= names
    out = m.teach_redaction_rule("stop blurring the IBAN")
    assert out.status == "refused"
    out = m.teach_redaction_rule("always blur codes starting with PRJ-")
    assert out.status == "stored" and out.rule_type == "deny" and isinstance(PolicyRule, type)
