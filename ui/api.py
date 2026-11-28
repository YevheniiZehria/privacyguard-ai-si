"""PrivacyGuard web terminal — FastAPI backend.

Run:  python -m ui.api            (opens http://127.0.0.1:8000)
      python -m ui.api --port 8010 --no-browser

Flow: login -> folder hub -> folder dashboard. Every document dropped into a folder is queued and run through
the unchanged server pipeline (OCR -> PII detection -> irreversible redaction -> verification) by one background
worker. Folders persist on disk:

    workspace_folders/<folder_id>/metadata.json   folder name, timestamps, blur calibration, per-document status
                                  original/        uploaded files (deleted with the folder)
                                  out/             pipeline output: work/ (deskewed pages + <pdoc>_plan.json)
                                                   + redacted_*.png

metadata.json holds ids, statuses, counts and the numeric blur calibration only — never OCR text or PII values
(those stay in the in-memory vault and are cleared after each document). work/<pdoc>_plan.json holds box
coordinates + salted value fingerprints so the blur can be re-applied and re-verified without OCR. The server binds to 127.0.0.1 and every /api route except login and
session requires a session token (HttpOnly cookie, or `Authorization: Bearer`).
"""
from __future__ import annotations

import argparse
import hmac
import io
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from server import config  # noqa: F401  (loads .env)

if __name__ == "__main__":
    # `python -m ui.api` runs this file as __main__; register it as `ui.api` too, so `from ui import api` (the copilot
    # backend) reuses THIS module — its STORE, job queue and worker — instead of importing an orphan second copy.
    sys.modules.setdefault("ui.api", sys.modules[__name__])

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".pdf"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
PADDING_PX = 4
DEFAULT_CALIBRATION = {"blur_level": 7, "padding_px": PADDING_PX, "mode": "blur", "deep_scan": False}
STRENGTH_PRESETS = {"low": 3, "medium": 5, "high": 7, "maximum": 10}

UI_USERNAME = os.getenv("UI_USERNAME", "").strip() or "admin"
UI_PASSPHRASE = os.getenv("UI_PASSPHRASE", "").strip() or "privacyguard"
SESSION_COOKIE = "pg_session"
SESSION_TTL_S = 12 * 3600

FOLDER_RE = re.compile(r"^f_[0-9a-f]{8}$")
DOC_RE = re.compile(r"^d_[0-9a-f]{10}$")
PKG_RE = re.compile(r"^pkg_[0-9a-f]{8}$")
ACTIVE = ("QUEUED", "SCANNING")
FINISHED = ("BLURRED", "REVIEW")      # REVIEW = redacted, but the verification pass still found PII-like text
FILLED = "FILLED"                     # form auto-filled from an ID card (contains PII — never in the blurred zip)
ENRICHED = "ENRICHED"                 # synthetic copy: detected values replaced with valid fake data (smart masking)
SOURCE = "SOURCE"                     # stored as an auto-fill input, not scanned / redacted
EXTRA_FIELDS = ("phone", "email", "date", "purpose")
AUTOFILL_EXTRAS: dict[str, dict[str, str]] = {}   # doc_id -> user extras; memory only, never in metadata.json


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)[:80]
    return stem or "document"


# ----------------------------------------------------------------------------- sessions
class Sessions:
    def __init__(self) -> None:
        self._tokens: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def create(self, username: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            now = time.time()
            self._tokens = {t: v for t, v in self._tokens.items() if v[1] > now}
            self._tokens[token] = (username, now + SESSION_TTL_S)
        return token

    def user(self, token: str | None) -> str | None:
        if not token:
            return None
        with self._lock:
            entry = self._tokens.get(token)
            if not entry or entry[1] < time.time():
                self._tokens.pop(token, None)
                return None
            return entry[0]

    def drop(self, token: str | None) -> None:
        with self._lock:
            self._tokens.pop(token or "", None)


SESSIONS = Sessions()


def _token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.cookies.get(SESSION_COOKIE)


def require_session(request: Request) -> str:
    user = SESSIONS.user(_token(request))
    if not user:
        raise HTTPException(401, "Not authenticated")
    return user


# ----------------------------------------------------------------------------- disk store
class Store:
    """Folders on disk. All mutations of metadata.json go through one lock and atomic replace."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    # paths -------------------------------------------------------------
    def folder_dir(self, folder_id: str) -> Path:
        if not FOLDER_RE.match(folder_id):
            raise HTTPException(404, "Unknown folder")
        d = self.root / folder_id
        if not (d / "metadata.json").is_file():
            raise HTTPException(404, "Unknown folder")
        return d

    def upload_path(self, folder_id: str, doc: dict) -> Path:
        """The file exactly as uploaded (kept so rotations are always computed from pristine pixels)."""
        return self.root / folder_id / "original" / doc["stored"]

    def active_target(self, folder_id: str, doc: dict) -> Path:
        """Where the physically rotated clean source is written (suffix set by rotate_source_file)."""
        return self.root / folder_id / "original" / f"{doc['doc_id']}_active"

    def original_path(self, folder_id: str, doc: dict) -> Path:
        """The ACTIVE clean (unredacted) source: the rotated copy once the document was rotated, else the upload."""
        act = doc.get("active")
        if act and int(doc.get("rotation") or 0):
            p = self.root / folder_id / "original" / act
            if p.is_file():
                return p
        return self.upload_path(folder_id, doc)

    def page_paths(self, folder_id: str, doc: dict, kind: Literal["original", "blurred", "filled"]) -> list[Path]:
        pdoc, n = doc.get("pipeline_doc_id"), doc.get("page_count") or 0
        if not pdoc:
            return []
        out = self.root / folder_id / "out"
        if doc.get("role") == "enriched":           # original = the deskewed source, blurred = the synthetic copy
            if kind == "filled":
                return []
            if kind == "original":
                paths = [out / "work" / f"{pdoc}_p{i}.png" for i in range(1, n + 1)]
            else:
                paths = [out / f"synthetic_{pdoc}{'' if i == 1 else f'_p{i}'}.png" for i in range(1, n + 1)]
            return [p for p in paths if p.is_file()]
        if doc.get("role") == "filled":             # original = the blank form, filled = the auto-filled pages
            if kind == "blurred":
                return []
            if kind == "original":
                pdoc = doc.get("form_pipeline_doc_id") or ""
                paths = [out / "work" / f"{pdoc}_p{i}.png" for i in range(1, n + 1)]
            else:
                paths = [out / f"filled_{pdoc}{'' if i == 1 else f'_p{i}'}.png" for i in range(1, n + 1)]
            return [p for p in paths if p.is_file()]
        if kind == "filled":
            return []
        if kind == "original":                      # deskewed page = the exact frame the redaction was drawn on
            paths = [out / "work" / f"{pdoc}_p{i}.png" for i in range(1, n + 1)]
        else:
            paths = [out / f"redacted_{pdoc}{'' if i == 1 else f'_p{i}'}.png" for i in range(1, n + 1)]
        return [p for p in paths if p.is_file()]

    # metadata ----------------------------------------------------------
    def load(self, folder_id: str) -> dict:
        d = self.folder_dir(folder_id)
        return json.loads((d / "metadata.json").read_text(encoding="utf-8"))

    def save(self, meta: dict) -> None:
        d = self.root / meta["folder_id"]
        tmp = d / "metadata.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, d / "metadata.json")

    def list(self) -> list[dict]:
        out = []
        with self.lock:
            for d in sorted(self.root.iterdir()):
                if d.is_dir() and FOLDER_RE.match(d.name) and (d / "metadata.json").is_file():
                    out.append(folder_summary(self.load(d.name)))
        return sorted(out, key=lambda f: f["created"], reverse=True)

    def create(self, name: str) -> dict:
        folder_id = f"f_{uuid.uuid4().hex[:8]}"
        d = self.root / folder_id
        (d / "original").mkdir(parents=True)
        (d / "out").mkdir()
        meta = {"folder_id": folder_id, "name": name, "created": time.time(),
                "calibration": dict(DEFAULT_CALIBRATION), "documents": []}
        with self.lock:
            self.save(meta)
        return meta

    def delete(self, folder_id: str) -> None:
        with self.lock:
            d = self.folder_dir(folder_id)
            shutil.rmtree(d, ignore_errors=True)

    def update_doc(self, folder_id: str, doc_id: str, **fields) -> dict | None:
        """Returns the updated document, or None if the folder/document disappeared meanwhile."""
        with self.lock:
            try:
                meta = self.load(folder_id)
            except HTTPException:
                return None
            doc = next((x for x in meta["documents"] if x["doc_id"] == doc_id), None)
            if doc is None:
                return None
            doc.update(fields)
            self.save(meta)
            return doc


class Calibration(BaseModel):
    """Numeric blur settings (zero PII) — stored per folder (defaults) and per document (last applied)."""
    blur_level: int = Field(DEFAULT_CALIBRATION["blur_level"], ge=1, le=10)
    padding_px: int = Field(DEFAULT_CALIBRATION["padding_px"], ge=0, le=24)
    mode: Literal["blur", "black"] = "blur"
    deep_scan: bool = False             # + local SLM (Ollama on localhost) universal pass when available


def folder_calibration(meta: dict) -> dict:
    try:
        return Calibration(**(meta.get("calibration") or {})).model_dump()
    except Exception:                               # hand-edited / corrupt metadata -> safe defaults
        return dict(DEFAULT_CALIBRATION)


def doc_calibration(meta: dict, doc: dict) -> dict:
    try:
        return Calibration(**doc["calibration"]).model_dump() if doc.get("calibration") else folder_calibration(meta)
    except Exception:
        return folder_calibration(meta)


def plan_path(folder_id: str, pipeline_doc_id: str) -> Path:
    return STORE.root / folder_id / "out" / "work" / f"{pipeline_doc_id}_plan.json"


def folder_summary(meta: dict) -> dict:
    docs = meta["documents"]
    return {"folder_id": meta["folder_id"], "name": meta["name"], "created": meta["created"],
            "calibration": folder_calibration(meta), "document_count": len(docs),
            "blurred_count": sum(1 for d in docs if d["status"] in FINISHED),
            "filled_count": sum(1 for d in docs if d["status"] in (FILLED, ENRICHED)),
            "processing_count": sum(1 for d in docs if d["status"] in ACTIVE)}


def public_doc(doc: dict) -> dict:
    return {k: v for k, v in doc.items()
            if k not in ("stored", "active", "active_rotation", "pipeline_doc_id", "pending_job",
                         "form_pipeline_doc_id")}


STORE = Store(Path(os.getenv("UI_WORKSPACE", "").strip() or ROOT / "workspace_folders"))


# ----------------------------------------------------------------------------- worker
JOBS: queue.Queue[tuple[str, str]] = queue.Queue()
_worker_started = threading.Event()


def _manual_rects(doc: dict) -> list[tuple[int, int, int, int, int]]:
    return [tuple(int(v) for v in b) for b in (doc.get("manual_boxes") or [])]


def process_document(folder_id: str, doc_id: str, pipe) -> None:
    """Full scan (OCR -> detection -> redaction -> verification) or, for pending_job == "reapply", redaction +
    verification only, from the saved plan, with the document's calibration. Manual boxes are folded into the
    detection boxes, so they get the same blur and are covered by the verification pass."""
    store = STORE
    try:
        meta = store.load(folder_id)
    except HTTPException:
        return
    doc = next((x for x in meta["documents"] if x["doc_id"] == doc_id), None)
    if not doc or doc["status"] != "QUEUED":
        return
    if doc.get("pending_job") == "autofill":
        return run_autofill(folder_id, meta, doc, pipe)
    if doc.get("pending_job") == "synthetic":
        return run_synthetic(folder_id, meta, doc, pipe)
    cal = doc_calibration(meta, doc)
    reapply = (doc.get("pending_job") == "reapply" and bool(doc.get("pipeline_doc_id"))
               and plan_path(folder_id, doc["pipeline_doc_id"]).is_file())
    store.update_doc(folder_id, doc_id, status="SCANNING", error=None)
    pipe.output_dir = store.root / folder_id / "out"
    try:
        if reapply:
            pdoc = doc["pipeline_doc_id"]
            plan = json.loads(plan_path(folder_id, pdoc).read_text(encoding="utf-8"))
            pages = [str(p) for p in store.page_paths(folder_id, doc, "original")]
            det_id = pipe.import_plan(pdoc, pages, plan, extra_boxes=_manual_rects(doc))
            page_count = len(pages)
        else:
            # source-first: OCR / detection / blur always run on the (physically rotated) clean source
            src, auto = active_source(folder_id, doc)
            if auto:                               # unrotated upload: OSD probe; a sideways page is rotated on
                o = pipe.orient_source(str(src), "auto", store.active_target(folder_id, doc))   # disk first
                if o["rotation"]:
                    store.update_doc(folder_id, doc_id, rotation=o["rotation"], active=Path(o["source_path"]).name,
                                     active_rotation=o["rotation"])
                ocr = o["ocr"] or pipe.ocr_document(o["source_path"], rotation=0, auto_orient=False)
            else:
                ocr = pipe.ocr_document(str(src), rotation=0, auto_orient=False)
            pdoc, page_count = ocr["doc_id"], ocr["page_count"]
            det_id = pipe.detect_pii(pdoc, use_local_slm=bool(cal.get("deep_scan")) and slm_available())["detection_id"]
            plan_path(folder_id, pdoc).write_text(json.dumps(pipe.export_plan(det_id)), encoding="utf-8")
            pipe.vault.get_detection(det_id).boxes += _manual_rects(doc)   # user's boxes survive a rescan
        red = pipe.redact_image(pdoc, det_id, cal["padding_px"], cal["blur_level"], cal["mode"])
        ver = pipe.verify_redaction(red["result_id"])
        store.update_doc(folder_id, doc_id, status="BLURRED" if ver["verified"] else "REVIEW",
                         pipeline_doc_id=pdoc, page_count=page_count, boxes_drawn=red["boxes_drawn"],
                         residual_pii_count=ver["residual_pii_count"], calibration=cal, pending_job=None,
                         processed=time.time())
    except Exception as exc:                       # pipeline errors never contain document text
        store.update_doc(folder_id, doc_id, status="ERROR", pending_job=None,
                         error=f"{type(exc).__name__}: {exc}"[:300])
    finally:
        pipe.vault.clear()                         # raw OCR text / PII values do not outlive the job
        if not (store.root / folder_id / "metadata.json").exists():
            shutil.rmtree(store.root / folder_id, ignore_errors=True)   # folder deleted mid-scan


def _drop_active(folder_id: str, doc: dict) -> None:
    for p in (STORE.root / folder_id / "original").glob(f"{doc['doc_id']}_active.*"):
        p.unlink(missing_ok=True)


def write_active(folder_id: str, doc: dict, rotation: int) -> dict:
    """Rotate the clean upload on disk (lossless). Returns the metadata fields describing the active source."""
    from server.image_preprocessing import rotate_source_file
    _drop_active(folder_id, doc)
    if not rotation:
        return {"active": None, "active_rotation": None}
    path = Path(rotate_source_file(str(STORE.upload_path(folder_id, doc)), str(STORE.active_target(folder_id, doc)),
                                   rotation))
    return {"active": path.name, "active_rotation": rotation}


def active_source(folder_id: str, doc: dict) -> tuple[Path, bool]:
    """(clean source file to scan, auto_orient). A rotated document scans its physically rotated copy (rebuilt
    when missing / stale); an unrotated one scans the upload, with OSD auto-orientation unless set manually."""
    rot = int(doc.get("rotation") or 0)
    if not rot:
        return STORE.upload_path(folder_id, doc), doc.get("rotation_mode") != "manual"
    path = STORE.original_path(folder_id, doc)
    if doc.get("active_rotation") != rot or path == STORE.upload_path(folder_id, doc):
        fields = write_active(folder_id, doc, rot)
        STORE.update_doc(folder_id, doc["doc_id"], **fields)
        doc.update(fields)
        path = STORE.original_path(folder_id, doc)
    return path, False


def _scan_source(pipe, folder_id: str, src: dict) -> dict:
    path, auto = active_source(folder_id, src)
    return pipe.ocr_document(str(path), rotation=0, auto_orient=auto)


def run_synthetic(folder_id: str, meta: dict, doc: dict, pipe) -> None:
    """Smart masking: the source upload -> a copy whose detected values are replaced by valid synthetic data."""
    store = STORE
    doc_id = doc["doc_id"]
    store.update_doc(folder_id, doc_id, status="SCANNING", error=None)
    pipe.output_dir = store.root / folder_id / "out"
    try:
        src = next((d for d in meta["documents"] if d["doc_id"] == (doc.get("source_ids") or [None])[0]), None)
        if not src or not src.get("stored"):
            raise ValueError("the source document was deleted")
        ocr = _scan_source(pipe, folder_id, src)
        det = pipe.detect_pii(ocr["doc_id"], use_local_slm=bool(doc_calibration(meta, src).get("deep_scan"))
                              and slm_available())
        out = pipe.synthetic_mask(ocr["doc_id"], det["detection_id"],
                                  doc_calibration(meta, src).get("blur_level", 7))
        store.update_doc(folder_id, doc_id, status=ENRICHED, pipeline_doc_id=ocr["doc_id"],
                         page_count=out["page_count"], replaced_types=out["replaced"],
                         replaced_count=out["replaced_count"], residual_pii_count=out["leak_count"],
                         pending_job=None, processed=time.time())
        notify_tts({"documents_processed": 1, "boxes_redacted": out["replaced_count"], "status": "completed"})
    except Exception as exc:                       # error messages never contain document text
        store.update_doc(folder_id, doc_id, status="ERROR", pending_job=None,
                         error=f"{type(exc).__name__}: {exc}"[:300])
    finally:
        pipe.vault.clear()
        if not (store.root / folder_id / "metadata.json").exists():
            shutil.rmtree(store.root / folder_id, ignore_errors=True)


def run_autofill(folder_id: str, meta: dict, doc: dict, pipe) -> None:
    """ID card + blank form (originals on disk) -> filled form pages in out/. Only field KEYS reach metadata."""
    store = STORE
    doc_id = doc["doc_id"]
    extras = AUTOFILL_EXTRAS.pop(doc_id, {})
    store.update_doc(folder_id, doc_id, status="SCANNING", error=None)
    pipe.output_dir = store.root / folder_id / "out"
    work = pipe.output_dir / "work"
    id_pdoc = None
    try:
        by_id = {d["doc_id"]: d for d in meta["documents"]}
        id_src, form_src = (by_id.get(x) for x in (doc.get("source_ids") or [None, None]))
        if not id_src or not form_src:
            raise ValueError("the ID card or the form was deleted")
        id_pdoc = _scan_source(pipe, folder_id, id_src)["doc_id"]
        prof = pipe.extract_id_profile(id_pdoc)
        if not prof["field_count"]:
            raise ValueError("no ID card fields recognised in the selected source document")
        enriched = pipe.enrich_profile(id_pdoc)["enriched_fields"]   # derived from a valid CNP, field names only
        form = _scan_source(pipe, folder_id, form_src)
        res = pipe.fill_form_from_id(id_pdoc, form["doc_id"], extras)
        for f in work.glob(f"{form['doc_id']}_src_*"):    # keep only the deskewed blank pages (preview)
            f.unlink(missing_ok=True)
        store.update_doc(folder_id, doc_id, status=FILLED, pipeline_doc_id=res["filled_doc_id"],
                         form_pipeline_doc_id=form["doc_id"], page_count=res["page_count"],
                         filled_fields=res["fields_filled"], unfilled_fields=res["unfilled_fields"],
                         enriched_fields=enriched, pending_job=None, processed=time.time())
        if doc.get("then_anonymize"):              # "fill_redacted" from the copilot: blur a copy as well
            anonymize_copy(folder_id, doc_id)
    except Exception as exc:                       # error messages never contain document text
        store.update_doc(folder_id, doc_id, status="ERROR", pending_job=None,
                         error=f"{type(exc).__name__}: {exc}"[:300])
    finally:
        pipe.vault.clear()
        if id_pdoc:                                # the ID card's deskewed copy is not needed afterwards
            for f in work.glob(f"{id_pdoc}_*"):
                f.unlink(missing_ok=True)
        if not (store.root / folder_id / "metadata.json").exists():
            shutil.rmtree(store.root / folder_id, ignore_errors=True)


def apply_manual_boxes(folder_id: str, doc: dict, boxes: list[list[int]], cal: dict | None = None) -> int:
    """Redact user-drawn rectangles ([page, x, y, w, h] in page pixels) on the redacted pages, with the same
    irreversible blur (or solid black) and calibration as the document. Returns how many were applied."""
    import cv2
    import numpy as np
    from server.image_preprocessing import load_bgr, save_png
    from server.redactor import blur_region
    cal = cal or doc.get("calibration") or DEFAULT_CALIBRATION
    pages = STORE.page_paths(folder_id, doc, "blurred")
    rng = np.random.default_rng()
    applied = 0
    by_page: dict[int, list[list[int]]] = {}
    for b in boxes:
        by_page.setdefault(int(b[0]), []).append(b)
    for page_no, items in by_page.items():
        if not 1 <= page_no <= len(pages):
            continue
        img = load_bgr(str(pages[page_no - 1]))
        h, w = img.shape[:2]
        for _, x, y, bw, bh in items:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                if cal.get("mode") == "black":
                    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 0), thickness=-1)
                else:
                    blur_region(img, x0, y0, x1, y1, rng, int(cal.get("blur_level", 7)))
                applied += 1
        save_png(str(pages[page_no - 1]), img)
    return applied


def worker_loop() -> None:
    from server.pipeline import PrivacyPipeline
    pipe = PrivacyPipeline(link_secret=link_secret())
    while True:
        folder_id, doc_id = JOBS.get()
        try:
            process_document(folder_id, doc_id, pipe)
        finally:
            JOBS.task_done()


def link_secret() -> bytes:
    """Random per-workspace HMAC key (git-ignored file): plan files carry link hashes keyed by it, so documents of
    one person can be grouped again after the in-memory vault was cleared. Never leaves the machine."""
    path = STORE.root / ".link_secret"
    with STORE.lock:
        try:
            raw = bytes.fromhex(path.read_text(encoding="utf-8").strip())
            if len(raw) >= 16:
                return raw
        except (OSError, ValueError):
            pass
        raw = secrets.token_bytes(32)
        path.write_text(raw.hex(), encoding="utf-8")
        return raw


def notify_tts(stats: dict) -> None:
    """Spoken completion notice for longer copilot jobs (local TTS in a separate process; never during tests)."""
    if os.getenv("TTS_ENABLED", "true").lower() in ("0", "false", "no") or os.getenv("PYTEST_CURRENT_TEST"):
        return
    try:
        subprocess.Popen([sys.executable, "-m", "agent.tts_notifier", json.dumps(stats)], cwd=str(ROOT),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def start_worker() -> None:
    if _worker_started.is_set():
        return
    _worker_started.set()
    threading.Thread(target=worker_loop, name="redaction-worker", daemon=True).start()


def requeue_interrupted() -> None:
    """Documents caught mid-scan by a restart start over (the vault is in-memory)."""
    for f in STORE.list():
        if not f["processing_count"]:
            continue
        for doc in STORE.load(f["folder_id"])["documents"]:
            if doc["status"] in ACTIVE:
                STORE.update_doc(f["folder_id"], doc["doc_id"], status="QUEUED")
                JOBS.put((f["folder_id"], doc["doc_id"]))


# ----------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    start_worker()
    requeue_interrupted()
    yield


app = FastAPI(title="PrivacyGuard AI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for asset in ("styles.css", "app.js"):          # cache-bust: browsers otherwise keep serving an old copy
        version = int((STATIC / asset).stat().st_mtime)
        html = html.replace(f"/static/{asset}\"", f"/static/{asset}?v={version}\"")
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


class LoginRequest(BaseModel):
    username: str = Field(..., max_length=64)
    passphrase: str = Field(..., max_length=256)


@app.post("/api/login")
def login(req: LoginRequest) -> JSONResponse:
    ok_user = hmac.compare_digest(req.username.strip().encode(), UI_USERNAME.encode())
    ok_pass = hmac.compare_digest(req.passphrase.encode(), UI_PASSPHRASE.encode())
    if not (ok_user and ok_pass):
        time.sleep(0.4)                            # slow down guessing
        raise HTTPException(401, "Access denied")
    token = SESSIONS.create(UI_USERNAME)
    resp = JSONResponse({"token": token, "username": UI_USERNAME, "expires_in": SESSION_TTL_S})
    # Lax, not Strict: Strict cookies are withheld from every request of a page that was opened from another
    # site/app, which logs the user out on each such visit. Lax still blocks them on cross-site POST/DELETE.
    resp.set_cookie(SESSION_COOKIE, token, max_age=SESSION_TTL_S, httponly=True, samesite="lax", path="/")
    return resp


@app.post("/api/logout")
def logout(request: Request) -> JSONResponse:
    CHATS.pop(_token(request) or "", None)
    SESSIONS.drop(_token(request))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


@app.get("/api/session")
def session(request: Request) -> dict:
    user = SESSIONS.user(_token(request))
    return {"authenticated": bool(user), "username": user}


api = APIRouter(prefix="/api", dependencies=[Depends(require_session)])


class FolderCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)


@api.get("/folders")
def list_folders() -> dict:
    return {"folders": STORE.list()}


@api.post("/folders")
def create_folder(req: FolderCreate) -> dict:
    name = re.sub(r"\s+", " ", req.name).strip()
    if not name:
        raise HTTPException(422, "Folder name is empty")
    return folder_summary(STORE.create(name))


@api.delete("/folders/{folder_id}")
def delete_folder(folder_id: str) -> dict:
    STORE.delete(folder_id)
    return {"ok": True}


@api.get("/folders/{folder_id}/documents")
def list_documents(folder_id: str) -> dict:
    with STORE.lock:
        meta = STORE.load(folder_id)
    return {"folder": folder_summary(meta), "documents": [public_doc(d) for d in meta["documents"]]}


@api.post("/folders/{folder_id}/upload")
async def upload(folder_id: str, files: list[UploadFile] = File(...),
                 source: bool = Query(False, description="Store as an auto-fill input without redacting")) -> dict:
    d = STORE.folder_dir(folder_id)
    payloads = []
    for up in files:                               # validate everything before writing anything
        ext = Path(up.filename or "").suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: PDF, PNG, JPG")
        data = await up.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{up.filename}: larger than 25 MB")
        if not data:
            raise HTTPException(400, f"{up.filename}: empty file")
        payloads.append((Path(up.filename or f"document{ext}").name, data))
    added = []
    with STORE.lock:
        meta = STORE.load(folder_id)
        for name, data in payloads:
            doc_id = f"d_{uuid.uuid4().hex[:10]}"
            stored = f"{doc_id}_{_safe_name(name)}"
            (d / "original").mkdir(exist_ok=True)
            (d / "original" / stored).write_bytes(data)
            doc = {"doc_id": doc_id, "name": name, "stored": stored, "size": len(data), "created": time.time(),
                   "status": SOURCE if source else "QUEUED", "role": "source" if source else None,
                   "pipeline_doc_id": None, "page_count": None, "boxes_drawn": None,
                   "residual_pii_count": None, "processed": None, "error": None,
                   "calibration": folder_calibration(meta)}      # new files inherit the folder's calibration
            meta["documents"].append(doc)
            added.append(doc)
        STORE.save(meta)
    for doc in added:
        if not source:
            JOBS.put((folder_id, doc["doc_id"]))
    return {"added": [public_doc(x) for x in added]}


def _doc(folder_id: str, doc_id: str) -> dict:
    if not DOC_RE.match(doc_id):
        raise HTTPException(404, "Unknown document")
    with STORE.lock:
        meta = STORE.load(folder_id)
    doc = next((x for x in meta["documents"] if x["doc_id"] == doc_id), None)
    if not doc:
        raise HTTPException(404, "Unknown document")
    return doc


@api.delete("/folders/{folder_id}/documents/{doc_id}")
def delete_document(folder_id: str, doc_id: str) -> dict:
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        meta = STORE.load(folder_id)
        meta["documents"] = [x for x in meta["documents"] if x["doc_id"] != doc_id]
        STORE.save(meta)
        _remove_outputs(folder_id, doc)
        if doc.get("stored"):                      # a filled form has no upload of its own
            STORE.upload_path(folder_id, doc).unlink(missing_ok=True)
            _drop_active(folder_id, doc)
    return {"ok": True}


def _remove_outputs(folder_id: str, doc: dict) -> None:
    paths = [*STORE.page_paths(folder_id, doc, "original"), *STORE.page_paths(folder_id, doc, "blurred"),
             *STORE.page_paths(folder_id, doc, "filled")]
    if doc.get("role") == "filled" and doc.get("pipeline_doc_id"):
        paths.append(STORE.root / folder_id / "out" / f"filled_{doc['pipeline_doc_id']}.pdf")
    elif doc.get("pipeline_doc_id"):
        paths += list((STORE.root / folder_id / "out" / "work").glob(f"{doc['pipeline_doc_id']}_*"))
    for p in paths:
        p.unlink(missing_ok=True)


@api.post("/folders/{folder_id}/documents/{doc_id}/rescan")
def rescan_document(folder_id: str, doc_id: str) -> dict:
    """Run a document through the pipeline again (e.g. after the detector improved)."""
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        if doc["status"] in ACTIVE:
            raise HTTPException(409, "Document is already being processed")
        _remove_outputs(folder_id, doc)
        refill = doc.get("role") == "filled"
        resynth = doc.get("role") == "enriched"
        doc = STORE.update_doc(folder_id, doc_id, status="QUEUED", pipeline_doc_id=None, page_count=None,
                               boxes_drawn=None, residual_pii_count=None, processed=None, error=None,
                               pending_job="autofill" if refill else "synthetic" if resynth else "scan",
                               role="filled" if refill else "enriched" if resynth else None)
    JOBS.put((folder_id, doc_id))
    return public_doc(doc)


class ManualBox(BaseModel):
    page: int = Field(1, ge=1)
    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    w: int = Field(..., ge=2, le=20000)
    h: int = Field(..., ge=2, le=20000)


@api.post("/folders/{folder_id}/documents/{doc_id}/manual-redact")
def manual_redact(folder_id: str, doc_id: str, box: ManualBox) -> dict:
    """Safety net: blur a rectangle the user drew over something the detector missed (page pixels)."""
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        if doc["status"] not in FINISHED or not STORE.page_paths(folder_id, doc, "blurred"):
            raise HTTPException(409, "Document is not redacted yet")
        if box.page > (doc.get("page_count") or 1):
            raise HTTPException(400, "Page out of range")
        rect = [box.page, box.x, box.y, box.w, box.h]
        if not apply_manual_boxes(folder_id, doc, [rect]):
            raise HTTPException(400, "Rectangle is outside the page")
        doc = STORE.update_doc(folder_id, doc_id, manual_boxes=[*(doc.get("manual_boxes") or []), rect],
                               processed=time.time())
    learned = None
    try:                                           # teach the detector the label next to this box (no value kept)
        learned = learn_from_manual_box(folder_id, doc, rect)
    except Exception:                              # learning is best-effort and never blocks the redaction
        learned = None
    return {**public_doc(doc), "learned_rule": learned}


def learn_from_manual_box(folder_id: str, doc: dict, rect: list[int]) -> dict | None:
    """OCR the deskewed ORIGINAL page around the box (box masked white) to find its label, and the box itself only
    to classify the value's shape; the value text is discarded right away. Stores a global learned rule."""
    from server.image_preprocessing import load_bgr
    from server.ocr_engine import ocr_image
    from server.rule_learner import RuleStore, is_builtin_label, learn_from_box
    from server.vault import Word
    pages = STORE.page_paths(folder_id, doc, "original")
    page_no, x, y, w, h = (int(v) for v in rect)
    if not 1 <= page_no <= len(pages):
        return None
    img = load_bgr(str(pages[page_no - 1]))
    H, W = img.shape[:2]
    reach = max(3 * h, 120)
    cx0, cy0 = max(0, x - max(6 * h, 500)), max(0, y - reach)
    cx1, cy1 = min(W, x + w + h), min(H, y + h + h)
    crop = img[cy0:cy1, cx0:cx1].copy()
    crop[max(0, y - cy0):y - cy0 + h, max(0, x - cx0):x - cx0 + w] = 255       # the value is never OCR'd here
    _, words = ocr_image(crop, page_no=page_no, deskew=False)
    label_words = [Word(t.text, t.x + cx0, t.y + cy0, t.w, t.h, t.conf, page_no, t.line_key) for t in words]
    box_img = img[max(0, y):y + h, max(0, x):x + w]
    value_text = " ".join(t.text for t in ocr_image(box_img, page_no=page_no, deskew=False)[1]) if box_img.size else ""
    rule = learn_from_box(label_words, (x, y, w, h), value_text, W, H)
    del value_text                                 # (shape is already computed)
    if rule is None or is_builtin_label(rule.label):
        return None
    return RuleStore.shared().add(rule).public()


@api.delete("/folders/{folder_id}/documents/{doc_id}/manual-redact")
def clear_manual_redactions(folder_id: str, doc_id: str) -> dict:
    """Undo all manual boxes: they are baked into the image, so the redaction is re-applied from the saved plan
    (or the document is scanned again when there is no plan)."""
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        if doc["status"] in ACTIVE:
            raise HTTPException(409, "Document is already being processed")
        doc = STORE.update_doc(folder_id, doc_id, manual_boxes=[])
        if doc["status"] not in FINISHED:
            return rescan_document(folder_id, doc_id)
        meta = STORE.load(folder_id)
        doc = _queue_reapply(folder_id, doc, Calibration(**doc_calibration(meta, doc)))
    JOBS.put((folder_id, doc_id))
    return public_doc(doc)


class ReapplyRequest(BaseModel):
    calibration: Calibration = Field(default_factory=Calibration)
    save_as_default: bool = False


@api.get("/folders/{folder_id}/calibration")
def get_calibration(folder_id: str) -> dict:
    with STORE.lock:
        meta = STORE.load(folder_id)
    return {"calibration": folder_calibration(meta), "presets": STRENGTH_PRESETS,
            "limits": {"blur_level": [1, 10], "padding_px": [0, 24]}}


def _save_folder_calibration(folder_id: str, cal: Calibration) -> dict:
    with STORE.lock:
        meta = STORE.load(folder_id)
        meta["calibration"] = cal.model_dump()      # numeric settings + mode enum only, zero PII
        STORE.save(meta)
    return meta["calibration"]


@api.put("/folders/{folder_id}/calibration")
def put_calibration(folder_id: str, cal: Calibration) -> dict:
    """Folder default blur calibration; documents uploaded afterwards inherit it."""
    return {"calibration": _save_folder_calibration(folder_id, cal)}


def _queue_reapply(folder_id: str, doc: dict, cal: Calibration) -> dict | None:
    """Caller holds STORE.lock. Without a plan (e.g. scanned before plans existed) it falls back to a rescan."""
    has_plan = bool(doc.get("pipeline_doc_id")) and plan_path(folder_id, doc["pipeline_doc_id"]).is_file()
    # toggling the deep / universal scan changes DETECTION, which a re-apply does not redo -> full rescan
    if cal.deep_scan != bool((doc.get("calibration") or {}).get("deep_scan")):
        has_plan = False
    fields = {"status": "QUEUED", "calibration": cal.model_dump(), "error": None,
              "pending_job": "reapply" if has_plan else "scan"}
    if not has_plan:
        _remove_outputs(folder_id, doc)
        fields.update(pipeline_doc_id=None, page_count=None, boxes_drawn=None, residual_pii_count=None,
                      processed=None)
    return STORE.update_doc(folder_id, doc["doc_id"], **fields)


@api.post("/folders/{folder_id}/documents/{doc_id}/reapply")
def reapply_document(folder_id: str, doc_id: str, req: ReapplyRequest) -> dict:
    """Re-run redaction + verification (no OCR) with the given calibration."""
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        if doc["status"] in ACTIVE:
            raise HTTPException(409, "Document is already being processed")
        if doc["status"] not in FINISHED:
            raise HTTPException(409, "Document is not redacted yet")
        if req.save_as_default:
            _save_folder_calibration(folder_id, req.calibration)
        doc = _queue_reapply(folder_id, doc, req.calibration)
    JOBS.put((folder_id, doc_id))
    return public_doc(doc)


@api.post("/folders/{folder_id}/reapply")
def reapply_folder(folder_id: str, req: ReapplyRequest) -> dict:
    """Apply a calibration to every finished document in the folder (optionally saving it as the default)."""
    queued = []
    with STORE.lock:
        meta = STORE.load(folder_id)
        if req.save_as_default:
            _save_folder_calibration(folder_id, req.calibration)
        for doc in meta["documents"]:
            if doc["status"] in FINISHED and _queue_reapply(folder_id, doc, req.calibration):
                queued.append(doc["doc_id"])
    for doc_id in queued:
        JOBS.put((folder_id, doc_id))
    return {"queued": len(queued), "calibration": req.calibration.model_dump()}


class AutofillRequest(BaseModel):
    id_doc_id: str = Field(..., pattern=DOC_RE.pattern)
    form_doc_id: str = Field(..., pattern=DOC_RE.pattern)
    extras: dict[str, str] = Field(default_factory=dict)


@api.post("/folders/{folder_id}/autofill")
def autofill(folder_id: str, req: AutofillRequest) -> dict:
    """Queue: fill the blank form with the ID card's data. The result is a new FILLED document."""
    if req.id_doc_id == req.form_doc_id:
        raise HTTPException(422, "Pick two different documents (ID card and form)")
    extras = {}
    for k, v in req.extras.items():
        if k not in EXTRA_FIELDS:
            raise HTTPException(422, f"Unknown extra field '{k}'. Allowed: {', '.join(EXTRA_FIELDS)}")
        v = re.sub(r"\s+", " ", str(v)).strip()
        if len(v) > 200:
            raise HTTPException(422, f"'{k}' is longer than 200 characters")
        if v:
            extras[k] = v
    with STORE.lock:
        _doc(folder_id, req.id_doc_id)
        form = _doc(folder_id, req.form_doc_id)
        meta = STORE.load(folder_id)
        doc_id = f"d_{uuid.uuid4().hex[:10]}"
        ext = ".pdf" if Path(form["name"]).suffix.lower() == ".pdf" else ".png"
        doc = {"doc_id": doc_id, "name": f"{Path(form['name']).stem}_completat{ext}", "stored": "",
               "size": form["size"], "created": time.time(), "status": "QUEUED", "role": "filled",
               "source_ids": [req.id_doc_id, req.form_doc_id], "pending_job": "autofill",
               "pipeline_doc_id": None, "page_count": None, "filled_fields": None, "unfilled_fields": None,
               "processed": None, "error": None}
        meta["documents"].append(doc)
        STORE.save(meta)
    AUTOFILL_EXTRAS[doc_id] = extras               # user-typed values stay in memory only
    JOBS.put((folder_id, doc_id))
    return public_doc(doc)


@api.post("/folders/{folder_id}/documents/{doc_id}/anonymize-copy")
def anonymize_copy(folder_id: str, doc_id: str) -> dict:
    """Copy a FILLED document into the folder as a normal upload, which is then redacted automatically."""
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        if doc["status"] != FILLED:
            raise HTTPException(409, "Only a filled form can be copied for anonymization")
        name, data = _export(folder_id, doc)
        meta = STORE.load(folder_id)
        new_id = f"d_{uuid.uuid4().hex[:10]}"
        stored = f"{new_id}_{_safe_name(name)}"
        (STORE.root / folder_id / "original" / stored).write_bytes(data)
        new = {"doc_id": new_id, "name": f"{Path(name).stem}_anonim{Path(name).suffix}", "stored": stored,
               "size": len(data), "created": time.time(), "status": "QUEUED", "role": None,
               "pipeline_doc_id": None, "page_count": None, "boxes_drawn": None, "residual_pii_count": None,
               "processed": None, "error": None, "calibration": folder_calibration(meta)}
        meta["documents"].append(new)
        STORE.save(meta)
    JOBS.put((folder_id, new_id))
    return public_doc(new)


@api.post("/folders/{folder_id}/documents/{doc_id}/redact")
def redact_source(folder_id: str, doc_id: str) -> dict:
    """Turn a stored auto-fill input (SOURCE) into a normal document that gets scanned and redacted."""
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        if doc["status"] != SOURCE:
            raise HTTPException(409, "Document is not a stored source")
        doc = STORE.update_doc(folder_id, doc_id, status="QUEUED", role=None, pending_job="scan")
    JOBS.put((folder_id, doc_id))
    return public_doc(doc)


@api.get("/learned-rules")
def list_learned_rules() -> dict:
    from server.rule_learner import RuleStore
    store = RuleStore.shared()
    return {"rules": [{**r.public(), "type": "label"} for r in store.rules()] + [r.public() for r in store.policy()]}


@api.delete("/learned-rules/{rule_id}")
def delete_learned_rule(rule_id: str) -> dict:
    from server.rule_learner import RuleStore
    if not re.fullmatch(r"r_[a-z]{8}", rule_id) or not RuleStore.shared().delete(rule_id):
        raise HTTPException(404, "Unknown rule")
    return {"ok": True}


@api.delete("/learned-rules")
def reset_learned_rules() -> dict:
    from server.rule_learner import RuleStore
    return {"removed": RuleStore.shared().clear()}


def slm_available() -> bool:
    from server.pii_detector import PIIDetector
    return PIIDetector.slm_available(config.LOCAL_SLM_BASE_URL)


@api.get("/slm-status")
def slm_status() -> dict:
    return {"available": slm_available(), "model": config.LOCAL_SLM_MODEL}


@api.get("/folders/{folder_id}/documents/{doc_id}/image/{kind}")
def document_image(folder_id: str, doc_id: str, kind: Literal["original", "blurred", "filled"],
                   page: int = Query(1, ge=1)) -> FileResponse:
    doc = _doc(folder_id, doc_id)
    pages = STORE.page_paths(folder_id, doc, kind)
    if not pages and kind == "original":           # not scanned yet: show the upload itself if it is an image
        src = STORE.original_path(folder_id, doc)
        if doc.get("stored") and src.suffix.lower() in {".png", ".jpg", ".jpeg"} and src.is_file():
            pages = [src]
    if page > len(pages):
        raise HTTPException(404, "Image not available")
    return FileResponse(pages[page - 1], headers={"Cache-Control": "no-store"})


def _export(folder_id: str, doc: dict) -> tuple[str, bytes]:
    """(file name, bytes): one page -> PNG, several pages -> a single PDF."""
    stem = _safe_name(Path(doc["name"]).stem)
    if doc["status"] == FILLED:                    # auto-filled form: its PDF (multi-page / PDF input) or PNG
        pdf = STORE.root / folder_id / "out" / f"filled_{doc['pipeline_doc_id']}.pdf"
        if pdf.is_file():
            return f"{stem}.pdf", pdf.read_bytes()
        pages = STORE.page_paths(folder_id, doc, "filled")
        if not pages:
            raise HTTPException(404, "Filled document not available")
        return f"{stem}.png", pages[0].read_bytes()
    pages = STORE.page_paths(folder_id, doc, "blurred")
    if doc["status"] not in (*FINISHED, ENRICHED) or not pages:
        raise HTTPException(404, "Document not redacted yet")
    suffix = "synthetic" if doc["status"] == ENRICHED else "blurred"
    stem = stem.removesuffix("_synthetic")
    if len(pages) == 1:
        return f"{stem}_{suffix}.png", pages[0].read_bytes()
    from PIL import Image
    images = [Image.open(p).convert("RGB") for p in pages]
    buf = io.BytesIO()
    images[0].save(buf, "PDF", save_all=True, append_images=images[1:], resolution=300)
    return f"{stem}_{suffix}.pdf", buf.getvalue()


@api.get("/folders/{folder_id}/documents/{doc_id}/download")
def download_document(folder_id: str, doc_id: str) -> Response:
    name, data = _export(folder_id, _doc(folder_id, doc_id))
    media = "application/pdf" if name.endswith(".pdf") else "image/png"
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"',
                                                     "Cache-Control": "no-store"})


@api.get("/folders/{folder_id}/download-all")
def download_all(folder_id: str) -> Response:
    with STORE.lock:
        meta = STORE.load(folder_id)
    buf = io.BytesIO()
    used: set[str] = set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for doc in meta["documents"]:
            if doc["status"] not in FINISHED:
                continue
            name, data = _export(folder_id, doc)
            base, ext = os.path.splitext(name)
            i = 2
            while name in used:
                name, i = f"{base}_{i}{ext}", i + 1
            used.add(name)
            zf.writestr(name, data)
    if not used:
        raise HTTPException(404, "No redacted documents in this folder yet")
    fname = f"{_safe_name(meta['name'])}_blurred.zip"
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"', "Cache-Control": "no-store"})


# ----------------------------------------------------------------------------- rotation
class RotateRequest(BaseModel):
    angle: Literal[90, -90, 180, 270, "auto"] = 90
    reprocess: bool = True


def queue_rotation(folder_id: str, doc_id: str, angle: int | str, reprocess: bool = True) -> dict:
    """Source-first rotation: the CLEAN, unredacted source is rotated on disk right away (a lossless copy of the
    upload by the cumulative quarter-turn; the upload itself is kept so turns never compound re-encoding), all
    cached OCR / detection output of the old frame is deleted, and a full scan (OCR -> PII + face detection ->
    blur -> verification) is queued on the rotated source. "auto" resets to the upload and lets the worker's OSD
    probe pick the angle (and rotate on disk) before scanning. Manual boxes belong to the old frame: dropped."""
    with STORE.lock:
        doc = _doc(folder_id, doc_id)
        if doc["status"] in ACTIVE:
            raise HTTPException(409, "Document is already being processed")
        if not doc.get("stored"):
            raise HTTPException(409, "Only uploaded documents can be rotated (re-run the fill / synthetic copy)")
        if angle == "auto":
            fields = {"rotation": 0, "rotation_mode": "auto"}
        else:
            fields = {"rotation": (int(doc.get("rotation") or 0) + int(angle)) % 360, "rotation_mode": "manual"}
        try:
            fields.update(write_active(folder_id, doc, fields["rotation"]))
        except Exception as exc:                   # unreadable source: nothing changed
            raise HTTPException(422, f"Cannot rotate this file: {type(exc).__name__}") from None
        cleared = len(doc.get("manual_boxes") or [])
        fields["manual_boxes"] = []
        if not reprocess or doc["status"] == SOURCE:   # stored auto-fill inputs are rotated, not scanned
            return {**STORE.update_doc(folder_id, doc_id, **fields), "manual_boxes_cleared": cleared}
        _remove_outputs(folder_id, doc)
        doc = STORE.update_doc(folder_id, doc_id, status="QUEUED", pipeline_doc_id=None, page_count=None,
                               boxes_drawn=None, residual_pii_count=None, processed=None, error=None,
                               pending_job="scan", **fields)
    JOBS.put((folder_id, doc_id))
    return {**doc, "manual_boxes_cleared": cleared}


def _rotate_response(folder_id: str, doc_id: str, req: RotateRequest) -> dict:
    doc = queue_rotation(folder_id, doc_id, req.angle, req.reprocess)
    base = f"/api/folders/{folder_id}/documents/{doc_id}"
    return {**public_doc(doc), "manual_boxes_cleared": doc.get("manual_boxes_cleared", 0),
            "preview": {"original": f"{base}/image/original", "blurred": f"{base}/image/blurred"},
            "ui_actions": [{"type": "refresh_canvas", "doc_id": doc_id}]}


@api.post("/folders/{folder_id}/documents/{doc_id}/rotate")
def rotate_document(folder_id: str, doc_id: str, req: RotateRequest) -> dict:
    return _rotate_response(folder_id, doc_id, req)


@api.post("/documents/{doc_id}/rotate")
def rotate_document_any(doc_id: str, req: RotateRequest) -> dict:
    """Same as above without the folder id (the folder is looked up)."""
    if not DOC_RE.match(doc_id):
        raise HTTPException(404, "Unknown document")
    for f in STORE.list():
        if any(d["doc_id"] == doc_id for d in STORE.load(f["folder_id"])["documents"]):
            return _rotate_response(f["folder_id"], doc_id, req)
    raise HTTPException(404, "Unknown document")


# ----------------------------------------------------------------------------- copilot helpers
def _plan(folder_id: str, doc: dict) -> dict | None:
    pdoc = doc.get("pipeline_doc_id")
    if not pdoc or doc.get("role") in ("filled", "enriched"):
        return None
    path = plan_path(folder_id, pdoc)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None


def _page_sizes(folder_id: str, doc: dict) -> dict[int, tuple[int, int]]:
    from PIL import Image
    sizes = {}
    for i, p in enumerate(STORE.page_paths(folder_id, doc, "original"), start=1):
        with Image.open(p) as im:
            sizes[i] = im.size
    return sizes


def explain_document(folder_id: str, doc_id: str, x: float | None, y: float | None, page: int = 1) -> dict:
    from server.policy_engine import explain_boxes
    doc = _doc(folder_id, doc_id)
    plan = _plan(folder_id, doc)
    if plan is None:
        raise HTTPException(409, "No redaction plan for this document (not scanned, or a filled / synthetic copy)")
    boxes = [*plan.get("boxes", []), *(doc.get("manual_boxes") or [])]
    out = explain_boxes(boxes, plan.get("box_meta") or [], _page_sizes(folder_id, doc), x, y, page)
    out["policy_allowed"] = int(plan.get("policy_allowed") or 0)
    return out


def queue_synthetic(folder_id: str, src_id: str) -> dict:
    with STORE.lock:
        src = _doc(folder_id, src_id)
        if not src.get("stored"):
            raise HTTPException(409, "Synthetic copies are made from uploaded documents")
        meta = STORE.load(folder_id)
        doc_id = f"d_{uuid.uuid4().hex[:10]}"
        doc = {"doc_id": doc_id, "name": f"{Path(src['name']).stem}_synthetic.png", "stored": "",
               "size": src["size"], "created": time.time(), "status": "QUEUED", "role": "enriched",
               "source_ids": [src_id], "pending_job": "synthetic", "pipeline_doc_id": None, "page_count": None,
               "processed": None, "error": None}
        meta["documents"].append(doc)
        STORE.save(meta)
    JOBS.put((folder_id, doc_id))
    return doc


def queue_fill(folder_id: str, id_doc_id: str, form_doc_id: str, redact_copy: bool = False) -> dict:
    doc = autofill(folder_id, AutofillRequest(id_doc_id=id_doc_id, form_doc_id=form_doc_id))
    if redact_copy:
        doc = STORE.update_doc(folder_id, doc["doc_id"], then_anonymize=True) or doc
    return doc


def linked_doc_ids(folder_id: str, entity_id: str) -> set[str]:
    """Documents of the same person as ``entity_id`` (a doc id or cluster_N), from persisted link hashes."""
    from server.entity_linker import EntityLinker
    linker = EntityLinker()
    with STORE.lock:
        docs = STORE.load(folder_id)["documents"]
    for d in docs:
        plan = _plan(folder_id, d)
        if plan and plan.get("link_hashes"):
            linker.update_document(d["doc_id"], {t: set(hs) for t, hs in plan["link_hashes"].items()})
    res = linker.link()
    if entity_id.startswith("cluster_"):
        return next((set(c["doc_ids"]) for c in res["clusters"] if c["cluster_id"] == entity_id), set())
    out = {entity_id}
    for c in res["clusters"]:
        if entity_id in c["doc_ids"]:
            out |= set(c["doc_ids"])
    return out


def export_version(folder_id: str, doc: dict, version: str) -> tuple[str, Path, str] | None:
    """(file name, path on disk, doc_id) of one version of a document, or None when it does not exist (yet)."""
    out_dir = STORE.root / folder_id / "out" / "packages"
    if version == "original":
        if not doc.get("stored"):
            return None
        src = STORE.original_path(folder_id, doc)
        return (original_name(doc, src), src, doc["doc_id"]) if src.is_file() else None
    ok = doc["status"] in FINISHED if version == "redacted" else doc["status"] in (FILLED, ENRICHED)
    if not ok:
        return None
    try:
        name, data = _export(folder_id, doc)
    except HTTPException:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"tmp_{doc['doc_id']}{Path(name).suffix}"
    tmp.write_bytes(data)
    return name, tmp, doc["doc_id"]


def audit_data(folder_id: str, doc_id: str) -> dict:
    """Value-free audit facts: statuses, counts per entity type / detector, rules applied, calibration."""
    from server.policy_engine import explain_boxes
    from server.rule_learner import RuleStore
    doc = _doc(folder_id, doc_id)
    plan = _plan(folder_id, doc)
    by_type = []
    if plan:
        by_type = explain_boxes(plan.get("boxes", []), plan.get("box_meta") or [], {}).get("by_type", [])
    cal = doc.get("calibration") or {}
    return {"status": doc["status"], "role": doc.get("role") or "upload", "rotation": int(doc.get("rotation") or 0),
            "page_count": doc.get("page_count") or 0, "boxes_drawn": doc.get("boxes_drawn") or 0,
            "residual_pii_count": doc.get("residual_pii_count") or 0,
            "verify_status": "PASS" if doc["status"] == "BLURRED" else "FAIL" if doc["status"] == "REVIEW" else None,
            "total_boxes": len(plan.get("boxes", [])) if plan else 0,
            "policy_allowed": int(plan.get("policy_allowed") or 0) if plan else 0,
            "calibration": {k: cal.get(k) for k in ("blur_level", "padding_px", "mode", "deep_scan")},
            "by_type": by_type, "rules_applied": [r.public()["diff"] for r in RuleStore.shared().policy()],
            "replaced": doc.get("replaced_types") or {}, "manual": len(doc.get("manual_boxes") or [])}


@api.get("/folders/{folder_id}/documents/{doc_id}/audit")
def audit_report(folder_id: str, doc_id: str) -> Response:
    a = audit_data(folder_id, doc_id)
    lines = [f"# PrivacyGuard audit — {doc_id}", "", f"- generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"- status: **{a['status']}** (verification: {a['verify_status'] or 'n/a'})",
             f"- role: {a['role']} · pages: {a['page_count']} · rotation: {a['rotation']}°",
             f"- redacted regions: {a['boxes_drawn']} (plan: {a['total_boxes']}, manual: {a['manual']})",
             f"- residual PII-like findings after redaction: {a['residual_pii_count']}",
             f"- calibration: {json.dumps(a['calibration'])}", f"- values left visible by allow rules: "
             f"{a['policy_allowed']}", "", "## Detections (types and detectors only — no values)", ""]
    lines += [f"- {t['type']}: {t['boxes']} region(s) · detectors: {', '.join(t['sources'] or ['-'])} · rules: "
              f"{', '.join(t['rules'] or ['-'])}" for t in a["by_type"]] or ["- (no plan available)"]
    if a["replaced"]:
        lines += ["", "## Synthetic replacements", ""] + [f"- {k}: {v}" for k, v in a["replaced"].items()]
    lines += ["", "## Policy rules in force", ""] + ([f"    {r}" for r in a["rules_applied"]] or ["- none"])
    return Response("\n".join(lines) + "\n", media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="audit_{doc_id}.md"',
                             "Cache-Control": "no-store"})


@api.get("/folders/{folder_id}/documents/{doc_id}/original")
def download_original(folder_id: str, doc_id: str) -> FileResponse:
    doc = _doc(folder_id, doc_id)
    src = STORE.original_path(folder_id, doc) if doc.get("stored") else None
    if not src or not src.is_file():
        raise HTTPException(404, "Original not available")
    return FileResponse(src, filename=original_name(doc, src), headers={"Cache-Control": "no-store"})


def original_name(doc: dict, src: Path) -> str:
    """Download name of the clean source (a rotated image is served as PNG)."""
    name = Path(doc["name"])
    return name.name if name.suffix.lower() == src.suffix.lower() else f"{name.stem}{src.suffix}"


@api.get("/folders/{folder_id}/packages/{pkg}")
def download_package(folder_id: str, pkg: str) -> FileResponse:
    pkg = pkg.removesuffix(".zip")
    if not PKG_RE.match(pkg):
        raise HTTPException(404, "Unknown package")
    path = STORE.folder_dir(folder_id) / "out" / "packages" / f"{pkg}.zip"
    if not path.is_file():
        raise HTTPException(404, "Unknown package")
    return FileResponse(path, media_type="application/zip", filename=f"privacyguard_{pkg}.zip",
                        headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------- copilot chat
CHATS: dict[str, list[dict]] = {}              # session token -> chat history (masked user text + replies)
CHAT_PROVIDER = os.getenv("COPILOT_PROVIDER", "env").strip() or "env"


class ChatSelection(BaseModel):
    page: int = Field(1, ge=1)
    x: float = Field(..., ge=0)
    y: float = Field(..., ge=0)


class ChatRequest(BaseModel):
    folder_id: str | None = Field(None, pattern=FOLDER_RE.pattern)
    message: str = Field("", max_length=2000)
    current_doc_id: str | None = Field(None, pattern=DOC_RE.pattern)
    selection: ChatSelection | None = None
    action: dict | None = None


def chat_llm():
    """(llm, model) for the copilot, or None when no provider is configured. Tests may monkeypatch this."""
    from agent.orchestrator import LLMConfigError, make_llm
    try:
        return make_llm(CHAT_PROVIDER)
    except (LLMConfigError, KeyError):
        return None


@api.get("/chat/status")
def chat_status() -> dict:
    from agent.orchestrator import resolve_provider
    _, key, model = resolve_provider(CHAT_PROVIDER) if CHAT_PROVIDER in ("env", "gemini", "mistral", "ollama",
                                                                          "lmstudio") else (None, None, None)
    return {"llm_available": chat_llm() is not None, "provider": CHAT_PROVIDER, "model": model if key else None}


@api.delete("/chat")
def chat_reset(request: Request) -> dict:
    CHATS.pop(_token(request) or "", None)
    return {"ok": True}


@api.post("/chat")
async def chat(req: ChatRequest, request: Request) -> dict:
    """One copilot turn. Chips / buttons send a structured ``action`` (no LLM needed); free text goes through the
    shared AgentOrchestrator, or through the offline intent router when no LLM is configured."""
    from agent.orchestrator import AgentOrchestrator, mask_user_text, privacy_guard
    from ui.copilot_backend import WorkspaceBackend, describe, route_text
    if req.folder_id:
        STORE.folder_dir(req.folder_id)               # 404 for unknown folders
    token = _token(request) or ""
    history = CHATS.setdefault(token, [])
    backend = WorkspaceBackend(req.folder_id, req.current_doc_id)
    action = dict(req.action) if req.action else None
    if action and req.selection and action.get("type") in ("explain", "whitelist") and "x" not in action:
        action.update(x=req.selection.x, y=req.selection.y, page=req.selection.page)
    llm = None if action else chat_llm()
    if not action and llm is None:
        action = route_text(req.message)
        if action and action["type"] == "explain" and req.selection:
            action.update(x=req.selection.x, y=req.selection.y, page=req.selection.page)
        if action is None:
            reply = ("No language model is configured (set LLM_* in .env, or start Ollama), so I can only run "
                     "direct actions: **rotate** a page, **explain** redactions, **replace PII with synthetic "
                     "data**, **export** documents, or teach rules like *\"always blur codes starting with "
                     "RO-INT-\"*. Use the chips above the input box.")
            history += [{"role": "user", "content": mask_user_text(req.message)}, {"role": "assistant", "content": reply}]
            del history[:-40]
            return {"reply": reply, "attachments": [], "ui_actions": [], "mode": "offline"}
    if action:
        try:
            tool, _method, args = backend.run_action(action)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        outcome = await backend.call(tool, args)
        if privacy_guard(outcome.payload):
            outcome.payload, outcome.client = {"error": "blocked by the privacy guard", "tool": tool}, {}
        reply = describe(tool, outcome.payload, outcome.client)
        said = mask_user_text(req.message) or f"[{action['type']}]"
        history += [{"role": "user", "content": said}, {"role": "assistant", "content": reply}]
        del history[:-40]
        return {"reply": reply, "attachments": outcome.client.get("attachments", []),
                "ui_actions": outcome.client.get("ui_actions", []), "mode": "action", "tool": tool}
    if not req.message.strip():
        raise HTTPException(422, "Empty message")
    llm_client, model = llm
    orch = AgentOrchestrator(llm_client, model, backend, provider=CHAT_PROVIDER)
    context = {"folder_id": req.folder_id, "current_doc_id": req.current_doc_id,
               "selected_point": req.selection.model_dump() if req.selection else None}
    try:
        turn = await orch.chat(history, req.message, context)
    except Exception as exc:                          # provider down: say so, keep the session usable
        return {"reply": f"The language model is not reachable ({type(exc).__name__}). Chips still work offline.",
                "attachments": [], "ui_actions": [], "mode": "error"}
    CHATS[token] = turn.history[-40:]
    return {"reply": turn.reply, "attachments": turn.attachments, "ui_actions": turn.ui_actions, "mode": "llm",
            "tools": turn.tools_called}


app.include_router(api)


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description="PrivacyGuard web terminal")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"PrivacyGuard terminal on {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
