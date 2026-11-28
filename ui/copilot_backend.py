"""Web Copilot tools over the UI workspace (folders of d_* documents) — the in-process ``ToolBackend`` of the shared
``AgentOrchestrator``.

Every tool returns two things:
  * ``payload`` — what the LLM may see: ids, counts, entity TYPES, statuses, field NAMES (checked again by
    ``privacy_guard`` in the orchestrator);
  * ``client``  — out-of-band data for the browser only: download cards (file names + URLs) and ui_actions.

Heavy work (OCR, detection, synthetic masking, form filling) is queued to the single redaction worker of ui.api,
so a chat request never runs a second pipeline next to it.
"""
from __future__ import annotations

import asyncio
import re
import unicodedata
from pathlib import Path

from agent.orchestrator import ToolOutcome
from server.copilot_service import parse_angle, teach_rule, write_zip

DOC_TYPES = [("id_card", r"\b(?:ci|id|buletin|card|carte|identitate|passport|pasaport|permis)\b|id[_\-]?card"),
             ("invoice", r"factur|invoice|bill|chitan"), ("form", r"form|cerere|formular"),
             ("contract", r"contract"), ("statement", r"extras|statement")]


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)).lower()


def doc_type(doc: dict) -> str:
    if doc.get("role") == "filled":
        return "filled_form"
    if doc.get("role") == "enriched":
        return "synthetic_copy"
    name = _fold(Path(doc.get("name", "")).stem).replace("_", " ").replace("-", " ")
    for t, rx in DOC_TYPES:
        if re.search(rx, name):
            return t
    return "document"


def _fn(name: str, desc: str, props: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required or []}}}


TOOLS = [
    _fn("list_documents", "Documents of the open folder: doc_id, doc_type, role, status, page_count, rotation.", {}),
    _fn("rotate_and_rescan_document", "Rotate a sideways / vertical / upside-down document and run OCR, PII and "
        "face detection and redaction again.",
        {"doc_id": {"type": "string"},
         "angle": {"type": "string", "enum": ["90", "-90", "180", "auto"],
                   "description": "Clockwise degrees, or auto (orientation detection)"}}, ["doc_id"]),
    _fn("explain_redaction", "Why a region (point x, y on a page) or the whole document was redacted.",
        {"doc_id": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"},
         "page": {"type": "integer"}}, ["doc_id"]),
    _fn("teach_redaction_rule", "Store a redaction policy rule from the user's natural-language instruction and "
        "re-run the document.", {"instruction": {"type": "string"}, "doc_id": {"type": "string"}},
        ["instruction"]),
    _fn("enrich_and_fill_document", "synthetic: replace PII with valid synthetic data; fill: fill the target form "
        "from the ID card; fill_redacted: fill, then blur a copy.",
        {"source_doc_id": {"type": "string"}, "target_doc_id": {"type": "string"},
         "mode": {"type": "string", "enum": ["synthetic", "fill", "fill_redacted"]}}, ["source_doc_id", "mode"]),
    _fn("fetch_and_package_documents", "Find documents (by name / type words, 'all', or everything linked to the "
        "same person as entity_id) and give the user download cards (one file or a .zip).",
        {"query": {"type": "string"}, "entity_id": {"type": "string"},
         "version": {"type": "string", "enum": ["redacted", "original", "enriched"]}}),
    _fn("get_audit_report", "Value-free audit report for a document (detections per type, rules, verification).",
        {"doc_id": {"type": "string"}}, ["doc_id"]),
]


class WorkspaceBackend:
    def __init__(self, folder_id: str | None, current_doc_id: str | None = None) -> None:
        self.folder_id = folder_id
        self.current_doc_id = current_doc_id

    # ------------------------------------------------------------------ ToolBackend
    async def list_tools(self) -> list[dict]:
        return TOOLS

    async def call(self, name: str, args: dict) -> ToolOutcome:
        fn = {"list_documents": self.list_documents, "rotate_and_rescan_document": self.rotate,
              "explain_redaction": self.explain, "teach_redaction_rule": self.teach,
              "enrich_and_fill_document": self.enrich, "fetch_and_package_documents": self.fetch,
              "get_audit_report": self.audit}.get(name)
        if fn is None:
            return ToolOutcome({"error": f"Unknown tool '{name}'", "tool": name})
        try:
            return await asyncio.to_thread(fn, **{k: v for k, v in args.items() if v is not None})
        except TypeError as exc:
            return ToolOutcome({"error": f"Bad arguments: {exc}"[:200], "tool": name})
        except Exception as exc:                  # HTTPException / ValueError: value-free messages
            detail = getattr(exc, "detail", None) or (exc.args[0] if exc.args else type(exc).__name__)
            return ToolOutcome({"error": str(detail)[:200], "tool": name})

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _api():
        from ui import api
        return api

    def _folder(self) -> str:
        if not self.folder_id:
            raise ValueError("open a folder first")
        return self.folder_id

    def _doc_id(self, doc_id: str | None) -> str:
        d = doc_id or self.current_doc_id
        if not d:
            raise ValueError("no document selected: open a document or name its doc_id")
        return d

    def _docs(self) -> list[dict]:
        api = self._api()
        with api.STORE.lock:
            return api.STORE.load(self._folder())["documents"]

    def _url(self, doc_id: str, what: str = "download") -> str:
        return f"/api/folders/{self._folder()}/documents/{doc_id}/{what}"

    # ------------------------------------------------------------------ tools
    def list_documents(self) -> ToolOutcome:
        docs = [{"doc_id": d["doc_id"], "doc_type": doc_type(d), "role": d.get("role") or "upload",
                 "status": d["status"], "page_count": d.get("page_count") or 0,
                 "rotation": int(d.get("rotation") or 0)} for d in self._docs()]
        return ToolOutcome({"folder_id": self._folder(), "count": len(docs), "documents": docs})

    def rotate(self, doc_id: str | None = None, angle="auto") -> ToolOutcome:
        api = self._api()
        d = self._doc_id(doc_id)
        doc = api.queue_rotation(self._folder(), d, parse_angle(angle))
        return ToolOutcome({"doc_id": d, "angle": str(angle), "rotation": int(doc.get("rotation") or 0),
                            "status": doc["status"], "queued": doc["status"] == "QUEUED"},
                           {"ui_actions": [{"type": "refresh_canvas", "doc_id": d}]})

    def explain(self, doc_id: str | None = None, x: float | None = None, y: float | None = None,
                page: int = 1) -> ToolOutcome:
        api = self._api()
        d = self._doc_id(doc_id)
        out = api.explain_document(self._folder(), d, x, y, int(page or 1))
        client: dict = {"ui_actions": []}
        if out.get("boxes"):
            client["ui_actions"].append({"type": "highlight_boxes", "doc_id": d,
                                         "boxes": [[b["page"], *b["box"]] for b in out["boxes"]]})
            wl = next((b for b in out["boxes"] if b.get("whitelistable") and b.get("suggested_rule")), None)
            if wl:
                client["ui_actions"].append({"type": "offer_whitelist", "doc_id": d, "rule": wl["suggested_rule"],
                                             "label": f"keep {wl['type'].lower()} visible"})
        return ToolOutcome({"doc_id": d, **out}, client)

    def teach(self, instruction: str = "", doc_id: str | None = None, rule: dict | None = None) -> ToolOutcome:
        api = self._api()
        out = teach_rule(instruction, rule)
        rescanned = []
        d = doc_id or self.current_doc_id
        if out["status"] == "stored" and d and self.folder_id:
            try:
                api.rescan_document(self.folder_id, d)
                rescanned.append(d)
            except Exception:                     # document busy / gone: the rule is stored anyway
                pass
        actions = [{"type": "update_rules_panel"}]
        if rescanned:
            actions.append({"type": "refresh_canvas", "doc_id": rescanned[0]})
        return ToolOutcome({**out, "rescanned": rescanned}, {"ui_actions": actions})

    def enrich(self, source_doc_id: str | None = None, mode: str = "synthetic",
               target_doc_id: str | None = None) -> ToolOutcome:
        api = self._api()
        src = self._doc_id(source_doc_id)
        if mode == "synthetic":
            doc = api.queue_synthetic(self._folder(), src)
            att = {"doc_id": doc["doc_id"], "filename": doc["name"], "type": "enriched",
                   "download_url": self._url(doc["doc_id"]), "pending": True}
            return ToolOutcome({"enriched_doc_id": doc["doc_id"], "source_doc_id": src, "mode": mode,
                                "queued": True, "status": doc["status"]},
                               {"attachments": [att], "ui_actions": [{"type": "refresh_canvas", "doc_id": src}]})
        if mode not in ("fill", "fill_redacted"):
            raise ValueError("mode must be synthetic, fill or fill_redacted")
        if not target_doc_id:
            others = [x for x in self._docs() if x["doc_id"] != src and doc_type(x) == "form"]
            if len(others) != 1:
                raise ValueError("name the blank form (target_doc_id)")
            target_doc_id = others[0]["doc_id"]
        doc = api.queue_fill(self._folder(), src, target_doc_id, redact_copy=mode == "fill_redacted")
        att = {"doc_id": doc["doc_id"], "filename": doc["name"], "type": "enriched",
               "download_url": self._url(doc["doc_id"]), "pending": True}
        return ToolOutcome({"filled_doc_id": doc["doc_id"], "source_doc_id": src, "target_doc_id": target_doc_id,
                            "mode": mode, "queued": True, "status": doc["status"]},
                           {"attachments": [att], "ui_actions": [{"type": "refresh_canvas"}]})

    def fetch(self, query: str = "all", entity_id: str | None = None, version: str = "redacted") -> ToolOutcome:
        api = self._api()
        if version not in ("redacted", "original", "enriched"):
            raise ValueError("version must be redacted, original or enriched")
        folder = self._folder()
        docs = self._docs()
        picked = docs
        if entity_id:
            linked = api.linked_doc_ids(folder, entity_id)
            picked = [d for d in docs if d["doc_id"] in linked]
        q = _fold(query or "").strip()
        if q and q not in ("all", "*", "toate", "everything", "tot"):
            toks = [t for t in re.split(r"[\s,]+", q) if t and t not in ("all", "the", "toate", "documents",
                                                                          "documentele", "docs", "for", "of")]
            def hit(d: dict) -> bool:
                hay = " ".join((_fold(d.get("name", "")), doc_type(d).replace("_", " "), d["doc_id"],
                                _fold(d.get("status", "")), _fold(d.get("role") or "")))
                return all(t in hay for t in toks)
            picked = [d for d in picked if hit(d)] if toks else picked
        files, cards = [], []
        for d in picked:
            got = api.export_version(folder, d, version)
            if got:
                files.append(got)
        if not files:
            return ToolOutcome({"doc_ids": [d["doc_id"] for d in picked], "count": 0, "version": version,
                                "status": "empty"})
        if len(files) == 1:
            name, path, did = files[0]
            cards.append({"doc_id": did, "filename": name, "type": version, "download_url":
                          self._url(did, "download" if version != "original" else "original")})
            pkg = None
        else:
            pkg, zpath = write_zip([(n, p) for n, p, _ in files], api.STORE.root / folder / "out" / "packages")
            cards.append({"doc_id": None, "filename": f"{version}_{len(files)}_documents.zip", "type": "zip",
                          "download_url": f"/api/folders/{folder}/packages/{pkg}", "count": len(files)})
            api.notify_tts({"documents_processed": len(files), "status": "completed"})
        for _, p, _ in files:                     # temporary exports (never the originals themselves)
            if p.name.startswith("tmp_") and p.parent.name == "packages":
                p.unlink(missing_ok=True)
        return ToolOutcome({"doc_ids": [did for _, _, did in files], "count": len(files), "version": version,
                            "package_id": pkg, "status": "packaged", "query_matched": len(picked)},
                           {"attachments": cards})

    def audit(self, doc_id: str | None = None) -> ToolOutcome:
        api = self._api()
        d = self._doc_id(doc_id)
        rep = api.audit_data(self._folder(), d)
        card = {"doc_id": d, "filename": f"audit_{d}.md", "type": "audit_report",
                "download_url": self._url(d, "audit")}
        return ToolOutcome({"doc_id": d, "audit": rep}, {"attachments": [card]})

    # ------------------------------------------------------------------ chips / offline router
    def run_action(self, action: dict) -> tuple[str, str, dict]:
        """Structured chip / button action -> (tool name, backend method name, arguments)."""
        kind = str(action.get("type", ""))
        doc = action.get("doc_id") or self.current_doc_id
        if kind == "rotate":
            return "rotate_and_rescan_document", "rotate", {"doc_id": doc, "angle": action.get("angle", "90")}
        if kind == "explain":
            return "explain_redaction", "explain", {"doc_id": doc, "x": action.get("x"), "y": action.get("y"),
                                                    "page": action.get("page", 1)}
        if kind == "synthetic":
            return "enrich_and_fill_document", "enrich", {"source_doc_id": doc, "mode": "synthetic"}
        if kind == "fill":
            return "enrich_and_fill_document", "enrich", {"source_doc_id": doc, "mode": action.get("mode", "fill"),
                                                          "target_doc_id": action.get("target_doc_id")}
        if kind == "export_linked":
            return "fetch_and_package_documents", "fetch", {"query": "all", "entity_id": doc,
                                                            "version": action.get("version", "redacted")}
        if kind == "export":
            return "fetch_and_package_documents", "fetch", {"query": action.get("query", "all"),
                                                            "version": action.get("version", "redacted")}
        if kind == "whitelist":
            return "teach_redaction_rule", "teach", {"rule": action.get("rule") or {}, "doc_id": doc}
        if kind == "teach":
            return "teach_redaction_rule", "teach", {"instruction": action.get("instruction", ""), "doc_id": doc}
        if kind == "audit":
            return "get_audit_report", "audit", {"doc_id": doc}
        raise ValueError(f"unknown action '{kind}'")


# ----------------------------------------------------------------------------- offline intent router
_ROTATE = re.compile(r"rot(?:ate|e[sș]te|e[sș]te-o|ire|e[sș]te-l)|vertical|sideways|upside|[iî]ntoarce|orient", re.I)
_EXPLAIN = re.compile(r"\bwhy\b|de\s+ce|explain|explic", re.I)
_SYNTH = re.compile(r"synthetic|sintetic|fake|fictiv|smart\s+mask|replace\s+pii|[iî]nlocuie", re.I)
_EXPORT = re.compile(r"export|download|desc[aă]rc|zip|package|pachet|give\s+me|d[aă]-mi", re.I)
_TEACH = re.compile(r"\b(?:stop|never|always|mereu|[iî]ntotdeauna|nu\s+mai|whitelist|allow|threshold|prag)\b", re.I)
_AUDIT = re.compile(r"audit|raport|report", re.I)
_FILL = re.compile(r"\bfill\b|complete(?:az[aă])?|complet", re.I)


def route_text(text: str) -> dict | None:
    """Offline fallback (no LLM configured / reachable): map an obvious request to a structured action."""
    t = text or ""
    if _TEACH.search(t) and re.search(r"blur|redact|estomp|ascun|mask|threshold|prag|face|fa[tț]", t, re.I):
        return {"type": "teach", "instruction": t}
    if _ROTATE.search(t):
        m = re.search(r"(-?\d{2,3})\s*(?:°|grade|degrees|deg)?", t)
        ccw = re.search(r"left|st[aâ]nga|counter|invers", t, re.I)
        angle = m.group(1) if m and m.group(1).lstrip("-") in ("90", "180", "270") else "auto"
        if angle == "90" and ccw:
            angle = "-90"
        return {"type": "rotate", "angle": angle}
    if _SYNTH.search(t):
        return {"type": "synthetic"}
    if _FILL.search(t) and re.search(r"form|cerere|buletin|\bid\b", t, re.I):
        return {"type": "fill", "mode": "fill_redacted" if re.search(r"blur|anonim|redact", t, re.I) else "fill"}
    if _EXPORT.search(t):
        linked = re.search(r"linked|legat|same\s+person|aceea[sș]i\s+persoan|person|persoan", t, re.I)
        version = "original" if re.search(r"original", t, re.I) else (
            "enriched" if re.search(r"enrich|synthetic|sintetic|filled|complet", t, re.I) else "redacted")
        return {"type": "export_linked" if linked else "export", "version": version,
                "query": re.sub(r"(?i)\b(export|download|give\s+me|all|the|redacted|original|documents?|docs|"
                                r"desc[aă]rc[aă]|toate|documentele|zip|for|of|pentru|lui)\b", " ", t).strip() or "all"}
    if _EXPLAIN.search(t):
        return {"type": "explain"}
    if _AUDIT.search(t):
        return {"type": "audit"}
    return None


def describe(tool: str, payload: dict, client: dict) -> str:
    """Markdown reply for a tool run without the LLM (chips, offline mode)."""
    if "error" in payload:
        return f"**Could not do that:** {payload['error']}"
    if tool == "rotate_and_rescan_document":
        how = "auto-orientation" if payload.get("angle") == "auto" else f"{payload.get('angle')}°"
        return (f"Rotation set ({how}) for `{payload['doc_id']}` — OCR, PII + face detection and redaction are "
                f"running again; the preview refreshes when it is done.")
    if tool == "explain_redaction":
        if payload.get("boxes"):
            lines = [f"- **{b['type']}** · detector `{b.get('source')}` · rule `{b.get('rule')}` · confidence "
                     f"{b.get('confidence')}" + ("" if b.get("whitelistable") else " · *always redacted*")
                     for b in payload["boxes"]]
            return "Why this region is redacted:\n" + "\n".join(lines)
        if payload.get("by_type"):
            lines = [f"- **{a['type']}** × {a['boxes']} — {', '.join(a['sources'] or ['?'])}"
                     + (f" ({', '.join(a['rules'][:3])})" if a.get("rules") else "") for a in payload["by_type"]]
            extra = f"\n\n{payload['policy_allowed']} value(s) left visible by your allow rules." \
                if payload.get("policy_allowed") else ""
            return f"`{payload['doc_id']}` has {payload.get('total_boxes', 0)} redacted region(s):\n" + \
                "\n".join(lines) + extra + "\n\nClick a blurred box in the preview to ask about one region."
        return "Nothing is redacted at that point."
    if tool == "teach_redaction_rule":
        if payload.get("status") != "stored":
            return f"**Rule refused:** {payload.get('rule_diff')}"
        re_ = f" Re-scanning `{payload['rescanned'][0]}` with it." if payload.get("rescanned") else \
            " It applies to the next scans."
        return f"Rule stored:\n```diff\n{payload.get('rule_diff')}\n```{re_}"
    if tool == "enrich_and_fill_document":
        if payload.get("mode") == "synthetic":
            return ("Creating a **synthetic copy**: every detected value is replaced with valid fake data (CNP and "
                    "IBAN checksums included), faces and signatures are blurred. The download card activates when "
                    "it is ready.")
        return "Filling the form from the ID card — the download card activates when it is ready."
    if tool == "fetch_and_package_documents":
        if not payload.get("count"):
            return "No matching documents with that version are ready yet."
        return f"{payload['count']} file(s) ready ({payload.get('version')})."
    if tool == "get_audit_report":
        return "Audit report ready (value-free: detection types, rules, verification)."
    if tool == "list_documents":
        return f"{payload.get('count', 0)} document(s) in this folder."
    return "Done."
