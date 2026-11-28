"""Copilot tools over the MCP vault (the web UI has a workspace variant in ui/copilot_backend.py that reuses the
same pipeline methods, policy parser and packaging helpers).

Every function returns ids / counts / entity TYPES / field NAMES only. Output paths are local file paths (the
CLI agent replaces nothing there; they are allowed keys because they never contain document text).
"""
from __future__ import annotations

import secrets
import zipfile
from pathlib import Path

from server.pipeline import PrivacyPipeline
from server.rule_learner import PolicyError, RuleStore, parse_instruction, policy_rule_from_dict

ANGLES = {90, -90, 180, 270, 0}


def parse_angle(angle) -> int | str:
    """90 / -90 / 180 / 270 (clockwise positive) or "auto"."""
    if isinstance(angle, str) and angle.strip().lower() in ("auto", "auto-orient", "osd"):
        return "auto"
    try:
        a = int(float(angle))
    except (TypeError, ValueError):
        raise ValueError("angle must be 90, -90, 180, 270 or 'auto'") from None
    if a not in ANGLES:
        raise ValueError("angle must be 90, -90, 180, 270 or 'auto'")
    return a % 360


# ----------------------------------------------------------------------------- teach a rule
def teach_rule(instruction: str | None = None, rule: dict | None = None) -> dict:
    """Natural-language instruction (or a structured rule from a 'whitelist this' button) -> stored policy rule.
    Refusals come back as {"status": "refused", "rule_diff": <reason>} (value-free)."""
    try:
        parsed = policy_rule_from_dict(rule) if rule else parse_instruction(instruction or "")
        stored = RuleStore.shared().add_policy(parsed)
    except PolicyError as exc:
        return {"status": "refused", "rule_diff": str(exc)}
    pub = stored.public()
    return {"status": "stored", "rule_id": stored.id, "rule_type": stored.type, "kind": stored.kind,
            "rule_label": stored.label, "match": stored.match, "code_fragment": stored.text,
            "threshold_value": stored.value, "rule_diff": pub["diff"]}


# ----------------------------------------------------------------------------- packaging
def write_zip(files: list[tuple[str, Path]], out_dir: Path) -> tuple[str, Path]:
    """[(name inside the zip, path)] -> (package_id, zip path). Duplicate names get a numeric suffix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg = f"pkg_{secrets.token_hex(4)}"
    path = out_dir / f"{pkg}.zip"
    seen: dict[str, int] = {}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, src in files:
            n = seen.get(name, 0)
            seen[name] = n + 1
            if n:
                stem, dot, ext = name.rpartition(".")
                name = f"{stem}_{n}.{ext}" if dot else f"{name}_{n}"
            z.write(src, name)
    return pkg, path


# ----------------------------------------------------------------------------- MCP vault variants
class VaultCopilot:
    def __init__(self, pipeline: PrivacyPipeline) -> None:
        self.p = pipeline

    def _latest_detection(self, doc_id: str):
        dets = self.p.vault.detections_for(doc_id)
        if dets:
            return dets[-1]
        det_id = self.p.detect_pii(doc_id)["detection_id"]
        return self.p.vault.get_detection(det_id)

    def rotate_and_rescan(self, doc_id: str, angle) -> dict:
        """Source-first: the clean source is rotated into a new file (the user's file is never overwritten), then
        OCR + detection run from scratch on it. Rotating the returned doc again is cumulative."""
        doc = self.p.vault.get_document(doc_id)
        dst = self.p.output_dir / "work" / f"rotated_{secrets.token_hex(4)}"
        res = self.p.rotate_and_rescan(doc.source_path, parse_angle(angle), dst)
        return {"doc_id": res["doc_id"], "detection_id": res["detection_id"], "orientation": res["orientation"],
                "word_count": res["word_count"], "avg_confidence": res["avg_confidence"],
                "summary": res["summary"], "total_boxes": res["total_boxes"], "status": "indexed"}

    def explain(self, doc_id: str, x: float | None = None, y: float | None = None, page: int = 1) -> dict:
        det = self._latest_detection(doc_id)
        return self.p.explain_redaction(det.detection_id, x, y, page)

    def enrich_and_fill(self, source_doc_id: str, target_doc_id: str | None, mode: str) -> dict:
        if mode == "synthetic":
            det = self._latest_detection(source_doc_id)
            if not det.entities:
                det = self.p.vault.get_detection(self.p.detect_pii(source_doc_id)["detection_id"])
            out = self.p.synthetic_mask(source_doc_id, det.detection_id)
            out.pop("output_paths", None)
            return {**out, "source_doc_id": source_doc_id, "mode": mode}
        if mode not in ("fill", "fill_redacted"):
            raise ValueError("mode must be 'synthetic', 'fill' or 'fill_redacted'")
        if not target_doc_id:
            raise ValueError("target_doc_id (the blank form) is required for mode 'fill'")
        prof = self.p.extract_id_profile(source_doc_id)
        if not prof["field_count"]:
            raise ValueError("no ID card fields recognised in the source document")
        enr = self.p.enrich_profile(source_doc_id)
        res = self.p.fill_form_from_id(source_doc_id, target_doc_id)
        out = {"source_doc_id": source_doc_id, "target_doc_id": target_doc_id, "mode": mode,
               "filled_doc_id": res["filled_doc_id"], "output_path": res["output_path"],
               "fields_filled": res["fields_filled"], "unfilled_fields": res["unfilled_fields"],
               "enriched_fields": enr["enriched_fields"], "missing_fields": enr["missing_fields"],
               "page_count": res["page_count"]}
        if mode == "fill_redacted":
            det = self.p.detect_pii(res["filled_doc_id"])
            red = self.p.redact_image(res["filled_doc_id"], det["detection_id"])
            ver = self.p.verify_redaction(red["result_id"])
            out.update({"output_path": red["output_path"], "result_id": red["result_id"], "status": ver["status"],
                        "verified": ver["verified"]})
        return out

    def fetch_and_package(self, query: str = "", entity_id: str | None = None, version: str = "redacted") -> dict:
        if version not in ("redacted", "original", "enriched"):
            raise ValueError("version must be 'redacted', 'original' or 'enriched'")
        ids = self.p.vault.list_doc_ids()
        q = (query or "").strip().lower()
        picked = [d for d in ids if not q or q in ("all", "*", "toate") or q in d.lower()
                  or q in Path(self.p.vault.get_document(d).source_path).name.lower()]
        if entity_id:
            if entity_id not in ids:
                raise KeyError(f"Unknown doc_id '{entity_id}'")
            linked = {entity_id}
            for c in self.p.link_documents()["clusters"]:
                if entity_id in c["doc_ids"]:
                    linked |= set(c["doc_ids"])
            picked = [d for d in ids if d in linked]
        files: list[tuple[str, Path]] = []
        out_dir = self.p.output_dir
        for d in picked:
            src = Path(self.p.vault.get_document(d).source_path)
            if version == "original":
                cands = [src]
            elif version == "enriched":
                cands = sorted(out_dir.glob(f"synthetic_{d}*.png"))
            else:
                cands = sorted(out_dir.glob(f"redacted_{d}*.png"))
            files += [(f"{d}_{p.name}" if version != "original" else f"{d}{p.suffix}", p) for p in cands if p.is_file()]
        if not files:
            return {"doc_ids": picked, "count": 0, "version": version, "status": "empty"}
        pkg, path = write_zip(files, out_dir / "packages")
        return {"doc_ids": picked, "count": len(files), "version": version, "package_id": pkg,
                "output_path": str(path), "status": "packaged"}
