"""Applies the policy rules taught in words (rule_learner.PolicyRule) to a detection.

* deny  -> extra CUSTOM entities for codes matching a taught prefix / suffix / fragment
* allow -> drops entities (and the label-value regions that only covered them) of an allowed low-risk kind or
           behind an allowed label ("customer no", "invoice series no"). Protected values (CNP, IBAN, MRZ,
           e-mail, phone, birth dates, ID-document numbers) are NEVER dropped, whatever the rule says.
* threshold -> face_score override for YuNet.

Every box also gets a value-free provenance record (type / detector source / confidence / rule) so the UI and
the copilot can explain WHY a region was redacted.
"""
from __future__ import annotations

import re

from server.pii_detector import _words_in_span, build_lines, cnp_is_valid
from server.vault import Entity, Word

STRONG_VALUE = [re.compile(r"(?<!\d)[1-9]\d{12}(?!\d)"), re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
                re.compile(r"@"), re.compile(r"^\s*[A-Z]{2}\s?\d{6,7}\s*$"), re.compile(r"(?:\+?\d[\s.\-]?){9,}"),
                re.compile(r"<<")]


def _store():
    from server.rule_learner import RuleStore
    return RuleStore.shared()


def face_threshold(default: float) -> float:
    try:
        return _store().threshold("face_score", default)
    except Exception:                          # a broken rules file never disables face detection
        return default


def is_protected(e: Entity) -> bool:
    from server.rule_learner import PROTECTED_TYPES
    if e.type in PROTECTED_TYPES:
        return True
    v = e.value or ""
    compact = re.sub(r"\s", "", v)
    if re.fullmatch(r"\d{13}", compact) and cnp_is_valid(compact):
        return True
    return any(p.search(v) or p.search(compact) for p in STRONG_VALUE)


def deny_entities(words: list[Word], rules=None) -> list[Entity]:
    rules = [r for r in (rules if rules is not None else _store().policy()) if r.type == "deny"]
    if not rules or not words:
        return []
    out = []
    for line in build_lines(words):
        for r in rules:
            for m in r.regex().finditer(line.text):
                idx = _words_in_span(line, m.start(), m.end())
                if idx:
                    out.append(Entity("CUSTOM", m.group(0), idx, 0.9, f"policy:deny:{r.id}"))
    return out


def label_context(e: Entity, words: list[Word]) -> set[str]:
    """Canonical tokens of the text left of the value on its line + the line just above it (label above)."""
    from server.rule_learner import canon_tokens
    idx = sorted(set(e.word_indices), key=lambda i: (words[i].y, words[i].x))
    if not idx:
        return set()
    first = words[idx[0]]
    xs0 = min(words[i].x for i in idx)
    xs1 = max(words[i].x + words[i].w for i in idx)
    h = max(1, first.h)
    left = [w for w in words if w.page == first.page and w.line_key == first.line_key and w.x + w.w <= first.x + 2]
    above = [w for w in words if w.page == first.page and w.y + w.h <= first.y + 2 and first.y - (w.y + w.h) <= 1.8 * h
             and w.x < xs1 + 2 * h and w.x + w.w > xs0 - 6 * h]
    text = " ".join(w.text for w in sorted(left, key=lambda w: w.x)) + " " + \
        " ".join(w.text for w in sorted(above, key=lambda w: w.x))
    return set(canon_tokens(text))


def _rect(e: Entity, words: list[Word]) -> list[tuple[int, int, int, int, int]]:
    return [(words[i].page, words[i].x, words[i].y, words[i].x + words[i].w, words[i].y + words[i].h)
            for i in e.word_indices]


def _overlaps(box, rects) -> bool:
    pg, x, y, w, h = box
    return any(p == pg and a < x + w and c > x and b < y + h and d > y for p, a, b, c, d in rects)


def apply_allow(entities: list[Entity], regions: list, words: list[Word], id_document: bool,
                rules=None) -> tuple[list[Entity], list, int]:
    """Returns (kept entities, kept regions, number of entities dropped by allow rules)."""
    from server.rule_learner import GENERIC_TOKENS
    rules = [r for r in (rules if rules is not None else _store().policy()) if r.type == "allow"]
    if not rules:
        return entities, regions, 0
    kinds = {r.kind for r in rules if r.kind}
    labels = [set(r.label.split()) - GENERIC_TOKENS for r in rules if r.label]
    kept, dropped = [], []
    for e in entities:
        if is_protected(e) or (id_document and e.type in ("ID_SERIES", "PERSON_NAME", "ADDRESS")):
            kept.append(e)
        elif e.type in kinds:
            dropped.append(e)
        elif labels and any(need and need <= label_context(e, words) for need in labels):
            dropped.append(e)
        else:
            kept.append(e)
    if not dropped:
        return entities, regions, 0
    gone = [r for e in dropped for r in _rect(e, words)]
    stay = [r for e in kept for r in _rect(e, words)]
    regions = [b for b in regions if not (_overlaps(b, gone) and not _overlaps(b, stay))]
    return kept, regions, len(dropped)


# ----------------------------------------------------------------------------- provenance (value-free)
def entity_meta(e: Entity) -> dict:
    src = e.source or "regex"
    rule = src.split(":", 1)[1] if ":" in src else src
    return {"type": e.type, "source": src.split(":", 1)[0], "rule": rule, "confidence": round(float(e.confidence), 2)}


def meta_for_box(box, entities: list[Entity], words: list[Word], fallback: dict) -> dict:
    """Provenance of the entity whose words overlap ``box`` most; ``fallback`` when none does."""
    pg, x, y, w, h = box
    best, best_area = None, 0
    for e in entities:
        area = 0
        for i in e.word_indices:
            wd = words[i]
            if wd.page != pg:
                continue
            ox = min(x + w, wd.x + wd.w) - max(x, wd.x)
            oy = min(y + h, wd.y + wd.h) - max(y, wd.y)
            if ox > 0 and oy > 0:
                area += ox * oy
        if area > best_area:
            best, best_area = e, area
    if best is None:
        return dict(fallback)
    m = entity_meta(best)
    if fallback.get("source") == "layout":
        m["rule"] = f"region:{m['rule']}"
    return m


TEXT_META = {"type": "TEXT", "source": "detector", "rule": "text", "confidence": 0.5}
REGION_META = {"type": "REGION", "source": "layout", "rule": "label_value_block", "confidence": 0.6}
UNREAD_META = {"type": "UNREAD", "source": "layout", "rule": "unread_value_after_label", "confidence": 0.5}
PORTRAIT_META = {"type": "PORTRAIT", "source": "vision", "rule": "face_photo_or_signature", "confidence": 0.9}
MANUAL_META = {"type": "MANUAL", "source": "user", "rule": "manual_box", "confidence": 1.0}


WHITELISTABLE_RULE_TYPES = {"ID_DATE": {"type": "allow", "kind": "ID_DATE"},
                            "PARTY": {"type": "allow", "kind": "PARTY"},
                            "CUSTOM": {"type": "allow", "kind": "CUSTOM"}}


def explain_boxes(boxes: list, box_meta: list, page_sizes: dict, x: float | None = None, y: float | None = None,
                  page: int = 1) -> dict:
    """Value-free explanation of WHY regions were redacted. (x, y) in page pixels, or relative (0..1) when both
    are <= 1. Without a point: a summary per type / detector source."""
    from server.rule_learner import PROTECTED_TYPES
    meta = list(box_meta)[:len(boxes)] + [dict(MANUAL_META) for _ in range(len(boxes) - len(box_meta))]

    def entry(i: int) -> dict:
        m = meta[i]
        t = str(m.get("type") or "TEXT")
        wl = t not in PROTECTED_TYPES and t not in ("PORTRAIT", "MRZ", "MANUAL", "ID_SERIES", "PERSON_NAME",
                                                    "ADDRESS", "REGION", "UNREAD", "TEXT")
        pg, bx, by, bw, bh = (int(v) for v in boxes[i])
        return {"box_index": i, "page": pg, "box": [bx, by, bw, bh], "type": t, "source": m.get("source"),
                "rule": m.get("rule"), "confidence": m.get("confidence"), "whitelistable": wl,
                "suggested_rule": WHITELISTABLE_RULE_TYPES.get(t) if wl else None}

    if x is not None and y is not None:
        pw, ph = page_sizes.get(page, (0, 0))
        if 0 <= x <= 1 and 0 <= y <= 1 and pw and ph:
            x, y = x * pw, y * ph
        hits = [i for i, b in enumerate(boxes) if int(b[0]) == page and b[1] - 4 <= x <= b[1] + b[3] + 4
                and b[2] - 4 <= y <= b[2] + b[4] + 4]
        hits.sort(key=lambda i: boxes[i][3] * boxes[i][4])        # the most specific (smallest) box first
        return {"matched": len(hits), "boxes": [entry(i) for i in hits[:5]]}
    by_type: dict[str, dict] = {}
    for i in range(len(boxes)):
        e = entry(i)
        agg = by_type.setdefault(e["type"], {"type": e["type"], "boxes": 0, "sources": [], "rules": []})
        agg["boxes"] += 1
        for k, v in (("sources", e["source"]), ("rules", e["rule"])):
            if v and v not in agg[k] and len(agg[k]) < 6:
                agg[k].append(v)
    return {"matched": 0, "total_boxes": len(boxes), "by_type": sorted(by_type.values(), key=lambda a: -a["boxes"])}
