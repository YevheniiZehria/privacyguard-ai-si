"""Smart masking: replace detected PII with realistic, valid synthetic values instead of blur boxes.

Per page:
  1. every non-value box (faces, signatures, unread label-value blocks) is blurred as usual;
  2. every detected value is erased with the local background colour and re-typeset with a consistent fake value
     of the same type and shape (CNP with a valid control digit, IBAN with a valid mod-97 check, names, dates in
     the same format, ID series in the same letter/digit pattern ...) in the original ink colour.

The original -> fake mapping exists only in memory for the duration of the job.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from server.form_filler import _fit, _ink, resolve_font
from server.image_preprocessing import load_bgr, save_png
from server.redactor import blur_region, effective_padding
from server.synthetic_data import SyntheticFactory
from server.vault import DetectionRecord, DocumentRecord, Entity, Word

TEXT_TYPES_SKIP = {"MRZ"}
NON_VALUE_TYPES = {"PORTRAIT", "UNREAD", "REGION", "MANUAL", "MRZ", "TEXT", None, ""}          # MRZ lines are blurred (a fake MRZ would need its own check digits)


@dataclass
class MaskOutput:
    pages: list[str]
    replaced: Counter = field(default_factory=Counter)
    blurred_boxes: int = 0


def _line_groups(e: Entity, words: list[Word]) -> list[list[int]]:
    by_line: dict[tuple, list[int]] = {}
    for i in sorted(set(e.word_indices), key=lambda i: (words[i].y, words[i].x)):
        by_line.setdefault(words[i].line_key, []).append(i)
    return sorted(by_line.values(), key=lambda idx: (words[idx[0]].page, words[idx[0]].y))


def _split_value(fake: str, groups: list[list[int]]) -> list[str]:
    """Distribute the fake value's words over the original's lines, proportionally to their word counts."""
    toks = fake.split()
    if len(groups) <= 1 or len(toks) <= 1:
        return [fake] + [""] * (len(groups) - 1)
    total = sum(len(g) for g in groups)
    out, pos = [], 0
    for k, g in enumerate(groups):
        n = len(toks) - pos if k == len(groups) - 1 else max(1, round(len(toks) * len(g) / total))
        out.append(" ".join(toks[pos:pos + n]))
        pos = min(len(toks), pos + n)
    return out


def _bg_colour(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int]:
    """Median colour of a thin ring just outside the box (paper / card background)."""
    H, W = img.shape[:2]
    r = 3
    ring = []
    for ys, ye, xs, xe in ((y0 - r, y0, x0, x1), (y1, y1 + r, x0, x1), (y0, y1, x0 - r, x0), (y0, y1, x1, x1 + r)):
        ys, ye, xs, xe = max(0, ys), min(H, ye), max(0, xs), min(W, xe)
        if ye > ys and xe > xs:
            ring.append(img[ys:ye, xs:xe].reshape(-1, 3))
    if not ring:
        return (255, 255, 255)
    px = np.concatenate(ring)
    light = px[px.mean(axis=1) >= np.percentile(px.mean(axis=1), 40)]
    b, g, rr = (int(v) for v in np.median(light if len(light) else px, axis=0))
    return (b, g, rr)


def mask_document(doc: DocumentRecord, det: DetectionRecord, out_dir: Path, stem: str,
                  blur_level: int = 7, seed: int | None = None) -> MaskOutput:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    factory = SyntheticFactory(seed)
    font_path = resolve_font()
    words = doc.words
    rng = np.random.default_rng()
    result = MaskOutput(pages=[])
    value_entities, painted = [], set()
    # overlapping detections of one value (regex + universal) are typeset once: most confident first
    for e in sorted((e for e in det.entities if e.word_indices and e.type not in TEXT_TYPES_SKIP),
                    key=lambda e: (-e.confidence, -len(e.word_indices))):
        idx = set(e.word_indices) - painted
        if not idx:
            continue
        painted |= idx
        value_entities.append(Entity(e.type, e.value if idx == set(e.word_indices) else
                                     " ".join(words[i].text for i in sorted(idx)), sorted(idx), e.confidence,
                                     e.source))

    for page in doc.pages:
        original = load_bgr(page.base_image_path)
        img = original.copy()
        long_side = max(img.shape[:2])
        H, W = img.shape[:2]
        meta = list(det.box_meta) + [{}] * (len(det.boxes) - len(det.box_meta))
        # 1) blur boxes that do not hold a re-typeset value (faces, signatures, label blocks, unread lines)
        for (pg, x, y, w, h), m in zip(det.boxes, meta):
            if pg != page.number:
                continue
            if m.get("type") not in NON_VALUE_TYPES and not str(m.get("rule", "")).startswith("region:"):
                continue                              # a pure value box: re-typeset below instead of blurred
            pad = effective_padding(h, 4, long_side)
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                blur_region(img, x0, y0, x1, y1, rng, blur_level, text_h=h)
                result.blurred_boxes += 1
        # 2) erase each value with the local background and typeset the fake value in the original ink colour
        pil = Image.fromarray(img[:, :, ::-1].copy())
        draw = ImageDraw.Draw(pil)
        for e in value_entities:
            groups = [g for g in _line_groups(e, words) if words[g[0]].page == page.number]
            if not groups:
                continue
            fake = factory.replace(e.type, e.value)
            parts = _split_value(fake, groups) if len(groups) > 1 else [fake]
            for idx, text in zip(groups, parts):
                x0 = min(words[i].x for i in idx)
                y0 = min(words[i].y for i in idx)
                x1 = max(words[i].x + words[i].w for i in idx)
                y1 = max(words[i].y + words[i].h for i in idx)
                h = max(4, y1 - y0)
                pad = max(2, int(round(0.18 * h)))
                bx0, by0, bx1, by1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
                ink = _ink(original, (x0, y0, x1, y1))
                b, g, r = _bg_colour(original, bx0, by0, bx1, by1)
                draw.rectangle([bx0, by0, bx1 - 1, by1 - 1], fill=(r, g, b))
                if text:
                    font, _ = _fit(text, font_path, int(h * 1.15), max(8, int((x1 - x0) * 1.25)))
                    top = font.getbbox(text)[1]
                    draw.text((x0, y0 - top + max(0, (h - (font.getbbox(text)[3] - top)) // 2)), text, font=font,
                              fill=ink)
            result.replaced[e.type] += 1
        out = np.asarray(pil)[:, :, ::-1].copy()
        path = str(out_dir / f"{stem}{'' if page.number == 1 else f'_p{page.number}'}.png")
        save_png(path, out)
        result.pages.append(path)
    return result
