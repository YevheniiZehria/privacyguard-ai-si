"""Privacy-safe active learning from manual blur boxes.

When the user blurs something the detector missed, the nearest *label* left of / above the box ("Titular cont:",
"Reprezentant", "Beneficiar") is turned into a reusable rule: normalized label words, where the value sits relative
to it (right / below), the coarse SHAPE of the value (ALPHA_WORDS, DIGITS_9_13, DATE_LIKE, ...) and rounded
relative coordinates. The value itself is never stored — it is read only in memory to classify its shape and then
discarded, and the label crop is OCR'd with the box masked out.

Rules live in one JSON file (LEARNED_RULES_PATH, default <project>/learned_rules.json, git-ignored) shared by every
folder, the MCP server and the CLI agent. Every rule is validated on write AND on load: no digit run longer than 4,
no '@', no IBAN / CNP / phone shapes, no known first/last names, letters-only labels of at most 4 words.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import string
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from server import config
from server.universal_detector import DATE_ANY, LABELS, build_cells, norm
from server.vault import Word

SHAPE_KIND = {"ALPHA_WORDS": "name", "DATE_LIKE": "birth_date", "ALNUM_CODE": "id", "DIGITS_1_4": "id",
              "DIGITS_5_8": "id", "DIGITS_9_13": "id", "DIGITS_14_PLUS": "id", "MIXED": "address",
              "UNKNOWN": "address"}
FORBIDDEN = [re.compile(r"\d{5,}"), re.compile("@"), re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{8,}", re.I),
             re.compile(r"(?<!\d)[1-9]\d{12}(?!\d)"), re.compile(r"(?:\+?\d[\s.\-]?){9,}")]
LABEL_OK = re.compile(r"^[^\W\d_](?:[^\W\d_]|['\s])*$")
JUNK_WORDS = {"a", "i", "si", "and", "de", "of", "la", "le", "the"}


@dataclass
class LearnedRule:
    id: str
    label: str
    relation: str             # right | below
    shape: str
    x_rel: float
    y_rel: float
    w_rel: float
    h_rel: float
    hits: int = 1
    created: float = 0.0

    @property
    def kind(self) -> str:
        return SHAPE_KIND.get(self.shape, "address")

    def public(self) -> dict:
        return {"id": self.id, "label": self.label, "relation": self.relation, "shape": self.shape,
                "hits": self.hits, "created": self.created}


def _new_id() -> str:                          # letters only: ids can never look like a number
    return "r_" + "".join(secrets.choice(string.ascii_lowercase) for _ in range(8))


def _known_names() -> set[str]:
    from server.pii_detector import RO_GIVEN_NAMES, RO_SURNAMES
    return {n.lower() for n in RO_GIVEN_NAMES | RO_SURNAMES}


def validate(rule: LearnedRule) -> bool:
    """True only for rules that carry structure, never a value."""
    if rule.relation not in ("right", "below") or rule.shape not in SHAPE_KIND:
        return False
    if not re.fullmatch(r"r_[a-z]{8}", rule.id):
        return False
    label = rule.label
    if not (2 <= len(label) <= 40) or not LABEL_OK.match(label) or len(label.split()) > 4:
        return False
    blob = " ".join((rule.id, rule.label, rule.relation, rule.shape))      # the text fields (numbers are coords / time)
    if any(p.search(blob) for p in FORBIDDEN):
        return False
    if any(w in _known_names() for w in label.split() if len(w) >= 3):
        return False
    if any(re.search(r"(?:escu|eanu|ovici|evici|iuc)$", w) for w in label.split()):   # Romanian surname shapes
        return False
    if all(w in JUNK_WORDS for w in label.split()):
        return False
    return all(0.0 <= v <= 1.0 for v in (rule.x_rel, rule.y_rel, rule.w_rel, rule.h_rel))


def value_shape(text: str) -> str:
    t = text.strip()
    if not t:
        return "UNKNOWN"
    if DATE_ANY.search(t):
        return "DATE_LIKE"
    compact = re.sub(r"[\s\-./]", "", t)
    if compact.isdigit():
        n = len(compact)
        return "DIGITS_1_4" if n <= 4 else "DIGITS_5_8" if n <= 8 else "DIGITS_9_13" if n <= 13 else "DIGITS_14_PLUS"
    if re.fullmatch(r"[A-Za-z0-9]+", compact) and re.search(r"\d", compact):
        return "ALNUM_CODE"
    if re.fullmatch(r"[^\W\d_]+(?:[\s,.'\-][^\W\d_]+)*[.,]?", t):
        return "ALPHA_WORDS"
    return "MIXED"


def clean_label(text: str) -> str:
    """Normalized label: bilingual 'Прізвище/ Surname' -> 'surname', 'Titular cont:' -> 'titular cont'."""
    t = norm(text).split("/")[-1]
    t = re.sub(r"[^\w\s']", " ", t)
    words = [w for w in t.split() if not re.search(r"[\d_]", w)]
    while words and len(words[0]) == 1:          # OCR junk before the label
        words.pop(0)
    return " ".join(words[-4:])


def find_label(words: list[Word], box: tuple[int, int, int, int]) -> tuple[str, str] | None:
    """(label text, relation) for the nearest label left of (same band) or above the box. Words inside the box
    are ignored, so the value can never become part of the label."""
    bx, by, bw, bh = box
    outside = [w for w in words if not (w.x < bx + bw and w.x + w.w > bx and w.y < by + bh and w.y + w.h > by)]
    if not outside:
        return None
    rows, med_h = build_cells(outside)
    med_h = med_h or bh
    best = None
    for row in rows:                             # left: a cell ending just before the box, vertically overlapping
        for c in row:
            ov = min(c.y1, by + bh) - max(c.y0, by)
            gap = bx - c.x1
            if ov >= 0.4 * min(c.h, bh) and -2 <= gap <= 8 * med_h:
                if best is None or gap < best[0]:
                    best = (gap, c.text, "right")
    if best:
        return best[1], best[2]
    for row in reversed(rows):                   # above: the nearest cell over the box's left part
        for c in row:
            gap = by - c.y1
            if -2 <= gap <= 2.5 * max(med_h, c.h) and c.x0 < bx + bw and c.x1 > bx - med_h and \
                    abs(c.x0 - bx) <= max(bw, 6 * med_h):
                return c.text, "below"
    return None


def learn_from_box(label_words: list[Word], box: tuple[int, int, int, int], value_text: str,
                   page_w: int, page_h: int) -> LearnedRule | None:
    """Build (but do not store) a rule. value_text is used only to classify the shape and is then dropped."""
    found = find_label(label_words, box)
    if not found:
        return None
    label = clean_label(found[0])
    if not label:
        return None
    bx, by, bw, bh = box
    rule = LearnedRule(_new_id(), label, found[1], value_shape(value_text),
                       round(bx / page_w, 2), round(by / page_h, 2), round(min(1.0, bw / page_w), 2),
                       round(min(1.0, bh / page_h), 2), 1, round(time.time(), 0))
    return rule if validate(rule) else None


# ----------------------------------------------------------------------------- policy rules (taught in words)
# Types whose values are never allow-listed, whatever the instruction says (user decision: privacy first).
PROTECTED_TYPES = {"CNP", "IBAN", "MRZ", "EMAIL", "PHONE", "PORTRAIT", "BIRTH_DATE"}
ALLOWABLE_KINDS = {"ID_DATE": "dates", "PARTY": "company / party names", "CUSTOM": "custom codes"}
POLICY_THRESHOLDS = {"face_score": (0.3, 0.9)}
# label words that name an identity document / high-risk field: an allow rule mentioning them is refused
PROTECTED_LABEL_WORDS = re.compile(r"\b(?:cnp|iban|mrz|passport|pasaport|buletin|identit\w*|identity|personal|"
                                   r"e-?mail|phone|telefon|tel|mobil\w*|cont|account|card|permis|licen[cs]e|"
                                   r"face|faces|fata|fete|portrait|photo|signature|semnatur\w*|birth|nastere\w*|"
                                   r"names?|nume|prenume|surname|address|adresa|domiciliu)\b")
CANON = {
    **dict.fromkeys(("invoice", "invoices", "factura", "facturii", "facturi", "facturilor", "facture", "rechnung"),
                    "invoice"),
    **dict.fromkeys(("series", "serie", "seria", "seriile", "seriei"), "series"),
    **dict.fromkeys(("number", "numbers", "nr", "no", "numar", "numarul", "numerele", "numere", "num", "numero",
                     "nummer"), "no"),
    **dict.fromkeys(("date", "dates", "data", "datele", "datum"), "date"),
    **dict.fromkeys(("order", "orders", "comanda", "comenzii", "comenzi"), "order"),
    **dict.fromkeys(("customer", "customers", "client", "clientului", "clienti", "clientii", "kunde"), "customer"),
    **dict.fromkeys(("reference", "references", "referinta", "ref"), "ref"),
    **dict.fromkeys(("company", "companies", "firma", "firme", "firmei", "furnizor", "seller", "supplier",
                     "vendor", "societate", "societatea"), "company"),
}
GENERIC_TOKENS = {"no", "date"}
FILLER = {"the", "a", "an", "all", "any", "every", "on", "in", "of", "for", "from", "this", "these", "those", "my",
          "toate", "tot", "toti", "orice", "pe", "din", "de", "la", "si", "and", "or", "codes", "code", "coduri",
          "codurile", "values", "valori", "valorile", "field", "fields", "campul", "campurile", "please", "te",
          "rog", "it", "them", "le", "anymore", "more", "mai", "documents", "document", "documentele", "documentul",
          "text", "textul", "its", "ale", "al", "lui", "cu", "with", "blurring", "blur", "visible", "vizibil",
          "vizibile", "ul", "le"}


@dataclass
class PolicyRule:
    id: str
    type: str                # allow | deny | threshold
    kind: str = ""           # allow: entity type (ID_DATE / PARTY / CUSTOM) ; threshold: name (face_score)
    label: str = ""          # allow: canonical label tokens, e.g. "customer no"
    match: str = ""          # deny: prefix | contains | suffix
    text: str = ""           # deny: literal code fragment, e.g. "RO-INT-"
    value: float = 0.0       # threshold value
    hits: int = 1
    created: float = 0.0

    def public(self) -> dict:
        if self.type == "allow":
            what = self.label or ALLOWABLE_KINDS.get(self.kind, self.kind)
            label, diff = what, f"+ allow  {what}"
        elif self.type == "deny":
            label, diff = f"{self.match} '{self.text}'", f"- deny   codes {self.match} '{self.text}'"
        else:
            label, diff = f"{self.kind} = {self.value:g}", f"~ set    {self.kind} = {self.value:g}"
        return {"id": self.id, "type": self.type, "label": label, "relation": self.type,
                "shape": self.kind or self.match, "hits": self.hits, "created": self.created, "diff": diff}

    def regex(self) -> re.Pattern | None:
        if self.type != "deny":
            return None
        lit = re.escape(self.text)
        tail = r"[\w\-/.]*"
        body = {"prefix": lit + tail, "suffix": tail + lit, "contains": tail + lit + tail}[self.match]
        return re.compile(r"(?<![\w\-])" + body + r"(?![\w\-])", re.I)


DENY_TEXT_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-/._]{1,23}$")


def canon_tokens(text: str) -> list[str]:
    t = re.sub(r"[^\w\s']", " ", norm(text))
    out = []
    for w in t.split():
        if w in FILLER or w.isdigit():
            continue
        c = CANON.get(w, w)
        if c not in out:
            out.append(c)
    return out


def validate_policy(rule: PolicyRule) -> bool:
    if not re.fullmatch(r"r_[a-z]{8}", rule.id) or rule.type not in ("allow", "deny", "threshold"):
        return False
    blob = " ".join((rule.kind, rule.label, rule.match, rule.text))
    if re.search(r"\d{5,}", blob) or "@" in blob or FORBIDDEN[2].search(rule.text) or FORBIDDEN[3].search(blob):
        return False
    if rule.type == "allow":
        if rule.kind:
            return rule.kind in ALLOWABLE_KINDS and not rule.label and not rule.text
        toks = rule.label.split()
        if not toks or len(toks) > 4 or not set(toks) - GENERIC_TOKENS or not LABEL_OK.match(rule.label):
            return False
        if PROTECTED_LABEL_WORDS.search(rule.label):
            return False
        names = _known_names()
        return not any(w in names for w in toks if len(w) >= 3)
    if rule.type == "deny":
        if rule.match not in ("prefix", "contains", "suffix") or not DENY_TEXT_OK.match(rule.text):
            return False
        if not re.search(r"[A-Za-z]", rule.text) or re.search(r"\d{5,}", rule.text):
            return False
        return len(re.sub(r"[^A-Za-z0-9]", "", rule.text)) >= 2
    lo_hi = POLICY_THRESHOLDS.get(rule.kind)
    return bool(lo_hi) and lo_hi[0] <= rule.value <= lo_hi[1] and not rule.label and not rule.text


class PolicyError(ValueError):
    """Instruction understood but refused (e.g. allow-listing CNPs), or not understood. Value-free message."""


_ALLOW_RX = re.compile(r"\b(?:stop|don'?t|do\s+not|never|nu\s+mai|nu)\b.*?\b(?:blur\w*|redact\w*|estomp\w*|"
                       r"ascun\w*|mask\w*|hide|hiding)\b(?P<what>.*)$|"
                       r"\b(?:whitelist|allow(?:list)?|permite|las[aă]\s+vizibil\w*|keep\s+visible|unblur)\b"
                       r"(?P<what2>.*)$", re.I)
_DENY_RX = re.compile(r"\b(?:always|mereu|[iî]ntotdeauna|also|si|și)\b.*?\b(?:blur\w*|redact\w*|estomp\w*|"
                      r"ascun\w*|mask\w*|hide)\b|^\s*(?:blur\w*|redact\w*|estomp\w*|ascunde\w*)\b", re.I)
_Q = "['\"`«„“]?"
_T = r"(?P<t>[A-Za-z0-9][A-Za-z0-9\-/._]*)"
_DENY_TARGET = [
    ("prefix", re.compile(r"(?:start(?:ing|s)?\s+with|that\s+start\s+with|beginning\s+with|begin\s+with|"
                          r"prefix(?:ed)?(?:\s+with|\s+by)?|care\s+[iî]ncep\s+cu|[iî]ncep\s+cu|cu\s+prefixul)\s+"
                          + _Q + _T, re.I)),
    ("suffix", re.compile(r"(?:end(?:ing|s)?\s+with|care\s+se\s+termin[aă]\s+cu|se\s+termin[aă]\s+cu)\s+" + _Q + _T,
                          re.I)),
    ("contains", re.compile(r"(?:contain(?:ing|s)?|care\s+con[tț]in|con[tț]in(?:and)?)\s+" + _Q + _T, re.I)),
    ("contains", re.compile("['\"`«„“](?P<t>[A-Za-z0-9][A-Za-z0-9\\-/._]{1,23})['\"`»”]")),
]
_THRESH_RX = re.compile(r"\b(?:face|faces|fa[tț][aăe]|fe[tț]e|chip\w*|portrait\w*)\b.*?"
                        r"(?P<v>\d{1,2}\s*%|[01]?[.,]\d+|\b[01]\b)", re.I)
KIND_WORDS = {"date": "ID_DATE", "company": "PARTY"}
PROTECTED_REFUSAL = ("identity numbers, CNP, IBAN, names, addresses, contact details, birth dates and faces are "
                     "always redacted and cannot be allow-listed")


def parse_instruction(text: str) -> PolicyRule:
    """Deterministic RO/EN grammar: natural-language feedback -> ONE validated policy rule (not stored yet).
    Raises PolicyError with a value-free reason when the instruction is unclear or refused."""
    t = " ".join(str(text or "").split())[:300]
    if not t:
        raise PolicyError("empty instruction")
    m = _THRESH_RX.search(t)
    if m and re.search(r"threshold|prag|confiden|sensitiv|scor|score|nivel", t, re.I):
        raw = m.group("v").replace(",", ".").replace(" ", "")
        val = float(raw[:-1]) / 100 if raw.endswith("%") else float(raw)
        rule = PolicyRule(_new_id(), "threshold", kind="face_score", value=round(val, 3), created=round(time.time()))
        if not validate_policy(rule):
            lo, hi = POLICY_THRESHOLDS["face_score"]
            raise PolicyError(f"the face detection threshold must be between {lo} and {hi}")
        return rule
    m = _ALLOW_RX.search(t)
    if m:
        what = (m.group("what") if m.group("what") is not None else m.group("what2")) or ""
        if PROTECTED_LABEL_WORDS.search(norm(what)):
            raise PolicyError(PROTECTED_REFUSAL)
        toks = canon_tokens(what)
        if not toks:
            raise PolicyError("say what should stay visible, e.g. 'stop blurring customer numbers'")
        if set(toks) <= set(KIND_WORDS) | GENERIC_TOKENS and set(toks) & set(KIND_WORDS):
            kind = KIND_WORDS[next(x for x in toks if x in KIND_WORDS)]
            rule = PolicyRule(_new_id(), "allow", kind=kind, created=round(time.time()))
        else:
            rule = PolicyRule(_new_id(), "allow", label=" ".join(toks[:4]), created=round(time.time()))
        if not validate_policy(rule):
            raise PolicyError("this allow rule is refused by the privacy validator")
        return rule
    if _DENY_RX.search(t):
        for match, rx in _DENY_TARGET:
            m = rx.search(t)
            if m:
                frag = m.group("t").rstrip(".,;:")
                rule = PolicyRule(_new_id(), "deny", match=match, text=frag, created=round(time.time()))
                if not validate_policy(rule):
                    raise PolicyError("the code fragment must be 2-24 letters / digits / - . / _ with at least "
                                      "one letter and no run of 5+ digits")
                return rule
        raise PolicyError("say which codes to blur, e.g. 'always blur codes starting with RO-INT-'")
    raise PolicyError("instruction not understood; try 'stop blurring <field>', 'always blur codes starting with "
                      "<prefix>' or 'set the face detection threshold to 0.7'")


def policy_rule_from_dict(d: dict) -> PolicyRule:
    """Structured rule (UI 'whitelist this' button / explain_redaction suggestion) -> validated PolicyRule."""
    rule = PolicyRule(_new_id(), str(d.get("type", "")), kind=str(d.get("kind", "") or ""),
                      label=" ".join(canon_tokens(str(d.get("label", "") or ""))[:4]),
                      match=str(d.get("match", "") or ""), text=str(d.get("text", "") or ""),
                      value=float(d.get("value", 0) or 0), created=round(time.time()))
    if rule.type == "allow" and rule.kind in PROTECTED_TYPES:
        raise PolicyError(PROTECTED_REFUSAL)
    if not validate_policy(rule):
        raise PolicyError("rule rejected by the privacy validator")
    return rule


class RuleStore:
    """Thread-safe JSON store; patterns() is re-read when the file changes (other processes may learn too)."""

    _shared: dict[str, "RuleStore"] = {}

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._mtime = None
        self._rules: list[LearnedRule] = []
        self._compiled: list[tuple[LearnedRule, re.Pattern]] = []
        self._policy: list[PolicyRule] = []

    @classmethod
    def shared(cls) -> "RuleStore":
        path = str(Path(os.getenv("LEARNED_RULES_PATH", "").strip() or config.LEARNED_RULES_PATH))
        if path not in cls._shared:
            cls._shared[path] = cls(path)
        return cls._shared[path]

    def _load(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self._rules, self._compiled, self._policy, self._mtime = [], [], [], None
            return
        if mtime == self._mtime:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            raw, raw_policy = data.get("rules", []), data.get("policy", [])
        except (OSError, ValueError, AttributeError):
            raw, raw_policy = [], []
        policy = []
        for r in raw_policy if isinstance(raw_policy, list) else []:
            try:
                pr = PolicyRule(**{k: r[k] for k in PolicyRule.__dataclass_fields__ if k in r})
                ok = validate_policy(pr)
            except (TypeError, KeyError, ValueError):
                continue
            if ok:                                   # tampered policy entries are dropped as well
                policy.append(pr)
        self._policy = policy
        rules = []
        for r in raw:
            try:
                rule = LearnedRule(**{k: r[k] for k in LearnedRule.__dataclass_fields__ if k in r})
            except TypeError:
                continue
            if validate(rule):                       # a hand-edited / tampered file never injects values
                rules.append(rule)
        self._rules = rules
        self._compiled = [(r, re.compile(r"(?<![^\W_])" + r"\s*".join(re.escape(w) for w in r.label.split())
                                         + r"(?![^\W_])")) for r in rules]
        self._mtime = mtime

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 2, "rules": [asdict(r) for r in self._rules],
                                   "policy": [asdict(r) for r in self._policy]}, indent=1,
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)
        self._mtime = None
        self._load()

    def rules(self) -> list[LearnedRule]:
        with self._lock:
            self._load()
            return list(self._rules)

    def patterns(self) -> list[tuple[LearnedRule, re.Pattern]]:
        with self._lock:
            self._load()
            return list(self._compiled)

    def add(self, rule: LearnedRule) -> LearnedRule:
        if not validate(rule):
            raise ValueError("rule rejected by the privacy validator")
        with self._lock:
            self._load()
            same = next((r for r in self._rules if r.label == rule.label and r.relation == rule.relation), None)
            if same:
                same.hits += 1
                if same.shape == "UNKNOWN":
                    same.shape = rule.shape
                rule = same
            else:
                self._rules.append(rule)
            self._save()
            return rule

    def policy(self) -> list[PolicyRule]:
        with self._lock:
            self._load()
            return list(self._policy)

    def add_policy(self, rule: PolicyRule) -> PolicyRule:
        if not validate_policy(rule):
            raise PolicyError("rule rejected by the privacy validator")
        with self._lock:
            self._load()
            if rule.type == "threshold":             # one value per threshold: the newest wins
                self._policy = [r for r in self._policy if not (r.type == "threshold" and r.kind == rule.kind)]
                self._policy.append(rule)
            else:
                key = (rule.type, rule.kind, rule.label, rule.match, rule.text.lower())
                same = next((r for r in self._policy if (r.type, r.kind, r.label, r.match, r.text.lower()) == key),
                            None)
                if same:
                    same.hits += 1
                    rule = same
                else:
                    self._policy.append(rule)
            self._save()
            return rule

    def threshold(self, name: str, default: float) -> float:
        r = next((r for r in self.policy() if r.type == "threshold" and r.kind == name), None)
        return r.value if r else default

    def delete(self, rule_id: str) -> bool:
        with self._lock:
            self._load()
            n = len(self._rules) + len(self._policy)
            self._rules = [r for r in self._rules if r.id != rule_id]
            self._policy = [r for r in self._policy if r.id != rule_id]
            if len(self._rules) + len(self._policy) == n:
                return False
            self._save()
            return True

    def clear(self) -> int:
        with self._lock:
            self._load()
            n = len(self._rules) + len(self._policy)
            self._rules, self._policy = [], []
            self._save()
            return n


def is_builtin_label(label: str) -> bool:
    """True when the universal lexicon already knows this label (learning it adds nothing)."""
    return any(rx.search(label) for _k, rx, _s in LABELS)
