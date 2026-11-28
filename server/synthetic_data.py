"""Mathematically valid synthetic Romanian identity data (shared by the evaluation generator and smart masking).

CNPs carry a correct control digit, IBANs a correct ISO 7064 mod-97 check. Nothing here is derived from a real
value: the masker only uses the *shape* of the original (length, letter/digit pattern, date format, sex digit).
"""
from __future__ import annotations

import random
import re
import unicodedata

from server.pii_detector import cnp_control_digit

BANKS = ["BTRL", "RNCB", "BRDE", "INGB", "RZBR", "CECE"]
STREETS = ["Lalelelor", "Florilor", "Mihai Eminescu", "Stefan cel Mare", "Unirii", "Zorilor", "Teilor",
           "Castanilor", "Primaverii", "Independentei"]
CITIES = [("Suceava", "Suceava"), ("Iasi", "Iasi"), ("Cluj-Napoca", "Cluj"), ("Brasov", "Brasov"),
          ("Bacau", "Bacau"), ("Timisoara", "Timis"), ("Sibiu", "Sibiu"), ("Oradea", "Bihor")]


def ascii_fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def make_cnp(rng: random.Random, sex: str, year: int, month: int, day: int, county_no: int) -> str:
    s = {"M": "1", "F": "2"}[sex] if year < 2000 else {"M": "5", "F": "6"}[sex]
    first12 = f"{s}{year % 100:02d}{month:02d}{day:02d}{county_no:02d}{rng.randint(1, 999):03d}"
    return first12 + cnp_control_digit(first12)


def iban_check(country: str, bban: str) -> str:
    digits = "".join(str(int(ch, 36)) for ch in bban + country + "00")
    return f"{98 - int(digits) % 97:02d}"


def make_iban(rng: random.Random, country: str = "RO", bban_len: int = 20) -> str:
    if country == "RO":
        bban = rng.choice(BANKS) + "".join(rng.choice("0123456789") for _ in range(16))
    else:
        bban = "".join(rng.choice("0123456789") for _ in range(max(8, bban_len)))
    return f"{country}{iban_check(country, bban)}{bban}"


class SyntheticFactory:
    """Consistent fake values per document: the same original value always maps to the same replacement (the
    mapping lives only in memory during the job). Replacements copy the original's SHAPE, never its content."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        try:
            from faker import Faker
            self.fake = Faker("ro_RO")
            self.fake.seed_instance(self.rng.randint(0, 2 ** 31))
        except Exception:                      # Faker missing -> small built-in name lists
            self.fake = None
        self._map: dict[tuple[str, str], str] = {}

    # -------------------------------------------------------------- public
    def replace(self, etype: str, value: str) -> str:
        key = (etype, re.sub(r"\s+", " ", value.strip().upper()))
        if key not in self._map:
            self._map[key] = self._make(etype, value)
        return self._map[key]

    # -------------------------------------------------------------- generators
    def _name(self, original: str) -> str:
        n = max(1, len(original.split()))
        if self.fake:
            parts = [self.fake.last_name()] + [self.fake.first_name() for _ in range(n - 1)]
        else:
            parts = [self.rng.choice(["Ionescu", "Marin", "Stan", "Dobre", "Lazar"])] + \
                [self.rng.choice(["Ana", "Mihai", "Elena", "Radu", "Ioana"]) for _ in range(n - 1)]
        out = " ".join(parts[:n])
        if original.isupper():
            out = ascii_fold(out).upper()
        return out

    def _cnp(self, original: str) -> str:
        d = re.sub(r"\D", "", original)
        sex = "M" if (d[:1] or "1") in "1357" else "F"
        year = self.rng.randint(1962, 1999) if (d[:1] or "1") in "12" else self.rng.randint(2000, 2006)
        return make_cnp(self.rng, sex, year, self.rng.randint(1, 12), self.rng.randint(1, 28), self.rng.randint(1, 40))

    def _iban(self, original: str) -> str:
        compact = re.sub(r"\s", "", original).upper()
        country = compact[:2] if re.match(r"[A-Z]{2}", compact) else "RO"
        out = make_iban(self.rng, country, max(8, len(compact) - 4))
        if " " in original.strip():             # keep the grouping style
            out = " ".join(out[i:i + 4] for i in range(0, len(out), 4))
        return out

    def _same_shape(self, original: str) -> str:
        """Letters -> random letters (same case), digits -> random digits, separators kept."""
        out = []
        for ch in original:
            if ch.isdigit():
                out.append(self.rng.choice("0123456789"))
            elif ch.isalpha():
                c = self.rng.choice("ABCDEFGHJKLMNPRSTUVXZ")
                out.append(c if ch.isupper() else c.lower())
            else:
                out.append(ch)
        return "".join(out)

    def _date(self, original: str) -> str:
        rx = re.compile(r"(\d{1,2})([./\-\s])(\d{1,2})\2(\d{2,4})")
        if not rx.search(original):
            return self._same_shape(original)

        def one(m: re.Match) -> str:                # every date of a range ("01.02.2020-01.02.2030") is replaced
            sep, long_year = m.group(2), len(m.group(4)) == 4
            y = self.rng.randint(1962, 2034) if long_year else self.rng.randint(0, 99)
            d, mo = self.rng.randint(1, 28), self.rng.randint(1, 12)
            y_txt = f"{y:04d}" if long_year else f"{y:02d}"
            return f"{d:0{len(m.group(1))}d}{sep}{mo:0{len(m.group(3))}d}{sep}{y_txt}"
        return rx.sub(one, original)

    def _address(self, original: str) -> str:
        city, county = self.rng.choice(CITIES)
        street = f"Str. {self.rng.choice(STREETS)} nr. {self.rng.randint(1, 120)}"
        if re.search(r"\b(?:jud|mun)\b", original, re.I) or "," in original:
            out = f"{street}, Mun. {city}, jud. {county}"
        else:
            out = street
        return out.upper() if original.isupper() else out

    def _phone(self, original: str) -> str:
        return self._same_shape(original) if re.sub(r"\D", "", original)[:2] != "07" else \
            "07" + self._same_shape(original.strip()[2:])

    def _email(self, original: str) -> str:
        user = ascii_fold(self._name("a b")).lower().replace(" ", ".")
        return f"{user}{self.rng.randint(1, 99)}@example.com"

    def _make(self, etype: str, value: str) -> str:
        if etype == "CNP":
            return self._cnp(value)
        if etype == "IBAN":
            return self._iban(value)
        if etype in ("PERSON_NAME", "PARTY"):
            return self._name(value)
        if etype == "ADDRESS":
            return self._address(value)
        if etype in ("BIRTH_DATE", "ID_DATE"):
            return self._date(value)
        if etype == "EMAIL":
            return self._email(value)
        if etype == "PHONE":
            return self._phone(value)
        return self._same_shape(value)          # ID_SERIES, MRZ, CUSTOM, BIRTH_PLACE ...
