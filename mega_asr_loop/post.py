"""megavoice's corrections table, ported from its Go matcher (mega-asr internal/post/corrections.go, contract I3).

A table is `mishearing<TAB>intended` lines; blank lines and lines starting with `#` are skipped, and any other line
is a rule, a header line included. The rules:

- a mishearing with no upper-case letter matches in any case; one with an upper-case letter only as written;
- a Latin letter, digit or `_` at either end of the mishearing matches only at a word boundary, where "word" is
  ASCII: Chinese text beside it is a boundary (Python's own `\\b` counts a CJK character as a word character, so it
  is not used);
- `zh:` before the mishearing fires the rule only where the nearest non-space character on one side is Han;
- longer mishearings (in UTF-8 bytes) apply first; of two the same length, the exact-case one first;
- every occurrence is replaced, the replacement taken literally.

A table that does not parse corrects nothing, as megavoice skips it. megavoice runs its filler cleanup after the
table; this port is the table alone. tests/fixtures/post/ holds megavoice's own outputs on a fixture table
(tests/make_post_parity.py regenerates them from a mega-asr checkout).
"""
import bisect
import re
import unicodedata
from dataclasses import dataclass

ZH = "zh:"
# Go's unicode.Han (Unicode 15.0.0) and unicode.White_Space, the tables megavoice's build uses.
_HAN = ((0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5), (0x3005, 0x3005), (0x3007, 0x3007), (0x3021, 0x3029),
        (0x3038, 0x303B), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0x16FE2, 0x16FE3),
        (0x16FF0, 0x16FF1), (0x20000, 0x2A6DF), (0x2A700, 0x2B739), (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1),
        (0x2CEB0, 0x2EBE0), (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x323AF))
_HAN_LO = [lo for lo, _ in _HAN]
SPACE = "".join(chr(c) for c in (*range(0x9, 0xE), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029,
                                  0x202F, 0x205F, 0x3000))
_WORD = "0-9A-Za-z_"


class TableError(ValueError):
    pass


def is_han(ch):
    o = ord(ch)
    i = bisect.bisect_right(_HAN_LO, o) - 1
    return i >= 0 and o <= _HAN[i][1]


def _is_word(ch):
    return ch < "\x80" and (ch == "_" or ch.isalnum())


def folds(s):
    """No upper-case letter: the rule matches in any case."""
    return not any(unicodedata.category(c) == "Lu" for c in s)


def _compile(frm):
    p = re.escape(frm)
    if _is_word(frm[0]):
        p = f"(?<![{_WORD}])" + p
    if _is_word(frm[-1]):
        p += f"(?![{_WORD}])"
    return re.compile(p, re.IGNORECASE if folds(frm) else 0)


@dataclass
class Rule:
    frm: str
    to: str
    zh: bool = False

    def __post_init__(self):
        self.re = _compile(self.frm)

    def line(self):
        return f"{ZH if self.zh else ''}{self.frm}\t{self.to}"

    def apply(self, s):
        if not self.zh:
            return self.re.sub(lambda m: self.to, s)
        out, last = [], 0
        for m in self.re.finditer(s):
            if not han_beside(s, m.start(), m.end()):
                continue
            out += [s[last:m.start()], self.to]
            last = m.end()
        if not out:
            return s
        return "".join(out) + s[last:]


def han_beside(s, i, j):
    """Is the nearest non-space character before i or after j Han?"""
    before = s[:i].rstrip(SPACE)
    after = s[j:].lstrip(SPACE)
    return bool(before and is_han(before[-1])) or bool(after and is_han(after[0]))


def parse(text):
    """The rules of a table, in the order megavoice applies them. Raises TableError on a line without a tab or with
    an empty mishearing (megavoice then skips the whole table)."""
    rules = []
    for n, line in enumerate(text.split("\n"), 1):
        line = line.rstrip("\r")
        stripped = line.strip(SPACE)
        if not stripped or stripped.startswith("#"):
            continue
        frm, tab, to = line.partition("\t")
        zh = frm.startswith(ZH)
        frm = frm[len(ZH):] if zh else frm
        if not tab or not frm:
            raise TableError(f"line {n}: want mishearing<TAB>intended, got {line!r}")
        rules.append(Rule(frm, to, zh))
    return order(rules)


def order(rules):
    """megavoice's order: longer mishearings (UTF-8 bytes) first; of two the same length, the exact-case one first;
    otherwise as written."""
    return sorted(rules, key=lambda r: (-len(r.frm.encode()), folds(r.frm)))


def apply(rules, s):
    for r in rules:
        s = r.apply(s)
    return s


def read(path):
    """The rules of the table at path: [] when there is no file or it does not parse, as megavoice treats it."""
    try:
        with open(path, encoding="utf-8", newline="") as f:  # a lone \r stays in its line, as in Go
            return parse(f.read())
    except (OSError, TableError, UnicodeDecodeError):
        return []


def apply_file(path, s):
    return apply(read(path), s) if path else s
