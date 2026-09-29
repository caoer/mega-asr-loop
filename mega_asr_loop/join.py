"""megavoice's `session.Join` (mega-asr `internal/session/join.go`): how the runtime stitches a take's chunk texts.

Chunk texts are trimmed of white space and joined in order: nothing between two chunks when either side is CJK (the
CLI's own join between VAD segments), one space between two Latin or digit sides; an empty chunk is skipped. CJK is
`asr.CJK`: a Han, Hiragana, Katakana or Hangul letter by Unicode script, the CJK symbols block (U+3000–303F) or the
half- and full-width forms (U+FF00–FFEF). tests/fixtures/join/joins.jsonl holds megavoice's own joins
(tests/make_join_fixture.py) and pins this port to them.
"""

# Unicode scripts Han, Hiragana, Katakana and Hangul (Unicode 15, as Go's unicode tables), as inclusive ranges.
_SCRIPTS = (
    # Han
    (0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5), (0x3005, 0x3005), (0x3007, 0x3007), (0x3021, 0x3029),
    (0x3038, 0x303B), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0x16FE2, 0x16FE3),
    (0x16FF0, 0x16FF1), (0x20000, 0x2A6DF), (0x2A700, 0x2B739), (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1),
    (0x2CEB0, 0x2EBE0), (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x323AF),
    # Hiragana
    (0x3041, 0x3096), (0x309D, 0x309F), (0x1B001, 0x1B11F), (0x1B132, 0x1B132), (0x1B150, 0x1B152),
    (0x1F200, 0x1F200),
    # Katakana
    (0x30A1, 0x30FA), (0x30FD, 0x30FF), (0x31F0, 0x31FF), (0x32D0, 0x32FE), (0x3300, 0x3357), (0xFF66, 0xFF6F),
    (0xFF71, 0xFF9D), (0x1AFF0, 0x1AFF3), (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1B000, 0x1B000),
    (0x1B120, 0x1B122), (0x1B155, 0x1B155), (0x1B164, 0x1B167),
    # Hangul
    (0x1100, 0x11FF), (0x302E, 0x302F), (0x3131, 0x318E), (0x3200, 0x321E), (0x3260, 0x327E), (0xA960, 0xA97C),
    (0xAC00, 0xD7A3), (0xD7B0, 0xD7C6), (0xD7CB, 0xD7FB), (0xFFA0, 0xFFBE), (0xFFC2, 0xFFC7), (0xFFCA, 0xFFCF),
    (0xFFD2, 0xFFD7), (0xFFDA, 0xFFDC),
)
# Go's unicode.IsSpace, which strings.TrimSpace trims.
_SPACE = frozenset("\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008"
                   "\u2009\u200a\u2028\u2029\u202f\u205f\u3000")


def cjk(ch):
    """asr.CJK for one character."""
    o = ord(ch)
    if 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF:
        return True
    return any(lo <= o <= hi for lo, hi in _SCRIPTS)


def trim(s):
    """strings.TrimSpace."""
    i, j = 0, len(s)
    while i < j and s[i] in _SPACE:
        i += 1
    while j > i and s[j - 1] in _SPACE:
        j -= 1
    return s[i:j]


def join(parts):
    """session.Join: the chunk texts of one take, in order, as megavoice delivers them."""
    out, last = "", None
    for p in parts:
        p = trim(p or "")
        if not p:
            continue
        if out and not cjk(last) and not cjk(p[0]):
            out += " "
        out += p
        last = p[-1]
    return out
