"""The language tag of a take, from its text: zh, en, mixed or none.

Rule `l1` (calib-dataset's): Han characters (CJK Unified Ideographs and Extension A) and ASCII-letter words in
the text; both -> mixed, Han only -> zh, words only -> en, neither -> none. `latin_ratio` is the words' share of
Han characters plus words.

A row is tagged from its reference when it has one. Otherwise each output with text is tagged and the majority
wins, a tie going to the earliest output (recorded before decoded, in row order), because a recognizer can
translate the speech and one text alone can mislead. `source` names what the tag came from.
"""
import re

RULE = "l1"
HAN = re.compile(r"[㐀-䶿一-鿿]")
WORD = re.compile(r"[A-Za-z]+")


def tag_text(text):
    text = text or ""
    han = len(HAN.findall(text))
    words = len(WORD.findall(text))
    tag = "mixed" if han and words else "zh" if han else "en" if words else "none"
    return {"tag": tag, "latin_ratio": round(words / (han + words), 3) if han + words else None}


def tag_row(row):
    """The row's `lang` table: tag, latin_ratio, source, rule."""
    ref = (row.get("reference") or {}).get("text")
    if ref and ref.strip():
        return {**tag_text(ref), "source": "reference", "rule": RULE}
    outs = [o for o in row.get("outputs", []) if (o.get("text") or "").strip() and not o.get("error")]
    outs.sort(key=lambda o: o.get("kind") != "recorded")  # stable: recorded first, row order kept
    if not outs:
        return {"tag": "none", "latin_ratio": None, "source": "no text", "rule": RULE}
    tags = [tag_text(o["text"]) for o in outs]
    if len(outs) == 1:
        return {**tags[0], "source": outs[0].get("engine") or "output", "rule": RULE}
    count = {}
    for t in tags:
        count[t["tag"]] = count.get(t["tag"], 0) + 1
    best = max(count.values())
    win = next(t for t in tags if count[t["tag"]] == best)
    return {**win, "source": f"majority of {len(outs)} outputs", "rule": RULE}
