"""`calibrate packets`: one markdown packet per annotator batch, and one for the blind reviewer.

A packet is the brief (brief.md: the rubric, the speaker's description from the profile, the known terms from
the profile's vocabulary files) followed by every take of the batch with its evidence: every output (raw, and
after corrections when different, and which one was delivered), the speaker's own label, what they sent and
whether they edited it, and the tail of the turn the take answered. Nothing else about a take goes in: no path,
no device, no audio hash. The reviewer's packet holds the same evidence under the reviewer's brief, and never
anyone's reference.
"""
from importlib import resources
from string import Template

from . import load_sample, round_dir, write_private

ROLE = {
    "annotator": "You are building reference transcripts for takes of one speaker's dictation.",
    "reviewer": ("You are the blind reviewer. Someone else is writing references for these takes; you have not seen "
                 "them and must not look for them. Derive every reference yourself, from the same evidence, under "
                 "the same rules."),
    "auditor": ("You are an independent second reader. Other readers already wrote references for these takes from "
                "the conversation and what the speaker sent; you see neither, and must not look for them. You get "
                "every recognizer's output named by its family (outputs of one family share their mistakes, so "
                "agreement inside a family is one voice, not two). Derive every reference yourself, under the same "
                "rules."),
}


def known_terms(cfg):
    """[(term, note)] from the profile's vocabulary files: terms (`term<TAB>what it is`), then hotwords."""
    out, seen = [], set()
    voc = cfg.get("vocabulary", {})
    for key, tsv in (("terms", True), ("hotwords", False)):
        path = voc.get(key)
        if not path:
            continue
        try:
            lines = open(path, encoding="utf-8").read().splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            term, _, note = line.partition("\t") if tsv else (line, "", "")
            term = term.strip()
            if term and term not in seen:
                seen.add(term)
                out.append((term, note.strip()))
    return out


def brief(role, cfg):
    terms = known_terms(cfg)
    lines = "\n".join(f"- {t}" + (f": {n}" if n else "") for t, n in terms) or "(none named in the profile)"
    text = resources.files(__package__).joinpath("brief.md").read_text(encoding="utf-8")
    return Template(text).substitute(role=ROLE[role], speaker=cfg["speaker"]["description"] or "(not described)",
                                     terms=lines)


def evidence(row, ctx_chars=1200):
    """The fields a packet shows for one take: its own texts and context, nothing about files or devices."""
    ref = row.get("reference") or {}
    ctx = row.get("context") or {}
    link = ctx.get("link") or {}
    outs = []
    for o in row.get("outputs", []):
        if o.get("error") or not ((o.get("text") or "").strip() or (o.get("text_raw") or "").strip()):
            continue
        outs.append({"engine": o.get("engine") or "?", "model": o.get("model"), "kind": o.get("kind"),
                     "raw": o.get("text_raw"), "text": o.get("text"), "delivered": bool(o.get("delivered"))})
    prev = (ctx.get("prev_turn") or "").strip()
    if len(prev) > ctx_chars:
        prev = "…" + prev[-ctx_chars:]
    matched = link.get("status") == "matched" or ctx.get("sent_text") is not None
    return {"id": row["id"], "split": _tag(row.get("split")), "lang": _tag(row.get("lang")),
            "day": (row.get("source") or {}).get("day"), "dur_s": (row.get("audio") or {}).get("dur_s"),
            "flags": [f for f in row.get("flags", []) if f in ("cancelled", "resent", "empty", "mic-test", "overlap")],
            "outputs": outs, "label": ref.get("text") if ref.get("tier") == "label" else None,
            "linked": matched, "sent_text": ctx.get("sent_text") if matched else None,
            "edited": bool(ctx.get("edited")) if matched else None,
            "whole_turn": link.get("whole_turn") if matched else None,
            "prev_turn": prev.replace("\n", " ⏎ ") if matched else None, "target": ctx.get("target")}


def _tag(v):
    return v.get("tag") if isinstance(v, dict) else v


def render(e, n):
    head = f"### {n}. take `{e['id']}` · {e['split']} · {e['day'] or 'undated'} · {e['dur_s']} s · lang {e['lang']}"
    if e["flags"]:
        head += " · flags " + ",".join(e["flags"])
    lines = [head]
    if e["label"]:
        lines.append(f"- **The speaker's own label (authoritative):** {e['label']}")
    for o in e["outputs"]:
        name = o["engine"] + (f" ({o['model']})" if o["model"] else "") + (", delivered" if o["delivered"] else "")
        if o.get("family"):
            name += f", family {o['family']}"
        raw, text = o["raw"], o["text"]
        if raw is not None and raw != text:
            lines.append(f"- {name}, raw: {raw}")
            if text:
                lines.append(f"- {name}, after corrections: {text}")
        else:
            lines.append(f"- {name}: {text if text is not None else raw}")
    if e["linked"]:
        how = "EDITED before sending" if e["edited"] else "sent as delivered"
        whole = ("the take is the whole message" if e["whole_turn"] else "the message held more than this take")
        lines.append(f"- What the speaker sent ({how}; {whole}): {e['sent_text']}")
        lines.append(f"- The turn the take answered (tail): {e['prev_turn']}" if e["prev_turn"]
                     else "- The turn the take answered: (none: the take opened the conversation)")
    elif e["target"]:
        lines.append(f"- Dictated into: {e['target']} (no conversation linked)")
    return "\n".join(lines) + "\n"


def packet(role, cfg, evs, title):
    body = [brief(role, cfg), f"\n# {title}: {len(evs)} takes\n"]
    body += [render(e, i) for i, e in enumerate(evs, 1)]
    return "\n".join(body)


def run(data_root, rows, cfg, name):
    """Write packets/batch-N.md and packets/review.md for the round. Returns {packet name: take count}."""
    rd = round_dir(data_root, name)
    sample = load_sample(rd)
    missing = [s["id"] for s in sample if s["id"] not in rows]
    if missing:
        from . import CalibrationError
        raise CalibrationError(f"calibrate: {len(missing)} sampled take(s) are not in the store: {', '.join(missing)}")
    ctx = cfg["calibrate"]["context_chars"]
    ev = {s["id"]: evidence(rows[s["id"]], ctx) for s in sample}
    out = {}
    batches = sorted({s["batch"] for s in sample}, key=lambda b: int(b.split("-")[1]))
    for b in batches:
        ids = sorted(s["id"] for s in sample if s["batch"] == b)
        write_private(rd / "packets" / f"{b}.md", packet("annotator", cfg, [ev[i] for i in ids],
                                                          f"Annotator packet {b}"))
        out[b] = len(ids)
    rv = sorted(s["id"] for s in sample if s["review"])
    if rv:
        write_private(rd / "packets" / "review.md", packet("reviewer", cfg, [ev[i] for i in rv], "Reviewer packet"))
        out["review"] = len(rv)
    return out
