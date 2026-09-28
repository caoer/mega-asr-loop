"""tune hotwords: the snapshot's hotwords plus the named terms the engine misses most on dev.

Candidate terms are the run's named terms (gate.terms, sealed) and any lists given with --from (one term per line or
a TSV's first column: recipes/funasr-nano/terms.py's mined list is one). Each is counted on the dev takes: its
occurrences in the references and how many the base's text kept. The candidate keeps every current hotword, since a
term the list already carries may be why it is never missed, then adds the most-missed terms (ties: more
occurrences first) until the list holds `limit` terms, megavoice's cap of 50 by default. A term with a comma is left
out: megavoice's list refuses it. The A/B on dev needs an engine that takes hotwords.
"""
import json

from .. import gate as G
from .. import post
from ..engines.base import read_hotwords
from ..score import _count, best_guess, term_tokens, tokens
from . import TuneError, ab, candidate_dir, dev_base, save_candidate, write


def rank(terms, refs, texts, mode):
    """[(term, missed, occurrences)] over the dev takes, most missed first."""
    out = []
    for t in terms:
        tt = term_tokens(t, mode)
        if not tt:
            continue
        occ = hit = 0
        for i, ref in refs.items():
            n = _count(tokens(best_guess(ref), mode), tt)
            if n:
                occ += n
                hit += min(n, _count(tokens(texts.get(i, ""), mode), tt))
        if occ:
            out.append((t, occ - hit, occ))
    return sorted(out, key=lambda x: (-x[1], -x[2], x[0]))


def build(cfg, run, name, sources=(), limit=50, force=False, yes=False, workers=None):
    gate = run.gate()
    g = gate["gate"]
    outputs, rows, eng, _ = dev_base(cfg, run, workers, yes)
    base = run.base_variant()
    if not eng.describe(base)["hotwords"]:
        raise TuneError(f"engine {g['engine']} takes no hotwords: a hotwords candidate would change nothing")
    current = read_hotwords(base.files["hotwords"], limit=10 ** 6)
    pool = []
    for f in [run.dir / "vocab" / "terms.txt"] * bool(g["terms"]) + list(sources):
        pool += G.read_terms(f)
    seen, terms = {t.lower() for t in current}, []
    for t in pool:
        if t.lower() not in seen and "," not in t:
            seen.add(t.lower())
            terms.append(t)
    table = post.read(base.files["corrections"]) if not eng.describe(base)["applies_corrections"] else None
    texts = {i: post.apply(table, o.get("text") or "") if table else (o.get("text") or "") for i, o in outputs.items()}
    refs = {i: r["text"] for i, r in run.refs().items() if i in set(run.ids("dev"))}
    ranked = rank(terms, refs, texts, g["mode"])
    room = max(0, limit - len(current))
    add = [x for x in ranked if x[1] > 0][:room]
    if not add:
        why = (f"the current list already holds {len(current)} of {limit} terms" if not room else
               "no candidate term is missed on dev" if ranked else "no candidate term occurs in a dev reference")
        raise TuneError(f"nothing to add: {why}")
    d = candidate_dir(cfg, name, force)
    lines = [f"# mega-asr-loop tune hotwords: run {run.id}; {len(current)} kept, {len(add)} added by missed "
             f"occurrences on dev", *current, *(t for t, _, _ in add)]
    write(d, "hotwords.txt", "\n".join(lines) + "\n")
    write(d, "ranked.jsonl", "".join(json.dumps({"term": t, "missed": m, "occurrences": o, "added": (t, m, o) in add},
                                                ensure_ascii=False) + "\n" for t, m, o in ranked))
    save_candidate(d, run, "tune hotwords", files={"hotwords": "hotwords.txt"}, kept=len(current), added=len(add),
                   limit=limit)
    return {"candidate": str(d), "kept": current, "added": add, "ranked": len(ranked),
            "ab": ab(cfg, run, name, yes, workers)}
