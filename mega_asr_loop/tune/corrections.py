"""tune corrections: mined `mishearing -> intended` rules added to the snapshot's corrections table.

Input: an errors round (`errors collect`). Every span of a dev take whose fix routes include `correction` and that
is a substitution (both sides non-empty) is counted per (output, reference) pair; a pair seen at least `min_count`
times is a proposed rule. Its mishearing is the string as the engine wrote it in its text before any table (lower
case, so the rule matches in any case); its intended text is the named term, else the reference's own spelling.

Each proposed rule then gets the review results/calib-fixes § 3 ran by hand:

- it must not fire on correct text, the run's dev references. A mishearing that is also an ordinary word there is
  tried as a `zh:` rule, which fires only beside Chinese; if that fires too, the rule is dropped;
- on the engine's own dev text, with the whole candidate table against the table without it, it must fire, make at
  least one take better against its reference, and make none worse.

Held-out spans are never read. The candidate table is the snapshot's table unchanged, with the kept rules appended
under comments that carry their counts; `mined.jsonl` lists every pair with its counts and why it was kept or dropped.
The A/B on dev runs through the engine (megavoice reads the candidate table itself) or, for an engine that applies no
table, through the loop's port of megavoice's matcher (post.py).
"""
import json
import re
from collections import Counter, defaultdict

from .. import errors as ER
from .. import gate as G
from .. import post
from ..score import best_guess, score, tokens
from . import TuneError, ab, candidate_dir, dev_base, save_candidate, write


def load_spans(data_root, round_name):
    p = ER.round_dir(data_root, round_name) / "spans-classified.jsonl"
    if not p.exists():
        raise TuneError(f"errors round {round_name}: no classified spans at {p} (`mega-asr-loop errors collect "
                        f"--round {round_name}` writes them)")
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def pairs(spans, heldout, engines=None):
    """{(hyp, ref): [take ids]} of the dev substitution spans routed to a correction."""
    out = defaultdict(list)
    for s in spans:
        if s.get("split") != "dev" or s["id"] in heldout:
            continue
        if "correction" not in (s.get("fix") or []) or (engines and s.get("engine") not in engines):
            continue
        hyp, ref = (s.get("hyp") or "").strip(), (s.get("ref") or "").strip()
        if hyp and ref:
            out[(hyp, ref)].append(s["id"])
    return out


def pattern(span):
    """A span's normalized tokens as a regex over running text: any case, any separator between tokens, ASCII word
    edges where the span starts or ends with a Latin word."""
    toks = tokens(span, "normalized")
    if not toks:
        return None
    p = r"[\W_]*".join(re.escape(t) for t in toks)
    if re.match(r"[0-9A-Za-z_]", toks[0]):
        p = r"(?<![0-9A-Za-z_])" + p
    if re.search(r"[0-9A-Za-z_]$", toks[-1]):
        p += r"(?![0-9A-Za-z_])"
    return re.compile(p, re.IGNORECASE)


def find(pat, texts):
    for t in texts:
        m = pat.search(t or "") if pat else None
        if m:
            return m.group(0)
    return None


def _latin_edge(s):
    return bool(re.match(r"[0-9A-Za-z_]", s) or re.search(r"[0-9A-Za-z_]$", s))


def mine(cfg, run, round_name, name, min_count=2, engines=None, force=False, yes=False, workers=None):
    gate = run.gate()
    g = gate["gate"]
    base_file = run.dir / "vocab" / "corrections.tsv"
    with open(base_file, encoding="utf-8", newline="") as f:  # as megavoice reads it (post.read)
        base_text = f.read()
    try:
        base_rules = post.parse(base_text)
    except post.TableError as e:
        raise TuneError(f"the snapshot's corrections table does not parse ({e}): megavoice ignores such a table "
                        f"whole, so rules added to it would do nothing; fix the table and seal a new run") from None
    spans = load_spans(cfg["profile"]["data"], round_name)
    heldout = set(run.ids("heldout"))
    found = pairs(spans, heldout, engines)
    outputs, rows, eng, _ = dev_base(cfg, run, workers, yes)
    field = "text_raw" if eng.describe(run.base_variant())["applies_corrections"] else "text"
    raw = {i: o.get(field) or "" for i, o in outputs.items()}
    refs = {i: best_guess(r["text"]) for i, r in run.refs().items() if i in set(run.ids("dev"))}
    terms = G.read_terms(run.dir / "vocab" / "terms.txt") if (run.dir / "vocab" / "terms.txt").exists() else []
    norm_terms = {" ".join(tokens(t, "normalized")): t for t in terms}
    have = {(r.frm.lower() if post.folds(r.frm) else r.frm, r.zh) for r in base_rules}

    cands = []
    for (hyp, ref), ids in sorted(found.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        c = {"hyp": hyp, "ref": ref, "count": len(ids), "takes": sorted(set(ids)), "keep": False}
        cands.append(c)
        if len(ids) < min_count:
            c["why"] = f"seen {len(ids)} time(s), under --min-count {min_count}"
            continue
        near = [raw.get(i) for i in ids] + list(raw.values())
        frm = find(pattern(hyp), near)
        to = norm_terms.get(" ".join(tokens(ref, "normalized"))) or find(pattern(ref), [refs.get(i) for i in ids])
        if frm is None:
            c["why"] = "the mishearing is not in the engine's dev text"
            continue
        frm, to = frm.lower(), to or ref
        c.update(mishearing=frm, intended=to)
        if frm == to.lower():
            c["why"] = "the engine's spelling differs from the reference only in case"
            continue
        rule = post.Rule(frm, to)
        if any(rule.apply(t) != t for t in refs.values()):
            z = post.Rule(frm, to, zh=True)
            if not _latin_edge(frm) or any(z.apply(t) != t for t in refs.values()):
                c["why"] = "fires on correct text (a dev reference)"
                continue
            rule = z
        if ((frm if not post.folds(frm) else frm.lower()), rule.zh) in have:
            c["why"] = "already in the table"
            continue
        c.update(rule=rule, zh=rule.zh, keep=True)
    _review([c for c in cands if c["keep"]], base_rules, raw, refs, g["mode"])
    kept = [c for c in cands if c["keep"]]
    if not kept:
        raise TuneError(f"errors round {round_name}: no rule survived the review ({len(cands)} pair(s) proposed; "
                        f"see why in the summary)" + "".join(f"\n  {c['hyp']} -> {c['ref']}: {c.get('why')}"
                                                             for c in cands[:20]))
    d = candidate_dir(cfg, name, force)
    lines = [base_text.rstrip("\n"), "", f"# mega-asr-loop tune corrections: run {run.id}, errors round {round_name}, "
             f"{len(kept)} rule(s) mined from dev spans"]
    for c in kept:
        lines += [f"# {c['count']} span(s) on dev; fires on {c['fires']} dev take(s), {c['better']} better, "
                  f"{c['worse']} worse", c["rule"].line()]
    write(d, "corrections.tsv", "\n".join(lines).lstrip("\n") + "\n")
    write(d, "mined.jsonl", "".join(json.dumps({k: (v.line() if k == "rule" else v) for k, v in c.items()},
                                               ensure_ascii=False) + "\n" for c in cands))
    save_candidate(d, run, "tune corrections", files={"corrections": "corrections.tsv"}, round=round_name,
                   rules=len(kept), min_count=min_count)
    return {"candidate": str(d), "proposed": len(cands), "kept": kept,
            "dropped": Counter(c["why"] for c in cands if not c["keep"]), "ab": ab(cfg, run, name, yes, workers)}


def _review(cands, base_rules, raw, refs, mode, rounds=3):
    """Drop, until nothing changes, every rule that fires on no dev take, helps none, or makes one worse, measured
    with the whole candidate table against the table without that rule."""
    for _ in range(rounds):
        kept = [c for c in cands if c["keep"]]
        full = post.order(base_rules + [c["rule"] for c in kept])
        dropped = False
        for c in kept:
            without = post.order(base_rules + [k["rule"] for k in kept if k is not c])
            fires = better = worse = 0
            for i, text in raw.items():
                a, b = post.apply(full, text), post.apply(without, text)
                if a == b:
                    continue
                fires += 1
                if i in refs:
                    da, db = score(refs[i], a, mode).errors, score(refs[i], b, mode).errors
                    better += da < db
                    worse += da > db
            c.update(fires=fires, better=better, worse=worse)
            why = ("never fires on the engine's dev text" if not fires else
                   f"makes {worse} dev take(s) worse" if worse else "fires but makes no dev take better" if not better
                   else None)
            if why:
                c.update(keep=False, why=why)
                dropped = True
        if not dropped:
            return
