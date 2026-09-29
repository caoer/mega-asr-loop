"""Cross-recognition backing: which independent engine families heard each token of a label (docs/dataset.md
§ Families and backing).

A family is the unit of independence: the profile's `[families]` table names it per engine, or per engine/model for
a source's recorded outputs (the model part may hold * and ? wildcards); an exact engine/model key wins, then the
first matching pattern, then the bare engine. An output no key names is `unknown` and never votes: two Whisper
builds are one family, and an engine nobody declared is no evidence.

`backing` writes on every take label one vote string per family, one character per token of the label: the label's
text and each output's are folded traditional → simplified (a built-in table; `opencc` when it is installed), cut
into `folded` tokens (score.py) and aligned; a token is `1` when an output of the family holds it at its aligned
position (a match), else `0`. A family with several outputs votes once, `1` where any of them holds the token. The
outputs that vote are the base decodes (a candidate variant never vouches), neither failed nor a postprocessed
rewrite; each votes with its raw text, before the engine's corrections (a table the user built from references),
else its text.

The votes are stored once; a comparison derives its own mask (score.backing_mask): the candidate's family, the
reference's provenance family and any family a run names do not vote, and fewer than 2 voters leave it
`unmeasured`. `reports/backing.md` names the voters per candidate family and warns below 3.
"""
import fnmatch
from collections import Counter, defaultdict

from . import dataset as D
from . import record as R
from . import report as P
from .score import TIERS, UNKNOWN, Unmeasured, align, backing_mask, best_guess, ref_gaps, t2s, t2s_fold, tokens

RULE = "backing-v1"
MODE = "folded"          # the gate's default alignment (decision 8): votes line up with the tokens a gate scores
MAX_CELLS = 4_000_000    # label tokens × output tokens: a longer pair is skipped and listed, never aligned
REFERENCE_FLOOR = "reviewed"

_fold = t2s_fold         # (name, function) of the traditional → simplified fold: score.py owns it


def family_of(families, engine, model=None):
    """The family `[families]` names for an engine (and model), or `unknown`."""
    if not engine:
        return UNKNOWN
    families = families or {}
    if model is not None:
        if f"{engine}/{model}" in families:
            return families[f"{engine}/{model}"]
        for key, fam in families.items():
            e, sep, pat = key.partition("/")
            if sep and e == engine and fnmatch.fnmatchcase(model, pat):
                return fam
    return families.get(engine, UNKNOWN)


def output_family(families, o):
    return family_of(families, o.get("engine"), o.get("model"))


def label_family(families, lab):
    """The family a label's text came from, or None: its provenance's `family`, else its engine's declared one."""
    prov = lab.get("provenance") or {}
    if prov.get("family"):
        return prov["family"]
    fam = family_of(families, prov.get("engine"), prov.get("model")) if prov.get("engine") else UNKNOWN
    return None if fam == UNKNOWN else fam


def voting(o):
    """Does this output vote at all (family aside)?"""
    return not o.get("error") and not o.get("postprocessed") and o.get("variant") in (None, "base")


def voting_texts(families, row):
    """{family: [text, …]} of a take's voting outputs, `unknown` left out."""
    out = defaultdict(list)
    for o in row.get("outputs") or []:
        text = o.get("text_raw") if o.get("text_raw") is not None else o.get("text")
        fam = output_family(families, o)
        if voting(o) and text is not None and fam != UNKNOWN:
            out[fam].append(text)
    return dict(out)


def label_tokens(text, mode=MODE):
    return tokens(t2s(best_guess(text)), mode)


class TooLong(Exception):
    pass


def vote(ref, text, mode=MODE, against=None):
    """One output's vote over the reference tokens `ref` (of the label text `against`, whose repeats the output's
    `folded` tokens may collapse): '1' where the alignment matches the token, else '0'."""
    hyp = tokens(t2s(text), mode, None if against is None else t2s(best_guess(against)))
    if len(ref) * len(hyp) > MAX_CELLS:
        raise TooLong(f"{len(ref)} × {len(hyp)} tokens")
    return "".join("1" if k == "=" else "0" for k, _r, _h in align(ref, hyp) if k != "I")


def votes(text, family_texts, mode=MODE):
    """{family: vote string} of a label text against each family's outputs; a family votes once (any output)."""
    ref = label_tokens(text, mode)
    out = {}
    for fam in sorted(family_texts):
        hit = [False] * len(ref)
        for t in family_texts[fam]:
            hit = [a or c == "1" for a, c in zip(hit, vote(ref, t, mode, text))]
        out[fam] = "".join("1" if a else "0" for a in hit)
    return out


def mask(families, lab, candidate=None, exclude=()):
    """The backing of label `lab` for a candidate of family `candidate`: {voters, marks, excluded, warn}. The
    candidate's family, the label's provenance family and `exclude` do not vote; fewer than 2 voters raise
    score.Unmeasured; `warn` is set below 3."""
    ex = sorted({f for f in (candidate, label_family(families, lab), *exclude) if f})
    voters, marks = backing_mask(lab.get("votes") or {}, ex)
    return {"voters": voters, "marks": marks, "excluded": ex, "warn": len(voters) < 3}


def comparison(families, lab, texts, candidate=None, exclude=(), mode=MODE):
    """(marks, gaps, voters) of label `lab` for a candidate of family `candidate`: the mask (mask()) and the ref-gap
    evidence (score.ref_gaps) of the voters' texts, texts being voting_texts() of the label's take. Raises
    score.Unmeasured below 2 voters."""
    m = mask(families, lab, candidate, exclude)
    voters = {f: ts for f, ts in texts.items() if f in m["voters"]}
    return m["marks"], ref_gaps(t2s(best_guess(lab["text"])), voters, mode), m["voters"]


def for_score(families, labels):
    """The `backing` function score.score_store takes: a take's reference label and outputs → (marks, gaps) for an
    output's family, or None when the label has no votes, its text is not the reference's, the mode is not the votes'
    mode, or fewer than 2 families may vote."""
    cache = {}

    def f(row, o, mode):
        ref = row.get("reference") or {}
        lab = labels.get(ref.get("label") or "")
        if mode != MODE or not lab or not lab.get("votes") or lab.get("text") != ref.get("text"):
            return None
        cand = output_family(families, o)
        key = (lab["id"], cand)
        if key not in cache:
            try:
                cache[key] = comparison(families, lab, voting_texts(families, row), cand)[:2]
            except Unmeasured:
                cache[key] = None
        return cache[key]
    return f


def references(takes, labels):
    """{take id: label row} of every take whose reference view is a label at the gate floor or above."""
    lo = TIERS.index(REFERENCE_FLOOR)
    out = {}
    for tid, row in takes.items():
        lab = labels.get((row.get("reference") or {}).get("label") or "")
        if lab and lab.get("tier") in TIERS and TIERS.index(lab["tier"]) >= lo:
            out[tid] = lab
    return out


def run(cfg, ids=None):
    """The `backing` verb: write votes on every take label (or those of `ids`), record the family map and the rule
    in dataset.json, write reports/backing.md. Returns a summary."""
    root = cfg["profile"]["data"]
    fams = cfg.get("families") or {}
    takes, labels = R.load(root), R.load_labels(root)
    want = set(ids) if ids else None
    upd, too_long, voted = [], [], 0
    for lab in labels.values():
        row = takes.get(lab["target"]) if lab["unit"] == "take" else None
        if row is None or (want is not None and lab["target"] not in want) or not label_tokens(lab["text"]):
            continue
        texts = voting_texts(fams, row)
        if not texts:
            continue
        try:
            v = votes(lab["text"], texts)
        except TooLong as e:
            too_long.append(f"{lab['id']} ({e})")
            continue
        voted += 1
        if any((lab.get("votes") or {}).get(f) != s for f, s in v.items()):
            upd.append({**lab, "votes": v})
            labels[lab["id"]] = upd[-1]
    res = R.append_labels(root, upd) if upd else {"updated": 0}
    fold = _fold()[0]
    with R.locked(root, D.FILE):
        D.ensure(root)
        ds = D.load(root)
        rule = {"rule": RULE, "mode": MODE, "t2s": fold}
        if ds.get("families") != fams or ds.get("rules", {}).get("backing") != rule:
            ds["families"] = dict(fams)
            ds.setdefault("rules", {})["backing"] = rule
            D.write(root, ds)
    rep = summary(fams, takes, labels)
    path = P.write_one(root, "backing.md", report(fams, fold, rep, too_long))
    return {"labels": voted, "updated": res["updated"], "too_long": too_long, "report": str(path),
            "unknown": rep["unknown"], "candidates": rep["candidates"]}


def summary(fams, takes, labels):
    """Per family: outputs and takes; `unknown` outputs by engine; per candidate family, over the references:
    measured, unmeasured, the voter sets and the token marks."""
    outs, seen, unknown = Counter(), defaultdict(set), Counter()
    for row in takes.values():
        for o in row.get("outputs") or []:
            if not voting(o):
                continue
            fam = output_family(fams, o)
            if fam == UNKNOWN:
                unknown[o.get("engine") or "?"] += 1
            else:
                outs[fam] += 1
                seen[fam].add(row["id"])
    refs = references(takes, labels)
    cands = {}
    for cand in sorted(outs):
        c = {"references": 0, "unmeasured": 0, "voters": Counter(), "b": 0, "s": 0, "u": 0}
        for lab in refs.values():
            if not lab.get("votes"):
                continue
            c["references"] += 1
            try:
                m = mask(fams, lab, cand)
            except Unmeasured:
                c["unmeasured"] += 1
                continue
            c["voters"][", ".join(m["voters"])] += 1
            for k in "bsu":
                c[k] += m["marks"].count(k)
        c["voters"] = dict(c["voters"])
        cands[cand] = c
    return {"families": {f: {"outputs": outs[f], "takes": len(seen[f])} for f in sorted(outs)},
            "unknown": dict(unknown), "candidates": cands, "references": len(refs)}


def report(fams, fold, s, too_long):
    L = [f"# Backing\n\nRule `{RULE}`: one vote per family and label token, over `{MODE}` tokens after the "
         f"traditional → simplified fold ({fold}). A family votes once however many of its outputs a take has; "
         f"`unknown` never votes.\n"]
    rows = [[f, P._n(v["outputs"]), P._n(v["takes"])] for f, v in s["families"].items()]
    rows += [[f"unknown ({e})", P._n(n), "never votes"] for e, n in sorted(s["unknown"].items())]
    L.append("## Outputs by family\n\n" + (P._table(["family", "outputs", "takes"], rows, ["---", "---:", "---:"])
                                            if rows else "No voting output.") + "\n")
    L.append(f"## Per candidate family\n\nOver the {s['references']} take reference(s) at tier {REFERENCE_FLOOR} or "
             f"above that carry votes. A candidate's own family and each reference's provenance family do not vote; a "
             f"reference with fewer than 2 voters is unmeasured. Tokens: backed (2 or more voters hold it), split "
             f"(1), unconfirmed (none).\n")
    rows, warn = [], []
    for cand, c in s["candidates"].items():
        voters = "; ".join(f"{k} ({n})" for k, n in sorted(c["voters"].items())) or "–"
        rows.append([cand, P._n(c["references"]), P._n(c["unmeasured"]), voters, P._n(c["b"]), P._n(c["s"]),
                     P._n(c["u"])])
        few = sorted(k for k in c["voters"] if len(k.split(", ")) < 3)
        if few:
            warn.append(f"- warning: a {cand} candidate has only 2 voting families on "
                        f"{sum(c['voters'][k] for k in few)} reference(s) ({'; '.join(few)}): backed means both agree")
    L.append(P._table(["candidate family", "references", "unmeasured", "voters (references)", "backed", "split",
                       "unconfirmed"], rows, ["---", "---:", "---:", "---", "---:", "---:", "---:"]) if rows
             else "No family has outputs yet.")
    if warn:
        L.append("\n" + "\n".join(warn))
    if too_long:
        L.append(f"\n## Skipped\n\n{len(too_long)} label(s) too long to align (over {MAX_CELLS:,} cells): "
                 + "; ".join(too_long))
    return "\n".join(L) + "\n"
