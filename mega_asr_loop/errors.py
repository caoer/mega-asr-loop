"""Error classes and fix routes: every scored error cut into spans, classified, and reconciled with the score.

`errors packets` scores each output of each take that has a reference (tier `reviewed` or above by default, one
split, one field), cuts the alignment into spans (consecutive non-matching tokens, with context), numbers them and
writes one packet per engine per 220 spans, under the classification brief (errors_brief.md). `errors annotate`
runs the profile's annotator command on each packet; `errors collect` joins the labels `{n, class, fix, note}`
back onto the spans and writes reports/errors.md.

The reconciliation: an engine's spans hold exactly its scored errors (the sum of their token edits equals the
scorer's distance on the same takes, mode and field), and the class table's edits plus the unclassified
remainder equal that distance. A span without a label is reported as unclassified, never dropped. The classes
and routes are calib-errors' (results/calib-errors.md § 4); fillers and punctuation are side counts from the
verbatim score of the raw output, not classes, because the normalized text the spans come from holds neither.

With `[families]` in the profile and votes on the reference label (`backing`), a span whose reference tokens no
voting family heard is `unconfirmed` for that output: the label's mask for the output's family (backing.mask, marks
`u`), each normalized token taking the mark of the folded token it aligns to. `collect` classes such a span
`ref-uncertain` unless the annotator labelled it otherwise; with fewer than 2 voting families nothing is marked.
"""
import json
import re
import subprocess
from collections import Counter, defaultdict
from importlib import resources
from pathlib import Path
from string import Template

from . import backing as B
from . import record as R
from .score import (TIERS, UNCONFIRMED, Tally, Unmeasured, align, best_guess, is_cjk, is_punct, output_label, score,
                    t2s, tokens, uncertain_spans)

# class -> the routes that usually reach it, most promising first (a label without routes gets these)
CLASSES = {
    "term-known": ("correction", "hotword", "context"),
    "term-unknown": ("hotword", "correction", "context", "training"),
    "en-in-zh": ("hotword", "training", "correction", "context"),
    "homophone": ("training", "context", "correction"),
    "mishear": ("training", "setting"),
    "dropped-content": ("training", "setting"),
    "dropped-disfluency": ("setting",),
    "extra-repeat": ("setting",),
    "extra-other": ("training",),
    "number-format": ("correction", "setting", "hotword"),
    "ref-uncertain": ("none",),
    "other": ("none",),
}
ROUTES = ("correction", "hotword", "context", "setting", "training", "none")
PER_PACKET = 220
CONTEXT = 4
DISFLUENCY = {"这个", "那个", "就是", "然后", "的", "呢", "啊", "对", "那", "这", "个", "是", "就", "你", "我", "它", "他",
              "这种", "那种", "什么", "比如说", "比如", "其实", "嗯"}


class ErrorsError(Exception):
    pass


def round_dir(data_root, name):
    return Path(data_root) / "errors" / name


def join(toks):
    """Tokens back to text: no space between CJK characters or around punctuation, one between words."""
    s = ""
    for t in toks:
        if s and not (is_cjk(s[-1]) and is_cjk(t[0])) and not is_punct(t) and not is_punct(s[-1]):
            s += " "
        s += t
    return s


def spans(ops, context=CONTEXT):
    """Consecutive non-match ops of an alignment as spans: ref, hyp, n_ops (token edits), kinds, before, after,
    pos. Every non-match op lands in exactly one span, so the spans' n_ops sum to the clip's errors."""
    out, i = [], 0
    while i < len(ops):
        if ops[i][0] == "=":
            i += 1
            continue
        j = i
        while j < len(ops) and ops[j][0] != "=":
            j += 1
        seg = ops[i:j]
        out.append({"ref": join([o[1] for o in seg if o[1] is not None]),
                    "hyp": join([o[2] for o in seg if o[2] is not None]),
                    "n_ops": len(seg), "kinds": "".join(o[0] for o in seg),
                    "before": join([o[1] for o in ops[max(0, i - context):i] if o[1] is not None]),
                    "after": join([o[1] for o in ops[j:j + context] if o[1] is not None]), "pos": i})
        i = j
    return out


def known_terms(cfg):
    """Lower-cased terms the profile's lists hold: corrections targets, vocabulary terms, hotwords."""
    voc = cfg.get("vocabulary", {})
    out = set()
    for key, col in (("corrections", 1), ("terms", 0), ("hotwords", 0)):
        p = voc.get(key)
        if not p:
            continue
        try:
            lines = Path(p).read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) > col and parts[col].strip():
                out.add(parts[col].strip().lower())
    return out


def suggest(sp, terms, marks=()):
    """A mechanical hint for the classifier (calib-errors' classify_prep rules); '' when none applies."""
    r, h = sp["ref"], sp["hyp"]
    rl, hl = r.lower(), h.lower()
    for a, b in marks:
        alts = {join(tokens(x, "normalized")) for x in (a, b or "")} - {""}
        if any((rl and (x in rl or rl in x)) or (hl and hl in x) for x in alts):
            return "ref-uncertain"
    rt, ht = set(rl.split()), set(hl.split())
    for t in terms:
        if (t in rt or t in ht or (" " in t and (t in rl or t in hl))) and rl != hl:
            return "term-known"
    words = lambda s: re.findall(r"[一-鿿]{1,3}|[a-z0-9]+", s.replace(" ", ""))
    if not r and h:
        if all(w in DISFLUENCY for w in words(hl)) or (sp["before"] and sp["before"].replace(" ", "").endswith(
                hl.replace(" ", ""))):
            return "extra-repeat"
        return "extra-other?"
    if r and not h:
        return "dropped-disfluency" if all(w in DISFLUENCY for w in words(rl)) else "dropped-content?"
    flat = lambda s: s.replace(" ", "").replace("-", "")
    if re.fullmatch(r"[a-z0-9 .\-']+", rl) and re.fullmatch(r"[a-z0-9 .\-']+", hl) and flat(rl) == flat(hl):
        return "number-format"
    if re.fullmatch(r"[0-9 .]+", rl) or re.fullmatch(r"[0-9 .]+", hl):
        return "number-format?"
    if re.search(r"[a-z]", rl) and (re.search(r"[a-z]", hl) or re.search(r"[一-鿿]", h)):
        return "en-in-zh?"
    return ""


def _tag(v):
    return v.get("tag") if isinstance(v, dict) else v


def ref_marks(families, lab, candidate, mode="normalized"):
    """(voters, marks) of reference label `lab` for a candidate of family `candidate`, one mark per `mode` token of
    its text: the b/s/u mark (backing.mask) of the folded token it aligns to, '' where it aligns to none (a filler
    or repeat the folded tokens drop). None when the label has no votes or fewer than 2 families may vote."""
    if not lab.get("votes"):
        return None
    try:
        m = B.mask(families, lab, candidate)
    except Unmeasured:
        return None
    fold = B.label_tokens(lab["text"])
    if len(fold) != len(m["marks"]):  # votes of another text
        return None
    marks, j = [], 0
    for k, _n, _f in align([t2s(t) for t in tokens(best_guess(lab["text"]), mode)], fold):
        if k != "I":
            marks.append(m["marks"][j] if k != "D" else "")
        if k != "D":
            j += 1
    return m["voters"], marks


def _unconfirmed(ops, sp, marks):
    """True when span sp's reference tokens that carry a mark are all unconfirmed (at least one does)."""
    i = sum(1 for o in ops[:sp["pos"]] if o[1] is not None)
    n = sum(1 for o in ops[sp["pos"]:sp["pos"] + sp["n_ops"]] if o[1] is not None)
    got = [x for x in marks[i:i + n] if x]
    return bool(got) and all(x == UNCONFIRMED for x in got)


def extract(rows, field="text", split="dev", min_tier="reviewed", engines=None, terms=(), families=None,
            labels=None):
    """(spans, scored): every span of every output on the takes in scope, numbered from 1 in (engine, take, pos)
    order, and per engine the scorer's own counts on the same pairs: normalized errors and reference tokens, and
    the verbatim side counts (fillers, punctuation) of the raw output. With `families` and the store's `labels`, a
    span carries `unconfirmed`: the voting families none of which heard its reference tokens, else None."""
    floor = TIERS.index(min_tier)
    found, scored = [], defaultdict(lambda: {"takes": 0, "ref": 0, "errors": 0})
    raw = defaultdict(Tally)
    for row in rows:
        ref = row.get("reference") or {}
        text = ref.get("text") or ""
        if not text.strip() or ref.get("tier") not in TIERS or TIERS.index(ref["tier"]) < floor:
            continue
        if split and _tag(row.get("split")) != split:
            continue
        marks = uncertain_spans(text)
        lab = (labels or {}).get(ref.get("label") or "") if families else None
        if lab and lab.get("text") != text:
            lab = None
        for o in row.get("outputs", []):
            label = output_label(o)
            if o.get("error") or o.get(field) is None or (engines and label not in engines):
                continue
            c = score(text, o[field], "normalized")
            bk = ref_marks(families, lab, B.output_family(families, o)) if lab else None
            s = scored[label]
            s["takes"] += 1
            s["ref"] += c.ref
            s["errors"] += c.errors
            if o.get("text_raw") is not None:
                raw[label].add(score(text, o["text_raw"], "verbatim"))
            for sp in spans(c.ops):
                sp.update(id=row["id"], lang=_tag(row.get("lang")), split=_tag(row.get("split")), engine=label,
                          field=field, uncertain=[f"[?{a}|{b}]" if b is not None else f"[?{a}]" for a, b in marks])
                sp["unconfirmed"] = bk[0] if bk and _unconfirmed(c.ops, sp, bk[1]) else None
                sp["auto"] = "ref-uncertain" if sp["unconfirmed"] else suggest(sp, terms, marks)
                found.append(sp)
    found.sort(key=lambda s: (s["engine"], s["id"], s["pos"]))
    for n, sp in enumerate(found, 1):
        sp["n"] = n
    for label, t in raw.items():
        d = t.as_dict()
        scored[label]["raw_verbatim"] = {k: d[k] for k in ("punct_err", "punct_ref", "filler_del", "filler_ins",
                                                             "filler_ref")}
    return found, dict(scored)


def slug(label):
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "engine"


def brief(cfg):
    terms = sorted(known_terms(cfg))
    text = resources.files(__package__).joinpath("errors_brief.md").read_text(encoding="utf-8")
    return Template(text).substitute(terms=", ".join(terms) if terms else "(none named in the profile)")


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)


def packets(data_root, rows, cfg, name, field="text", split="dev", min_tier="reviewed", engines=None):
    """Write spans.jsonl, scored.json and the packets of an errors round. Returns {packet: spans}."""
    rd = round_dir(data_root, name)
    if (rd / "spans.jsonl").exists():
        raise ErrorsError(f"errors: round {name} already has its spans; start another with --round")
    refs = {r["id"]: r["reference"]["text"] for r in rows if (r.get("reference") or {}).get("text")}
    fams = cfg.get("families") or None
    found, scored = extract(rows, field, split, min_tier, engines, known_terms(cfg), fams,
                            R.load_labels(data_root) if fams else None)
    if not scored:
        raise ErrorsError(f"errors: no output to score: no take in split {split or 'any'} has a reference of tier "
                          f"{min_tier} or above (run `calibrate collect` first)")
    _write(rd / "spans.jsonl", "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in found))
    _write(rd / "scored.json", json.dumps({"field": field, "split": split, "tier": min_tier, "mode": "normalized",
                                           "engines": scored}, ensure_ascii=False, indent=1))
    head = brief(cfg)
    out = {}
    for label in sorted(scored):
        es = [s for s in found if s["engine"] == label]
        k = max(1, -(-len(es) // PER_PACKET))
        for p in range(k):
            chunk = es[p * PER_PACKET:(p + 1) * PER_PACKET]
            if not chunk:
                continue
            pk = f"{slug(label)}-{p + 1}"
            lines = [head, f"\n# Spans of {label} ({field}, {split or 'all'} takes), packet {p + 1}/{k}: spans "
                           f"{chunk[0]['n']}–{chunk[-1]['n']}\n",
                     "Each line: span number · 【reference ‖ output】 with context · edit kinds (S substitution, "
                     "D deletion, I insertion) · auto hint · the take's uncertain reference marks · the voting "
                     "families none of which heard the reference's tokens.\n"]
            last = None
            for s in chunk:
                if s["id"] != last:
                    last = s["id"]
                    ref = best_guess(refs.get(s["id"], ""))
                    lines.append(f"\n**take {s['id']}** ({s['lang']}): reference: {ref[:400]}"
                                 f"{'…' if len(ref) > 400 else ''}")
                unc = f" · uncertain: {', '.join(s['uncertain'])}" if s["uncertain"] else ""
                if s.get("unconfirmed"):
                    unc += f" · unconfirmed: none of {', '.join(s['unconfirmed'])} heard the reference here"
                lines.append(f"- {s['n']} · …{s['before']}【{s['ref'] or '∅'} ‖ {s['hyp'] or '∅'}】{s['after']}… · "
                             f"{s['kinds']} · auto: {s['auto'] or '-'}{unc}")
            _write(rd / "packets" / f"{pk}.md", "\n".join(lines) + "\n")
            out[pk] = len(chunk)
    return out


def _routes(v):
    if v is None or v == "":
        return []
    items = v if isinstance(v, list) else str(v).split(",")
    return [x.strip() for x in items if isinstance(x, str) and x.strip()]


def parse_labels(path, ns, text=None):
    """[labels] from a JSONL file (or its text): refused whole, with the line, on a bad class or route, a span
    number outside `ns`, or a repeated number."""
    path = Path(path)
    text = path.read_text(encoding="utf-8") if text is None else text
    out, seen = [], {}
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{i}"
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            raise ErrorsError(f"{where}: not JSON: {e}") from None
        n = r.get("n") if isinstance(r, dict) else None
        if not isinstance(n, int) or isinstance(n, bool):
            raise ErrorsError(f"{where}: a label needs a span number n")
        if n not in ns:
            raise ErrorsError(f"{where}: span {n} is not in this packet")
        if n in seen:
            raise ErrorsError(f"{where}: span {n} again (first at line {seen[n]})")
        if r.get("class") not in CLASSES:
            raise ErrorsError(f"{where}: span {n}: class must be one of {', '.join(CLASSES)}: {r.get('class')!r}")
        bad = [x for x in _routes(r.get("fix")) if x not in ROUTES]
        if bad:
            raise ErrorsError(f"{where}: span {n}: fix route(s) {', '.join(bad)} not in {', '.join(ROUTES)}")
        seen[n] = i
        out.append({"n": n, "class": r["class"], "fix": _routes(r.get("fix")), "note": r.get("note") or ""})
    return out


def _load_spans(rd):
    p = rd / "spans.jsonl"
    if not p.exists():
        raise ErrorsError(f"errors: no spans at {p} (run `errors packets` first)")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def annotate(data_root, cfg, name, run=subprocess.run):
    """Run [annotator] command on every packet without labels yet. Returns {packet: labels}."""
    cmd = cfg["annotator"]["command"]
    if not cmd:
        raise ErrorsError("errors annotate: set [annotator] command in the profile, or write the labels by hand "
                          "into the round's labels/ folder")
    rd = round_dir(data_root, name)
    _load_spans(rd)  # refuses a round that has no spans yet
    done = {}
    for pk in sorted(p.stem for p in (rd / "packets").glob("*.md")):
        dest = rd / "labels" / f"{pk}.jsonl"
        if dest.exists():
            continue
        text = (rd / "packets" / f"{pk}.md").read_text(encoding="utf-8")
        ns = {int(m) for m in re.findall(r"^- (\d+) · ", text, flags=re.M)}
        p = run(cmd, input=text, capture_output=True, text=True, shell=isinstance(cmd, str))
        if p.returncode != 0:
            raise ErrorsError(f"errors annotate: {pk}: the annotator command exited {p.returncode}: "
                              f"{(p.stderr or '').strip()[:300]}")
        got = parse_labels(dest, ns, p.stdout)
        _write(dest, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got))
        done[pk] = len(got)
    return done


def collect(data_root, name):
    """Join the labels onto the spans, reconcile per engine, write spans-classified.jsonl and reports/errors.md.

    Returns {engine: {spans, edits, errors, ref, reconciled, unclassified_spans, unclassified_edits, classes}}."""
    rd = round_dir(data_root, name)
    found = _load_spans(rd)
    meta = json.loads((rd / "scored.json").read_text(encoding="utf-8"))
    ns = {s["n"] for s in found}
    labels, where = {}, {}
    for f in sorted((rd / "labels").glob("*.jsonl")):
        for r in parse_labels(f, ns):
            if r["n"] in labels:
                raise ErrorsError(f"errors: span {r['n']} labelled in both {where[r['n']]} and {f.name}")
            labels[r["n"]], where[r["n"]] = r, f.name
    out = []
    for s in found:
        lb = labels.get(s["n"])
        if not lb and s.get("unconfirmed"):  # no family heard the reference here, and the annotator said nothing
            lb = {"class": "ref-uncertain", "fix": [], "note": "", "backing": True}
        s = dict(s, **({"class": lb["class"], "fix": lb["fix"] or list(CLASSES[lb["class"]]),
                        "fix_default": not lb["fix"], "note": lb["note"], "by_backing": bool(lb.get("backing"))}
                       if lb else {"class": None, "fix": [], "fix_default": False, "note": "", "by_backing": False}))
        out.append(s)
    _write(rd / "spans-classified.jsonl", "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in out))
    summary = {}
    for label, sc in meta["engines"].items():
        es = [s for s in out if s["engine"] == label]
        edits = sum(s["n_ops"] for s in es)
        un = [s for s in es if s["class"] is None]
        classes = {}
        for c in CLASSES:
            cs = [s for s in es if s["class"] == c]
            if not cs:
                continue
            routes = Counter(x for s in cs for x in s["fix"])
            firsts = Counter(s["fix"][0] for s in cs if s["fix"])
            classes[c] = {"spans": len(cs), "edits": sum(s["n_ops"] for s in cs),
                          "routes": dict(routes.most_common()), "first": dict(firsts.most_common()),
                          "defaulted": sum(s["fix_default"] for s in cs),
                          "by_backing": sum(s.get("by_backing", False) for s in cs),
                          "examples": [[r, h, k] for (r, h), k in
                                       Counter((s["ref"], s["hyp"]) for s in cs).most_common(3)]}
        summary[label] = {"spans": len(es), "edits": edits, "errors": sc["errors"], "ref": sc["ref"],
                          "takes": sc["takes"], "reconciled": edits == sc["errors"]
                          and sum(v["edits"] for v in classes.values()) + sum(s["n_ops"] for s in un) == edits,
                          "unclassified_spans": len(un), "unclassified_edits": sum(s["n_ops"] for s in un),
                          "classes": classes, "raw_verbatim": sc.get("raw_verbatim")}
    from .report import errors_md
    _write(Path(data_root) / "reports" / "errors.md", errors_md(name, meta, summary))
    return summary

