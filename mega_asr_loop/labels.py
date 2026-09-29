"""Label rows and their resolution (docs/dataset.md § Labels).

A label's id is `<target>:<pass>:<params-hash>:<parent-hash>`. A root label (no pass: a source, an annotator, a
user) has pass `root`, and its last part hashes its content, so the same reference written twice is one row and a
changed one is a new row. A derived label names its pass; `params` holds the pass's flags and the sha256 of every
file it read, and the last part hashes its parent's id: a rerun with the same inputs is a no-op, a changed input a
new row.

`consensus` writes a take's `consensus` label where at least 3 declared families decoded it and every two of them are
within 0.10 of each other (normalized token distance): the text is the output with the smallest summed distance,
and the label's provenance names that output's family, so an export for a model of that family can leave it out.

`resolve` picks, per unit, the strongest root label at or above a tier floor, then walks its `derived_from` chain
through the passes a run names (none by default: the plain label) to the newest leaf, never onto a label below the
floor. The take's `reference` is that walk at floor `consensus`: an `engine` label never becomes a reference.

Every writer of a root label goes through here: a source's label or pre-send edit and its recorded text
(`source_labels`), `calibrate collect`'s reviewed references, an output an export names as its training label
(`output_label`), and `migrate`. An export walks the same way from the tier it names (`for_export`), a take's
derived segment labels included.
"""
import hashlib
import json
from collections import defaultdict

from . import backing as B
from . import dataset as D
from . import record as R
from .score import UNKNOWN, tokens
from .select import distance

TIERS = R.LABEL_TIERS  # weakest first
REFERENCE_FLOOR = "consensus"
RECORDED_LABELS = ("spokenly", "folder")  # source kinds whose recorded text is a label (tier engine)
CONSENSUS_FAMILIES = 3   # voting families a consensus needs
CONSENSUS_MAX = 0.10     # the largest pairwise normalized distance among them
KIND_OF_TIER = {"label": "user", "edit": "user", "reviewed": "annotator", "consensus": "consensus"}


def digest(obj, n=12):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:n]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rank(tier):
    return TIERS.index(tier) if tier in TIERS else -1


CONTENT = ("unit", "text", "uncertain", "tier", "convention", "provenance", "review", "meta")


def label(unit, target, text, tier, convention=None, uncertain=(), provenance=None, review=None, meta=None,
          pass_=None, params=None, parent=None, at=None):
    """A label row with its id. `parent` (a label row or id) makes it a derived row of pass `pass_`."""
    row = {"unit": unit, "target": target, "text": text, "uncertain": list(uncertain), "tier": tier,
           "convention": convention, "provenance": {k: v for k, v in (provenance or {}).items() if v is not None}}
    if review:
        row["review"] = review
    if meta:
        row["meta"] = meta
    pid = parent["id"] if isinstance(parent, dict) else parent
    if pass_ is None and pid is None:
        row["id"] = f"{target}:root:{digest({})}:{digest({k: row.get(k) for k in CONTENT})}"
        row.update({"pass": None, "params": None, "derived_from": []})
    else:
        if not pass_:
            raise R.RecordError(f"a derived label of {target} names its pass")
        tail = digest(pid) if pid else digest({k: row.get(k) for k in CONTENT})
        row["id"] = f"{target}:{pass_}:{digest(params or {})}:{tail}"
        row.update({"pass": pass_, "params": params or {}, "derived_from": [pid] if pid else []})
    row["at"] = at or D.now()
    return row


def resolve(rows, floor=REFERENCE_FLOOR, passes=()):
    """The label of one unit that a run at `floor` reads through `passes`, or None. `rows` are the unit's labels."""
    lo = rank(floor)
    if lo < 0:
        raise R.RecordError(f"tier floor must be one of {', '.join(TIERS)}: {floor!r}")
    ok = lambda r: rank(r.get("tier")) >= lo
    roots = [r for r in rows if not r.get("derived_from") and ok(r)]
    if not roots:
        return None
    root = max(roots, key=lambda r: (rank(r["tier"]), r.get("at") or "", r["id"]))
    return _leaf([root], rows, ok, passes)


def _leaf(start, rows, ok, passes):
    """The newest leaf of the derived rows reachable from `start` through `passes`, never onto a row not `ok`."""
    kids = defaultdict(list)
    for r in rows:
        for p in r.get("derived_from") or []:
            kids[p].append(r)
    passes = set(passes)
    leaves, todo, seen = [], list(start), set()
    while todo:
        node = todo.pop()
        if node["id"] in seen:
            continue
        seen.add(node["id"])
        nxt = [k for k in kids[node["id"]] if k.get("pass") in passes and ok(k)]
        if nxt:
            todo += nxt
        else:
            leaves.append(node)
    return max(leaves, key=lambda r: (r.get("at") or "", r["id"]))


def by_target(labels, unit=None):
    out = defaultdict(list)
    for r in labels.values() if isinstance(labels, dict) else labels:
        if unit is None or r["unit"] == unit:
            out[r["target"]].append(r)
    return out


def reference_view(lab):
    """The take's `reference` table for a resolved label (the fields gates, score and export read)."""
    prov, review, meta = lab.get("provenance") or {}, lab.get("review") or {}, lab.get("meta") or {}
    ref = {"text": lab["text"], "uncertain": lab.get("uncertain") or [], "tier": lab["tier"],
           "convention": lab.get("convention"), "batch": prov.get("batch"), "reviewed": review.get("reviewed", False),
           "agreement": review.get("agreement")}
    for k in ("source", "notes"):
        if prov.get(k) is not None:
            ref[k] = prov[k]
    if review.get("resolved") is not None:
        ref["resolved"] = review["resolved"]
    for k in R.META_KEYS:
        if meta.get(k) is not None:
            ref[k] = meta[k]
    ref["label"] = lab["id"]
    return ref


def resolve_references(data_root, passes=(), ids=None):
    """`labels resolve`: write every take's `reference` view (or those of `ids`) from labels.jsonl at floor consensus
    through `passes`. A take with no label at that floor keeps what it has. Returns {takes, resolved, written, kept}."""
    takes = R.load(data_root)
    groups = by_target(R.load_labels(data_root), unit="take")
    want = set(ids) if ids is not None else None
    upd, kept, resolved = [], [], 0
    for tid, rows in groups.items():
        if want is not None and tid not in want:
            continue
        lab = resolve(rows, REFERENCE_FLOOR, passes) if tid in takes else None
        if lab is None:
            continue
        resolved += 1
        ref = reference_view(lab)
        old = takes[tid].get("reference")
        if R._rank(ref) < R._rank(old):
            kept.append(tid)  # the stored reference is stronger and has no label row; the merge keeps it
        elif ref != old:
            upd.append({"id": tid, "reference": ref})
    merged = R.merge(data_root, upd) if upd else {"updated": 0}
    return {"takes": len(takes), "resolved": resolved, "written": merged["updated"], "kept": kept}


def reference_label(row, at):
    """The label row of a take's `reference` table as a source or a schema-1 store wrote it: a user's label or
    pre-send edit, or an annotator's reference. Its provenance names the source kind when the table names none."""
    ref, kind = row["reference"], (row.get("source") or {}).get("kind")
    tier = ref.get("tier")
    return label("take", row["id"], ref.get("text") or "", tier, convention=ref.get("convention"),
                 uncertain=ref.get("uncertain") or [],
                 provenance={"kind": KIND_OF_TIER.get(tier),
                             "source": ref.get("source") or " ".join(x for x in (kind, tier) if x) or None,
                             "notes": ref.get("notes"), "batch": ref.get("batch")},
                 review={k: ref[k] for k in R.REVIEW_KEYS if k in ref},
                 meta={k: ref[k] for k in R.META_KEYS if k in ref}, at=ref.get("labeled_at") or at)


def recorded_labels(row, at):
    """`engine` labels for the texts a source recorded as its label (Spokenly, a folder's .txt). A text that is
    already the take's `label`-tier reference (a folder read with --labels-are-truth) is that label, not a second."""
    kind = (row.get("source") or {}).get("kind")
    if kind not in RECORDED_LABELS:
        return []
    ref = row.get("reference") or {}
    own = ref.get("text") if ref.get("tier") == "label" else None
    out = []
    for o in row.get("outputs") or []:
        if o.get("kind") != "recorded" or o.get("error") or not (o.get("text") or "").strip() or o["text"] == own:
            continue
        conv = o.get("convention") or "/".join(x for x in (o.get("engine"), o.get("model"), "recorded") if x)
        out.append(label("take", row["id"], o["text"], "engine", convention=conv,
                         provenance={"kind": "user" if o.get("engine") == "user" else "engine",
                                     "engine": o.get("engine"), "model": o.get("model"), "path": o.get("path"),
                                     "config_sha": o.get("config_sha"), "source": f"{kind} recorded"},
                         at=o.get("at") or at))
    return out


def source_labels(row, at):
    """Every label a source's take row carries: its reference table (a user's label or edit) and its recorded
    texts."""
    out = [reference_label(row, at)] if isinstance(row.get("reference"), dict) else []
    return out + recorded_labels(row, at)


def output_convention(o):
    return o.get("convention") or "/".join(x for x in (o["engine"], o.get("model"), o.get("kind"),
                                                       o.get("config_sha")) if x)


def output_label(row, engine, at=None):
    """The `engine` label a run names by an engine's name: that engine's newest output on the take, or None."""
    outs = [o for o in row.get("outputs") or [] if o.get("engine") == engine and not o.get("error")
            and not o.get("postprocessed") and (o.get("text") or "").strip()]
    if not outs:
        return None
    o = outs[-1]
    return label("take", row["id"], o["text"].strip(), "engine", convention=output_convention(o),
                 provenance={"kind": "engine", "engine": o["engine"], "model": o.get("model"), "path": o.get("path"),
                             "config_sha": o.get("config_sha"), "source": f"output {o.get('kind') or 'decoded'}"},
                 at=o.get("at") or at)


def chain(labels, lab):
    """The ids of `lab` and every label it derives from."""
    out, todo = set(), [lab["id"]]
    while todo:
        i = todo.pop()
        if i in out:
            continue
        out.add(i)
        todo += (labels.get(i) or {}).get("derived_from") or []
    return out


def segment_label(rows, take_chain, floor, passes):
    """A segment's own label for an export: the newest derived row of a listed pass that derives from the take's
    resolved label (a slice or a relabel of it), else the segment's own root label at the floor; or None."""
    lo = rank(floor)
    ok = lambda r: rank(r.get("tier")) >= lo
    rows = [r for r in rows if r.get("pass") is None or r["pass"] in set(passes)]  # rows of other passes never apply
    kids = [r for r in rows if r.get("pass") and ok(r) and set(r.get("derived_from") or ()) & take_chain]
    if kids:
        return _leaf(kids, rows, ok, passes)
    return resolve(rows, floor, passes)


def consensus(row, families, at=None):
    """(the take's `consensus` label, None), or (None, why): one output per declared family (its last usable one),
    at least CONSENSUS_FAMILIES of them, every pairwise distance (normalized tokens after the t2s fold, edits over the
    longer length) within CONSENSUS_MAX; the text is the output with the smallest summed distance."""
    per = {}
    for o in row.get("outputs") or []:
        fam = B.output_family(families, o)
        text = o.get("text") if o.get("text") is not None else o.get("text_raw")
        if B.voting(o) and fam != UNKNOWN and (text or "").strip():
            per[fam] = (o, text.strip())
    fams = sorted(per)
    if len(fams) < CONSENSUS_FAMILIES:
        return None, f"fewer than {CONSENSUS_FAMILIES} voting families"
    toks = {f: tokens(B.t2s(per[f][1]), "normalized") for f in fams}
    d = {}
    for i, a in enumerate(fams):
        for b in fams[i + 1:]:
            m = max(len(toks[a]), len(toks[b]))
            d[(a, b)] = d[(b, a)] = distance(toks[a], toks[b]) / m if m else 0.0
    worst = max(d.values())
    if worst > CONSENSUS_MAX:
        return None, f"families disagree by more than {CONSENSUS_MAX}"
    best = min(fams, key=lambda f: (sum(d[(f, g)] for g in fams if g != f), f))
    o, text = per[best]
    return label("take", row["id"], text, "consensus", convention=output_convention(o),
                 provenance={"kind": "consensus", "engine": o.get("engine"), "model": o.get("model"), "family": best,
                             "path": o.get("path"), "config_sha": o.get("config_sha"),
                             "source": "consensus of " + ", ".join(fams),
                             "notes": f"largest pairwise distance {worst:.3f}"}, at=at), None


def write_consensus(cfg, ids=None):
    """`labels consensus`: a consensus label for every take (or `ids`) that has one, then their reference views.
    Returns {takes, labels, added, refused: {why: takes}, written}."""
    root = cfg["profile"]["data"]
    takes = R.load(root)
    want = set(ids) if ids else None
    rows, refused, at = [], defaultdict(int), D.now()
    for row in takes.values():
        if want is not None and row["id"] not in want:
            continue
        lab, why = consensus(row, cfg.get("families") or {}, at)
        if lab is None:
            refused[why] += 1
        else:
            rows.append(lab)
    res = R.append_labels(root, rows) if rows else {"added": 0}
    got = resolve_references(root, ids=[r["target"] for r in rows]) if rows else {"written": 0}
    return {"takes": sum(refused.values()) + len(rows), "labels": len(rows), "added": res["added"],
            "refused": dict(refused), "written": got["written"]}
