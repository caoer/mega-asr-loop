"""Label rows and their resolution (docs/dataset.md § Labels).

A label's id is `<target>:<pass>:<params-hash>:<parent-hash>`. A root label (no pass: a source, an annotator, a
user) has pass `root`, and its last part hashes its content, so the same reference written twice is one row and a
changed one is a new row. A derived label names its pass; `params` holds the pass's flags and the sha256 of every
file it read, and the last part hashes its parent's id: a rerun with the same inputs is a no-op, a changed input a
new row.

`resolve` picks, per unit, the strongest root label at or above a tier floor, then walks its `derived_from` chain
through the passes a run names (none by default: the plain label) to the newest leaf, never onto a label below the
floor. The take's `reference` is that walk at floor `consensus`: an `engine` label never becomes a reference.
"""
import hashlib
import json
from collections import defaultdict

from . import dataset as D
from . import record as R

TIERS = R.LABEL_TIERS  # weakest first
REFERENCE_FLOOR = "consensus"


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
    kids = defaultdict(list)
    for r in rows:
        for p in r.get("derived_from") or []:
            kids[p].append(r)
    passes = set(passes)
    leaves, todo, seen = [], [root], set()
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


def resolve_references(data_root, passes=()):
    """`labels resolve`: write every take's `reference` view from labels.jsonl at floor consensus through `passes`.
    A take with no label at that floor keeps what it has. Returns {takes, resolved, written, kept}."""
    takes = R.load(data_root)
    groups = by_target(R.load_labels(data_root), unit="take")
    upd, kept, resolved = [], [], 0
    for tid, rows in groups.items():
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
