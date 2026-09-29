"""References coming back: validate a JSONL answer, run an annotator command, and collect a round into the store.

An answer line is `{"id", "reference", "uncertain": [...], "source", "notes"}`. A batch is refused whole, with
the file and line, when a line is not JSON, lacks an id or a reference, names a take outside its packet, repeats
an id, or leaves a `[?` mark unclosed. Annotators' answers go to `refs/batch-N.jsonl`, the reviewer's to
`review/reviewer.jsonl`; an optional `resolutions.jsonl` (`{"id", "reference", "note"}`) replaces a reference
once a disagreement is settled.

`collect` writes every annotated take's reference as a label row (labels.jsonl) with tier `reviewed` and convention
rubric-v1, its round and batch, the round's agreement, and whether that take was itself in the reviewer's subset,
then resolves those takes' `reference` view. A take whose stored
reference is the speaker's own label keeps it. A pre-send edit (tier `edit`) is evidence, not a full label: the
speaker fixed some spans and left others, so a reviewed reference replaces it, and the sent text stays in the
take's `context`, where the packets show it.
"""
import json
import subprocess
from pathlib import Path

from .. import dataset as D
from .. import labels as L
from .. import record
from ..score import UNCERTAIN
from . import CONVENTION, CalibrationError, load_sample, round_dir, write_private

KEEP_TIERS = ("label",)  # a label outranks an annotator; a pre-send edit does not


def check_marks(text):
    """None, or what is wrong with the text's [?a|b] marks."""
    rest = UNCERTAIN.sub("", text)
    if "[?" in rest:
        return "an unclosed or malformed [? mark"
    return None


def parse(path, ids=None, text=None):
    """[answer rows] from a JSONL file (or its text), refusing the whole batch on the first bad line."""
    path = Path(path)
    text = path.read_text(encoding="utf-8") if text is None else text
    out, seen = [], {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{n}"
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            raise CalibrationError(f"{where}: not JSON: {e}") from None
        if not isinstance(r, dict) or not isinstance(r.get("id"), str):
            raise CalibrationError(f"{where}: a line needs an id")
        rid = r["id"]
        if not isinstance(r.get("reference"), str) or not r["reference"].strip():
            raise CalibrationError(f"{where}: take {rid}: no reference")
        if ids is not None and rid not in ids:
            raise CalibrationError(f"{where}: take {rid} is not in this packet")
        if rid in seen:
            raise CalibrationError(f"{where}: take {rid} again (first at line {seen[rid]})")
        bad = check_marks(r["reference"])
        if bad:
            raise CalibrationError(f"{where}: take {rid}: {bad}")
        seen[rid] = n
        out.append(r)
    return out


def annotate(data_root, cfg, name, review=False, run=subprocess.run):
    """Run the profile's annotator.command on every packet that has no answer yet. Returns {packet: takes}."""
    cmd = cfg["annotator"]["command"]
    if not cmd:
        raise CalibrationError("calibrate annotate: set [annotator] command in the profile, or write the answers "
                               "by hand into the round's refs/ and review/ folders")
    rd = round_dir(data_root, name)
    sample = load_sample(rd)
    jobs = []
    if review:
        jobs.append(("review", {s["id"] for s in sample if s["review"]}, rd / "review" / "reviewer.jsonl"))
    else:
        for b in sorted({s["batch"] for s in sample}, key=lambda b: int(b.split("-")[1])):
            jobs.append((b, {s["id"] for s in sample if s["batch"] == b}, rd / "refs" / f"{b}.jsonl"))
    done = {}
    for pk, ids, dest in jobs:
        if dest.exists():
            continue
        src = rd / "packets" / f"{pk}.md"
        if not src.exists():
            raise CalibrationError(f"calibrate annotate: no packet {src} (run `calibrate packets` first)")
        p = run(cmd, input=src.read_text(encoding="utf-8"), capture_output=True, text=True,
                shell=isinstance(cmd, str))
        if p.returncode != 0:
            raise CalibrationError(f"calibrate annotate: {pk}: the annotator command exited {p.returncode}: "
                                   f"{(p.stderr or '').strip()[:300]}")
        got = parse(dest, ids, p.stdout)
        lost = sorted(ids - {r["id"] for r in got})
        if lost:
            raise CalibrationError(f"calibrate annotate: {pk}: no reference for {', '.join(lost)}")
        write_private(dest, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got))
        done[pk] = len(got)
    return done


def load_refs(rd, sample):
    """{id: answer, with its batch} from every refs/batch-*.jsonl, checked against the sample."""
    ids = {s["id"] for s in sample}
    refs, where = {}, {}
    dups = []
    for f in sorted((Path(rd) / "refs").glob("batch-*.jsonl")):
        for r in parse(f, ids):
            if r["id"] in refs:
                dups.append(f"{r['id']} ({where[r['id']]} and {f.name})")
                continue
            r["batch"] = f.stem
            refs[r["id"]], where[r["id"]] = r, f.name
    if dups:
        raise CalibrationError("calibrate: duplicate reference(s): " + "; ".join(dups))
    return refs


def collect(data_root, name):
    """Merge the round's references into the store. Returns a summary; refuses on duplicates or no agreement."""
    rd = round_dir(data_root, name)
    sample = load_sample(rd)
    refs = load_refs(rd, sample)
    missing = sorted({s["id"] for s in sample} - set(refs))
    agp = rd / "agreement.json"
    if not agp.exists():
        raise CalibrationError("calibrate collect: no agreement yet (run `calibrate agree` first): a reference is "
                               "tier `reviewed` only once a blind reviewer's agreement is measured")
    agreement = json.loads(agp.read_text(encoding="utf-8"))["summary"]
    res = {}
    rp = rd / "resolutions.jsonl"
    if rp.exists():
        for r in parse(rp, {s["id"] for s in sample}):
            res[r["id"]] = r
    reviewed = {s["id"] for s in sample if s["review"]}
    stored = record.load(data_root)
    kept, upd, at = [], [], D.now()
    for rid in sorted(refs):
        cur = (stored.get(rid) or {}).get("reference") or {}
        if cur.get("tier") in KEEP_TIERS and (cur.get("text") or "").strip():
            kept.append(rid)
            continue
        r = refs[rid]
        text, notes = r["reference"], r.get("notes") or ""
        if rid in res:
            text = res[rid]["reference"]
            notes = (notes + " | " if notes else "") + "resolved: " + (res[rid].get("note") or "")
        why = {u.get("span"): u.get("why") for u in r.get("uncertain") or [] if isinstance(u, dict)}
        marks = [{"span": m.group(0), **({"why": why[m.group(0)]} if why.get(m.group(0)) else {})}
                 for m in UNCERTAIN.finditer(text)]
        upd.append(L.label("take", rid, text, "reviewed", convention=CONVENTION, uncertain=marks,
                           provenance={"kind": "annotator", "round": name, "batch": f"{name}/{r['batch']}",
                                       "source": r.get("source") or "annotator", "notes": notes},
                           review={"reviewed": rid in reviewed, "agreement": agreement, "resolved": rid in res},
                           at=at))
    unknown = [u["target"] for u in upd if u["target"] not in stored]
    if unknown:
        raise CalibrationError(f"calibrate collect: take(s) not in the store: {', '.join(unknown)}")
    record.append_labels(data_root, upd)
    got = L.resolve_references(data_root, ids=[u["target"] for u in upd])
    return {"references": len(upd), "kept": kept, "missing": missing, "resolved": len(set(res) & set(refs)),
            "marks": sum(len(u["uncertain"]) for u in upd), "updated": got["written"]}

