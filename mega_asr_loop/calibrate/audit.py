"""`calibrate audit`: a second, independent reference for a systematic subset of a round, and how far the gate's
references sit from it (docs/calibration.md § Audit).

The audit draws AUDIT_TAKES takes of the round's sample by the reviewer's systematic hash, under its own seed, and
writes `audit/packet.md` for a reader who works from evidence the annotators did not use: every output named by its
family and nothing of the conversation, or the audio itself (a listener, by hand). The answers come back as
`audit/refs.jsonl`, from `[annotator] audit_command` or by hand. `--against FILE` takes an existing reference set
instead: any takes of the store, the round's sample or not.

Each audited take's gate reference (its label at tier `reviewed` or above, the plain label) is compared with the
audit reference as `calibrate agree` compares two readers (normalized, the gate reference as side a). dataset.json
`calibration[<round>].audit` stores {round, takes, ref_error, ci, mode, evidence, lean, partial, refs, against, …}:
`ref_error` is the gate references' distance from the audit's (micro, with a bootstrap 95 % CI over takes), a
measure of the references' quality and never a tie band; `evidence` says what the audit reader used and `lean`
which engine the gate references lean towards when known (`base` when their annotators saw the base model's raw
text). `verify` reads `refs` for its sign check. Fewer than PARTIAL_BELOW compared takes store `partial: true`.
"""
import json
import subprocess
from pathlib import Path

from .. import dataset as D
from .. import labels as L
from .. import record
from ..backing import output_family
from ..score import paired_bootstrap
from . import CalibrationError, load_sample, read_jsonl, round_dir, tag, write_private
from . import packets
from .refs import parse
from .review import compare
from .sample import rank, systematic

AUDIT_TAKES = 40
PARTIAL_BELOW = 30
FLOOR = "reviewed"
MODE = "normalized"


def draw(sample, seed):
    """AUDIT_TAKES take ids of the round's sample, a systematic draw by the reviewer's hash under `<seed>:audit`."""
    s = f"{seed}:audit"
    return sorted(x["id"] for x in systematic(sample, AUDIT_TAKES, lambda x: rank(s, x["id"]), s))


def gate_references(data_root, ids):
    """{take id: text} of each take's label at tier `reviewed` or above (the plain label, no pass)."""
    by = L.by_target(record.load_labels(data_root), unit="take")
    out = {}
    for i in ids:
        lab = L.resolve(by.get(i, []), FLOOR)
        if lab is not None and lab["text"].strip():
            out[i] = lab["text"]
    return out


def audit_evidence(row, families):
    """A take's evidence for the audit reader: its outputs, each named by family; no context, no label."""
    e = packets.evidence(row)
    outs = [o for o in row.get("outputs", []) if not o.get("error")
            and ((o.get("text") or "").strip() or (o.get("text_raw") or "").strip())]
    for shown, o in zip(e["outputs"], outs):
        shown["family"] = output_family(families, o)
        shown["delivered"] = False
    return {**e, "label": None, "linked": False, "target": None}


def prepare(data_root, cfg, name, run=subprocess.run):
    """Draw the audit subset and write its packet (once each); run `audit_command` when set and no answers exist.
    Returns (ids, answers path, packet path, ran)."""
    rd = round_dir(data_root, name)
    ad = rd / "audit"
    sp = ad / "sample.jsonl"
    if sp.exists():
        ids = [r["id"] for r in read_jsonl(sp)]
    else:
        ids = draw(load_sample(rd), cfg["calibrate"]["seed"])
        write_private(sp, "".join(json.dumps({"id": i}) + "\n" for i in ids))
    pk = ad / "packet.md"
    if not pk.exists():
        rows = record.load(data_root)
        missing = [i for i in ids if i not in rows]
        if missing:
            raise CalibrationError(f"calibrate audit: take(s) not in the store: {', '.join(missing)}")
        fams = cfg.get("families") or {}
        write_private(pk, packets.packet("auditor", cfg, [audit_evidence(rows[i], fams) for i in ids], "Audit packet"))
    ans = ad / "refs.jsonl"
    cmd = cfg["annotator"].get("audit_command")
    ran = False
    if not ans.exists() and cmd:
        p = run(cmd, input=pk.read_text(encoding="utf-8"), capture_output=True, text=True, shell=isinstance(cmd, str))
        if p.returncode != 0:
            raise CalibrationError(f"calibrate audit: the audit command exited {p.returncode}: "
                                   f"{(p.stderr or '').strip()[:300]}")
        got = parse(ans, set(ids), p.stdout)
        write_private(ans, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got))
        ran = True
    return ids, ans, pk, ran


def run(data_root, cfg, name, against=None, evidence=None, lean=None, run=subprocess.run):
    """`calibrate audit`. Returns the stored audit, or {"waiting": packet, "takes": n} while no answers exist."""
    data_root = Path(data_root)
    ad = round_dir(data_root, name) / "audit"
    if against:
        answers = parse(Path(against))
        write_private(ad / "refs.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in answers))
        asked = [r["id"] for r in answers]
        ev = evidence or "a supplied reference set"
    else:
        asked, ans, pk, ran = prepare(data_root, cfg, name, run)
        if not ans.exists():
            return {"waiting": str(pk), "takes": len(asked), "answers": str(ans)}
        answers = parse(ans, set(asked))
        ev = evidence or ("the audit command, from every family's outputs" if ran or cfg["annotator"].get(
            "audit_command") else "by hand")
    B = {r["id"]: r["reference"] for r in answers}
    A = gate_references(data_root, list(B))
    takes = record.load(data_root)
    rows, summ = compare(A, B, {i: tag((takes.get(i) or {}).get("split")) for i in A})
    lo, hi = paired_bootstrap([r["ref_n"] for r in rows], [0] * len(rows), [r["dist_n"] for r in rows])
    audit = {"round": name, "takes": [r["id"] for r in rows], "ref_error": summ.get("distance_micro"),
             "ci": [round(lo, 6), round(hi, 6)], "mode": MODE, "evidence": ev, "lean": lean or "unknown",
             "partial": len(rows) < PARTIAL_BELOW, "refs": str((ad / "refs.jsonl").relative_to(data_root)),
             "against": str(against) if against else None,
             "no_gate_reference": sorted(set(B) - set(A)), "unanswered": sorted(set(asked) - set(B)),
             "summary": {k: v for k, v in summ.items() if k != "by_split"}, "at": D.now()}
    write_private(ad / "agreement.json", json.dumps({"audit": audit, "takes": [
        {k: v for k, v in r.items() if k != "spans"} for r in rows]}, ensure_ascii=False, indent=1))
    with record.locked(data_root, D.FILE):
        D.ensure(data_root)
        ds = D.load(data_root)
        ds.setdefault("calibration", {}).setdefault(name, {})["audit"] = audit
        D.write(data_root, ds)
    return audit
