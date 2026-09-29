"""Predict, then verify: a run is written down and sealed before any of its numbers exist.

`new <run>` writes `runs/<run>/prediction.md` (what each change should move, by how much, by what mechanism, at what
cost) and `gate.toml` (the items and their rules, the engine and its decode path). `seal <run>` snapshots what the
run will be measured on — the held-out and dev take ids, their references with their backing votes, the voting
families' texts and the takes' segment categories, the audit references, copies of the vocabulary files and the
terms list, the engine's config — and hashes all of it into `run.json`. From then on `verify` and every `tune ...
--run` refuse a run that is not sealed, and a sealed file that changes is recorded in `edited_after_seal`, which
keeps the run from ever being complete. docs/predict.md is the user's page.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import socket
from collections import Counter
from importlib import resources
from pathlib import Path
from string import Template

from . import backing as B
from . import dataset as D
from . import engines as E
from . import gate as G
from . import record as R
from .score import Unmeasured
from .engines.base import BASE, Variant, config_sha, file_sha, vocabulary

RUNS = "runs"
PLACEHOLDER = "‹"
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
VOCAB = {"hotwords": "hotwords.txt", "corrections": "corrections.tsv"}
AUDIT = "audit.jsonl"


class RunError(Exception):
    pass


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path):
    return file_sha(str(path))


def _write(path, text, mode=0o600):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, mode)
    os.replace(tmp, path)


class Run:
    """One run directory, `<data>/runs/<id>/`, and its run.json."""

    def __init__(self, cfg, rid):
        if not RUN_ID.fullmatch(rid or ""):
            raise RunError(f"a run id is letters, digits, '.', '_' or '-': {rid!r}")
        self.cfg, self.id = cfg, rid
        self.dir = Path(cfg["profile"]["data"]) / RUNS / rid

    @property
    def exists(self):
        return (self.dir / "run.json").exists()

    def meta(self):
        try:
            return json.loads((self.dir / "run.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise RunError(f"run {self.id}: no such run (mega-asr-loop predict new {self.id})") from None

    def save(self, meta):
        _write(self.dir / "run.json", json.dumps(meta, ensure_ascii=False, indent=1) + "\n")

    def update(self, **kv):
        m = self.meta()
        m.update(kv)
        self.save(m)
        return m

    def sealed_files(self):
        """The files the seal covers, relative to the run dir."""
        out = ["prediction.md", "gate.toml", "snapshot.json", "refs.jsonl"]
        if (self.dir / AUDIT).exists():
            out.append(AUDIT)
        for sub in ("ids", "vocab"):
            d = self.dir / sub
            if d.is_dir():
                out += sorted(f"{sub}/{p.name}" for p in d.iterdir() if p.is_file())
        return out

    def gate(self):
        return G.load(self.dir / "gate.toml")

    def snapshot(self):
        return json.loads((self.dir / "snapshot.json").read_text(encoding="utf-8"))

    def ids(self, name):
        p = self.dir / "ids" / f"{name}.txt"
        return [x for x in p.read_text(encoding="utf-8").splitlines() if x] if p.exists() else []

    def refs(self):
        return {r["id"]: r for r in (json.loads(x) for x in (self.dir / "refs.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip())}

    def audit_refs(self):
        """{id: text} of the sealed audit references (empty without an audit)."""
        p = self.dir / AUDIT
        if not p.exists():
            return {}
        return {r["id"]: r["reference"] for r in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()
                                                  if x.strip())}

    def base_variant(self):
        """The base as sealed: the engine's own settings with the snapshot's copies of the vocabulary files."""
        return Variant("base", {}, {k: str(self.dir / "vocab" / f) for k, f in VOCAB.items()})


# --- which takes a gate scores -------------------------------------------------------------------------------------

def _tag(v):
    return (v.get("tag") if isinstance(v, dict) else v) or None


def eligible(row, tier):
    """A take a gate can score: a readable 16 kHz WAV, not cancelled, a reference at or above tier."""
    ref = row.get("reference") or {}
    audio = row.get("audio") or {}
    return bool((ref.get("text") or "").strip()) and ref.get("tier") in G.TIERS \
        and G.TIERS.index(ref["tier"]) >= G.TIERS.index(tier) and bool((row.get("source") or {}).get("wav")) \
        and bool(audio.get("sha256")) and not audio.get("error") and "cancelled" not in (row.get("flags") or [])


def gate_takes(rows, tier):
    """{split: [id]} of the takes a gate can score, by their split."""
    out = {"heldout": [], "dev": []}
    for r in rows:
        sp = _tag(r.get("split"))
        if sp in out and eligible(r, tier):
            out[sp].append(r["id"])
    return out


def _hours(rows, ids):
    return sum(((rows[i].get("audio") or {}).get("dur_s") or 0) for i in ids) / 3600


# --- the engine's decode path and vocabulary -----------------------------------------------------------------------

def decode_path(eng, variant=BASE):
    """What decides how the engine decodes, as gate.toml [decode] records it."""
    d = eng.describe(variant)
    out = {k: d[k] for k in ("model", "cloud", "hotwords", "whole_window", "applies_corrections")}
    if eng.kind == "megavoice":
        out["whole_max_s"] = float(eng.whole_max(eng.effective(variant)))
    elif eng.kind == "funasr-cli":
        out["whole_max_s"] = float(eng.whole_max())
    return out


def live_vocabulary(cfg, eng):
    """The vocabulary files the engine reads today: {hotwords, corrections} -> path or None."""
    return eng.vocab(BASE) if hasattr(eng, "vocab") else vocabulary(cfg, BASE)


def engine_for(cfg, name):
    eng = E.get(cfg, name)
    if eng.kind == "recorded":
        raise RunError(f"engine {name}: a recorded engine decodes nothing, so it cannot hold a candidate; name a "
                       f"decoding engine")
    return eng


# --- label convention (decision 13) --------------------------------------------------------------------------------

def label_conventions(labels):
    """{convention: rows} of a tune's training labels: the export dir's export.json."""
    p = Path(labels) / "export.json"
    try:
        return dict(json.loads(p.read_text(encoding="utf-8"))["conventions"])
    except (OSError, ValueError, KeyError) as e:
        raise RunError(f"labels {labels}: no readable export.json with conventions ({e})") from None


def convention_note(refs, labels):
    """(markdown line, warning or None): the training labels' convention against the gate references'."""
    rs = ", ".join(f"`{k}` ({v})" for k, v in sorted(refs.items())) or "none"
    if labels is None:
        return f"No training labels (`gate.labels` is empty). The gate's references: {rs}.", None
    ls = ", ".join(f"`{k}` ({v})" for k, v in sorted(labels.items())) or "none"
    if set(labels) <= set(refs):
        return f"Training labels {ls}; the gate's references {rs}: the same convention.", None
    warn = (f"the training labels are written in {ls}, the gate's references in {rs}. A checkpoint chosen on the "
            f"labels' own valid set measures agreement with the labels' convention, not with the references "
            f"(decision 13): choose through `verify --dev` instead, and expect the gate to see the gap.")
    return f"**Warning:** {warn}", warn


# --- gate.toml ------------------------------------------------------------------------------------------------------

def _tv(v):
    return json.dumps(v, ensure_ascii=False)


def gate_toml(engine, decode, terms, labels, langs=G.LANGS, chunked=False, voting=False):
    """chunked: the held-out takes include takes over whole_max (the chunk-forced item); voting: the run has 2 or more
    voting families on most held-out references (the decode-events item, which needs backed runs)."""
    items = []
    if terms:
        items.append(("term hit rate", "terms", "min_delta", 5.0))
    items += [("overall error rate", "rate", "max_delta", 0.0),
              ("content-token deletions", "content_deletions", "max_ratio", 1.1)]
    items += [(f"{lg} error rate", f"rate@{lg}", "max_delta", 0.5) for lg in G.LANGS if lg in langs]
    if chunked:
        items.append(("forced-cut content deletions", "content_deletions@chunk-forced", "max_ratio", 1.1))
        if voting:
            items.append(("decode events", "decode_events", "max_delta", 0.0))
    items += [("latency p50", "latency_p50", "max_ratio", 1.1), ("latency p90", "latency_p90", "max_ratio", 1.1)]
    out = [
        "# The gate of this run, sealed with prediction.md by `mega-asr-loop predict seal`: fixed before any number",
        "# of the run is read. Items are decision 21/32's: every one must pass. docs/predict.md has the grammar.",
        "",
        "[gate]",
        f"engine = {_tv(engine)}          # base and candidate decode through this engine",
        'tier = "reviewed"         # the weakest reference tier scored',
        'mode = "folded"           # disfluency folding + numeral normalization (decision 21); verbatim is beside it',
        'field = "text"            # the delivered text, after the engine\'s corrections',
        f"terms = {_tv(terms)}   # named terms, first column; \"\" = no term items",
        "ordinary = []             # terms that are ordinary words: `names` leaves them out",
        f"labels = {_tv(labels)}   # the tune's training labels (an export dir), for the convention check",
        "resamples = 10000         # paired bootstrap draws for each CI",
        'tie = "on"                # the sensitivity verdict judges rate items (decision 7); "off" = charged values only',
        'audit = ""                # the calibration round whose audit the seal copies; "" = the newest that covers',
        "exclude_families = []     # families that never vote for this run (the training labels' engine, say)",
        "",
        "[decode]                  # the engine's decode path when this gate was written; seal refuses if it moved",
    ]
    out += [f"{k} = {_tv(v)}" for k, v in decode.items()]
    out += ["",
            "# Public sets, once fetched: an ids file each (take ids in the store, one per line).",
            "# [[set]]",
            '# name = "aishell1"',
            '# ids = "~/.local/share/mega-asr-loop/default/sets/aishell1.txt"',
            ""]
    for name, measure, rule, v in items:
        out += ["[[item]]", f"name = {_tv(name)}", f"measure = {_tv(measure)}", f"{rule} = {v}", ""]
    out += ["# [[item]]", '# name = "AISHELL-1"', '# measure = "rate@aishell1"', "# max_delta = 0.5", ""]
    return "\n".join(out)


# --- prediction.md ----------------------------------------------------------------------------------------------------

def parse_prediction(text, sets=()):
    """The rows of § Predicted measurements: [{key, measure, metric, scope, predicted, delta, lo, hi}]. Raises
    RunError for a placeholder left, no rows, a duplicate key, or a row that does not parse."""
    if PLACEHOLDER in text:
        n = text.count(PLACEHOLDER)
        raise RunError(f"prediction.md still holds {n} ‹…› placeholder(s); write the prediction first")
    m = re.search(r"^## Predicted measurements\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise RunError("prediction.md has no '## Predicted measurements' section")
    rows, seen = [], set()
    lines = [x.strip() for x in m.group(1).splitlines() if x.strip().startswith("|")]
    for line in lines[2:]:  # the header and the |---| line
        cells = [c.strip().strip("`").strip() for c in line.strip("|").split("|")]
        if len(cells) != 3:
            raise RunError(f"prediction.md: a predicted row has key | measure | predicted: {line}")
        key, measure, pred = cells
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", key) or key in seen:
            raise RunError(f"prediction.md: key {key!r} is empty, repeated, or not letters, digits, '_', '.', '-'")
        seen.add(key)
        try:
            metric, scope = G.parse_measure(measure, sets)
            delta, lo, hi = G.parse_range(pred)
        except G.GateError as e:
            raise RunError(f"prediction.md: row {key}: {e}") from None
        if delta and metric in G.COSTS:
            raise RunError(f"prediction.md: row {key}: a run cost is predicted as a value, not a delta")
        rows.append({"key": key, "measure": measure, "metric": metric, "scope": scope, "predicted": pred,
                     "delta": delta, "lo": lo, "hi": hi})
    if not rows:
        raise RunError("prediction.md: § Predicted measurements has no rows; a run needs at least one")
    return rows


# --- new, seal, status --------------------------------------------------------------------------------------------

def new(cfg, rid, engine=None, labels=None, force=False):
    run = Run(cfg, rid)
    if run.exists:
        if run.meta().get("seal"):
            raise RunError(f"run {rid} is sealed; a new prediction is a new run")
        if not force:
            raise RunError(f"run {rid} exists; --force rewrites its prediction.md and gate.toml")
    decoding = [n for n, e in cfg["engine"].items() if e["kind"] != "recorded"]
    if engine is None:
        if len(decoding) != 1:
            raise RunError("name the gate's engine with --engine (the profile has "
                           f"{', '.join(decoding) or 'no decoding engine'})")
        engine = decoding[0]
    eng = engine_for(cfg, engine)
    decode = decode_path(eng)
    rows = R.load(cfg["profile"]["data"])
    takes = gate_takes(rows.values(), "reviewed")
    labels = str(Path(labels).expanduser().resolve()) if labels else ""
    refs = Counter(((rows[i].get("reference") or {}).get("convention") or "?") for i in takes["heldout"])
    line, warn = convention_note(dict(refs), label_conventions(labels) if labels else None)
    terms = cfg["vocabulary"]["terms"] if cfg["vocabulary"]["terms"] and os.path.isfile(cfg["vocabulary"]["terms"]) \
        else ""
    run.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    tpl = resources.files(__package__).joinpath("prediction_template.md").read_text(encoding="utf-8")
    _write(run.dir / "prediction.md", Template(tpl).substitute(
        run=rid, engine=engine, decode=", ".join(f"{k} {v}" for k, v in decode.items()),
        heldout=len(takes["heldout"]), heldout_h=f"{_hours(rows, takes['heldout']):.2f}", dev=len(takes["dev"]),
        tier="reviewed", convention=line))
    langs = {_tag(rows[i].get("lang")) for i in takes["heldout"]}
    whole_max = decode.get("whole_max_s") or 60.0
    chunked = any(((rows[i].get("audio") or {}).get("dur_s") or 0) > whole_max for i in takes["heldout"])
    voting = voting_share(cfg, eng, rows, takes["heldout"]) > 0.5
    _write(run.dir / "gate.toml", gate_toml(engine, decode, terms, labels, langs, chunked, voting))
    run.save({"id": rid, "created": _now(), "host": socket.gethostname(), "status": "new", "engine": engine,
              "seal": None, "edited_after_seal": [], "hours_sent": {}, "gpu_minutes": None, "verify": None,
              "ran": []})
    return {"run": str(run.dir), "engine": engine, "heldout": len(takes["heldout"]), "dev": len(takes["dev"]),
            "warning": warn}


def candidate_family(cfg, eng):
    """The family of the gate's engine: both sides decode through it, so it never votes for either."""
    return B.family_of(cfg.get("families") or {}, eng.name, eng.describe(BASE)["model"])


def voting_share(cfg, eng, rows, ids, exclude=()):
    """The share of the takes `ids` whose reference label has votes from 2 or more families that may vote for the
    gate's engine."""
    if not ids:
        return 0.0
    fams = cfg.get("families") or {}
    labels = R.load_labels(cfg["profile"]["data"])
    cand, n = candidate_family(cfg, eng), 0
    for i in ids:
        lab = labels.get((rows[i].get("reference") or {}).get("label") or "")
        if lab and lab.get("votes"):
            try:
                B.mask(fams, lab, cand, exclude)
                n += 1
            except Unmeasured:
                pass
    return n / len(ids)


def _backing_rows(cfg, rows, ids):
    """{id: {label, family, votes, texts}} of the takes' reference labels: the votes when the label's text is the
    reference's, the voting families' texts (for ref-gap insertions) and the label's provenance family."""
    fams = cfg.get("families") or {}
    labels = R.load_labels(cfg["profile"]["data"])
    out = {}
    for i in ids:
        ref = rows[i].get("reference") or {}
        lab = labels.get(ref.get("label") or "")
        if not lab:
            out[i] = {"label": None, "family": None, "votes": None, "texts": {}}
            continue
        same = lab.get("text") == ref.get("text")
        out[i] = {"label": lab["id"], "family": B.label_family(fams, lab),
                  "votes": (lab.get("votes") or None) if same else None,
                  "texts": B.voting_texts(fams, rows[i]) if same and lab.get("votes") else {}}
    return out


def _categories(root, ids):
    """{id: [category]} of each take's live segments."""
    out = {}
    for sg in R.load_segments(root).values():
        if sg.get("take") in ids and not sg.get("superseded"):
            out.setdefault(sg["take"], set()).add(sg["category"])
    return {i: sorted(v) for i, v in out.items()}


def _audit(cfg, gate, ids):
    """(snapshot entry, [answer rows]) of the audit the gate names, or of the newest audit that covers any of ids;
    (None, []) when there is none."""
    root = Path(cfg["profile"]["data"])
    cal = (D.load(root) or {}).get("calibration") or {}
    want = gate["gate"]["audit"]
    audits = [c["audit"] for c in cal.values() if isinstance(c, dict) and c.get("audit")]
    if want:
        a = (cal.get(want) or {}).get("audit")
        if not a:
            raise RunError(f"gate.audit {want!r}: no audit for that round in dataset.json (calibrate audit --round "
                           f"{want})")
    else:
        cover = [a for a in audits if set(a.get("takes") or ()) & set(ids)]
        a = max(cover, key=lambda x: x.get("at") or "") if cover else None
    if not a:
        return None, []
    p = root / a["refs"]
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []
    keep = [{"id": r["id"], "reference": r["reference"]} for r in rows if r["id"] in set(a.get("takes") or ())]
    entry = {k: a.get(k) for k in ("round", "ref_error", "ci", "mode", "evidence", "lean", "partial", "at")}
    entry["takes"] = len(keep)
    return entry, keep


def _differs(a, b):
    return [f"{k} {a.get(k)!r} -> {b.get(k)!r}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def take_snapshot(cfg, run, gate):
    """Write ids/, refs.jsonl, vocab/ and snapshot.json: everything verify measures against."""
    g = gate["gate"]
    rows = R.load(cfg["profile"]["data"])
    takes = gate_takes(rows.values(), g["tier"])
    eligible = set(takes["heldout"]) | set(takes["dev"])
    sets, notes = {}, []
    for s in gate["sets"]:
        p = Path(os.path.expanduser(s["ids"]))
        if not p.is_file():
            raise RunError(f"set {s['name']}: no ids file at {p}")
        want = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        have = [i for i in want if i in rows and eligible(rows[i], g["tier"])]  # whatever its split
        if not have:
            raise RunError(f"set {s['name']}: none of its {len(want)} ids is a take in the store with a reference "
                           f"of tier {g['tier']} or above")
        if len(have) < len(want):
            notes.append(f"set {s['name']}: {len(want) - len(have)} of {len(want)} ids are not scorable takes")
        sets[s["name"]] = have
    in_sets = {i for v in sets.values() for i in v}
    heldout = [i for i in takes["heldout"] if i not in in_sets]
    dev = [i for i in takes["dev"] if i not in in_sets]
    if not heldout:
        raise RunError(f"no held-out take has a reference of tier {g['tier']} or above: nothing to gate on")
    for sub in ("ids", "vocab"):  # an earlier seal attempt's files are not this snapshot's
        shutil.rmtree(run.dir / sub, ignore_errors=True)
    (run.dir / "ids").mkdir(mode=0o700)
    for name, ids in (("heldout", heldout), ("dev", dev), *((f"set-{k}", v) for k, v in sets.items())):
        _write(run.dir / "ids" / f"{name}.txt", "".join(i + "\n" for i in ids))
    refs = []
    order = list(dict.fromkeys([*heldout, *dev, *in_sets]))
    backing, cats = _backing_rows(cfg, rows, order), _categories(cfg["profile"]["data"], set(order))
    for i in order:
        r = rows[i]
        ref = r["reference"]
        refs.append({"id": i, "text": ref["text"], "tier": ref.get("tier"), "convention": ref.get("convention"),
                     "lang": _tag(r.get("lang")), "dur_s": (r.get("audio") or {}).get("dur_s"),
                     "audio_sha": r["audio"]["sha256"], "split": _tag(r.get("split")),
                     "categories": cats.get(i, []), **backing[i]})
    _write(run.dir / "refs.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in refs))
    audit, answers = _audit(cfg, gate, [*heldout, *dev])
    (run.dir / AUDIT).unlink(missing_ok=True)
    if answers:
        _write(run.dir / AUDIT, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in answers))
    eng = engine_for(cfg, g["engine"])
    vd = run.dir / "vocab"
    vd.mkdir(mode=0o700)
    vocab = {}
    for k, src in live_vocabulary(cfg, eng).items():
        dst = vd / VOCAB[k]
        if src and os.path.isfile(src):
            shutil.copyfile(src, dst)
        else:
            dst.write_bytes(b"")  # no file and an empty one decode alike; the empty copy pins "none"
        os.chmod(dst, 0o600)
        vocab[k] = {"from": src if src and os.path.isfile(src) else None, "sha": sha256(dst)}
    if g["terms"]:
        src = os.path.expanduser(g["terms"])
        if not os.path.isfile(src):
            raise RunError(f"gate.terms: no file at {src}")
        shutil.copyfile(src, vd / "terms.txt")
        os.chmod(vd / "terms.txt", 0o600)
        vocab["terms"] = {"from": src, "sha": sha256(vd / "terms.txt")}
    base = run.base_variant()
    live = decode_path(eng, base)
    moved = _differs(gate["decode"], live)
    if moved:
        raise RunError("gate.toml [decode] is not the engine's decode path now (" + "; ".join(moved) + "): the gate "
                       "was written for another path; restore the engine, or rewrite [decode] to the path you mean "
                       "to gate")
    labels = label_conventions(g["labels"]) if g["labels"] else None
    ref_conv = Counter((x["convention"] or "?") for x in refs if x["id"] in set(heldout))
    line, warn = convention_note(dict(ref_conv), labels)
    sel = hashlib.sha256("".join(f"{i}\t{_tag(r.get('split'))}\t{_tag(r.get('selection'))}\n"
                                 for i, r in sorted(rows.items())).encode()).hexdigest()
    rules = (D.load(cfg["profile"]["data"]) or {}).get("rules") or {}
    snap = {"at": _now(), "store": {"takes": len(rows), "split_selection_sha": sel},
            "engine": {"name": g["engine"], "kind": eng.kind, "decode": live, "config_sha": config_sha(
                eng.config(base))},
            "backing": {"families": dict(cfg.get("families") or {}), "candidate_family": candidate_family(cfg, eng),
                        "exclude": list(g["exclude_families"]), "rule": rules.get("backing"),
                        "voted": sum(1 for x in refs if x["votes"])},
            "audit": audit,
            "ids": {k: {"n": len(v), "sha": hashlib.sha256("".join(i + "\n" for i in v).encode()).hexdigest(),
                        "hours": round(_hours(rows, v), 4)}
                    for k, v in (("heldout", heldout), ("dev", dev), *((f"set-{k}", v) for k, v in sets.items()))},
            "references": {"sha": sha256(run.dir / "refs.jsonl"), "conventions": dict(ref_conv)},
            "vocabulary": vocab,
            "labels": {"dir": g["labels"] or None, "conventions": labels, "note": line, "warning": warn},
            "notes": notes}
    _write(run.dir / "snapshot.json", json.dumps(snap, ensure_ascii=False, indent=1) + "\n")
    return snap


def seal(cfg, rid):
    run = Run(cfg, rid)
    meta = run.meta()
    if meta.get("seal"):
        raise RunError(f"run {rid} was sealed at {meta['seal']['at']}; a new prediction is a new run")
    try:
        gate = run.gate()
    except G.GateError as e:
        raise RunError(f"gate.toml: {e}") from None
    if gate["gate"]["engine"] not in cfg["engine"]:
        raise RunError(f"gate.engine {gate['gate']['engine']!r} is not an engine of the profile")
    rows = parse_prediction((run.dir / "prediction.md").read_text(encoding="utf-8"), [s["name"] for s in gate["sets"]])
    snap = take_snapshot(cfg, run, gate)
    empty = unmeasurable(run, gate)
    if empty:
        raise RunError("gate items with nothing to measure in the snapshot: " + "; ".join(empty)
                       + " (remove them from gate.toml, or add takes)")
    files = {f: sha256(run.dir / f) for f in run.sealed_files()}
    meta.update(status="sealed", seal={"at": _now(), "files": files}, edited_after_seal=[])
    run.save(meta)
    return {"run": str(run.dir), "predictions": len(rows), "files": len(files), "snapshot": snap}


def unmeasurable(run, gate):
    """Items whose scope holds no sealed take, or whose terms never occur in its references: such an item could
    never be measured, so the run could never complete."""
    refs = run.refs()
    heldout = set(run.ids("heldout"))
    sets = {s["name"]: run.ids(f"set-{s['name']}") for s in gate["sets"]}
    meta = {i: {"lang": r["lang"], "dur_s": r["dur_s"], "main": i in heldout, "categories": r.get("categories")}
            for i, r in refs.items()}
    g = gate["gate"]
    terms = G.term_tokens(G.read_terms(run.dir / "vocab" / "terms.txt"), g["mode"]) if g["terms"] else []
    out = []
    for it in gate["items"]:
        metric, scope = G.parse_measure(it["measure"], list(sets))
        ids = G.in_scope(scope, meta, sets)
        if not ids:
            out.append(f"{it['name']} ({it['measure']}): no take")
        elif metric in ("terms", "names"):
            st = [G.take_stats(refs[i]["text"], refs[i]["text"], None, g["mode"], terms, g["ordinary"]) for i in ids]
            if not sum(x["name_ref" if metric == "names" else "term_ref"] for x in st):
                out.append(f"{it['name']} ({it['measure']}): no named term occurs in its references")
    return out


def check_seal(run):
    """Sealed files whose bytes changed (or that are gone) since the seal: recorded in run.json, for good."""
    meta = run.meta()
    seal_ = meta.get("seal") or {}
    now = {f: sha256(run.dir / f) for f in seal_.get("files", {})}
    now.update({f: sha256(run.dir / f) for f in run.sealed_files() if f not in now})
    changed = sorted(f for f, s in now.items() if s != seal_.get("files", {}).get(f))
    known = {e["file"] for e in meta.get("edited_after_seal", [])}
    fresh = [f for f in changed if f not in known]
    if fresh:
        meta["edited_after_seal"] = meta.get("edited_after_seal", []) + [{"file": f, "found": _now()} for f in fresh]
        if meta.get("status") == "complete":
            meta["status"] = "incomplete"
        run.save(meta)
    return [e["file"] for e in meta.get("edited_after_seal", [])]


def require_sealed(cfg, rid):
    """The guard `verify` and every `tune ... --run` pass first: the run exists and is sealed. Edits since the seal
    are recorded (they do not stop the step; they stop the run from completing)."""
    run = Run(cfg, rid)
    meta = run.meta()
    if not meta.get("seal"):
        raise RunError(f"run {rid}: prediction not sealed; write prediction.md and gate.toml, then "
                       f"`mega-asr-loop predict seal {rid}`")
    check_seal(run)
    return run


def status(cfg, rid):
    run = Run(cfg, rid)
    meta = run.meta()
    edited = check_seal(run) if meta.get("seal") else []
    return {**run.meta(), "edited_after_seal": edited, "dir": str(run.dir)}
