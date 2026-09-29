"""The segment step: every take with readable audio cut exactly as megavoice's runtime cuts it (docs/dataset.md).

The cutter is mega-asr's own: `asrbench split -whole` at the user's `take.*` constants. A take of `take.whole_max` or
less is one `whole` segment, trimmed by `audio.TrimBounds` (decoded as one window, `\\twhole`); a longer take is cut
by the live chunker, a pause of `take.chunk_pause` or a forced cut at `take.chunk_max`, and each chunk carries the
reason for both its edges. Nothing here re-implements the chunker or the trim: without an asrbench that has `split
-whole` and `version`, the step refuses.

- **Constants** come from `megavoice config show` when the profile names a megavoice engine (the first one), else
  from DEFAULTS; the chunker's min (3 s) and margin (8 dB) are not megavoice settings and stay fixed.
- **Rule**: `cut.rule` is a short hash of the constants, where they came from (`megavoice` or `defaults`) and the
  chunker version `asrbench version` prints; dataset.json `rules.cut[<rule>]` records it with asrbench's revision
  and `megavoice version`. A changed constant or chunker is a new rule, so new segment ids; the take's segments
  under the old rule become `superseded` and keep their labels.
- **Category** (decision 4): `whole`; `chunk-forced` when either edge is a forced cut (`max`); `tail` for the last
  chunk; else `chunk-pause`.
- A take already cut under the current (rule, audio) is not cut again: a rerun is a no-op.

Segment WAVs are written under `<data>/segments/<rule>/`.
"""
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dataset as D
from . import engines as E
from . import record as R
from .engines.base import BASE, go_duration

DEFAULTS = {"whole_max_s": 60.0, "pause_ms": 1900, "max_s": 30.0, "min_s": 3.0, "margin_db": 8.0}
RATE = 16000
CUTS_COLS = ("chunk", "start", "end", "start_s", "end_s", "len_s", "start_reason", "end_reason", "reason")
BUILD = ("build it from a mega-asr checkout (`go build -o <dir>/ ./cmd/asrbench`) and name it with [segment] "
         "asrbench in the profile, --asrbench, or $MEGA_ASR_ASRBENCH")


class SegmentError(Exception):
    pass


def category(start, end):
    """A segment's category from its two edge reasons."""
    if start == "whole" and end == "whole":
        return "whole"
    if "max" in (start, end):
        return "chunk-forced"
    if end == "tail":
        return "tail"
    return "chunk-pause"


def versions(text):
    """`asrbench version` / `megavoice version` output (`key<TAB>value` lines) as a dict."""
    return dict(ln.split("\t", 1) for ln in text.splitlines() if "\t" in ln)


def constants(cfg):
    """(constants, source, megavoice version or None, notes): the runtime's take.* settings."""
    notes = []
    for name, e in cfg["engine"].items():
        if e["kind"] != "megavoice":
            continue
        eng = E.get(cfg, name)
        try:
            take = eng.effective(BASE).get("take", {})
            ver = subprocess.run([eng.bin(), "version"], capture_output=True, text=True)
        except E.EngineError as x:
            notes.append(f"segment: runtime constants from defaults ({x})")
            break
        c = dict(DEFAULTS)
        for key, k, scale in (("whole_max", "whole_max_s", 1), ("chunk_pause", "pause_ms", 1000),
                              ("chunk_max", "max_s", 1)):
            if key in take:
                v = go_duration(take[key]) * scale
                c[k] = round(v) if k == "pause_ms" else v
        mv = versions(ver.stdout) if ver.returncode == 0 else {}
        if not mv.get("chunker"):
            notes.append(f"segment: engine {name}: `megavoice version` prints no chunker version (a megavoice "
                         f"older than the chunker version)")
        return c, "megavoice", mv or None, notes
    if not notes:
        notes.append("segment: runtime constants from defaults (no megavoice engine in the profile)")
    return dict(DEFAULTS), "defaults", None, notes


def asrbench(cfg, spec=None):
    """(path, `asrbench version` fields) of the asrbench to cut with; refuses one without `version`."""
    spec = spec or cfg.get("segment", {}).get("asrbench") or os.environ.get("MEGA_ASR_ASRBENCH") \
        or shutil.which("asrbench")
    if not spec:
        raise SegmentError(f"segment: needs mega-asr's asrbench to cut takes; {BUILD}")
    p = os.path.expanduser(spec)
    if not (os.path.isfile(p) and os.access(p, os.X_OK)):
        raise SegmentError(f"segment: no asrbench at {p}; {BUILD}")
    got = subprocess.run([p, "version"], capture_output=True, text=True)
    v = versions(got.stdout) if got.returncode == 0 else {}
    if not v.get("chunker"):
        raise SegmentError(f"segment: {p} has no `version` verb, so no `split -whole` either (older than the chunker "
                           f"version); {BUILD}")
    return p, v


def rule_of(consts, source, chunker):
    key = json.dumps({"constants": consts, "from": source, "chunker": str(chunker)}, sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:10]


def resolve(cfg, asrbench_spec=None):
    """Everything a cut needs: {bin, constants, from, chunker, rule, asrbench, megavoice, notes, warnings}."""
    consts, source, mv, notes = constants(cfg)
    b, av = asrbench(cfg, asrbench_spec)
    warnings = []
    if mv and mv.get("chunker") and mv["chunker"] != av["chunker"]:
        warnings.append(f"megavoice's chunker version is {mv['chunker']}, asrbench's {av['chunker']}: the cuts "
                        f"follow asrbench; rebuild both from one mega-asr revision")
    return {"bin": b, "constants": consts, "from": source, "chunker": av["chunker"],
            "rule": rule_of(consts, source, av["chunker"]), "asrbench": av, "megavoice": mv, "notes": notes,
            "warnings": warnings}


def _safe(take):
    return re.sub(r"[^A-Za-z0-9._-]", "_", take) + "-" + hashlib.sha256(take.encode()).hexdigest()[:6]


def split_argv(plan, out, wav):
    c = plan["constants"]
    return [plan["bin"], "split", "-pause", str(c["pause_ms"]), "-max", f"{c['max_s']:g}", "-min", f"{c['min_s']:g}",
            "-margin", f"{c['margin_db']:g}", "-whole", f"{c['whole_max_s']:g}s", str(out), str(wav)]


def read_cuts(path):
    """cuts.tsv rows as dicts; refuses a file without both edge reasons."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t") if lines else []
    if tuple(head[:len(CUTS_COLS)]) != CUTS_COLS:
        raise SegmentError(f"segment: {path}: not the cuts.tsv of `split -whole` (columns {head})")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln.strip()]


def canonical(src, out):
    """src when asrbench reads it (a 44-byte PCM header), else a copy under out with that header and the same
    samples; refuses audio that is not 16 kHz mono 16-bit."""
    with open(src, "rb") as f:
        h = f.read(44)
    if len(h) == 44 and h[:4] == b"RIFF" and h[36:40] == b"data" and struct.unpack("<HHIIHH", h[20:36])[:3] == \
            (1, 1, RATE) and struct.unpack("<H", h[34:36])[0] == 16:
        return src
    try:
        with wave.open(str(src)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
                raise SegmentError(f"segment: {src}: not 16 kHz mono 16-bit")
            pcm = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise SegmentError(f"segment: {src}: unreadable WAV: {e}") from None
    dst = Path(out) / "src" / Path(src).name
    dst.parent.mkdir()
    dst.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, RATE, RATE * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm)
    return dst


def cut(plan, take, data_root):
    """Cut one take (a store row with source.wav and audio.sha256) into segment rows."""
    sha = take["audio"]["sha256"]
    out = Path(data_root) / "segments" / plan["rule"] / f"{_safe(take['id'])}-{sha[:8]}"
    shutil.rmtree(out, ignore_errors=True)  # a cut stopped half way
    out.mkdir(parents=True, mode=0o700)
    wav = canonical(take["source"]["wav"], out)
    p = subprocess.run(split_argv(plan, out, wav), capture_output=True, text=True)
    if wav != take["source"]["wav"]:
        shutil.rmtree(Path(wav).parent)
    if p.returncode:
        raise SegmentError(f"segment: {take['id']}: asrbench split failed: {(p.stderr or p.stdout).strip()[-300:]}")
    rows = []
    for n, c in enumerate(read_cuts(out / "cuts.tsv"), 1):
        start, end = int(c["start"]), int(c["end"])
        wav = out / c["chunk"]
        rows.append({"id": R.segment_id(take["id"], plan["rule"], sha, n), "take": take["id"], "n": n,
                     "start_s": start / RATE, "end_s": end / RATE, "dur_s": (end - start) / RATE,
                     "category": category(c["start_reason"], c["end_reason"]),
                     "origin": {"start": c["start_reason"], "end": c["end_reason"]},
                     "cut": {"rule": plan["rule"], "constants": plan["constants"], "chunker_version": plan["chunker"],
                             "from": plan["from"]},
                     "wav": str(wav), "sha256": hashlib.sha256(wav.read_bytes()).hexdigest()})
    if not rows:
        raise SegmentError(f"segment: {take['id']}: asrbench split wrote no chunk")
    return rows


def cuttable(rows):
    """Takes whose audio the cutter can read without a download: an evicted (dataless) WAV is never read."""
    return [r for r in rows if (r.get("source") or {}).get("wav") and (r.get("audio") or {}).get("sha256")
            and not (r.get("audio") or {}).get("error") and (r.get("audio") or {}).get("resident") is not False
            and os.path.isfile(r["source"]["wav"])]


def _record_rule(data_root, plan):
    with R.locked(data_root, D.FILE):
        ds = D.load(data_root)
        entry = {"constants": plan["constants"], "from": plan["from"], "chunker_version": plan["chunker"],
                 "asrbench": plan["asrbench"], "megavoice": plan["megavoice"]}
        cuts = ds.setdefault("rules", {}).setdefault("cut", {})
        if cuts.get(plan["rule"]) != entry:
            cuts[plan["rule"]] = entry
            D.write(data_root, ds)


def ensure(cfg, rows, plan, workers=8):
    """{take id: its live segments under plan's rule, in order} for rows, cutting the takes that have none.
    Returns (segments by take, summary)."""
    root = cfg["profile"]["data"]
    rows = cuttable(rows)
    stored = R.load_segments(root)
    have = {}
    for s in stored.values():
        if not s.get("superseded") and s["cut"]["rule"] == plan["rule"]:
            have.setdefault((s["take"], s["id"].rsplit("#", 3)[2]), []).append(s)
    todo = [r for r in rows if (r["id"], r["audio"]["sha256"][:8]) not in have]
    new = []
    if todo:
        with ThreadPoolExecutor(max(1, workers)) as ex:
            for got in ex.map(lambda r: cut(plan, r, root), todo):
                new += got
    res = R.merge_segments(root, new) if new else {"added": 0, "superseded": 0}
    if new:
        _record_rule(root, plan)
    for s in new:
        have.setdefault((s["take"], s["id"].rsplit("#", 3)[2]), []).append(s)
    out = {r["id"]: sorted(have[(r["id"], r["audio"]["sha256"][:8])], key=lambda s: s["n"]) for r in rows}
    return out, {"takes": len(rows), "cut": len(todo), "cached": len(rows) - len(todo), "added": res["added"],
                 "superseded": res["superseded"]}


def run(cfg, ids=None, asrbench_spec=None, workers=8):
    """The `segment` verb: cut every take with readable audio (or the ids given). Returns a summary."""
    root = cfg["profile"]["data"]
    takes = R.load(root)
    want = set(ids) if ids else None
    rows = [r for r in takes.values() if want is None or r["id"] in want]
    plan = resolve(cfg, asrbench_spec)
    segs, s = ensure(cfg, rows, plan, workers)
    cats = Counter(x["category"] for ss in segs.values() for x in ss)
    return {**s, "unreadable": len(rows) - s["takes"], "missing": sorted(want - set(takes)) if want else [],
            "rule": plan["rule"], "from": plan["from"], "constants": plan["constants"], "chunker": plan["chunker"],
            "by_category": dict(cats), "notes": plan["notes"], "warnings": plan["warnings"]}
