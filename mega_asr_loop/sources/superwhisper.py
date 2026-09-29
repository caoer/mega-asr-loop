"""Superwhisper's recordings folder: one folder per take, named by its Unix start time, holding `meta.json` and
`output.wav` (16 kHz mono PCM16).

The id is `sw:<folder>`; `recorded_at` and `day` come from the folder name. `meta.json`'s `rawResult` is the
recorded output (engine `superwhisper`, model `modelName`, `mode` = `modeName`, family `whisper`) and the take's one
`engine` label; `result` and `llmResult` are further recorded outputs marked `postprocessed: true` (and named by
`path`), written only when they differ from `rawResult`; `segments` ride on the raw output as `timing`. The device
is `recordingDevice` when it names one, else unknown (the profile's `device_hint` rules apply).

The folder usually sits in iCloud-synced Documents, where a file can be *dataless*: listed with its size, bytes in
iCloud, and any read downloads it. Reading the folder is therefore a stat-only census: a dataless `meta.json` is
counted and not read, a dataless WAV is not measured (`audio.error`, `audio.resident: false`). Residency is derived
on every run (`source.meta_resident`, `audio.resident`), never a flag, since flags only accumulate.
`materialize()` (`inventory --materialize --yes`) reads each file once, copies it under `<data>/audio/sw/<folder>/`
and every later run prefers that copy over the source path; `source.wav` then names the copy.

Flags: `no-audio` (a folder without WAV; its text still lands), `no-meta`, `bad-meta` (not JSON), `empty` (an empty
`rawResult`), `cancelled` (shorter than 0.3 s). An empty folder is counted and skipped.
"""
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import audio_facts, wav_info
from .. import config as C
from .. import labels as L

SF_DATALESS = 0x40000000  # <sys/stat.h>; stat.SF_DATALESS needs Python 3.13
ENGINE = "superwhisper"
FAMILY = "whisper"  # every Superwhisper model is a Whisper build (the example profile's family map)
POST = ("result", "llmResult")
CANCELLED_S = 0.3
COPY_TIMEOUT_S = 300.0
META, WAV = "meta.json", "output.wav"


def dataless(path):
    """True when the file's bytes are not on this disk (an iCloud-evicted file). stat only; never reads."""
    try:
        return bool(getattr(os.stat(path), "st_flags", 0) & SF_DATALESS)
    except OSError:
        return False


def copy_dir(cfg):
    return Path(cfg["profile"]["data"]) / "audio" / "sw"


def when(folder):
    """(day, recorded_at) from an epoch-seconds folder name, local time; (None, None) for any other name."""
    if not folder.isdigit():
        return None, None
    try:
        t = datetime.datetime.fromtimestamp(int(folder)).astimezone()
    except (OverflowError, OSError, ValueError):
        return None, None
    return t.date().isoformat(), t.isoformat(timespec="seconds")


def device(raw):
    """The take's device from `recordingDevice`: a CoreAudio uid (`AppleUSBAudioEngine:<vendor>:<name>:...`) or
    `<name> (<uid>)`; empty or absent is unknown."""
    if isinstance(raw, dict):
        name, uid = raw.get("name"), raw.get("uid")
        if not (name or uid):
            return {"known": False}
        return {"known": True, "name": name or uid, "uid": uid, "record": "superwhisper meta"}
    s = (raw or "").strip() if isinstance(raw, str) else ""
    if not s:
        return {"known": False}
    name, uid = s, None
    if s.endswith(")") and " (" in s:
        name, uid = s[:-1].split(" (", 1)
    elif ":" in s:
        uid = s
        parts = s.split(":")
        name = parts[2] if s.startswith("AppleUSBAudioEngine:") and len(parts) > 2 and parts[2] else s
    return {"known": True, "name": name, "uid": uid, "record": "superwhisper meta", "raw": s}


def _text(v):
    return v.strip() if isinstance(v, str) else ""


def _timing(segs):
    out = []
    for s in segs if isinstance(segs, list) else []:
        if isinstance(s, dict):
            out.append({k: s.get(k) for k in ("start", "end", "text")})
    return out


def outputs(meta):
    """The recorded outputs of one meta.json: the raw output, then `result` and `llmResult` where they differ."""
    model = meta.get("modelName") or None
    raw = _text(meta.get("rawResult"))
    base = {"engine": ENGINE, "model": model, "kind": "recorded", "config_sha": None, "family": FAMILY,
            "mode": meta.get("modeName") or None, "at": meta.get("datetime") or None}
    outs = [{**base, "path": None, "text": raw, "text_raw": raw, "timing": _timing(meta.get("segments"))}]
    for k in POST:
        t = _text(meta.get(k))
        if t and t != raw:
            outs.append({**base, "path": k, "text": t, "text_raw": raw, "postprocessed": True})
    return outs


def labels(rows):
    """The one `engine` label per take: its raw output's text (none for an empty or unread one)."""
    out = []
    for r in rows:
        o = next((o for o in r.get("outputs") or [] if o.get("engine") == ENGINE and not o.get("postprocessed")),
                 None)
        if not o or not o.get("text"):
            continue
        out.append(L.label("take", r["id"], o["text"], "engine",
                           convention="/".join(x for x in (ENGINE, o.get("model"), "recorded") if x),
                           provenance={"kind": "engine", "engine": ENGINE, "model": o.get("model"),
                                       "family": FAMILY, "source": "superwhisper recorded"},
                           at=r["source"].get("recorded_at")))
    return out


def _census(root, cfg):
    """[(folder, {meta, wav: (source path, dataless) or None, meta_copy, wav_copy: path or None})], empty count.
    stat only. A folder copied under the data root counts though its source folder is gone."""
    cp = copy_dir(cfg)
    names = set()
    for base in (root, cp):
        if os.path.isdir(base):
            names |= {e.name for e in os.scandir(base) if e.is_dir() and not e.name.startswith(".")}
    found, empty = [], 0
    for name in sorted(names):
        f = {}
        for k, fn in (("meta", META), ("wav", WAV)):
            p = os.path.join(root, name, fn)
            f[k] = (p, dataless(p)) if os.path.isfile(p) else None
            c = cp / name / fn
            f[k + "_copy"] = str(c) if c.is_file() else None
        if not f["meta"] and not f["wav"] and not f["meta_copy"] and not f["wav_copy"]:
            empty += 1
            continue
        found.append((name, f))
    return found, empty


def _read_meta(path):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) else None


def rows(src, cfg, known, labels_are_truth=False, workers=None):
    root = src["path"]
    if not os.path.isdir(root):
        return [], [f"recordings not found: {root}"]
    found, empty = _census(root, cfg)
    out = []
    n = {"meta_dataless": 0, "wav_dataless": 0, "copies": 0}
    for folder, f in found:
        rid = f"sw:{folder}"
        day, at = when(folder)
        flags, files = [], {}
        # audio: the copy under the data root, else the source WAV when resident
        wav, audio = None, None
        if f["wav"]:
            files["wav"] = f["wav"][0]
        if f["wav_copy"]:
            wav = f["wav_copy"]
            n["copies"] += 1
        elif f["wav"] and not f["wav"][1]:
            wav = f["wav"][0]
        if wav:
            audio = {**audio_facts(wav, known.get(rid)), "resident": True}
        elif f["wav"]:
            n["wav_dataless"] += 1
            audio = {"error": "audio dataless: in iCloud, not on disk (inventory --materialize reads it)",
                     "resident": False, "size": os.stat(f["wav"][0]).st_size}
        else:
            flags.append("no-audio")
            audio = {"error": f"audio missing: no {WAV}", "resident": False}
        audio.setdefault("error", None)  # clears a stored error once the audio is readable
        # meta: the copy, else the source when resident; a dataless one is counted, not read
        meta, meta_resident = None, None
        if f["meta"]:
            files["meta"] = f["meta"][0]
        mpath = f["meta_copy"] or (f["meta"][0] if f["meta"] and not f["meta"][1] else None)
        if mpath:
            meta_resident = True
            meta = _read_meta(mpath)
            if meta is None:
                flags.append("bad-meta")
        elif f["meta"]:
            meta_resident = False
            n["meta_dataless"] += 1
        else:
            flags.append("no-meta")
        source = {"kind": "superwhisper", "wav": wav, "day": day, "recorded_at": at, "files": files,
                  "folder": folder, "meta_resident": meta_resident}
        row = {"id": rid, "source": source, "audio": audio, "device": {"known": False}, "flags": flags}
        dur = audio.get("dur_s")
        if meta is not None:
            d = meta.get("duration")
            if isinstance(d, (int, float)) and not isinstance(d, bool):
                source["duration_s"] = round(d / 1000, 3)
                dur = source["duration_s"]
            for k, sk in (("datetime", "datetime"), ("languageSelected", "language_selected"),
                          ("modeName", "mode"), ("appVersion", "app_version")):
                if meta.get(k) is not None:
                    source[sk] = meta[k]
            row["device"] = device(meta.get("recordingDevice"))
            row["outputs"] = outputs(meta)
            if not row["outputs"][0]["text"]:
                flags.append("empty")
        if dur is not None and dur < CANCELLED_S:
            flags.append("cancelled")
        out.append(row)
    notes = [f"{len(found)} take folder(s); {empty} empty folder(s) skipped; {n['copies']} WAV(s) read from their "
             f"copy under the data root"]
    if n["meta_dataless"] or n["wav_dataless"]:
        notes.append(f"dataless (in iCloud, not read): {n['meta_dataless']} {META}, {n['wav_dataless']} {WAV}; "
                     f"`inventory --materialize` reads them once")
    return out, notes


# --- materialize --------------------------------------------------------------------------------------------------

_COPY = ("import sys\n"
         "with open(sys.argv[1], 'rb') as a, open(sys.argv[2], 'wb') as b:\n"
         "    while True:\n"
         "        x = a.read(1 << 20)\n"
         "        if not x:\n"
         "            break\n"
         "        b.write(x)\n")


def _copy(srcp, dst, timeout):
    """Copy one file through a child process, so a stalled iCloud download can be killed. Returns an error or None."""
    dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = dst.with_name(dst.name + ".part")
    try:
        p = subprocess.run([sys.executable, "-c", _COPY, srcp, str(tmp)], capture_output=True, text=True,
                           timeout=timeout)
        if p.returncode:
            return (p.stderr.strip().splitlines() or ["copy failed"])[-1]
        if os.path.getsize(tmp) != os.stat(srcp).st_size:
            return "size differs from the source"
        if dst.name == WAV:
            wav_info(tmp)
        else:
            json.loads(tmp.read_text(encoding="utf-8"))
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst)
        return None
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout:.0f} s"
    except (OSError, ValueError) as e:
        return str(e)
    finally:
        if tmp.exists():
            tmp.unlink()


def plan(src, cfg):
    """What materialize would copy: [(source path, copy path, size, dataless)]."""
    root = src["path"]
    if not os.path.isdir(root):
        return []
    todo = []
    for folder, f in _census(root, cfg)[0]:
        for k, fn in (("wav", WAV), ("meta", META)):
            if f[k] and not f[k + "_copy"]:
                todo.append((f[k][0], copy_dir(cfg) / folder / fn, os.stat(f[k][0]).st_size, f[k][1]))
    return todo


def _gb(b):
    return f"{b / 1e9:.2f} GB"


def materialize(cfg, yes=False, out=print, timeout=COPY_TIMEOUT_S):
    """Copy every Superwhisper source's WAVs and meta.json under the data root, once. Prints the bytes first and
    copies nothing without `yes`. Returns {files, bytes, dataless_bytes, materialized, failed, still_dataless,
    stopped, refused}."""
    todo = [t for s in cfg["source"] if s["kind"] == "superwhisper" for t in plan(s, cfg)]
    total = sum(t[2] for t in todo)
    down = sum(t[2] for t in todo if t[3])
    dest = copy_dir(cfg)
    free = shutil.disk_usage(Path(cfg["profile"]["data"])).free if Path(cfg["profile"]["data"]).exists() else None
    wavs = sum(1 for t in todo if t[1].name == WAV)
    out(f"materialize: {wavs} {WAV} and {len(todo) - wavs} {META} to copy into {dest}: {total} bytes "
        f"({_gb(total)})")
    out(f"materialize: {down} bytes ({_gb(down)}) of them are dataless and download from iCloud first; the download "
        f"also stays in the source folder until evicted (`brctl evict <path>`), so the peak is twice that")
    if free is not None:
        out(f"materialize: {free} bytes ({_gb(free)}) free on the data root")
    res = {"files": len(todo), "bytes": total, "dataless_bytes": down, "materialized": 0, "failed": [],
           "still_dataless": 0, "stopped": None, "refused": False}
    if not todo:
        return res
    if not yes:
        out("materialize: nothing copied; rerun with --yes to copy")
        return {**res, "refused": True}
    C.ensure_data_root(cfg["profile"]["data"])
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    for i, (srcp, dst, size, _dl) in enumerate(todo):
        if shutil.disk_usage(dest).free < size + (64 << 20):
            res["stopped"] = f"disk full: {shutil.disk_usage(dest).free} bytes free, {size} needed"
            res["still_dataless"] += sum(1 for t in todo[i:] if dataless(t[0]))
            break
        err = _copy(srcp, dst, timeout)
        if err:
            res["failed"].append((srcp, err))
            res["still_dataless"] += dataless(srcp)
        else:
            res["materialized"] += 1
    out(f"materialized {res['materialized']}, still dataless {res['still_dataless']}"
        + (f", failed {len(res['failed'])}" if res["failed"] else "")
        + (f"; stopped: {res['stopped']}" if res["stopped"] else ""))
    for p, e in res["failed"][:20]:
        out(f"  {p}: {e}")
    return res
