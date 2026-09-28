"""The optional speakers step: recipes/funasr-nano/speakers.py (you alone vs anyone else audible) over the store.

  fetch   the two public ONNX models, into <data>/speakers/models
  scan    every take with readable audio -> <data>/speakers/scan.jsonl (resumable, CPU)
  voice   your voiceprint from takes you know are you alone (--ids files) -> <data>/speakers/voice.npy
  split   each take scored against the voiceprint; `speaker` = {class single|multi|unsure, score, method} in the store
The script runs under `uv run` (its inline dependencies: sherpa-onnx, onnxruntime), or this interpreter without uv.
A take the step never measured has no `speaker`; export then keeps it, and the report says the class is unmeasured.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import record as R

SCRIPT = Path(__file__).resolve().parents[1] / "recipes" / "funasr-nano" / "speakers.py"


class SpeakersError(Exception):
    pass


def _dir(cfg):
    d = Path(cfg["profile"]["data"]) / "speakers"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def _run(cfg, script, *args):
    script = Path(script or os.environ.get("MEGA_ASR_LOOP_SPEAKERS") or SCRIPT)
    if not script.is_file():
        raise SpeakersError(f"speakers: no script at {script} (the recipe's speakers.py; pass --script)")
    argv = (["uv", "run", "--script", str(script)] if shutil.which("uv") else [sys.executable, str(script)])
    env = {**os.environ, "MEGA_ASR_TRAIN": str(_dir(cfg))}  # its models live under the data root
    p = subprocess.run(argv + [str(a) for a in args], env=env)
    if p.returncode:
        raise SpeakersError(f"speakers: {' '.join(map(str, args[:1]))} exited {p.returncode}")


def fetch(cfg, script=None):
    _run(cfg, script, "fetch")


def scan(cfg, script=None, workers=4):
    d = _dir(cfg)
    rows = d / "rows.jsonl"
    with open(rows, "w", encoding="utf-8") as f:
        for r in R.load(cfg["profile"]["data"]).values():
            wav = (r.get("source") or {}).get("wav")
            if wav and not (r.get("audio") or {}).get("error"):
                f.write(json.dumps({"id": r["id"], "wav": wav}) + "\n")
    _run(cfg, script, "scan", rows, d / "scan.jsonl", "--workers", workers)


def voice(cfg, ids_files, script=None):
    d = _dir(cfg)
    args = ["voice", d / "scan.jsonl"]
    for f in ids_files:
        args += ["--ids", f]
    _run(cfg, script, *args, "--out", d / "voice.npy")


def split(cfg, script=None):
    """Classify every scanned take and merge `speaker` into the store. Returns {class: count}."""
    d = _dir(cfg)
    _run(cfg, script, "split", d / "scan.jsonl", "--voice", d / "voice.npy", "--out", d / "speakers.jsonl")
    got = [json.loads(x) for x in (d / "speakers.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    known = R.load(cfg["profile"]["data"])
    rows = [{"id": g["id"], "speaker": {"class": g["class"], "score": g.get("score"),
                                        "method": g.get("method") or "speakers.py"}}
            for g in got if g.get("id") in known]
    if rows:
        R.merge(cfg["profile"]["data"], rows)
    counts = {}
    for r in rows:
        counts[r["speaker"]["class"]] = counts.get(r["speaker"]["class"], 0) + 1
    return counts
