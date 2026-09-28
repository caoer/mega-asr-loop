"""Tune steps: each builds a candidate for a sealed run and A/Bs it on dev through `verify --dev`.

A candidate is `<data>/candidates/<name>/`: its files and a `candidate.json` (`{"set": {...}, "files": {kind: file
in this dir}, "made_by": ..., "run": ...}`) that verify turns into a variant. No tune step writes into the app's live
config or the profile's vocabulary files: shipping a candidate is the user's own `megavoice config set` or file copy.

  corrections  mined `mishearing -> intended` rules added to the snapshot's table (corrections.py)
  hotwords     the snapshot's hotwords plus the named terms most missed on dev (hotwords.py)
  settings     one config delta (settings.py)
  lora-funasr-nano  a LoRA fine-tune through recipes/funasr-nano/: a data bundle for a GPU host, its checkpoints
                   received as candidates and chosen on dev (lora_funasr_nano.py)
"""
import datetime
import json
import os
import shutil
from pathlib import Path

from .. import engines as E
from .. import predict as P
from .. import record as R
from .. import verify as V

CANDIDATES = V.CANDIDATES


class TuneError(Exception):
    pass


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def candidate_dir(cfg, name, force=False):
    """A fresh `<data>/candidates/<name>/` (mode 700); an existing one only with force."""
    if not name or name == "base" or not P.RUN_ID.fullmatch(name):
        raise TuneError(f"name the candidate (letters, digits, '.', '_', '-'; not 'base'): {name!r}")
    d = Path(cfg["profile"]["data"]) / CANDIDATES / name
    if d.exists():
        if not force:
            raise TuneError(f"candidate {name} exists at {d}; --force rebuilds it")
        shutil.rmtree(d)
    d.mkdir(parents=True, mode=0o700)
    return d


def write(d, name, text):
    p = Path(d) / name
    p.write_text(text, encoding="utf-8")
    os.chmod(p, 0o600)
    return p


def save_candidate(d, run, made_by, set_=None, files=None, **extra):
    spec = {"set": set_ or {}, "files": files or {}, "made_by": made_by, "run": run.id, "at": _now(), **extra}
    write(d, "candidate.json", json.dumps(spec, ensure_ascii=False, indent=1) + "\n")
    return spec


def dev_base(cfg, run, workers=None, yes=False):
    """The base's decode of the run's dev takes (cached in the run, as verify --dev reads it):
    ({id: output}, rows, engine, gate)."""
    gate = run.gate()
    g = gate["gate"]
    store = R.load(cfg["profile"]["data"])
    rows = [store[i] for i in run.ids("dev") if i in store and (store[i].get("audio") or {}).get("sha256")
            and not store[i]["audio"].get("error") and (store[i].get("source") or {}).get("wav")]
    if not rows:
        raise TuneError(f"run {run.id}: no dev take to tune on")
    s = E.run(cfg, g["engine"], rows, run.base_variant(), yes=yes, workers=workers, hyps_dir=run.dir / "hyps")
    hyps = E.Hyps(s["hyps"]).load()
    out = {i: h["output"] for i, h in hyps.items() if not h["output"].get("error")}
    return out, rows, P.engine_for(cfg, g["engine"]), gate


def ab(cfg, run, name, yes=False, workers=None):
    """The candidate's A/B on dev: verify --dev."""
    return V.verify(cfg, run.id, name, dev=True, yes=yes, workers=workers)
