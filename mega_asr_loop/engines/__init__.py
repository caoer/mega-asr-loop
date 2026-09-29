"""Engines as plugins, and the batch runner: cache, resume, the cloud gate and the hours ledger.

`run(cfg, name, rows)` decodes rows through one engine under one variant. Hypotheses go to
`<hyps>/<engine>/<variant>/<config_sha>.jsonl`, one line per take as it finishes, keyed by id and the audio's
sha256, so a rerun decodes only the takes that are missing, failed, or whose audio changed, and a changed config is a
new file. A cloud engine is refused before any call unless the profile opts it in, and a batch longer than its
ceiling_hours needs yes=True; every cloud batch is logged with the hours it sent in `<data>/cloud.jsonl`. Decoded
outputs are merged into takes.jsonl.
"""
import datetime
import json
import threading
from pathlib import Path

from .. import config as C
from .. import record as R
from .base import BASE, CloudRefused, EngineError, Unavailable, Variant, cloud_gate, config_sha, hours  # noqa: F401
from .funasr_cli import FunASRCLI
from .llama_server import LlamaServer
from .megavoice import Megavoice
from .mlx import MlxAudio, MlxWhisper
from .qwen_asr import QwenASR
from .recorded import Recorded
from .sherpa import Sherpa
from .spokenly_app import SpokenlyApp
from .volc import Volc
from .whisper import WhisperCpp

PLUGINS = {c.kind: c for c in (Megavoice, FunASRCLI, Recorded, WhisperCpp, LlamaServer, MlxAudio, MlxWhisper,
                               QwenASR, Sherpa, Volc, SpokenlyApp)}
LEDGER = "cloud.jsonl"


def get(cfg, name):
    ecfg = cfg["engine"].get(name)
    if ecfg is None:
        raise EngineError(f"no engine {name!r} in the profile (have: {', '.join(cfg['engine']) or 'none'})")
    cls = PLUGINS.get(ecfg["kind"])
    if cls is None:
        raise Unavailable(f"engine {name}: kind {ecfg['kind']} has no plugin yet")
    return cls(name, ecfg, cfg)


def decodable(cfg, ids=None, source=None):
    """Store rows with a readable 16 kHz WAV, optionally only the ids given or one source kind."""
    rows = R.load(cfg["profile"]["data"]).values()
    want = set(ids) if ids else None
    return [r for r in rows if (r.get("source") or {}).get("wav") and (r.get("audio") or {}).get("sha256")
            and not (r.get("audio") or {}).get("error") and (want is None or r["id"] in want)
            and (source is None or r["source"].get("kind") == source)]


class Hyps:
    """One (engine, variant, config_sha) hypothesis file, appended as takes finish; the last line per id wins."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def load(self):
        out = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    h = json.loads(line)
                except ValueError:
                    continue  # a line cut by a crash
                out[h["id"]] = h
        return out

    def append(self, h):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")
                f.flush()


def _fresh(h, row):
    return h is not None and h.get("audio_sha") == row["audio"]["sha256"] and not h["output"].get("error")


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _refuse_unallowed_cloud(eng):
    if C.is_cloud(eng.ecfg) and not eng.ecfg["cloud"]:  # before any call, even `config show`
        raise CloudRefused(f"engine {eng.name}: sends audio to a cloud service; set cloud = true under "
                           f"[engine.{eng.name}] to allow it")


def _hyps_file(cfg, eng, variant, hyps_dir):
    sha = config_sha(eng.config(variant))
    base = Path(hyps_dir or Path(cfg["profile"]["data"]) / "hyps") / eng.name / variant.name
    return sha, base, Hyps(base / f"{sha}.jsonl")


def pending(cfg, name, rows, variant=BASE, force=False, hyps_dir=None):
    """The rows a run() would decode (not cached, failed, or with changed audio), and whether the engine is cloud:
    what a caller prices before it asks for a batch."""
    eng = get(cfg, name)
    _refuse_unallowed_cloud(eng)
    _, _, hyps = _hyps_file(cfg, eng, variant, hyps_dir)
    cached = hyps.load()
    return [r for r in rows if force or not _fresh(cached.get(r["id"]), r)], eng.describe(variant)["cloud"]


def run(cfg, name, rows=None, variant=BASE, yes=False, workers=None, force=False, hyps_dir=None):
    """Decode rows (default: every decodable take) through engine `name`. Returns a summary."""
    eng = get(cfg, name)
    _refuse_unallowed_cloud(eng)
    data = Path(cfg["profile"]["data"])
    rows = decodable(cfg) if rows is None else list(rows)
    desc = eng.describe(variant)
    conf = eng.config(variant)
    sha, base, hyps = _hyps_file(cfg, eng, variant, hyps_dir)
    cached = hyps.load()
    todo = [r for r in rows if force or not _fresh(cached.get(r["id"]), r)]
    sent = cloud_gate(name, eng.ecfg, desc["cloud"], todo, yes)
    kind = "recorded" if eng.kind == "recorded" else "decoded"
    cfile = base / f"{sha}.config.json"
    if not cfile.exists():
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        cfile.write_text(json.dumps({"describe": desc, "config": conf, "variant": variant.describe()},
                                    ensure_ascii=False, indent=1, default=str))
    byid = {r["id"]: r for r in todo}
    counts = {"decoded": 0, "failed": 0}
    lock = threading.Lock()

    def emit(rid, out):
        o = {"engine": name, "model": desc["model"], "kind": kind, "path": out.get("path"), "config_sha": sha,
             "variant": variant.name, "text_raw": out.get("text_raw"), "text": out.get("text"),
             "at": out.get("at") or _now(), "latency_ms": out.get("latency_ms"), "error": out.get("error")}
        o.update({k: v for k, v in out.items() if k.startswith("source_") or k in ("gate", "segments")})
        hyps.append({"id": rid, "audio_sha": byid[rid]["audio"]["sha256"], "output": o})
        with lock:
            counts["failed" if o["error"] else "decoded"] += 1

    if todo:
        if sent:
            _ledger(data, {"at": _now(), "engine": name, "variant": variant.name, "config_sha": sha,
                           "takes": len(todo), "hours": round(sent, 4), "status": "sending"})
        eng.decode(todo, variant, base / f"{sha}.work", emit, workers)
        if sent:
            _ledger(data, {"at": _now(), "engine": name, "variant": variant.name, "config_sha": sha,
                           "takes": len(todo), "hours": round(sent, 4), "status": "sent",
                           "decoded": counts["decoded"], "failed": counts["failed"]})
    final = hyps.load()
    if kind == "decoded":
        merge = [{"id": r["id"], "outputs": [final[r["id"]]["output"]]} for r in rows if r["id"] in final
                 and final[r["id"]].get("audio_sha") == r["audio"]["sha256"]]
        if merge:
            R.merge(data, merge)
    return {"engine": name, "variant": variant.name, "config_sha": sha, "model": desc["model"],
            "cloud": desc["cloud"], "takes": len(rows), "cached": len(rows) - len(todo), **counts,
            "hours_sent": round(sent, 4), "hyps": str(hyps.path)}


def _ledger(data, entry):
    with open(Path(data) / LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
