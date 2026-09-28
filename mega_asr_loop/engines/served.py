"""Engines served by runtime.py: a resident process per worker, driven like llama-funasr-cli --serve.

Each engine runs `<python> runtime.py <kind> <model> --opt …` under the Python of its runtime's environment (the
engine's `python` key, default this interpreter) and sends one `wav<TAB>hotwords` line per take. Every take is
decoded whole (`path` whole); a runtime that windows long audio does so inside.

The VAD gate: an LLM decoder invents text on near-silent audio (a 25 s take with 9 reference tokens came back as
Spanish sentences), so a take whose measured speech is below `min_speech_s` is not sent; its output is empty, with
`gate` saying why. Speech comes from the take's `quality.speech_s` (WebRTC VAD, method q1), measured here when the
store has none. The gate is on by default (`vad_gate`); CTC models lose nothing by it.
"""
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from .base import BASE, Engine, EngineError, Unavailable, file_id, file_sha, read_hotwords, vocabulary
from .funasr_cli import Resident

RUNTIME = str(Path(__file__).with_name("runtime.py"))
READY_S = 900  # a first start may download or compile the model
REPLY_BASE_S = 60


def speech_seconds(row):
    """The take's VAD speech in seconds, from the store or measured now; None when it cannot be measured."""
    q = row.get("quality") or {}
    if q.get("method") and not q.get("error") and q.get("speech_s") is not None:
        return q["speech_s"]
    from .. import quality
    if quality.missing():
        return None
    m = quality.measure((row.get("source") or {}).get("wav"))
    return None if m.get("error") else m.get("speech_s")


class Served(Engine):
    hotwords = True     # the runtime takes a term list
    model_path = True   # MODEL is a file or dir (else a hub id, used as given)
    opt_keys = ()       # engine keys passed to runtime.py as --opt

    def python(self):
        py = self.ecfg.get("python") or sys.executable
        if not (os.path.isfile(py) and os.access(py, os.X_OK)) and not shutil.which(py):
            raise Unavailable(f"engine {self.name}: no Python at {py} (set python = the runtime's environment)")
        return py

    def model(self):
        m = self.ecfg["model"]
        if self.model_path and not os.path.exists(m):
            raise Unavailable(f"engine {self.name}: no model at {m}")
        return m

    def opts(self):
        out = {}
        for k in self.opt_keys:
            v = self.ecfg.get(k)
            if isinstance(v, bool):
                v = "1" if v else "0"
            if v not in (None, ""):
                out[k] = str(v)
        return out

    def check(self):
        """Raise Unavailable when something the runtime needs is missing; subclasses add their own."""

    def argv(self):
        self.check()
        a = [self.python(), RUNTIME, self.kind, self.model()]
        for k, v in sorted(self.opts().items()):
            a += ["--opt", f"{k}={v}"]
        return a

    def gated(self):
        return bool(self.ecfg.get("vad_gate", True))

    def describe(self, variant=BASE):
        m = self.ecfg["model"]
        return {"name": self.name, "kind": self.kind, "model": os.path.basename(m.rstrip("/")) or m, "cloud": False,
                "hotwords": self.hotwords, "whole_window": True, "applies_corrections": False}

    def config(self, variant=BASE):
        m = self.ecfg["model"]
        hot = vocabulary(self.cfg, variant)["hotwords"] if self.hotwords else None
        return {"kind": self.kind, "python": self.ecfg.get("python") or "", "runtime": file_sha(RUNTIME),
                "model": file_id(m) if self.model_path and os.path.isfile(m) else m, "opts": self.opts(),
                "hotwords": file_sha(hot), "gate": {"on": self.gated(), "min_speech_s": self.ecfg["min_speech_s"]},
                "set": variant.describe()["set"]}

    def decode(self, rows, variant, work, emit, workers=1):
        argv = self.argv()
        hw = ""
        if self.hotwords:
            hw = ", ".join(read_hotwords(vocabulary(self.cfg, variant)["hotwords"]))
            hw = hw.replace("\t", " ").replace("\n", " ").replace("\r", " ")
        send = []
        for r in rows:
            sp = speech_seconds(r) if self.gated() else None
            if sp is not None and sp < self.ecfg["min_speech_s"]:
                emit(r["id"], {"text": "", "text_raw": "", "path": "whole", "latency_ms": 0, "error": None,
                               "gate": f"speech {sp:.2f} s < {self.ecfg['min_speech_s']} s: not sent"})
            else:
                send.append(r)
        n = max(1, workers or self.ecfg.get("parallel") or 1)
        os.makedirs(work, mode=0o700, exist_ok=True)

        def one(k, part):
            done = set()

            def em(rid, out):
                done.add(rid)
                emit(rid, out)

            with open(os.path.join(work, f"p{k}.log"), "w") as log:
                res = Resident(argv, log, ready_s=READY_S)
                try:
                    res.start()
                    for r in part:
                        self._one(res, r, hw, em)
                except EngineError as e:
                    for r in part:
                        if r["id"] not in done:
                            emit(r["id"], {"text": None, "text_raw": None, "path": "whole", "latency_ms": None,
                                           "error": str(e)})
                finally:
                    res.stop()

        threads = [threading.Thread(target=one, args=(k, send[k::n])) for k in range(n) if send[k::n]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def _one(self, res, r, hw, emit):
        wav = os.path.abspath(r["source"]["wav"])
        dur = (r.get("audio") or {}).get("dur_s") or 0
        if any(c in wav for c in "\t\n\r"):
            emit(r["id"], {"text": None, "text_raw": None, "path": "whole", "latency_ms": None,
                           "error": "the WAV path has a tab or newline"})
            return
        for attempt in (0, 1):
            t0 = time.monotonic()
            try:
                reply, why = res.request(f"{wav}\t{hw}\n", REPLY_BASE_S + 4 * dur)
            except EngineError as e:
                res.stop()
                if attempt:
                    raise
                res.log.write(f"# {e}; restarting and re-sending {r['id']}\n")
                res.start()
                continue
            ms = round((time.monotonic() - t0) * 1000)
            if why is not None:
                emit(r["id"], {"text": None, "text_raw": None, "path": "whole", "latency_ms": ms, "error": why})
            else:
                emit(r["id"], {"text": reply, "text_raw": reply, "path": "whole", "latency_ms": ms, "error": None})
            return


def need_bin(engine, key, default):
    b = engine.ecfg.get(key) or default
    if not (os.path.isfile(b) and os.access(b, os.X_OK)) and not shutil.which(b):
        raise Unavailable(f"engine {engine.name}: {b} is not installed")
    return b
