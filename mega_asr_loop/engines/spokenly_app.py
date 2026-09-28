"""The spokenly-app engine: the Spokenly app's file transcription, through its bundled `spokenly` CLI.

The app has no model argument: it transcribes files with the model its pref `fileTranscriptionVoiceModelID` names.
So the engine sets that pref to `model` for the batch and restores every pref it touched afterwards, on a failure
too; with `model = ""` it uses whatever the app is set to and touches nothing. The app silently runs another model
for ids it will not run on files (a premium cloud model becomes whisper-v3); such a take gets the error
`model_rewritten` and the batch stops. It counts as a cloud engine: the app's model may be remote. The runner is
mega-asr's scripts/spokenly/retranscribe.py's app path; one request at a time, because the app serializes them.
"""
import json
import os
import plistlib
import subprocess
import time

from .base import BASE, Engine, EngineError, Unavailable

DOMAIN = "app.spokenly"
FILE_MODEL_KEY = "fileTranscriptionVoiceModelID"


def join_segments(texts):
    out = ""
    for t in texts:
        t = t.strip()
        if out and t and out[-1].isascii() and t[0].isascii():
            out += " "
        out += t
    return out


class Prefs:
    """The app's prefs through `defaults`; every key set is snapshotted first and restored exactly once."""

    def __init__(self, defaults):
        self.defaults, self.saved = defaults, {}

    def read(self):
        out = subprocess.run([self.defaults, "export", DOMAIN, "-"], capture_output=True, check=True).stdout
        return plistlib.loads(out) if out.strip() else {}

    def write(self, key, value):
        if value is None:
            subprocess.run([self.defaults, "delete", DOMAIN, key], capture_output=True)
        elif isinstance(value, bytes):
            subprocess.run([self.defaults, "write", DOMAIN, key, "-data", value.hex()], check=True)
        else:
            subprocess.run([self.defaults, "write", DOMAIN, key, "-string", str(value)], check=True)

    def set(self, key, value):
        if key not in self.saved:
            self.saved[key] = self.read().get(key)
        self.write(key, value)

    def restore(self):
        for key, value in self.saved.items():
            self.write(key, value)
        self.saved.clear()


class SpokenlyApp(Engine):
    kind = "spokenly-app"

    def cli(self):
        c = self.ecfg["cli"]
        if not (os.path.isfile(c) and os.access(c, os.X_OK)):
            raise Unavailable(f"engine {self.name}: no Spokenly CLI at {c}")
        return c

    def describe(self, variant=BASE):
        return {"name": self.name, "kind": self.kind, "model": self.ecfg["model"] or "app default", "cloud": True,
                "hotwords": False, "whole_window": True, "applies_corrections": False}

    def config(self, variant=BASE):
        return {"kind": self.kind, "model": self.ecfg["model"], "set": variant.describe()["set"]}

    def decode(self, rows, variant, work, emit, workers=1):
        cli, want = self.cli(), self.ecfg["model"]
        prefs = Prefs(self.ecfg["defaults"])
        try:
            if want:
                prefs.set(FILE_MODEL_KEY, json.dumps(want).encode())
                if want.startswith("ggml-"):  # a local whisper model: automatic language, no prompt
                    prefs.set("whisperLanguage", "auto")
                    prefs.set("whisperPrompt", "")
            stop = None
            for r in rows:
                out = {"path": "whole", "text": None, "text_raw": None}
                if stop:
                    emit(r["id"], {**out, "latency_ms": None, "error": stop})
                    continue
                t0 = time.monotonic()
                try:
                    p = subprocess.run([cli, "transcribe", os.path.abspath(r["source"]["wav"]), "--format", "json"],
                                       capture_output=True, text=True, timeout=self.ecfg["timeout"])
                    if p.returncode != 0:
                        raise EngineError(("spokenly: " + (p.stderr or p.stdout).strip())[:300])
                    d = json.loads(p.stdout)
                    got = d.get("modelId")
                    if want and got != want:
                        stop = f"model_rewritten: the app ran {got} for {want}, which it does not run on files"
                        raise EngineError(stop)
                    text = join_segments(s.get("text", "") for s in d.get("segments", []))
                    out.update(text=text, text_raw=text, error=None)
                except (EngineError, OSError, ValueError, subprocess.TimeoutExpired) as e:
                    out["error"] = str(e)[:300] or type(e).__name__
                emit(r["id"], {**out, "latency_ms": round((time.monotonic() - t0) * 1000)})
        finally:
            prefs.restore()
