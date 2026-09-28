"""The recorded engine: the outputs a source already holds (History labels, delivered texts, compare records), read
as an engine's hypotheses so a later step treats them like any decode. Free, local, and first."""
from .base import BASE, Engine


class Recorded(Engine):
    kind = "recorded"

    def describe(self, variant=BASE):
        return {"name": self.name, "kind": self.kind, "model": self.ecfg["model"] or None, "cloud": False,
                "hotwords": False, "whole_window": False, "applies_corrections": False}

    def config(self, variant=BASE):
        return {"kind": self.kind, "engine": self.ecfg["engine"], "model": self.ecfg["model"]}

    def pick(self, row):
        """The row's recorded output this engine names (engine and model, "" for any); the delivered one first."""
        outs = [o for o in row.get("outputs") or [] if o.get("kind") == "recorded"
                and (not self.ecfg["engine"] or o.get("engine") == self.ecfg["engine"])
                and (not self.ecfg["model"] or o.get("model") == self.ecfg["model"])]
        outs.sort(key=lambda o: not o.get("delivered"))
        return outs[0] if outs else None

    def decode(self, rows, variant, work, emit, workers=1):
        for r in rows:
            o = self.pick(r)
            if o is None:
                emit(r["id"], {"text": None, "text_raw": None, "path": None, "error": "no recorded output"})
            else:
                emit(r["id"], {"text": o.get("text"), "text_raw": o.get("text_raw"), "path": o.get("path"),
                               "latency_ms": o.get("latency_ms"), "at": o.get("at"), "error": o.get("error"),
                               "source_engine": o.get("engine"), "source_model": o.get("model")})
