"""The engine protocol, variants, config_sha and the cloud gate.

An engine is one `[engine.<name>]` table of the profile. `describe()` says what it is; `decode(rows, variant, work,
emit)` decodes rows and calls `emit(id, output)` as each finishes, so a batch cut short keeps what it decoded. A
variant is a named config delta: `base`, or a candidate with settings to set and vocabulary files in place of the
profile's. `config_sha` covers everything that decides an engine's text — its table, the app's effective config,
the vocabulary files' contents and the variant — so a changed hotword is a new cache key.
"""
import hashlib
import json
import os
import re
from dataclasses import dataclass, field


class EngineError(Exception):
    pass


class Unavailable(EngineError):
    """The engine cannot run here (not installed, no model); recorded outputs still work."""


class CloudRefused(EngineError):
    """A cloud batch the profile has not allowed; raised before any audio leaves the machine."""


@dataclass
class Variant:
    name: str = "base"
    set: dict = field(default_factory=dict)    # app settings, "section.key" -> value
    files: dict = field(default_factory=dict)  # "hotwords" / "corrections" -> a path in place of the profile's

    def describe(self):
        return {"name": self.name, "set": dict(sorted(self.set.items())), "files": dict(sorted(self.files.items()))}


BASE = Variant()


def file_sha(path):
    """sha256 of a file's bytes; None when there is no such file."""
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def file_id(path):
    """A large model file's identity without reading it: path, size, mtime."""
    if not path or not os.path.isfile(path):
        return {"path": path, "missing": True}
    st = os.stat(path)
    return {"path": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def config_sha(conf):
    return hashlib.sha256(json.dumps(conf, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def vocabulary(cfg, variant, defaults=None):
    """The hotwords and corrections files a decode uses: the variant's, else the profile's [vocabulary], else the
    engine's own defaults. {kind: path or None}."""
    out = {}
    for k in ("hotwords", "corrections"):
        out[k] = variant.files.get(k) or cfg["vocabulary"][k] or (defaults or {}).get(k)
    return out


def read_hotwords(path, limit=50):
    """megavoice's hotwords.txt rule: one term per line, # comments, no commas, at most 50."""
    terms = []
    if path and os.path.isfile(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            t = line.strip()
            if t and not t.startswith("#") and "," not in t and len(terms) < limit:
                terms.append(t)
    return terms


_DUR = re.compile(r"(\d+(?:\.\d+)?)(h|ms|us|µs|ns|m|s)")
_UNIT = {"h": 3600, "m": 60, "s": 1, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9}


def go_duration(s):
    """Seconds in a Go duration string such as "1m0s" or "700ms"."""
    s = str(s).strip()
    if s in ("0", ""):
        return 0.0
    parts = _DUR.findall(s)
    if not parts or "".join(a + b for a, b in parts) != s.lstrip("+"):
        raise ValueError(f"not a duration: {s!r}")
    return sum(float(a) * _UNIT[b] for a, b in parts)


def hours(rows):
    return sum((r.get("audio") or {}).get("dur_s") or 0 for r in rows) / 3600


def cloud_gate(name, ecfg, cloud, rows, yes):
    """Refuse a cloud batch before any call: the engine must be opted in (cloud = true), and a batch longer than
    ceiling_hours needs --yes. Returns the hours the batch sends (0 for a local engine)."""
    if not cloud:
        return 0.0
    if not ecfg.get("cloud"):
        raise CloudRefused(f"engine {name}: sends audio to a cloud service; set cloud = true under [engine.{name}] "
                           f"to allow it")
    h = hours(rows)
    ceiling = ecfg.get("ceiling_hours") or 0.0
    if h > ceiling and not yes:
        raise CloudRefused(f"engine {name}: this batch sends {h:.2f} h of audio ({len(rows)} take(s)) to a cloud "
                           f"service, over the profile's ceiling of {ceiling:.2f} h; pass --yes to send it")
    return h


class Engine:
    """One engine of the profile. Subclasses set `kind` and implement describe(), config() and decode()."""
    kind = None

    def __init__(self, name, ecfg, cfg):
        self.name, self.ecfg, self.cfg = name, ecfg, cfg

    def describe(self, variant=BASE):
        """{name, kind, model, cloud, hotwords, whole_window, applies_corrections}."""
        raise NotImplementedError

    def config(self, variant=BASE):
        """Everything that decides this engine's text under the variant, as a JSON-able dict."""
        raise NotImplementedError

    def decode(self, rows, variant, work, emit, workers=1):
        """Decode rows (each with source.wav); call emit(id, output) as each one finishes."""
        raise NotImplementedError
