"""The profile: one TOML file with strict keys, defaults filled in and paths expanded.

`load()` returns a plain dict (JSON-able, for `config show`). It raises ConfigError for a file that is missing,
is not TOML, carries an unknown key or a value of the wrong type, or names a cloud engine without
`cloud = true`; the message names the file, the key and, where it can find it, the line. `check()` probes what
`load()` cannot: that every path the profile names exists, and the data root's mode.
"""
import datetime
import os
import re
import shutil
import stat
import tomllib
from pathlib import Path

from . import devices as D

APP = "mega-asr-loop"
ENV_CONFIG = "MEGA_ASR_LOOP_CONFIG"
REQUIRED = object()


class ConfigError(Exception):
    pass


KINDS = {
    "str": lambda v: isinstance(v, str),
    "path": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "num": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "strs": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
    "paths": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
    "argv": lambda v: isinstance(v, str) or (isinstance(v, list) and all(isinstance(x, str) for x in v)),
    "day": lambda v: (isinstance(v, datetime.date) and not isinstance(v, datetime.datetime)) or isinstance(v, str),
}
KIND_NAMES = {"str": "a string", "path": "a path (a string)", "int": "an integer", "num": "a number",
              "bool": "true or false", "strs": "a list of strings", "paths": "a list of paths",
              "argv": "a command (a string or a list of strings)", "day": "a day (YYYY-MM-DD)"}

SCHEMA = {
    "profile": {"data": ("path", None)},  # None: $XDG_DATA_HOME/mega-asr-loop/default, filled in by load()
    "speaker": {"description": ("str", "")},
    "vocabulary": {"hotwords": ("path", ""), "corrections": ("path", ""), "terms": ("path", "")},
    "select": {"tau": ("num", 0.25), "snr_floor_db": ("num", 5.0), "srmr_floor": ("num", 1.0),
               "engines": ("strs", [])},  # [] = every engine's outputs vote
    "split": {"salt": ("str", "v1"), "heldout": ("num", 0.30),  # salt_<kind> / heldout_<kind>: "" / 0 inherit
              **{f"salt_{k}": ("str", "") for k in ("megavoice", "spokenly", "folder", "superwhisper")},
              **{f"heldout_{k}": ("num", 0.0) for k in ("megavoice", "spokenly", "folder")},
              "heldout_superwhisper": ("num", 0.20)},  # its day-split held-out is its own English set
    "annotator": {"command": ("argv", ""), "audit_command": ("argv", "")},
    "calibrate": {"dev": ("int", 100), "heldout": ("int", 50), "floor": ("num", 0.10), "seed": ("str", "calib-v1"),
                  "batch": ("int", 30), "review_dev": ("int", 30), "review_heldout": ("int", 10),
                  "force": ("strs", []), "context_chars": ("int", 1200)},
    "private": {"tokens": ("strs", []), "tokens_file": ("path", ""),
                "public": ("strs", [])},  # strings the owner has published; only the exact string passes
    "segment": {"asrbench": ("path", "")},  # "": $MEGA_ASR_ASRBENCH, else asrbench on PATH
}

SOURCE_KINDS = {
    "megavoice": {"store": ("path", "~/.local/share/megavoice/utterances"), "log": ("path", ""),
                  "labels": ("path", ""), "transcripts": ("paths", [])},  # labels "": <store>/../labels.jsonl
    "spokenly": {"history": ("path", "~/Library/Application Support/Spokenly/History")},
    "folder": {"path": ("path", REQUIRED), "text": ("bool", False)},
    "superwhisper": {"path": ("path", "~/Documents/superwhisper/recordings")},
}
# [[source.device_hint]], on any source: what the user recalls recording on (mega_asr_loop/devices.py)
HINT = {"hint": ("str", REQUIRED), "class": ("str", ""), "from": ("day", ""), "to": ("day", ""), "rule": ("str", "")}

ENGINE_COMMON = {"cloud": ("bool", False), "ceiling_hours": ("num", 0.0)}
# the engines runtime.py serves: the Python of the runtime's environment, processes, and the VAD gate
SERVED = {"python": ("path", ""), "parallel": ("int", 1), "vad_gate": ("bool", True), "min_speech_s": ("num", 0.3)}
ENGINE_KINDS = {
    "megavoice": {"engine": ("str", REQUIRED), "bin": ("str", "megavoice"), "config": ("path", ""),
                  "parallel": ("int", 1)},
    "funasr-cli": {"root": ("path", REQUIRED), "llm": ("path", ""), "gpu": ("int", 0), "enc_gpu": ("bool", False),
                   "vad_gpu": ("bool", False), "threads": ("int", 0), "llm_threads": ("int", 0),
                   "parallel": ("int", 1)},
    "recorded": {"engine": ("str", ""), "model": ("str", "")},
    "whisper-cpp": {"bin": ("str", "whisper-server"), "model": ("path", REQUIRED), "language": ("str", ""),
                    "flags": ("str", ""), **SERVED},
    "mlx-audio": {"model": ("str", REQUIRED), "language": ("str", ""), "max_tokens": ("int", 512),
                  "model_type": ("str", ""), "itn": ("str", ""), **SERVED},
    "mlx-whisper": {"model": ("str", REQUIRED), "language": ("str", ""), **SERVED},
    "sherpa": {"model": ("path", REQUIRED), "model_kind": ("str", REQUIRED), "language": ("str", ""),
               "threads": ("int", 4), "provider": ("str", "cpu"), "itn": ("bool", True), "punct": ("path", ""),
               "max_tokens": ("int", 512), **SERVED},
    "llama-server": {"bin": ("str", "llama-server"), "model": ("path", REQUIRED), "mmproj": ("path", REQUIRED),
                     "flags": ("str", ""), "max_tokens": ("int", 512), **SERVED},
    "qwen-asr": {"model": ("str", REQUIRED), "language": ("str", ""), "device": ("str", "mps"),
                 "dtype": ("str", "bfloat16"), "max_tokens": ("int", 512), **SERVED},
    "volc-seedasr": {"key_file": ("path", REQUIRED), "model": ("str", "bigmodel"),
                     "url": ("str", "wss://openspeech.bytedance.com/api/v3/plan/sauc/bigmodel_nostream"),
                     "resource_id": ("str", "volc.seedasr.sauc.duration"), "ddc": ("bool", False),
                     "parallel": ("int", 1), "timeout": ("num", 600.0)},
    "spokenly-app": {"model": ("str", ""), "cli": ("path", "~/Library/Application Support/Spokenly/spokenly"),
                     "defaults": ("str", "defaults"), "timeout": ("num", 600.0)},
}
MEGAVOICE_ENGINES = {"funasr": False, "doubao": True}  # megavoice's asr.engine values -> sends audio to a cloud
CLOUD_KINDS = {"volc-seedasr", "spokenly-app"}  # spokenly-app counts as cloud: the app's model may be remote

# [families]: engine[/model] = family, the independence unit of cross-recognition (docs/dataset.md § Families);
# an output no key names is `unknown` and never votes
FAMILY_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")

SYNCED_MARKS = ("Mobile Documents", "CloudStorage", "Dropbox", "Google Drive", "OneDrive", "iCloud Drive")

STARTER = """\
# mega-asr-loop profile. Every key is in the repo's examples/config.toml; `mega-asr-loop config check` probes it.
[profile]
data = "{data}"   # every private file lives under it, mode 700

# [[source]]
# kind = "folder"
# path = "~/recordings"
"""


def default_config_path(env=None):
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / APP / "config.toml"


def default_data_root(env=None):
    env = os.environ if env is None else env
    base = env.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return str(Path(base) / APP / "default")


def config_path(flag=None, env=None):
    """--config, else $MEGA_ASR_LOOP_CONFIG, else $XDG_CONFIG_HOME/mega-asr-loop/config.toml."""
    env = os.environ if env is None else env
    p = flag or env.get(ENV_CONFIG)
    return Path(p).expanduser() if p else default_config_path(env)


def is_cloud(engine):
    """Does this engine send audio off the machine? A megavoice engine counts as its backend does."""
    if engine["kind"] in CLOUD_KINDS:
        return True
    return engine["kind"] == "megavoice" and MEGAVOICE_ENGINES.get(engine.get("engine"), True)


def _line_of(text, key):
    """The first line that sets the key's leaf (`leaf =` or a `[..leaf]` header), for error messages."""
    leaf = re.sub(r"\[\d+\]$", "", key.split(".")[-1])
    pat = re.compile(rf"(^|[{{,\s])\"?{re.escape(leaf)}\"?\s*=|^\s*\[\[?[^\]]*\b{re.escape(leaf)}\s*\]")
    for i, line in enumerate(text.splitlines(), 1):
        if pat.search(line.split("#", 1)[0]):
            return i
    return None


def _table(data, spec, where, err):
    if not isinstance(data, dict):
        err(where.rstrip("."), f"'{where.rstrip('.')}' must be a table")
    out = {}
    for k in data:
        if k not in spec:
            err(f"{where}{k}", f"unknown key '{where}{k}'")
    for k, (kind, default) in spec.items():
        name = f"{where}{k}"
        if k not in data:
            if default is REQUIRED:
                err(name, f"'{name}' is required")
            out[k] = list(default) if isinstance(default, list) else default
            continue
        v = data[k]
        if not KINDS[kind](v):
            err(name, f"'{name}' must be {KIND_NAMES[kind]}")
        out[k] = v
    return out


def parse(text, path="<config>", env=None):
    """TOML text -> the validated profile dict (defaults filled in, paths not yet expanded)."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"config: {path}: not valid TOML: {e}") from None

    def err(key, msg):
        line = _line_of(text, key)
        raise ConfigError(f"config: {path}:{line}: {msg}" if line else f"config: {path}: {msg}")

    for k in data:
        if k not in SCHEMA and k not in ("source", "engine", "devices", "families"):
            err(k, f"unknown key '{k}'")
    cfg = {k: _table(data.get(k, {}), spec, f"{k}.", err) for k, spec in SCHEMA.items()}
    if cfg["profile"]["data"] is None:
        cfg["profile"]["data"] = default_data_root(env)
    if not cfg["profile"]["data"]:
        err("profile.data", "'profile.data' must not be empty")
    for k, v in cfg["split"].items():
        if k.startswith("heldout") and not (0 < v < 1 or (k != "heldout" and v == 0)):
            err(f"split.{k}", f"'split.{k}' must be between 0 and 1")
    if not cfg["split"]["salt"]:
        err("split.salt", "'split.salt' must not be empty")
    c = cfg["calibrate"]
    for k in ("dev", "heldout", "review_dev", "review_heldout", "context_chars"):
        if c[k] < 0:
            err(f"calibrate.{k}", f"'calibrate.{k}' must not be negative")
    if c["batch"] < 1:
        err("calibrate.batch", "'calibrate.batch' must be at least 1")
    if not 0 <= c["floor"] < 1:
        err("calibrate.floor", "'calibrate.floor' must be at least 0 and below 1")
    if not 0 < cfg["select"]["tau"] <= 1:
        err("select.tau", "'select.tau' must be above 0 and at most 1")

    sources = data.get("source", [])
    if not isinstance(sources, list) or not all(isinstance(s, dict) for s in sources):
        err("source", "'source' must be an array of tables ([[source]])")
    cfg["source"] = []
    for i, s in enumerate(sources):
        where = f"source[{i}]"
        kind = s.get("kind")
        if kind not in SOURCE_KINDS:
            err(f"{where}.kind", f"'{where}.kind' must be one of {', '.join(SOURCE_KINDS)}: {kind!r}")
        row = _table({k: v for k, v in s.items() if k != "device_hint"},
                     {"kind": ("str", REQUIRED), **SOURCE_KINDS[kind]}, f"{where}.", err)
        hints = s.get("device_hint", [])
        if not isinstance(hints, list) or not all(isinstance(h, dict) for h in hints):
            err(f"{where}.device_hint", f"'{where}.device_hint' must be an array of tables ([[source.device_hint]])")
        row["device_hint"] = [_hint(h, f"{where}.device_hint[{j}]", err) for j, h in enumerate(hints)]
        cfg["source"].append(row)

    devs = data.get("devices", {})
    if not isinstance(devs, dict):
        err("devices", "'devices' must be a table of device name = class")
    for dev, cls in devs.items():
        if cls not in D.CLASSES:
            err(f"devices.{dev}", f"'devices.\"{dev}\"' must be one of {', '.join(D.CLASSES)}: {cls!r}")
    cfg["devices"] = dict(devs)

    fams = data.get("families", {})
    if not isinstance(fams, dict):
        err("families", "'families' must be a table of engine[/model] = family")
    for key, fam in fams.items():
        eng, _, model = key.partition("/")
        if not eng or (_ and not model):
            err(f"families.{key}", f"'families.\"{key}\"': a key is an engine name, or engine/model (the model may "
                                   f"hold * and ? wildcards)")
        if not isinstance(fam, str) or not FAMILY_RE.fullmatch(fam):
            err(f"families.{key}", f"'families.\"{key}\"' must be a family name (lowercase letters, digits, '.', "
                                   f"'_' or '-'): {fam!r}")
    cfg["families"] = dict(fams)

    engines = data.get("engine", {})
    if not isinstance(engines, dict) or not all(isinstance(e, dict) for e in engines.values()):
        err("engine", "'engine' must hold tables ([engine.<name>])")
    cfg["engine"] = {}
    for name, e in engines.items():
        where = f"engine.{name}"
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            err(where, f"'{where}': an engine name is lowercase letters, digits, '_' or '-'")
        kind = e.get("kind")
        if kind not in ENGINE_KINDS:
            err(f"{where}.kind", f"'{where}.kind' must be one of {', '.join(ENGINE_KINDS)}: {kind!r}")
        row = _table(e, {"kind": ("str", REQUIRED), **ENGINE_COMMON, **ENGINE_KINDS[kind]}, f"{where}.", err)
        if row.get("parallel", 1) < 1:
            err(f"{where}.parallel", f"'{where}.parallel' must be at least 1")
        if kind == "megavoice" and row["engine"] not in MEGAVOICE_ENGINES:
            err(f"{where}.engine", f"'{where}.engine' must be one of {', '.join(MEGAVOICE_ENGINES)}: "
                                   f"{row['engine']!r}")
        if is_cloud(row) and not row["cloud"]:
            err(f"{where}.kind", f"'{where}' sends audio to a cloud service; opt in with cloud = true under "
                                 f"[{where}] (and a ceiling_hours), or remove it")
        if row["ceiling_hours"] < 0:
            err(f"{where}.ceiling_hours", f"'{where}.ceiling_hours' must not be negative")
        cfg["engine"][name] = row
    return cfg


def _hint(h, where, err):
    row = _table(h, HINT, f"{where}.", err)
    if not row["hint"].strip():
        err(f"{where}.hint", f"'{where}.hint' must not be empty")
    if row["class"] and row["class"] not in D.CLASSES:
        err(f"{where}.class", f"'{where}.class' must be one of {', '.join(D.CLASSES)}: {row['class']!r}")
    for k in ("from", "to"):
        v = row[k]
        if isinstance(v, datetime.date):
            row[k] = v.isoformat()
        elif v:
            try:
                row[k] = datetime.date.fromisoformat(v).isoformat()
            except ValueError:
                err(f"{where}.{k}", f"'{where}.{k}' must be a day (YYYY-MM-DD): {v!r}")
    if row["from"] and row["to"] and row["from"] > row["to"]:
        err(f"{where}.to", f"'{where}.to' is before '{where}.from'")
    if row["rule"]:
        try:
            D.parse_rule(row["rule"])
        except ValueError as e:
            err(f"{where}.rule", f"'{where}.rule': {e}")
    return row


def _expand(p):
    return str(Path(os.path.expanduser(p))) if p else p


def resolve(cfg):
    """Expand ~ in every path-kind value."""
    def walk(row, spec):
        for k, (kind, _) in spec.items():
            if kind == "path":
                row[k] = _expand(row[k])
            elif kind == "paths":
                row[k] = [_expand(x) for x in row[k]]
    for k, spec in SCHEMA.items():
        walk(cfg[k], spec)
    for s in cfg["source"]:
        walk(s, SOURCE_KINDS[s["kind"]])
    for e in cfg["engine"].values():
        walk(e, ENGINE_KINDS[e["kind"]])
    return cfg


def load(path=None, env=None):
    """Read, validate and resolve the profile at `path` (default: config_path())."""
    path = Path(path) if path else config_path(env=env)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"config: {path}: no such file (write one with `{APP} config init`)") from None
    cfg = resolve(parse(text, path, env))
    cfg["_path"] = str(path)
    return cfg


def private_tokens(cfg):
    """The profile's private token list: [private] tokens plus the lines of tokens_file (# comments skipped)."""
    toks = list(cfg["private"]["tokens"])
    f = cfg["private"]["tokens_file"]
    if f and os.path.isfile(f):
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                toks.append(line)
    return [t for t in toks if t.strip()]


def is_synced(path):
    return any(m in str(path) for m in SYNCED_MARKS)


def ensure_data_root(path):
    """Create the data root with mode 700, or fix the mode of an existing one. Returns the path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    if stat.S_IMODE(p.stat().st_mode) != 0o700:
        p.chmod(0o700)
    return p


def check(cfg):
    """Probe the profile. Returns [(level, message)], level 'error' or 'warn'; any error fails the check."""
    out = []

    def need(what, p, isdir=True):
        if not (os.path.isdir(p) if isdir else os.path.isfile(p)):
            out.append(("error", f"{what} not found: {p}"))

    for i, s in enumerate(cfg["source"]):
        where = f"source[{i}] ({s['kind']})"
        if s["kind"] == "megavoice":
            need(f"{where}: store", s["store"])
            for k in ("log", "labels"):
                if s[k]:
                    need(f"{where}: {k}", s[k], isdir=False)
            for t in s["transcripts"]:
                need(f"{where}: transcripts", t)
        elif s["kind"] == "spokenly":
            need(f"{where}: history", s["history"])
        else:
            need(f"{where}: path", s["path"])
    for k in ("hotwords", "corrections", "terms"):
        if cfg["vocabulary"][k]:
            need(f"vocabulary.{k}", cfg["vocabulary"][k], isdir=False)
    if cfg["private"]["tokens_file"]:
        need("private.tokens_file", cfg["private"]["tokens_file"], isdir=False)
    if cfg["segment"]["asrbench"]:
        need("segment.asrbench", cfg["segment"]["asrbench"], isdir=False)
    for name, e in cfg["engine"].items():
        where = f"engine.{name} ({e['kind']})"
        if e["kind"] == "funasr-cli":
            need(f"{where}: root", e["root"])
        if e["kind"] == "megavoice" and e["config"]:
            need(f"{where}: config", e["config"], isdir=False)
        if e["kind"] == "volc-seedasr":
            need(f"{where}: key_file", e["key_file"], isdir=False)
        if e["kind"] in ("whisper-cpp", "llama-server"):
            need(f"{where}: model", e["model"], isdir=False)
        if e["kind"] == "llama-server":
            need(f"{where}: mmproj", e["mmproj"], isdir=False)
        if e["kind"] == "sherpa":
            need(f"{where}: model", e["model"])
        if e.get("python"):
            need(f"{where}: python", e["python"], isdir=False)
        if e["kind"] == "spokenly-app" and not os.path.isfile(e["cli"]):
            out.append(("warn", f"{where}: no Spokenly CLI at {e['cli']} (the engine reports itself unavailable)"))
        if e.get("bin") and not shutil.which(e["bin"]):
            out.append(("warn", f"{where}: {e['bin']} is not installed (the engine reports itself unavailable)"))
    data = Path(cfg["profile"]["data"])
    if not data.exists():
        out.append(("warn", f"profile.data: {data} does not exist yet (`{APP} config init` creates it, mode 700)"))
    elif stat.S_IMODE(data.stat().st_mode) != 0o700:
        out.append(("error", f"profile.data: {data} is mode {stat.S_IMODE(data.stat().st_mode):o}, not 700 "
                             f"(`{APP} config init` fixes it)"))
    if is_synced(data):
        out.append(("warn", f"profile.data: {data} is in a synced folder; private audio and labels would leave "
                            f"the machine"))
    return out
