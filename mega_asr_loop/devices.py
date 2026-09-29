"""A take's device: the source's record, the user's hint where there is none, and the device's class.

A source that records the device (megavoice's `.input.json`) gives `known: true` and the record as written. Every
other take's device is unknown. The profile can add what the user recalls recording on, a hint, per [[source]]:
each `[[source.device_hint]]` may be limited to a day range (`from`, `to`, inclusive) and to a rule over the take's
measured quality (`snr_db >= 30 and srmr > 2`); the first hint that holds for a take lands on it as
`hint`, `hint_source` and `basis` (the range and rule it met). A hint never sets `known`, and never replaces a
record. Every device carries `class`: close-talk, far-field or unknown; a known device takes it from `[devices]`
by its name, a hint from its own `class` or else from `[devices]` by the hint's text.

`inventory` derives the device of every take after quality is measured, so a rule sees this run's measurement.
"""
import operator
import os
import re

CLASSES = ("close-talk", "far-field", "unknown")
HINT_SOURCE = "user recollection"
DERIVED = ("hint", "hint_source", "basis", "class")  # what derive() adds to the source's record
RULE_FIELDS = ("peak_dbfs", "rms_dbfs", "clip_n", "clip_runs", "speech_s", "speech_frac", "speech_dbfs",
               "noise_dbfs", "snr_db", "bw_edge_hz", "hf_db", "srmr")
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
CLAUSE = re.compile(r"([a-z_]+)\s*(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)")
ROOT_KEY = {"megavoice": "store", "spokenly": "history", "folder": "path", "superwhisper": "path"}


def parse_rule(text):
    """'snr_db >= 30 and srmr > 2' -> [(field, op, value)]. Raises ValueError naming the bad clause."""
    out = []
    for part in re.split(r"\s+and\s+", text.strip()):
        m = CLAUSE.fullmatch(part.strip())
        if not m:
            raise ValueError(f"'{part.strip()}' is not '<quality field> <|<=|>|>= <number>'")
        field, op, value = m.groups()
        if field not in RULE_FIELDS:
            raise ValueError(f"'{field}' is not a quality field ({', '.join(RULE_FIELDS)})")
        out.append((field, op, float(value)))
    return out


def basis(hint):
    """The day range and rule a hint's takes met, as text."""
    f, t = hint["from"], hint["to"]
    parts = [f"day {f} to {t}" if f and t else f"day from {f}" if f else f"day to {t}"] if f or t else []
    if hint["rule"]:
        parts.append(" ".join(hint["rule"].split()))
    return " and ".join(parts) or "every take of the source"


def holds(hint, row):
    """Does the hint apply to the take: its day inside the range, its measured quality meeting the rule? A take
    with no day never meets a range; one without a measurement (or a value the rule reads) never meets a rule."""
    day = (row.get("source") or {}).get("day")
    if hint["from"] or hint["to"]:
        if not day or (hint["from"] and day < hint["from"]) or (hint["to"] and day > hint["to"]):
            return False
    if hint["rule"]:
        q = row.get("quality") or {}
        if q.get("error"):
            return False
        for field, op, value in parse_rule(hint["rule"]):
            x = q.get(field)
            if not isinstance(x, (int, float)) or isinstance(x, bool) or not OPS[op](x, value):
                return False
    return True


def is_known(device):
    """A record the source wrote: `known` not false and a capture `source`, or a named device and the `record`
    it came from (megavoice's serve log)."""
    d = device or {}
    return d.get("known") is not False and bool(d.get("source") or (d.get("record") and d.get("name")))


def name(device):
    """A known device's name, as `[devices]` keys it: `name`, else `pcm`, else `host`."""
    d = device or {}
    return d.get("name") or d.get("pcm") or d.get("host")


def derive(row, hints=(), classes=None):
    """The take's device table: its record with `class`, and the first hint that holds when there is no record."""
    classes = classes or {}
    rec = {k: v for k, v in (row.get("device") or {}).items() if k not in DERIVED}
    if is_known(rec):
        return {**rec, "class": classes.get(name(rec) or "", "unknown")}
    rec["known"] = False
    for h in hints:
        if holds(h, row):
            return {**rec, "hint": h["hint"], "hint_source": HINT_SOURCE, "basis": basis(h),
                    "class": h["class"] or classes.get(h["hint"], "unknown")}
    return {**rec, "class": "unknown"}


def _under(path, root):
    return isinstance(path, str) and path.startswith(os.path.join(root, ""))


def source_of(row, sources):
    """The [[source]] the take was read from: the first of its kind whose root holds one of the take's files."""
    src = row.get("source") or {}
    files = list((src.get("files") or {}).values())
    for s in sources:
        root = s.get(ROOT_KEY.get(s["kind"], ""))
        if s["kind"] == src.get("kind") and root and any(_under(f, root) for f in files):
            return s
    return None


def device_of(row, cfg=None):
    """derive() with the profile's hints for the take's source and its [devices] classes."""
    cfg = cfg or {}
    s = source_of(row, cfg.get("source", []))
    return derive(row, s["device_hint"] if s else (), cfg.get("devices", {}))
