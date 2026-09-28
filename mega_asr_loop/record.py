"""The record store: `takes.jsonl` under the data root, one row per recording, merged by id.

A rerun adds rows and updates fields; it never drops a row or a field it did not name. Tables merge key by key,
`outputs` merge by their identity (engine, model, kind, path, config_sha), `flags` keep their union, `device` is
replaced whole (it is restated in full each time: the source's record, then inventory's hint and class),
`reference` is replaced whole unless the stored one has text and a stronger tier (a rerun's pre-send edit never
overwrites a reviewed reference), and any other value the rerun names replaces the stored one. docs/record.md describes every field.
"""
import fcntl
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .score import TIERS

TAKES = "takes.jsonl"
FIELDS = ("id", "source", "audio", "device", "quality", "lang", "outputs", "reference", "context", "speaker",
          "split", "selection", "flags")
ID_RE = re.compile(r"(mv|sp|dir):[^\n]+")
OUTPUT_KEY = ("engine", "model", "kind", "path", "config_sha")


class RecordError(Exception):
    pass


def validate(row):
    """A row is a table with a well-formed id and only the fields docs/record.md names."""
    if not isinstance(row, dict):
        raise RecordError(f"a take row must be a table, not {type(row).__name__}")
    rid = row.get("id")
    if not isinstance(rid, str) or not ID_RE.fullmatch(rid):
        raise RecordError(f"take id must be mv:<ts>, sp:<uuid> or dir:<name>: {rid!r}")
    extra = [k for k in row if k not in FIELDS]
    if extra:
        raise RecordError(f"take {rid}: unknown field(s) {', '.join(extra)}")
    if "outputs" in row and not (isinstance(row["outputs"], list) and all(isinstance(o, dict) for o in row["outputs"])):
        raise RecordError(f"take {rid}: outputs must be a list of tables")
    if "flags" in row and not (isinstance(row["flags"], list) and all(isinstance(f, str) for f in row["flags"])):
        raise RecordError(f"take {rid}: flags must be a list of strings")


def _rank(ref):
    """A reference's strength: its tier's place in score.TIERS, -1 for none, no text or an unknown tier."""
    if not isinstance(ref, dict) or not (ref.get("text") or "").strip() or ref.get("tier") not in TIERS:
        return -1
    return TIERS.index(ref["tier"])


def _okey(o):
    return tuple(o.get(k) for k in OUTPUT_KEY)


def _merge_value(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        out = dict(old)
        for k, v in new.items():
            out[k] = _merge_value(old[k], v) if k in old else v
        return out
    return new


def merge_row(old, new):
    """The stored row `old` updated by the rerun's row `new` (same id)."""
    out = dict(old)
    for k, v in new.items():
        if k == "outputs":
            outs = list(old.get("outputs", []))
            at = {_okey(o): i for i, o in enumerate(outs)}
            for o in v:
                i = at.get(_okey(o))
                if i is None:
                    at[_okey(o)] = len(outs)
                    outs.append(o)
                else:
                    outs[i] = _merge_value(outs[i], o)
            out["outputs"] = outs
        elif k == "flags":
            out["flags"] = list(dict.fromkeys([*old.get("flags", []), *v]))
        elif k == "device":
            out["device"] = v
        elif k == "reference":
            out["reference"] = v if _rank(v) >= _rank(old.get("reference")) else old["reference"]
        else:
            out[k] = _merge_value(old[k], v) if k in old else v
    return out


def path(data_root):
    return Path(data_root) / TAKES


def load(data_root):
    """{id: row} in file order; an absent store is empty."""
    p = path(data_root)
    rows = {}
    if not p.exists():
        return rows
    with p.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate(row)
            except (json.JSONDecodeError, RecordError) as e:
                raise RecordError(f"{p}:{n}: {e}") from None
            if row["id"] in rows:
                raise RecordError(f"{p}:{n}: duplicate id {row['id']}")
            rows[row["id"]] = row
    return rows


@contextmanager
def _locked(data_root):
    with open(Path(data_root) / (TAKES + ".lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _write(data_root, rows):
    p = path(data_root)
    fd, tmp = tempfile.mkstemp(prefix=TAKES + ".", dir=data_root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows.values():
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
    except BaseException:
        os.unlink(tmp)
        raise


def merge(data_root, new_rows):
    """Merge rows into the store by id, under a lock, written atomically. Returns {added, updated, total}."""
    new_rows = list(new_rows)
    for r in new_rows:
        validate(r)
    with _locked(data_root):
        rows = load(data_root)
        added = updated = 0
        for r in new_rows:
            if r["id"] in rows:
                merged = merge_row(rows[r["id"]], r)
                updated += merged != rows[r["id"]]
                rows[r["id"]] = merged
            else:
                rows[r["id"]] = r
                added += 1
        _write(data_root, rows)
    return {"added": added, "updated": updated, "total": len(rows)}
