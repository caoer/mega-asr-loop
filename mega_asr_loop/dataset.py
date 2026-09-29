"""`dataset.json`: the data root's schema version, rules, family map, sources, calibration rounds, counts and
migration log (docs/dataset.md).

The file marks a schema-2 store. A data root with takes.jsonl and no dataset.json is a schema-1 store, which only
`migrate` reads; a root with neither is fresh, and the first write creates dataset.json before any store file.
`migrate` writes dataset.json last, so a migration cut short leaves no marker and is resumed from its backup.
"""
import datetime
import json
import os
import tempfile
from pathlib import Path

SCHEMA = 2
FILE = "dataset.json"
STORES = ("takes.jsonl", "segments.jsonl", "labels.jsonl", "decisions.jsonl")
BACKUP = "backup"
MARKER = "migrate.json"  # in a backup dir: {"status": "started" | "done", "from", "at"}


class DatasetError(Exception):
    pass


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def path(data_root):
    return Path(data_root) / FILE


def skeleton():
    return {"schema": SCHEMA, "created": now(), "salts": {}, "rules": {}, "families": {}, "sources": {},
            "calibration": {}, "counts": {}, "migrations": []}


def load(data_root):
    """The parsed dataset.json, or None when there is none."""
    p = path(data_root)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DatasetError(f"{p}: unreadable: {e}") from None
    if not isinstance(d, dict) or not isinstance(d.get("schema"), int):
        raise DatasetError(f"{p}: no integer 'schema'")
    return d


def started_backup(data_root):
    """The backup dir of a migration that started and wrote no dataset.json, or None."""
    b = Path(data_root) / BACKUP
    if not b.is_dir():
        return None
    for d in sorted(b.iterdir(), reverse=True):
        m = d / MARKER
        if m.is_file():
            try:
                if json.loads(m.read_text(encoding="utf-8")).get("status") == "started":
                    return d
            except (OSError, ValueError):
                continue
    return None


def state(data_root):
    """'fresh' (nothing yet), 'v1' (takes.jsonl, no dataset.json), 'partial' (a migration cut short) or 'v2'."""
    d = load(data_root)
    if d is not None:
        if d["schema"] > SCHEMA:
            raise DatasetError(f"{path(data_root)}: schema {d['schema']} is newer than this mega-asr-loop "
                               f"(schema {SCHEMA}); update it")
        return "v2" if d["schema"] == SCHEMA else "v1"
    root = Path(data_root)
    if started_backup(root) or any((root / s).exists() for s in STORES[1:]):
        return "partial"
    return "v1" if (root / STORES[0]).exists() else "fresh"


def write(data_root, d):
    """Replace dataset.json atomically, mode 600."""
    p = path(data_root)
    fd, tmp = tempfile.mkstemp(prefix=FILE + ".", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
    except BaseException:
        os.unlink(tmp)
        raise


def ensure(data_root):
    """A fresh root gets its dataset.json (schema 2) before its first store file."""
    if state(data_root) == "fresh":
        write(data_root, skeleton())
