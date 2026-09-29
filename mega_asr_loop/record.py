"""The record stores under the data root, schema 2 (docs/dataset.md): takes.jsonl, segments.jsonl, labels.jsonl and
decisions.jsonl, with dataset.json marking the version.

- **Takes** merge by id: a rerun adds rows and updates fields; it never drops a row or a field it did not name.
  Tables merge key by key, `outputs` merge by their identity (engine, model, kind, path, config_sha), `flags` keep
  their union, `device` is replaced whole (it is restated in full each time: the source's record, then inventory's
  hint and class), `reference` is replaced whole unless the stored one has text and a stronger tier (a rerun's
  pre-send edit never overwrites a reviewed reference), and any other value the rerun names replaces the stored
  one. docs/record.md describes every field. `reference` is the view `labels resolve` writes from labels.jsonl.
- **Segments** merge by id and are immutable: the id carries the cut rule and the take's audio revision, so a
  re-cut writes new ids; writing a take's segments under one (rule, audio) marks its segments under any other
  `superseded`.
- **Labels** and **decisions** are append-only with idempotent ids: a row already stored is a no-op, a row that
  reuses an id with other content is refused, and only a label's `votes` merge onto a stored row.

Every row carries `v: 2`; the writers stamp it. A schema-1 store (takes.jsonl without dataset.json) or a migration
cut short refuses every read and write until `mega-asr-loop migrate` has run.
"""
import fcntl
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import dataset as D
from .score import TIERS

TAKES, SEGMENTS, LABELS, DECISIONS = D.STORES
V = D.SCHEMA
FIELDS_V1 = ("id", "source", "audio", "device", "quality", "lang", "outputs", "reference", "context", "speaker",
             "split", "selection", "flags")
FIELDS = FIELDS_V1 + ("v",)
# A take id is <prefix>:<id>, the prefix registered by its source kind; a new source adds its kind here.
ID_KINDS = {"megavoice": "mv", "spokenly": "sp", "folder": "dir", "superwhisper": "sw"}
OUTPUT_KEY = ("engine", "model", "kind", "path", "config_sha")

SEGMENT_FIELDS = ("id", "take", "n", "start_s", "end_s", "dur_s", "category", "origin", "cut", "wav", "sha256",
                  "superseded", "v")
CATEGORIES = ("whole", "chunk-pause", "chunk-forced", "tail")

LABEL_TIERS = ("engine",) + TIERS  # weakest first; `engine` never reaches a gate, score or the reference view
LABEL_FIELDS = ("id", "unit", "target", "text", "uncertain", "tier", "convention", "votes", "provenance", "review",
                "meta", "pass", "params", "derived_from", "at", "v")
UNITS = ("take", "segment")
PROVENANCE_KEYS = ("kind", "engine", "model", "family", "path", "config_sha", "round", "batch", "annotator",
                   "source", "notes")
PROVENANCE_KINDS = ("engine", "annotator", "reviewer", "user", "consensus", "derived")
REVIEW_KEYS = ("reviewed", "agreement", "resolved")
META_KEYS = ("correct", "label_source", "labeled_at")

DECISION_FIELDS = ("id", "unit", "target", "kind", "pass", "params", "why", "at", "v")
DECISION_KINDS = ("drop", "keep")


class RecordError(Exception):
    pass


def take_id_ok(rid):
    kinds = "|".join(re.escape(p) for p in ID_KINDS.values())
    return isinstance(rid, str) and re.fullmatch(rf"({kinds}):[^\n#]+", rid) is not None


def _version(row, what, rid, stored):
    if "v" in row and row["v"] != V:
        raise RecordError(f"{what} {rid}: v must be {V}, not {row['v']!r}")
    if stored and "v" not in row:
        raise RecordError(f"{what} {rid}: no v (a schema-1 row; run `mega-asr-loop migrate`)")


def _fields(row, allowed, what, rid):
    extra = [k for k in row if k not in allowed]
    if extra:
        raise RecordError(f"{what} {rid}: unknown field(s) {', '.join(extra)}")


def _table(row, key, what, rid, keys=None):
    t = row.get(key)
    if t is None:
        return
    if not isinstance(t, dict):
        raise RecordError(f"{what} {rid}: {key} must be a table")
    if keys is not None:
        _fields(t, keys, what, f"{rid} {key}:")


def cancelled(row):
    """A take the user cancelled and that was not delivered since: flagged `cancelled` and not `resent`. Exports,
    gates and reports leave it out; a cancelled take that was resent is real dictation."""
    flags = row.get("flags") or []
    return "cancelled" in flags and "resent" not in flags


def validate(row, stored=False, schema=V):
    """A take row: a table with a well-formed id and only the fields docs/record.md names. `stored` rows must carry
    `v`; `schema=1` checks a row as the schema-1 store held it (for `migrate`)."""
    if not isinstance(row, dict):
        raise RecordError(f"a take row must be a table, not {type(row).__name__}")
    rid = row.get("id")
    if not take_id_ok(rid):
        raise RecordError(f"take id must be <kind>:<id> with kind {', '.join(ID_KINDS.values())}: {rid!r}")
    _fields(row, FIELDS if schema == V else FIELDS_V1, "take", rid)
    if schema == V:
        _version(row, "take", rid, stored)
        if (row.get("reference") or {}).get("tier") == "engine":
            raise RecordError(f"take {rid}: the reference view never holds an engine-tier label")
    if "outputs" in row and not (isinstance(row["outputs"], list) and all(isinstance(o, dict) for o in row["outputs"])):
        raise RecordError(f"take {rid}: outputs must be a list of tables")
    if "flags" in row and not (isinstance(row["flags"], list) and all(isinstance(f, str) for f in row["flags"])):
        raise RecordError(f"take {rid}: flags must be a list of strings")


def segment_id(take, rule, audio_sha, n):
    """<take>#<rule>#<audio_rev>#<n>: audio_rev is the first 8 hex of the take's audio sha256, n counts from 1."""
    return f"{take}#{rule}#{audio_sha[:8]}#{n}"


def _cut_of(sid):
    """(rule, audio_rev) of a segment id."""
    return tuple(sid.rsplit("#", 3)[1:3])


def validate_segment(row, stored=False):
    if not isinstance(row, dict):
        raise RecordError(f"a segment row must be a table, not {type(row).__name__}")
    sid = row.get("id")
    _fields(row, SEGMENT_FIELDS, "segment", sid)
    _version(row, "segment", sid, stored)
    take, n, cut = row.get("take"), row.get("n"), row.get("cut")
    if not take_id_ok(take):
        raise RecordError(f"segment {sid}: take must be a take id: {take!r}")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise RecordError(f"segment {sid}: n must be an integer from 1: {n!r}")
    if not isinstance(cut, dict) or not isinstance(cut.get("rule"), str) or not re.fullmatch(r"[^#\s]+", cut["rule"]):
        raise RecordError(f"segment {sid}: cut.rule must be a word without '#'")
    parts = sid.rsplit("#", 3) if isinstance(sid, str) else []
    if len(parts) != 4 or sid != segment_id(take, cut["rule"], parts[2], n) \
            or not re.fullmatch(r"[0-9a-f]{8}", parts[2]):
        raise RecordError(f"segment id must be <take>#<rule>#<audio_rev>#<n> for its take, cut.rule and n: {sid!r}")
    if row.get("category") not in CATEGORIES:
        raise RecordError(f"segment {sid}: category must be one of {', '.join(CATEGORIES)}")
    origin = row.get("origin")
    if not isinstance(origin, dict) or set(origin) != {"start", "end"}:
        raise RecordError(f"segment {sid}: origin must be a table of start and end reasons")
    for k in ("start_s", "end_s"):
        if not isinstance(row.get(k), (int, float)) or isinstance(row.get(k), bool):
            raise RecordError(f"segment {sid}: {k} must be a number")
    if "superseded" in row and not isinstance(row["superseded"], bool):
        raise RecordError(f"segment {sid}: superseded must be true or false")


def _target_ok(unit, target):
    if unit == "take":
        return take_id_ok(target)
    return isinstance(target, str) and target.count("#") == 3 and take_id_ok(target.split("#", 1)[0])


def validate_label(row, stored=False):
    if not isinstance(row, dict):
        raise RecordError(f"a label row must be a table, not {type(row).__name__}")
    lid = row.get("id")
    _fields(row, LABEL_FIELDS, "label", lid)
    _version(row, "label", lid, stored)
    unit, target = row.get("unit"), row.get("target")
    if unit not in UNITS:
        raise RecordError(f"label {lid}: unit must be take or segment: {unit!r}")
    if not _target_ok(unit, target):
        raise RecordError(f"label {lid}: target must be a {unit} id: {target!r}")
    if not isinstance(lid, str) or not lid.startswith(target + ":"):
        raise RecordError(f"label id must start with its target and ':': {lid!r}")
    if not isinstance(row.get("text"), str):
        raise RecordError(f"label {lid}: text must be a string")
    if row.get("tier") is not None and row["tier"] not in LABEL_TIERS:
        raise RecordError(f"label {lid}: tier must be one of {', '.join(LABEL_TIERS)} or null: {row['tier']!r}")
    _table(row, "provenance", "label", lid, PROVENANCE_KEYS)
    _table(row, "review", "label", lid, REVIEW_KEYS)
    _table(row, "meta", "label", lid, META_KEYS)
    _table(row, "params", "label", lid)
    kind = (row.get("provenance") or {}).get("kind")
    if kind is not None and kind not in PROVENANCE_KINDS:
        raise RecordError(f"label {lid}: provenance.kind must be one of {', '.join(PROVENANCE_KINDS)}: {kind!r}")
    votes = row.get("votes")
    if votes is not None and not (isinstance(votes, dict) and all(
            isinstance(k, str) and isinstance(v, str) and set(v) <= {"0", "1"} for k, v in votes.items())):
        raise RecordError(f"label {lid}: votes must map a family to a string of 0 and 1")
    df = row.get("derived_from", [])
    if not (isinstance(df, list) and all(isinstance(x, str) for x in df)):
        raise RecordError(f"label {lid}: derived_from must be a list of label ids")
    if df and not row.get("pass"):
        raise RecordError(f"label {lid}: a derived label names its pass")
    if not isinstance(row.get("uncertain", []), list):
        raise RecordError(f"label {lid}: uncertain must be a list")


def validate_decision(row, stored=False):
    if not isinstance(row, dict):
        raise RecordError(f"a decision row must be a table, not {type(row).__name__}")
    did = row.get("id")
    _fields(row, DECISION_FIELDS, "decision", did)
    _version(row, "decision", did, stored)
    unit, target = row.get("unit"), row.get("target")
    if unit not in UNITS or not _target_ok(unit, target):
        raise RecordError(f"decision {did}: unit must be take or segment and target its id: {unit!r} {target!r}")
    if not isinstance(did, str) or not did.startswith(target + ":"):
        raise RecordError(f"decision id must start with its target and ':': {did!r}")
    if row.get("kind") not in DECISION_KINDS:
        raise RecordError(f"decision {did}: kind must be drop or keep")
    if not row.get("pass"):
        raise RecordError(f"decision {did}: names no pass")
    _table(row, "params", "decision", did)


VALIDATORS = {TAKES: validate, SEGMENTS: validate_segment, LABELS: validate_label, DECISIONS: validate_decision}


def require(data_root):
    """The store's state, refusing a schema-1 store and a migration cut short."""
    try:
        s = D.state(data_root)
    except D.DatasetError as e:
        raise RecordError(str(e)) from None
    if s == "v1":
        raise RecordError(f"{data_root}: a schema-1 store; run `mega-asr-loop migrate` first (docs/dataset.md)")
    if s == "partial":
        raise RecordError(f"{data_root}: migration incomplete: rerun `mega-asr-loop migrate`")
    return s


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


def path(data_root, name=TAKES):
    return Path(data_root) / name


def read_store(data_root, name, schema=V):
    """{id: row} of one store file in file order, without the version check (`migrate` reads schema 1 with it)."""
    p = path(data_root, name)
    rows = {}
    if not p.exists():
        return rows
    check = VALIDATORS[name]
    with p.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if schema == V:
                    check(row, stored=True)
                else:
                    validate(row, schema=schema)
            except (json.JSONDecodeError, RecordError) as e:
                raise RecordError(f"{p}:{n}: {e}") from None
            if row["id"] in rows:
                raise RecordError(f"{p}:{n}: duplicate id {row['id']}")
            rows[row["id"]] = row
    return rows


def load(data_root):
    """{id: take row} in file order; an absent store is empty."""
    require(data_root)
    return read_store(data_root, TAKES)


def load_segments(data_root):
    require(data_root)
    return read_store(data_root, SEGMENTS)


def load_labels(data_root):
    require(data_root)
    return read_store(data_root, LABELS)


def load_decisions(data_root):
    require(data_root)
    return read_store(data_root, DECISIONS)


@contextmanager
def locked(data_root, name=TAKES):
    with open(Path(data_root) / (name + ".lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def write_store(data_root, name, rows):
    """Replace one store file whole with `rows` (an iterable of rows or an {id: row} dict), atomically, mode 600."""
    p = path(data_root, name)
    rows = rows.values() if isinstance(rows, dict) else rows
    fd, tmp = tempfile.mkstemp(prefix=name + ".", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
    except BaseException:
        os.unlink(tmp)
        raise


def _stamped(rows, check):
    out = []
    for r in rows:
        if isinstance(r, dict):
            r = {**r, "v": r.get("v", V)}
        check(r)
        out.append(r)
    return out


def _begin(data_root):
    require(data_root)
    D.ensure(data_root)


def merge(data_root, new_rows):
    """Merge take rows into the store by id, under a lock, written atomically. Returns {added, updated, total}."""
    new_rows = _stamped(new_rows, validate)
    _begin(data_root)
    with locked(data_root, TAKES):
        rows = read_store(data_root, TAKES)
        added = updated = 0
        for r in new_rows:
            if r["id"] in rows:
                merged = merge_row(rows[r["id"]], r)
                updated += merged != rows[r["id"]]
                rows[r["id"]] = merged
            else:
                rows[r["id"]] = r
                added += 1
        write_store(data_root, TAKES, rows)
    return {"added": added, "updated": updated, "total": len(rows)}


def merge_segments(data_root, new_rows):
    """Add segment rows by id. A stored id takes no change but `superseded`; a take's segments under another
    (rule, audio_rev) than the ones written here become superseded. Returns {added, superseded, total}."""
    new_rows = _stamped(new_rows, validate_segment)
    _begin(data_root)
    with locked(data_root, SEGMENTS):
        rows = read_store(data_root, SEGMENTS)
        added = 0
        current = {}
        for r in new_rows:
            current.setdefault(r["take"], set()).add(_cut_of(r["id"]))
            old = rows.get(r["id"])
            if old is None:
                rows[r["id"]] = {**r, "superseded": r.get("superseded", False)}
                added += 1
                continue
            diff = sorted(k for k in set(old) | set(r) if k not in ("superseded", "v") and old.get(k) != r.get(k))
            if diff:
                raise RecordError(f"segment {r['id']}: immutable under its rule; {', '.join(diff)} differ "
                                  f"(a new cut is a new rule or audio_rev)")
        superseded = 0
        for sid, s in rows.items():
            live = current.get(s["take"])
            if live and _cut_of(sid) not in live and not s.get("superseded"):
                rows[sid] = {**s, "superseded": True}
                superseded += 1
        write_store(data_root, SEGMENTS, rows)
    return {"added": added, "superseded": superseded, "total": len(rows)}


def _append(data_root, name, new_rows, check, mergeable=()):
    what = name.split(".")[0][:-1]  # label, decision
    new_rows = _stamped(new_rows, check)
    _begin(data_root)
    with locked(data_root, name):
        rows = read_store(data_root, name)
        added = updated = 0
        for r in new_rows:
            old = rows.get(r["id"])
            if old is None:
                missing = [p for p in r.get("derived_from") or [] if p not in rows]
                if missing:
                    raise RecordError(f"{what} {r['id']}: derived from unknown label(s) {', '.join(missing)}")
                rows[r["id"]] = r
                added += 1
                continue
            diff = sorted(k for k in set(old) | set(r) if k not in ("at", "v", *mergeable) and old.get(k) != r.get(k))
            if diff:
                raise RecordError(f"{what} {r['id']}: append-only; stored with other {', '.join(diff)} "
                                  f"(changed content is a new row with a new id)")
            merged = dict(old)
            for k in mergeable:
                if r.get(k):
                    merged[k] = {**(old.get(k) or {}), **r[k]}
            if merged != old:
                rows[r["id"]] = merged
                updated += 1
        write_store(data_root, name, rows)
    return {"added": added, "updated": updated, "total": len(rows)}


def append_labels(data_root, new_rows):
    """Append label rows; a stored id is a no-op, save that `votes` merge family by family. A derived row's
    parents must be stored or earlier in the same call. Returns {added, updated, total}."""
    return _append(data_root, LABELS, new_rows, validate_label, mergeable=("votes",))


def append_decisions(data_root, new_rows):
    """Append decision rows; a stored id is a no-op. Returns {added, updated, total}."""
    return _append(data_root, DECISIONS, new_rows, validate_decision)
