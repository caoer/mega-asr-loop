"""Splits: `dev` or `heldout`, assigned once per take by a hash rule and never moved.

The rule depends on the source kind (decision 8):
  spokenly, superwhisper
             the whole day goes to one side: heldout when sha256("<salt>:<YYYY-MM-DD>") < fraction, so a
             re-dictation minutes after a bad take cannot straddle the two (scripts/spokenly's rule);
  folder     the same by day when the name carries one, else by the take;
  megavoice  stratified by (day, the engine that delivered): in each stratum the takes are ordered by
             sha256("<salt>:<ts>") and the first round(fraction * n) are held out (the session's calib-dataset
             rule). A take recorded later joins its stratum so that the stratum's held-out count stays
             round(fraction * n), without moving an assigned take.
A rule is its unit, salt and fraction. `[split] salt` and `heldout` (or `salt_<kind>`, `heldout_<kind>`) name the
corpus: a new salt reassigns every take of that kind, a new corpus; a changed fraction under the same salt is
refused. `train` and `valid` are never assigned here: `export` draws them inside `dev`.
"""
import hashlib
from collections import Counter, defaultdict

from . import record as R
from . import report as P

UNIT = {"spokenly": "day", "folder": "day", "megavoice": "day-engine", "superwhisper": "day"}


class SplitRuleChanged(Exception):
    pass


def unit_hash(salt, key):
    return int.from_bytes(hashlib.sha256(f"{salt}:{key}".encode()).digest()[:8], "big") / 2**64


def natural(rid):
    return rid.split(":", 1)[1]


def params(cfg, kind):
    s = cfg["split"]
    return s.get(f"salt_{kind}") or s["salt"], s.get(f"heldout_{kind}") or s["heldout"]


def rule(kind, salt, frac):
    return f"{UNIT[kind]}/{salt}/{frac}"


def _salt_of(r):
    parts = (r or "").split("/")
    return "/".join(parts[1:-1]) if len(parts) >= 3 else None


def delivered_engine(row):
    for o in row.get("outputs") or []:
        if o.get("kind") == "recorded" and o.get("delivered"):
            return o.get("engine") or "unknown"
    return "unknown"


def assign(rows, cfg):
    """{id: split} for every take that needs one (new, or its kind's salt changed). Raises SplitRuleChanged, before
    anything is written, when a stored rule differs from the current one under the same salt."""
    todo, strata = [], defaultdict(list)
    for row in rows:
        kind = P.kind(row)
        salt, frac = params(cfg, kind)
        want = rule(kind, salt, frac)
        cur = (row.get("split") or {}).get("rule")
        if cur == want:
            if UNIT[kind] == "day-engine":
                strata[(want, (row.get("source") or {}).get("day"), delivered_engine(row))].append(row)
            continue
        if cur and _salt_of(cur) == salt:
            raise SplitRuleChanged(f"split rule changed for {kind} takes under salt {salt!r} ({cur} -> {want}): "
                                   f"bump [split] salt to make a new corpus")
        todo.append((row, kind, salt, frac, want))
        if UNIT[kind] == "day-engine":
            strata[(want, (row.get("source") or {}).get("day"), delivered_engine(row))].append(row)
    out = {}
    fresh = {row["id"] for row, *_ in todo}
    for row, kind, salt, frac, want in todo:
        if UNIT[kind] == "day":
            key = (row.get("source") or {}).get("day") or natural(row["id"])
            out[row["id"]] = {"tag": "heldout" if unit_hash(salt, key) < frac else "dev", "rule": want}
    for (want, _day, _eng), members in strata.items():
        new = [r for r in members if r["id"] in fresh]
        if not new:
            continue
        salt, frac = _salt_of(want), float(want.rsplit("/", 1)[1])
        held = sum(1 for r in members if r["id"] not in fresh and r["split"]["tag"] == "heldout")
        need = min(len(new), max(0, round(frac * len(members)) - held))
        order = sorted(new, key=lambda r: hashlib.sha256(f"{salt}:{natural(r['id'])}".encode()).hexdigest())
        for i, r in enumerate(order):
            out[r["id"]] = {"tag": "heldout" if i < need else "dev", "rule": want}
    return out


def run(cfg):
    """Assign splits to the takes that need one and merge them into the store. Returns counts per kind."""
    data = cfg["profile"]["data"]
    rows = list(R.load(data).values())
    new = assign(rows, cfg)
    if new:
        R.merge(data, [{"id": i, "split": s} for i, s in new.items()])
    rows = list(R.load(data).values())
    summary = defaultdict(Counter)
    for r in rows:
        tag = (r.get("split") or {}).get("tag", "none")
        summary[P.kind(r)][tag] += 1
        summary[P.kind(r)][tag + "_h"] += P.dur(r) or 0
    return {"assigned": len(new), "by_kind": {k: dict(v) for k, v in summary.items()}}
