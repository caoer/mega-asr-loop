"""The inventory step over takes.jsonl: measure quality, tag language, derive devices, flag overlap, report.

Quality is measured for rows that have none, whose method is older than quality.METHOD, or whose last
measurement failed; `force` measures every row. Language is re-tagged on every run (it is cheap and follows
the row's latest text). The device is derived on every run from the profile (devices.py), after this run's
measurement, so a hint follows the profile as it is now. Every result merges into the store by id, so a rerun
adds and never drops.
"""
from datetime import datetime

from . import devices, lang, quality, record, report


def _stale(row, force):
    q = row.get("quality") or {}
    return force or q.get("method") != quality.METHOD or bool(q.get("error"))


def _interval(row):
    at = (row.get("source") or {}).get("recorded_at")
    d = report.dur(row)
    if not at or not d:
        return None
    try:
        t = datetime.fromisoformat(at)
    except ValueError:
        return None
    t = t.astimezone()  # a naive time is local time
    return t.timestamp(), t.timestamp() + d


def overlaps(rows):
    """Pairs of rows from different sources whose recording intervals intersect (start = source.recorded_at).

    Returns ({id, ...}, pair count, seconds in common)."""
    iv = sorted((*_interval(r), r["id"], report.kind(r)) for r in rows if _interval(r))
    ids, pairs, secs = set(), 0, 0.0
    active = []
    for s, e, rid, k in iv:
        active = [a for a in active if a[1] > s]
        for a in active:
            if a[3] != k:
                ids.update((rid, a[2]))
                pairs += 1
                secs += min(e, a[1]) - s
        active.append((s, e, rid, k))
    return ids, pairs, secs


def run(data_root, workers=1, force=False, measure_audio=True, progress=None, cfg=None):
    """Measure, tag, derive devices, flag and report; `cfg` is the profile (None: no hints, no [devices]).
    Returns a summary dict."""
    rows = record.load(data_root)
    todo = [r for r in rows.values() if _stale(r, force)] if measure_audio else []
    got = quality.measure_many([(r.get("source") or {}).get("wav") for r in todo], workers, progress)
    qual = {r["id"]: q for r, q in zip(todo, got)}
    ov_ids, pairs, secs = overlaps(rows.values())
    upd = []
    for rid, r in rows.items():
        u = {"id": rid, "lang": lang.tag_row(r)}
        if rid in qual:
            u["quality"] = qual[rid]
        dev = devices.device_of({**r, "quality": {**(r.get("quality") or {}), **qual.get(rid, {})}}, cfg)
        if dev != r.get("device"):
            u["device"] = dev
        if rid in ov_ids:
            u["flags"] = ["overlap"]
        upd.append(u)
    merged = record.merge(data_root, upd) if upd else {"added": 0, "updated": 0, "total": 0}
    rows = record.load(data_root)
    ov = {"pairs": pairs, "rows": len(ov_ids), "seconds": secs}
    paths = report.write(data_root, rows.values(), ov)
    return {"rows": len(rows), "measured": len(todo), "failed": sum(1 for q in got if q.get("error")),
            "updated": merged["updated"], "overlap": ov, "reports": [str(p) for p in paths]}
