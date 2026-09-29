"""`calibrate sample`: a stratified, seeded draw of takes to build references for.

Strata are (split, language). Each split's size (profile [calibrate] dev / heldout) is shared out over its
languages: a language whose proportional share is below `floor` of the split's size gets that floor (or every
take it has), and the rest is proportional to the pool, largest remainder first. Within a stratum the takes are
sorted by (day, duration, id) and picked at even intervals from a seeded start, which spreads days and lengths
without weighting either. Forced ids are always drawn and count toward their stratum. Batches for the annotators
are dealt by a seeded hash, so every batch mixes days, languages and lengths; the blind reviewer's subset is a
systematic draw by the same hash within each split. The same store and profile always give the same sample.
"""
import hashlib
import json
import math
import random
from collections import Counter, defaultdict

from . import CalibrationError, load_sample, round_dir, tag, write_private

SPLITS = ("dev", "heldout")
LANGS = ("mixed", "zh", "en")


def has_text(row):
    return any((o.get("text") or o.get("text_raw") or "").strip() and not o.get("error")
               for o in row.get("outputs", []))


def ineligible(row, forced=False):
    """Why a take cannot be drawn, or None. A forced take skips only the flag rule."""
    if tag(row.get("split")) not in SPLITS:
        return "no split"
    if tag(row.get("lang")) not in LANGS:
        return "no language"
    if not has_text(row) and not ((row.get("reference") or {}).get("text") or "").strip():
        return "no text"
    flagged = {"empty", "mic-test"} & set(row.get("flags", []))
    if flagged and not forced:
        return "flag " + ",".join(sorted(flagged))
    return None


def allocate(counts, size, floor):
    """{lang: takes} for one split: floors first, then proportional with the largest remainder."""
    present = [lg for lg in LANGS if counts.get(lg)]
    if size >= sum(counts[lg] for lg in present):
        return {lg: counts[lg] for lg in present}
    fl = math.ceil(round(floor * size, 9)) if floor > 0 else 0
    alloc, rest, left = {}, list(present), size
    while rest:
        tot = sum(counts[lg] for lg in rest)
        low = [lg for lg in rest if counts[lg] * left / tot < fl]
        if not low:
            break
        for lg in low:
            alloc[lg] = min(counts[lg], fl)
            left -= alloc[lg]
            rest.remove(lg)
    if rest:
        tot = sum(counts[lg] for lg in rest)
        share = {lg: counts[lg] * left / tot for lg in rest}
        for lg in rest:
            alloc[lg] = min(counts[lg], int(share[lg]))
        spare = left - sum(alloc[lg] for lg in rest)
        for lg in sorted(rest, key=lambda x: (-(share[x] - int(share[x])), LANGS.index(x))):
            if spare <= 0:
                break
            if alloc[lg] < counts[lg]:
                alloc[lg] += 1
                spare -= 1
    return alloc


def rank(seed, tid):
    return hashlib.sha256(f"{seed}:{tid}".encode()).hexdigest()


def systematic(items, k, key, seed):
    """k items spread evenly over items sorted by key, from a seeded start (calib-errors' draw)."""
    items = sorted(items, key=key)
    if k >= len(items):
        return items
    if k <= 0:
        return []
    step = len(items) / k
    start = random.Random(f"{seed}:{key(items[0])}:{k}").random() * step
    picks, seen = [], set()
    for i in range(k):
        j = min(int(start + i * step), len(items) - 1)
        while j in seen:
            j += 1
        seen.add(j)
        picks.append(items[j])
    return picks


def draw(rows, conf):
    """(sample rows, report dict) from the store's rows and the profile's [calibrate] table."""
    force = set(conf["force"])
    seed = conf["seed"]
    rows = list(rows)
    why = Counter()
    by = defaultdict(list)
    for r in rows:
        w = ineligible(r, r["id"] in force)
        if w:
            why[w] += 1
        else:
            by[(tag(r["split"]), tag(r["lang"]))].append(r)
    missing_force = sorted(force - {r["id"] for rs in by.values() for r in rs})
    if not by:
        hint = " (run `mega-asr-loop split` first)" if why.get("no split") == len(rows) and rows else ""
        raise CalibrationError(f"calibrate: no eligible takes among {len(rows)}{hint}: "
                               + ", ".join(f"{k} {v}" for k, v in why.most_common()))
    chosen, alloc = [], {}
    for sp in SPLITS:
        counts = {lg: len(by[(sp, lg)]) for lg in LANGS}
        a = allocate(counts, conf[sp], conf["floor"])
        for lg, k in a.items():
            forced = [r for r in by[(sp, lg)] if r["id"] in force]
            rest = [r for r in by[(sp, lg)] if r["id"] not in force]
            got = forced + systematic(rest, k - len(forced), lambda r: (_day(r), _dur(r), r["id"]), seed)
            alloc[f"{sp}/{lg}"] = {"pool": counts[lg], "drawn": len(got), "forced": len(forced)}
            chosen += got
    chosen.sort(key=lambda r: r["id"])
    dealt = sorted(chosen, key=lambda r: rank(seed, r["id"]))
    nb = max(1, math.ceil(len(dealt) / conf["batch"]))
    batch = {r["id"]: f"batch-{b + 1}" for b in range(nb) for r in dealt[b::nb]}
    review = set()
    for sp, k in (("dev", conf["review_dev"]), ("heldout", conf["review_heldout"])):
        review |= {r["id"] for r in systematic([r for r in chosen if tag(r["split"]) == sp], k,
                                               lambda r: rank(seed, r["id"]), seed)}
    out = [{"id": r["id"], "split": tag(r["split"]), "lang": tag(r["lang"]), "day": _day(r), "dur_s": _dur(r),
            "forced": r["id"] in force, "batch": batch[r["id"]], "review": r["id"] in review} for r in chosen]
    return out, {"pool": sum(len(v) for v in by.values()), "ineligible": dict(why), "strata": alloc,
                 "batches": nb, "review": len(review), "missing_force": missing_force,
                 "minutes": round(sum(s["dur_s"] or 0 for s in out) / 60, 1)}


def _day(r):
    return (r.get("source") or {}).get("day") or ""


def _dur(r):
    return (r.get("audio") or {}).get("dur_s") or 0.0


def of_source(rows, conf, kind):
    """(rows, conf) limited to one source kind: a corpus's own round. A forced id of another kind is out of the
    round, not missing."""
    rows = list(rows)
    other = {r["id"] for r in rows if (r.get("source") or {}).get("kind") != kind}
    return [r for r in rows if r["id"] not in other], {**conf, "force": [f for f in conf["force"] if f not in other]}


def run(data_root, rows, conf, name, source=None):
    """Draw and write `<round>/sample.jsonl`, from every take or only a `source` kind's. A round is drawn once: its
    references depend on it."""
    rd = round_dir(data_root, name)
    if (rd / "sample.jsonl").exists():
        raise CalibrationError(f"calibrate: round {name} is already drawn ({len(load_sample(rd))} takes); "
                               f"start another with --round")
    if source:
        rows, conf = of_source(rows, conf, source)
    out, rep = draw(rows, conf)
    write_private(rd / "sample.jsonl", "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in out))
    return out, rep
