"""The gate: what a run is held to, measured the same way on the base and the candidate.

`gate.toml`, sealed with prediction.md, names the engine both sides decode through, the reference tier, the
scoring mode, the named terms, the public sets, and the items. An item is a measure and one rule against the base:

  min_delta = d   candidate >= base + d          (a hit rate that must rise)
  max_delta = d   candidate <= base + d          (an error rate that must not rise by more than d)
  max_ratio = r   candidate <= base * r          (a count or a latency)

A measure is `metric[@scope]`. Rates and hit rates are percent (a delta is points), counts are counts, latency is
seconds. Metrics, and whether lower or higher is better:

  rate               error rate in the gate's mode (token edits / reference tokens)          lower
  verbatim           the same in verbatim mode                                               lower
  terms              named-term hit rate (hits / occurrences in the references)              higher
  names              the same over the terms that are not `ordinary` words                   higher
  punct              punctuation errors / reference marks (verbatim)                         lower
  content_deletions  deleted reference tokens that are neither a filler nor inside a repeat  lower
  latency_p50, latency_p90   decode latency per take, seconds                                lower

Scopes: `all` (the default: the held-out takes), `zh`, `en`, `mixed`, the length buckets `le10`, `10-30`, `30-60`,
`gt60` (seconds, lower bound exclusive), or a public set's name. Every measure is paired: it is taken over the takes
both sides decoded. Run-level cost measures (`cloud_hours`, `gpu_minutes`) take no scope and appear only in
predictions.
"""
import math
import re
import statistics
import tomllib

from . import score as S

METRICS = {  # name: (unit, better, numerator, denominator); a count has no denominator, a latency neither
    "rate": ("%", "lower", "err", "ref"),
    "verbatim": ("%", "lower", "verr", "vref"),
    "terms": ("%", "higher", "term_hit", "term_ref"),
    "names": ("%", "higher", "name_hit", "name_ref"),
    "punct": ("%", "lower", "punct_err", "punct_ref"),
    "content_deletions": ("", "lower", "cdel", None),
    "latency_p50": ("s", "lower", None, None),
    "latency_p90": ("s", "lower", None, None),
}
COSTS = {"cloud_hours": "h", "gpu_minutes": "min"}
LANGS = ("zh", "en", "mixed")
LENGTHS = {"le10": (-1, 10), "10-30": (10, 30), "30-60": (30, 60), "gt60": (60, math.inf)}
RULES = ("min_delta", "max_delta", "max_ratio")
MODES = ("folded", "normalized", "asrbench")
TIERS = S.TIERS
EPS = 1e-9


class GateError(Exception):
    pass


# --- gate.toml ---------------------------------------------------------------------------------------------------

GATE_KEYS = {"engine": str, "tier": str, "mode": str, "field": str, "terms": str, "ordinary": list, "labels": str,
             "resamples": int}
GATE_DEFAULTS = {"tier": "reviewed", "mode": "folded", "field": "text", "terms": "", "ordinary": [], "labels": "",
                 "resamples": 10000}


def load(path):
    """Read and validate a gate.toml. Raises GateError naming the file and the key."""
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise GateError(f"{path}: {e}") from None

    def bad(msg):
        raise GateError(f"{path}: {msg}")

    for k in data:
        if k not in ("gate", "decode", "set", "item"):
            bad(f"unknown table '{k}'")
    g = dict(GATE_DEFAULTS)
    for k, v in (data.get("gate") or {}).items():
        if k not in GATE_KEYS:
            bad(f"unknown key 'gate.{k}'")
        if not isinstance(v, GATE_KEYS[k]) or isinstance(v, bool):
            bad(f"'gate.{k}' has the wrong type")
        g[k] = v
    if not g.get("engine"):
        bad("'gate.engine' is required")
    if not all(isinstance(x, str) for x in g["ordinary"]):
        bad("'gate.ordinary' is a list of strings")
    if g["tier"] not in TIERS:
        bad(f"'gate.tier' must be one of {', '.join(TIERS)}")
    if g["mode"] not in MODES:
        bad(f"'gate.mode' must be one of {', '.join(MODES)}")
    if g["field"] not in S.FIELDS:
        bad(f"'gate.field' must be one of {', '.join(S.FIELDS)}")
    if g["resamples"] < 100:
        bad("'gate.resamples' must be at least 100")
    sets = []
    for i, s in enumerate(data.get("set") or []):
        if set(s) != {"name", "ids"} or not all(isinstance(v, str) for v in s.values()):
            bad(f"set[{i}] takes exactly name and ids (strings)")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", s["name"]) or s["name"] in (*LANGS, *LENGTHS, "all"):
            bad(f"set[{i}]: '{s['name']}' is not a free set name (lowercase letters, digits, '_')")
        sets.append(dict(s))
    names = [s["name"] for s in sets]
    if len(set(names)) != len(names):
        bad("two sets share a name")
    items = []
    for i, it in enumerate(data.get("item") or []):
        rules = [k for k in it if k in RULES]
        extra = set(it) - {"name", "measure", *RULES}
        if extra:
            bad(f"item[{i}]: unknown key(s) {', '.join(sorted(extra))}")
        if not isinstance(it.get("name"), str) or not isinstance(it.get("measure"), str):
            bad(f"item[{i}]: name and measure (strings) are required")
        if len(rules) != 1 or not isinstance(it[rules[0]], (int, float)) or isinstance(it[rules[0]], bool):
            bad(f"item[{i}] ({it['name']}): exactly one rule, a number: {', '.join(RULES)}")
        try:
            m, _ = parse_measure(it["measure"], names)
        except GateError as e:
            bad(f"item[{i}] ({it['name']}): {e}")
        if m in COSTS:
            bad(f"item[{i}] ({it['name']}): {m} is a run cost, not a gate measure")
        if m in ("terms", "names") and not g["terms"]:
            bad(f"item[{i}] ({it['name']}): a term measure needs gate.terms")
        items.append({"name": it["name"], "measure": it["measure"], "rule": rules[0], "value": float(it[rules[0]])})
    if not items:
        bad("no [[item]]: a gate holds at least one")
    return {"gate": g, "decode": dict(data.get("decode") or {}), "sets": sets, "items": items}


def parse_measure(s, sets=()):
    """'metric[@scope]' -> (metric, scope). Cost measures take no scope."""
    metric, _, scope = s.strip().partition("@")
    if metric in COSTS:
        if scope:
            raise GateError(f"{metric} takes no scope: {s!r}")
        return metric, None
    if metric not in METRICS:
        raise GateError(f"unknown metric {metric!r} in {s!r} (one of {', '.join([*METRICS, *COSTS])})")
    scope = scope or "all"
    if scope not in ("all", *LANGS, *LENGTHS, *sets):
        raise GateError(f"unknown scope {scope!r} in {s!r} (all, {', '.join(LANGS)}, {', '.join(LENGTHS)}"
                        + (f", or a set: {', '.join(sets)}" if sets else "") + ")")
    return metric, scope


def unit(metric, delta=False):
    u = METRICS[metric][0] if metric in METRICS else COSTS[metric]
    return "pt" if delta and u == "%" else u


def better(metric):
    return METRICS[metric][1] if metric in METRICS else "lower"


def read_terms(path):
    """Named terms: the first tab-separated column of each line (a terms list or megavoice's vocabulary.tsv);
    blank lines and '#' comments skipped."""
    out = []
    for line in open(path, encoding="utf-8"):
        t = line.split("\t", 1)[0].strip()
        if t and not t.startswith("#") and t not in out:
            out.append(t)
    return out


# --- one take ------------------------------------------------------------------------------------------------------

def take_stats(ref, text, latency_ms, mode, terms, ordinary=()):
    """Everything a measure sums, for one take's output against its reference. terms is [(term, tokens)]."""
    c = S.score(ref, text, mode)
    v = S.score(ref, text, "verbatim")
    r, h = S.tokens(S.best_guess(ref), mode), S.tokens(text, mode)
    low = {o.lower() for o in ordinary}
    st = {"ref": c.ref, "err": c.errors, "vref": v.ref, "verr": v.errors, "term_ref": 0, "term_hit": 0,
          "name_ref": 0, "name_hit": 0, "cdel": S.deletions(ref, text)["content"], "latency_ms": latency_ms,
          "terms": {}}
    st["punct_err"], st["punct_ref"] = v.punctuation()
    st["fill_del"], st["fill_ins"], st["fill_ref"] = v.fillers()
    for term, tt in terms:
        nr = S._count(r, tt)
        if not nr:
            continue
        nh = min(nr, S._count(h, tt))
        st["terms"][term] = [nh, nr]
        st["term_ref"] += nr
        st["term_hit"] += nh
        if term.lower() not in low:
            st["name_ref"] += nr
            st["name_hit"] += nh
    return st


def term_tokens(terms, mode):
    return [(t, S.term_tokens(t, mode)) for t in terms if S.term_tokens(t, mode)]


# --- measures over takes -------------------------------------------------------------------------------------------

def in_scope(scope, meta, set_ids):
    """The ids a scope covers. meta is {id: {lang, dur_s, main}}: `main` marks the gate's own takes (held-out, or dev
    for an A/B), which every scope but a set's reads; set_ids is {set name: [id]}."""
    if scope in set_ids:
        return [i for i in set_ids[scope] if i in meta]
    main = [i for i, m in meta.items() if m.get("main")]
    if scope == "all":
        return main
    if scope in LANGS:
        return [i for i in main if meta[i].get("lang") == scope]
    lo, hi = LENGTHS[scope]
    return [i for i in main if lo < (meta[i].get("dur_s") or 0) <= hi]


def value(metric, stats, ids):
    """The measure over ids for one side; None when it has nothing to measure."""
    _, _, num, den = METRICS[metric]
    if metric.startswith("latency_"):
        ms = sorted(stats[i]["latency_ms"] for i in ids if stats[i].get("latency_ms") is not None)
        if not ms:
            return None
        if metric == "latency_p50":
            return statistics.median(ms) / 1000
        return (statistics.quantiles(ms, n=10, method="inclusive")[8] if len(ms) > 1 else ms[0]) / 1000
    n = sum(stats[i][num] for i in ids)
    if den is None:
        return n
    d = sum(stats[i][den] for i in ids)
    return 100 * n / d if d else None


def compare(metric, base, cand, ids, resamples):
    """{takes, base, cand, delta, ci, counts} for one measure over the takes both sides decoded. ci is the paired
    bootstrap 95 % interval of the delta (score.paired_bootstrap: points for a rate, a count for a count), None for
    a latency; counts are (numerator, denominator) per side for a rate."""
    ids = [i for i in ids if i in base and i in cand]
    b, c = value(metric, base, ids), value(metric, cand, ids)
    out = {"takes": len(ids), "base": b, "cand": c, "delta": None if b is None or c is None else c - b, "ci": None,
           "counts": None}
    _, _, num, den = METRICS[metric]
    if num is None:
        return out
    nb, nc = [base[i][num] for i in ids], [cand[i][num] for i in ids]
    if den is not None:
        db = [base[i][den] for i in ids]
        out["counts"] = ((sum(nb), sum(db)), (sum(nc), sum(db)))
    if out["delta"] is None:
        return out
    if den is None:
        lo, hi = S.paired_bootstrap([1] * len(ids), nb, nc, resamples)
        out["ci"] = (lo * len(ids), hi * len(ids))
    else:
        lo, hi = S.paired_bootstrap(db, nb, nc, resamples)
        out["ci"] = (100 * lo, 100 * hi)
    return out


def rule_ok(item, b, c):
    """Pass (True), fail (False) or not measured (None)."""
    if b is None or c is None:
        return None
    v = item["value"]
    if item["rule"] == "min_delta":
        return c >= b + v - EPS
    if item["rule"] == "max_delta":
        return c <= b + v + EPS
    return c <= b * v + EPS


def rule_text(item):
    v, u = item["value"], unit(item["measure"].split("@")[0], delta=True)
    num = f"{v:g}" + (f" {u}" if u else "")
    if item["rule"] == "min_delta":
        return f"≥ base + {num}"
    if item["rule"] == "max_delta":
        return "≤ base" if v == 0 else f"≤ base + {num}"
    return f"≤ base × {v:g}"


# --- predicted ranges ----------------------------------------------------------------------------------------------

_NUM = r"[+\-−]?\d+(?:\.\d+)?"
_RANGE = re.compile(rf"^(delta\s+)?({_NUM})?\s*(?:%|pt|s|h|min)?\s*\.\.\s*({_NUM})?\s*(?:%|pt|s|h|min)?$")


def parse_range(s):
    """'lo..hi' (the candidate's value) or 'delta lo..hi' (its change against the base); either end may be open.
    Returns (is_delta, lo, hi) with None for an open end."""
    m = _RANGE.match(s.strip())
    if not m or (m.group(2) is None and m.group(3) is None):
        raise GateError(f"a predicted range is 'lo..hi' or 'delta lo..hi' (either end may be open): {s!r}")
    num = lambda x: None if x is None else float(x.replace("−", "-"))
    lo, hi = num(m.group(2)), num(m.group(3))
    if lo is not None and hi is not None and lo > hi:
        raise GateError(f"a predicted range runs low to high: {s!r}")
    return bool(m.group(1)), lo, hi


def held(metric, lo, hi, measured):
    """held, missed (better / worse) or not measured; measured is rounded to the reported precision first."""
    if measured is None:
        return "not measured"
    m = round(measured, 2)
    if (lo is None or m >= lo) and (hi is None or m <= hi):
        return "held"
    low_side = lo is not None and m < lo
    good = low_side if better(metric) == "lower" else not low_side
    return "missed, better" if good else "missed, worse"


def fmt(metric, v, delta=False):
    if v is None:
        return "—"
    u = unit(metric, delta)
    sign = "+" if delta else ""
    if u in ("", "min") and float(v).is_integer():
        s = f"{int(v):{sign}d}"
    else:
        s = f"{v:{sign}.2f}"
    return f"{s} {u}".rstrip()
