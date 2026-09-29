"""The exclusion rule, per take, on engine disagreement (the session's code/audio-mining/rule.py).

A take is excluded from training when
  (a) 3 or more families decoded it and no two agree within tau (default 25 %); or
  (b) it has exactly 2, they disagree by at least tau, and the audio is below the floor (SNR under snr_floor_db or
      SRMR under srmr_floor); or
  (c) every family returns empty while the VAD finds at least 1 s of speech.
No device and no quality band is a clause: two engines disagreeing on good audio is kept, because when the local
model is the wrong one that is the training signal. Disagreement between two outputs is the token edit distance
over the longer length; tokens are Han characters and Latin words, fillers dropped, a run of numerals one token,
spelled letters joined. Each declared family votes once (its last usable output: base decode, not failed, not a
postprocessed rewrite), so two builds of one model are one voter and an engine of no declared family never votes
(mega_asr_loop/backing.py); `[select] engines` limits the voters.
"""
import re
import unicodedata
from collections import Counter, defaultdict

from . import backing as B
from . import record as R
from . import report as P

RULE = "select-v2"
FILLERS = {"嗯", "呃", "um", "uh", "uhm", "erm", "hmm", "mm", "mhm"}
NUM_ZH = set("零〇一二两三四五六七八九十百千万亿点")
NUM_EN = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
          "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "point"}
SPEECH_S = 1.0
BANDS = {"snr_db": ((-99, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 999)),
         "srmr": ((0, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 99))}


def toks(t):
    """Han characters and Latin words; fillers dropped; a run of numerals is one '#'; single letters join."""
    t = unicodedata.normalize("NFKC", t or "").lower()
    out = []
    for x in re.findall(r"[㐀-䶿一-鿿]|[a-z]+|[0-9]", t):
        if x in FILLERS:
            continue
        if x.isdigit() or x in NUM_ZH or x in NUM_EN:
            if not (out and out[-1] == "#"):
                out.append("#")
            continue
        out.append(x)
    joined = []
    for x in out:
        single = len(x) == 1 and x.isascii() and x.isalpha()
        if single and joined and joined[-1][1]:
            joined[-1] = (joined[-1][0] + x, True)
        else:
            joined.append((x, single))
    return [x for x, _ in joined]


try:
    from rapidfuzz.distance import Levenshtein as _L

    def distance(a, b):
        return _L.distance(a, b)
except ImportError:  # the stdlib core
    def distance(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]


def disagreement(texts):
    """{engine: text} -> {engines, pairs, min_d, all_empty}; pairwise edit distance over the longer length."""
    tk = {k: toks(v) for k, v in texts.items()}
    ks = sorted(tk)
    pairs = {}
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = tk[ks[i]], tk[ks[j]]
            m = max(len(a), len(b))
            pairs[f"{ks[i]}~{ks[j]}"] = round(distance(a, b) / m, 4) if m else 0.0
    return {"engines": ks, "pairs": pairs, "min_d": min(pairs.values()) if pairs else None,
            "all_empty": all(not v for v in tk.values()) if tk else None}


def voters(row, families, engines=()):
    """{family: text}: each declared family's last voting output with text, only `engines` when given."""
    out = {}
    for o in row.get("outputs") or []:
        text = o.get("text") if o.get("text") is not None else o.get("text_raw")
        fam = B.output_family(families, o)
        if not B.voting(o) or text is None or fam == B.UNKNOWN or (engines and o.get("engine") not in engines):
            continue
        out[fam] = text
    return out


def rule_version(sel):
    return f"{RULE} tau={sel['tau']} snr<{sel['snr_floor_db']} srmr<{sel['srmr_floor']}"


def verdict(row, sel, families):
    """The row's `selection`: {tag keep|exclude, clause a|b|c|None, why, assessed, n_engines, min_d, rule};
    n_engines counts voting families."""
    tau, q = sel["tau"], row.get("quality") or {}
    d = disagreement(voters(row, families, sel.get("engines") or ()))
    n = len(d["engines"])
    out = {"tag": "keep", "clause": None, "assessed": n >= 2, "n_engines": n, "min_d": d["min_d"],
           "rule": rule_version(sel)}
    if n < 2:
        return {**out, "why": "not assessed: fewer than 2 voting families"}
    if d["all_empty"]:
        if (q.get("speech_s") or 0) >= SPEECH_S:
            return {**out, "tag": "exclude", "clause": "c", "why": "every family empty on >= 1 s of speech"}
        return {**out, "why": "no speech, no text"}
    if n >= 3 and d["min_d"] >= tau:
        return {**out, "tag": "exclude", "clause": "a", "why": f"no two of {n} families agree"}
    low = ((q.get("snr_db") is not None and q["snr_db"] < sel["snr_floor_db"])
           or (q.get("srmr") is not None and q["srmr"] < sel["srmr_floor"]))
    if n == 2 and d["min_d"] >= tau and low:
        return {**out, "tag": "exclude", "clause": "b", "why": "2 families disagree on audio below the floor"}
    return {**out, "why": "families agree" if d["min_d"] < tau else "2 families disagree on audio above the floor"}


def run(cfg):
    """Apply the rule to every take, merge `selection` into the store, write reports/selection.md."""
    data = cfg["profile"]["data"]
    rows = list(R.load(data).values())
    for r in rows:
        r["selection"] = verdict(r, cfg["select"], cfg.get("families") or {})
    R.merge(data, [{"id": r["id"], "selection": r["selection"]} for r in rows])
    path = P.write_one(data, "selection.md", report(rows, cfg["select"]))
    ex = [r for r in rows if r["selection"]["tag"] == "exclude"]
    return {"takes": len(rows), "assessed": sum(r["selection"]["assessed"] for r in rows), "excluded": len(ex),
            "hours_excluded": round(P.hours(ex), 3), "by_clause": dict(Counter(r["selection"]["clause"] for r in ex)),
            "report": str(path)}


def _al(s):
    return [{"l": "---", "r": "---:"}[c] for c in s]


def _band(v, bands):
    for lo, hi in bands:
        if v is not None and lo <= v < hi:
            return f"{lo}–{hi}" if hi < 99 else f">= {lo}"
    return "unmeasured"


def report(rows, sel):
    out = [f"# Selection\n\nRule `{rule_version(sel)}`: exclude a take when (a) 3 or more families and no two agree "
           f"within {sel['tau']:.0%}; (b) 2 families disagree by {sel['tau']:.0%} or more on audio below the floor "
           f"(SNR < {sel['snr_floor_db']} dB or SRMR < {sel['srmr_floor']}); (c) every family empty on 1 s or more "
           f"of speech. Each declared family votes once; an engine of no declared family never votes. No device and no "
           f"quality band is a clause.\n"]
    if sel.get("engines"):
        out.append(f"Engines voting: {', '.join(sel['engines'])}.\n")
    table = []
    by = defaultdict(list)
    for r in rows:
        by[P.kind(r)].append(r)
    for k in sorted(by):
        rs = by[k]
        ex = [r for r in rs if r["selection"]["tag"] == "exclude"]
        clauses = Counter(r["selection"]["clause"] for r in ex)
        table.append([k, P._n(len(rs)), P._n(sum(r["selection"]["assessed"] for r in rs)), P._h(P.hours(rs)),
                      P._n(len(ex)), f"{P.hours(ex):.3f}",
                      " · ".join(f"({c}) {clauses[c]}" for c in "abc" if clauses[c]) or "–"])
    out.append("## Removed per source\n\n" + P._table(
        ["source", "takes", "assessed", "hours", "excluded", "hours excluded", "by clause"], table,
        _al("lrrrrrl")) + "\n")
    assessed = [r for r in rows if r["selection"]["assessed"] and not r["selection"]["why"].startswith("no speech")]
    for q, bands in BANDS.items():
        cnt = defaultdict(lambda: [0, 0])
        for r in assessed:
            b = _band((r.get("quality") or {}).get(q), bands)
            cnt[b][0] += 1
            cnt[b][1] += r["selection"]["min_d"] >= sel["tau"]
        order = [_band(lo, bands) for lo, _ in bands] + ["unmeasured"]
        t = [[b, P._n(cnt[b][0]), f"{cnt[b][1] / cnt[b][0]:.1%}"] for b in order if cnt[b][0]]
        out.append(f"## Disagreement by {q} band\n\nShare of assessed takes where no two families agree within "
                   f"{sel['tau']:.0%}. A band that stands out is where your audio differs; it is still not a "
                   f"clause.\n\n" + P._table([q, "takes", "no two agree"], t, _al("lrr")) + "\n")
    return "\n".join(out)
