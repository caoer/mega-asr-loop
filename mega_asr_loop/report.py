"""Markdown reports under `<data>/reports/`, generated from takes.jsonl. Stdlib only.

Reports name counts, hours and groups, never a take's text; errors.md's short error examples are the one
exception. inventory.md: sources, duration histogram, by date, language, device (known, hinted and unknown apart)
and device class. quality.md: quality per device and per device class (p10 / median / p90), clipping, narrowband
files, errors. errors.md: the error classes per engine (errors.py).
"""
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from .devices import CLASSES, is_known
from .record import cancelled

DUR_BINS = ((0, 3), (3, 10), (10, 30), (30, 60), (60, 120), (120, math.inf))  # seconds, [lo, hi): audio-mining's
KIND_OF_PREFIX = {"mv": "megavoice", "sp": "spokenly", "dir": "folder", "sw": "superwhisper"}
NARROWBAND_HZ = 4500


def kind(row):
    return (row.get("source") or {}).get("kind") or KIND_OF_PREFIX[row["id"].split(":", 1)[0]]


def dur(row):
    d = (row.get("audio") or {}).get("dur_s")
    return d if isinstance(d, (int, float)) and not isinstance(d, bool) else None


def day(row):
    return (row.get("source") or {}).get("day")


def has_text(row):
    """Transcribable: a reference or an output with text, and not a cancelled take that was not resent."""
    if cancelled(row):
        return False
    if ((row.get("reference") or {}).get("text") or "").strip():
        return True
    return any((o.get("text") or "").strip() and not o.get("error") for o in row.get("outputs", []))


def device_label(row):
    """The device as the source recorded it; None when there is no record. Never inferred from the sound."""
    d = row.get("device") or {}
    if not is_known(d):
        return None
    what = d.get("name") or d.get("pcm") or d.get("host") or "?"
    ch = f", ch {d['channel']}" if d.get("channel") else ""
    return f"{what} ({d.get('source') or d['record']}{ch})"


def hint(row):
    """The user's recollection of the device, for a take without a record; else None."""
    d = row.get("device") or {}
    return None if is_known(d) else d.get("hint")


def device_state(row):
    return "known" if device_label(row) else "hinted" if hint(row) else "unknown"


def device_class(row):
    c = (row.get("device") or {}).get("class")
    return c if c in CLASSES else "unknown"


def pct(xs, p):
    """Linear-interpolated percentile (numpy's default), p in 0..100."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def hours(rows):
    return sum(dur(r) or 0 for r in rows) / 3600


def _h(x):
    return f"{x:.2f}"


def _n(x):
    return f"{x:,}"


def _table(head, rows, align=None):
    align = align or ["---"] * len(head)
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def bin_label(lo, hi):
    return f"> {lo} s" if hi == math.inf else f"{lo}–{hi} s"


def histogram(rows):
    """[(label, items, hours)] over DUR_BINS; rows without a duration are left out."""
    out = []
    for lo, hi in DUR_BINS:
        b = [r for r in rows if dur(r) is not None and lo <= dur(r) < hi]
        out.append((bin_label(lo, hi), len(b), hours(b)))
    return out


def by_kind(rows):
    g = defaultdict(list)
    for r in rows:
        g[kind(r)].append(r)
    return dict(sorted(g.items()))


def inventory_md(rows, overlap=None):
    rows = list(rows)
    kinds = by_kind(rows)
    out = ["# Inventory", ""]
    if not rows:
        return "\n".join(out + ["No recordings yet: the store is empty. Declare a [[source]] in the profile and run "
                                "`mega-asr-loop inventory`.", ""])

    out += ["## Sources", ""]
    trs = []
    for k, rs in kinds.items():
        days = sorted(d for d in map(day, rs) if d)
        tx = [r for r in rs if has_text(r)]
        bad = sum(1 for r in rs if (r.get("audio") or {}).get("error") or dur(r) is None)
        canc = sum(1 for r in rs if cancelled(r))
        trs.append((k, _n(len(rs)), _h(hours(rs)), f"{days[0]} → {days[-1]}" if days else "—",
                    f"{_n(len(tx))} / {_h(hours(tx))}", _n(canc), _n(bad)))
    trs.append(("**all**", _n(len(rows)), _h(hours(rows)), "", f"{_n(sum(map(has_text, rows)))} / "
                f"{_h(hours([r for r in rows if has_text(r)]))}", "", ""))
    out += [_table(["Source", "Items", "Hours", "Days", "With text (items / hours)", "Cancelled", "Unreadable"],
                   trs, ["---", "---:", "---:", "---", "---", "---:", "---:"]), ""]
    if overlap:
        out += [f"Overlap between sources: {overlap['pairs']} pair(s), {overlap['rows']} row(s) flagged `overlap`, "
                f"{overlap['seconds']:.1f} s in common. Counted once: {_n(len(rows))} recordings, "
                f"{_h(hours(rows) - overlap['seconds'] / 3600)} h.", ""]

    out += ["## Duration histogram (items / hours)", ""]
    cols = []
    for k, rs in kinds.items():
        cols.append((k, rs))
        tx = [r for r in rs if has_text(r)]
        if len(tx) != len(rs):
            cols.append((f"{k} with text", tx))
    hist = [histogram(rs) for _, rs in cols]
    hrows = [[hist[0][i][0]] + [f"{_n(h[i][1])} / {_h(h[i][2])}" for h in hist] for i in range(len(DUR_BINS))]
    med = ["median / max"]
    for _, rs in cols:
        ds = [dur(r) for r in rs if dur(r) is not None]
        med.append(f"{pct(ds, 50):.1f} s / {max(ds):.0f} s" if ds else "—")
    out += [_table(["Bin"] + [c for c, _ in cols], hrows + [med]), ""]

    out += ["## By date", ""]
    months = sorted({(d or "undated")[:7] for d in map(day, rows)})
    mrows = []
    for m in months:
        cells = [m]
        for rs in kinds.values():
            b = [r for r in rs if (day(r) or "undated")[:7] == m]
            cells.append(f"{_n(len(b))} / {_h(hours(b))}" if b else "—")
        mrows.append(cells)
    out += [_table(["Month"] + [f"{k} (items / hours)" for k in kinds], mrows), ""]
    for k, rs in kinds.items():
        days = sorted(d for d in map(day, rs) if d)
        if days and len(set(days)) <= 31:
            c = Counter(days)
            out += [f"{k} by day: " + " · ".join(f"{d[5:]} {c[d]}" for d in sorted(c)), ""]

    out += ["## Language", "", "Rule `l1`: Han characters and ASCII-letter words in the text; both → mixed. "
            "From the reference when there is one, else the majority of the outputs.", ""]
    langs = ("mixed", "zh", "en", "none")
    lrows = []
    for k, rs in kinds.items():
        c = Counter((r.get("lang") or {}).get("tag", "untagged") for r in rs)
        lrows.append([k] + [_n(c[t]) for t in langs] + ([_n(c["untagged"])] if c["untagged"] else ["0"]))
    out += [_table(["Source", *langs, "untagged"], lrows, ["---"] + ["---:"] * 5), ""]

    out += ["## Device", "", "Known: as the source recorded it. Hinted: no record, but the profile's recollection of "
            "the device (`[[source.device_hint]]`), never a record. Unknown: neither. Never inferred from the sound "
            "alone.", ""]
    drows, dev, hin = [], [], []
    for k, rs in kinds.items():
        st = Counter(map(device_state, rs))
        drows.append((k, _n(st["known"]), _n(st["hinted"]), _n(st["unknown"])))
        g = defaultdict(list)
        for r in rs:
            if device_label(r):
                g[device_label(r)].append(r)
        dev += [(k, name, device_class(b[0]), _n(len(b)), _h(hours(b)))
                for name, b in sorted(g.items(), key=lambda x: -len(x[1]))]
        g = defaultdict(list)
        for r in rs:
            if device_state(r) == "hinted":
                d = r["device"]
                g[(d["hint"], d.get("basis") or "", device_class(r))].append(r)
        hin += [(k, h, b, c, _n(len(x)), _h(hours(x))) for (h, b, c), x in sorted(g.items(), key=lambda x: -len(x[1]))]
    out += [_table(["Source", "Known", "Hinted", "Unknown"], drows, ["---", "---:", "---:", "---:"]), ""]
    if dev:
        out += [_table(["Source", "Device", "Class", "Items", "Hours"], dev, ["---", "---", "---", "---:", "---:"]), ""]
    if hin:
        out += [_table(["Source", "Hint (user recollection)", "Basis", "Class", "Items", "Hours"], hin,
                       ["---", "---", "---", "---", "---:", "---:"]), ""]
    out += ["## Device class (items / hours)", "", "Close-talk or far-field, from the profile's `[devices]` and "
            "hints; a device the profile does not class is unknown.", ""]
    crows = []
    for k, rs in kinds.items():
        cells = [k]
        for c in CLASSES:
            b = [r for r in rs if device_class(r) == c]
            cells.append(f"{_n(len(b))} / {_h(hours(b))}")
        crows.append(cells)
    out += [_table(["Source", *CLASSES], crows), ""]
    return "\n".join(out)


def quality_group(row):
    if device_label(row):
        return f"{kind(row)} {device_label(row)}"
    return f"{kind(row)} hint: {hint(row)}" if hint(row) else f"{kind(row)} (device unknown)"


def measured(row):
    q = row.get("quality") or {}
    return bool(q) and not q.get("error") and q.get("rms_dbfs") is not None


def _p3(xs, fmt):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    if len(xs) == 1:
        return fmt(xs[0])
    return " / ".join(fmt(pct(xs, p)) for p in (10, 50, 90))


def _quality_table(rows, group):
    g = defaultdict(list)
    for r in rows:
        g[group(r)].append(r)
    f1, f0 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.0f}")
    qrows = []
    for name, b in sorted(g.items(), key=lambda x: (kind(x[1][0]), -len(x[1]))):
        q = [r["quality"] for r in b]
        clip = sum(1 for x in q if (x.get("clip_runs") or 0) > 0)
        qrows.append((name, _n(len(b)), _p3([x.get("speech_dbfs") for x in q], f1),
                      _p3([x.get("noise_dbfs") for x in q], f1), _p3([x.get("snr_db") for x in q], f1),
                      _p3([x.get("srmr") for x in q], f1), _p3([x.get("bw_edge_hz") for x in q], f0),
                      f"{clip} ({100 * clip / len(b):.1f} %)"))
    return _table(["Group", "n", "Speech level dBFS", "Noise floor dBFS", "SNR dB", "SRMR", "Bandwidth edge Hz",
                   "Files with a clip run"], qrows, ["---", "---:", "---", "---", "---", "---", "---", "---:"])


def quality_md(rows):
    rows = list(rows)
    out = ["# Quality", "", "Method `q1` (mega_asr_loop/quality.py): WebRTC VAD mode 3 on 30 ms frames; speech "
           "level = mean power of speech frames; noise floor = mean power of non-speech frames ≥ 60 ms from "
           "speech (else the 10th percentile of frame power); SNR = 10·log10((P_speech − P_noise) / P_noise); "
           "bandwidth edge = highest frequency within 50 dB of the long-term speech peak; SRMR on the speech span "
           "(≥ 1 s of speech, ≤ 30 s).", ""]
    ok = [r for r in rows if measured(r)]
    st = Counter(map(device_state, ok))
    out += [f"Measured: {_n(len(ok))} of {_n(len(rows))} files. Their device: known {_n(st['known'])} · hinted "
            f"{_n(st['hinted'])} · unknown {_n(st['unknown'])} (a hint is the user's recollection, not a record).", ""]
    if ok:
        out += ["## Quality per device (p10 / median / p90)", "", _quality_table(ok, quality_group), "",
                "## Quality per device class (p10 / median / p90)", "",
                _quality_table(ok, lambda r: f"{kind(r)} {device_class(r)}"), ""]
        nb = Counter(quality_group(r) for r in ok if (r["quality"].get("bw_edge_hz") or math.inf) < NARROWBAND_HZ)
        if nb:
            out += ["Narrowband (bandwidth edge < 4.5 kHz): " + " · ".join(f"{k} {v}" for k, v in sorted(nb.items())),
                    ""]
    errs = Counter((kind(r), (r.get("quality") or {}).get("error") or "not measured")
                   for r in rows if not measured(r))
    if errs:
        out += ["## Not measured", "", _table(["Source", "Reason", "Files"],
                                              [(k, e, _n(n)) for (k, e), n in sorted(errs.items())],
                                              ["---", "---", "---:"]), ""]
    return "\n".join(out)


def _pct(a, b):
    return f"{100 * a / b:.1f} %" if b else "—"


def errors_md(name, meta, summary):
    """reports/errors.md: per engine the reconciliation line, the class table with fix routes and examples, the
    unclassified remainder, and the fillers and punctuation side counts."""
    out = [f"# Error classes: round {name}", "",
           f"Spans of `{meta['field']}` on {meta['split'] or 'all'} takes, normalized, against references of tier "
           f"{meta['tier']} or above. Share is of token edits. Examples give reference → output.", ""]
    for label, s in summary.items():
        state = "reconciled" if s["reconciled"] else "**NOT reconciled**"
        out += [f"## {label}", "",
                f"{s['spans']} spans = {s['edits']} token edits; scored distance {s['errors']} on {s['ref']:,} "
                f"reference tokens ({_pct(s['errors'], s['ref'])}, {s['takes']} takes): {state}.", ""]
        if s["unclassified_spans"]:
            out += [f"**Unclassified: {s['unclassified_spans']} spans, {s['unclassified_edits']} edits** "
                    f"({_pct(s['unclassified_edits'], s['edits'])} of the edits carry no class yet).", ""]
        out += ["| class | spans | edits | share | fix routes | examples |", "|---|---:|---:|---:|---|---|"]
        rows = sorted(s["classes"].items(), key=lambda kv: -kv[1]["edits"])
        for c, v in rows:
            routes = ", ".join(f"{k} {n}" for k, n in v["routes"].items())
            if v["defaulted"]:
                routes += f" ({v['defaulted']} by the class default)"
            if v.get("by_backing"):
                routes += f" ({v['by_backing']} unlabelled, classed by backing)"
            ex = "; ".join(f"{r or '∅'} → {h or '∅'}" + (f" ×{k}" if k > 1 else "") for r, h, k in v["examples"])
            out.append(f"| {c} | {v['spans']} | {v['edits']} | {_pct(v['edits'], s['edits'])} | {routes} | {ex} |")
        if s["unclassified_spans"]:
            out.append(f"| (unclassified) | {s['unclassified_spans']} | {s['unclassified_edits']} | "
                       f"{_pct(s['unclassified_edits'], s['edits'])} | — | — |")
        first = Counter()
        for v in s["classes"].values():
            first.update(v["first"])
        if first:
            out += ["", "Fix routes named first: " + ", ".join(f"{k} {n}" for k, n in first.most_common()) + "."]
        out.append("")
    side = [(k, v["raw_verbatim"]) for k, v in summary.items() if v.get("raw_verbatim")]
    if side:
        out += ["## Fillers and punctuation (verbatim, raw output)", "",
                "Not classes: the normalized text the spans come from holds neither.", "",
                "| engine | punctuation errors / reference marks | fillers deleted / reference · inserted |",
                "|---|---|---|"]
        for k, v in side:
            out.append(f"| {k} | {v['punct_err']} / {v['punct_ref']} = {_pct(v['punct_err'], v['punct_ref'])} | "
                       f"{v['filler_del']} / {v['filler_ref']} = {_pct(v['filler_del'], v['filler_ref'])} · "
                       f"{v['filler_ins']} |")
        out.append("")
    return "\n".join(out)


def write_one(data_root, name, text):
    """Write one report under `<data>/reports/` (mode 600). Returns its path."""
    d = Path(data_root) / "reports"
    d.mkdir(mode=0o700, exist_ok=True)
    p = d / name
    p.write_text(text, encoding="utf-8")
    os.chmod(p, 0o600)
    return p


def write(data_root, rows, overlap=None):
    """Write reports/inventory.md and reports/quality.md (mode 600). Returns their paths."""
    d = Path(data_root) / "reports"
    d.mkdir(mode=0o700, exist_ok=True)
    paths = []
    for name, text in (("inventory.md", inventory_md(rows, overlap)), ("quality.md", quality_md(rows))):
        p = d / name
        p.write_text(text, encoding="utf-8")
        os.chmod(p, 0o600)
        paths.append(p)
    return paths
