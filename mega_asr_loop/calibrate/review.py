"""`calibrate agree`: the annotators' references against the blind reviewer's, on the reviewer's subset.

Both references are read at their best guess (`[?a|b]` → a) and compared with the scorer's alignment, the
annotator's as the reference side: exact after normalization, exact verbatim, the token distance (micro over
reference tokens, and the per-take mean), the disagreeing spans and each side's uncertainty marks, overall and per
split. calib-errors' agree.py measured the same way.

Every disagreeing span goes to `reports/calibration.md` § Open spans with a proposed answer, so the user settles
one small batch and writes `resolutions.jsonl`: the reading more of the take's outputs contain, the annotator's on
a tie.
"""
import json
import statistics
from collections import Counter
from pathlib import Path

from .. import record
from ..errors import spans as _spans
from ..score import best_guess, score, tokens, uncertain_spans
from . import CalibrationError, load_sample, round_dir, write_private
from .refs import load_refs, parse

def spans(ops):
    """The alignment's disagreeing spans as {a, b, before, after}: errors.spans, annotator side a."""
    return [{"a": x["ref"], "b": x["hyp"], "before": x["before"], "after": x["after"]} for x in _spans(ops)]


def _contains(hay, needle):
    return bool(needle) and any(hay[k:k + len(needle)] == needle for k in range(len(hay) - len(needle) + 1))


def support(row, reading, before, after):
    """How many of the take's outputs hold the reading in its context (normalized tokens)."""
    want = tokens(" ".join(x for x in (before, reading, after) if x), "normalized")
    n = 0
    for o in (row or {}).get("outputs", []):
        texts = {o.get("text") or "", o.get("text_raw") or ""} - {""}
        if not o.get("error") and any(_contains(tokens(t, "normalized"), want) for t in texts):
            n += 1
    return n


def compare(A, B, splits):
    """Per-take rows and the summary for annotator refs A and reviewer refs B ({id: reference text})."""
    rows = []
    for i in sorted(set(A) & set(B)):
        a, b = best_guess(A[i]), best_guess(B[i])
        cn, cv = score(a, b, "normalized"), score(a, b, "verbatim")
        rows.append({"id": i, "split": splits.get(i), "exact_n": cn.errors == 0, "exact_v": cv.errors == 0,
                     "dist_n": cn.errors, "ref_n": cn.ref, "rate_n": cn.errors / max(cn.ref, 1),
                     "marks_a": len(uncertain_spans(A[i])), "marks_b": len(uncertain_spans(B[i])),
                     "spans": spans(cn.ops)})
    return rows, summarize(rows)


def summarize(rows):
    n = len(rows)
    if not n:
        return {"takes": 0}
    d, t = sum(r["dist_n"] for r in rows), sum(r["ref_n"] for r in rows)
    s = {"takes": n, "exact_normalized": sum(r["exact_n"] for r in rows),
         "exact_verbatim": sum(r["exact_v"] for r in rows), "distance": d, "ref_tokens": t,
         "distance_micro": round(d / t, 6) if t else 0.0,
         "distance_macro": round(statistics.mean(r["rate_n"] for r in rows), 6),
         "spans": sum(len(r["spans"]) for r in rows), "takes_disagreeing": sum(not r["exact_n"] for r in rows),
         "marks_annotator": sum(r["marks_a"] for r in rows), "marks_reviewer": sum(r["marks_b"] for r in rows)}
    by = {}
    for sp in sorted({r["split"] for r in rows if r["split"]}):
        rr = [r for r in rows if r["split"] == sp]
        by[sp] = {"takes": len(rr), "exact_normalized": sum(r["exact_n"] for r in rr),
                  "distance": sum(r["dist_n"] for r in rr), "ref_tokens": sum(r["ref_n"] for r in rr)}
    s["by_split"] = by
    return s


def run(data_root, name):
    """Measure agreement, write `<round>/agreement.json` and `reports/calibration.md`. Returns the summary."""
    rd = round_dir(data_root, name)
    sample = load_sample(rd)
    rp = rd / "review" / "reviewer.jsonl"
    if not rp.exists():
        raise CalibrationError(f"calibrate agree: no reviewer references at {rp}")
    want = {s["id"] for s in sample if s["review"]}
    B = {r["id"]: r["reference"] for r in parse(rp, want)}
    A = {i: r["reference"] for i, r in load_refs(rd, sample).items()}
    lost = sorted(want - set(B))
    unmatched = sorted(set(B) - set(A))
    rows, summ = compare(A, B, {s["id"]: s["split"] for s in sample})
    summ.update(reviewer_missing=lost, annotator_missing=unmatched)
    store = record.load(data_root)
    open_spans = []
    for r in rows:
        for sp in r["spans"]:
            na = support(store.get(r["id"]), sp["a"], sp["before"], sp["after"])
            nb = support(store.get(r["id"]), sp["b"], sp["before"], sp["after"])
            open_spans.append({"id": r["id"], **sp, "support_a": na, "support_b": nb,
                               "proposed": "b" if nb > na else "a"})
    write_private(rd / "agreement.json", json.dumps({"summary": summ, "takes": [
        {k: v for k, v in r.items() if k != "spans"} for r in rows], "open_spans": open_spans},
        ensure_ascii=False, indent=1))
    write_private(Path(data_root) / "reports" / "calibration.md", report(name, sample, summ, open_spans))
    return summ


def _pct(a, b):
    return f"{100 * a / b:.1f} %" if b else "—"


def report(name, sample, s, open_spans):
    strata = Counter((x["split"], x["lang"]) for x in sample)
    out = [f"# Calibration: round {name}", "",
           f"Sample: {len(sample)} takes, {sum(x['dur_s'] or 0 for x in sample) / 60:.1f} min; "
           f"{sum(x['review'] for x in sample)} in the blind reviewer's subset; {sum(x['forced'] for x in sample)} "
           f"forced.", "", "| Split | mixed | zh | en |", "| --- | ---: | ---: | ---: |"]
    for sp in ("dev", "heldout"):
        out.append(f"| {sp} | " + " | ".join(str(strata[(sp, lg)]) for lg in ("mixed", "zh", "en")) + " |")
    out += ["", "## Reviewer agreement", ""]
    if not s.get("takes"):
        out += ["No take has both an annotator's and the reviewer's reference yet.", ""]
    else:
        n = s["takes"]
        out += ["| | |", "|---|---|",
                f"| Identical after normalization | **{s['exact_normalized']} / {n} = "
                f"{_pct(s['exact_normalized'], n)}** |",
                f"| Identical verbatim (punctuation, fillers, case) | {s['exact_verbatim']} / {n} |",
                f"| Token distance, normalized | **{s['distance']} / {s['ref_tokens']:,} = "
                f"{100 * s['distance_micro']:.2f} %** micro, {100 * s['distance_macro']:.2f} % per-take mean |",
                f"| Disagreeing spans | {s['spans']}, in {s['takes_disagreeing']} takes |",
                f"| Uncertainty marks | annotators {s['marks_annotator']}, reviewer {s['marks_reviewer']} |"]
        for sp, v in s["by_split"].items():
            out.append(f"| {sp} | {v['exact_normalized']} / {v['takes']} identical, distance {v['distance']} / "
                       f"{v['ref_tokens']:,} |")
        out.append("")
    if s.get("reviewer_missing"):
        out += [f"The reviewer has no reference for: {', '.join(s['reviewer_missing'])}.", ""]
    if s.get("annotator_missing"):
        out += [f"No annotator reference yet for: {', '.join(s['annotator_missing'])}.", ""]
    out += ["## Open spans", ""]
    if not open_spans:
        out += ["None: the two readings agree after normalization.", ""]
    else:
        out += ["Each span the two readers disagree on, with the proposed answer: the reading more of the take's "
                "outputs hold, the annotator's on a tie. Settle them, then write one line per changed take to "
                "`resolutions.jsonl` in the round folder: `{\"id\": …, \"reference\": …, \"note\": …}`.", "",
                "| Take | Context | Annotator | Reviewer | Outputs holding A / B | Proposed |",
                "| --- | --- | --- | --- | --- | --- |"]
        for o in open_spans:
            ctx = f"…{o['before']} ▢ {o['after']}…"
            out.append(f"| `{o['id']}` | {ctx} | {o['a'] or '∅'} | {o['b'] or '∅'} | {o['support_a']} / "
                       f"{o['support_b']} | {'reviewer' if o['proposed'] == 'b' else 'annotator'} |")
        out.append("")
    return "\n".join(out)

