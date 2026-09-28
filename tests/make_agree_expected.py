"""Regenerate tests/fixtures/calib/agree-expected.json from calib-errors' own agree.py (the lineage).

    python tests/make_agree_expected.py <calib-errors code dir, holding agree.py and mer.py>

Reads tests/fixtures/calib/agree-pair.jsonl (a fictional annotator/reviewer pair), runs agree.py on it, and writes
the numbers it reports. tests/test_calibrate.py checks that `calibrate agree` gives the same numbers.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FIX = Path(__file__).parent / "fixtures" / "calib"


def main(code):
    pairs = [json.loads(line) for line in (FIX / "agree-pair.jsonl").read_text(encoding="utf-8").splitlines() if line]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, key in (("a.jsonl", "a"), ("b.jsonl", "b")):
            (d / name).write_text("".join(json.dumps({"id": p["id"], "reference": p[key]}, ensure_ascii=False) + "\n"
                                          for p in pairs), encoding="utf-8")
        (d / "sample.jsonl").write_text("".join(json.dumps(
            {"id": p["id"], "split": p["split"], "lang": p["lang"], "dur_s": 5.0, "doubao_raw": "", "funasr_raw": ""},
            ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        out = subprocess.run([sys.executable, str(Path(code) / "agree.py"), str(d / "a.jsonl"), str(d / "b.jsonl"),
                              str(d / "sample.jsonl"), "--dump", str(d / "dis.md")],
                             capture_output=True, text=True, check=True).stdout
        rows = json.loads((d / "dis.json").read_text(encoding="utf-8"))
    spans = int(re.search(r"disagreeing spans \(normalized\): (\d+)", out).group(1))
    exp = {"takes": len(rows), "exact_normalized": sum(r["exact_n"] for r in rows),
           "exact_verbatim": sum(r["exact_v"] for r in rows), "distance": sum(r["dist_n"] for r in rows),
           "ref_tokens": sum(r["n_a"] for r in rows),
           "distance_macro": round(sum(r["rate_n"] for r in rows) / len(rows), 6), "spans": spans,
           "marks_annotator": sum(r["unc_a"] for r in rows), "marks_reviewer": sum(r["unc_b"] for r in rows),
           "per_take": {r["id"]: [r["exact_n"], r["exact_v"], r["dist_n"], r["n_a"]] for r in rows}}
    (FIX / "agree-expected.json").write_text(json.dumps(exp, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
