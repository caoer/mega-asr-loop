#!/usr/bin/env python3
"""A stand-in annotator for examples/public-demo.sh, so the demo runs offline without an agent.

It reads an `errors packets` packet on stdin and labels every span by its edit kinds alone: a substitution is a
`mishear` routed to `correction` (so `tune corrections` has pairs to mine), a pure deletion `dropped-content`, a
pure insertion `extra-other`. That is a rule, not a reading: a real round sets `[annotator] command` to a headless
agent that reads the brief at the top of each packet (docs/calibration.md, mega_asr_loop/errors_brief.md).
"""
import json
import re
import sys

LINE = re.compile(r"^- (\d+) · .*【(.*) ‖ (.*)】.* · ([SDI]+) · auto:", re.M)

for m in LINE.finditer(sys.stdin.read()):
    n, ref, hyp, kinds = int(m[1]), m[2], m[3], m[4]
    if "S" in kinds or (ref != "∅" and hyp != "∅"):
        label = {"class": "mishear", "fix": "correction"}
    elif hyp == "∅":
        label = {"class": "dropped-content", "fix": "training"}
    else:
        label = {"class": "extra-other", "fix": "training"}
    print(json.dumps({"n": n, **label, "note": "demo rule: by edit kind"}, ensure_ascii=False))
