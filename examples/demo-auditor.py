#!/usr/bin/env python3
"""A stand-in audit reader for examples/public-demo.sh, so `calibrate audit` runs offline without an agent.

It reads the `calibrate audit` packet on stdin and answers each take with the output that sits closest to every
other family's output (one output per family, character edit distance with spaces and punctuation left out). That
is a rule, not a reading: a real audit is a person listening, or a headless agent set as `[annotator]
audit_command` that reads the brief at the top of the packet (docs/calibration.md § Audit). On the demo its
`ref_error` measures this rule against the public transcripts, not the transcripts' own quality.
"""
import json
import re
import sys
import unicodedata

TAKE = re.compile(r"^### \d+\. take `([^`]+)`")
OUTPUT = re.compile(r"^- .*?, family ([^,:]+)(?:, raw)?: (.*)$")


def chars(s):
    return [c for c in s.lower() if not c.isspace() and not unicodedata.category(c).startswith("P")]


def dist(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


takes, cur = {}, None
for line in sys.stdin.read().splitlines():
    if m := TAKE.match(line):
        cur = takes.setdefault(m[1], {})
    elif cur is not None and (m := OUTPUT.match(line)) and m[1] != "unknown" and m[2].strip():
        cur.setdefault(m[1], m[2].strip())

for tid, by_family in takes.items():
    texts = list(by_family.values())
    if not texts:
        continue
    toks = [chars(t) for t in texts]
    best = min(range(len(texts)), key=lambda i: sum(dist(toks[i], toks[j]) for j in range(len(texts)) if j != i))
    print(json.dumps({"id": tid, "reference": texts[best], "source": "demo rule: the output closest to the other "
                      "families'", "notes": ""}, ensure_ascii=False))
