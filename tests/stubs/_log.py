"""Shared by the stub runtimes: append one JSON line per call to $FAKE_RT_LOG."""
import json
import os


def log(**entry):
    p = os.environ.get("FAKE_RT_LOG")
    if p:
        with open(p, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
