"""Calibration: build careful references for a sample of takes, and measure how far two readers agree.

sample -> packets -> (annotate, or references by hand) -> agree -> collect. Every file of a round lives under
`<data>/calibration/<round>/`; docs/calibration.md walks the whole round.
"""
import json
from pathlib import Path

ROUND = "r1"
CONVENTION = "rubric-v1"  # verbatim, fillers kept, canonical term spellings, Arabic digits for quantities


class CalibrationError(Exception):
    pass


def round_dir(data_root, name=ROUND):
    return Path(data_root) / "calibration" / name


def tag(v):
    """A row's split or lang: the value itself or its `tag`."""
    if isinstance(v, dict):
        v = v.get("tag")
    return v if isinstance(v, str) else None


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_private(path, text):
    """Write a file under the data root with mode 600, its folders 700."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


def load_sample(rd):
    p = Path(rd) / "sample.jsonl"
    if not p.exists():
        raise CalibrationError(f"calibrate: no sample at {p} (run `calibrate sample` first)")
    return read_jsonl(p)
