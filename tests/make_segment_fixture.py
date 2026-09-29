"""Regenerate tests/fixtures/segment/ from mega-asr's real `asrbench split -whole`, once per chunker version.

    go build -o <dir>/ ./cmd/asrbench        # in a mega-asr checkout
    python tests/make_segment_fixture.py <dir>/asrbench

Writes the takes of tests/segaudio.py, cuts each with asrbench at the default constants exactly as `segment` calls it,
and keeps each take's cuts.tsv verbatim as `<take>.cuts.tsv`, with fixture.json naming the asrbench version, the
constants and each take's PCM sha256. tests/test_segment.py's parity test compares the loop's segments with these
files (through tests/fake-asrbench, or through the real asrbench when $MEGA_ASR_ASRBENCH names one).
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import segaudio  # noqa: E402
from mega_asr_loop import segment as S  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "segment"


def main(bench):
    _, version = S.asrbench({}, bench)
    plan = {"bin": bench, "constants": S.DEFAULTS}
    FIXTURE.mkdir(parents=True, exist_ok=True)
    takes = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, wav in segaudio.write_all(Path(tmp) / "wav").items():
            out = Path(tmp) / "out" / name
            out.mkdir(parents=True)
            src = S.canonical(wav, out)
            subprocess.run(S.split_argv(plan, out, src), check=True, capture_output=True)
            (FIXTURE / f"{name}.cuts.tsv").write_text((out / "cuts.tsv").read_text())
            pcm = Path(src).read_bytes()[44:]
            takes[name] = {"pcm_sha256": hashlib.sha256(pcm).hexdigest(), "samples": len(pcm) // 2}
    (FIXTURE / "fixture.json").write_text(json.dumps(
        {"generated_by": "tests/make_segment_fixture.py", "asrbench": version, "constants": S.DEFAULTS,
         "takes": takes}, indent=1) + "\n")
    print(f"{FIXTURE}: {len(takes)} takes cut by asrbench {version}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
