#!/usr/bin/env bash
# The whole loop on public speech: the day-one path for a user with no recordings yet (docs/day-one.md).
#
#   examples/public-demo.sh
#
# It fetches a fixed sample of ASCEND test (Mandarin, English and code-switched conversation, CC BY-SA 4.0) and three
# local recognizers of three families, sherpa-onnx exports run on the CPU: SenseVoice-Small (family funasr, FunASR
# model license), Whisper tiny (whisper, MIT) and X-ASR's Zipformer transducer (zipformer, Apache-2.0). It writes its
# own profile and runs every step on them: inventory with the public transcripts as references (tier label), split,
# segment, a decode per family, backing, score, errors (a rule stands in for the annotator), select, a calibration
# round's audit (a rule stands in for the audit reader), a sealed prediction, a corrections candidate and its verify
# with the sensitivity verdict (docs/evaluation.md).
#
# Everything lives under $DEMO (default $XDG_DATA_HOME/mega-asr-loop/demo); your own profile is never read and
# nothing leaves the machine. A rerun starts the loop over and keeps the downloads (about 450 MB). Needs uv, ffmpeg,
# curl, git and go; megavoice is never used.
#   DEMO_CLIPS=40                    clips per set
#   DEMO_SETS="ascend librispeech"   adds LibriSpeech test-clean (CC BY 4.0, a 346 MB download)
#   MEGA_ASR_ASRBENCH=<path>         mega-asr's asrbench for segment; without it, the demo clones the public mega-asr
#                                    at MEGA_ASR_REV into $DEMO/mega-asr and builds its asrbench there
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DEMO=${DEMO:-${XDG_DATA_HOME:-$HOME/.local/share}/mega-asr-loop/demo}
CLIPS=${DEMO_CLIPS:-40}
SETS=${DEMO_SETS:-ascend}
SENSEVOICE=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
WHISPER=sherpa-onnx-whisper-tiny
ZIPFORMER=sherpa-onnx-x-asr-zipformer-transducer-zh-en-int8-2026-06-03
MEGA_ASR=https://github.com/caoer/mega-asr
MEGA_ASR_REV=f39516794ac16393a31633ac7d5318bc2e8ccc3b
PY=(uv run --quiet --project "$REPO" --extra quality --extra sherpa python)
LOOP=(uv run --quiet --project "$REPO" --extra quality --extra sherpa mega-asr-loop --config "$DEMO/config.toml")
step() { printf '\n== %s\n' "$*" >&2; }

mkdir -p "$DEMO"
chmod 700 "$DEMO"
rm -rf -- "$DEMO/data" "$DEMO/recordings"

step "public speech: $CLIPS clips of $SETS, as a folder of <id>.wav + <id>.txt"
for s in $SETS; do
  uv run --quiet --script "$REPO/recipes/funasr-nano/eval_data.py" --out "$DEMO/sets" --sets "$s" --limit "$CLIPS"
done
"${PY[@]}" - "$DEMO" $SETS <<'EOF'
import json, os, sys
from pathlib import Path
demo = Path(sys.argv[1])
rec = demo / "recordings"
rec.mkdir(mode=0o700)
for s in sys.argv[2:]:
    for line in open(demo / "sets" / s / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        os.symlink(r["wav"], rec / f"{r['id']}.wav")
        (rec / f"{r['id']}.txt").write_text(r["ref"] + "\n", encoding="utf-8")
EOF

step "three local engines of three families (sherpa-onnx, int8, CPU)"
fetch_model() {  # name sha256: the release archive, checked, unpacked under $DEMO/models
  [ -d "$DEMO/models/$1" ] && return
  mkdir -p "$DEMO/models"
  curl -fL --progress-bar -o "$DEMO/models/$1.tar.bz2" \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$1.tar.bz2"
  "${PY[@]}" - "$DEMO/models/$1.tar.bz2" "$2" <<'EOF'
import hashlib, sys, tarfile
from pathlib import Path
p, want = Path(sys.argv[1]), sys.argv[2]
got = hashlib.sha256(p.read_bytes()).hexdigest()
if got != want:
    sys.exit(f"{p}: sha256 {got}, expected {want}")
with tarfile.open(p) as t:
    t.extractall(p.parent, filter="data")
p.unlink()
EOF
}
fetch_model "$SENSEVOICE" 7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e
fetch_model "$WHISPER" c46116994e539aa165266d96b325252728429c12535eb9d8b6a2b10f129e66b1
fetch_model "$ZIPFORMER" 7592d1a1e9bc1e034c39fbaab9b0db8af46429d95d64c6e2a69593934af10e9c

cat > "$DEMO/config.toml" <<EOF
# The public demo's profile; examples/public-demo.sh writes it on every run.
[profile]
data = "$DEMO/data"

[speaker]
description = "public recordings of many speakers: Mandarin, English and code-switched conversation"

[[source]]
kind = "folder"
path = "$DEMO/recordings"
text = true

[engine.sensevoice]
kind = "sherpa"
model = "$DEMO/models/$SENSEVOICE"
model_kind = "sense_voice"

[engine.whisper-tiny]
kind = "sherpa"
model = "$DEMO/models/$WHISPER"
model_kind = "whisper"

[engine.zipformer]
kind = "sherpa"
model = "$DEMO/models/$ZIPFORMER"
model_kind = "transducer"

# Backing counts families, not engines: one name per independent recognizer (docs/evaluation.md).
[families]
sensevoice = "funasr"
whisper-tiny = "whisper"
zipformer = "zipformer"

[annotator]
command = ["python3", "$REPO/examples/demo-annotator.py"]
audit_command = ["python3", "$REPO/examples/demo-auditor.py"]
EOF
mkdir -p -m 700 "$DEMO/data"
"${LOOP[@]}" config check

step "inventory: the recordings, their quality and language; the public transcripts are the references"
"${LOOP[@]}" inventory --labels-are-truth
"${LOOP[@]}" split

step "segment: each take as the runtime decodes it (asrbench split -whole at the default take.* constants)"
if [ -z "${MEGA_ASR_ASRBENCH:-}" ]; then
  [ -d "$DEMO/mega-asr" ] || git clone --quiet "$MEGA_ASR" "$DEMO/mega-asr"
  git -C "$DEMO/mega-asr" cat-file -e "$MEGA_ASR_REV^{commit}" 2>/dev/null || git -C "$DEMO/mega-asr" fetch --quiet
  git -C "$DEMO/mega-asr" -c advice.detachedHead=false checkout --quiet "$MEGA_ASR_REV"
  (cd "$DEMO/mega-asr" && CGO_ENABLED=0 go build ./cmd/asrbench)
  export MEGA_ASR_ASRBENCH=$DEMO/mega-asr/asrbench
fi
"${LOOP[@]}" segment

step "decode every take with each family's engine; backing: which families heard each reference token; score"
for e in sensevoice whisper-tiny zipformer; do "${LOOP[@]}" engines run "$e"; done
"${LOOP[@]}" backing
"${LOOP[@]}" score --resamples 1000

step "errors: every scored error as a span, classified (demo-annotator.py's rule), reconciled with the score"
"${LOOP[@]}" errors packets --round e1
"${LOOP[@]}" errors annotate --round e1
"${LOOP[@]}" errors collect --round e1
"${LOOP[@]}" select

step "audit: a second reference for a subset, from evidence the references did not use (demo-auditor.py's rule)"
"${LOOP[@]}" calibrate sample --round r1
"${LOOP[@]}" calibrate audit --round r1

step "predict, then seal, before any candidate decodes"
"${LOOP[@]}" predict new demo --engine sensevoice
cat > "$DEMO/data/runs/demo/prediction.md" <<'EOF'
# Prediction: run demo

Written by examples/public-demo.sh before its candidate decodes once, and sealed with gate.toml.

## What each change should do

| change | moves | expected vs base | mechanism (counts) | cost / risk |
|---|---|---|---|---|
| correction rules mined from the dev error spans (`tune corrections --min-count 1`) | `rate` | 0 to −3 pt | A rule is kept only when it fixes a dev take and harms none; held-out takes share few of those mishearings, so most rules never fire there. | A rule that fires on a correct held-out word. |

## What should not move

- latency: the table is applied after decoding.

## Label convention

No training labels. The references are the public sets' own transcripts (tier label).

## Predicted measurements

| key | measure | predicted |
|---|---|---|
| overall | rate | delta -3..0.5 |
| cloud | cloud_hours | 0..0 |
EOF
"${LOOP[@]}" predict seal demo

step "tune: a corrections candidate, chosen on dev"
"${LOOP[@]}" tune corrections --run demo --name rules1 --round e1 --min-count 1

step "verify it once on held-out"
if ! "${LOOP[@]}" verify --run demo --candidate rules1; then
  echo "the run is incomplete: each missed prediction needs a why in $DEMO/data/runs/demo/why.toml (docs/predict.md)" >&2
fi
"${LOOP[@]}" predict status demo
printf '\ndone: %s\n' "$DEMO/data/runs/demo/result.md"
