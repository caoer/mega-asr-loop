# Day one

From a fresh machine to your first verified improvement. Every command runs from the checkout; nothing here needs
megavoice, a GPU or a cloud account, and none of your recordings leave the machine unless you name a cloud engine.

## 1. The tools

```bash
git clone <this repo> mega-asr-loop && cd mega-asr-loop
nix develop                   # python, uv, ffmpeg, git, curl; or have Python >= 3.11, uv and ffmpeg yourself
uv run pytest                 # offline, synthetic data: a few seconds
uv run mega-asr-loop --help
```

`uv run` installs the loop with its `quality` and `train` extras into `.venv/` on first use. The sherpa engine
wants `--extra sherpa` as well.

## 2. The loop on public speech

```bash
examples/public-demo.sh
```

It fetches 40 clips of ASCEND test (Mandarin, English and code-switched conversation) and SenseVoice-Small, about
270 MB, and runs every step under its own profile in `~/.local/share/mega-asr-loop/demo/`: inventory, split, a
local decode, score, errors, select, a sealed prediction, a corrections candidate and its verify. Read
`demo/data/reports/` and `demo/data/runs/demo/result.md` to see what each step leaves. The errors step there uses
`examples/demo-annotator.py`, a fixed rule standing in for the agent a real round uses.

The demo's correction rules are mined from 26 dev takes, so on the 14 held-out takes they may not help: the last
lines can read `gate fail` and `run incomplete`, with a missed prediction. That is the loop doing its job, not a
broken install. To complete the run, write why the prediction missed and verify again (cached, so it only
re-scores; docs/predict.md):

```bash
echo 'overall = "rules mined from 26 dev takes did not carry over to held-out"' \
  >> ~/.local/share/mega-asr-loop/demo/data/runs/demo/why.toml
uv run --extra sherpa mega-asr-loop --config ~/.local/share/mega-asr-loop/demo/config.toml \
  verify --run demo --candidate rules1     # -> run complete
```

## 3. Your profile

```bash
uv run mega-asr-loop config init         # ~/.config/mega-asr-loop/config.toml and the data root, mode 700
```

Fill it in from `examples/config.toml`, which shows every key for a fictional user:

- **sources**: where your recordings are. `folder` reads `<name>.wav` + `<name>.txt` (a `YYYYMMDD` name prefix is
  the day); `megavoice` reads its store (docs/megavoice.md); `spokenly` reads Spokenly's history; `superwhisper`
  reads Superwhisper's recordings folder (docs/record.md § Superwhisper, including its iCloud `--materialize`).
- **engines**: the recognizers to measure. Local ones need their runtime (docs/engines.md). A cloud engine needs
  `cloud = true` and a `ceiling_hours` (docs/privacy.md). For a first local engine, reuse the demo's: copy the
  `[engine.sensevoice]` table from `~/.local/share/mega-asr-loop/demo/config.toml` (its model is already
  downloaded) and run it with `uv run --extra sherpa mega-asr-loop engines run sensevoice`.
- **vocabulary**: your hotwords, corrections table and term list, in megavoice's formats (`examples/profile/`).
- **private tokens**: your name, hosts and anything else that must never reach a repo; `check private` reads them.

`uv run mega-asr-loop config check` probes every path and names any key it does not know.

## 4. What you have

```bash
uv run mega-asr-loop inventory       # reports/inventory.md and quality.md: takes, hours, languages, devices, SNR
```

A take's device is what its source recorded, or unknown; `[[source.device_hint]]` records what you remember
(docs/record.md).

## 5. References

A score needs a reference: what you actually said. Three ways, strongest first:

- texts you wrote yourself: a folder source with `text = true` and `inventory --labels-are-truth` (tier `label`);
- `calibrate sample | packets | annotate | agree | collect`: a stratified sample written up by an annotator from
  every engine's output and your context, with a blind second reader (tier `reviewed`; docs/calibration.md);
- your own edits before sending, which the megavoice source links from your agent transcripts (tier `edit`). An
  edit fixes only the spans you noticed, so it is evidence for the annotator; `score` counts it only with
  `--tier edit`.

## 6. Measure, find the errors, choose the data

```bash
uv run mega-asr-loop split                       # dev and held-out, once per take, by day
uv run mega-asr-loop engines run <engine>        # cached and resumable
uv run mega-asr-loop score                       # error rates per engine, split and language, with CIs
uv run mega-asr-loop errors packets && uv run mega-asr-loop errors annotate && uv run mega-asr-loop errors collect
uv run mega-asr-loop select                      # drops takes whose engines disagree past repair
```

An engine scored on more than one decode path (megavoice's `recorded/whole` and `recorded/chunked`) gets an
overall row, `engine recorded/*`, the token-weighted sum of its paths, with the paths beneath it.

`reports/errors.md` sorts the errors into classes, each with its fix routes: a correction rule, a hotword, an
engine setting, or training data.

## 7. Predict, tune, verify

The cheapest fix first: corrections, then hotwords, then settings, and a LoRA only with a written expected gain.

```bash
uv run mega-asr-loop predict new r1 --engine <engine>   # write what should move, and by how much
uv run mega-asr-loop predict seal r1
uv run mega-asr-loop tune corrections --run r1 --name rules1
uv run mega-asr-loop verify --run r1 --candidate rules1 # once, on held-out: runs/r1/result.md
```

docs/predict.md has the rules; recipes/funasr-nano/README.md is the LoRA path. The loop never writes your app's
config: shipping a candidate is your own `megavoice config set` or file copy.

## 8. Before you share anything

Your audio, labels, references, run folders, vocabulary files and keys live under the data root, never in the
repo. Before a commit to a fork, `uv run mega-asr-loop check private` must be clean:

```bash
if uv run mega-asr-loop check private; then git commit ...; fi
```
