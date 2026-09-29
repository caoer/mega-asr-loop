# Day one

From a fresh machine to your first verified improvement. Every command runs from the checkout; nothing here needs
megavoice, a GPU or a cloud account, and none of your recordings leave the machine unless you name a cloud engine.

## 1. The tools

```bash
git clone <this repo> mega-asr-loop && cd mega-asr-loop
nix develop                   # python, uv, ffmpeg, git, curl, go; or have Python >= 3.11, uv and ffmpeg yourself
uv run pytest                 # offline, synthetic data: a few seconds
uv run mega-asr-loop --help
```

`uv run` installs the loop with its `quality` and `train` extras into `.venv/` on first use. The sherpa engine
wants `--extra sherpa` as well. On NixOS, work inside `nix develop`: outside it uv picks the system's Nix-built
Python, and manylinux wheels (pyarrow among them) fail to find `libstdc++.so.6`.

The `segment` step cuts takes with mega-asr's `asrbench`, the runtime's own chunker (docs/evaluation.md § 3). Build
it once from the public mega-asr (Go, no C toolchain) and point the loop at it:

```bash
git clone https://github.com/caoer/mega-asr && cd mega-asr
CGO_ENABLED=0 go build ./cmd/asrbench           # ./asrbench; `./asrbench version` prints its chunker
export MEGA_ASR_ASRBENCH=$PWD/asrbench          # or [segment] asrbench in the profile, or asrbench on PATH
```

Every other step runs without it. The demo below builds its own.

## 2. The loop on public speech

```bash
examples/public-demo.sh
```

It fetches 40 clips of ASCEND test (Mandarin, English and code-switched conversation) and three local recognizers
of three families, SenseVoice-Small (`funasr`), Whisper tiny (`whisper`) and a Zipformer transducer (`zipformer`),
about 450 MB. It runs every step under its own profile in `~/.local/share/mega-asr-loop/demo/`: inventory, split,
segment (with an asrbench it builds from the public mega-asr at a pinned commit, unless `MEGA_ASR_ASRBENCH` names
one), a decode per family, backing, score, errors, select, a calibration round's
audit, a sealed prediction, a corrections candidate and its verify. Read `demo/data/reports/` (`backing.md` names
the voters) and `demo/data/runs/demo/result.md` (its Reference sensitivity table) to see what each step leaves.
Two fixed rules stand in for agents: `examples/demo-annotator.py` classifies the error spans, and
`examples/demo-auditor.py` writes the audit's second reference from the families' outputs.

The demo's correction rules are mined from 26 dev takes, so on the 14 held-out takes they may not help. The last
lines can read `gate fail` or `gate pass` with `run incomplete` and a missed prediction, and the verdicts are
`tie`: 14 clips cannot show a change either way. That is the loop doing its job, not a broken install. To complete the run, write why the prediction missed and verify again (cached, so it only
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
  `cloud = true` and a `ceiling_hours` (docs/privacy.md). For first local engines, reuse the demo's: copy the
  three `[engine.*]` tables from `~/.local/share/mega-asr-loop/demo/config.toml` (their models are already
  downloaded) and run them with `uv run --extra sherpa mega-asr-loop engines run sensevoice`, and so on.
- **families**: one `[families]` line per engine and per model a source recorded, naming its family
  (docs/evaluation.md § 4). **Write it before `select` or `backing`**: an engine the table does not name is
  `unknown` and never votes, so without the table `select` assesses nothing and no reference is backed.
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

A reference has errors of its own. Two steps measure them (docs/evaluation.md § 1): `backing` marks which families
heard each reference token, and `calibrate audit` compares a subset with a second, independent reference.

## 6. Measure, find the errors, choose the data

```bash
uv run mega-asr-loop split                       # dev and held-out, once per take, by day
uv run mega-asr-loop segment                     # the runtime's windows: whole takes and chunks, by category
uv run mega-asr-loop engines run <engine>        # cached and resumable; 3 or more families
uv run mega-asr-loop backing                     # which families heard each reference token: reports/backing.md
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
uv run mega-asr-loop calibrate audit --round r1         # the references' own error, before the seal
uv run mega-asr-loop predict new r1 --engine <engine>   # write what should move, and by how much
uv run mega-asr-loop predict seal r1                    # snapshots segments, votes and the audit
uv run mega-asr-loop tune corrections --run r1 --name rules1
uv run mega-asr-loop verify --run r1 --candidate rules1 # once, on held-out: runs/r1/result.md
```

`verify` reads each rate item three ways (charged, backed-only, and against the audit) and prints `worse`,
`better` or `tie`: a tie counts as no worse, never as improved. docs/evaluation.md is the procedure, how to read
result.md and the check before any training run; docs/predict.md has the rules; recipes/funasr-nano/README.md is
the LoRA path. The loop never writes your app's config: shipping a candidate is your own `megavoice config set` or
file copy.

## 8. Before you share anything

Your audio, labels, references, run folders, vocabulary files and keys live under the data root, never in the
repo. Before a commit to a fork, `uv run mega-asr-loop check private` must be clean:

```bash
if uv run mega-asr-loop check private; then git commit ...; fi
```

A string you have published that holds a token, such as your commit author, goes in `[private] public`: only that
exact string passes, and the token anywhere else still hits.
