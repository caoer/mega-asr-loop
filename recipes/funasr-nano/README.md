# recipes/funasr-nano — fine-tune megavoice's speech model on your own voice

A LoRA fine-tune of Fun-ASR-Nano, the model megavoice runs, on your recordings
and your vocabulary. The result is the same GGUF file megavoice already loads,
so nothing else changes: same runtime, same latency.

What gets trained: LoRA adapters (r=16, alpha=32) on the Qwen3-0.6B decoder's
`q_proj`/`v_proj`, 2.3 M parameters; the audio encoder and adaptor stay frozen.
This is FunASR's own recipe (`lora_finetune.sh`, funasr 1.4.16). The adapters
are folded into the weights before export.

A LoRA comes last. Corrections and hotwords are cheaper and often enough; train
only when a written expected gain says the model itself has to learn something.

## The order of a run

Every run goes review → expected gains → train → verify:

1. **Review.** Someone who did not build the data reviews it and the gate:
   how your terms, hotwords and corrections reach the labels and prompts,
   what the cleaning drops, and what the gate measures.
2. **Expected gains.** Before training, write down per change the metric it
   should move, by how much, and through which mechanism, from the post-fix
   counts of the data.
3. **Train.**
4. **Verify.** Measure each prediction on the path your app actually runs
   (megavoice decodes a take of up to 60 s as one window), against a gate fixed
   before training, and explain every miss.

The loop makes this order mechanical: `tune lora-funasr-nano bundle` refuses a
run whose prediction and gate are not sealed (docs/predict.md), and the run is
complete only when `verify` has explained every miss. docs/evaluation.md § 6
is the check to run before the seal: references audited, segments and
backing on every held-out take, the label convention, the per-category
counts.

## The path, through the loop

On the machine where your recordings live (a Mac with megavoice, say), then a
Linux machine with an NVIDIA GPU (24 GB is plenty), then back.

```bash
mega-asr-loop export --format folder --out ~/ft/labels         # 1. dev takes only, valid by whole days
mega-asr-loop predict new lr1 --engine funasr --labels ~/ft/labels   # 2. the prediction and the gate
$EDITOR ~/.local/share/mega-asr-loop/default/runs/lr1/prediction.md
mega-asr-loop predict seal lr1
mega-asr-loop tune lora-funasr-nano bundle --run lr1 --name a # 3. prepare, terms, clean -> the bundle + runbook
#                                                                4. the GPU host: the printed runbook
mega-asr-loop tune lora-funasr-nano receive --run lr1 --name a --gpu-minutes 95 # 5. each checkpoint -> a candidate
mega-asr-loop tune lora-funasr-nano receive --run lr1 --name a --host-deleted   #    after deleting the data there
mega-asr-loop tune lora-funasr-nano pick --run lr1 --name a   # 6. choose the checkpoint on dev
mega-asr-loop verify --run lr1 --candidate a-best              # 7. once, on held-out
```

**1. Labels.** The training labels are the export the run's gate names, so the
label-convention check at `predict new` sees exactly what trains. A label is a
take's label from the store at a tier you pick (`engine` included, through
the passes you name with `--pass`), or one recognizer's output (`--label
<engine>`); every label carries its convention, who wrote it and how, and
`export.json` lists the label and decision ids. Held-out takes never leave
for training.

**3. The bundle.** `<data>/lora/<name>/` holds `data/` (the segments, `seg/`,
`train.jsonl`, `valid.jsonl` and each step's report), `recipe/` (the scripts,
as the GPU host runs them), `bundle.json` (every input's sha256, the counts,
the label convention) and `commands.md`. It decodes with the gate engine's
FunASR root and uses the seal's copies of your corrections, hotwords and
terms, so the model trains on what the gate measures with. prepare.py
decodes the store's own segments (`mega-asr-loop segment`, megavoice's
chunker): the export's, or, for a take the export found uncut, cut at bundle
time, which needs mega-asr's asrbench (`--asrbench` or `[segment] asrbench`).
A `whole` segment is decoded as one window; a segment's own label is its text
when the export gives one, else the take's text is cut where the model's text
of each chunk ends. After `clean`, the bundle runs `labels ingest-recipe`:
every kept text and every decision goes back to the store as a derived row of
pass `clean` on its segment, and `bundle.json` lists those ids beside the
export's and counts segments and kept ones per category.

**4. The GPU host.** The loop does no remote execution; `commands.md` is the
runbook for you or your agent: send the bundle, install the pinned toolchain
once (`setup.sh`), fetch and label the public replay sets once, mix, train,
export the checkpoints to compare, bring them back, and delete the data on
the host. `bundle.json` records nothing about the host; `receive
--host-deleted` records the deletion in the run, and until then every verify
of the run says it is open.

**6. The choice.** The trainer keeps `model.pt.best` by its validation loss,
which measures agreement with the labels' writing convention, not with your
references: run 4's rule picked the checkpoint that deleted least on valid and
most on held-out. So several checkpoints come back, and `pick` runs
`verify --dev` on each through the engine; held-out stays untouched until the
one `verify` of the chosen candidate.

**Use it.** A candidate is a file under `<data>/candidates/<name>/`. The loop
never writes megavoice's live config: to ship it, set `llm` under
`[asr.funasr]` in `~/.config/megavoice/config.toml` to that file, or try it
first with `megavoice --set asr.funasr.llm=<file> transcribe take.wav`.

## What each step does

**prepare.py: cut and align.** A take of `--whole` seconds or less (the
engine's `whole_max`, 60 s) stays whole, because megavoice decodes such a take
as one window and the model should see that window in training. Longer takes
are cut where megavoice itself cuts them (1.9 s pause, 30 s maximum). Each
piece is transcribed by today's model, and your text is split at the matching
places. With `--segments` (the loop's bundle passes it) a take is not cut
here: its store segments are copied and decoded, and each row names its
store `segment`, `category`, `label` and how its text was sliced. The output
is `segments.jsonl` and `seg/`.

**Your voice alone.** A dictation model should learn one speaker. The loop's
`speakers` step (`mega-asr-loop speakers fetch|scan|voice|split`, running this
folder's `speakers.py`) classes every take `single` (you alone), `multi`
(someone else speaks) or `unsure`; `export` leaves out `multi` and `unsure` takes by default. A
speaker taking turns with you is caught; a voice far below yours (−20 dB)
mostly is not. `speakers.py measure` reports the classes on recordings whose
answer you know (`truth: me|other|multi`).

**terms.py: your terms.** The words you say, found in your own labels (Latin
words inside Chinese sentences, capitalised words mid-sentence, your
vocabulary), each marked by Jev (TypeSafe, `TYPESAFE_API_KEY`) as a name to
spell exactly or an ordinary word; without the key your vocabulary's terms are
the names. `--label-fixes` (mishearing TAB intended) holds the labels' own
wrong spellings of your names, e.g. `orbit lee TAB Orbitly`: your labels may
come from another recognizer than megavoice, so megavoice's corrections table
rarely matches them.

**clean.py: clean and write the training rows.** It drops silent pieces and
pieces whose text does not match the audio, applies your corrections table,
and with `TYPESAFE_API_KEY` set drops pieces whose text Jev judges misheard.
Each row gets the exact prompt megavoice sends, including a hotword list for
rows that contain your terms; a fifth of the hotword rows carry exactly
megavoice's `hotwords.txt`. `--term-floor N` repeats the train rows of a name
fewer than N rows hold. `clean-report.json` has the counts per step and every
name's rows before and after.

Your labels' writing convention becomes the model's. If your references come
from another recognizer, and your labels leave out words it writes (Spokenly's
labels drop about 2 % of English function words that Seed-ASR keeps, and
这/个/是/我/的 in Chinese), the tuned model learns to drop them too.
`--relabel-from <label>` rewrites the labels in the words of that recognizer's
outputs in the store (`--relabel FILE` from a file; `--clean=--relabel-min-latin=0`
relabels every piece, not only English-heavy ones). Where the two texts differ
and the label holds one of your terms, the label's words stay, because a
general recognizer misses personal terms more often than it misses function
words. Dropping every Jev-flagged piece loses the speech densest in your terms;
with a relabel, `--repair` writes the term Jev named over the label's closest
spelling of it and drops the piece only when there is none.

**replay.py: keep the general language.** Trained on your speech alone, the
model drifts toward your labels' habits: it drops repeats, writes Arabic
digits, and loses some ordinary words. `mix` adds public speech, by default
10 % Mandarin (AISHELL-1 train speakers) and 5 % English (LibriSpeech
train-clean-100) of the result's hours. Each replay utterance is labelled with
the base model's own transcript, and only where that transcript matches the
reference (about 80 % do), so replay teaches the model nothing new and holds it
where it was. `mix` says when a source runs short of matching hours; label more
(`--limit`).

**finetune.sh: train.** The trainer validates every 1,000 steps, keeps the
checkpoint with the lowest validation loss as `model.pt.best` and the average
of the best five as `model.pt.avg5`, and stops after 2 epochs without
improvement. With no GPU the same command runs on the CPU, which is only
useful to check the setup.

**export.py: fold and convert.** It writes `qwen3-0.6b-q8_0.gguf` (LoRA folded
in, Q8_0 like the shipped file) and `export.json` with its sha256, which
`receive` checks. `funasr-encoder-f16.gguf` is written only when the adaptor
was trained (stage 2, `++audio_adaptor_conf.freeze=false`); a candidate swaps
only the LLM file, so `receive` refuses such an export.

**eval_data.py** fetches the public regression sets (ASCEND, AISHELL-1 test,
LibriSpeech test-clean) as manifests `{id, wav, ref, lang, dur_s, source}`.

## By hand

The scripts run without the loop too, from a checkout or a bundle's `recipe/`:

```bash
python3 recipes/funasr-nano/prepare.py --takes ~/my-takes --out ~/ft/data --root ~/funasr-root
uv run recipes/funasr-nano/terms.py ~/ft/data --vocab ~/my-terms.tsv
uv run recipes/funasr-nano/clean.py ~/ft/data --terms ~/ft/data/terms.tsv --runtime-hotwords ~/my-hotwords.txt
recipes/funasr-nano/setup.sh                                   # GPU host, once
PY=${MEGA_ASR_TRAIN:-~/.local/share/mega-asr-loop/train}/venv/bin/python
$PY recipes/funasr-nano/replay.py fetch --set aishell1 --out ~/ft/replay-zh
$PY recipes/funasr-nano/replay.py label ~/ft/replay-zh --limit 4500
$PY recipes/funasr-nano/replay.py mix ~/ft/data ~/ft/mix --replay ~/ft/replay-zh=0.10
recipes/funasr-nano/finetune.sh ~/ft/mix ~/ft/run
$PY recipes/funasr-nano/export.py --ckpt ~/ft/run/model.pt.best --out ~/ft/export
```

A folder of `<name>.wav` + `<name>.txt` is the input (a name starting
`YYYYMMDD` gives the take's day); `prepare.py --spokenly` reads a Spokenly
manifest. Without `--valid-clips`, `clean.py` draws valid by whole days.

## Files

| file | runs on | does |
|---|---|---|
| `prepare.py` | your machine | recordings → segments (whole up to 60 s) with realigned labels |
| `speakers.py` | anywhere | your voice alone vs other voices audible, per recording |
| `terms.py` | anywhere | your term list from your labels, names marked by Jev |
| `clean.py` | anywhere | label cleanup, prompts, split → `train.jsonl`, `valid.jsonl` |
| `setup.sh`, `requirements.txt` | GPU host | pinned toolchain under `$MEGA_ASR_TRAIN` (default `$XDG_DATA_HOME/mega-asr-loop/train`) |
| `replay.py` | GPU host | public Mandarin and English replay, labelled by the base model, mixed into your rows |
| `finetune.sh` | GPU host | FunASR trainer, LoRA; `cpu_train.py` runs it without CUDA |
| `export.py` | GPU host | fold LoRA, write the GGUF |
| `eval_data.py` | anywhere | the public test sets as manifests |

Your recordings, labels, bundles and checkpoints never go in this repo; they
live under the profile's data root, mode 700.
