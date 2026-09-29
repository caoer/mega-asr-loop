# Evaluation: what a number is worth

An error rate is a comparison between a recognizer's text and a reference. The reference is not the truth. The
scorer decides what counts as an error, and the audio was cut into windows before anything decoded it. This page
is the procedure the loop follows so that a change of model moves the number and nothing else does. It goes in the
order a run happens. The linked pages hold each command's details.

```
inventory → split → segment → engines run (3 or more families) → backing → calibrate … collect → calibrate audit
          → score → errors → select → predict new → predict seal → tune → verify
```

The rates quoted below come from one speaker's store, a Mandarin–English dictation corpus of a few thousand takes.
They show sizes; they are not targets.

## 1. What a reference is worth

References have **tiers**, strongest first (docs/dataset.md § labels.jsonl):

| tier | what it is | scores a gate |
|---|---|---|
| `label` | what you wrote yourself | yes |
| `reviewed` | an annotator's reference that a blind reviewer checked (docs/calibration.md) | yes |
| `edit` | your pre-send edit: you fixed the spans you noticed | only with `score --tier edit` |
| `consensus` | 3 or more families agreeing (§ 4) | no |
| `engine` | a recognizer's text used as a training label | never: `gate.toml` refuses `tier = "engine"` |

A reviewed reference still has errors of its own. In the store above, the gate references were 3 % off a second
reference built from other evidence. About a fifth of every model's errors sat on tokens that none of three
independent engine families heard. One reference lacked a sentence that was spoken, and a model was charged nine
insertions for hearing it. Two things follow.

- **Per-token confidence.** `backing` stores, on every take label, which families heard each token (§ 4). A reference
  token is `backed` when 2 or more voting families hold it, `split` when one does, and `unconfirmed` when none does.
  `score`, `errors` and `verify` report three columns per rate: charged (every token), backed-only (errors on backed
  tokens, with `ref-gap` insertions left out), and the unconfirmed share. An insertion that 2 or more voting
  families also made is a **reference gap**, and the next calibration round should fix that reference. `errors`
  classes a span `ref-uncertain` when none of the output's voting families heard its reference tokens, unless the
  annotator labelled it otherwise; with fewer than 2 voting families nothing is classed this way. A span the
  reference itself marks uncertain (`[?a|b]`) gets `ref-uncertain` as the annotator's hint.
- **An independent audit.** `calibrate audit` compares a subset of the round's references with a second reference
  built from evidence the annotators did not use: a person listening, or a reader given only the families'
  outputs (docs/calibration.md § Audit). Its `ref_error` is the references' quality. It is **not** a tie band.
  Most of a reference's own error cancels in a paired delta between two models. A reference moves the delta only
  where it is wrong *and* the two models differ. Used as a band, a 3 % reference error would call a 50 %
  regression a tie. `verify` uses the audit only to confirm the sign of an improvement (§ 5). Record what the audit
  reader saw (`--evidence`) and which way the gate references lean when you know it (`--lean base` when their
  annotators read the base model's raw text).

## 2. Scorers, and what each one hides

| mode | folds | use it for |
|---|---|---|
| `normalized` | case, punctuation, fillers, Chinese numerals starting with a digit or 十, `-`/`_` in words, 她/它 → 他 | calibration: agreement between readers, `errors` spans |
| `verbatim` | nothing but NFKC | side counts: punctuation, fillers, erhua (儿), case |
| `asrbench` | mega-asr's `asrbench score` exactly: number words, 的/地/得, spelled letters, a letter–digit split | parity with `megameet score` and asrbench |
| `folded` | traditional → simplified first, then `asrbench` plus disfluency folding (extra fillers; immediate repeats, a hypothesis's only where the reference repeats that n-gram at the aligned place) and one way of writing every number | the gate (the default) |

Each fold hides a real difference on purpose, so two modes never share a table:

- **One scorer per comparison.** A gate's every count runs on its own mode's alignment: the rate, content
  deletions and decode events alike. In `asrbench` mode 一二三 against 123 counts deletions. In `folded` it counts
  none. In the store above that one convention was 15 of a candidate's "deletions" and 9 of its base's. result.md
  names the mode in every table header.
- **Conventions are not errors.** Fillers, punctuation, erhua and case are side counts on the verbatim score. They
  are printed under Not gated and never gated. Punctuation especially: a cloud engine can punctuate the same audio
  differently from call to call.
- **Terms** are tokenized like the text, in the gate's mode, so a term matches where the text matches. asrbench's
  own `score` reads its terms unfolded, so its term rates can differ from the loop's on the same outputs.
- **Scripts.** A family that writes traditional characters (Whisper, often) is folded to simplified before backing
  and before the `folded` alignment. The built-in table is `mega_asr_loop/t2s.txt`, or `opencc` when installed.

## 3. Segmentation: the runtime is the oracle

A recognizer is scored on the windows the app decodes, because that is what the user hears back. megavoice decodes
a take of up to `take.whole_max` (60 s) as one window, trimmed of leading and trailing silence (200 ms margin),
without the recognizer's VAD. It cuts a longer take with an energy chunker: a cut at a 1.9 s quiet run once the
chunk holds 3 s, or a **forced** cut at 30 s after the quietest block of the chunk's last 3 s. Chunks are decoded
with the recognizer's own VAD on, and their texts are joined. Raising `whole_max` far above 60 s is no shortcut:
in the store above, FunASR's error rate on one window reached 16.5 % at 3 minutes and 57 % at 8.

`mega-asr-loop segment` cuts every take exactly so, with mega-asr's own `asrbench split -whole` at your
`take.*` constants (from `megavoice config show` when the profile names a megavoice engine, else the defaults).
There is no Python port of the chunker or the trim: a port drifts, and parity is the point. Without an asrbench
the step refuses. Build it from a mega-asr checkout (`go build ./cmd/asrbench`) and name it with `[segment]
asrbench` or `$MEGA_ASR_ASRBENCH`. `segment` warns when asrbench's and megavoice's chunker versions differ.

Every segment carries the reason for each of its edges and one **category** (docs/dataset.md § segments.jsonl):

| category | what it is | what goes wrong there |
|---|---|---|
| `whole` | a take up to `whole_max`, one trimmed window | the headline path |
| `chunk-pause` | a chunk cut at pauses on both edges | little: a pause is a natural boundary |
| `chunk-forced` | a chunk with a forced edge on either side | a word split at the cut damages both neighbours |
| `tail` | the last chunk of a long take, when neither edge is forced | short windows, less context |

Two scopes cover long takes: the `gt60` length bucket (everything on the chunked path) and `@chunk-forced` (the
forced edges), which the default gate holds to its own item. A segment id holds the cut rule (the constants and the chunker version)
and the take's audio revision. A re-cut or a changed recording therefore writes new ids and never inherits labels
made on the old ones.

Scoring stays per take. The take's reference is aligned to the output's joined per-segment texts, and each error is
attributed to the segment whose text holds it (docs/predict.md § Categories and decode events). References are
never sliced at the base model's chunk edges, where the base would have the advantage. An engine that keeps no
per-segment text leaves category items unmeasured.

**Where it is simulated.** For takes recorded by another app (Spokenly, Superwhisper, a folder of WAVs), `segment`
cuts them as megavoice *would*. That recorder's pre-roll, gain and stop behaviour set the category mix, so those
categories are an estimate of the runtime's, not a record of it. The recognizer's inner VAD inside a chunk is
reproduced by decoding through the same CLI flags (the `funasr-cli` engine does), not by cutting rows at it.

## 4. Cross-recognition: families, not engines

A **family** is the unit of independence. Two Whisper builds share their mishearings, and so does one model sold by
two vendors. The profile's `[families]` table names each engine's family (docs/dataset.md § Families and backing).
An engine the table does not name is `unknown` and never votes. **A profile without `[families]` has no backing:
`select` assesses nothing and every backed-only column is `unmeasured`.**

When a comparison derives its mask from the stored votes, three kinds of family do not vote:

- the **candidate's** family: a model never vouches for itself;
- the **reference's provenance family**: a reference written from Seed-ASR text is never backed by `seed`;
- any family the run names in `exclude_families`, such as the engine that wrote the training labels.

Two voters are the minimum. With two, `backed` means both heard the token. `reports/backing.md` warns below three
and names the voters per candidate family. So choose the standard set from the candidate's side: 3 families that
are neither the candidate's nor the one your references were written from. A FunASR candidate scored against
Seed-written references needs families other than `funasr` and `seed`, such as Whisper, Qwen3-ASR, FireRedASR or
GLM-ASR. A source's recorded text (Spokenly's, Superwhisper's raw output) is an output of its family like any other.

- **Consensus** (`labels consensus`): where 3 or more families decoded a take and every two agree within 0.10, the
  most central output becomes a `consensus` label. It may train a model of another family (`export --family F`
  leaves family F's own consensus out) and it may fill the reference view of a take with nothing stronger. It is
  never a gate reference: engines that share a mishearing agree on the wrong text.
- **Selection** (`select`) drops a take when its declared families disagree past repair, one vote per family.

## 5. The gate, and how to read result.md

`predict new` writes the gate (docs/predict.md § gate.toml); you edit it, then `predict seal` fixes it before
anything decodes. Run `segment`, `backing` and `calibrate audit` **before** the seal, because the seal snapshots
the votes, the voters' texts, the segment categories and the audit references. A later run of any of them does not
reach a sealed run.

The default items: term hit rate ≥ base + 5 pt; overall rate ≤ base; content deletions ≤ base × 1.1; each language
≤ base + 0.5 pt; latency p50 and p90 ≤ base × 1.1. When the held-out takes include takes over `whole_max`, the gate
adds `content_deletions@chunk-forced` ≤ base × 1.1. When most held-out references also have 2 or more voters, it
adds `decode_events` ≤ base. A **decode event** is a run of 8 or more consecutive deleted reference tokens in one
segment of 20 or more reference tokens, 6 or more of them backed. That covers a premature stop or a skipped clause.
It is defined against the reference, so a candidate that drops the base's hallucination scores no event.

**The sensitivity verdict** (`tie = "on"`, the default) reads each `rate` item three ways and decides:

| verdict | when | max_delta / max_ratio item | min_delta item |
|---|---|---|---|
| `worse` | the backed-only delta's CI lies above zero | judged on the backed-only values | fails |
| `better` | the backed-only CI lies below zero **and** the audit subset's delta, against the audit references, is below zero too | passes | passes |
| `tie` | anything else | passes: no worse | fails: not an improvement |
| `unmeasured` | fewer than 2 voters, or no audit where only the audit could decide | judged on the charged values; the run stays incomplete | as charged |

A tie is "no worse", never "improved". An improvement needs the backed-only CI and an independent reference to
agree. A regression needs only the backed-only CI, including a regression confined to takes outside the audit.

Reading `runs/<run>/result.md`, top to bottom:

1. **Status and warnings.** `incomplete` names its reasons: an edit after the seal, a take not decoded on both
   sides, an unmeasured item, a miss without a why. The warnings name anything that moved since the seal: a
   vocabulary file, the decode path, a reference, a take's audio, or a training-label convention different from
   the references'.
2. **The gate table**, mode in the header: base, candidate, delta with its paired bootstrap CI, the rule, and
   `pass`/`fail`, with `(tie)` where the verdict decided.
3. **Reference sensitivity**: per rate item, the charged, backed-only and audit-subset deltas, the unconfirmed
   share, the ref-gap insertions, the verdict and why. It also gives the audit's `ref_error` with its evidence and
   lean, as a quality number.
4. **Predictions**: each row `held`, `missed, better`, `missed, worse` or `not measured`. Every miss needs a line in
   `why.toml` before the run completes.
5. **Not gated**: per language and per take length; per segment category, when the engine keeps per-segment
   text; decode events, each with its take, segment and length; then punctuation, fillers, erhua, case, and every
   measure no item gates.

## 6. Before a training run

A fine-tune costs GPU hours and teaches the model your labels' habits. Run this list first, in order:

1. **References.** A calibration round agreed and collected, and its audit measured and not `partial`. Know its
   `ref_error`, evidence and lean.
2. **Segments and backing.** `segment` and `backing` have run on every held-out take. Every reference has 2 or
   more voters, and 3 is better. `exclude_families` names the training labels' engine when it also decodes.
3. **The label convention.** Training labels are written in some convention (who wrote them, which recognizer,
   which pass). `predict new --labels` checks it against the references' convention. A mismatch trains the
   convention: a model trained on labels that drop function words learns to drop them. The trainer's own
   validation set is written in that same convention. In the store above, a model looked 40 % better on
   deletions against its validation labels and was 41 % worse on held-out references. Choose checkpoints with
   `verify --dev`, never by validation loss.
4. **Per-category counts.** `bundle.json` and `clean-report.json` count rows and drops per category. Check that no
   category, `chunk-forced` especially, lost its rows to cleaning before training.
5. **The prediction.** Someone who did not build the data reviews the data and the gate. Then write, per change,
   which measure moves, by how much and by what mechanism, with the counts behind it. Seal it.
6. **The export.** Take labels from the tier and passes you name (`export --tier engine --pass relabel` is fine for
   training). A relabel never reaches a gate, and `--family` leaves out the model's own consensus.

Then train, verify once on held-out, and explain every miss.

## On public speech

`examples/public-demo.sh` runs this path on 40 ASCEND clips with three local families, all sherpa-onnx on the CPU:
SenseVoice-Small (`funasr`), Whisper tiny (`whisper`) and a Zipformer transducer (`zipformer`). It needs uv,
ffmpeg and curl, plus mega-asr's asrbench for `segment` (without one it skips that step). Stand-in rules replace
the error annotator and the audit reader, so the demo's `ref_error` measures the audit rule, not the public
transcripts. With 14 held-out clips, expect the verdict to be `tie`. docs/day-one.md § 2 walks through what it
leaves.
