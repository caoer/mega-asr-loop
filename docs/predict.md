# Predict, then verify

A change to your recognizer is written down before it is measured. You write what the change should move, by how
much and why; you seal that prediction with the gate it will be held to; and only then does anything decode. The
result sets every prediction beside what was measured, and the run is complete only when every miss is explained.
This is how the loop stops a tune from being judged by whatever number happens to look good afterwards.

```bash
mega-asr-loop predict new c1 --engine funasr        # runs/c1/prediction.md and gate.toml
$EDITOR ~/.local/share/mega-asr-loop/default/runs/c1/prediction.md
mega-asr-loop predict seal c1                       # snapshot + hashes; from now on the run is fixed
mega-asr-loop verify --run c1 --dev --candidate a --candidate b    # choose on dev, as often as you like
mega-asr-loop verify --run c1 --candidate a         # once, on held-out: runs/c1/result.md
$EDITOR ~/.local/share/mega-asr-loop/default/runs/c1/why.toml      # one line per missed prediction
mega-asr-loop verify --run c1 --candidate a         # cached: re-scores, folds the whys in -> complete
mega-asr-loop predict status c1
```

## The run folder

Everything lives under `<data>/runs/<run>/` (mode 700), never in the repo:

| file | written by | what |
|---|---|---|
| `prediction.md` | you, from `predict new` | what each change should do, what should not move, and the predicted measurements |
| `gate.toml` | `predict new`, then you | the engine, the scoring, the items and their rules, the decode path |
| `ids/heldout.txt`, `ids/dev.txt`, `ids/set-<name>.txt` | `predict seal` | the takes the run is measured on |
| `refs.jsonl` | `predict seal` | their references, language, length and audio sha, as they were at the seal; each reference's label id, provenance family and backing votes, the voting families' texts, and the take's segment categories |
| `audit.jsonl` | `predict seal` | the audit references of the calibration round `gate.audit` names (absent without an audit) |
| `vocab/` | `predict seal` | copies of the hotwords, corrections and terms files the engine used |
| `snapshot.json` | `predict seal` | the engine's decode path and config sha, the id lists' shas, the conventions, the family map and the gate engine's family, the audit's summary |
| `run.json` | every step | the seal (a sha256 per sealed file), `status`, `edited_after_seal`, cloud hours sent, GPU minutes, what ran |
| `hyps/<engine>/<variant>/<config_sha>.jsonl` | `verify` | every decode, cached and resumable |
| `result.md`, `result.json` | `verify` | the gate table, the predictions against the measurements, the measures no item gates |
| `why.toml` | you | `key = "why"` for each prediction that did not hold |
| `dev/<candidate>.md` | `verify --dev` | an A/B on the dev takes |

## prediction.md

`predict new` writes a template with `‹…›` placeholders; `predict seal` refuses while one is left. Three parts are
prose for the reader: what each change should do (the measures it moves, the size against the base, the mechanism
with its counts, the cost), what should not move, and the label convention. The fourth, **Predicted measurements**,
is the table verify checks:

```markdown
| key | measure | predicted |
|---|---|---|
| terms | terms | delta 8..12 |
| mixed | rate@mixed | delta -0.6..-0.3 |
| deletions | content_deletions | ..160 |
| cloud | cloud_hours | 0..0.5 |
```

- `measure` is a gate measure (below) or a run cost: `cloud_hours` (hours of audio this run sent to cloud engines)
  or `gpu_minutes` (recorded in run.json by the tune step that trained the candidate).
- `predicted` is `lo..hi` for the candidate's value, or `delta lo..hi` for its change against the base. An end may
  stay open (`..160`, `8..`). Rates are percent and a rate's delta is points; counts are counts; latency is seconds.
- After verify, each row is `held`, `missed, better`, `missed, worse` or `not measured`. Every row that is not
  `held` needs a why in `why.toml`, keyed by its `key`, before the run is complete. A miss in the good direction is
  still a miss: the point is to learn what the prediction got wrong.

## gate.toml

```toml
[gate]
engine = "funasr"      # base and candidate decode through this engine
tier = "reviewed"      # the weakest reference tier scored
mode = "folded"        # folded (decision 21: disfluency folding + numeral normalization), normalized or asrbench
field = "text"         # text (delivered, after corrections) or text_raw
terms = "~/.config/megavoice/vocabulary.tsv"   # named terms, first tab column; "" = no term measures
ordinary = []          # terms that are ordinary words, which `names` leaves out
labels = ""            # the tune's training labels (an export dir): the label-convention check
resamples = 10000
tie = "on"             # the sensitivity verdict judges rate items; "off" = charged values only
audit = ""             # the calibration round whose audit the seal copies; "" = the newest that covers the takes
exclude_families = []  # families that never vote for this run (the training labels' engine, say)

[decode]               # the engine's decode path when the gate was written
whole_max_s = 60.0
...

[[set]]                # a public set, once fetched: take ids in the store, one per line
name = "aishell1"
ids = "~/.local/share/mega-asr-loop/default/sets/aishell1.txt"

[[item]]
name = "term hit rate"
measure = "terms"
min_delta = 5.0
```

An item is a measure and one rule against the base: `min_delta = d` (candidate ≥ base + d), `max_delta = d`
(candidate ≤ base + d) or `max_ratio = r` (candidate ≤ base × r). `predict new` writes the session's gate (decisions
21 and 32): term hit rate ≥ base + 5 pt, overall error ≤ base, content-token deletions ≤ base × 1.1, each language
≤ base + 0.5 pt, latency p50 and p90 ≤ base × 1.1. It writes a language item only when your held-out takes have
that language, and a term item only when the profile names a terms file. When the held-out takes include takes over
the engine's `whole_max` it adds forced-cut content deletions (`content_deletions@chunk-forced`) ≤ base × 1.1, and,
when in addition most held-out references have 2 or more voting families, decode events ≤ base. Add public-set
items once they are fetched. examples/gate.toml is a worked gate.

A gate never scores `engine` text: `tier = "engine"` is refused (engine text is a training label, not a reference).

### Measures

`metric[@scope]`, taken over the takes both sides decoded:

| metric | what | better |
|---|---|---|
| `rate` | error rate in the gate's mode: token edits / reference tokens (CER on Chinese, WER on English, MER mixed) | lower |
| `verbatim` | the same, verbatim | lower |
| `terms` | named-term hit rate: occurrences the output kept / occurrences in the references | higher |
| `names` | the same, leaving out `ordinary` terms | higher |
| `punct` | punctuation errors / reference marks, verbatim | lower |
| `content_deletions` | deleted reference tokens that are neither a filler nor inside an immediate repeat, on the gate's mode alignment | lower |
| `decode_events` | runs of 8 or more consecutive deleted reference tokens in one segment (below) | lower |
| `backed` | the error rate over backed reference tokens, `ref-gap` insertions not charged | lower |
| `audit` | the error rate against the audit references, on the audit subset | lower |
| `latency_p50`, `latency_p90` | decode latency per take, seconds | lower |

Scopes: `all` (the default: the held-out takes, less any public set's), `zh`, `en`, `mixed`, `le10`, `10-30`,
`30-60`, `gt60` (take length in seconds), a segment category `whole`, `chunk-pause`, `chunk-forced`, `tail`
(`rate`, `content_deletions` and `decode_events` only), or a set's name. Every rate and count carries a paired
bootstrap 95 % CI of its change: takes resampled with replacement, both sides together.

**One scorer per comparison.** Every gated count runs on the gate's mode: in `folded` (the default) 一二三 and 123
are the same tokens, so a numeral written the other way is no content deletion; `asrbench` mode stays available
for parity with `megameet score`. Traditional characters are written simplified before the `folded` alignment. The
term measure tokenizes terms and text alike, in the gate's mode (asrbench's own `score` reads its terms unfolded).
Fillers, punctuation, erhua (儿) and case-only differences are side counts on the verbatim score, printed under
Not gated and never a gated measure. result.md names the mode in each table's header.

**Categories and decode events** (a segment is a run of audio the runtime decodes at once: one `whole` window, or a
chunk of a take over `whole_max`; `mega-asr-loop segment` cuts them). The take's reference is aligned to the
output's per-segment texts in order. An error belongs to the segment whose text holds it; a deleted reference token
to the segment of the last hypothesis token before it; an error within 3 tokens of a boundary between two chunks to
the boundary's category (a forced cut is `chunk-forced`, a pause `chunk-pause`). A decode event is a run of 8 or
more consecutive deleted reference tokens, placed whole in the segment where it begins, when that segment holds 20
or more reference tokens and, when the reference has votes, 6 or more of the run's tokens are backed. It is defined
against the reference, so a candidate that drops a base's hallucination scores no event. An engine that keeps no
per-segment text leaves category items unmeasured; its takes count as one segment each for decode events.

## Sealing

`predict seal` checks the prediction (no placeholder, at least one row, every row parses) and the gate (every item
has a take in scope; a term item has a term in its references), then snapshots:

- the held-out and dev takes with a reference of `tier` or above and readable audio, and each public set's takes;
- their references, as refs.jsonl: verify scores against these even if the store's references change later; with
  each its backing votes (when the label's text is the reference's), the voting families' texts and the take's
  segment categories. Run `segment` and `backing` before the seal: a later run of either does not reach this run;
- the audit references of `gate.audit`'s round (or the newest audit covering the takes), as audit.jsonl;
- copies of the hotwords and corrections files the engine reads, and the terms file: the base decodes with these
  copies, so a table you edit between the seal and verify moves neither side;
- the engine's decode path and config sha, and its family. The seal refuses when the engine's decode path is not the
  one gate.toml `[decode]` names: the gate would be measuring a different path from the one it was written for. It
  refuses an item whose scope holds no take, a category item on takes not yet segmented included.

Then every sealed file's sha256 goes into run.json. A sealed run cannot be sealed again, and `predict new` refuses to
rewrite it: a new prediction is a new run.

## Verifying

- **`verify --run R --candidate NAME`** decodes the base and the candidate through the gate's engine on the sealed
  held-out takes (and the sets), then writes result.md. A candidate is `<data>/candidates/<name>/candidate.json`
  (`{"set": {"asr.funasr.llm": "…"}, "files": {"corrections": "corrections.tsv"}}`, file paths relative to that
  dir; a tune step writes it) plus `--set`, `--hotwords` and `--corrections`. Files the candidate does not replace
  are the snapshot's copies.
- **One candidate per run on held-out.** Once a candidate is verified on held-out, the run refuses any other, or
  the same name with changed files or settings. Choosing among candidates happens on dev.
- **`verify --run R --dev --candidate A --candidate B`** is that choice: the same gate on the dev takes, written to
  `dev/<name>.md`, the run's status untouched, held-out never decoded. It names the candidate that passes the most
  items, then has the lowest error rate.
- **Corrections tables.** megavoice applies its corrections table itself. For an engine that applies none
  (funasr-cli, the local runtimes, Volcengine), verify applies each side's table with `post.py`, the loop's port
  of megavoice's matcher (tests/fixtures/post/ holds megavoice's own outputs), so every engine is scored as the app
  would deliver its text. A candidate that changes nothing the engine reads, such as a corrections table on such an
  engine, reuses the base's decode: nothing is decoded or sent twice.
- **The sensitivity verdict** (`tie = "on"`). A reference has its own errors, and a delta smaller than their
  effect is not a result. Each `rate` item is read three ways: charged (every reference token, the item's own
  numbers), backed-only (the tokens 2 or more independent families heard; the gate engine's family, each
  reference's own family and `exclude_families` never vote; an insertion 2 families also made is `ref-gap` and not
  charged) and on the audit subset against the independent audit references. The verdict is `worse` when the
  backed-only CI lies above zero, `better` when it lies below zero and the audit subset's delta is below zero too,
  otherwise `tie`. A tie passes a max_delta or max_ratio item (no worse) and fails a min_delta item (must improve);
  `worse` holds the backed-only values to a max rule; `better` passes. Without 2 voting families, or without an
  audit where only the audit could decide, the verdict is `unmeasured`: the item is judged on its charged values and
  the run stays incomplete until it is measured or `tie = "off"`. result.md's Reference sensitivity table prints the
  three deltas, the unconfirmed share, the ref-gap insertions, the verdict and why, and the audit's distance from the
  gate references (their quality, never a tie band) with its evidence and lean.
  docs/evaluation.md § 5 reads result.md top to bottom.
- **Warnings** in result.md name what moved since the seal: a vocabulary file, the engine's decode path or config,
  a reference, a take's audio, and a training-label convention that differs from the references'.
- **Cloud engines.** A verify that would send more audio than the engine's `ceiling_hours` needs a sealed
  `cloud_hours` row that covers the run's total, and `--yes`. The hours sent are logged in run.json and
  `<data>/cloud.jsonl`, and measured against that row.
- **Status.** `complete` when nothing sealed was edited, every take decoded on both sides, every item was measured,
  and every miss has a why; otherwise `incomplete`, with the reasons at the top of result.md. The gate's verdict,
  pass or fail, is separate: a run can be complete with a failed gate. verify exits 0 when the run is complete.
- **Edits after the seal** are found by every `verify` and `predict status` and recorded in run.json's
  `edited_after_seal`, for good: putting the file back does not clear it, and the run can no longer complete.

## Tuning

Each tune step builds a candidate for a sealed run under `<data>/candidates/<name>/` and ends with its A/B on dev
(`verify --dev`). None writes into the app's live config or your vocabulary files: shipping a candidate is your own
`megavoice config set` or file copy.

```bash
mega-asr-loop tune corrections --run c1 --name rules1 --round e1   # mined rules added to the snapshot's table
mega-asr-loop tune hotwords --run c1 --name hot1 --from terms-mined.txt
mega-asr-loop tune settings --run c1 --name win30 --set take.whole_max=30s
mega-asr-loop verify --run c1 --dev --candidate rules1 --candidate hot1 --candidate win30
```

- **corrections** reads an errors round's classified spans (`errors collect`). Every dev substitution span routed to
  `correction` is counted per pair, and a pair seen `--min-count` times (2) becomes a rule. The mishearing is
  spelled as the engine wrote it, in lower case so it matches any case. The intended text is spelled as the named
  term or the reference writes it. A rule is kept only if it passes review. It must not change a dev reference: a
  mishearing that is also an ordinary word there becomes a `zh:` rule, or is dropped. On the engine's own dev
  text, it must fire, improve at least one take and make none worse. Your rules stay byte for byte, with the new
  ones appended under comments that carry their counts. `mined.jsonl` says why each pair was kept or dropped.
  Held-out spans are never read.
- **hotwords** keeps every current hotword and adds the named terms the base misses most on dev. The terms are
  the run's own, plus any `--from` list (recipes/funasr-nano/terms.py's output is one). It adds up to `--limit`
  (megavoice's 50), and needs an engine that takes hotwords.
- **settings** is one config delta, checked by the engine before anything is written: megavoice pins `asr.engine`
  and `compare.on`, and funasr-cli takes only `llm`.
- **lora-funasr-nano** trains: `bundle` turns the gate's training labels into a data bundle and a runbook for a GPU
  host, `receive` makes each checkpoint that comes back a candidate and records the GPU minutes, and `pick` is the
  `verify --dev` among them. recipes/funasr-nano/README.md is its page.

## For tune steps

A tune plugin that trains or builds a candidate for a run calls `predict.require_sealed(cfg, run)` first, which
refuses an unsealed run and records any edit since the seal; writes the candidate into `<data>/candidates/<name>/`
with its `candidate.json`; records its GPU minutes with `Run.update(gpu_minutes=…)`; and picks through
`verify --dev`, never through its own validation loss (decision 13: a valid set written in the training labels'
convention measures agreement with that convention, not with your references).
