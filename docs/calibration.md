# Calibration: references you can score against

A recognizer's output is not a reference, and neither is a second recognizer's. Calibration builds careful
references for a sample of your takes: one reader per take works from every text the loop holds for it (every
engine's output, what you sent and whether you edited it, the conversation turn you were answering, your known
terms), an independent blind reviewer redoes a subset, and the two are compared before any reference is used to
score an engine.

A round lives in `<data>/calibration/<round>/` (default round `r1`) and runs in five steps:

```
mega-asr-loop calibrate sample     # draw the takes              -> sample.jsonl
mega-asr-loop calibrate packets    # one packet per batch        -> packets/batch-N.md, packets/review.md
mega-asr-loop calibrate annotate   # optional: run [annotator]   -> refs/batch-N.jsonl
mega-asr-loop calibrate annotate --review                        -> review/reviewer.jsonl
mega-asr-loop calibrate agree      # annotators vs the reviewer  -> agreement.json, reports/calibration.md
mega-asr-loop calibrate collect    # references into the store   -> takes.jsonl `reference`
mega-asr-loop score                # every engine against them
```

The sample needs a `split` and a `lang` on every take (`mega-asr-loop split`, `mega-asr-loop inventory`).

## The sample

The profile's `[calibrate]` table sets the sizes. Its defaults are the ones the method was first run with: 100
dev and 50 held-out takes, 30 takes per annotator batch, and a reviewer subset of 30 dev and 10 held-out takes.

- **Strata** are (split, language), languages `mixed`, `zh` and `en`. Each split's size is shared out over its
  languages. A language whose proportional share falls below `floor` of the size (default 10 %) gets that floor,
  or every take it has. The rest is proportional to the pool, largest remainder first.
- **The draw:** within a stratum, takes are sorted by (day, duration, id) and picked at even intervals from a
  start seeded by `seed`. Days and lengths spread without either being weighted.
- **Forced ids** (`force`) are always drawn and count toward their stratum. Use them for your own labelled takes,
  or for the only takes from a rare microphone. A forced take may carry a `mic-test` or `empty` flag; any other
  take with one of those flags is not drawn.
- **Eligible takes** have a split, a language other than `none`, and at least one output with text.
- **Batches** are dealt by a seeded hash, so every batch mixes days, languages and lengths. The reviewer's subset
  is a systematic draw by the same hash, within each split.
- **One corpus:** `--source <kind>` draws only that source's takes (`calibrate sample --round sw1 --source
  superwhisper`), for a source whose own held-out set is reported on its own. A forced id of another kind is left
  out of that round.

The same store and profile always give the same sample. A round is drawn once, because its references depend on
it; for a new sample, use `--round r2`.

## Packets

Each packet is the brief followed by the batch's takes. The brief (`mega_asr_loop/calibrate/brief.md`) holds the
rubric: verbatim, fillers kept, canonical term spellings, Arabic digits for quantities, and `[?a|b]` marks for
spans the evidence cannot settle. It also holds `[speaker] description` and the known terms from
`[vocabulary] terms` (`term<TAB>what it is`) and `hotwords`.

For each take, the packet shows:

- every output: raw, and after corrections when that differs, and which output was delivered;
- your own label, when there is one (authoritative);
- what you sent, and whether you edited it before sending;
- the tail of the turn you were answering (`context_chars`).

Nothing else about a take goes in: no path, no device, no audio hash. The reviewer's packet shows the same
evidence under the reviewer's brief, and never anyone's reference.

## Answers

One JSON object per take, on its own line:

```
{"id": "mv:20260301-101500", "reference": "呃，我们把 Zephyr 的 [?build|built] 再跑一遍。", "uncertain": [{"span": "[?build|built]", "why": "…"}], "source": "context", "notes": ""}
```

You can write the answers by hand into `refs/batch-N.jsonl` and `review/reviewer.jsonl`. Or set `[annotator]
command`: `annotate` pipes each unanswered packet into it on stdin and reads JSONL from stdout. Any headless
agent works this way, and the repo carries no model SDK.

A batch is refused whole, naming the file and line, when a line:

- is not JSON;
- lacks an id or a reference;
- names a take that is not in its packet;
- repeats an id;
- leaves a `[?` mark unclosed.

## Agreement

`agree` compares each annotator reference with the reviewer's, reading both at their best guess (`[?a|b]` → a).
It reports:

- how many takes are identical after normalization, and how many verbatim;
- the normalized token distance: micro, over the annotator's tokens, and as a per-take mean;
- the disagreeing spans;
- each side's uncertainty marks.

It reports these overall and per split, the way calib-errors' `agree.py` measured them.
`tests/fixtures/calib/agree-expected.json` holds that script's own numbers on a fictional pair.

Every disagreeing span is listed in `reports/calibration.md` under Open spans, with a proposed answer: the
reading that more of the take's outputs hold, and the annotator's on a tie. Settle the spans, then write one
line per changed take to `resolutions.jsonl` in the round folder: `{"id", "reference", "note"}`.

The agreement measures two readers of the same text evidence, not two listeners. Where every engine errs the
same way, both references inherit the error. The marks are the honest bound on that.

## Audit

The reviewer read the same text evidence as the annotators, so their agreement cannot see an error both inherit.
`calibrate audit` measures the references against a second, independent reference for a subset:

```
mega-asr-loop calibrate audit                        # draw 40 takes, write audit/packet.md; with answers: measure
mega-asr-loop calibrate audit --against refs.jsonl   # measure against an existing reference set instead
```

- **The subset** is 40 takes of the round's sample, a systematic draw by the reviewer's hash under its own seed
  (`audit/sample.jsonl`).
- **The packet** (`audit/packet.md`) shows every output named by its family (docs/dataset.md § Families and backing)
  and nothing of the conversation, what you sent or your label: the audit reader works from evidence the
  annotators did not use. A listener is the other kind of audit: write the answers by hand.
- **The answers** go to `audit/refs.jsonl`, in the annotators' format, by hand or from `[annotator]
  audit_command` (the packet on stdin, JSONL on stdout). The next `calibrate audit` measures them.
- **`--against FILE`** takes an existing set (`{"id", "reference"}` per line, any takes of the store) and stores a
  copy as the round's `audit/refs.jsonl`. `--evidence` says what its reader used and `--lean` which engine the
  gate references lean towards when you know it (`base` when their annotators saw the base model's raw text).

Each audited take's gate reference (its label at tier `reviewed` or above) is compared with the audit reference as
`agree` compares two readers. `dataset.json` `calibration.<round>.audit` stores `takes`, `ref_error` (the
normalized distance, micro), `ci` (its bootstrap 95 % interval over takes), `mode`, `evidence`, `lean`, `partial`
(fewer than 30 takes compared), `refs` and the agree counts; `audit/agreement.json` holds the per-take rows.
`ref_error` is the references' quality. It is not a tie band: most of a reference's own error cancels in a paired
delta between two models, so `verify` uses the audit references only to confirm the sign of an improvement.

## Collect

`collect` writes each annotated take's reference as a label row in `labels.jsonl` (docs/dataset.md), provenance
`annotator` with the round and batch, and resolves those takes' `reference` view in `takes.jsonl`, with these fields:

- tier `reviewed`;
- convention `rubric-v1`;
- the round's agreement;
- `reviewed`, whether this take was in the reviewer's subset;
- the annotator's `source` and `notes`;
- `resolved` when a resolution replaced the annotator's reading.

It refuses to run before `agree` has measured the round. It lists takes that have no reference yet, and refuses
an id that two batches both answered.

A take whose stored reference is your own label keeps it: a label outranks every other tier. A pre-send edit
does not. It is evidence, not a full label: you fixed the spans you noticed and sent the rest as the engine wrote
it. So a reviewed reference replaces an edit, and the sent text stays in the take's `context`, where the packets
show it to the annotator. Reference tiers from strongest to weakest are `label`, `reviewed`, `edit`, `consensus`
(docs/dataset.md); the store never lets a weaker tier overwrite a stronger one. `score`, `errors` and gates use
`reviewed` and above; an edit-tier take enters a score only when you ask for it (`score --tier edit`).

## Error classes

Once references exist, `errors` sorts every scored error into a class with its fix routes:

```
mega-asr-loop errors packets    # spans per engine            -> <data>/errors/e1/spans.jsonl, packets/<engine>-N.md
mega-asr-loop errors annotate   # optional: run [annotator]   -> labels/<engine>-N.jsonl
mega-asr-loop errors collect    # join, reconcile, report     -> spans-classified.jsonl, reports/errors.md
```

- **Spans.** `packets` scores every output against its reference, in normalized mode. By default it uses the
  `text` field, dev takes and tier `reviewed` or above; `--field`, `--split`, `--tier` and `--engine` change that.
  The alignment is cut into spans: runs of non-matching tokens, with 4 tokens of context on each side.
- **Packets.** One packet per engine per 220 spans, under the classification brief
  (`mega_asr_loop/errors_brief.md`), with your known terms. Each span carries a mechanical hint (`auto:`) and the
  take's uncertainty marks.
- **Labels.** One line per span: `{"n", "class", "fix", "note"}`.
  - The classes: `term-known`, `term-unknown`, `en-in-zh`, `homophone`, `mishear`, `dropped-content`,
    `dropped-disfluency`, `extra-repeat`, `extra-other`, `number-format`, `ref-uncertain`, `other`.
  - The routes: `correction`, `hotword`, `context`, `setting`, `training`, `none`.
  - A label without routes gets its class's usual routes, and the report says how many did.
  - A bad class or route, an unknown span number or a span labelled twice is refused with the file and line.
- **Reconciliation.** An engine's spans hold exactly its scored errors. The class table's edits plus the
  unclassified remainder equal the scorer's distance on the same takes. A span without a label is reported as
  unclassified, never dropped. `collect` exits 1 when an engine does not reconcile.
- **Fillers and punctuation** are not classes, because normalized text holds neither. `reports/errors.md`
  gives them as side counts from the verbatim score of each engine's raw output.
