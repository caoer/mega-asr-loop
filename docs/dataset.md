# The dataset

Everything the loop knows about your recordings is one versioned dataset under the profile's data root. The
stores hold facts — recordings, the units the runtime decodes, labels and decisions — never a prompt, a hotword row
or a trainer field: those belong to a recipe's export. A new model is a new engine plugin and a new recipe; the
stores do not change.

```
<data>/
  dataset.json     schema 2; salts and rule versions; the family map; sources; calibration rounds; counts;
                   the migration log
  takes.jsonl      one row per recording (docs/record.md)
  segments.jsonl   one row per unit the runtime decodes
  labels.jsonl     one row per text written for a take or a segment
  decisions.jsonl  one row per drop or keep a pass decided
  backup/<date>/   the schema-1 takes.jsonl a migration started from
  runs/ candidates/ reports/ exports/ lora/   (docs/predict.md, recipes/funasr-nano/README.md)
```

Every row of the four stores carries `v: 2`. A row with a field its store does not name, or with another `v`, is
refused with the file and line.

## `dataset.json`

`schema` (2), `created`, `salts` (the split salts in force), `rules` (the rule versions the takes carry: split,
select, quality, lang, cut, backing), `families` (the `[families]` map `backing` used), `sources` (takes per source
kind), `calibration` (rounds and their audits, docs/calibration.md § Audit), `counts` (rows per store) and
`migrations` (one entry per migration or recipe import). It is the store's version marker: a data root with
`takes.jsonl` and no `dataset.json` is a schema-1 store; a fresh data root gets its `dataset.json` before its first
store file.

## `segments.jsonl`

A segment is one window the runtime decodes: a whole take up to `take.whole_max`, or a chunk of a longer take.

| field | content |
|---|---|
| `id` | `<take>#<rule>#<audio_rev>#<n>` |
| `take`, `n` | the take, and the segment's index in it from 1 |
| `start_s`, `end_s`, `dur_s` | the window in the take's audio |
| `category` | `whole`, `chunk-pause`, `chunk-forced` (either edge a forced cut), `tail` |
| `origin` | `{start, end}`: the reason for each edge |
| `cut` | `{rule, constants, chunker_version, from}`: `from` is `megavoice` or `defaults` |
| `wav`, `sha256` | the segment's audio, when written apart |
| `superseded` | true once the take is cut under another rule or its audio changed |

`rule` is a short hash of the segmenter's constants, where they came from and the chunker version; `audio_rev` is
the first 8 hex of the take's audio sha256. An id is therefore fixed per (rule, audio): a re-cut or a changed
recording writes new ids and never inherits the old ones' labels.

`mega-asr-loop segment` writes the rows. The cutter is mega-asr's `asrbench split -whole` (`[segment] asrbench` in the
profile, else `$MEGA_ASR_ASRBENCH`, else `asrbench` on PATH; the step refuses without one that prints `asrbench
version`). The constants are megavoice's `take.whole_max`, `take.chunk_pause` and `take.chunk_max` from `megavoice
config show` when the profile names a megavoice engine, else 60 s, 1900 ms and 30 s; the chunker's 3 s minimum and
8 dB margin are fixed. A whole segment is the take's window after `audio.TrimBounds`; a chunk's category comes from
its two edges (`start`, `pause`, `max`, `tail`, `whole`): `chunk-forced` when either is `max`, `tail` for the last
chunk, else `chunk-pause`. Segment WAVs live under `<data>/segments/<rule>/`, and dataset.json `rules.cut[<rule>]`
records the constants, `asrbench version` and `megavoice version`; `segment` warns when their chunker versions
differ. A take already cut under the current rule and audio is not cut again. For audio another app recorded, the
cut is the runtime's simulated on that app's recording (docs/evaluation.md § 3).

## `labels.jsonl`

| field | content |
|---|---|
| `id` | `<target>:<pass>:<params-hash>:<parent-hash>` (below) |
| `unit`, `target` | `take` or `segment`, and its id |
| `text`, `uncertain[]` | the text; `[?a\|b]` spans and their marks as `calibrate` writes them |
| `tier` | `label` > `reviewed` > `edit` > `consensus` > `engine`, or null for a migrated reference that had none |
| `convention` | how the text is written (`user`, `rubric-v1`, an engine's name, …) |
| `votes` | `{family: "0110…"}`, one character per `folded` token (written by `backing`, § Families and backing) |
| `provenance` | `{kind: engine\|annotator\|reviewer\|user\|consensus\|derived, engine, model, family, path, config_sha, round, batch, annotator, source, notes}` |
| `review` | `{reviewed, agreement, resolved}` |
| `meta` | `{correct, label_source, labeled_at}` |
| `pass`, `params`, `derived_from[]` | the pass that wrote a derived label, its parameters, its parent |
| `at` | when it was written |

Tiers: `label` is what you wrote; `reviewed` an annotator's reference a blind reviewer checked; `edit` your pre-send
edit (evidence, not a transcript); `consensus` agreeing engines; `engine` a recognizer's text used as a training
label (a source's recorded text, a relabel). Gates and `score` read `reviewed` and above; an export names the tier
it trains on, `engine` included; `engine` never reaches a gate, `score` or the reference view.

**Writers.** Sources write their label rows at `inventory`: your label and pre-send edit (`user`), and every text a
source recorded as its label (a Spokenly History label, a folder `.txt` read without `--labels-are-truth`,
Superwhisper's raw output: `engine`); `calibrate collect` writes `reviewed` rows (`annotator`, with the round and
batch); `export --label <engine>` stores the output it names as an `engine` row; `labels ingest-recipe` writes a
recipe's texts as derived rows. Each writer resolves the reference view of the takes it touched.

**Ids and passes.** A root label (a source, an annotator, you) has pass `root` and its last part hashes its
content: the same text written twice is one row, a changed text a new row. A pass (`relabel`, `corrections`,
`repair`, `clean`, …) writes a new row with `pass`, `params` and `derived_from`; `params` holds the pass's flags and
the sha256 of every file it read, and the last part hashes the parent's id, so a rerun with the same inputs is a
no-op and a changed file is a new row. A derived label's tier is its own: engine text (a relabel) is `engine`;
corrections or a repair over a parent keep the parent's tier.

**Append-only.** A row is never rewritten: a stored id is a no-op, the same id with other content is refused, and
only `votes` merge onto a stored row, family by family. A derived row's parent must already be stored.

**Resolve.** For a unit, the strongest root label at or above a tier floor (newest on a tie), then the newest leaf
of its `derived_from` chain through the passes the run names — none by default, the plain label — never stepping
onto a label below the floor. A gate's walk (floor `reviewed`) therefore stops before a relabel.

## Families and backing

A **family** is the unit of independence when engines vouch for a text: two Whisper builds, or one model behind two
vendors, are one family. Why the loop counts families, and which ones to decode: docs/evaluation.md § 4. The profile's `[families]` table names them (examples/config.toml carries a full map):

```
[families]
funasr = "funasr"                  # an engine name: [engine.<name>], or the engine a source recorded
doubao = "seed"
superwhisper = "whisper"
"spokenly/soniox-*" = "soniox"     # engine/model; the model part may hold * and ? wildcards
```

An exact `engine/model` key wins, then the first matching pattern, then the bare engine. An output no key names is
`unknown` and never votes. `engines list` prints each engine's family; `dataset.json` `families` records the map
`backing` last used.

**Votes.** `mega-asr-loop backing [--id ID]…` writes on every take label one vote string per family (`votes`), one
character per token of the label: the texts are folded traditional → simplified (a built-in table,
`mega_asr_loop/t2s.txt`; the `opencc` package when it is installed), cut into `folded` tokens, and aligned; a token
is `1` when an output of that family holds it at its aligned position, else `0`. A family with several outputs votes
once, `1` where any holds the token. The voting outputs are base decodes (never a candidate variant), not failed,
not a postprocessed rewrite, each with its raw text (before a corrections table). Votes merge family by family, so a
rerun after a new decode updates them. `dataset.json` `rules.backing` records the rule, the mode and the fold; a
label too long to align (over 4,000,000 token pairs) is skipped and listed.

**Masks.** A comparison derives its own mask from the stored votes: the candidate's family, the reference's
provenance family (a Seed-written reference is never backed by `seed`) and any family the run names do not vote. A
reference token is **backed** when 2 or more voters hold it (with 2 voters: both), **split** when one does,
**unconfirmed** when none does. Fewer than 2 voters leave the comparison `unmeasured`; `reports/backing.md` names the
voters per candidate family and warns below 3.

**Consensus.** `mega-asr-loop labels consensus [--id ID]…` writes a take label of tier `consensus` where at least 3
families decoded the take and every two of them are within 0.10 (normalized token distance over the longer text,
one output per family): its text is the output with the smallest summed distance, and its provenance names that
output's engine and family. It becomes the take's `reference` view only when no stronger label exists, and never
reaches a gate (floor `reviewed`). `export --family F` leaves out the consensus labels family F wrote, so a model
never trains on its own agreement.

## `decisions.jsonl`

`{id, unit, target, kind: drop|keep, pass, params, why, at}`: what a pass decided for a unit (`clean`'s empty,
mismatch or speaker drops, its train/valid keeps). Append-only like labels. An export lists the label and decision
ids it used.

## Merge rules

- **takes.jsonl** merges by id: a rerun adds and updates and never drops. A new id is appended; a known id is
  updated field by field; a table merges key by key; `outputs` merge by `(engine, model, kind, path, config_sha)`;
  `flags` keep their union; `device` is replaced whole. `reference` is the view of the take's resolved label
  (`labels resolve`, floor `consensus`, so never an `engine` label) with the label's id in `reference.label`; a
  reference is never replaced by one of a weaker tier.
- **segments.jsonl** merges by id and is immutable: a stored id changes only its `superseded` flag; writing a take's
  segments under one (rule, audio) marks its segments under any other `superseded`.
- **labels.jsonl** and **decisions.jsonl** are append-only with idempotent ids.

Every store is written under a lock (`<store>.lock`) to a temporary file that replaces it whole (mode 600).

## Commands

- `mega-asr-loop labels resolve [--pass P]…` writes every take's `reference` from labels.jsonl. A take with no
  label at `consensus` or above keeps what it has.
- `mega-asr-loop labels ingest-recipe DIR…` imports a recipe data dir into a schema-2 store, as `--import-recipe`
  below; `tune lora-funasr-nano bundle` runs it after `clean`.
- `mega-asr-loop export [--tier T] [--pass P]…` reads each take's label by the resolve walk from tier `T` through
  the passes named, applies those passes' decisions, and lists in `export.json` every label and decision id it used.
  A folder export carries each take's live segments; a take with a segment label (a derived row of a named pass
  that derives from the take's label, or a segment's own root label) or a dropped segment goes by segments, and
  its segments without one are left out and counted per category.
- `mega-asr-loop migrate [--import-recipe DIR]…` — below.

## Migration

A schema-1 store refuses every verb but `migrate` until migrated. `migrate`:

1. reads every schema-1 row and refuses, naming the take and the field, on anything schema 2 has no slot for;
   nothing is written and the store stays schema 1;
2. copies `takes.jsonl` to `backup/<date>/` and marks the backup started;
3. writes takes (with `v: 2`), segments, labels and decisions, then `dataset.json` last. Each take's reference
   becomes a label row: `source`, `notes`, `batch` → `provenance`; `reviewed`, `agreement`, `resolved` → `review`;
   `correct`, `label_source`, `labeled_at` → `meta`; a reference with no tier gets `tier: null` and is listed
   (`calibrate collect --round` reclaims it). Each text a source recorded as its label — a Spokenly History label,
   a folder `.txt` read without `--labels-are-truth` — becomes an `engine` label. Decoded outputs stay outputs.

A migration cut short leaves no `dataset.json`: every other verb says `migration incomplete: rerun migrate`, and the
rerun starts again from the started backup. The report lists other schema-1 stores under the data root (a parity
copy); they are not migrated.

**`--import-recipe DIR`** imports a recipe data dir (prepare.py's `segments.jsonl`, clean.py's `train.jsonl`,
`valid.jsonl`, `decisions.jsonl`, `clean-report.json`). Clips map to takes through the loop export the recipe's
`bundle.json` names (clip name → take id); a recipe run without the loop maps by `segments.jsonl`'s `source`
(`spokenly` clip → `sp:<clip>`; `takes` clip → `mv:<clip>` or `dir:<clip>`, whichever the store holds). A row
prepare.py read from the store's segments names its `segment` and the `label` its text came from, and maps to
exactly those; a segment that is no longer live (a re-cut, changed audio) is listed. Otherwise a whole clip
maps to its take's live `whole` segment, or to the take while it has no segments; a cut clip to the live segment
with its chunk index and cut times (asrbench's `cuts.tsv`) within 50 ms. Every kept segment's training text becomes
a label of pass `clean` derived from the take label it was cut from — `engine` when relabelled or when no stored
label matches — and every decision a decision row. A clip whose mapping is gone, or whose cut matches no store
segment, is listed, never guessed; cut clips need the takes' segments, so import after `segment`. An import is
idempotent and also runs on a schema-2 store.

**Readers.** The schema-1 reader (mega-asr-loop `0f3da50`) refuses a schema-2 row with its own `unknown field(s)
v`; nothing can change what it prints. Update the loop before reading a migrated store.
