# The record

Everything the loop learns about your recordings lives under the profile's data root (`[profile] data`, default
`~/.local/share/mega-asr-loop/default`, mode 700). Nothing there ever enters the repo. The data root holds one
versioned dataset — takes, segments, labels, decisions and `dataset.json` — whose layout, merge rules and migration
are docs/dataset.md. This page is the profile and the take row.

## The profile

One TOML file: `--config`, else `$MEGA_ASR_LOOP_CONFIG`, else `$XDG_CONFIG_HOME/mega-asr-loop/config.toml`.
`examples/config.toml` shows every key. Keys are strict: an unknown key, a value of the wrong type, or a cloud
engine without `cloud = true` is refused with the file, key and line.

- `mega-asr-loop config init` writes a starter profile if there is none and creates the data root with mode 700
  (or fixes the mode of an existing one).
- `mega-asr-loop config check` also probes: every path a source, engine, vocabulary or `[private]` entry names
  must exist, and the data root must be mode 700. A data root in a synced folder is a warning.
- `mega-asr-loop config show` prints the resolved profile as JSON.

## `takes.jsonl`

One JSON object per line. An `id` is `<kind>:<id>`, the prefix registered by the source kind: `mv:<ts>` (a
megavoice take), `sp:<uuid>` (a Spokenly clip) or `dir:<name>` (a file in a folder source). A row holds only these
fields, each written by the step named, and `v: 2`:

| field | content | written by |
|---|---|---|
| `id` | `mv:<ts>`, `sp:<uuid>`, `dir:<name>` | source |
| `source` | `kind`; `wav`, the 16 kHz mono PCM16 file the loop measures and decodes (a folder's non-WAV or non-16 kHz file is converted into `<data>/audio/dir/`); `day` (`YYYY-MM-DD`, or null when unknown); `recorded_at`, the take's start in ISO 8601 with offset (Spokenly: `created - dur_s`, since `created` is the clip's end); `files`, the original paths; plus what the source knows (Spokenly `usable`/`reason`, a megavoice `label_note`) | source |
| `audio` | `dur_s` from the WAV header, `sr`, `channels`, `bits`, `size`, `mtime_ns`, `sha256`; or `error` (the row stays) | source |
| `device` | megavoice's `.input.json` as written (`source` local/ssh/remote, `name`, `uid`, `transport`, `host`, `pcm`, `channel`) with `known: true`; for an older take, the serve log's `from <device>` as `{name, record: "serve log", known: true}`; or `{"known": false}`; on an unknown device, the profile's `hint` with `hint_source: "user recollection"` and its `basis`; always `class` (`close-talk`, `far-field`, `unknown`). § Device | source; inventory adds hint and class |
| `quality` | peak, RMS, `clip_n`, `clip_runs`, `speech_s`, `speech_dbfs`, `noise_dbfs`, `noise_method`, `snr_db`, `bw_edge_hz`, `hf_db`, `srmr`, `method` version | quality |
| `lang` | `zh`/`en`/`mixed`/`none`, `latin_ratio`, rule version | quality |
| `outputs[]` | `{engine, model, kind: recorded\|decoded, path: whole\|chunked, text_raw, text, config_sha, at, latency_ms, error, segments}`; `segments[]` is the text of each segment the engine decoded (`{n, start_s, end_s, category, origin, text_raw, text}`, plus `segment`, the store segment's id, and `latency_ms`, `error` from `funasr-cli`; `megavoice` reports replay's own chunks); recorded outputs are the source's own labels and delivered texts; `delivered: true` marks the text megavoice delivered | source, engines |
| `reference` | the view of the take's resolved label: `{text, uncertain[], tier, convention, batch, reviewed, agreement, label}`, `label` the label row's id; tiers `label` > `reviewed` > `edit` > `consensus` (never `engine`), and a rerun never replaces a stronger tier with a weaker one; `calibrate collect` adds the annotator's `source` and `notes` and `resolved` (docs/calibration.md). The labels themselves are labels.jsonl (docs/dataset.md) | source (`label`, `edit`), calibrate, `labels resolve` |
| `context` | megavoice only: `target`; with `transcripts`, the conversation `link` (status, kind exact/fuzzy, turn) and, when matched, `sent_text`, `edited`, `prev_turn` tail | source |
| `speaker` | `{class: single\|multi\|unsure, score, method}` | speakers |
| `split` | `{tag: dev\|heldout, rule}`, the rule `<unit>/<salt>/<fraction>` (unit `day`, or `day-engine` for megavoice); assigned once and never moved; `train`/`valid` are drawn by `export`, inside `dev` only | split |
| `selection` | `{tag: keep\|exclude, clause: a\|b\|c\|null, why, assessed, n_engines, min_d, rule}`, recomputed on every `select` | select |
| `flags[]` | `cancelled`, `empty`, `mic-test`, `after-snapshot`, `overlap`, … | any step |

### Device

A device is **known** only when the source recorded it: megavoice writes `<ts>.input.json` per take, and before
that wrote the device into its serve log (`session: recording <ts> from <device>`), which the loop reads when a
take has no `.input.json`. Spokenly and a plain folder record nothing, so their takes are unknown, and nothing is
inferred from the sound alone.

What you remember recording on can go in the profile as a **hint**, per `[[source]]`: a table
`[[source.device_hint]]` under it, with `hint` (the device), optionally `class`, a day range `from` / `to`
(inclusive, `YYYY-MM-DD`) and a `rule` over the take's measured quality: clauses `<field> <op> <number>` joined by
`and`, over `peak_dbfs`, `rms_dbfs`, `clip_n`, `clip_runs`, `speech_s`, `speech_frac`, `speech_dbfs`, `noise_dbfs`,
`snr_db`, `bw_edge_hz`, `hf_db`, `srmr`, with `<`, `<=`, `>`, `>=`. The first hint that holds for a take lands on
it; put the narrower ones first. A take without a day never meets a range, and one without a measurement never
meets a rule.

```toml
[[source]]
kind = "spokenly"
history = "~/Library/Application Support/Spokenly/History"

[[source.device_hint]]          # the clean, close clips: the headset
hint = "Gaming Headset"
class = "close-talk"
rule = "snr_db >= 30"

[[source.device_hint]]          # six weeks of winter: the kitchen tablet
hint = "Kitchen Tablet"
from = "2026-01-10"
to = "2026-02-20"
rule = "srmr < 2"
```

gives a matching take `device: {"known": false, "hint": "Gaming Headset", "hint_source": "user recollection",
"basis": "snr_db >= 30", "class": "close-talk"}`. A hint never sets `known` and never replaces a record: the
reports count known, hinted and unknown takes apart, and a hinted group is named `hint: <device>`.

Every device carries a **class**: `close-talk`, `far-field` or `unknown`. A known device takes it from `[devices]`,
keyed by its name as the inventory's Device table shows it (`name`, else `pcm`, else `host`); a hint takes its own
`class`, else `[devices]` by the hint's text; anything else is `unknown`.

```toml
[devices]
"Collar Mic" = "close-talk"
"hw:Ceiling" = "far-field"
"Kitchen Tablet" = "far-field"
```

`inventory` derives every take's hint and class after it measures quality, from the profile as it is now: an
edited hint or rule moves the takes on the next run, and a removed one leaves them unknown. `inventory.md` and
`quality.md` group by class, and `mega-asr-loop score --by class` gives the per-class error rates.

### Merge by id

Every step writes by merging rows into the store, so a rerun adds and updates and never drops; the rules for every
store are docs/dataset.md § Merge rules.
