# megavoice: the five contracts

The loop runs without megavoice, and reads or calls it where it is installed. These five contracts are everything
it relies on. Each is held by a fixture test here, and mega-asr's README states the same five, so a change on
either side fails a test rather than a run.

| # | contract | the loop's side | the test that holds it |
|---|---|---|---|
| I1 | the store layout and log lines | `sources/megavoice.py` | `tests/test_sources.py`: `test_megavoice_every_field`, `test_megavoice_device_is_the_input_record_the_log_or_unknown`, `test_megavoice_compare_record_labels_and_log` on `tests/fixtures/store-megavoice/` |
| I2 | `megavoice replay` | `engines/megavoice.py` | `tests/test_engines.py`: `test_megavoice_one_replay_dir_per_process_and_ids_mapped_back`, `test_the_engine_stays_pinned`, `test_a_foreign_lock_refuses_the_replay_dir`, against `tests/fake-megavoice` |
| I3 | the settings a candidate may change, and the vocabulary files | `tune/`, `post.py` | `tests/test_tune.py`: `test_post_matches_megavoice_on_the_fixture_table` (outputs generated once with megavoice), `test_settings_candidate_goes_through_the_engine_and_never_touches_the_live_config` |
| I4 | the FunASR root and the resident protocol | `engines/funasr_cli.py`, `recipes/funasr-nano/prepare.py` | `tests/test_engines.py`: `test_funasr_cli_resident`, `test_funasr_cli_restarts_a_dead_process`; `tests/test_lora.py` (prepare) — against `tests/fake-engine` |
| I5 | a tuned LLM file goes in through `asr.funasr.llm` | `tune/lora_funasr_nano.py` | `tests/test_predict.py`: `test_verify_reproduces_the_gate_table` (a candidate LLM through funasr-cli); `tests/test_lora.py` |

## I1: the store

Under `store.data` (default `~/.local/share/megavoice/utterances`), one set of files per take, named by its start
`<YYYYMMDD-HHMMSS>`:

- `<ts>.wav`: 16 kHz mono PCM16;
- `<ts>.txt`: the delivered text, after corrections; `<ts>.raw.txt`: the engine's text before them;
- `<ts>.input.json`: the capture device (`source` local, ssh or remote; `name`, `uid`, `transport`, `host`, `pcm`,
  `channel`), written by every take since mega-asr `6ee558a`. An older take's device is the log's `from <device>`
  where the log names one, else unknown;
- `<ts>.compare.json` in compare mode: every engine's answer for the take.

Beside the store, `labels.jsonl` holds the compare panel's labels; a take's last row is its label. The serve log
(`~/Library/Logs/megavoice.log`) gives each take's target app, `session: recording <ts>[ from <device>]; target
locked: <app>`, and the engine in force, from the last `serve: asr <engine> …` before the take. A serve start
(`serve: pid …`) with no `serve: asr` line is a build from before megavoice logged its engine, when FunASR was its
only one.

## I2: replay

```
megavoice [--config F] [--set k=v]... replay [-data DIR] [-out DIR] WAV...
```

Replay streams each WAV through megavoice's own controller at real time, as a take: whole-window decoding up to
`take.whole_max`, chunks beyond, hotwords and corrections as the app applies them. It prints each text, writes
`-out/<name>.txt`, keeps its takes under `-data`, and logs `session: recording <ts>; target locked: replay <name>`,
which maps a replay take back to its WAV. `--set compare.on=true` writes compare records. The loop pins every call
with `--set asr.engine=<engine> --set compare.on=false`, gives each process its own `-data` dir, and never runs
`toggle`, `cancel`, `restart` or `quit`: replay does not talk to the running app. `megavoice config show` prints
the effective settings the loop hashes into each decode's config.

## I3: settings and vocabulary files

A candidate may set `asr.funasr.llm`, `asr.doubao.two_pass`, `asr.doubao.ddc`, `asr.doubao.hotwords` and
`take.whole_max` (with `--set`, never in the live config file). megavoice reads its vocabulary from
`$XDG_CONFIG_HOME/megavoice/`, which is how a candidate's copies reach a replay:

- `hotwords.txt`: one term per line, `#` comments, no commas; the first 50 are sent;
- `corrections.tsv`: `mishearing<TAB>intended` lines, `#` comments, the longest mishearing first; one without an
  upper-case letter matches in any case (one with, only as written), Latin ones at word edges; `zh:<mishearing>`
  fires only next to Chinese. Every other line is a rule, a header line included;
- `vocabulary.tsv`: `term<TAB>what it is`, the terms the loop scores and ranks.

`post.py` is the loop's port of the corrections matcher, for engines that apply no table themselves.

## I4: the FunASR root

A folder with `bin/llama-funasr-cli` and `models/funasr-encoder-f16.gguf`, `models/qwen3-0.6b-q8_0.gguf`,
`models/fsmn-vad.gguf`: megavoice's own. `llama-funasr-cli --serve` is resident: it prints `[ready]` on stderr
once the models are loaded, then answers each stdin line `wav<TAB>hotwords[<TAB>whole]` with one text line on
stdout, a `[stage]` line and `[done]` on stderr.

## I5: a tuned LLM

A LoRA candidate is one file, `qwen3-0.6b-q8_0.gguf`, that megavoice loads in place of the shipped one through
`asr.funasr.llm` (a funasr-cli engine: `llm`). The encoder stays the shipped one.
