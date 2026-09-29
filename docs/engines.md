# Engines

An engine is one `[engine.<name>]` table of the profile: a decoder the loop can run over your takes. Each has a
`kind`, which picks its plugin.

| kind | cloud | what it runs |
|---|---|---|
| `recorded` | no | nothing: the outputs a source already holds (Spokenly's labels, megavoice's delivered and compare texts), read as hypotheses. `engine` and `model` pick which ones ("" for any); the delivered text comes first |
| `megavoice` | as `engine` says (`funasr` local, `doubao` cloud) | `megavoice replay`, the app's own decode path: whole-take decoding up to `take.whole_max`, chunks beyond, hotwords and corrections as the app applies them |
| `funasr-cli` | no | `llama-funasr-cli --serve` from a FunASR root (`root`, optional `llm`), resident, with `gpu`, `enc_gpu`, `vad_gpu`, `threads`, `llm_threads` as megavoice's resident process takes them; a take is decoded as megavoice decodes it, segment by segment of the store's `segment` step (docs/dataset.md; cut there first when it has none): a `whole` segment as one window without VAD, each chunk of a longer take with the CLI's VAD on, the texts joined as megavoice joins them. The model's own text: no corrections table. A variant may set only `llm` (a tuned GGUF: `--set llm=<path>`) |
| `whisper-cpp` | no | whisper.cpp's `whisper-server` (`bin`) with a ggml `model`; hotwords as the prompt; `language`, extra `flags` |
| `llama-server` | no | llama.cpp's `llama-server` (`bin`) with a Qwen3-ASR GGUF `model` and its audio `mmproj`; hotwords as the system message |
| `mlx-audio` | no | `mlx_audio.stt` on MLX (Qwen3-ASR, GLM-ASR, FireRedASR2, SenseVoice, …): `model` is a hub id or a local copy; `language`, `model_type`, `itn` |
| `mlx-whisper` | no | `mlx_whisper.transcribe`; hotwords as the initial prompt |
| `qwen-asr` | no | the official `qwen_asr` package on PyTorch (`device`, `dtype`); hotwords as its context |
| `sherpa` | no | a sherpa-onnx OfflineRecognizer over an unpacked model dir; `model_kind` sense_voice, paraformer, fire_red_asr, dolphin_ctc, whisper, funasr_nano, qwen3_asr or transducer; `punct` an optional punctuation model; no hotwords |
| `volc-seedasr` | **yes** | Volcengine Seed-ASR over its websocket, one final result per take; `key_file` holds the API key (megavoice's Doubao key file as it is); `url` defaults to the Agent Plan endpoint that key belongs to; `ddc` as megavoice sets it; hotwords as `corpus.context` |
| `spokenly-app` | **yes** | the Spokenly app's file transcription through its bundled `cli`; `model` is the app's model id, set in its prefs for the batch and restored after (`""`: whatever the app is set to); a model the app will not run on files stops the batch with `model_rewritten` |

`mega-asr-loop engines list` shows each engine, whether it is local or cloud, and its model, or why it is unavailable.

## Running one

```bash
mega-asr-loop engines run funasr                         # every take in the store
mega-asr-loop engines run funasr --source megavoice --workers 8
mega-asr-loop engines run doubao --ids heldout.txt --yes # a cloud batch over its ceiling
mega-asr-loop engines run funasr --variant hot2 --hotwords candidates/hot2/hotwords.txt
```

Each decoded text is merged into the take's `outputs` in `takes.jsonl` (`kind: decoded`, with `engine`, `model`,
`path` whole or chunked, `config_sha`, `variant`, `text`, `text_raw`, `latency_ms`, `error`).

## Variants

A variant is a named config delta: `base`, or a candidate with settings (`--set section.key=value`) and vocabulary
files (`--hotwords`, `--corrections`) in place of the profile's `[vocabulary]`. A candidate never touches the app's
live config: megavoice reads its vocabulary files from `$XDG_CONFIG_HOME/megavoice/`, so each decode runs with
`XDG_CONFIG_HOME` pointed at a copy of the variant's files under `<data>/vocab/<content sha>/`.

## Cache and resume

Hypotheses go to `<data>/hyps/<engine>/<variant>/<config_sha>.jsonl`, one line per take as it finishes:
`{id, audio_sha, output}`. `config_sha` covers everything that decides the text — the engine's table, the app's
effective `asr`, `take` and `post` settings (from `megavoice config show`), the binary and model files, the
vocabulary files' contents and the variant's settings — and `<config_sha>.config.json` beside it says what it
covered. So:

- a rerun decodes only the takes that are missing, that failed, or whose audio changed;
- a changed hotword, correction, setting or model is a new file, decoded from scratch;
- a batch cut short keeps every take it finished.

## megavoice

- Every call pins the engine: `--set asr.engine=<engine> --set compare.on=false`. A variant cannot set either key,
  so a replay never sends audio to a backend the profile did not name.
- `parallel` processes (or `--workers`) each get their own `-data` dir under `<config_sha>.work/p<k>/`, locked
  while they run; a dir a live process holds is refused (`replay dir in use`), because two processes sharing one
  corrupt it. Replay streams each take at real time, so a batch takes about its audio length divided by the
  processes.
- The WAVs go in as links named `t000000.wav`, …; the text comes back from `-out/<name>.txt` and the stdout row,
  and the raw text from the replay's own take, found through its log line
  `session: recording <ts>; target locked: replay <name>`. The replay's copies of the audio are deleted once read.
- The loop never runs `megavoice toggle`, `cancel`, `restart` or `quit`; replay does not talk to the running app.

## The local runtimes

`whisper-cpp`, `llama-server`, `mlx-audio`, `mlx-whisper`, `qwen-asr` and `sherpa` run under
`mega_asr_loop/engines/runtime.py`, a standalone port of mega-asr's `scripts/asrbench/run.py` backends that speaks
the same resident protocol as `llama-funasr-cli --serve`. `python` names the interpreter of the environment that has
the runtime (MLX, PyTorch and sherpa-onnx each want their own); it defaults to the loop's own. `parallel` processes
each load the model once. Every take is decoded whole.

- **The VAD gate** (`vad_gate`, on by default). An LLM decoder invents text on near-silent audio, so a take whose
  measured speech (the take's `quality.speech_s`, WebRTC VAD; measured on the spot when the store has none) is
  below `min_speech_s` (0.3 s) is not sent. Its output is empty, with `gate` saying why.
- **The token cap** (`max_tokens`, 512): `llama-server`, `mlx-audio`, `qwen-asr` and sherpa's LLM kinds stop
  there, because a low-bit decoder can loop on silence until its context fills.

## Plugin protocol

`engines/base.py`: `describe(variant) → {name, kind, model, cloud, hotwords, whole_window, applies_corrections}`,
`config(variant) → dict` (what `config_sha` hashes), and `decode(rows, variant, work, emit, workers)`, which calls
`emit(id, output)` as each take finishes and emits an `error` output for a take it could not decode, with the same
`path` a success would have, so the retry replaces it.
