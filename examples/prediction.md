# Prediction: run c1

A worked prediction for the fictional user of examples/config.toml: a corrections-table candidate, the cheapest fix
first. It is sealed with examples/gate.toml before the candidate is decoded once.

- Engine: `funasr` (model qwen3-0.6b-q8_0.gguf, local, whole window up to 60 s, hotwords and corrections applied).
- Gate: 180 held-out takes with a reference of tier reviewed or above (1.42 h); 420 dev takes for `verify --dev`.

## What each change should do

| change | moves | expected vs base | mechanism (counts) | cost / risk |
|---|---|---|---|---|
| **6 correction rules** from `errors classify` round e1 (`orbit lee → Orbitly` 14 spans, `nimble us → Nimbus` 9, `陈雅丽 → 陈亚力` 5, three with 2–3 each) | `terms`, `names`, `rate@mixed` | terms **+8 to +12 pt**; mixed **−0.3 to −0.6 pt** | On dev, the six rules cover 33 of the 51 known-and-missed term spans. The held-out rate of those mishearings is about the dev rate, and the rules match only at Latin word edges. | A rule that fires on an ordinary phrase: the dev A/B found no false fire in 420 takes. |

## What should not move

- `rate@zh`: within ±0.1 pt. Only one rule touches Chinese text, a name.
- `latency_p50`: unchanged. The table is applied after decoding, in microseconds.

## Label convention

No training labels (`gate.labels` is empty). The gate's references: `rubric-v1` (180).

## Predicted measurements

| key | measure | predicted |
|---|---|---|
| terms | terms | delta 8..12 |
| names | names | delta 9..14 |
| mixed | rate@mixed | delta -0.6..-0.3 |
| overall | rate | delta -0.4..0 |
| zh | rate@zh | delta -0.1..0.1 |
| deletions | content_deletions | delta -2..2 |
| aishell | rate@aishell1 | delta 0..0 |
| p50 | latency_p50 | ..1.2 |
| cloud | cloud_hours | 0..0 |
