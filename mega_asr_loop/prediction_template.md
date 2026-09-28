# Prediction: run $run

Written before any number of this run is read, and sealed with gate.toml by `mega-asr-loop predict seal $run`. A run
without a sealed prediction does not start. After `verify`, result.md sets every predicted measurement beside what
was measured, and the run is complete only when every miss has a why in why.toml (docs/predict.md).

- Engine: `$engine` ($decode).
- Gate: $heldout held-out takes with a reference of tier $tier or above ($heldout_h h), as counted at `predict new`;
  $dev dev takes for `verify --dev`. `predict seal` snapshots the takes, their references and the vocabulary files.

Replace every placeholder below before sealing: `predict seal` refuses while one is left.

## What each change should do

One row per change the candidate makes: the measures it moves, the size against the base, the mechanism with its
counts, and its cost or risk.

| change | moves | expected vs base | mechanism (counts) | cost / risk |
|---|---|---|---|---|
| ‹the change› | ‹measures› | ‹size› | ‹mechanism› | ‹cost› |

## What should not move

- ‹measure›: ‹range›, because ‹reason›.

## Label convention

$convention

## Predicted measurements

The rows `verify` holds against what it measures. `measure` is a gate measure (`rate`, `rate@zh`, `terms`, `names`,
`content_deletions`, `latency_p90`, `rate@le10`, …) or a run cost (`cloud_hours`, `gpu_minutes`). `predicted` is
`lo..hi` for the candidate's value, or `delta lo..hi` for its change against the base; an end may stay open (`..55`).
Rates in percent, a rate's delta in points, latency in seconds. A cloud batch over the engine's ceiling needs a
`cloud_hours` row that covers it.

| key | measure | predicted |
|---|---|---|
| ‹key› | ‹measure› | ‹lo..hi› |
