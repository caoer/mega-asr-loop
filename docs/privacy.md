# Privacy

## Cloud

Audio stays on your machine unless your profile names a cloud engine and opts it in.

- **Opt in per engine.** A cloud engine — `megavoice` with `engine = "doubao"`, `volc-seedasr`, and
  `spokenly-app` (the app's model may be remote) — needs `cloud = true` under its `[engine.<name>]`. Without it the profile does not load
  (`config check` names the table), and a decode is refused before any call is made.
- **Nothing unnamed.** The loop sends audio only to engines the profile names. A megavoice decode pins its
  backend on every call (`--set asr.engine=…`), so the app's own setting can never route a take to a service the
  profile did not choose.
- **Hours before a batch.** Before a cloud batch the loop counts the hours it is about to send. If they exceed the
  engine's `ceiling_hours` (0 unless you set it), it stops and prints the figure; `--yes` sends that batch.
  Cached takes are not sent again. Inside a run, `verify` also needs the sealed prediction to carry a
  `cloud_hours` row that covers the run's total (docs/predict.md).
- **Every upload logged.** Each cloud batch writes two lines to `<data>/cloud.jsonl`: `sending`, with the takes
  and hours, before the first byte leaves, and `sent`, with how many decoded and failed, when it ends.
