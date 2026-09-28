"""tune settings: one config delta as a candidate (`take.whole_max`, `asr.doubao.two_pass`, `asr.doubao.ddc`, …).

The delta is what the engine itself would be told: megavoice gets each key as `--set` on its replay (it refuses
`asr.engine` and `compare.on`, which the engine pins), funasr-cli takes only `llm`. The engine checks the delta before
anything is written, and the A/B on dev runs through it.
"""
from .. import predict as P
from ..engines.base import EngineError, Variant
from . import TuneError, ab, candidate_dir, save_candidate


def build(cfg, run, name, sets, force=False, yes=False, workers=None):
    if not sets:
        raise TuneError("a settings candidate needs at least one --set KEY=VALUE")
    eng = P.engine_for(cfg, run.gate()["gate"]["engine"])
    try:
        eng.config(Variant(name, dict(sets), run.base_variant().files))
    except EngineError as e:
        raise TuneError(str(e)) from None
    d = candidate_dir(cfg, name, force)
    save_candidate(d, run, "tune settings", set_=dict(sets))
    return {"candidate": str(d), "set": dict(sets), "ab": ab(cfg, run, name, yes, workers)}
