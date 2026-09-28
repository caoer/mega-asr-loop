"""The sherpa engine: a sherpa-onnx OfflineRecognizer over an unpacked model dir; `model_kind` says which
(sense_voice, paraformer, fire_red_asr, dolphin_ctc, whisper, funasr_nano, qwen3_asr, transducer). It takes no
hotwords. The LLM-decoder kinds (funasr_nano, qwen3_asr, whisper) get the token cap (runtime.py)."""
from .base import Unavailable
from .served import Served

KINDS = ("sense_voice", "paraformer", "fire_red_asr", "dolphin_ctc", "whisper", "funasr_nano", "qwen3_asr",
         "transducer")


class Sherpa(Served):
    kind = "sherpa"
    hotwords = False
    opt_keys = ("model_kind", "language", "threads", "provider", "itn", "punct", "max_tokens")

    def check(self):
        if self.ecfg["model_kind"] not in KINDS:
            raise Unavailable(f"engine {self.name}: model_kind must be one of {', '.join(KINDS)}: "
                              f"{self.ecfg['model_kind']!r}")
