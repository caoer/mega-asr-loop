"""The qwen-asr engine: the official qwen_asr package on PyTorch (`device`, `dtype`), hotwords as its context,
output capped at max_tokens (runtime.py)."""
from .served import Served


class QwenASR(Served):
    kind = "qwen-asr"
    model_path = False
    opt_keys = ("language", "device", "dtype", "max_tokens")
