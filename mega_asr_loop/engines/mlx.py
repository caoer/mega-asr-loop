"""The MLX engines (runtime.py): mlx-audio (mlx_audio.stt: Qwen3-ASR, GLM-ASR, FireRedASR2, SenseVoice, …; output
capped at max_tokens) and mlx-whisper. MODEL is a hub id or a local copy; `python` is the environment that has the
runtime."""
from .served import Served


class MlxAudio(Served):
    kind = "mlx-audio"
    model_path = False
    opt_keys = ("language", "max_tokens", "model_type", "itn")


class MlxWhisper(Served):
    kind = "mlx-whisper"
    model_path = False
    opt_keys = ("language",)
