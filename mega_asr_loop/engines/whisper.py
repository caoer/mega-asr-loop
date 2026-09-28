"""The whisper-cpp engine: whisper.cpp's whisper-server with a ggml model, hotwords as the prompt (runtime.py)."""
from .served import Served, need_bin


class WhisperCpp(Served):
    kind = "whisper-cpp"
    opt_keys = ("bin", "language", "flags")

    def check(self):
        need_bin(self, "bin", "whisper-server")
