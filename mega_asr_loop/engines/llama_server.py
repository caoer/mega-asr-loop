"""The llama-server engine: llama.cpp's llama-server with an audio mmproj (Qwen3-ASR GGUF), one chat request per
take, hotwords as the system message, output capped at max_tokens (runtime.py)."""
import os

from .base import BASE, Unavailable, file_id
from .served import Served, need_bin


class LlamaServer(Served):
    kind = "llama-server"
    opt_keys = ("bin", "mmproj", "flags", "max_tokens")

    def check(self):
        need_bin(self, "bin", "llama-server")
        if not os.path.isfile(self.ecfg["mmproj"]):
            raise Unavailable(f"engine {self.name}: no mmproj at {self.ecfg['mmproj']}")

    def config(self, variant=BASE):
        c = super().config(variant)
        c["mmproj"] = file_id(self.ecfg["mmproj"])
        return c
