import os

from _log import log


class _R:
    def __init__(self, text):
        self.text = text


class Qwen3ASRModel:
    @classmethod
    def from_pretrained(cls, model, **kw):
        log(rt="qwen-asr", call="load", model=model, **kw)
        return cls()

    def transcribe(self, audio, language=None, context=None):
        log(rt="qwen-asr", call="transcribe", wav=os.path.basename(audio), language=language, context=context)
        return [_R(f"<|en|>qwen {os.path.basename(audio)} ctx={context}")]
