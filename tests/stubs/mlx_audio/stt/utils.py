import os

from _log import log


class _Out:
    def __init__(self, text):
        self.text = text


class _Model:
    def __init__(self, model, kw):
        self.model = model
        log(rt="mlx-audio", call="load", model=model, **kw)

    def generate(self, wav, **kw):
        log(rt="mlx-audio", call="generate", wav=os.path.basename(wav), **kw)
        return _Out(f"mlx-audio {os.path.basename(wav)} max={kw.get('max_tokens')} hw={','.join(kw.get('hotwords', []))}")


def load_model(model, **kw):
    return _Model(model, kw)
