import os

from _log import log


class _Result:
    text = ""


class _Stream:
    def __init__(self):
        self.result = _Result()
        self.n = 0

    def accept_waveform(self, sr, samples):
        self.n = len(samples)


class OfflineRecognizer:
    def __init__(self, how, kw):
        self.how, self.kw = how, kw

    def __getattr__(self, name):
        raise AttributeError(name)

    def create_stream(self):
        return _Stream()

    def decode_stream(self, s):
        s.result.text = f"sherpa {self.how} samples={s.n}"
        log(rt="sherpa", call="decode", how=self.how, samples=s.n)


def _factory(how):
    def make(cls=None, **kw):
        log(rt="sherpa", call="load", how=how, **{k: (os.path.basename(v) if isinstance(v, str) else v)
                                                 for k, v in kw.items()})
        return OfflineRecognizer(how, kw)
    return staticmethod(make)


for _h in ("sense_voice", "paraformer", "fire_red_asr", "dolphin_ctc", "whisper", "funasr_nano", "qwen3_asr",
           "transducer"):
    setattr(OfflineRecognizer, "from_" + _h, _factory(_h))
