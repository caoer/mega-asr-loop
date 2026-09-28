import os

from _log import log


def transcribe(wav, path_or_hf_repo=None, language=None, initial_prompt=None):
    log(rt="mlx-whisper", wav=os.path.basename(wav), model=path_or_hf_repo, language=language, prompt=initial_prompt)
    return {"text": f" mlx-whisper {os.path.basename(wav)} prompt={initial_prompt} "}
