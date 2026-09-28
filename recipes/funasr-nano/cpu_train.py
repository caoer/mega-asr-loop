#!/usr/bin/env python3
"""FunASR's trainer (funasr-train-ds) on a machine without CUDA — smoke tests only.

funasr/bin/train_ds.py hands the trainer the integer LOCAL_RANK as its device
after the model is built (cuda:<rank>). This wrapper runs the same trainer
with that one assignment redirected to the CPU; everything else is upstream.
finetune.sh calls it when torch sees no CUDA device.
"""
import torch
from funasr.train_utils import trainer_ds

if not torch.cuda.is_available():
    def _get(self):
        return self.__dict__["_device"]

    def _set(self, value):
        self.__dict__["_device"] = "cpu" if isinstance(value, int) else value

    trainer_ds.Trainer.device = property(_get, _set)

from funasr.bin.train_ds import main_hydra  # noqa: E402

if __name__ == "__main__":
    main_hydra()
