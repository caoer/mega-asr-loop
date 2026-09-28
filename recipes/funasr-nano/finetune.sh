#!/usr/bin/env bash
# LoRA fine-tune of Fun-ASR-Nano with FunASR's own trainer (funasr-train-ds),
# upstream semantics (FunASR examples/industrial_data_pretraining/fun_asr_nano/
# lora_finetune.sh): LoRA r=16, alpha=32 on the Qwen3 q_proj/v_proj; encoder,
# adaptor and LLM base frozen; AdamW lr 1e-4.
#
#   recipes/funasr-nano/finetune.sh DATA RUN [++key=value ...]
#
# DATA  clean.py's folder: train.jsonl, valid.jsonl, seg/ (paths relative to DATA)
# RUN   receives log.txt, config.yaml and the checkpoints: model.pt.ep<N>[.<step>],
#       model.pt.best (lowest validation loss; validation runs every 1,000 steps
#       and at each epoch end), model.pt.avg<K> (the K best, averaged). Export
#       model.pt.best. Training stops after 2 epochs without a lower epoch-end
#       validation loss.
#
# Differences from upstream's script: the dataset's MultiContextPrompt is off
# (clean.py writes the exact prompt megavoice's runtime sends into each row,
# while that class would prepend a header the runtime never sends), and the
# schedule fits a ~50 h set, with early stopping on validation loss. DATA can be
# replay.py mix's OUT (your rows plus public replay). Stage 2 (also train the
# audio adaptor, if term errors persist): ++lora_only=false
# ++audio_adaptor_conf.freeze=false.
# Without CUDA the trainer runs on the CPU through cpu_train.py, the LLM in fp32
# (bf16 without AVX-512 BF16 is far slower): smoke tests only.
set -euo pipefail
T=${MEGA_ASR_TRAIN:-${XDG_DATA_HOME:-$HOME/.local/share}/mega-asr-loop/train}
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 2 ] || { sed -n '2,24p' "$0"; exit 2; }
DATA=$(cd "$1" && pwd)
mkdir -p "$2"
RUN=$(cd "$2" && pwd)
shift 2
PY=$T/venv/bin/python
if "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  LAUNCH=("$T/venv/bin/torchrun" --nnodes 1 --nproc_per_node 1 --master_port "${MASTER_PORT:-26669}" "$T/venv/bin/funasr-train-ds")
else
  echo "finetune: no CUDA, training on the CPU (smoke tests only)" >&2
  LAUNCH=("$PY" "$HERE/cpu_train.py" ++device=cpu ++llm_conf.llm_dtype=fp32)
fi
cd "$DATA"
"${LAUNCH[@]}" \
  ++model="$T/Fun-ASR-Nano-2512" \
  ++trust_remote_code=true \
  ++train_data_set_list="$DATA/train.jsonl" \
  ++valid_data_set_list="$DATA/valid.jsonl" \
  ++dataset_conf.prompt_classes=null \
  ++dataset_conf.data_split_num=1 \
  ++dataset_conf.batch_sampler=BatchSampler \
  ++dataset_conf.batch_type=token \
  ++dataset_conf.batch_size=6000 \
  ++dataset_conf.sort_size=1024 \
  ++dataset_conf.num_workers=4 \
  ++train_conf.max_epoch=10 \
  ++train_conf.log_interval=10 \
  ++train_conf.resume=true \
  ++train_conf.validate_interval=1000 \
  ++train_conf.save_checkpoint_interval=1000 \
  ++train_conf.effective_save_name_excludes=None \
  ++train_conf.keep_nbest_models=10 \
  ++train_conf.avg_nbest_model=5 \
  ++train_conf.avg_keep_nbest_models_type=loss \
  ++train_conf.early_stopping_patience=2 \
  ++train_conf.use_deepspeed=false \
  ++optim_conf.lr=0.0001 \
  ++llm_conf.use_lora=true \
  ++lora_only=true \
  ++llm_conf.freeze=true \
  ++audio_encoder_conf.freeze=true \
  ++audio_adaptor_conf.freeze=true \
  ++output_dir="$RUN" \
  "$@" 2>&1 | tee -a "$RUN/log.txt"
