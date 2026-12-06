#!/usr/bin/env bash
# Full reproduction recipe for the Argentinian Spanish MOSS-TTS v1.5 LoRA.
# Ground truth for the recorded run: finetune_args.json (byte-identical copy in repo root).
#
# Requirements:
#   - NVIDIA GPU, 24 GB VRAM minimum (recorded runs: RTX 3090, CUDA 12.8)
#   - Training env per OpenMOSS/MOSS-TTS pyproject [torch-runtime,finetune]:
#       torch==2.9.1+cu128, transformers==5.x, plus peft==0.21.0 (version used for the
#       published adapter per adapter_config.json)
#   - HF_TOKEN only if you re-host the datasets privately; all sources here are public.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/path/to/MOSS-TTS-v1.5}"          # OpenMOSS-Team/MOSS-TTS-v1.5
CODEC_PATH="${CODEC_PATH:-/path/to/MOSS-Audio-Tokenizer}"   # OpenMOSS-Team/MOSS-Audio-Tokenizer
UPSTREAM="${UPSTREAM:-$HERE/tools/MOSS-TTS}"
DATA="${DATA:-$HERE/data}"
RUNS="${RUNS:-$HERE/runs}"
PY="${PY:-python}"

# ---------------------------------------------------------------------------
# 0) Pinned upstream finetuning module (Apache-2.0, OpenMOSS Team)
#    Recorded training ran against commit 934d6826.
# ---------------------------------------------------------------------------
if [[ ! -d "$UPSTREAM/.git" ]]; then
  git clone https://github.com/OpenMOSS/MOSS-TTS.git "$UPSTREAM"
fi
git -C "$UPSTREAM" fetch --all --tags || true
git -C "$UPSTREAM" checkout 934d6826
# Install once, in your training env:
#   pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e "$UPSTREAM[torch-runtime,finetune]"
#   pip install peft==0.21.0

# ---------------------------------------------------------------------------
# 1) Dataset
#    Original recordings: ylacombe/google-argentinian-spanish (CC BY 4.0).
#    Normalized derivative used by this recipe: groxaxo/google-latam-spanish-uniform-vad
#    (CC BY-SA 4.0) — uniform VAD, 0.5 s edges, 48 kHz.
#    Recorded lineage sizes: female 3,542 train recordings; male continuation trained on
#    1,678 prepared samples (finetune_args.json).
# ---------------------------------------------------------------------------
mkdir -p "$DATA"
"$PY" "$HERE/reproduce/prepare_argentina_dataset.py" --config argentina-female --split train --out-dir "$DATA/female"
"$PY" "$HERE/reproduce/prepare_argentina_dataset.py" --config argentina-male   --split train --out-dir "$DATA/male"

# ---------------------------------------------------------------------------
# 2) Pre-extract audio codes with the pinned upstream prepare_data.py
#    (same invocation pattern as the recorded pipeline; batch size 2, n_vq 32)
# ---------------------------------------------------------------------------
for split in female male; do
  "$PY" "$UPSTREAM/moss_tts_delay/finetuning/prepare_data.py" \
    --model-path "$MODEL_PATH" --codec-path "$CODEC_PATH" --device cuda:0 \
    --input-jsonl "$DATA/$split/raw.jsonl" --output-jsonl "$DATA/$split/codes.jsonl" \
    --batch-size 2 --n-vq 32
done

# ---------------------------------------------------------------------------
# 3) Phase 1 — female split, epoch 1.
#    NOTE: the phase-1 launcher arguments were NOT preserved (original working
#    directory lost). Phase 1 below trains the female split for 1 epoch with the
#    same LoRA configuration and harness family. finetune_args.json records the
#    phase-2 (final) run exactly; phase 2 resumes from the phase-1 adapter.
# ---------------------------------------------------------------------------
"$PY" "$HERE/train_argentina_lora.py" \
  --moss-tts-repo "$UPSTREAM" \
  --model-path "$MODEL_PATH" --codec-path "$CODEC_PATH" \
  --train-jsonl "$DATA/female/codes.jsonl" \
  --output-dir "$RUNS/female" \
  --num-epochs 1

# ---------------------------------------------------------------------------
# 4) Phase 2 — male split, resuming from the phase-1 adapter.
#    Exact recorded configuration (finetune_args.json): lr 2e-6, cosine, warmup
#    ratio 0.03, wd 0.01, betas (0.9, 0.95), eps 1e-8, clip 0.5, accum 8,
#    3 epochs, bf16, seed 42, channelwise loss "1,32" (uniform across 33 heads),
#    LoRA r=16 alpha=32 dropout=0.05 on gate_proj/up_proj/down_proj.
# ---------------------------------------------------------------------------
"$PY" "$HERE/train_argentina_lora.py" \
  --moss-tts-repo "$UPSTREAM" \
  --model-path "$MODEL_PATH" --codec-path "$CODEC_PATH" \
  --train-jsonl "$DATA/male/codes.jsonl" \
  --output-dir "$RUNS/combined-female-epoch1-then-male" \
  --learning-rate 2e-6 --weight-decay 0.01 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 \
  --max-grad-norm 0.5 --gradient-accumulation-steps 8 --num-epochs 3 \
  --warmup-ratio 0.03 --lr-scheduler-type cosine \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --channelwise-loss-weight "1,32" --seed 42 \
  --resume-lora-path "$RUNS/female/adapter"

# Published adapter: $RUNS/combined-female-epoch1-then-male/adapter/adapter_model.safetensors
# Canonical published adapter sha256:
#   ffa3fdc4a2b14142392b66b94c987381bf963f5054ceec474dbeddcbe6ca0252
# A faithful re-run on byte-identical prepared data reproduces this hash; dataset
# drift (re-streamed upstream shards) will legitimately change it.
