# MOSS-TTS v1.5 — Argentinian Spanish LoRA finetuning

Finetuning code and training record for the **Argentinian Spanish (es-AR) LoRA adapter** of
[MOSS-TTS v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5) (OpenMOSS Team), published
as a model repo: **[groxaxo/MOSS-TTS-v1.5-Argentina](https://huggingface.co/groxaxo/MOSS-TTS-v1.5-Argentina)**.

The published artifact is a 113 MB PEFT/LoRA adapter (rank 16, α 32, dropout 0.05, targets
`gate_proj`/`up_proj`/`down_proj`). Base weights are **not** redistributed here — fetch them
from OpenMOSS under their own license.

## Credits

* **OpenMOSS Team** — base model [`OpenMOSS-Team/MOSS-TTS-v1.5`](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5),
  [`OpenMOSS-Team/MOSS-Audio-Tokenizer`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer),
  and the finetuning framework ([`OpenMOSS/MOSS-TTS`](https://github.com/OpenMOSS/MOSS-TTS),
  pinned commit `934d6826`, Apache-2.0). All training code in `reproduce/` runs against their
  pinned `moss_tts_delay.finetuning` module.
* **ylacombe** — original Argentinian Spanish recordings/transcripts
  ([`ylacombe/google-argentinian-spanish`](https://huggingface.co/datasets/ylacombe/google-argentinian-spanish), CC BY 4.0).
* **groxaxo** — normalized derivative datasets
  ([`groxaxo/google-latam-spanish-uniform-vad`](https://huggingface.co/datasets/groxaxo/google-latam-spanish-uniform-vad),
  CC BY-SA 4.0), the es-AR LoRA adapter, this finetune record, and the model card.

See `NOTICE` and `LICENSE` (Apache-2.0).

## What is in this repository

```
train_argentina_lora.py            reconstructed launcher (defaults = recorded finetune_args.json)
finetune_args.json                 canonical recorded training args (ground truth, byte-identical)
adapter_config.json                canonical PEFT config of the published adapter (byte-identical)
reproduce/
  prepare_argentina_dataset.py     ylacombe-lineage dataset -> prepare_data.py-ready JSONL
  run_full_recipe.sh               full two-phase reproduction recipe (pinned upstream included)
verification/
  VERIFICATION.md                  artifact integrity + merge-provenance audit summary
smoke_receipt.json                 end-to-end launcher smoke-test receipt (after smoke run)
```

## Honest provenance note

The original finetune ran in a working directory that was **not preserved** (host disk cleanup).
What survived, byte-identical: the run arguments (`finetune_args.json`), the adapter
(`adapter_config.json` + weights on the model repo), and the sibling harness pattern
(`run_moss.py`). `train_argentina_lora.py` is a **reconstruction**: its defaults match the
recorded arguments exactly and it drives the same pinned upstream module, but it is not a
byte-copy of the lost launcher. Where the original harness behavior is unknown (phase-1
arguments, checkpoint naming), this repository uses standard Hugging Face Trainer behavior and
says so inline. The recorded configuration is ground truth; the recipe below reproduces it.

## Recorded configuration (phase 2, final run — from `finetune_args.json`)

| Parameter | Value |
| --- | --- |
| Base | `OpenMOSS-Team/MOSS-TTS-v1.5` @ `cdd3b911b1585e3f2dbc7775ef10f9926f58850a` |
| Curriculum | phase 1: female split → epoch-1 checkpoint; phase 2: male split, resumed from phase-1 adapter |
| Epochs | 3 |
| LoRA | r=16, α=32, dropout 0.05, targets `gate_proj,up_proj,down_proj`, bias `none` |
| Optimizer | AdamW(β₁ 0.9, β₂ 0.95, ε 1e-8), weight decay 0.01 |
| LR schedule | 2e-6 peak, cosine, warmup ratio 0.03 |
| Batch | 1 per device × 8 gradient-accumulation steps, grad clip 0.5 |
| Precision | BF16, attention `sdpa` (recorded as `auto` in `finetune_args.json`; resolved via the sibling harness), gradient checkpointing on |
| Loss | channelwise `"1,32"` → uniform `[1.0] × 33` across text head + 32 audio heads |
| Seed | 42 |
| Data | es-AR recordings (ylacombe lineage); male continuation trained on 1,678 prepared samples |
| Hardware | NVIDIA RTX 3090 (24 GB), CUDA 12.8, torch 2.9.1+cu128, PEFT 0.21.0 |

## Reproduce

```bash
# 1) training env (see run_full_recipe.sh header for exact pins)
# 2) one command does: pinned upstream checkout -> dataset prep -> code extraction
#    -> phase 1 (female) -> phase 2 (male, resumed) with the recorded args:
MODEL_PATH=/path/to/MOSS-TTS-v1.5 \
CODEC_PATH=/path/to/MOSS-Audio-Tokenizer \
bash reproduce/run_full_recipe.sh
```

Smoke-test the launcher without downloading anything big:

```bash
python train_argentina_lora.py --moss-tts-repo tools/MOSS-TTS \
  --model-path "$MODEL_PATH" --codec-path "$CODEC_PATH" \
  --train-jsonl <(head -n 8 data/male/codes.jsonl) --output-dir /tmp/smoke --smoke
```

## Verification

See `verification/VERIFICATION.md`. Highlights: the published adapter's SHA-256
(`ffa3fdc4…ca0252`) was re-verified against the HF repo after upload; a merge-provenance audit
showed 108/108 adapted projections of the published quantized lineage are closer to the
merged (base + this adapter) model than to the unmodified base (median delta coefficient
0.99899).

## License

Apache-2.0 (see `LICENSE`). Dataset terms follow the upstream datasets:
`ylacombe/google-argentinian-spanish` CC BY 4.0; `groxaxo/google-latam-spanish-uniform-vad`
CC BY-SA 4.0. This repo contains **no audio data** — only code, configuration, and records.
