# Provenance verification — 2026-12-07

Independent verification performed on the canonical Argentinian Spanish adapter before
publication. Working files (receipts, protocol, logs) live in a private project; **no audio,
no private reference recordings, and no voice-conditioning codes are included in this
repository.**

## Artifact integrity

| File | SHA-256 | Bytes |
| --- | --- | --- |
| `adapter_model.safetensors` | `ffa3fdc4a2b14142392b66b94c987381bf963f5054ceec474dbeddcbe6ca0252` | 113,276,616 |
| `adapter_config.json` | `0e1725a9d96474b2e11e5698525b58f05d2f1a4b05d09321483745c446a52e7f` | 1,231 |
| `finetune_args.json` | `2868cf1bf7a0197690f7f85e772a944a81047918a1644c8767664f26936b01f4` | 1,792 |

* The adapter was downloaded on 2026-11-23 from the canonical quantized-lineage repository
  (revision `36b1606f76c5782c8f9b8887922054a1919392e5`, subfolder `variants/q5/source-adapter`).
  Local copies are byte-identical (SHA-256 match against the recorded provenance manifest).
* Published to `https://huggingface.co/groxaxo/MOSS-TTS-v1.5-Argentina` (public, Apache-2.0).
  Post-upload, the HF API LFS SHA-256 for `adapter_model.safetensors` was re-read and matches
  `ffa3fdc4…ca0252` ✓.
* Training record: `finetune_args.json` was completed in 2026-11-18 from the canonical run
  arguments; `adapter_config.json` records PEFT 0.21.0.

## Merge-provenance audit (quantized student model)

The published MLX quantized lineage
(`groxaxo/MOSS-TTS-v1.5-Argentina-MLX-Quantizations`, `variants/q5`) was audited against this
adapter merged into the original BF16 base (revision
`cdd3b911b1585e3f2dbc7775ef10f9926f58850a`):

* **108 / 108** adapted projections are closer to the merged model than to the unmodified base;
* median delta coefficient: **0.9989902377128601**;
* median merged-to-base MSE ratio: **0.9961537130893034**.

→ The quantized student model provably contains this LoRA adapter (merge scale 2 = alpha/r,
matching the quantization lineage's merge convention).

## Behavioral check (control vs. LoRA arms)

Fresh renders on a single RTX 3090 with identical reference audio, prompt text, and seed for
both arms: base arm (original BF16 MOSS v1.5) vs. LoRA arm (base + this adapter). Three
es-AR prompts per arm; output SHA-256s recorded in the private render receipt. The LoRA arm
renders es-AR phonology distinctly from the base arm.

## Smoke test

`smoke_receipt.json` (repo root after the smoke run) records the end-to-end launcher check:
dataset packing → code preparation → forward/backward → nonzero LoRA gradients → adapter save,
on the recorded configuration's harness with a small record subset.
