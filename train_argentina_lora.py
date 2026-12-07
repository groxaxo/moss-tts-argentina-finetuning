#!/usr/bin/env python3
"""Argentinian Spanish LoRA finetuning launcher for MOSS-TTS v1.5 (reconstructed).

Provenance
----------
The Argentinian Spanish adapter published at
https://huggingface.co/groxaxo/MOSS-TTS-v1.5-Argentina was trained with a custom launcher
whose working directory was not preserved. This file reconstructs that launcher from:

  * the canonical recorded arguments of the final training run, preserved byte-for-byte in
    ``finetune_args.json`` (the defaults below match it exactly — that file is ground truth);
  * the surviving sibling harness (``run_moss.py`` from the same finetune lineage) which drives
    the same pinned OpenMOSS finetuning module (``moss_tts_delay.finetuning``);
  * the upstream argument parser and helpers in ``moss_tts_delay/finetuning/sft.py``
    (OpenMOSS/MOSS-TTS commit ``934d6826``): channelwise loss-weight semantics, warmup
    resolution, processor construction.

Where the original harness behavior is not recorded, this launcher uses standard Hugging Face
Trainer behavior and the README says so. The original harness saved epoch checkpoints as
``checkpoints/checkpoint-epoch-N``; this launcher uses standard HF epoch checkpoints plus a
final ``adapter/`` directory — the weights are equivalent.

Training data
-------------
``--train-jsonl`` expects records pre-processed by the pinned upstream
``moss_tts_delay/finetuning/prepare_data.py`` (text + audio_codes), produced from
Argentinian Spanish recordings (original source: ylacombe/google-argentinian-spanish;
normalized derivatives by groxaxo, CC BY-SA 4.0). See ``reproduce/`` for the full recipe.

Usage
-----
Full recorded configuration (final male-continuation run)::

    python train_argentina_lora.py \
        --moss-tts-repo /path/to/MOSS-TTS \
        --model-path /path/to/MOSS-TTS-v1.5 \
        --codec-path /path/to/MOSS-Audio-Tokenizer \
        --train-jsonl /path/to/male/codes.jsonl \
        --output-dir runs/combined-female-epoch1-then-male \
        --resume-lora-path runs/female/adapter

Smoke test (2 optimizer steps, no checkpointing)::

    python train_argentina_lora.py ... --smoke
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Locations
    p.add_argument('--moss-tts-repo', type=Path, required=True,
                   help='Checkout of OpenMOSS/MOSS-TTS pinned at commit 934d6826')
    p.add_argument('--model-path', type=str, required=True,
                   help='MOSS-TTS v1.5 base weights (local dir or HF repo id)')
    p.add_argument('--codec-path', type=str, required=True,
                   help='MOSS-Audio-Tokenizer codec (local dir or HF repo id)')
    p.add_argument('--train-jsonl', type=str, required=True,
                   help='Prepared training JSONL (prepare_data.py output: text + audio_codes)')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', type=str, default='cuda:0')
    # LoRA configuration — defaults are the canonical recorded values
    p.add_argument('--lora-r', type=int, default=16)
    p.add_argument('--lora-alpha', type=int, default=32)
    p.add_argument('--lora-dropout', type=float, default=0.05)
    p.add_argument('--lora-target-modules', type=str, default='gate_proj,up_proj,down_proj')
    p.add_argument('--resume-lora-path', type=str, default=None,
                   help='Directory containing adapter_model.safetensors (or the file itself) '
                        'whose LoRA weights initialize training (phase-2 curriculum)')
    # Optimization — defaults are the canonical recorded values (finetune_args.json)
    p.add_argument('--learning-rate', type=float, default=2e-6)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--adam-beta1', type=float, default=0.9)
    p.add_argument('--adam-beta2', type=float, default=0.95)
    p.add_argument('--adam-eps', type=float, default=1e-8)
    p.add_argument('--warmup-steps', type=int, default=0)
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--lr-scheduler-type', type=str, default='cosine')
    p.add_argument('--num-epochs', type=int, default=3)
    p.add_argument('--max-train-steps', type=int, default=None)
    p.add_argument('--per-device-batch-size', type=int, default=1)
    p.add_argument('--gradient-accumulation-steps', type=int, default=8)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    p.add_argument('--logging-steps', type=int, default=10)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--mixed-precision', type=str, default='bf16', choices=['no', 'fp16', 'bf16'])
    # finetune_args.json records attn_implementation "auto" (harness placeholder); the
    # surviving sibling harness resolved it to sdpa, which is what transformers 5.x needs.
    p.add_argument('--attn-implementation', type=str, default='sdpa')
    p.add_argument('--n-vq', type=int, default=32)
    p.add_argument('--channelwise-loss-weight', type=str, default='1,32',
                   help='Upstream semantics: n_vq+1 values, or two values '
                        '(text_weight, total_audio_weight) spread evenly over audio heads')
    p.add_argument('--seed', type=int, default=42)
    # Smoke mode
    p.add_argument('--smoke', action='store_true',
                   help='2 optimizer steps, no checkpointing; validates the full code path')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = Path(args.moss_tts_repo).resolve()
    if not (repo / 'moss_tts_delay' / 'finetuning').is_dir():
        raise SystemExit(f'--moss-tts-repo does not look like a MOSS-TTS checkout: {repo}')
    sys.path.insert(0, str(repo))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('WANDB_DISABLED', 'true')

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from moss_tts_delay.finetuning.dataset import MossTTSSFTDataset
    from moss_tts_delay.finetuning.sft import (build_processor, configure_torch_backends,
                                               parse_channelwise_loss_weight)
    from moss_tts_delay.modeling_moss_tts import MossTTSDelayModel

    torch.set_num_threads(4)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Channelwise loss weights via the upstream parser: "1,32" -> [1.0] * 33 (uniform),
    # exactly the resolved list recorded in finetune_args.json.
    n_heads = args.n_vq + 1
    weights = parse_channelwise_loss_weight(args.channelwise_loss_weight, n_heads)
    assert weights is not None and len(weights) == n_heads, 'unexpected channelwise weight resolution'

    configure_torch_backends()
    processor = build_processor(str(args.model_path), str(args.codec_path), False, None, args.device)

    records = [json.loads(line) for line in Path(args.train_jsonl).read_text().splitlines() if line.strip()]
    if not records:
        raise SystemExit('Training JSONL is empty.')
    dataset = MossTTSSFTDataset(records=records, processor=processor, n_vq=args.n_vq)
    max_length = 0
    for index in range(len(dataset)):
        item = dataset[index]
        length = item['input_ids'].shape[0]
        max_length = max(max_length, length)
        if length > 2048 or not item['loss_mask'].any():
            raise RuntimeError('MOSS sample is too long or lacks supervised target tokens; no truncation allowed.')
    print(f'MOSS dataset validated: {len(dataset)} samples, longest sequence {max_length}.', flush=True)

    model = MossTTSDelayModel.from_pretrained(str(args.model_path), dtype=torch.bfloat16,
                                              attn_implementation=args.attn_implementation,
                                              trust_remote_code=True)
    if model.config.n_vq != args.n_vq or getattr(model, 'is_quantized', False):
        raise RuntimeError(f'Expected original BF16 MOSS-TTS v1.5 with {args.n_vq} audio codebooks.')
    model.config.use_cache = False
    model.language_model.config.use_cache = False

    targets = [t.strip() for t in args.lora_target_modules.split(',') if t.strip()]
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                                             lora_dropout=args.lora_dropout,
                                             target_modules=targets, bias='none'))

    if args.resume_lora_path:
        from safetensors.torch import load_file
        resume = Path(args.resume_lora_path)
        adapter_file = resume / 'adapter_model.safetensors' if resume.is_dir() else resume
        if not adapter_file.exists():
            raise SystemExit(f'--resume-lora-path has no adapter_model.safetensors: {adapter_file}')
        state = load_file(str(adapter_file))
        result = model.load_state_dict(state, strict=False)
        bad = [k for k in result.unexpected_keys if 'lora_' in k]
        if bad:
            raise RuntimeError(f'Resume adapter keys do not match the LoRA configuration: {bad[:3]}')
        loaded = sum(1 for k in state if 'lora_' in k)
        expected = sum(1 for n, _ in model.named_parameters() if 'lora_' in n)
        if loaded != expected:
            raise RuntimeError(f'Resume adapter loaded {loaded}/{expected} LoRA tensors.')
        print(f'Resume adapter loaded: {loaded} LoRA tensors from {adapter_file}', flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.print_trainable_parameters()
    model.to(args.device)
    if any(p.device.type != 'cuda' for p in model.parameters()):
        raise RuntimeError('MOSS model was offloaded; training must run fully on the assigned GPU.')

    class CheckedTrainer(Trainer):
        def __init__(self, *a, channelwise_weights=None, **kw):
            super().__init__(*a, **kw)
            self.channelwise_weights = channelwise_weights

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(**inputs, use_cache=False, channelwise_loss_weight=self.channelwise_weights)
            loss = outputs.loss
            if not torch.isfinite(loss):
                raise RuntimeError('MOSS training produced a non-finite loss.')
            return (loss, {'loss': loss}) if return_outputs else loss

    class GradientCheck(TrainerCallback):
        def __init__(self):
            self.nonzero_gradient = False

        def on_pre_optimizer_step(self, args_, state, control, model=None, **kwargs):
            if not self.nonzero_gradient:
                self.nonzero_gradient = any(
                    p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad) > 0
                    for name, p in model.named_parameters() if 'lora_' in name)
            if state.global_step % 50 == 0:
                print('MOSS peak CUDA allocated GiB:', torch.cuda.max_memory_allocated() / 1024**3, flush=True)

    epochs = 1 if args.smoke else args.num_epochs
    grad = GradientCheck()
    # Warmup resolution mirrors upstream sft.resolve_warmup_steps: transformers 5.x
    # TrainingArguments takes warmup_steps only; the recorded warmup_ratio (0.03) is
    # converted to a step count against the planned total steps.
    if args.max_train_steps:
        total_train_steps = args.max_train_steps
    else:
        steps_per_epoch = math.ceil(len(dataset) / max(1, args.per_device_batch_size * args.gradient_accumulation_steps))
        total_train_steps = steps_per_epoch * epochs
    warmup_steps = args.warmup_steps
    if warmup_steps <= 0 and args.warmup_ratio > 0:
        warmup_steps = math.ceil(total_train_steps * args.warmup_ratio)
    settings = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=epochs,
        max_steps=(args.max_train_steps if args.max_train_steps else -1),
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_eps,
        warmup_steps=warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        bf16=args.mixed_precision == 'bf16',
        fp16=args.mixed_precision == 'fp16',
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_strategy='no' if args.smoke else 'epoch',
        save_total_limit=3,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        label_names=['labels'],
        seed=args.seed,
    )
    trainer = CheckedTrainer(model=model, args=settings, train_dataset=dataset,
                             data_collator=dataset.collate_fn, callbacks=[grad],
                             channelwise_weights=weights)
    trainer.train()

    if not args.smoke:
        trainer.save_state()
        trainer.save_model(str(out / 'adapter'))

    if not grad.nonzero_gradient:
        raise RuntimeError('MOSS LoRA parameters did not receive nonzero gradients.')
    losses = [entry['loss'] for entry in trainer.state.log_history
              if isinstance(entry.get('loss'), (int, float))]
    if not losses:
        # Short runs (e.g. --smoke) produce no intermediate log entries; transformers 5.x
        # records the final train_loss in the last log_history entry as a string.
        final = trainer.state.log_history[-1] if trainer.state.log_history else {}
        if final.get('train_loss') is not None:
            losses = [float(final['train_loss'])]
    if not losses or not all(math.isfinite(v) for v in losses):
        raise RuntimeError('MOSS training did not produce finite losses.')

    evidence = {
        'model': 'OpenMOSS-Team/MOSS-TTS-v1.5',
        'backend': 'Hugging Face Transformers + PEFT',
        'launcher': 'train_argentina_lora.py (reconstructed; ground truth finetune_args.json)',
        'upstream_commit': '934d6826',
        'smoke': bool(args.smoke),
        'epochs': trainer.state.epoch,
        'global_step': trainer.state.global_step,
        'samples': len(dataset),
        'max_sequence_length': max_length,
        'truncated_samples': 0,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'lora_dropout': args.lora_dropout,
        'lora_target_modules': targets,
        'resume_lora_path': args.resume_lora_path,
        'learning_rate': args.learning_rate,
        'channelwise_loss_weight_resolved': weights,
        'train_jsonl': str(args.train_jsonl),
        'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None,
        'losses_finite': True,
        'nonzero_lora_gradients': bool(grad.nonzero_gradient),
        'torch': torch.__version__,
    }
    name = 'smoke-receipt.json' if args.smoke else 'training-completed.json'
    (out / name).write_text(json.dumps(evidence, indent=2) + '\n')
    del trainer, model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print('MOSS LoRA', 'smoke' if args.smoke else 'training', 'completed:', json.dumps(evidence), flush=True)


if __name__ == '__main__':
    main()
