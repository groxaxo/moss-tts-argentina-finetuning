#!/usr/bin/env python3
"""Prepare Argentinian Spanish training JSONL from the published LATAM Spanish datasets.

Source (original recordings): ylacombe/google-argentinian-spanish — female + male speaker
splits, CC BY 4.0. Normalized derivative used here: groxaxo/google-latam-spanish-uniform-vad
(CC BY-SA 4.0), configs ``argentina-female`` / ``argentina-male``: uniform VAD, 0.5 s edges,
48 kHz. The original finetune consumed a prepared split of the same lineage (female: 3,542
train recordings; the recorded male continuation trained on 1,678 prepared samples).

Writes records accepted by the pinned upstream
``moss_tts_delay/finetuning/prepare_data.py``::

    {"audio": "<extracted wav path>", "text": "<transcript>", "language": "Spanish"}

Audio payloads are decoded from the parquet ``audio`` feature and re-written as 48 kHz
PCM16 WAV files under ``<out-dir>/audio/``.

Usage::

    python prepare_argentina_dataset.py --config argentina-female --split train \
        --out-dir data/female [--limit N]

The HF datasets library streams the parquet shards; public datasets need no token.
"""
import argparse
import json
from pathlib import Path

REPO = 'groxaxo/google-latam-spanish-uniform-vad'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', required=True, choices=['argentina-female', 'argentina-male'])
    p.add_argument('--split', default='train')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0, help='0 = all records')
    p.add_argument('--language', default='Spanish')
    args = p.parse_args()

    from datasets import load_dataset
    import soundfile as sf

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / 'audio'
    audio_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(REPO, name=args.config, split=args.split, streaming=True)
    out_jsonl = out_dir / 'raw.jsonl'
    written = 0
    skipped = 0
    sr_out = None
    with out_jsonl.open('w', encoding='utf-8') as fh:
        for i, row in enumerate(ds):
            if args.limit and written >= args.limit:
                break
            text = (row.get('text') or '').strip()
            audio = row.get('audio')
            if not text or not audio or not audio.get('bytes'):
                skipped += 1
                continue
            sr = int(audio.get('sampling_rate') or 48000)
            samples, sr_out = sf.read(__import__('io').BytesIO(audio['bytes']), dtype='float32')
            if samples.ndim > 1:
                samples = samples.mean(axis=-1)  # mono
            stem = f'{args.config}-{i:06d}'
            wav_path = audio_dir / f'{stem}.wav'
            sf.write(wav_path, samples, sr_out, subtype='PCM_16')
            fh.write(json.dumps({'audio': str(wav_path), 'text': text, 'language': args.language},
                                ensure_ascii=False) + '\n')
            written += 1
            if written % 250 == 0:
                print(f'prepared {written} records...', flush=True)

    manifest = {'source_repo': REPO, 'config': args.config, 'split': args.split,
                'records': written, 'skipped': skipped, 'sample_rate': sr_out if written else None,
                'jsonl': str(out_jsonl)}
    (out_dir / 'preparation-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'DONE: {written} records ({skipped} skipped) -> {out_jsonl}', flush=True)


if __name__ == '__main__':
    main()
