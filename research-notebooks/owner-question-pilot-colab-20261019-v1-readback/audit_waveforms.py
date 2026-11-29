"""Integrity and development-only waveform sanity audit, not a naturalness score.

Run with the quality-venv Python. Confirmation clips are integrity-checked only;
their quality diagnostics remain sealed until the development decision is fixed.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, '/Users/arif/Desktop/Projects/AzCall/training/tts')
from compare_question_runs import checkpoint_contract


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    plan_path = ROOT / 'live-metadata/evaluation_plan.json'
    plan = json.loads(plan_path.read_text())
    runs = {name: ROOT / 'evaluation' / name
            for name in ('initialization', 'best_validation')}
    identities = {name: json.loads((path / 'run.json').read_text())['identity']
                  for name, path in runs.items()}
    roles, contract = checkpoint_contract(
        identities['initialization'], identities['best_validation'],
        Path('/Users/arif/AzCallLocal/question-lab/question-sft-owner-v3/serving_snapshot.tar'),
        plan_path)
    output = {'purpose': 'integrity and basic development waveform sanity only',
              'naturalness_improvement_proven': False, 'automatic_promotion': False,
              'confirmation_quality_diagnostics': 'not inspected',
              'audit_code_sha256': sha(Path(__file__)), 'contract': contract,
              'models': {}}
    for name, path in runs.items():
        identity = identities[name]
        complete = json.loads((path / 'synthesis_complete.json').read_text())
        rows = [json.loads(s) for s in (path / 'synthesis.jsonl').read_text().splitlines()]
        keys = {(r['id'], r['seed']) for r in rows}
        expected = {(item, seed) for item in identity['items'] for seed in identity['seeds']}
        assert len(rows) == len(keys) == len(expected) == 144
        assert keys == expected and complete == {'identity': identity, 'completed': 144}
        dev = []
        for row in rows:
            assert Path(row['audio']).name == row['audio']
            wav = path / row['audio']
            assert sha(wav) == row['audio_sha256']
            audio, sr = sf.read(wav, dtype='float32')
            assert sr == 24000 and audio.ndim == 1 and len(audio) > 0
            assert np.isfinite(audio).all()
            if roles[row['id']] != 'development_diagnostic':
                continue
            dev.append({'id': row['id'], 'seed': row['seed'],
                        'seconds': len(audio) / sr,
                        'peak': float(np.abs(audio).max()),
                        'rms': float(np.sqrt(np.mean(audio.astype('float64') ** 2))),
                        'clipped_samples': int(np.count_nonzero(np.abs(audio) >= .999)),
                        'generation': row['generation']})
        assert len(dev) == len(plan['development_ids']) * len(identity['seeds']) == 48
        output['models'][name] = {
            'model': identity['model'], 'all_waveform_hashes_verified': 144,
            'all_wavs_finite_mono_24000_hz': True,
            'run_sha256': sha(path / 'run.json'),
            'synthesis_sha256': sha(path / 'synthesis.jsonl'),
            'development_takes': len(dev),
            'development_duration_seconds_range': [min(r['seconds'] for r in dev), max(r['seconds'] for r in dev)],
            'development_near_silent_rms_below_0_0001': sum(r['rms'] < 1e-4 for r in dev),
            'development_takes_with_clipped_samples': sum(r['clipped_samples'] > 0 for r in dev),
            'development_takes_shorter_than_200ms': sum(r['seconds'] < .2 for r in dev),
            'development_generation_non_ok': sum(r['generation']['verdict'] != 'ok' for r in dev),
            'development': dev}
    return output


if __name__ == '__main__':
    result = audit()
    target = ROOT / 'waveform_audit_v2.json'
    if target.exists():
        assert json.loads(target.read_text()) == result, 'Preserve prior audit; investigate changed inputs'
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({name: {k: v for k, v in info.items() if k != 'development'}
                      for name, info in result['models'].items()}, indent=2))
