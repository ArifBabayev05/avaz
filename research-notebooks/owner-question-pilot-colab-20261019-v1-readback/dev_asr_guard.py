"""CPU-only development lexical guard, not the canonical Mac prosody analysis.

Both models use the same PC/ASR/decoder. No confirmation audio is included.
Existing product services are neither changed nor restarted.
"""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

import jiwer
import soundfile as sf

ROOT = Path(__file__).resolve().parent
REPO = Path('/home/user/azcall/repo')
sys.path.insert(0, str(REPO / 'training/tts/chatterbox'))
from rerank import Scorer, words

ASR = Path('/home/user/azcall/models/asr-soup-v124-ct2')
INPUT = ROOT / 'review'
EXPECTED_MODEL = '2c1dc7413f3130e5486e1c8f7959882c9de5ebad3352c4ca03cee76579b6ddb3'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def idle():
    """Fail closed on status problems; avoid competing with live work."""
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen('http://127.0.0.1:8900/api/status', timeout=5) as response:
                q = json.load(response)['queue']
            if not q['queued'] and not q['running'] and not q['live_active']:
                return
        except (OSError, KeyError, ValueError):
            pass
        time.sleep(3)
    raise RuntimeError('Studio not idle; do not bypass serving priority')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'GPU must stay unavailable to this diagnostic'
    group = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')
    assert int((group / 'memory.max').read_text()) <= 3 * 1024**3
    memory = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:', 'MemAvailable:'))}
    assert memory['MemAvailable'] >= 5 * 1024**2, 'Need at least 5 GiB available before loading CPU ASR'
    run = json.loads((INPUT / 'run.json').read_text())
    assert run['comparison_mode'] == 'checkpoint' and run['role_filter'] == 'development'
    rows = [json.loads(line) for line in (INPUT / 'comparison.jsonl').read_text().splitlines()]
    assert len(rows) == 48 and len({(r['id'], r['origin_run']) for r in rows}) == 48
    assert len({r['id'] for r in rows}) == 24
    assert all(r['evaluation_role'] == 'development_diagnostic' and r['split'] == 'held_out_eval' and r['seed'] == 0 for r in rows)
    for row in rows:
        assert Path(row['audio']).name == row['audio']
        assert sha(INPUT / row['audio']) == row['audio_sha256']
    assert sha(ASR / 'model.bin') == EXPECTED_MODEL
    identity = {'purpose': 'development-only seed-0 lexical sanity; not naturalness approval',
                'compute': {'device': 'cpu', 'compute_type': 'int8', 'cpu_threads': 2, 'beam_size': 5,
                            'language': 'az', 'word_timestamps': False},
                'dependencies': {n: metadata.version(n) for n in ('faster-whisper', 'ctranslate2', 'jiwer', 'librosa', 'soundfile', 'numpy')},
                'asr_assets_sha256': {p.name: sha(p) for p in ASR.iterdir() if p.is_file()},
                'code_sha256': {p.name: sha(p) for p in (Path(__file__), REPO / 'training/tts/chatterbox/rerank.py', REPO / 'training/tts/chatterbox/az_tts_text.py')},
                'comparison_sha256': sha(INPUT / 'comparison.jsonl'),
                'production_changed': False, 'automatic_promotion': False}
    out = ROOT / 'cpu-asr-development.jsonl'
    assert not out.exists(), 'Preserve existing result; do not silently repeat or overwrite'
    idle()
    scorer = Scorer(ASR, device='cpu', compute_type='int8', cpu_threads=2, use_prosody=False, use_onset=False)
    measured = []
    with out.open('x') as journal:
        for row in rows:
            idle()
            y, sr = sf.read(INPUT / row['audio'], dtype='float32')
            hyp, _ = scorer.transcribe(y, sr, word_timestamps=False)
            ref, hypothesis = words(row['text']), words(hyp)
            alignment = jiwer.process_words(ref, hypothesis)
            result = {**row, 'hyp': hyp, 'reference_normalized': ref, 'hypothesis_normalized': hypothesis,
                      'substitutions': alignment.substitutions, 'deletions': alignment.deletions,
                      'insertions': alignment.insertions, 'reference_words': len(ref.split()), 'wer_exact': alignment.wer}
            journal.write(json.dumps(result, ensure_ascii=False) + '\n')
            journal.flush()
            measured.append(result)
            print(json.dumps({'completed': len(measured), 'total': len(rows)}), flush=True)
    identity['completed'] = len(measured)
    identity['output_sha256'] = sha(out)
    with (ROOT / 'cpu-asr-development-complete.json').open('x') as handle:
        json.dump(identity, handle, ensure_ascii=False, indent=2)
    print('DEVELOPMENT_ASR_GUARD_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
