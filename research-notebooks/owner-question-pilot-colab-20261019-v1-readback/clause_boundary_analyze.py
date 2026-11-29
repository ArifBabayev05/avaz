"""CPU-only complete-run lexical and first-clause contour measurements.

Do not treat first-clause F0 movement as a validated naturalness target.
Keep this PC environment separate from the canonical Mac checkpoint comparison.
"""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import time

import jiwer
import soundfile as sf

REPO = Path('/home/user/azcall/repo')
sys.path.insert(0,str(REPO/'training/tts'))
sys.path.insert(0,str(REPO/'training/tts/chatterbox'))
from question_lab import digest, read_jsonl, write_json, wait_idle
from question_prosody import analyze_audio, VERSION
from rerank import Scorer, words

ROOT = Path('/home/user/azcall/quality/clause-boundary-20261020-v1')
ASR = Path('/home/user/azcall/models/asr-soup-v124-ct2')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU-only diagnostic'
    marker=ROOT/'synthesis_complete.json'
    deadline=time.monotonic()+1800
    while not marker.exists():
        assert time.monotonic()<deadline, 'Complete synthesis not available; do not analyze a moving journal'
        time.sleep(3)
    complete=json.loads(marker.read_text())
    identity=json.loads((ROOT/'run.json').read_text())['identity']
    assert complete['identity']==identity and complete['completed']==24
    journal=ROOT/'synthesis.jsonl'
    assert digest(journal)==complete['journal_sha256']
    rows=read_jsonl(journal)
    expected={(r['id'],s,p) for r in identity['corpus'] for s in identity['seeds'] for p in identity['profiles']}
    assert len(rows)==len({(r['id'],r['seed'],r['profile']) for r in rows})==len(expected)==24
    assert {(r['id'],r['seed'],r['profile']) for r in rows}==expected
    for row in rows:
        assert Path(row['audio']).name==row['audio'] and digest(ROOT/row['audio'])==row['audio_sha256']
    assert digest(ASR/'model.bin')=='2c1dc7413f3130e5486e1c8f7959882c9de5ebad3352c4ca03cee76579b6ddb3'
    config={'purpose':'development-only boundary treatment; no automatic promotion',
            'synthesis_sha256':digest(journal),'metric_version':VERSION,
            'asr_sha256':{p.name:digest(p) for p in ASR.iterdir() if p.is_file()},
            'dependencies':{n:metadata.version(n) for n in ('numpy','librosa','soundfile','praat-parselmouth','faster-whisper','ctranslate2','jiwer')},
            'code_sha256':{str(p):digest(p) for p in (Path(__file__),REPO/'training/tts/question_prosody.py',REPO/'training/tts/chatterbox/rerank.py',REPO/'training/tts/chatterbox/az_tts_text.py')},
            'asr':{'device':'cpu','compute_type':'int8','threads':2,'language':'az','beam_size':5,'word_timestamps':False},
            'naturalness_improvement_proven':False}
    target=ROOT/'boundary-analysis.jsonl'
    assert not target.exists(), 'Preserve prior analysis; inspect a failure before restarting'
    wait_idle('http://127.0.0.1:8000','http://127.0.0.1:8900',5)
    scorer=Scorer(ASR,device='cpu',compute_type='int8',cpu_threads=2,use_prosody=False,use_onset=False)
    with target.open('x') as handle:
        for i,row in enumerate(rows):
            wait_idle('http://127.0.0.1:8000','http://127.0.0.1:8900',2)
            y,sr=sf.read(ROOT/row['audio'],dtype='float32')
            assert y.ndim==1 and sr==24000
            chunks=[e for e in row['events'] if e['type']=='chunk']
            assert sum(c['samples'] for c in chunks)==len(y)
            first=y[:chunks[0]['samples']]
            lexical=scorer.score(y,sr,row['text'])
            counted=jiwer.process_words(words(row['text']),words(lexical['hyp']))
            # Intermediate clauses have no authored terminal intonation gold.
            # UNKNOWN retains physical measurements without a rise/fall penalty.
            contour=analyze_audio(first,sr,text=chunks[0]['text'],kind='UNKNOWN')
            result={k:v for k,v in row.items() if k!='events'}
            result.update(lexical=lexical,reference_normalized=words(row['text']),
                          hypothesis_normalized=words(lexical['hyp']),wer_exact=counted.wer,
                          substitutions=counted.substitutions,deletions=counted.deletions,
                          insertions=counted.insertions,reference_words=len(words(row['text']).split()),
                          first_clause_contour=contour,first_clause_text=chunks[0]['text'],
                          first_clause_samples=len(first),chunk_count=len(chunks))
            handle.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');handle.flush()
            print(json.dumps({'completed':i+1,'total':24}),flush=True)
    write_json(ROOT/'boundary-analysis-complete.json',{'identity':config,'completed':24,'analysis_sha256':digest(target)})
    print('BOUNDARY_ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':
    main()
