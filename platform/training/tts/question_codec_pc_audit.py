"""One guarded CPU worker scores BOTH codec references with one fixed ASR stack.

No CUDA model, training, serving restart or production promotion. Repeated native
measurements are a reproducibility check, not forty independent utterances.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from question_lab import digest,read_jsonl,wait_idle,write_json
from question_codec_matched import cpu_budget
from audit_question_codec import analyze


def verified_summary(root,label):
    """A cached completed branch is reusable only while all inputs match."""
    output=root/'audit'/label;run=root/'conversions'/label
    summary=json.loads((output/'summary.json').read_text())
    config=json.loads((output/'analysis_config.json').read_text())
    assert summary['measurements_sha256']==digest(output/'measurements.jsonl')
    assert summary['config_sha256']==digest(output/'analysis_config.json')
    assert config['run_sha256']==digest(run/'run.json')
    assert config['conversions_sha256']==digest(run/'conversions.jsonl')
    identity=json.loads((run/'run.json').read_text())['identity']
    assert identity['manifest_sha256']==digest(root/'native_sources/manifest.jsonl')
    manifest=read_jsonl(root/'native_sources/manifest.jsonl')
    assert len({r['prompt_id'] for r in manifest})==len(manifest)
    assert set(identity['items'])<=set(r['prompt_id'] for r in manifest)
    natives=[r for r in manifest if r['prompt_id'] in identity['items']]
    converted=read_jsonl(run/'conversions.jsonl')
    complete=json.loads((run/'complete.json').read_text())
    assert complete['identity']==identity and complete['completed']==len(converted)
    expected={r['prompt_id']+':native':r['audio_sha256'] for r in natives}
    expected.update({r['prompt_id']+':codec:'+str(r['repeat']):r['audio_sha256'] for r in converted})
    measurements=read_jsonl(output/'measurements.jsonl')
    assert len(measurements)==len(expected)==len({r['key'] for r in measurements})
    assert {r['key']:r['audio_sha256'] for r in measurements}==expected
    for row in manifest:assert digest(root/'native_sources'/row['audio'])==row['audio_sha256']
    for row in converted:assert digest(run/row['audio'])==row['audio_sha256']
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stt-model',type=Path,required=True)
    parser.add_argument('--reference',choices=['original','clean'],help='Resume only this branch; preserve verified completed work')
    args=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only research requires an empty CUDA device list'
    assert digest(args.stt_model/'model.bin')=='2c1dc7413f3130e5486e1c8f7959882c9de5ebad3352c4ca03cee76579b6ddb3'
    complete=json.loads((args.root/'conversions/matched_complete.json').read_text())
    assert complete['completed']==80 and complete['identity']['device']=='cuda'
    assert complete['identity']['T3_bypassed'] and not complete['identity']['eligible_for_training']
    def guard():
        cpu_budget()
        wait_idle('http://127.0.0.1:8000','http://127.0.0.1:8900',2)
    labels=[args.reference] if args.reference else ['original','clean']
    for label in set(('original','clean'))-set(labels):verified_summary(args.root,label)
    for label in labels:
        analyze(SimpleNamespace(run=args.root/'conversions'/label,
            native_root=args.root/'native_sources',stt_model=args.stt_model,
            out=args.root/'audit'/label,threads=2),idle_check=guard)
    summaries={label:verified_summary(args.root,label) for label in ('original','clean')}
    assert all(s['converted_takes']==40 and s['source_utterances']==20 for s in summaries.values())
    write_json(args.root/'audit/complete.json',{
        'scope':'same-PC CPU/int8 analysis of both references; not pooled with Mac ASR',
        'converted_takes':80,'native_utterances':20,'naturalness_verified':False,
        'guarded_runner_sha256':digest(Path(__file__)),
        'summaries_sha256':{label:digest(args.root/'audit'/label/'summary.json') for label in summaries},
        'automatic_production_promotion':False})
    print('MATCHED_CODEC_AUDIT_COMPLETE',flush=True)


if __name__=='__main__':main()
