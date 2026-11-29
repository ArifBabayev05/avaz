"""Model-free gate for a fixed general-speech regression corpus.

Run in a fresh process with task-scoped num2words0.5.14. Uses the exact frozen
serving snapshot from the checkpoint experiment, never imports a TTS model.
This prepares evaluation inputs; it does not attest synthesis or naturalness.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path,PurePosixPath
import re
import sys
import tarfile
import tempfile
import unicodedata


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def lexical(text):
    text=unicodedata.normalize('NFC',text).replace('İ','i').replace('I','ı').lower()
    return ' '.join(re.findall(r'\w+',text))


def validate_rows(rows):
    expected={f'gvr1-{i:02}' for i in range(1,17)}
    if len(rows)!=16 or {r['id'] for r in rows}!=expected:
        raise ValueError('Expected exactly sixteen unique frozen general-regression IDs')
    for r in rows:
        if (r['split']!='held_out_eval' or r['eligible_for_training'] is not False
                or r['evaluation_role']!='general_regression_guard'
                or r['question_type']!='DECL' or not r['text'].strip()):
            raise ValueError('General regression inputs must remain statement-only evaluation material')
    if len({lexical(r['text']) for r in rows})!=16:
        raise ValueError('Duplicate lexical general-regression text')


def audit(corpus,package):
    rows=[json.loads(x) for x in corpus.read_text().splitlines()]
    validate_rows(rows)
    pilot,snapshot=package/'pilot_bundle.tar',package/'serving_snapshot.tar'
    assert sha(pilot)=='997272382b1dae8e37f6940ead757bf5ba1f77679610813233fd1d5bff91e5ab'
    assert sha(snapshot)=='94d78a11943c50d54dfdce43c7068a764b35f0e2ee3fafe90d063d4148e63680'
    with tarfile.open(pilot) as archive:
        training=[json.loads(x) for x in archive.extractfile('pilot/data/manifest.jsonl').read().splitlines()]
        questions=[json.loads(x) for x in archive.extractfile('pilot/question_eval_v1.jsonl').read().splitlines()]
    assert len(training)==937 and len(questions)==240
    assert metadata.version('num2words')=='0.5.14'
    if 'rerank' in sys.modules or 'az_tts_text' in sys.modules:
        raise RuntimeError('Use a fresh process; do not reuse an imported live normalizer')
    with tempfile.TemporaryDirectory(prefix='avaz-general-frozen-') as directory:
        root=Path(directory)
        with tarfile.open(snapshot) as archive:
            for member in archive.getmembers():
                path=PurePosixPath(member.name)
                assert not path.is_absolute() and '..' not in path.parts and member.isfile()
            archive.extractall(root,filter='data')
        sys.path.insert(0,str(root/'training/tts/chatterbox'))
        from az_tts_text import normalize
        from rerank import plan_chunks,words
        code_hashes={p.as_posix():sha(root/p) for p in map(Path,[
            'tools/tts-server/server.py','training/tts/checkpoint_question_probe.py',
            'training/tts/chatterbox/az_tts_text.py','training/tts/chatterbox/rerank.py',
            'training/tts/chatterbox/spoken_lexicon.tsv'])}
        normalized=[{'id':r['id'],'text':r['text'],'normalized':normalize(r['text']),
                     'words':len(words(r['text']).split()),'chunks':plan_chunks(normalize(r['text']))}
                    for r in rows]
        assert all(len(r['chunks'])==1 and r['words']<=14 for r in normalized),normalized
        raw={lexical(r['text']) for r in rows}
        spoken={words(r['text']) for r in rows}
        assert len(spoken)==16
        overlaps={label:{'raw':len(raw&{lexical(r['text']) for r in data}),
                         'spoken':len(spoken&{words(r['text']) for r in data})}
                  for label,data in [('frozen_pilot',training),('question_benchmark',questions)]}
        assert all(v==0 for group in overlaps.values() for v in group.values()),overlaps
    return {'scope':'Model-free input readiness only; no audio, no model approval',
        'corpus_sha256':sha(corpus),'pilot_sha256':sha(pilot),'snapshot_sha256':sha(snapshot),
        'auditor_sha256':sha(Path(__file__)),'frozen_code_sha256':code_hashes,
        'statements':16,'seeds':[0,1],'model_roles':['initialization','best_validation'],
        'planned_male_hybrid_takes':64,'female_voice_gate':'Still required, not covered here',
        'categories':dict(Counter(r['challenge'] for r in rows)),
        'exact_overlap_counts':overlaps,'normalization':normalized,
        'num2words_version':metadata.version('num2words'),'max_normalized_words':max(r['words'] for r in normalized),
        'gpu_allocated':False,'synthesis_executed':False,'naturalness_verified':False,
        'automatic_production_promotion':False,
        'caveats':['Exact lexical checks do not prove zero semantic overlap.',
            'Sixteen authored statements are a smoke guard, not broad generalization proof.',
            'General statement F0 must not be judged with a rising-question target.',
            'Same-hardware paired generation and human listening are still required.',
            'Question confirmation set remains untouched; these inputs are never training data.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','package','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=audit(args.corpus,args.package)
    with args.out.open('x') as handle:json.dump(result,handle,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('normalization','frozen_code_sha256')},indent=2))


if __name__=='__main__':main()
