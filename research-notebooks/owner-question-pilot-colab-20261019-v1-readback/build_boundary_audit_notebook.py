"""Scaffold the complete long-question boundary diagnostic companion."""
from pathlib import Path
import nbformat as nbf

target=Path('/Users/arif/AzCallLocal/question-lab/clause-boundary-20261020-v1/boundary_audit_20261020.ipynb')
assert not target.exists(), 'Preserve existing notebook and outputs'
nb=nbf.v4.new_notebook()
md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
nb.cells=[md('''# Avaz: intermediate clause boundary experiment
## Goal
Test the existing `keep_clause_comma` request flag on six authored long questions,
two seeds per text. Model weights, references, sampling and pause settings stay
unchanged. This is an independent **development diagnostic**, not the checkpoint
75 experiment or its sealed confirmation data. Question-contour measurements are
physical proxies, not human-naturalness approval. No production default changes.
Source: PC private quality/clause-boundary-20261020-v1, 2026-10-20 UTC.'''),
md('''## Setup
### 1. Load only completed, immutable outputs
Execution requires complete synthesis and analysis markers. Dependencies for
inference/measurement were retained by the PC analysis. The Mac only independently
recounts metrics and validates source WAVs. Six text clusters, not 24 independent
observations, determine the bootstrap uncertainty.'''),
code('''from pathlib import Path
from collections import defaultdict
import hashlib,json,sys,wave
import numpy as np
import jiwer
ROOT=Path('/Users/arif/AzCallLocal/question-lab/clause-boundary-20261020-v1')
REPO=Path('/Users/arif/Desktop/Projects/AzCall')
sys.path.insert(0,str(REPO/'training/tts/chatterbox'))
from rerank import words
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def rows(path): return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
run=json.loads((ROOT/'run.json').read_text())['identity']
complete=json.loads((ROOT/'synthesis_complete.json').read_text())
analysis_complete=json.loads((ROOT/'boundary-analysis-complete.json').read_text())
assert complete['identity']==run and complete['completed']==24
assert complete['journal_sha256']==sha(ROOT/'synthesis.jsonl')
assert analysis_complete['completed']==24
assert analysis_complete['analysis_sha256']==sha(ROOT/'boundary-analysis.jsonl')
assert analysis_complete['identity']['synthesis_sha256']==sha(ROOT/'synthesis.jsonl')
assert run['profiles']=={'close_clause':False,'continue_clause':True}
assert run['seeds']==[0,1] and len(run['corpus'])==6
source,measured=rows(ROOT/'synthesis.jsonl'),rows(ROOT/'boundary-analysis.jsonl')
key=lambda r:(r['id'],r['seed'],r['profile'])
expected={(r['id'],s,p) for r in run['corpus'] for s in run['seeds'] for p in run['profiles']}
assert len(source)==len(measured)==24
assert len({key(r) for r in source})==len({key(r) for r in measured})==24
assert {key(r) for r in source}=={key(r) for r in measured}==expected
print('Completed sources verified: six texts, two seeds, two boundary profiles.')'''),
md('''## Steps
### 2. Verify the treatment and audio at actual chunk boundaries
The installed model cleaner appends a period when a stripped clause has no
terminal punctuation. A retained comma avoids that specific transformation.
Compare actual requested/realized seeds and PCM chunks. If retries differ,
direct contour attribution must exclude those pairs. Hash checks alone do not
prove that a boundary treatment actually reached the model.'''),
code('''lookup={key(r):r for r in source}
paired=defaultdict(dict)
pcm_parts={}
for row in source:
    assert Path(row['audio']).name==row['audio']
    path=ROOT/row['audio']; assert sha(path)==row['audio_sha256']
    with wave.open(str(path)) as audio:
        assert (audio.getframerate(),audio.getnchannels(),audio.getsampwidth())==(24000,1,2)
        pcm=audio.readframes(audio.getnframes())
    chunks=[e for e in row['events'] if e['type']=='chunk']
    assert sum(c['samples'] for c in chunks)*2==len(pcm)
    parts=[]; offset=0
    for chunk in chunks:
        parts.append(pcm[offset:offset+2*chunk['samples']]); offset+=2*chunk['samples']
    pcm_parts[key(row)]=parts
for row in measured:
    original=lookup[key(row)]
    assert all(row[k]==v for k,v in original.items() if k!='events')
    assert row['reference_normalized']==words(row['text'])
    assert row['hypothesis_normalized']==words(row['lexical']['hyp'])
    counted=jiwer.process_words(row['reference_normalized'],row['hypothesis_normalized'])
    for field in ('substitutions','deletions','insertions'): assert getattr(counted,field)==row[field]
    assert abs(counted.wer-row['wer_exact'])<1e-12
    assert len(row['reference_normalized'].split())==row['reference_words']
    paired[(row['id'],row['seed'])][row['profile']]=row
treatment={'pairs':len(paired),'same_realized_first_seed':0,'first_pcm_changed':0,'remaining_pcm_identical':0,'non_ok_chunks':0}
same_seed={}
for row in source:
    treatment['non_ok_chunks']+=sum(e.get('verdict')!='ok' for e in row['events'] if e['type']=='chunk')
for pair_key,pair in paired.items():
    a,b=(lookup[key(pair[name])] for name in ('close_clause','continue_clause'))
    ast,bst=[next(e for e in r['events'] if e['type']=='start') for r in (a,b)]
    assert ast['normalized']==bst['normalized']
    assert ast['chunks']!=bst['chunks']
    assert [s.rstrip(' ,') for s in ast['chunks']]==[s.rstrip(' ,') for s in bst['chunks']]
    af,bf=[next(e for e in r['events'] if e['type']=='chunk') for r in (a,b)]
    same_seed[pair_key]=af.get('seed') is not None and af.get('seed')==bf.get('seed')
    treatment['same_realized_first_seed']+=same_seed[pair_key]
    treatment['first_pcm_changed']+=pcm_parts[key(a)][0]!=pcm_parts[key(b)][0]
    treatment['remaining_pcm_identical']+=pcm_parts[key(a)][1:]==pcm_parts[key(b)][1:]
assert treatment['pairs']==12
print(json.dumps(treatment,indent=2))'''),
md('''### 3. Recount intelligibility and describe reliable first-clause pitch
Primary lexical WER is strict and unchanged. The paired bootstrap resamples six
texts, averaging their two seeds first. Pitch differences require both trackers
to agree for both profiles and the realized first seed to match. `UNKNOWN` is
intentional for the intermediate clause: no unvalidated rise/fall target is applied.
Missing/unreliable pitch is reported, not treated as a defect or perfect score.'''),
code('''def lexical_summary(profile):
    selected=[r for r in measured if r['profile']==profile]
    counts={f:sum(r[f] for r in selected) for f in ('substitutions','deletions','insertions','reference_words')}
    errors=sum(counts[f] for f in ('substitutions','deletions','insertions'))
    return {'takes':len(selected),**counts,'word_errors':errors,'micro_wer':errors/counts['reference_words'],
            'macro_wer':float(np.mean([r['wer_exact'] for r in selected])),
            'zero_error_takes':sum(r['wer_exact']==0 for r in selected)}
lexical={name:lexical_summary(name) for name in run['profiles']}
by_text=defaultdict(list)
eligible=[]
for pair_key,pair in paired.items():
    a,b=pair['close_clause'],pair['continue_clause']
    by_text[pair_key[0]].append(b['wer_exact']-a['wer_exact'])
    ca,cb=a['first_clause_contour'],b['first_clause_contour']
    assert ca['question_type']==cb['question_type']=='UNKNOWN'
    if same_seed[pair_key] and ca['reliable'] and cb['reliable']:
        eligible.append({'id':pair_key[0],'seed':pair_key[1],
                         'delta_final_movement_st':cb['final_delta_st']-ca['final_delta_st'],
                         'delta_range_st':cb['f0_range_st']-ca['f0_range_st']})
assert len(by_text)==6 and all(len(v)==2 for v in by_text.values())
text_deltas=np.array([np.mean(v) for _,v in sorted(by_text.items())])
rng=np.random.default_rng(0)
bootstrap=text_deltas[rng.integers(0,6,size=(10000,6))].mean(axis=1)
pitch={'valid_paired_first_clauses':len(eligible),'possible_pairs':12,
       'valid_texts':len({r['id'] for r in eligible}),
       'median_delta_final_movement_st':float(np.median([r['delta_final_movement_st'] for r in eligible])) if eligible else None,
       'median_delta_range_st':float(np.median([r['delta_range_st'] for r in eligible])) if eligible else None,
       'reliable_takes_by_profile':{name:sum(r['first_clause_contour']['reliable'] for r in measured if r['profile']==name) for name in run['profiles']},
       'interpretation':'Physical differences only; no validated naturalness target or promotion.'}
result={'scope':'six authored development long questions x2seeds x2profiles',
        'treatment':treatment,'lexical':lexical,
        'text_clustered_macro_wer_delta':float(text_deltas.mean()),
        'text_clustered_bootstrap95_percentile_interval':np.quantile(bootstrap,[.025,.975]).tolist(),
        'bootstrap_seed':0,'bootstrap_replicates':10000,'first_clause_pitch':pitch,
        'pc_analysis_environment':analysis_complete['identity']['dependencies'],
        'inputs_sha256':{name:sha(ROOT/name) for name in ('run.json','synthesis.jsonl','synthesis_complete.json','boundary-analysis.jsonl','boundary-analysis-complete.json')},
        'naturalness_improvement_proven':False,'automatic_promotion':False,
        'assessment':'Share with caveats: diagnostic only; native listening required.'}
print(json.dumps(result,indent=2))'''),
md('''## Checks
### 4. Preserve the validated summary
No automated winner is selected. A pitch-tracker coverage change is not evidence
that one profile has worse intonation. The six-text sample is too small for a
general quality claim. This notebook contains no training or product writes.'''),
code('''assert lexical['close_clause']['reference_words']==lexical['continue_clause']['reference_words']
target=ROOT/'boundary-summary.json'
if target.exists(): assert json.loads(target.read_text())==result, 'Preserve prior result if inputs change'
else: target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\\n')
print('Validated summary saved:',target)'''),
md('''## Next Steps
Use native blind listening to decide whether retaining the comma helps a clause
flow naturally into the next part without lexical regressions. Do not conflate
this flag with newly fine-tuned T3 weights, and do not change production defaults
from ASR or F0 alone. Owner will complete the separate 24-text checkpoint review
during the day; no additional recording or immediate review is required.''')]
nb.metadata.kernelspec={'display_name':'Avaz quality Python','language':'python','name':'python3'}
nbf.validate(nb);nbf.write(nb,target)
print(target)
