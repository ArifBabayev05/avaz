"""Create the main matched-checkpoint development audit; confirmation stays sealed."""
from pathlib import Path
import nbformat as nbf

root=Path(__file__).resolve().parent
target=root/'checkpoint_mac_development_audit_20261020.ipynb'
if target.exists():
    previous=nbf.read(target,as_version=4)
    assert all(c.get('execution_count') is None and not c.get('outputs') for c in previous.cells), 'Preserve executed notebook and results'
nb=nbf.v4.new_notebook()
md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
nb.cells=[md('''# Avaz: matched L4 checkpoint development audit
## Goal
Compare initialization with the real best-validation T3 checkpoint (step 75)
using identical L4 synthesis conditions. This report uses **24 development texts,
two seeds each**, not the separate 48 confirmation texts. All 288 generated takes
must have completed canonical Mac analysis before the report runs. The original
PC 720-take baseline and auxiliary PC seed-0 guard are not pooled here.
No automatic production promotion or human-naturalness claim follows from this report.
Private working notebook: https://colab.research.google.com/drive/1mjZsVDpphZIs1KrjDYXwLD3XiPoosrxR?authuser=3.
Experiment date: 2026-10-20 UTC.'''),
md('''## Setup
### 1. Verify frozen synthesis and analysis contracts
Only T3 weights differ. Tokenizer, decoder, speaker encoder, references, serving
snapshot, sampling options and evaluation plan are checked. The schema does not
attest every installed synthesis dependency, so the retained shared Colab runtime
metadata remains supporting evidence. Complete marker absence means wait, not restart.'''),
code('''from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,sys
import numpy as np
import jiwer
ROOT=Path('/Users/arif/AzCallLocal/question-lab/owner-question-pilot-colab-20261019-v1-readback')
REPO=Path('/Users/arif/Desktop/Projects/AzCall')
sys.path.insert(0,str(REPO/'training/tts'));sys.path.insert(0,str(REPO/'training/tts/chatterbox'))
from compare_question_runs import checkpoint_contract
from rerank import words
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def rows(path): return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
paths={name:ROOT/'evaluation'/name for name in ('initialization','best_validation')}
identities={name:json.loads((path/'run.json').read_text())['identity'] for name,path in paths.items()}
roles,contract=checkpoint_contract(identities['initialization'],identities['best_validation'],
    Path('/Users/arif/AzCallLocal/question-lab/question-sft-owner-v3/serving_snapshot.tar'),ROOT/'live-metadata/evaluation_plan.json')
assert Counter(roles.values())=={'development_diagnostic':24,'confirmation_held_out':48}
configs={name:json.loads((path/'analysis_complete.json').read_text()) for name,path in paths.items()}
assert {k:v for k,v in configs['initialization'].items() if k!='synthesis_sha256'}=={k:v for k,v in configs['best_validation'].items() if k!='synthesis_sha256'}
for name,path in paths.items():
    assert json.loads((path/'analysis_config.json').read_text())==configs[name]
    assert configs[name]['synthesis_sha256']==sha(path/'synthesis.jsonl')
print('Matched synthesis and shared canonical Mac analysis configuration verified.')'''),
md('''## Steps
### 2. Verify all take identities, report only development data
Every expected take and waveform hash is checked. No confirmation transcript,
WER, pitch or other quality aggregate is displayed or selected on. These outputs
stay separate until the development/native-review decision is fixed.'''),
code('''data={}; input_hashes={}
for name,path in paths.items():
    source=rows(path/'synthesis.jsonl'); measured=rows(path/'analysis.jsonl')
    identity=identities[name]
    expected={(item,seed) for item in identity['items'] for seed in identity['seeds']}
    complete=json.loads((path/'synthesis_complete.json').read_text())
    assert complete=={'identity':identity,'completed':144}
    key=lambda r:(r['id'],r['seed'])
    assert len(source)==len(measured)==len(expected)==144
    assert {key(r) for r in source}=={key(r) for r in measured}==expected
    assert len({key(r) for r in measured})==144
    original={key(r):r for r in source}
    for row in measured:
        src=original[key(row)]
        assert all(row[field]==src[field] for field in ('text','audio','audio_sha256','question_type','split'))
        assert Path(row['audio']).name==row['audio'] and sha(path/row['audio'])==row['audio_sha256']
    data[name]={key(r):r for r in measured if roles[r['id']]=='development_diagnostic'}
    assert len(data[name])==48
    input_hashes[name]={file:sha(path/file) for file in ('run.json','synthesis.jsonl','synthesis_complete.json','analysis.jsonl','analysis_complete.json')}
assert set(data['initialization'])==set(data['best_validation'])
for key in data['initialization']:
    assert data['initialization'][key]['text']==data['best_validation'][key]['text']
print('All 288 waveform/analysis identities checked; quality report limited to 48 development takes per model.')'''),
md('''### 3. Independently recount exact ASR word errors
The stored three-decimal WER is not used for comparison. Preserve substitutions,
deletions and insertions, with no post-hoc colloquial normalization. ASR is a proxy:
native speech may be transcribed incorrectly. Error changes do not by themselves
prove intelligibility or naturalness changes.'''),
code('''def med(values):
    values=[float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None
summaries={}; exact={}; error_counts={}
for name,items in data.items():
    exact[name]={};error_counts[name]={};counts=Counter()
    for key,row in items.items():
        reference,hypothesis=words(row['text']),words(row['hyp'])
        alignment=jiwer.process_words(reference,hypothesis)
        assert reference and abs(round(alignment.wer if hypothesis else 1.,3)-row['wer'])<1e-8
        exact[name][key]=alignment.wer
        error_counts[name][key]=alignment.substitutions+alignment.deletions+alignment.insertions
        for field in ('substitutions','deletions','insertions'): counts[field]+=getattr(alignment,field)
        counts['reference_words']+=len(reference.split())
    errors=sum(counts[field] for field in ('substitutions','deletions','insertions'))
    summaries[name]={'takes':48,**dict(counts),'word_errors':errors,'micro_wer':errors/counts['reference_words'],
                     'macro_wer':float(np.mean(list(exact[name].values()))),
                     'zero_error_takes':sum(v==0 for v in exact[name].values()),
                     'early_stop_takes':sum(row['early_stop'] for row in items.values()),
                     'median_audio_seconds':med([row['audio_s'] for row in items.values()]),
                     'median_pause_ratio':med([row.get('pause_ratio') for row in items.values()]),
                     'median_syllables_per_speech_second':med([row.get('syl_per_s') for row in items.values()]),
                     'median_generic_f0_range_st':med([row.get('generic_f0_range_st') for row in items.values()]),
                     'reliable_terminal_contours':sum(row['reliable'] for row in items.values())}
print(json.dumps(summaries,indent=2))'''),
md('''### 4. Keep paired text clusters and pitch uncertainty explicit
Average two seed effects within a text before bootstrapping 24 texts. Report both
reliable-pitch coverage and a stricter subset where both ASR read-backs are word-perfect.
Different question classes do not share a universal final-rise rule. Generic F0
uses a different extraction grid from the specialized terminal diagnostic and is
not silently substituted for it. No pitch target or automatic winner is introduced.'''),
code('''by_text=defaultdict(list); pairs_by_type=defaultdict(list)
for key,a in data['initialization'].items():
    b=data['best_validation'][key]
    by_text[key[0]].append(exact['best_validation'][key]-exact['initialization'][key])
    pairs_by_type[a['question_type']].append((key,a,b))
assert len(by_text)==24 and all(len(v)==2 for v in by_text.values())
deltas=np.array([np.mean(values) for _,values in sorted(by_text.items())])
rng=np.random.default_rng(0)
bootstrap=deltas[rng.integers(0,24,size=(10000,24))].mean(axis=1)
by_type={}
for kind,pairs in sorted(pairs_by_type.items()):
    reliable=[(key,a,b) for key,a,b in pairs if a['reliable'] and b['reliable']]
    word_perfect=[(key,a,b) for key,a,b in reliable if exact['initialization'][key]==exact['best_validation'][key]==0]
    by_type[kind]={'paired_takes':len(pairs),'both_reliable_contours':len(reliable),
                   'both_reliable_and_asr_word_perfect':len(word_perfect),
                   'micro_asr_wer':{name:sum(error_counts[name][key] for key,_,_ in pairs)/
                       sum(len(words(a['text']).split()) for _,a,b in pairs) for name in data},
                   'median_paired_final_delta_change_st':med([b['final_delta_st']-a['final_delta_st'] for _,a,b in reliable]),
                   'median_paired_question_range_change_st':med([b['f0_range_st']-a['f0_range_st'] for _,a,b in reliable]),
                   'word_perfect_median_paired_final_delta_change_st':med([b['final_delta_st']-a['final_delta_st'] for _,a,b in word_perfect])}
result={'scope':'24 development texts x2seeds; confirmation quality metrics not inspected',
        'models':summaries,'by_type':by_type,'text_clustered_macro_wer_delta':float(deltas.mean()),
        'text_clustered_bootstrap95_percentile_interval':np.quantile(bootstrap,[.025,.975]).tolist(),
        'bootstrap_seed':0,'bootstrap_replicates':10000,'input_sha256':input_hashes,'checkpoint_contract':contract,
        'analysis_configuration':{k:v for k,v in configs['initialization'].items() if k!='synthesis_sha256'},
        'assessment':'Share with caveats: automatic development diagnostics, not native naturalness approval',
        'naturalness_improvement_proven':False,'automatic_promotion':False}
print(json.dumps({'paired_wer_delta':result['text_clustered_macro_wer_delta'],
                  'paired_bootstrap95':result['text_clustered_bootstrap95_percentile_interval'],'by_type':by_type},indent=2))'''),
md('''## Checks
### 5. Retain the result, do not promote a checkpoint
Missing pitch remains uncertainty; seed repeats are not independent texts.
The question-class diagnostics are descriptive and require native listening.
This notebook does not modify WAVs, the training package or public services.'''),
code('''assert sum(v['paired_takes'] for v in by_type.values())==48
target=ROOT/'mac_development_checkpoint_summary.json'
if target.exists(): assert json.loads(target.read_text())==result, 'Preserve prior result if inputs change'
else: target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\\n')
print('Validated development report saved:',target)'''),
md('''## Next Steps
Owner plans to complete the separate 24-case blind review during the day. Combine
that evidence with these automatic guardrails; a relative preference is not yet
absolute production approval. Only after the candidate and analysis decisions are
fixed should the separate confirmation results be evaluated. Do not allocate a
duplicate training run or change production simply because an automatic metric
looks favorable. Keep the full user goal of human-like, natural Azerbaijani speech.''')]
nb.metadata.kernelspec={'display_name':'Avaz quality Python','language':'python','name':'python3'}
nbf.validate(nb);nbf.write(nb,target)
print(target)
