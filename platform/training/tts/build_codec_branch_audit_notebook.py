"""Audit one completed codec-reference branch, never a moving partial journal."""
import argparse
import json
from pathlib import Path
import textwrap
import nbformat as nbf


def build(root,label):
    repo=Path(__file__).resolve().parents[2]
    records=[json.loads(x) for x in (root/'audit'/label/'measurements.jsonl').read_text().splitlines()]
    assert (root/'audit'/label/'summary.json').is_file()
    headline={kind:(sum(r['word_errors'] for r in records if r['kind']==kind),
                    sum(r['reference_words'] for r in records if r['kind']==kind)) for kind in ('native','codec')}
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md(f'''# Avaz: completed {label}-reference codec audit
## tl;dr
Strict ASR errors are {headline['native'][0]}/{headline['native'][1]} on native
recordings and {headline['codec'][0]}/{headline['codec'][1]} after T3-free conversion.
This motivates investigating the joint tokenizer, acoustic reconstruction and
reference-conditioning path, not blaming S3Gen alone. No reference winner or
human-naturalness improvement is claimed.

## Context & Methods
This is a complete **single-reference** branch, not a partial-row report or a
winner comparison against the other reference. T3 was bypassed. Twenty native
owner clips were tokenized and reconstructed twice on isolated L4. All sources
and both seeds are included.15 of these clips were used in T3 training, but T3
is not loaded in this acoustic diagnostic. This is not held-out T3 quality evidence.

### Key Assumptions
ASR word errors are a proxy, not a verbatim human judgment. The content tokenizer,
acoustic reconstruction and target-reference conditioning are jointly tested.
Different recording/reference conditions are not isolated as individual causes.
Repeated seeds are clustered by native utterance, not treated as40 independent
sources. No training, checkpoint promotion or native listening approval occurs.

## Data
### 1. Verify the complete branch and exact source identity'''),
    code(textwrap.dedent(f'''
from pathlib import Path
import sys,json,importlib.metadata as metadata
sys.path.insert(0,'/Users/arif/AzCallLocal/question-lab/general-regression-v1-deps')
sys.path.insert(0,{str(repo/'training/tts')!r})
from question_codec_pc_audit import verified_summary
from question_lab import digest,read_jsonl,HERE
from rerank import words
import numpy as np,jiwer
ROOT=Path({str(root)!r});LABEL={label!r}
saved=verified_summary(ROOT,LABEL)
rows=read_jsonl(ROOT/'audit'/LABEL/'measurements.jsonl')
config=json.loads((ROOT/'audit'/LABEL/'analysis_config.json').read_text())
assert len(rows)==60 and saved['source_utterances']==20 and saved['converted_takes']==40
for name in ('rerank.py','az_tts_text.py','spoken_lexicon.tsv'):
    assert digest(HERE/'chatterbox'/name)==config['code_sha256'][name]
assert metadata.version('jiwer')==config['dependencies']['jiwer']
assert metadata.version('num2words')=='0.5.14'
print('Verified:',20,'native sources,',40,'converted takes; source/WAV/journal/config hashes passed')
''').strip()),
    md('''## Results
### 2. Independently recount every ASR error
Native speech has104 reference words once; two conversion seeds have208. The
denominators must not be compared as raw error counts. Colloquial suffix spelling
can contribute errors even when speech is understandable. This report does not
rename ASR substitutions as proven pronunciation mistakes.'''),
    code('''native={};converted={};counts={}
for row in rows:
    exact=jiwer.process_words(words(row['text']),words(row['hypothesis']))
    assert exact.substitutions+exact.deletions+exact.insertions==row['word_errors']
    assert exact.hits+exact.substitutions+exact.deletions==row['reference_words']
    if row['kind']=='native':native[row['prompt_id']]=row
    else:converted.setdefault(row['prompt_id'],[]).append(row)
assert set(native)==set(converted) and len(native)==20
assert all(len(items)==2 and {r['repeat'] for r in items}=={0,1} for items in converted.values())
for kind in ('native','codec'):
    group=[r for r in rows if r['kind']==kind]
    errors=sum(r['word_errors'] for r in group);reference_words=sum(r['reference_words'] for r in group)
    counts[kind]={'takes':len(group),'errors':errors,'reference_words':reference_words,
                  'micro_asr_wer':errors/reference_words,
                  'macro_asr_wer':float(np.mean([r['asr_wer'] for r in group]))}
print(json.dumps(counts,indent=2))'''),
    md('''### 3. Account for repeated seeds and uncertain pitch tracking
Bootstrap20 utterance clusters after averaging their two conversion seeds.
Report raw screened-pitch availability separately. Missing pitch means tracker
uncertainty, not automatically bad intonation. A duration-normalized correlation
is not a linguistic question-intent or native-naturalness score.'''),
    code('''delta=np.array([np.mean([r['asr_wer'] for r in converted[item]])-native[item]['asr_wer']
                for item in sorted(native)])
rng=np.random.default_rng(0)
bootstrap=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
paired={'utterance_clusters':20,'seeds_averaged':2,'mean_macro_wer_delta':float(delta.mean()),
        'bootstrap95':np.quantile(bootstrap,[.025,.975]).tolist(),'replicates':10000,'seed':0}
pitch={'native_reliable':sum(r['contour']['reliable'] for r in native.values()),
       'converted_reliable':sum(r['contour']['reliable'] for items in converted.values() for r in items),
       'both_terminal_reliable_pairs':saved['both_terminal_pitch_reliable_pairs'],
       'possible_pairs':40,'median_duration_ratio':saved['median_duration_ratio']}
print(json.dumps({'paired_asr':paired,'pitch_and_timing':pitch},indent=2))'''),
    md('''## Takeaways
### 4. Save the verified scope, not an automatic model decision
The exact tokenizer/acoustic-path error contrast can guide the next investigation,
but does not isolate S3Gen alone or establish the production TTS model's error
rate. The other reference must finish before a reference winner is considered.
Human listening remains necessary. General-speech and female-voice regression
gates are still required before any global checkpoint promotion.'''),
    code('''result={'scope':'complete original-reference branch only; no reference winner claimed',
    'counts':counts,'paired_asr':paired,'pitch_and_timing':pitch,
    'measurements_sha256':digest(ROOT/'audit'/LABEL/'measurements.jsonl'),
    'config_sha256':digest(ROOT/'audit'/LABEL/'analysis_config.json'),
    'T3_bypassed':True,'reference_comparison_reported':False,
    'naturalness_verified':False,'automatic_production_promotion':False}
target=ROOT/('verified-'+LABEL+'-branch-summary.json')
if target.exists():assert json.loads(target.read_text())==result
else:
    with target.open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
print('Saved verified branch evidence:',target)''')]
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    target=root/f'codec_{label}_branch_audit.ipynb'
    assert not target.exists(),'Preserve the executed notebook; use a new artifact version'
    nbf.validate(nb);nbf.write(nb,target)
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--reference',choices=['original'],required=True)
    a=p.parse_args();print(build(a.root,a.reference))
