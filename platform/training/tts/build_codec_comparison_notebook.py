"""Build a complete, reproducible two-reference codec diagnostic notebook."""
import argparse
import json
from pathlib import Path
import textwrap

import nbformat as nbf


def build(root):
    repo=Path(__file__).resolve().parents[2]
    report=json.loads((root/'paired-reference-summary.json').read_text())
    assert report['native_counts']['original']['errors']==6
    assert report['converted_counts']['original']['errors']==59
    assert report['converted_counts']['clean']['errors']==66
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md('''# Avaz: complete paired codec/reference diagnosis

## tl;dr

On these20 native recordings, strict ASR word errors are6/104 (5.77%). After
T3-free conversion they are59/208 (28.37%) with the original reference and66/208
(31.73%) with the clean reference. This is a joint tokenizer/acoustic/reference
diagnostic, **not the production TTS error rate**. Clean-minus-original macro WER
is+4.33 percentage points, with a16-family bootstrap95% interval of[-3.64,+12.85]
points. Neither a reference winner nor more natural speech is established.

## Context & Methods

Completed isolated L4 run:20 native utterances, two references, two requested seeds
(0,1),80 converted WAVs, frozen S3Gen,10 CFM steps, no T3. One PC CPU ASR stack
scored both references. The same20 native recordings were scored twice as a
determinism check; they are not40 independent sources. All audio remains private.

### Key Assumptions

Strict ASR is a spelling-sensitive proxy, not human intelligibility or naturalness.
Average seeds within each utterance first; resample16 lexical families because
four statement/question pairs share words. Keep the point estimate weighted by
the20 utterances. Percentile intervals from this small development sample are
exploratory, not a population guarantee. Fifteen source clips also appeared in T3
training; T3 is bypassed here, so this is not held-out T3 evaluation. Reference
lengths differ, so equal requested seeds need not create identical noise tensors.

## Data

### 1. Verify complete evidence and reproduce the saved comparison

This cell runs no ASR, TTS or training. It checks source/WAV/config/journal hashes,
complete keys and exact local recounts with matching normalization dependencies.
The old single-branch report is preserved; its20-utterance uncertainty is
superseded here by16-family clustering.'''),
    code(textwrap.dedent(f'''
from pathlib import Path
import sys,json
sys.path.insert(0,'/Users/arif/AzCallLocal/question-lab/general-regression-v1-deps')
sys.path.insert(0,{str(repo/'training/tts')!r})
from compare_native_codec import compare
from question_lab import digest,read_jsonl
from rerank import words
ROOT=Path({str(root)!r})
saved=json.loads((ROOT/'paired-reference-summary.json').read_text())
result=compare(ROOT)
assert result==saved
assert not result['native_reproducibility']['asr_differing_items']
assert not result['native_reproducibility']['pitch_differing_items']
assert result['comparison_code_sha256']==digest(Path({str(repo/'training/tts/compare_native_codec.py')!r}))
print('Verified20 native sources,80 converted takes,120 scored rows across two branches.')
print('Native transcripts and pitch measurements reproduce exactly across branches.')
''').strip()),
    md('''## Results

### 2. Reconcile rates and category totals independently

Micro WER is total substitutions/deletions/insertions divided by reference words.
Macro WER weights each utterance equally. Repeated conversion seeds explain why
the reference-word denominator is208 instead of104; raw error counts alone are
not comparable. Category rates have only four sources each.'''),
    code('''from IPython.display import display,Markdown
lines=['| Cohort | Takes | Errors / reference words | Micro WER | Macro WER |',
       '|:---|---:|:---|---:|---:|']
for name,group in [('native',result['native_counts']['original']),
                   ('original reference',result['converted_counts']['original']),
                   ('clean reference',result['converted_counts']['clean'])]:
    assert group['micro_asr_wer']==group['errors']/group['reference_words']
    lines.append(f"| {name} | {group['takes']} | {group['errors']}/{group['reference_words']} | {100*group['micro_asr_wer']:.2f}% | {100*group['macro_asr_wer']:.2f}% |")
for label in ('original','clean'):
    categories=[values[label] for values in result['category_counts'].values()]
    for field in ('takes','errors','reference_words','zero_error_takes'):
        assert sum(value[field] for value in categories)==result['converted_counts'][label][field]
display(Markdown('\\n'.join(lines)))'''),
    md('''### 3. Cross-check the clustered bootstrap through a second implementation

The independent loop below resamples whole lexical families with a different
random seed. This checks sensitivity, not a new experiment or an additional vote.
The clean/original interval spans zero, so these ASR measurements do not select
one reference. Both reconstruction/native intervals are above zero here.'''),
    code('''import numpy as np
rows={label:read_jsonl(ROOT/'audit'/label/'measurements.jsonl') for label in ('original','clean')}
native={r['prompt_id']:r for r in rows['original'] if r['kind']=='native'}
families={}
for key,row in native.items():families.setdefault(words(row['text']),[]).append(key)
assert len(families)==16 and sorted(map(len,families.values()))==[1]*12+[2]*4
delta={key:np.mean([r['asr_wer'] for r in rows['clean'] if r['kind']=='codec' and r['prompt_id']==key])
           -np.mean([r['asr_wer'] for r in rows['original'] if r['kind']=='codec' and r['prompt_id']==key])
       for key in native}
groups=list(families.values());rng=np.random.default_rng(20261020)
boot=[]
for _ in range(10000):
    sampled=[delta[key] for index in rng.integers(0,16,size=16) for key in groups[index]]
    boot.append(float(np.mean(sampled)))
contrast=result['paired_contrasts']['clean_minus_original']
assert abs(np.mean(list(delta.values()))-contrast['macro_delta_right_minus_left'])<1e-12
sensitivity=np.quantile(boot,[.025,.975]).tolist()
assert sensitivity[0]<0<sensitivity[1]
for name,value in result['paired_contrasts'].items():
    assert value['bootstrap_clusters']==16 and value['text_clusters']==20
    print(name,': macro delta (percentage points)',round(100*value['macro_delta_right_minus_left'],3),
          ';95% interval',[round(100*x,3) for x in value['percentile95']])
print('Independent-seed clean/original interval:',[round(100*x,3) for x in sensitivity])'''),
    md('''### 4. Keep pitch availability separate from language quality

Only12/40 original-reference and15/40 clean-reference native/converted pairs have
reliable terminal-pitch estimates on both sides. Their medians cover different
subsets and cannot decide the better question intonation. Duration-normalized
pitch correlation is a physical diagnostic, not understanding of question intent.
No owner listening labels enter this report.'''),
    code('''print(json.dumps(result['pitch'],indent=2))
assert not result['naturalness_verified'] and not result['automatic_production_promotion']
assert result['confidence'].startswith('Share with caveats')
print('Validation: complete matched evidence; descriptive use with stated caveats.')
print('Not established: reference winner, native naturalness, production TTS WER, isolated root cause.')'''),
    md('''## Takeaways

The automatic diagnostic identifies an acoustic-path investigation worth doing;
additional T3 fine-tuning alone cannot be assumed to fix it. Installed tokenizer
and S3Gen source inspection found no obvious16k/24k input mismatch or accidental
streaming-finalization branch, but this does not prove those components correct.
Next isolate target-reference conditioning with an independent approved owner
clip, exclude that clip's whole lexical family from evaluation, and compare with
the product clean reference on a single frozen research runtime. Pre-register
that experiment before generating it, avoid tuning to ASR word rewards, and keep
the public serving model unchanged. The existing owner checkpoint review,
ordinary-speech/female-voice regression gates and sealed question confirmation
remain separate requirements. This notebook neither trains nor promotes a model.''')]
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    target=root/'codec_paired_reference_audit.ipynb'
    assert not target.exists(),'Preserve existing executed notebooks'
    nbf.validate(notebook);nbf.write(notebook,target)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    print(build(parser.parse_args().root))
