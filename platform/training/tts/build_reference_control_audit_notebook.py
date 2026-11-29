"""Build an audit only after the full18-source reference comparison is available."""
import argparse
import json
from pathlib import Path
import textwrap

import nbformat as nbf


def build(root):
    report=json.loads((root/'reference-control-summary.json').read_text())
    repo=Path(__file__).resolve().parents[2]
    labels=('existing_product_clean_reference','independent_owner_oq07_reference')
    native=report['native_counts'];left,right=[report['converted_counts'][label] for label in labels]
    delta=report['paired_contrasts']['owner_minus_product']
    low,high=delta['percentile95']
    direction='spans zero' if low<=0<=high else ('is below zero' if high<0 else 'is above zero')
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md(f'''# Avaz: independent-reference acoustic-path comparison

## tl;dr

Native strict ASR errors:{native['errors']}/{native['reference_words']}.
Product-reference conversions:{left['errors']}/{left['reference_words']};
independent-owner-reference conversions:{right['errors']}/{right['reference_words']}.
The owner-minus-product macro ASR contrast is{100*delta['macro_delta_right_minus_left']:.2f}
percentage points,95% family-bootstrap interval[{100*low:.2f},{100*high:.2f}]; it{direction}.
This is a T3-free reconstruction/reference diagnostic,not production TTS WER or
native question-naturalness approval. Neither checkpoint nor reference is promoted.

## Context & Methods

One completed preregistered isolatedL4 experiment:18 native source utterances,
two references,two requested seeds0/1,72convertedWAVs,frozenS3Gen,10CFMsteps.
The replacement reference is nativeoq07,a neutral declaration selected by duration,
not ASR or preferences. Bothoq07 and same-word questionoq08 are excluded. The same
PC CPU ASR/normalizer scored both arms; native18were repeated as a determinism check.

### Key Assumptions

Average two seeds per utterance,then resample15lexicalfamilies10000times,seed0.
The point estimate remains18utterance-weighted macro WER. Reference length,
bandwidth,recording conditions and possibly latent-noise shape change together.
One new reference cannot isolate denoising,S3Gen or universal naturalness. Short
colloquial text spelling can affect ASR. Confirmation-quality data remain sealed.

## Data
### 1. Reproduce the complete matched evidence

No new ASR,TTS or training. Validate complete keys,sources,WAV/config/journalSHA,
same-ASR controls,exact transcript-error recount and native repeat consistency.'''),
    code(textwrap.dedent(f'''
from pathlib import Path
import sys,json
sys.path.insert(0,'/Users/arif/AzCallLocal/question-lab/general-regression-v1-deps')
sys.path.insert(0,{str(repo/'training/tts')!r})
from compare_reference_control import compare,ARMS
from question_lab import digest
ROOT=Path({str(root)!r})
result=compare(ROOT)
assert result==json.loads((ROOT/'reference-control-summary.json').read_text())
assert result['native_counts']['takes']==18
assert all(value['takes']==36 for value in result['converted_counts'].values())
assert result['paired_contrasts']['owner_minus_product']['bootstrap_clusters']==15
print('Complete18source/72converted evidence reproduced; all18native repeat controls agree.')
''').strip()),
    md('''## Results
### 2. Reconcile question-type counts and rates

Native sources are3declarations,3yes/no and4each WH,alternative,tag. Each conversion
arm repeats these sources twice. Rates are strict micro WER from summed errors and
reference words,not an unweighted average of type rates. Tiny type subsets describe
this development sample and should not become a learned type-routing rule.'''),
    code('''from IPython.display import display,Markdown
lines=['| Type | Product reference errors/words | Owner reference errors/words |',
       '|:---|---:|---:|']
for kind,values in sorted(result['by_type'].items()):
    a,b=[values[label] for label in ARMS]
    lines.append(f"| {kind} | {a['errors']}/{a['reference_words']} | {b['errors']}/{b['reference_words']} |")
for label in ARMS:
    for key in ('takes','errors','reference_words','zero_error_takes'):
        assert sum(value[label][key] for value in result['by_type'].values())==result['converted_counts'][label][key]
display(Markdown('\\n'.join(lines)))
print(json.dumps(result['paired_contrasts']['owner_minus_product'],indent=2))'''),
    md('''### 3. Inspect utterance-level changes without hiding failures

The18rows below average repeated seeds within each utterance. ASR hypotheses stay
in the JSON companion for traceability. A negative change means fewer strict ASR
errors with the owner reference,not automatically better question intention.'''),
    code('''lines=['| ID | Type | Native WER | Product mean WER | Owner mean WER | Change |',
       '|:---|:---|---:|---:|---:|---:|']
for row in result['per_item']:
    a,b=[row['mean_asr_wer'][label] for label in ARMS]
    lines.append(f"| {row['id']} | {row['question_type']} | {row['native_asr_wer']:.3f} | {a:.3f} | {b:.3f} | {b-a:+.3f} |")
assert len(result['per_item'])==18
display(Markdown('\\n'.join(lines)))'''),
    md('''### 4. Compare pitch on identical reliable triples only

Use the exact same(native source,product output,owner output)prompt/seed triples.
Do not compare medians from different valid subsets. Missing estimates are not
zero errors. Native-relative terminal movement is a physical diagnostic,not a
universal rising-pitch target,linguistic-intent classifier or human listening vote.'''),
    code('''pitch=result['matched_terminal_pitch']
assert pitch['possible_triples']==36
assert len(pitch['keys'])==pitch['common_reliable_native_product_owner_triples']
print(json.dumps(pitch,indent=2))
assert not result['naturalness_verified'] and not result['automatic_production_promotion']
assert result['confidence'].startswith('Share with caveats')
print('Descriptive evidence complete; human naturalness and production promotion remain unverified.')'''),
    md('''## Takeaways

Use this evidence to decide whether reference conditioning is a useful research
direction,not to claim an isolated acoustic cause or deploy an ASR-selected voice.
The owner already rejected checkpoint75 for global promotion because all4yes/no
pairs failed the native review. A separately verified speech-BOS training/inference
alignment defect has now been corrected in future training code; it is not a new
trained model. Evaluate that correction in a fresh controlled checkpoint experiment,
keeping reference and replay settings fixed. General-speech and female-voice
regression plus later sealed confirmation remain gates for any future promotion.
Existing private owner recordings and the public serving model stay unchanged.''')]
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    target=root/'reference_control_audit.ipynb'
    if target.exists():raise ValueError('Preserve previous executed notebooks')
    nbf.validate(notebook);nbf.write(notebook,target)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    print(build(parser.parse_args().root))
