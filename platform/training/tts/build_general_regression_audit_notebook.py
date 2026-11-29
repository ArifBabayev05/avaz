"""Generate a reproducible model-free general-regression readiness notebook."""
import argparse
import json
from pathlib import Path
import textwrap

import nbformat as nbf


def build(out):
    repo=Path(__file__).resolve().parents[2]
    protocol={
        'purpose':'Guard general speech before any global T3 promotion',
        'corpus_sha256':'dc2ad4380904d865e53a4ec0a2d55e3577b27ba5f3e04e050d2a3baaf4424e32',
        'items':[f'gvr1-{i:02}' for i in range(1,17)],'seeds':[0,1],
        'initialization_t3_sha256':'62d62c2a9ce5672f8f8830e1e133a4548482f7c68bca51eba311d40c4f5c6868',
        'candidate_t3_sha256':'6e342287c6f0c21c1466ff9960929c41073ef719fa26638449c1eb2b2ee9f95f',
        'voice':'arif-hybrid','planned_takes':64,
        'same_runtime_required':True,'synthesis_executed':False,
        'PC_serving_GPU_forbidden':True,'new_training_forbidden':True,
        'must_remain_frozen':['serving snapshot','normalizer','tokenizer','S3Gen','speaker encoder',
                              'two voice references','sampling and duration retry settings','installed runtime'],
        'analysis':['verify exact64keys and WAVhashes','exact ASR numerator and denominator',
                    'paired text-cluster bootstrap after seed averaging','pace and pauses',
                    'generic F0 and tracker reliability, no rising-question target for statements',
                    'native listening for suspected regressions'],
        'remaining_promotion_gates':['female product-voice regression test',
            'owner native question review and absolute naturalness acceptability',
            'separate question confirmation test after development decision is fixed'],
        'naturalness_verified':False,'automatic_production_promotion':False}
    plan={'items':protocol['items'],'development_ids':protocol['items'],'confirmation_ids':[],
          'purpose':'Separate general-speech regression smoke; question confirmation remains sealed'}
    for name,value in [('protocol.json',protocol),('evaluation_plan.json',plan)]:
        with (out/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md('''# Avaz: general-speech regression input readiness
## Goal
Check that the question-adapted checkpoint can be tested on ordinary statements,
numbers, time expressions, product codes and Azerbaijani phonemes without reusing
training examples. This notebook prepares the guard; it does **not** run TTS,
prove better naturalness or cover the still-required female product voice test.

## Setup
### 1. Use the frozen experiment and task-scoped normalization dependency
The prior question comparison and its48 confirmation texts remain untouched.
`num2words0.5.14` is installed only in a dedicated target directory, not the
quality virtualenv used by the still-running720-take baseline analysis.'''),
    code(textwrap.dedent(f'''
from pathlib import Path
import json,sys
REPO=Path({str(repo)!r})
OUT=Path({str(out)!r})
sys.path.insert(0,'/Users/arif/AzCallLocal/question-lab/general-regression-v1-deps')
sys.path.insert(0,str(REPO/'training/tts'))
from audit_general_regression import audit,sha
CORPUS=REPO/'training/tts/general_regression_v1.jsonl'
PACKAGE=Path('/Users/arif/AzCallLocal/question-lab/question-sft-owner-v3')
PROTOCOL=json.loads((OUT/'protocol.json').read_text())
assert sha(CORPUS)==PROTOCOL['corpus_sha256']
print('Fixed corpus:',16,'statements; future matched synthesis:',64,'takes')
''').strip()),
    md('''## Steps
### 2. Recompute source, role and exact-overlap checks
Use the original frozen serving normalizer, not a later local edit. Check all937
pilot rows and240 question benchmark texts both lexically and after speech
normalization. Exact non-overlap is not proof of semantic independence.'''),
    code('''readiness=audit(CORPUS,PACKAGE)
saved=json.loads((OUT/'readiness.json').read_text())
assert json.loads(json.dumps(readiness,ensure_ascii=False))==saved
assert readiness['statements']==16 and readiness['max_normalized_words']<=14
assert all(value==0 for group in readiness['exact_overlap_counts'].values() for value in group.values())
print(json.dumps({'overlaps':readiness['exact_overlap_counts'],
    'max_normalized_words':readiness['max_normalized_words'],
    'single_chunk_inputs':len(readiness['normalization'])},indent=2))'''),
    md('''### 3. Inspect exactly what the backend will read
Numeric and acronym expansion is visible rather than hidden in a text-length
estimate. All sixteen statements fit the frozen single-chunk probe contract.'''),
    code('''from IPython.display import display,Markdown
lines=['| ID | Spoken input | Words |','|:---|:---|---:|']
for row in readiness['normalization']:
    lines.append(f"| {row['id']} | {row['normalized']} | {row['words']} |")
display(Markdown('\\n'.join(lines)))'''),
    md('''## Checks
### 4. Keep readiness distinct from a passed model-quality gate
64 paired takes are planned, not generated. One same-hardware isolated research
runtime must run the unchanged checkpoint probe sequentially for initialization
and candidate, using the saved evaluation plan and exact model hashes. Never
load a second GPU model on the serving PC. No question confirmation audio is
included. A small statement guard cannot establish universal model quality.'''),
    code('''assert PROTOCOL['planned_takes']==16*2*2==64
assert not PROTOCOL['synthesis_executed'] and not readiness['synthesis_executed']
assert PROTOCOL['initialization_t3_sha256']!=PROTOCOL['candidate_t3_sha256']
assert not PROTOCOL['automatic_production_promotion']
assert 'female product-voice regression test' in PROTOCOL['remaining_promotion_gates']
print(json.dumps({'input_readiness':'passed','audio_generation':'not executed',
    'female_voice_gate':'still required','naturalness_verified':False,
    'automatic_production_promotion':False},indent=2))'''),
    md('''## Next Steps
After the current native-codec diagnosis and owner question feedback identify the
next model decision, schedule the saved64-take statement guard on one isolated
GPU, not the serving PC. Required cloud input is the existing private Avaz source
package and retained checkpoint75; this notebook needs no new owner recordings.
Report strict word errors, pace, pauses and physical F0 cautiously, with repeated
seeds grouped by text. Native listening and the female voice regression gate
remain required. No checkpoint or serving setting changed here.''')]
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    nbf.validate(nb);nbf.write(nb,out/'general_regression_readiness.ipynb')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    build(p.parse_args().out)
