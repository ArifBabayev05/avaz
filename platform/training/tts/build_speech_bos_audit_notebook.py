"""Reproduce the frozen training/inference speech-BOS contract discrepancy."""
import argparse
from pathlib import Path
import textwrap

import nbformat as nbf


def build(out):
    repo=Path(__file__).resolve().parents[2]
    target=out/'speech_bos_contract_audit.ipynb'
    if target.exists():raise ValueError('Preserve existing notebook evidence')
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md('''# Avaz: speech sequence training/inference alignment

## tl;dr

The frozen pilot cached content tokens plus EOS,but its training dataset did not
prepend speech BOS. Installed T3 explicitly expects external special tokens;
inference starts with BOS and forward does not add it. The shifted training loss
therefore omitted direct supervision of the first content token and trained speech
positions one slot earlier than inference. New training defaults to BOS+content+EOS.
This is a verified contract correction,**not proof that question intonation is fixed**.

## Context & Methods

Read the immutable owner-v3 package and a read-only copy of the installed PC T3
source. Parse source with AST,never execute copied model code or load model weights.
Use a model-free contract helper to check target alignment. Existing raw feature
files remain content+EOS and are not rewritten. The earlier checkpoint75 remains
rejected for production based on the completed native-owner review.

### Key Assumptions

Source inspection establishes the BOS contract,not the size or perceptual effect
of the defect. Corrected validation loss adds a target and cannot be compared
numerically with the legacy5.0813 as proof of improvement. A fresh controlled pilot
and native listening are still needed. Training-type counts describe membership,
not measured gradient contributions or exact data-loader draw counts.

## Data
### 1. Verify the exact old source and installed inference contract'''),
    code(textwrap.dedent(f'''
from pathlib import Path
import ast,json,tarfile,hashlib,sys
from collections import Counter
REPO=Path({str(repo)!r});OUT=Path({str(out)!r})
sys.path.insert(0,str(REPO/'training/tts/chatterbox'))
from feature_contract import speech_training_ids,validate_training_sequence_resume
PACKAGE=Path('/Users/arif/AzCallLocal/question-lab/question-sft-owner-v3/pilot_bundle.tar')
METADATA=Path('/Users/arif/AzCallLocal/question-lab/owner-question-pilot-colab-20261019-v1-readback/live-metadata')
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(PACKAGE)=='997272382b1dae8e37f6940ead757bf5ba1f77679610813233fd1d5bff91e5ab'
with tarfile.open(PACKAGE) as archive:
    old_precompute=archive.extractfile('pilot/code/precompute_tokens.py').read().decode()
    old_train=archive.extractfile('pilot/code/train_t3.py').read().decode()
    manifest_raw=archive.extractfile('pilot/data/manifest.jsonl').read()
    rows=[json.loads(line) for line in manifest_raw.splitlines()]
assert hashlib.sha256(manifest_raw).hexdigest()=='e6d0f6c2792c74865646a48219dce76e4682f3146651a5d8abae144f3e21c486'
installed_path=OUT/'installed_t3.py';installed=installed_path.read_text()
def method(source,cls,name):
    tree=ast.parse(source)
    parent=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==cls)
    node=next(node for node in parent.body if isinstance(node,ast.FunctionDef) and node.name==name)
    return ast.get_source_segment(source,node)
old_item=method(old_train,'FeatureDataset','__getitem__')
inference=method(installed,'T3','inference');forward=method(installed,'T3','forward')
prepare=method(installed,'T3','prepare_input_embeds')
assert 'start_speech_token' not in old_precompute and 'start_speech_token' not in old_item
assert 'speech_tokens' in old_precompute and 'stop_token' in old_precompute
assert 'initial_speech_tokens = self.hp.start_speech_token' in inference
assert 'start_speech_token' not in forward and 'start_speech_token' not in prepare
assert 'self.speech_emb(speech_tokens)' in prepare
print('Frozen preprocessing: content+EOS; frozen dataset: no speech BOS.')
print('Installed T3: external special tokens; inference initializes BOS; forward embeds supplied tokens unchanged.')
print('Installed sourceSHA:',sha(installed_path))
''').strip()),
    md('''## Results
### 2. Demonstrate first-token supervision and preserved feature storage

Speech BOS is6561,EOS6562,and content IDs are0..6560 in the installed configuration.
With shifted cross-entropy,new input[BOS,c1,c2,EOS] has targets[c1,c2,EOS]. Legacy
input[c1,c2,EOS] has targets[c2,EOS]. Padding masks remain unchanged; a separate
small PC Torch test covers actual dataset,collation,trainer loss and gradients
without instantiating the500M model. Overlong clips now fail rather than silently
dropping the end of an utterance. Legacy behavior is explicit for reproduction.'''),
    code('''raw=[12,42,6562]
legacy=speech_training_ids(raw,start_token=6561,stop_token=6562,max_len=850,recipe='legacy-no-bos')
fixed=speech_training_ids(raw,start_token=6561,stop_token=6562,max_len=850)
assert raw==[12,42,6562] and fixed==[6561,12,42,6562]
assert legacy[1:]==[42,6562] and fixed[1:]==raw
print({'cache_unchanged':raw,'old_targets':legacy[1:],'new_targets':fixed[1:]})
try:speech_training_ids([6561,12,6562],start_token=6561,stop_token=6562,max_len=850)
except ValueError:print('Already-prefixed features rejected, preventing double BOS.')
else:raise AssertionError('Double BOS must fail')
assert max(row['duration'] for row in rows)==14.995
print('Longest package audio14.995s; duration is only a budget check,not an exact feature-token count.')'''),
    md('''### 3. Check available question supervision,without claiming a cause

The actual pilot command uses owner oversampling3 and human-prosody source4,
composing multiplicatively. Three distinct owner yes/no recordings are in training;
repeating them does not create more independent intonation examples. One human
metadata-labelledYN example ends with“harda?”,so this small per-type count warrants
future label review. No metadata is silently relabelled and no held-out vote is
turned into training data. Type metadata did not condition the old model directly.'''),
    code('''command=json.loads((METADATA/'training_command.json').read_text())
assert command[command.index('--oversample')+1]=='arif=3'
assert command[command.index('--oversample-source')+1]=='question-human-v2=4'
assert '--speech-sequence-recipe' not in command
train=[row for row in rows if row['split']=='train']
weight=lambda row:(3 if row['speaker']=='arif' else 1)*(4 if row['source']=='question-human-v2' else 1)
weighted_total=sum(map(weight,train))
assert weighted_total==json.loads((METADATA/'preflight.json').read_text())['weighted_train_examples']==1239
questions=[row for row in train if row['source']=='question-human-v2']
unique=Counter(row.get('human_question_type','UNKNOWN') for row in questions)
weighted={kind:sum(weight(row) for row in questions if row.get('human_question_type','UNKNOWN')==kind) for kind in unique}
owner_yn=[row for row in questions if row['speaker']=='arif' and row.get('human_question_type')=='Q_YN']
assert len(owner_yn)==3 and sum(map(weight,owner_yn))==36
print(json.dumps({'raw_train_clips':len(train),'weighted_train_memberships':weighted_total,
    'human_type_unique':dict(unique),'human_type_weighted':weighted,
    'distinct_owner_yn':3,'owner_yn_weighted_memberships':36},indent=2))'''),
    md('''### 4. Save the verified finding and freeze the next experimental scope

Train a fresh candidate from the same initialization,with the same937-row split,
sampling,independent conditioning and replay weights. Change BOS supervision only
first,not reference choice,loss weighting and upstream foundation simultaneously.
Keep cached raw features immutable and choose a fresh output directory. The helper
rejects automatic continuation of legacy runs under the new alignment. An optional
legacy-no-bos recipe exists solely for exact historical reproduction.'''),
    code('''result={'finding':'Frozen fine-tuning omitted external speech BOS expected by installed T3 inference',
    'frozen_package_sha256':sha(PACKAGE),'installed_t3_source_sha256':sha(installed_path),
    'archived_precompute_sha256':hashlib.sha256(old_precompute.encode()).hexdigest(),
    'archived_train_sha256':hashlib.sha256(old_train.encode()).hexdigest(),
    'new_train_sha256':sha(REPO/'training/tts/chatterbox/train_t3.py'),
    'new_contract_sha256':sha(REPO/'training/tts/chatterbox/feature_contract.py'),
    'old_shifted_targets':legacy[1:],'new_shifted_targets':fixed[1:],
    'new_default':'bos-v1','legacy_reproduction':'legacy-no-bos',
    'cached_feature_format_changed':False,'weighted_memberships':1239,'distinct_owner_training_YN':3,
    'new_model_training_executed':False,'production_changed':False,
    'intonation_cause_proven':False,'naturalness_improvement_proven':False,
    'automatic_production_promotion':False,
    'next':'Controlled fresh BOS-only pilot on isolatedGPU,then fixed development listening/regression gates;confirmation remains sealed.'}
target=OUT/'speech_bos_contract_finding.json'
if target.exists():assert json.loads(target.read_text())==result
else:
    with target.open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
print('Saved verified contract evidence:',target)'''),
    md('''## Takeaways

The first verified implementation change is sequence alignment,not an arbitrary
pitch boost or an ASR reward. It restores the BOS-to-first-speech-token training
transition and matches inference positions. It may or may not improve the owner's
question perception; only a controlled synthesized comparison can establish that.
Do not reinterpret the previously rejected checkpoint as fixed. Separate small
data support from a proved cause,and keep the72-take reference diagnostic separate
from any new T3 checkpoint comparison. No serving model changed in this notebook.''')]
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    nbf.validate(notebook);nbf.write(notebook,target)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    print(build(parser.parse_args().out))
