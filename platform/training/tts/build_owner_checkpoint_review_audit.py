"""Audit one completed native-owner checkpoint review without training on it."""
import argparse
import json
from pathlib import Path
import textwrap

import nbformat as nbf


def build(run,votes,out):
    if out.exists():raise ValueError('Preserve previous audit artifacts')
    repo=Path(__file__).resolve().parents[2]
    out.mkdir(parents=True)
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md('''# Avaz: owner checkpoint75 blind review,20 October2026

## tl;dr

All24 development comparisons were reviewed: checkpoint75 was preferred9 times,
initialization5 times, one tie, and9 pairs were marked neither. All four yes/no
question pairs were neither; three of four echo-question pairs were neither.
Checkpoint75 therefore does not pass the requested question-naturalness gate and
will not replace production. A relative preference is not absolute acceptability.

## Context & Methods

One native owner,24 authored development texts,seed0 only, randomized A/B order.
Four items each: yes/no,WH,alternative,tag,echo and ordinary statement. The export
is from10:16:20UTC on20October2026. Preserve notes verbatim and resolve the chosen
file through source provenance, never by counting screen labels A/B as models.
Audio and notes stay private. No new ASR, model inference or training occurs here.

### Key Assumptions

The local page required both recordings to finish before enabling each choice,
but the export is not signed listening-attention telemetry. One review/seed and
four texts per type do not establish general model quality. Choosing a preferred
take does not certify either take as production-ready. Neither is an explicit
pair-level failure, not proof of one identical defect in both recordings.

## Data

### 1. Verify exact review identity, full coverage and immutable audio

Check export/run/review hashes, page case metadata, random order, selected filename
and all48 reviewed WAV hashes. Retain held-out/evaluation-only roles.'''),
    code(textwrap.dedent(f'''
from pathlib import Path
import sys,json
from collections import Counter,defaultdict
sys.path.insert(0,{str(repo/'training/tts')!r})
from import_question_votes import validate
import import_question_votes as vote_importer
from question_lab import digest,read_jsonl
RUN=Path({str(run)!r});VOTES=Path({str(votes)!r});OUT=Path({str(out)!r})
export=json.loads(VOTES.read_text())
verified=validate(RUN,export)
assert verified['summary']['n']==verified['summary']['expected_review_cases']==24
assert not verified['summary']['missing_review_case_ids']
assert verified['summary']['review_identity_verified']
assert verified['summary']['identical_audio_pairs']==0
assert all(v['evaluation_role']=='development_diagnostic' and not v['eligible_for_training']
           for v in verified['votes'])
print('24/24 unique development votes;48 reviewed audio hashes and exact review identity passed.')
''').strip()),
    md('''## Results

### 2. Resolve randomized A/B choices to actual checkpoint provenance

Recheck the two original synthesis-run identities and every copied take's original
audio hash. Only the reviewed seed0 development WAVs are opened. Do not inspect
confirmation-quality outputs. Display every outcome so nine neither votes cannot
disappear behind a win rate computed only on the14 decisive choices.'''),
    code('''from IPython.display import display,Markdown
config=json.loads((RUN/'run.json').read_text())
sources=config['sources'];source_names={'control':'initialization','challenger':'best_validation'}
source_paths={}
for role,expected_name in source_names.items():
    source=sources[role];path=Path(source['path'])
    assert path.name==expected_name and digest(path/'run.json')==source['run_sha256']
    assert json.loads((path/'run.json').read_text())['identity']==source['identity']
    source_paths[str(path)]=expected_name
takes={r['audio']:r for r in read_jsonl(RUN/'comparison.jsonl')}
for row in takes.values():
    assert row['seed']==0 and row['origin_run'] in source_paths
    assert digest(Path(row['origin_run'])/row['origin_audio'])==row['audio_sha256']
totals=Counter();by_type=defaultdict(Counter);resolved=[]
for vote in verified['votes']:
    selected=vote['chosen_file']
    outcome=source_paths[takes[selected]['origin_run']] if selected else vote['choice']
    totals[outcome]+=1;by_type[vote['question_type']][outcome]+=1
    resolved.append({**vote,'model_outcome':outcome})
assert totals==Counter(best_validation=9,initialization=5,tie=1,neither=9)
assert sum(totals.values())==24
columns=['best_validation','initialization','tie','neither']
lines=['| Type | Checkpoint75 preferred | Initialization preferred | Tie | Neither |',
       '|:---|---:|---:|---:|---:|']
for kind in sorted(by_type):
    assert sum(by_type[kind].values())==4
    lines.append('| '+kind+' | '+' | '.join(str(by_type[kind][c]) for c in columns)+' |')
lines.append('| Total | '+' | '.join(str(totals[c]) for c in columns)+' |')
display(Markdown('\\n'.join(lines)))
print('Candidate preferred9/24 overall;9/14 decisive. Neither9/24, not removed from interpretation.')'''),
    md('''### 3. Preserve linguistic failures independently of relative preference

The first three yes/no notes explicitly say both versions lack question intonation.
The fourth describes a trade-off: one has question intonation while the other is
more natural. It is not correct to claim all eight takes lacked question intonation.
The tag note describes “elə deyil” sounding like negation instead of a confirmation
question. Three echo pairs were described as declarative. The “modemdə” accent
note does not explicitly name A or B, so it is not assigned to a specific model.
No sentiment heuristic converts any note into an approved training sample.'''),
    code('''notes=[{'id':v['id'],'type':v['question_type'],'model_outcome':v['model_outcome'],
        'note_verbatim':v['note']} for v in resolved if v.get('note')]
assert len(notes)==10
assert by_type['Q_YN']['neither']==4 and by_type['Q_ECHO']['neither']==3
for note in notes:print(note['id'],note['type'],':',note['note_verbatim'])
print('Training pairs created:',verified['summary']['training_pairs_created'])
assert verified['summary']['training_pairs_created']==0
assert all(v['absolute_quality_approved'] is None for v in resolved)'''),
    md('''### 4. Record the development decision without spending confirmation data

The separate automatic report covered both seeds,48 takes/model, with20/196 versus
17/196 strict ASR errors and a macro-difference interval spanning zero. It was not
a naturalness approval. The human review here uses24 seed0 pairs only; those are
different denominators. Native yes/no failures now make checkpoint75 unsuitable
for global promotion. Do not use a WH-only routing rule fitted to these four cases.
Keep all48 question-confirmation texts sealed for a future development decision.'''),
    code('''decision={'scope':'one completed owner review,24development pairs,seed0',
    'source_votes_sha256':digest(VOTES),'source_run_sha256':digest(RUN/'run.json'),
    'review_sha256':export['review_sha256'],'exported_at_utc':export['exported_at'],
    'importer_sha256':digest(Path(vote_importer.__file__)),
    'totals':dict(totals),'by_type':{k:dict(v) for k,v in by_type.items()},
    'notes_verbatim':notes,'resolved_votes':resolved,
    'development_decision':'reject_current_checkpoint75_for_global_production_promotion',
    'reason':'All4yes/no pairs and3/4echo pairs markedneither; relative preference does not meet native question-naturalness objective.',
    'confirmation_quality_inspected':False,'training_pairs_created':0,
    'naturalness_improvement_proven':False,'production_changed':False,
    'confidence':'Share with caveats: verified owner feedback on a small development probe',
    'next':'Continue preregistered72-take independent-reference acoustic control; no immediate extra owner recording requested. Keep rejectedcheckpoint private and production unchanged.'}
target=OUT/'owner-review-decision.json'
if target.exists():assert json.loads(target.read_text())==decision
else:
    with target.open('x') as stream:json.dump(decision,stream,ensure_ascii=False,indent=2)
print('Saved:',target)
print('Decision:',decision['development_decision'])'''),
    md('''## Takeaways

Checkpoint75 has some relative preferences, especially these WH and statement
examples, but it does not solve yes/no question intention. Preserve the good and
bad feedback as evaluation evidence, not new DPO pairs. Prioritize the controlled
acoustic/reference test to distinguish reconstruction robustness from T3 behavior.
Later training must preserve both linguistic question intent and general speech;
neither ASR alone nor a final rising-pitch target is an adequate success criterion.
Ordinary-speech and female-voice regression remain promotion gates for future
candidates. The current rejected candidate need not consume the confirmation set.''')]
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    nbf.validate(notebook);target=out/'owner_checkpoint75_review.ipynb';nbf.write(notebook,target)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','votes','out'):parser.add_argument('--'+name,type=Path,required=True)
    print(build(**vars(parser.parse_args())))
