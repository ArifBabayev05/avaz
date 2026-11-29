"""Create an inspectable, CPU-only companion for the completed PC lexical guard."""
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parent
target = root / 'checkpoint_pilot_dev_audit_20261020.ipynb'
if target.exists():
    previous = nbf.read(target, as_version=4)
    assert all(c.get('execution_count') is None and not c.get('outputs') for c in previous.cells), 'Preserve executed notebook'
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
md('''# Avaz question checkpoint: development lexical guard
## Goal
Independently recount ASR word errors for initialization versus best-validation
checkpoint 75 on the **24 development texts, seed 0 only**. This checks lexical
regressions, not whether a question sounds human. No confirmation audio is used.
This is an auxiliary PC comparison, separate from the canonical Mac pitch/pause
analysis. Source run: private Colab notebook
https://colab.research.google.com/drive/1mjZsVDpphZIs1KrjDYXwLD3XiPoosrxR?authuser=3.
No product model is changed by this notebook.'''),
md('''## Setup
### 1. Pin the inputs and metric implementation
Use the existing quality-venv, Python 3.12, jiwer 4.0.0 and NumPy. All times
refer to the 2026-10-20 experiment, UTC. Normalization is the existing Avaz text
normalizer used by the PC scorer, checked by source hash. No model inference or
network access is performed here.'''),
code('''from pathlib import Path
import hashlib, json, sys, importlib.metadata
from collections import Counter, defaultdict
import numpy as np
import jiwer
ROOT = Path('/Users/arif/AzCallLocal/question-lab/owner-question-pilot-colab-20261019-v1-readback')
REVIEW = Path('/Users/arif/AzCallLocal/question-lab/question-checkpoint-step75-dev-20261020-s0')
REPO = Path('/Users/arif/Desktop/Projects/AzCall')
sys.path.insert(0, str(REPO/'training/tts'))
sys.path.insert(0, str(REPO/'training/tts/chatterbox'))
from rerank import words
from compare_question_runs import checkpoint_contract
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()
def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
assert importlib.metadata.version('jiwer') == '4.0.0'
print('Local recount versions:', {n: importlib.metadata.version(n) for n in ('jiwer','numpy')})'''),
md('''### 1b. Check training/validation and benchmark separation
Read the exact frozen pilot archive, not an editable working manifest.
Check lexical-text, source-hash and split-group intersections. These are exact
identity/lexical checks, not a claim of zero semantic similarity or unseen speakers.
The full authored benchmark has 240 texts; this pilot probes a frozen 72-text subset.'''),
code('''import tarfile
from mine_question_data import lexical
bundle = Path('/Users/arif/AzCallLocal/question-lab/question-sft-owner-v3/pilot_bundle.tar')
with tarfile.open(bundle) as archive:
    manifest = archive.extractfile('pilot/data/manifest.jsonl').read()
    training_rows = [json.loads(line) for line in manifest.splitlines()]
    benchmark = [json.loads(line) for line in archive.extractfile('pilot/question_eval_v1.jsonl').read().splitlines()]
assert hashlib.sha256(manifest).hexdigest() == json.loads((ROOT/'live-metadata/preflight.json').read_text())['manifest_sha256']
split_rows = {split:[r for r in training_rows if r['split']==split] for split in ('train','val')}
assert len(training_rows)==937 and len(split_rows['train'])==801 and len(split_rows['val'])==136
assert all(len({r['id'] for r in values})==len(values) for values in split_rows.values())
overlap_checks = {}
for name, extract in [('lexical_text',lambda r:lexical(r['text'])),('audio_path',lambda r:r['audio']),
                       ('split_group',lambda r:r.get('split_group')),('source_audio_sha256',lambda r:r.get('source_audio_sha256'))]:
    left={extract(r) for r in split_rows['train'] if extract(r)}
    right={extract(r) for r in split_rows['val'] if extract(r)}
    overlap_checks[name]=len(left & right)
    assert not left & right, name
benchmark_words={lexical(r['text']) for r in benchmark}
assert len(benchmark)==240
for split,values in split_rows.items():
    assert not {lexical(r['text']) for r in values} & benchmark_words, split
data_quality={'manifest_sha256':hashlib.sha256(manifest).hexdigest(),
              'train_clips':801,'validation_clips':136,'full_benchmark_texts':240,
              'train_validation_exact_overlaps':overlap_checks,
              'source_hash_coverage':{split:sum(bool(r.get('source_audio_sha256')) for r in values) for split,values in split_rows.items()},
              'train_benchmark_exact_lexical_overlap':0,'validation_benchmark_exact_lexical_overlap':0,
              'arif_question_clips':{split:sum(r['speaker']=='arif' and r['source']=='question-human-v2' for r in values) for split,values in split_rows.items()}}
print(json.dumps(data_quality,indent=2))'''),
md('''## Steps
### 2. Verify completion, lineage, uniqueness and development-only scope
Refuse a partial result. Check all expected `(text ID, source model)` keys,
waveform hashes, paired texts, ASR identity and frozen checkpoint contract.
The input is 48 takes but only **24 independent text pairs**, not 48 independent
model comparisons. Model weights were not downloaded to the Mac; their retained
cloud-computed hashes are the checkpoint identity evidence.'''),
code('''marker = json.loads((ROOT/'cpu-asr-development-complete.json').read_text())
source = ROOT/'cpu-asr-development.jsonl'
assert marker['completed'] == 48 and marker['output_sha256'] == sha(source)
assert marker['comparison_sha256'] == sha(REVIEW/'comparison.jsonl')
assert marker['asr_assets_sha256']['model.bin'] == '2c1dc7413f3130e5486e1c8f7959882c9de5ebad3352c4ca03cee76579b6ddb3'
for name in ('rerank.py','az_tts_text.py'):
    assert marker['code_sha256'][name] == sha(REPO/'training/tts/chatterbox'/name)
identities = {name: json.loads((ROOT/'evaluation'/name/'run.json').read_text())['identity']
              for name in ('initialization','best_validation')}
roles, contract = checkpoint_contract(identities['initialization'], identities['best_validation'],
    Path('/Users/arif/AzCallLocal/question-lab/question-sft-owner-v3/serving_snapshot.tar'),
    ROOT/'live-metadata/evaluation_plan.json')
rows, expected = read_rows(source), read_rows(REVIEW/'comparison.jsonl')
key = lambda r: (r['id'], r['origin_run'])
assert len(rows) == len(expected) == len({key(r) for r in rows}) == 48
lookup = {key(r):r for r in expected}
assert {key(r) for r in rows} == set(lookup)
for row in rows:
    original = lookup[key(row)]
    assert all(row[k] == v for k,v in original.items())
    assert row['evaluation_role'] == 'development_diagnostic' and row['split'] == 'held_out_eval'
    assert roles[row['id']] == 'development_diagnostic' and row['seed'] == 0
    assert Path(row['audio']).name == row['audio']
    assert sha(REVIEW/row['audio']) == row['audio_sha256']
assert len({r['id'] for r in rows}) == 24
print('Verified 48/48 complete takes, 24 paired development texts, zero confirmation takes.')
print('Paired PC inference versions:', marker['dependencies'])'''),
md('''### 3. Recount word errors independently
WER is `(substitutions + deletions + insertions) / reference word count`.
Micro WER weights by reference words; macro WER weights each text equally.
No rounding is applied before comparing models. Empty hypotheses are retained,
not removed. A small synthetic test checks insertion/deletion accounting.'''),
code('''sample = jiwer.process_words('bir iki üç', 'bir dörd')
assert sample.substitutions + sample.deletions + sample.insertions == 2
pairs = defaultdict(dict)
for row in rows:
    reference, hypothesis = words(row['text']), words(row['hyp'])
    assert reference and reference == row['reference_normalized']
    assert hypothesis == row['hypothesis_normalized']
    counted = jiwer.process_words(reference, hypothesis)
    for field in ('substitutions','deletions','insertions'):
        assert getattr(counted,field) == row[field]
    assert row['reference_words'] == len(reference.split())
    assert abs(counted.wer - row['wer_exact']) < 1e-12
    model = Path(row['origin_run']).name
    assert model in identities and model not in pairs[row['id']]
    pairs[row['id']][model] = row
assert all(set(p)==set(identities) for p in pairs.values())
for pair in pairs.values():
    assert len({r['text'] for r in pair.values()}) == 1
    assert len({r['reference_words'] for r in pair.values()}) == 1
print('Independent exact jiwer recount passed for all 48 takes.')'''),
md('''### 4. Calculate the paired development summary
The bootstrap resamples **texts**, keeping both model takes together.
This is a small diagnostic with one seed, not evidence of population-wide
quality or confirmation performance. All six predefined sentence categories
are retained, including statements as a regression check.'''),
code('''def summarize(items):
    denominator = sum(r['reference_words'] for r in items)
    counts = {field: sum(r[field] for r in items) for field in ('substitutions','deletions','insertions')}
    return {'takes':len(items), 'reference_words':denominator, **counts,
            'word_errors':sum(counts.values()), 'micro_wer':sum(counts.values())/denominator,
            'macro_wer':float(np.mean([r['wer_exact'] for r in items])),
            'zero_error_takes':sum(r['wer_exact']==0 for r in items)}
summary = {name:summarize([p[name] for p in pairs.values()]) for name in identities}
ordered = sorted(pairs)
deltas = np.array([pairs[item]['best_validation']['wer_exact'] - pairs[item]['initialization']['wer_exact'] for item in ordered])
rng = np.random.default_rng(0)
bootstrap = deltas[rng.integers(0,len(deltas),size=(10000,len(deltas)))].mean(axis=1)
paired = {'text_pairs':len(deltas), 'challenger_lower_wer':int((deltas<0).sum()),
          'same_wer':int((deltas==0).sum()), 'challenger_higher_wer':int((deltas>0).sum()),
          'macro_wer_delta_challenger_minus_control':float(deltas.mean()),
          'paired_text_bootstrap_95_percentile_interval':np.quantile(bootstrap,[.025,.975]).tolist(),
          'bootstrap_replicates':10000,'bootstrap_seed':0}
by_type = {kind:{name:summarize([p[name] for p in pairs.values() if p[name]['question_type']==kind])
                       for name in identities}
           for kind in sorted({r['question_type'] for r in rows})}
result = {'scope':'development only, 24 text pairs, seed0, PC CPU int8 ASR',
          'assessment':'share with caveats; lexical guard only, not naturalness approval',
          'models':summary, 'paired':paired, 'by_type':by_type,
          'input_sha256':{'complete':sha(ROOT/'cpu-asr-development-complete.json'),'rows':sha(source),
                          'comparison':sha(REVIEW/'comparison.jsonl')},
          'checkpoint_contract':contract, 'data_quality':data_quality, 'pc_inference_environment':marker['dependencies'],
          'canonical_mac_analysis':'still separate; do not pool PC and Mac scores',
          'naturalness_improvement_proven':False,'automatic_promotion':False}
print(json.dumps({'models':summary,'paired':paired,'by_type':by_type},ensure_ascii=False,indent=2))'''),
md('''## Checks
### 5. Reconcile totals and retain the result
Category totals must reconcile with each model total. Preserve evidence without
silently overwriting a changed analysis. No plots are needed for this small
paired table. Neither ASR nor synthetic pitch thresholds approve deployment.'''),
code('''assert paired['challenger_lower_wer']+paired['same_wer']+paired['challenger_higher_wer']==24
for name,total in summary.items():
    for field in ('takes','reference_words','substitutions','deletions','insertions','word_errors','zero_error_takes'):
        assert sum(group[name][field] for group in by_type.values()) == total[field]
target = ROOT/'pc_development_lexical_summary.json'
if target.exists():
    assert json.loads(target.read_text()) == result, 'Inputs or results changed; preserve prior evidence'
else:
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\\n')
print('Validated summary:',target)
print('Human naturalness review and complete canonical acoustic checks remain pending.')'''),
md('''## Next Steps
Read this diagnostic alongside the separate full Mac analysis of 144 takes per
model. Collect the native blind A/B review without feeding held-out votes into
training. Do not select a production checkpoint from WER alone. If this small
development slice regresses, inspect error types and native listening before
choosing a further training experiment. Keep the 48 confirmation texts separate.
Current source WAVs, original recordings and the public model remain unchanged.''')]
nb.metadata.kernelspec = {'display_name':'Avaz quality Python','language':'python','name':'python3'}
nbf.validate(nb)
nbf.write(nb,target)
print(target)
