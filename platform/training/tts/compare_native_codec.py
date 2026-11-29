"""Complete, seed-matched reference comparison for the native codec diagnostic.

No ASR, TTS or training is run here. Strict transcript errors are independently
recounted. Native utterances, not repeated seeds, form the bootstrap clusters.
"""
import argparse
from collections import Counter
import importlib.metadata as metadata
import json
from pathlib import Path

import jiwer
import numpy as np

from question_codec_pc_audit import verified_summary
from question_lab import HERE,digest,read_jsonl
from rerank import words


def cluster_delta(left,right,replicates=10000,seed=0,families=None):
    if not left or set(left)!=set(right):raise ValueError('Need identical nonempty utterance clusters')
    items=sorted(left)
    delta=np.array([float(np.mean(right[k]))-float(np.mean(left[k])) for k in items])
    if not np.isfinite(delta).all():raise ValueError('Nonfinite ASR contrast')
    rng=np.random.default_rng(seed)
    if families is None:families={k:k for k in items}
    if set(families)!=set(items):raise ValueError('Family assignment must cover every utterance exactly')
    groups=sorted(set(families.values()))
    members=[np.array([i for i,k in enumerate(items) if families[k]==group]) for group in groups]
    totals=np.array([delta[index].sum() for index in members]);sizes=np.array([len(index) for index in members])
    draws=rng.integers(0,len(groups),size=(replicates,len(groups)))
    # Resample whole lexical families, preserving their one/two utterance sizes.
    # The estimand remains the utterance-weighted macro contrast, not an unweighted
    # mean of family means or a false forty-independent-seed confidence interval.
    boot=totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return {'text_clusters':len(delta),'macro_delta_right_minus_left':float(delta.mean()),
        'percentile95':np.quantile(boot,[.025,.975]).tolist(),'replicates':replicates,'seed':seed,
        'seeds_averaged_before_resampling':True,'bootstrap_clusters':len(groups),
        'cluster_unit':'normalized_lexical_family' if len(groups)!=len(items) else 'source_utterance',
        'utterances_per_cluster':sizes.tolist()}


def counts(rows):
    errors=sum(r['word_errors'] for r in rows);n=sum(r['reference_words'] for r in rows)
    if not rows or n<=0:raise ValueError('Empty or wordless measurement cohort')
    return {'takes':len(rows),'errors':errors,'reference_words':n,'micro_asr_wer':errors/n,
        'macro_asr_wer':float(np.mean([r['asr_wer'] for r in rows])),
        'zero_error_takes':sum(r['word_errors']==0 for r in rows)}


def median_or_none(values):return float(np.median(values)) if values else None


def compare(root):
    complete=json.loads((root/'audit/complete.json').read_text())
    assert complete['converted_takes']==80 and complete['native_utterances']==20
    matched=json.loads((root/'conversions/matched_complete.json').read_text())
    assert matched['completed']==80 and matched['identity']['T3_bypassed']
    assert matched['identity']['device']=='cuda' and matched['identity']['cfm_steps']==10
    summaries={label:verified_summary(root,label) for label in ('original','clean')}
    configs={label:json.loads((root/'audit'/label/'analysis_config.json').read_text()) for label in summaries}
    for label in summaries:
        assert complete['summaries_sha256'][label]==digest(root/'audit'/label/'summary.json')
        assert summaries[label]['source_utterances']==20 and summaries[label]['converted_takes']==40
    for key in ('asr_assets_sha256','dependencies','code_sha256','asr',
                'normalizer_optional_assets_sha256','normalizer_env'):
        assert configs['original'][key]==configs['clean'][key],f'ASR/control mismatch: {key}'
    for filename in ('rerank.py','az_tts_text.py','spoken_lexicon.tsv'):
        assert digest(HERE/'chatterbox'/filename)==configs['original']['code_sha256'][filename]
    assert metadata.version('jiwer')==configs['original']['dependencies']['jiwer']
    # num2words0.5.14 was independently read from the PC before the audit.
    # Scope this local recount dependency to the research target, not live serving.
    assert metadata.version('num2words')=='0.5.14'
    measurements={label:read_jsonl(root/'audit'/label/'measurements.jsonl') for label in summaries}
    natives={};converted={};indices={}
    for label,rows in measurements.items():
        for row in rows:
            exact=jiwer.process_words(words(row['text']),words(row['hypothesis']))
            assert (exact.substitutions+exact.deletions+exact.insertions)==row['word_errors']
            assert (exact.hits+exact.substitutions+exact.deletions)==row['reference_words']
            assert abs(exact.wer-row['asr_wer'])<1e-12
        natives[label]={r['prompt_id']:r for r in rows if r['kind']=='native'}
        indices[label]={(r['prompt_id'],r['repeat']):r for r in rows if r['kind']=='codec'}
        assert len(natives[label])==20 and len(indices[label])==40
        converted[label]={item:[indices[label][item,repeat] for repeat in (0,1)] for item in natives[label]}
    assert set(indices['original'])==set(indices['clean'])
    native_asr_differences=[item for item in natives['original'] if any(
        natives['original'][item][k]!=natives['clean'][item][k]
        for k in ('text','hypothesis','word_errors','reference_words','audio_sha256'))]
    native_pitch_differences=[item for item in natives['original']
        if natives['original'][item]['contour']!=natives['clean'][item]['contour']]
    families={item:words(row['text']) for item,row in natives['original'].items()}
    assert len(set(families.values()))==16,'Expected four statement/question minimal-pair families'
    contrasts={}
    for label in summaries:
        contrasts[label+'_minus_native']=cluster_delta(
            {k:[r['asr_wer']] for k,r in natives[label].items()},
            {k:[r['asr_wer'] for r in group] for k,group in converted[label].items()},families=families)
    contrasts['clean_minus_original']=cluster_delta(
        {k:[r['asr_wer'] for r in group] for k,group in converted['original'].items()},
        {k:[r['asr_wer'] for r in group] for k,group in converted['clean'].items()},families=families)
    pitch={}
    for label,s in summaries.items():
        pairs=s['pairs'];valid=[r for r in pairs if r['terminal_pitch_both_reliable']]
        pitch[label]={'both_terminal_reliable_pairs':len(valid),'possible_pairs':40,
            'median_terminal_movement_abs_difference_st':median_or_none([
                abs(r['codec_terminal_delta_st']-r['native_terminal_delta_st']) for r in valid]),
            'median_crosschecked_shape_correlation':median_or_none([
                r['pitch_correlation'] for r in pairs if r['pitch_correlation'] is not None]),
            'shape_correlation_available_pairs':sum(r['pitch_correlation'] is not None for r in pairs),
            'median_duration_ratio':s['median_duration_ratio']}
    categories=sorted({r['question_type'] for r in natives['original'].values()})
    category_counts={kind:{label:counts([r for group in converted[label].values() for r in group
                                       if r['question_type']==kind]) for label in summaries} for kind in categories}
    return {'scope':'Complete20-source/80-conversion paired reference diagnostic, T3 bypassed',
        'native_counts':{label:counts(list(natives[label].values())) for label in summaries},
        'converted_counts':{label:counts([r for group in converted[label].values() for r in group]) for label in summaries},
        'native_reproducibility':{'asr_differing_items':native_asr_differences,'pitch_differing_items':native_pitch_differences,
            'independent_native_utterances':20,'not_40_independent_sources':True},
        'paired_contrasts':contrasts,'category_counts':category_counts,'pitch':pitch,
        'question_type_sources':dict(Counter(r['question_type'] for r in natives['original'].values())),
        'inputs_sha256':{str(p.relative_to(root)):digest(p) for p in [root/'audit/complete.json',
            root/'conversions/matched_complete.json',*[root/'audit'/label/'measurements.jsonl' for label in summaries],
            *[root/'audit'/label/'analysis_config.json' for label in summaries]]},
        'comparison_code_sha256':digest(Path(__file__)),
        'confidence':'Share with caveats: descriptive ASR and physical-pitch diagnostics only',
        'naturalness_verified':False,'automatic_production_promotion':False,
        'caveats':['This jointly tests tokenizer, acoustic reconstruction and reference conditioning, not S3Gen alone.',
            'Equal requested seeds do not imply identical flow-noise tensors for references with different lengths.',
            'ASR spelling and colloquial suffix errors can differ from human perceived intelligibility.',
            'Missing or disagreeing pitch is uncertainty, not a naturalness failure.',
            'Only20 native utterances and2 repeated seeds; do not generalize to all Azerbaijani speech.',
            'Four statement/question pairs share words; primary uncertainty clusters16lexical families, not20independent texts.',
            'No CPU/GPU synthesis runs or different-ASR-environment scores are pooled.',
            'No T3 checkpoint or public serving change follows from this diagnostic.']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report=compare(a.root)
    with a.out.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k not in ('category_counts','inputs_sha256','caveats')},indent=2))
