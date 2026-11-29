"""Complete18-source paired acoustic-reference audit; never scores moving journals."""
import argparse
from collections import Counter
import importlib.metadata as metadata
import json
from pathlib import Path

import jiwer
import numpy as np

from compare_native_codec import cluster_delta,counts,median_or_none
from question_codec_pc_audit import verified_summary
from question_lab import HERE,digest,read_jsonl
from rerank import words


ARMS=('existing_product_clean_reference','independent_owner_oq07_reference')


def matched_terminal_pitch(summaries):
    """Compare absolute terminal errors on the exact same reliable triples only."""
    indexed={label:{(p['prompt_id'],p['repeat']):p for p in s['pairs']} for label,s in summaries.items()}
    assert set(indexed[ARMS[0]])==set(indexed[ARMS[1]])
    keys=[key for key in sorted(indexed[ARMS[0]])
          if all(indexed[label][key]['terminal_pitch_both_reliable'] for label in ARMS)]
    values={label:[abs(indexed[label][key]['codec_terminal_delta_st']-
                      indexed[label][key]['native_terminal_delta_st']) for key in keys] for label in ARMS}
    differences=[b-a for a,b in zip(values[ARMS[0]],values[ARMS[1]])]
    return {'common_reliable_native_product_owner_triples':len(keys),'possible_triples':len(indexed[ARMS[0]]),
        'keys':[list(key) for key in keys],
        'median_abs_terminal_error_st':{label:median_or_none(value) for label,value in values.items()},
        'median_paired_abs_error_change_owner_minus_product_st':median_or_none(differences),
        'interpretation':'Physical pitch diagnostic on a selected reliable subset, not a naturalness or linguistic-intent score'}


def compare(root):
    protocol=json.loads((root/'protocol.json').read_text())
    completed=json.loads((root/'audit/complete.json').read_text())
    matched=json.loads((root/'conversions/matched_complete.json').read_text())
    assert protocol['arms']==list(ARMS) and protocol['planned_converted_takes']==72
    assert completed['converted_takes']==matched['completed']==72
    assert completed['native_utterances']==18 and completed['lexical_bootstrap_families']==15
    assert completed['protocol_sha256']==digest(root/'protocol.json')
    identity=matched['identity']
    assert identity['runtime']['protocol_sha256']==digest(root/'protocol.json')
    assert identity['items']==protocol['evaluation_ids'] and identity['seeds']==[0,1]
    assert identity['device']=='cuda' and identity['T3_bypassed'] and identity['cfm_steps']==10
    assert not identity['eligible_for_training']
    summaries={label:verified_summary(root,label) for label in ARMS}
    configs={label:json.loads((root/'audit'/label/'analysis_config.json').read_text()) for label in ARMS}
    for label in ARMS:
        assert digest(root/'audit'/label/'summary.json')==completed['summaries_sha256'][label]
        assert summaries[label]['source_utterances']==18 and summaries[label]['converted_takes']==36
    for key in ('asr_assets_sha256','dependencies','code_sha256','asr',
                'normalizer_optional_assets_sha256','normalizer_env'):
        assert configs[ARMS[0]][key]==configs[ARMS[1]][key],f'Unmatched ASR control:{key}'
    for name in ('rerank.py','az_tts_text.py','spoken_lexicon.tsv'):
        assert digest(HERE/'chatterbox'/name)==configs[ARMS[0]]['code_sha256'][name]
    assert metadata.version('jiwer')==configs[ARMS[0]]['dependencies']['jiwer']
    assert metadata.version('num2words')=='0.5.14'
    manifest=read_jsonl(root/'native_manifest.jsonl');source={r['prompt_id']:r for r in manifest}
    assert len(source)==len(manifest)==20 and digest(root/'native_manifest.jsonl')==protocol['source_manifest_sha256']
    assert set(protocol['evaluation_ids'])==set(source)-{'oq-07','oq-08'}
    native={};converted={};measurements={};conversion_indices={}
    for label in ARMS:
        rows=read_jsonl(root/'audit'/label/'measurements.jsonl');measurements[label]=rows
        assert len(rows)==54 and {r['prompt_id'] for r in rows}==set(protocol['evaluation_ids'])
        conversion_indices[label]={(r['prompt_id'],r['repeat']):r
            for r in read_jsonl(root/'conversions'/label/'conversions.jsonl')}
        assert len(conversion_indices[label])==36
        native[label]={r['prompt_id']:r for r in rows if r['kind']=='native'}
        converted[label]={(r['prompt_id'],r['repeat']):r for r in rows if r['kind']=='codec'}
        assert len(native[label])==18 and len(converted[label])==36
        assert set(converted[label])=={(item,i) for item in protocol['evaluation_ids'] for i in (0,1)}
        for row in rows:
            original=source[row['prompt_id']]
            assert row['text']==original['text'] and row['question_type']==original['question_type']
            exact=jiwer.process_words(words(row['text']),words(row['hypothesis']))
            assert exact.substitutions+exact.deletions+exact.insertions==row['word_errors']
            assert exact.hits+exact.substitutions+exact.deletions==row['reference_words']
            assert abs(exact.wer-row['asr_wer'])<1e-12
            if row['kind']=='codec':
                synthesis=conversion_indices[label][row['prompt_id'],row['repeat']]
                assert synthesis['reference']==label and synthesis['seed']==identity['seeds'][row['repeat']]
                assert synthesis['source_sha256']==original['audio_sha256']
    # Duplicated native speech is a control check, not twice the source population.
    for item,row in native[ARMS[0]].items():
        other=native[ARMS[1]][item]
        for key in ('hypothesis','word_errors','reference_words','audio_sha256','contour'):
            assert row[key]==other[key],f'Native reproducibility failed:{item}:{key}'
    for key,row in conversion_indices[ARMS[0]].items():
        assert row['content_tokens_sha256']==conversion_indices[ARMS[1]][key]['content_tokens_sha256']
    families={item:words(row['text']) for item,row in native[ARMS[0]].items()}
    assert len(set(families.values()))==15
    for excluded in ('oq-07','oq-08'):assert words(source[excluded]['text']) not in families.values()
    groups={label:{item:[converted[label][item,i]['asr_wer'] for i in (0,1)] for item in families}
            for label in ARMS}
    contrasts={label+'_minus_native':cluster_delta(
        {item:[row['asr_wer']] for item,row in native[label].items()},groups[label],families=families)
        for label in ARMS}
    contrasts['owner_minus_product']=cluster_delta(groups[ARMS[0]],groups[ARMS[1]],families=families)
    categories=sorted({row['question_type'] for row in native[ARMS[0]].values()})
    categories_counts={kind:{label:counts([row for row in converted[label].values() if row['question_type']==kind])
        for label in ARMS} for kind in categories}
    per_item=[]
    for item in sorted(families):
        row=source[item]
        per_item.append({'id':item,'text':row['text'],'question_type':row['question_type'],
            'native_hypothesis':native[ARMS[0]][item]['hypothesis'],
            'native_asr_wer':native[ARMS[0]][item]['asr_wer'],
            'arm_hypotheses':{label:[converted[label][item,i]['hypothesis'] for i in (0,1)] for label in ARMS},
            'mean_asr_wer':{label:float(np.mean(groups[label][item])) for label in ARMS},
            'delta_owner_minus_product':float(np.mean(groups[ARMS[1]][item])-np.mean(groups[ARMS[0]][item]))})
    paths=[root/'protocol.json',root/'audit/complete.json',root/'conversions/matched_complete.json']
    paths.extend(root/'audit'/label/name for label in ARMS for name in ('measurements.jsonl','analysis_config.json'))
    return {'scope':'Complete preregistered18-source/72-conversion independent-reference acoustic control',
        'native_counts':counts(list(native[ARMS[0]].values())),
        'converted_counts':{label:counts(list(converted[label].values())) for label in ARMS},
        'native_reproducibility':'All18 repeated native ASR and pitch results identical across arms;18 sources not36',
        'paired_contrasts':contrasts,'by_type':categories_counts,'per_item':per_item,
        'question_type_sources':dict(Counter(r['question_type'] for r in native[ARMS[0]].values())),
        'matched_terminal_pitch':matched_terminal_pitch(summaries),
        'inputs_sha256':{str(p.relative_to(root)):digest(p) for p in paths},
        'comparison_code_sha256':digest(Path(__file__)),
        'bootstrap_helper_sha256':digest(HERE/'compare_native_codec.py'),
        'confidence':'Share with caveats: diagnostic development evidence only',
        'naturalness_verified':False,'automatic_production_promotion':False,
        'caveats':['Reference duration,bandwidth,recording conditions and possibly latent noise shape change jointly.',
            'One replacement reference and18 development recordings do not prove general model quality.',
            'ASR error reduction is not native question intent or naturalness approval.',
            'Pitch-tracker availability and a matched reliable subset do not prove all-utterance intonation.',
            'Only within-run same-PC-ASR comparisons; never pool old CPU/GPU or differing ASR environments.',
            'No T3 model,training,public voice publication or serving change is part of this diagnostic.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();report=compare(args.root)
    with args.out.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k not in ('per_item','inputs_sha256','caveats')},indent=2))
