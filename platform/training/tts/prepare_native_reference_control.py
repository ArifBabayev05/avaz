"""Pre-register a private reference-replacement control without running a model."""
import argparse
import json
from pathlib import Path

import soundfile as sf

from question_lab import digest,read_jsonl
from rerank import words


def choose_reference(rows,audio_root):
    statements=[r for r in rows if r['question_type']=='DECL']
    if not statements:raise ValueError('Need a neutral statement reference')
    # Deliberately never reads ASR, pitch, checkpoint or owner-preference results.
    # Longest available declarative clip, with stable ID tie-break, is fixed now.
    reference=min(statements,key=lambda r:(-sf.info(audio_root/r['audio']).duration,r['prompt_id']))
    family=words(reference['text'])
    excluded=[r['prompt_id'] for r in rows if words(r['text'])==family]
    evaluation=[r for r in rows if r['prompt_id'] not in excluded]
    if not evaluation or any(words(r['text'])==family for r in evaluation):
        raise ValueError('Reference lexical family leaked into evaluation')
    return reference,excluded,evaluation


def prepare(root,out):
    if out.exists():raise ValueError('Use a fresh immutable protocol directory')
    rows=read_jsonl(root/'native_manifest.jsonl')
    assert len(rows)==20 and len({r['prompt_id'] for r in rows})==20
    for row in rows:
        assert row['consent'] is True and row['eligible_for_training'] is False
        assert row['consent_scope']=='Avaz model training and internal evaluation; no public voice publication'
        assert digest(root/'native_sources'/row['audio'])==row['audio_sha256']
    reference,excluded,evaluation=choose_reference(rows,root/'native_sources')
    assert reference['prompt_id']=='oq-07' and set(excluded)=={'oq-07','oq-08'}
    assert len(evaluation)==18 and len({words(r['text']) for r in evaluation})==15
    # Four minimal-pair families existed; removing one leaves15 families, not14.
    complete=json.loads((root/'conversions/matched_complete.json').read_text())
    source=json.loads((root/'paired-reference-summary.json').read_text())
    assert complete['completed']==80 and source['native_reproducibility']['asr_differing_items']==[]
    identity=complete['identity']
    assets=identity['assets_sha256']
    protocol={
        'purpose':'Test independent approved owner-reference replacement in the T3-free acoustic path',
        'status':'preregistered_not_executed','created_after_diagnostic':digest(root/'paired-reference-summary.json'),
        'source_manifest_sha256':digest(root/'native_manifest.jsonl'),
        'reference_selection_rule':'Longest neutral DECL recording by WAV duration, stable prompt ID tie-break; no ASR/pitch/preference outcome used',
        'independent_reference':{'prompt_id':reference['prompt_id'],'audio':reference['audio'],
            'sha256':reference['audio_sha256'],'duration_s':sf.info(root/'native_sources'/reference['audio']).duration,
            'sample_rate':16000,'public_publication_allowed':False},
        'exclude_whole_reference_lexical_family':excluded,
        'evaluation_ids':[r['prompt_id'] for r in evaluation],
        'native_utterances':18,'lexical_bootstrap_families':15,'seeds':[0,1],
        'arms':['existing_product_clean_reference','independent_owner_oq07_reference'],
        'planned_converted_takes':72,'cfm_steps':10,'T3_bypassed':True,
        'frozen_acoustic_and_product_assets_sha256':assets,
        'runtime_requirement':'One isolated Colab L4, same installed stack and assets for both arms; record installed source/package SHA before rendering',
        'expected_stack_from_completed_run':identity['runtime'],
        'resource_policy':{'serving_PC_GPU_forbidden':True,'new_purchase_allowed':False,
            'release_research_GPU_after_verified_private_backup':True},
        'analysis_preregistered':['verify72completekeys,source/token/seed/WAVhashes',
            'same PC ASR stack and strict word-error recount for both arms',
            'average2seeds per utterance then bootstrap15lexical families10000times,seed0',
            'report both microWER and utterance-macro contrast with percentile95interval',
            'report screened pitch availability and native-relative contour retention, not rising-F0-as-quality',
            'no ASR reward training, outcome-based reference search or automatic winner promotion'],
        'limitations':['Reference replacement also changes recording conditions, duration and bandwidth; not an isolated denoising or decoder effect.',
            'Equal requested seeds do not imply equal flow-noise shapes for different reference lengths.',
            'Single new reference and18 development utterances cannot establish universal quality.',
            'ASR/pitch do not establish native acceptability; owner checkpoint review remains independent.'],
        'eligible_for_training':False,'consent_scope':reference['consent_scope'],
        'synthesis_executed':False,'naturalness_verified':False,'automatic_production_promotion':False}
    out.mkdir(parents=True)
    with (out/'protocol.json').open('x') as stream:json.dump(protocol,stream,ensure_ascii=False,indent=2)
    with (out/'evaluation_manifest.jsonl').open('x') as stream:
        for row in evaluation:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    return protocol


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    result=prepare(**vars(parser.parse_args()))
    print(json.dumps({k:result[k] for k in ('status','native_utterances','lexical_bootstrap_families','planned_converted_takes','synthesis_executed')},indent=2))
