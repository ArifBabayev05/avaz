"""Run the preregistered72-take independent-reference diagnostic on isolated L4."""
import argparse
import json
from pathlib import Path

from question_codec_colab import AcousticCUDA,gpu_budget
from question_codec_matched import run
from question_lab import digest,read_jsonl


ARMS=('existing_product_clean_reference','independent_owner_oq07_reference')


def validate_protocol(protocol,manifest,audio_root,weights,product_ref):
    assert protocol['arms']==list(ARMS)
    assert protocol['native_utterances']==18 and protocol['lexical_bootstrap_families']==15
    assert protocol['planned_converted_takes']==72 and protocol['seeds']==[0,1] and protocol['cfm_steps']==10
    assert protocol['T3_bypassed'] and not protocol['eligible_for_training']
    assert protocol['exclude_whole_reference_lexical_family']==['oq-07','oq-08']
    assert digest(manifest)==protocol['source_manifest_sha256']
    rows=read_jsonl(manifest);by_id={r['prompt_id']:r for r in rows}
    assert len(rows)==len(by_id)==20
    assert set(protocol['evaluation_ids'])==set(by_id)-{'oq-07','oq-08'}
    reference=protocol['independent_reference'];path=audio_root/reference['audio']
    assert reference['prompt_id']=='oq-07' and digest(path)==reference['sha256']==by_id['oq-07']['audio_sha256']
    assert all(r['consent'] and not r['eligible_for_training'] for r in rows)
    assets=protocol['frozen_acoustic_and_product_assets_sha256']
    expected_weights=next(v for k,v in assets.items() if k.endswith('/s3gen.pt'))
    expected_product=next(v for k,v in assets.items() if k.endswith('/product_ref_clean.wav'))
    assert digest(weights)==expected_weights and digest(product_ref)==expected_product
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','manifest','audio-root','out','weights','product-ref'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--allow-colab-l4',action='store_true')
    args=parser.parse_args()
    if not args.allow_colab_l4:parser.error('Explicit isolatedL4 permission toggle required')
    protocol=json.loads(args.protocol.read_text())
    reference=validate_protocol(protocol,args.manifest,args.audio_root,args.weights,args.product_ref)
    gpu_budget(initial=True)
    expected=protocol['expected_stack_from_completed_run']
    class VerifiedAcoustic(AcousticCUDA):
        def __init__(self,*params):
            super().__init__(*params)
            for key in ('packages','source_sha256','device','gpu','cuda','cpu_threads',
                        'deterministic_algorithms','tf32','reference_samples_24k'):
                assert self.provenance[key]==expected[key],f'Frozen acoustic runtime changed: {key}'
            assert self.provenance['adapter_sha256']==expected['adapter_sha256']
            self.provenance['reference_control_driver_sha256']=digest(Path(__file__))
            self.provenance['protocol_sha256']=digest(args.protocol)
    args.ref_original=args.product_ref;args.ref_clean=reference
    args.items=protocol['evaluation_ids'];args.seeds=[0,1];args.cfm_steps=10
    args.threads=2;args.idle_grace=0;args.server='';args.studio=''
    import torch
    metadata={'device':'cuda','isolation':'colab_L4','accelerator':{
        'name':torch.cuda.get_device_name(0),'total_bytes':int(torch.cuda.get_device_properties(0).total_memory)}}
    run(args,backend_factory=VerifiedAcoustic,budget_check=gpu_budget,idle_check=lambda *_:None,
        execution_metadata=metadata,reference_labels=ARMS)


if __name__=='__main__':main()
