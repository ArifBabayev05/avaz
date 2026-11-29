"""CPU-only audit of a complete preregistered18-source/72-conversion control."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from question_lab import digest,read_jsonl,wait_idle,write_json
from question_codec_matched import cpu_budget
from question_codec_pc_audit import verified_summary
from audit_question_codec import analyze


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stt-model',type=Path,required=True)
    args=parser.parse_args();root=args.root
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert digest(args.stt_model/'model.bin')=='2c1dc7413f3130e5486e1c8f7959882c9de5ebad3352c4ca03cee76579b6ddb3'
    protocol=json.loads((root/'protocol.json').read_text())
    complete=json.loads((root/'conversions/matched_complete.json').read_text());identity=complete['identity']
    assert complete['completed']==protocol['planned_converted_takes']==72
    assert identity['items']==protocol['evaluation_ids'] and len(identity['items'])==18
    assert identity['device']=='cuda' and identity['T3_bypassed'] and not identity['eligible_for_training']
    assert identity['runtime']['protocol_sha256']==digest(root/'protocol.json')
    assert identity['manifest_sha256']==digest(root/'native_sources/manifest.jsonl')
    def guard():
        cpu_budget();wait_idle('http://127.0.0.1:8000','http://127.0.0.1:8900',2)
    labels=protocol['arms']
    assert labels==['existing_product_clean_reference','independent_owner_oq07_reference']
    for label in labels:
        output=root/'audit'/label
        if (output/'summary.json').exists():verified_summary(root,label)
        else:analyze(SimpleNamespace(run=root/'conversions'/label,native_root=root/'native_sources',
                 stt_model=args.stt_model,out=output,threads=2),idle_check=guard)
    summaries={label:verified_summary(root,label) for label in labels}
    assert all(s['converted_takes']==36 and s['source_utterances']==18 for s in summaries.values())
    write_json(root/'audit/complete.json',{'scope':'same-PC CPU/int8 on both preregistered reference arms',
        'converted_takes':72,'native_utterances':18,'lexical_bootstrap_families':15,
        'protocol_sha256':digest(root/'protocol.json'),'guarded_runner_sha256':digest(Path(__file__)),
        'summaries_sha256':{label:digest(root/'audit'/label/'summary.json') for label in labels},
        'naturalness_verified':False,'automatic_production_promotion':False})
    print('NATIVE_REFERENCE_CONTROL_AUDIT_COMPLETE',flush=True)


if __name__=='__main__':main()
