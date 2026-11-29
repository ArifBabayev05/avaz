"""Verify a downloaded reference-control run before CPU scoring; no quality claims."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import stat
import zipfile

import nbformat
import soundfile as sf

from question_lab import digest,read_jsonl


def extract_checked(archive,out):
    if out.exists():raise ValueError('Preserve prior readback')
    with zipfile.ZipFile(archive) as bundle:
        infos=bundle.infolist();names=[entry.filename for entry in infos]
        assert len(names)==len(set(names)) and sum(i.file_size for i in infos)<128*1024**2
        for entry in infos:
            path=Path(entry.filename)
            assert not path.is_absolute() and '..' not in path.parts
            assert not stat.S_ISLNK(entry.external_attr>>16)
        assert bundle.testzip() is None
        out.mkdir(parents=True);bundle.extractall(out)
    return out/'native-reference-control-l4-20261020-v1'


def verify(root,protocol_dir,input_dir):
    expected=json.loads((protocol_dir/'protocol.json').read_text())
    assert digest(root/'protocol.json')==digest(protocol_dir/'protocol.json')
    assert digest(root/'native_manifest.jsonl')==expected['source_manifest_sha256']
    complete=json.loads((root/'conversions/matched_complete.json').read_text())
    cloud=json.loads((root/'colab_complete.json').read_text())
    assert complete['completed']==cloud['completed']==72
    assert cloud['protocol_sha256']==digest(root/'protocol.json')
    assert not cloud['naturalness_verified'] and not cloud['automatic_production_promotion']
    identity=complete['identity'];runtime=identity['runtime']
    assert identity['device']=='cuda' and identity['isolation']=='colab_L4' and identity['T3_bypassed']
    assert not identity['eligible_for_training'] and identity['cfm_steps']==10
    assert identity['items']==expected['evaluation_ids'] and identity['seeds']==[0,1]
    assert runtime['protocol_sha256']==digest(root/'protocol.json')
    for key,value in expected['expected_stack_from_completed_run'].items():assert runtime[key]==value,key
    notebook=nbformat.read(input_dir/'reference_control.ipynb',as_version=4)
    setup=next(c.source for c in notebook.cells if c.cell_type=='code')
    fingerprints=next(ast.literal_eval(node.value) for node in ast.parse(setup).body
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPECTED' for t in node.targets))
    for name,value in fingerprints.items():assert digest(root/'code'/name)==value,name
    assert identity['probe_code_sha256']==fingerprints['question_codec_matched.py']
    assert runtime['reference_control_driver_sha256']==fingerprints['native_reference_control_colab.py']
    native=read_jsonl(root/'native_manifest.jsonl');by_id={r['prompt_id']:r for r in native}
    assert len(native)==len(by_id)==20
    for row in native:assert digest(root/'native_sources'/row['audio'])==row['audio_sha256']
    arms={};expected_keys={(k,s) for k in expected['evaluation_ids'] for s in (0,1)}
    expected_references=[next(v for k,v in expected['frozen_acoustic_and_product_assets_sha256'].items()
                              if k.endswith('/product_ref_clean.wav')),expected['independent_reference']['sha256']]
    for label,reference_sha in zip(expected['arms'],expected_references):
        directory=root/'conversions'/label
        branch=json.loads((directory/'run.json').read_text())['identity']
        assert branch=={**identity,'target_reference':label,'target_reference_sha256':reference_sha}
        marker=json.loads((directory/'complete.json').read_text())
        assert marker['identity']==branch and marker['completed']==36
        rows=read_jsonl(directory/'conversions.jsonl')
        assert len(rows)==36 and {(r['prompt_id'],r['seed']) for r in rows}==expected_keys
        for row in rows:
            assert row['reference']==label and row['repeat']==row['seed']
            assert row['source_sha256']==by_id[row['prompt_id']]['audio_sha256']
            assert not row['eligible_for_training'] and digest(directory/row['audio'])==row['audio_sha256']
            info=sf.info(directory/row['audio'])
            assert (info.samplerate,info.channels,info.subtype)==(24000,1,'PCM_16')
        arms[label]={(r['prompt_id'],r['seed']):r for r in rows}
    left,right=[arms[label] for label in expected['arms']]
    for key,row in left.items():assert row['content_tokens_sha256']==right[key]['content_tokens_sha256']
    return {'native_sources_verified':20,'evaluation_sources':18,'converted_wavs_verified':72,
        'paired_token_seed_keys':36,'code_files_verified':len(fingerprints),
        'protocol_sha256':digest(root/'protocol.json'),
        'matched_complete_sha256':digest(root/'conversions/matched_complete.json'),
        'actual_runtime':runtime,'naturalness_verified':False,'automatic_production_promotion':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('zip','out','protocol-dir','input-dir'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();root=extract_checked(args.zip,args.out)
    result=verify(root,args.protocol_dir,args.input_dir)
    result['download_sha256']=digest(args.zip)
    with (root/'readback_integrity.json').open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='actual_runtime'},indent=2))
