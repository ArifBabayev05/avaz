"""Build a private72-take L4 control using already-approved Drive audio only."""
import argparse
import ast
import json
from pathlib import Path
import textwrap

import nbformat as nbf

from question_lab import digest


def build(protocol_dir,source_root,out):
    if out.exists():raise ValueError('Preserve prior experiment files')
    here=Path(__file__).resolve().parent
    protocol=json.loads((protocol_dir/'protocol.json').read_text())
    assert protocol['planned_converted_takes']==72 and not protocol['synthesis_executed']
    assert digest(source_root/'native_manifest.jsonl')==protocol['source_manifest_sha256']
    files={name:(here/name).read_text() for name in ('question_lab.py','question_codec_matched.py',
        'question_codec_colab.py','native_reference_control_colab.py')}
    files['native_manifest.jsonl']=(source_root/'native_manifest.jsonl').read_text()
    files['protocol.json']=(protocol_dir/'protocol.json').read_text()
    hashes={name:__import__('hashlib').sha256(content.encode()).hexdigest() for name,content in files.items()}
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md('''# Avaz: independent-reference acoustic control

## Goal
Compare the existing product clean reference with an independent approved owner
statement reference,oq07. Excludeoq07 and its same-word questionoq08 entirely from
evaluation:18 source utterances,15 lexical families,two seeds,two arms,72outputs.
T3 is bypassed. The current checkpoint75 failed the owner's question review and
is not promoted. This experiment does not train or publish the owner's voice.

## Setup
### 1. Create one fresh private run
The owner approved this private Colab/Drive account and existing compute units.
No purchase,new credentials,sharing changes or serving-PC GPU work. Plain editable
source only is embedded; all audio is read from the already-approved Drive bundle.
The dry-run path executes without Drive access,installations,Torch or a GPU.'''),
    code(textwrap.dedent('''
import os,sys,json,hashlib,pathlib,tarfile,shutil,subprocess,time,wave,re
START_REFERENCE_GPU = False
RELEASE_GPU_AFTER_SUCCESS = True
DRY_RUN=os.environ.get('AVAZ_REFERENCE_DRY_RUN')=='1'
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def dump(path,value):
    with pathlib.Path(path).open('x') as stream:json.dump(value,stream,ensure_ascii=False,indent=2)
W=pathlib.Path(os.environ.get('AVAZ_REFERENCE_OUTPUT','/content/avaz-reference-control-v1'))
W.mkdir(parents=True,exist_ok=False)
if DRY_RUN:
    INPUT=pathlib.Path(os.environ['AVAZ_REFERENCE_APPROVED_INPUT'])
else:
    assert START_REFERENCE_GPU,'Explicit owner-approved toggle required'
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_ROOT=pathlib.Path('/content/drive/MyDrive/AzCall-backup/tts')
    INPUT=DRIVE_ROOT/'research/question-sft-owner-v3'
    DRIVE_RUN=DRIVE_ROOT/'research/native-reference-control-l4-20261020-v1'
    DRIVE_RUN.mkdir(parents=True,exist_ok=False)
def stage(name,**extra):
    state={'stage':name,'dry_run':DRY_RUN,'utc':time.strftime('%FT%TZ',time.gmtime()),**extra}
    path=W/'stage.json';path.write_text(json.dumps(state,indent=2))
    if not DRY_RUN:(DRIVE_RUN/'stage.json').write_text(json.dumps(state,indent=2))
    print('STAGE',name,extra,flush=True)
''').strip()+'\nFILES = '+repr(files)+'\nEXPECTED = '+repr(hashes)),
    md('''## Steps
### 2. Verify immutable protocol and extract consenting-owner inputs
All20 existing clips are extracted to preserve the source manifest, but only the
18 pre-registered evaluation IDs are synthesized. No confirmation data,owner votes
or new microphone recordings are imported. The extra reference clip stays private.'''),
    code(textwrap.dedent('''
assert sha(INPUT/'pilot_bundle.tar')=='997272382b1dae8e37f6940ead757bf5ba1f77679610813233fd1d5bff91e5ab'
CODE=W/'code';CODE.mkdir();DATA=W/'native_sources';DATA.mkdir()
for name,content in FILES.items():
    assert pathlib.Path(name).name==name and hashlib.sha256(content.encode()).hexdigest()==EXPECTED[name]
    (CODE/name).write_text(content)
PROTOCOL=json.loads((CODE/'protocol.json').read_text())
native=[json.loads(line) for line in (CODE/'native_manifest.jsonl').read_text().splitlines()]
assert len(native)==20 and sha(CODE/'native_manifest.jsonl')==PROTOCOL['source_manifest_sha256']
assert PROTOCOL['exclude_whole_reference_lexical_family']==['oq-07','oq-08']
evaluation=[r for r in native if r['prompt_id'] in PROTOCOL['evaluation_ids']]
lexical=lambda text:re.sub(r'[^\\w]+',' ',text.casefold()).strip()
assert len(evaluation)==18 and len({lexical(r['text']) for r in evaluation})==15
reference=next(r for r in native if r['prompt_id']=='oq-07')
assert all(lexical(r['text'])!=lexical(reference['text']) for r in evaluation)
with tarfile.open(INPUT/'pilot_bundle.tar') as archive:
    for row in native:
        assert row['consent'] and not row['eligible_for_training']
        path=pathlib.PurePosixPath(row['audio'])
        assert not path.is_absolute() and '..' not in path.parts
        raw=archive.extractfile('pilot/data/'+row['audio']).read()
        assert hashlib.sha256(raw).hexdigest()==row['audio_sha256']
        target=DATA/row['audio'];target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        with wave.open(str(target)) as audio:
            assert (audio.getframerate(),audio.getnchannels(),audio.getsampwidth())==(16000,1,2)
assets=PROTOCOL['frozen_acoustic_and_product_assets_sha256']
product_hash=next(v for k,v in assets.items() if k.endswith('/product_ref_clean.wav'))
assert sha(INPUT/'product_ref_clean.wav')==product_hash
dump(W/'preflight.json',{'native_source_clips':20,'evaluation_clips':18,'lexical_families':15,
    'planned_converted_takes':72,'protocol_sha256':sha(CODE/'protocol.json'),
    'source_code_sha256':EXPECTED,'T3_bypassed':True,'eligible_for_training':False})
stage('inputs_verified')
''').strip()),
    md('''### 3. Prepare the same isolated research runtime
Only frozen S3Gen and its embedded content tokenizer are loaded. A guard rejects
any GPU except an isolated24GB L4. Installed source and runtime fingerprints are
checked against the completed prior run before rendering. No serving service is
restarted. Reputable packages are installed only in this temporary Colab VM.'''),
    code(textwrap.dedent('''
if not DRY_RUN:
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-deps','chatterbox-tts==0.1.7'],check=True)
    subprocess.run([sys.executable,'-m','pip','install','--quiet',
        's3tokenizer==0.3.0','conformer==0.3.2','transformers==5.19.0','diffusers==0.41.0',
        'accelerate==1.15.0','pykakasi==2.3.0','resemble-perth','pyloudnorm','omegaconf',
        'einops','onnx','soundfile==0.14.0','librosa==0.11.0','numpy==2.1.3',
        'num2words','safetensors'],check=True)
    sys.path.insert(0,str(CODE))
    from question_codec_colab import gpu_budget
    free=gpu_budget(initial=True)
    import torch,importlib.metadata as metadata
    dump(W/'accelerator.json',{'name':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
        'free_bytes_before_loading':free,'total_bytes':torch.cuda.get_device_properties(0).total_memory})
    dump(W/'dependencies.json',{name:metadata.version(name) for name in
        ('torch','torchaudio','chatterbox-tts','s3tokenizer','librosa','soundfile','numpy','transformers','diffusers')})
    WEIGHTS=W/'s3gen.pt';shutil.copyfile(DRIVE_ROOT/'base-model/s3gen.pt',WEIGHTS)
    assert sha(WEIGHTS)==next(v for k,v in assets.items() if k.endswith('/s3gen.pt'))
    from native_reference_control_colab import validate_protocol
    validate_protocol(PROTOCOL,CODE/'native_manifest.jsonl',DATA,WEIGHTS,INPUT/'product_ref_clean.wav')
    shutil.copytree(DATA,DRIVE_RUN/'native_sources')
    shutil.copyfile(CODE/'native_manifest.jsonl',DRIVE_RUN/'native_manifest.jsonl')
    shutil.copyfile(CODE/'protocol.json',DRIVE_RUN/'protocol.json')
stage('runtime_prepared')
''').strip()),
    md('''### 4. Execute exactly72 correctly-labelled conversions
Both arms share the same18 inputs,content tokens and two requested seeds. Only
the target-reference package changes. Duration,bandwidth and noise-shape differences
remain confounds,not isolated denoising effects. A30-minute timer bounds the owned
process. Never retry a live job because observation timed out.'''),
    code(textwrap.dedent('''
if not DRY_RUN:
    import threading,signal
    command=[sys.executable,CODE/'native_reference_control_colab.py','--allow-colab-l4',
        '--protocol',CODE/'protocol.json','--manifest',CODE/'native_manifest.jsonl',
        '--audio-root',DATA,'--out',DRIVE_RUN/'conversions','--weights',WEIGHTS,
        '--product-ref',INPUT/'product_ref_clean.wav']
    dump(W/'command.json',{'argv':list(map(str,command))})
    stage('reference_control_synthesis')
    with (DRIVE_RUN/'codec.log').open('x') as log:
        process=subprocess.Popen(list(map(str,command)),cwd=CODE,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        timed_out=threading.Event()
        def stop_owned():
            timed_out.set()
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
        timer=threading.Timer(1800,stop_owned);timer.daemon=True;timer.start()
        try:
            for line in process.stdout:log.write(line);log.flush();print(line.rstrip(),flush=True)
            status=process.wait()
        finally:
            timer.cancel();process.stdout.close()
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        assert not timed_out.is_set() and status==0,'Inspect retained private log before another attempt'
else:stage('cpu_dry_run_validated',gpu_executed=False)
''').strip()),
    md('''## Checks
### 5. Verify every key,hash and pairing;save private provenance and release GPU
Execution completeness is not naturalness. One PC ASR stack will later score both
arms with15 lexical-family uncertainty clusters. No training or automatic model
promotion follows. The48 question-confirmation texts remain sealed.'''),
    code(textwrap.dedent('''
if not DRY_RUN:
    root=DRIVE_RUN/'conversions'
    complete=json.loads((root/'matched_complete.json').read_text())
    identity=complete['identity']
    assert complete['completed']==72 and identity['device']=='cuda' and identity['T3_bypassed']
    assert identity['items']==PROTOCOL['evaluation_ids'] and identity['seeds']==[0,1]
    assert not identity['eligible_for_training']
    variants={}
    for label in PROTOCOL['arms']:
        records=[json.loads(line) for line in (root/label/'conversions.jsonl').read_text().splitlines()]
        assert len(records)==len({(r['prompt_id'],r['seed']) for r in records})==36
        assert {(r['prompt_id'],r['seed']) for r in records}=={(k,s) for k in PROTOCOL['evaluation_ids'] for s in (0,1)}
        for row in records:
            assert row['reference']==label and sha(root/label/row['audio'])==row['audio_sha256']
            source=next(r for r in native if r['prompt_id']==row['prompt_id'])
            assert row['source_sha256']==source['audio_sha256']
        variants[label]={(r['prompt_id'],r['seed']):r for r in records}
    a,b=[variants[label] for label in PROTOCOL['arms']]
    for key,row in a.items():assert row['content_tokens_sha256']==b[key]['content_tokens_sha256']
    shutil.copytree(CODE,DRIVE_RUN/'code')
    metadata_out=DRIVE_RUN/'metadata';metadata_out.mkdir()
    for name in ('preflight.json','accelerator.json','dependencies.json','command.json'):
        shutil.copyfile(W/name,metadata_out/name)
    stage('reference_control_complete_unverified_naturalness',completed=72)
    shutil.copyfile(W/'stage.json',metadata_out/'stage.json')
    dump(DRIVE_RUN/'colab_complete.json',{'completed':72,'T3_bypassed':True,
        'naturalness_verified':False,'automatic_production_promotion':False,
        'protocol_sha256':sha(CODE/'protocol.json')})
    print('SAVED_COMPLETE_PRIVATE_REFERENCE_CONTROL',DRIVE_RUN,flush=True)
    if RELEASE_GPU_AFTER_SUCCESS:
        from google.colab import runtime
        runtime.unassign()
''').strip()),
    md('''## Next Steps
Read back72 verified outputs and provenance. Score the18 native inputs and both
36-take arms with the same PC CPU ASR/normalizer,preserving explicit arm names.
No production GPU model is added. Investigate reconstruction/reference robustness
without declaring a reference winner from ASR alone. Owner checkpoint75 review
is complete and rejected that candidate for global promotion; do not request the
same review again. Reference selection did not use those vote outcomes.''')]
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    notebook.metadata.colab={'name':'Avaz-reference-control-L4-20261020-v1.ipynb'}
    for cell in cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    nbf.validate(notebook);out.mkdir(parents=True)
    target=out/'reference_control.ipynb';nbf.write(notebook,target)
    # Ordinary editable code, not binary/audio embedding or browser-permission bypass.
    working='\n\n'.join('# '+c.source.splitlines()[0]+'\n'+c.source if c.cell_type=='code'
        else '\n'.join('# '+line for line in c.source.splitlines()) for c in cells)
    (out/'colab_working_source.py').write_text(working.replace('START_REFERENCE_GPU = False','START_REFERENCE_GPU = True'))
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol-dir','source-root','out'):parser.add_argument('--'+name,type=Path,required=True)
    print(build(**vars(parser.parse_args())))
