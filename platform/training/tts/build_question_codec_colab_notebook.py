"""Build a private 20-utterance matched codec diagnostic, using approved Drive inputs.

No new owner audio is uploaded: the notebook extracts the exact twenty native
clips already present in the frozen owner-v3 pilot bundle. Default GPU toggle off.
"""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import tarfile
import textwrap

import nbformat as nbf

from question_lab import digest, read_jsonl

HERE=Path(__file__).resolve().parent


def canonical_split(value):
    """Normalize source spelling only; never move an item across splits."""
    if value not in ('train','val','validation'):
        raise ValueError(f'Unexpected native split: {value!r}')
    return 'val' if value=='validation' else value


def inline_working_copy(notebook,payload,destination):
    """Author editable Colab cells when the existing rclone project is throttled.

    Plain source code, no credentials or audio. Drive scope and all diagnostic
    checks remain unchanged; no browser settings or file-access grants change.
    """
    nb=nbf.read(notebook,as_version=4)
    with tarfile.open(payload) as archive:
        files={m.name:archive.extractfile(m).read().decode() for m in archive.getmembers()}
    first=next(c for c in nb.cells if c.cell_type=='code')
    prelude="""# Editable diagnostic sources only. No audio or credentials embedded.
import io,tarfile,pathlib,hashlib,os
INLINE_FILES = %r
INLINE_PAYLOAD=pathlib.Path(os.environ.get('AVAZ_CODEC_INLINE_PAYLOAD','/content/avaz_native_codec_payload.tar'))
with tarfile.open(INLINE_PAYLOAD,'w') as archive:
    for name,source in sorted(INLINE_FILES.items()):
        data=source.encode();member=tarfile.TarInfo(name);member.size=len(data);member.mtime=0
        archive.addfile(member,io.BytesIO(data))
assert hashlib.sha256(INLINE_PAYLOAD.read_bytes()).hexdigest()==%r
"""%(files,digest(payload))
    expected="PAYLOAD=DRIVE_ROOT/'research/native-codec-l4-v1-input/codec_payload.tar'"
    assert first.source.count(expected)==1
    first.source=prelude+first.source.replace(expected,'PAYLOAD=INLINE_PAYLOAD').replace(
        'START_CODEC_GPU = False','START_CODEC_GPU = True')
    nb.metadata['colab']['name']='Avaz-native-codec-L4-20261020-inline.ipynb'
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    nbf.validate(nb);nbf.write(nb,destination)


def build(package,native_manifest,out):
    native=read_jsonl(native_manifest)
    native_by_hash={r['audio_sha256']:r for r in native}
    assert len(native_by_hash)==len(native)==24
    with tarfile.open(package/'pilot_bundle.tar') as archive:
        raw=archive.extractfile('pilot/data/manifest.jsonl').read()
        training=[json.loads(line) for line in raw.splitlines()]
        selected=[r for r in training if r['speaker']=='arif' and r['source']=='question-human-v2']
        assert len(selected)==20 and sum(r['split']=='train' for r in selected)==15
        mapped=[]
        for row in selected:
            source=native_by_hash[row['source_audio_sha256']]
            assert source['consent'] is True
            assert canonical_split(source['planned_split'])==row['split']
            audio=archive.extractfile('pilot/data/'+row['audio']).read()
            assert hashlib.sha256(audio).hexdigest()==source['audio_sha256']
            mapped.append({'prompt_id':source['prompt_id'],'text':source['text'],
                'question_type':source['question_type'],'audio':row['audio'],
                'audio_sha256':source['audio_sha256'],'speaker':'arif','consent':True,
                'consent_scope':source['consent_scope'],'source_planned_split':source['planned_split'],
                'source_pilot_split':row['split'],
                'source_manifest_sha256':hashlib.sha256(raw).hexdigest(),
                'evaluation_role':'codec_bottleneck_diagnostic','eligible_for_training':False})
    mapped.sort(key=lambda r:r['prompt_id'])
    assert len({r['prompt_id'] for r in mapped})==20
    assert all(r['question_type']!='Q_ECHO' for r in mapped)
    manifest=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in mapped).encode()
    files={name:(HERE/name).read_bytes() for name in
           ('question_lab.py','question_codec_matched.py','question_codec_colab.py')}
    files['native_manifest.jsonl']=manifest
    code_hashes={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
    out.mkdir(parents=True,exist_ok=False)
    payload=out/'codec_payload.tar'
    with tarfile.open(payload,'w') as archive:
        for name,data in sorted(files.items()):
            item=tarfile.TarInfo(name);item.size=len(data);item.mtime=0
            archive.addfile(item,io.BytesIO(data))
    parameters={'package_sha256':digest(package/'pilot_bundle.tar'),'payload_sha256':digest(payload),
        'files_sha256':code_hashes,'native_items':[r['prompt_id'] for r in mapped],
        'native_clips':20,'seeds':[0,1],'planned_outputs':80,'cfm_steps':10,
        'weights_sha256':'9b9ff07e60b20c136e2b1b3d7563a24604e8d2c4c267888d1ee929dd0151d2a3',
        'reference_sha256':{name:digest(package/name) for name in ('product_ref_original.wav','product_ref_clean.wav')},
        'T3_bypassed':True,'production_promotion':False}
    (out/'parameters.json').write_text(json.dumps(parameters,ensure_ascii=False,indent=2)+'\n')
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    cells=[md('''# Avaz: matched native codec round trip on isolated Colab L4
## Goal
Localize acoustic-path limitations by converting twenty consenting-owner native
utterances into content tokens and back to sound, **without loading T3**. Compare
original versus clean decoder references with two fixed seeds. The existing CPU
two-utterance diagnostic is a separate environment, not a baseline to pool with this.
No training, public sharing, production restart or automatic quality approval.
Owner already approved the private voice package in their own Google account
Colab/Drive account and use of existing compute. No purchase or new credentials.'''),
md('''## Setup
### 1. Reserve one private research run
Enable the GPU toggle only in the working copy. The L4 guard rejects the serving
RTX4070 and occupied/undersized GPUs before loading weights. Dry run validates the
unchanged source package and notebook, without Drive, installations or GPU use.'''),
code(textwrap.dedent('''
import os,sys,json,hashlib,pathlib,tarfile,shutil,subprocess,tempfile,time,wave
START_CODEC_GPU = False # @param {type:"boolean"}
RELEASE_GPU_AFTER_SUCCESS = True # @param {type:"boolean"}
DRY_RUN=os.environ.get('AVAZ_CODEC_DRY_RUN')=='1'
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def dump(path,data):pathlib.Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\\n')
W=pathlib.Path(os.environ.get('AVAZ_CODEC_OUTPUT','/content/avaz-native-codec-l4-v1'))
W.mkdir(parents=True,exist_ok=False)
if DRY_RUN:
    INPUT=pathlib.Path(os.environ['AVAZ_CODEC_APPROVED_INPUT'])
    PAYLOAD=pathlib.Path(os.environ['AVAZ_CODEC_PAYLOAD'])
else:
    assert START_CODEC_GPU,'Explicit owner-approved diagnostic toggle required'
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_ROOT=pathlib.Path('/content/drive/MyDrive/AzCall-backup/tts')
    INPUT=DRIVE_ROOT/'research/question-sft-owner-v3'
    PAYLOAD=DRIVE_ROOT/'research/native-codec-l4-v1-input/codec_payload.tar'
    DRIVE_RUN=DRIVE_ROOT/'research/native-codec-l4-20261020-v1'
    DRIVE_RUN.mkdir(parents=True,exist_ok=False)
def stage(name,**extra):
    state={'stage':name,'dry_run':DRY_RUN,**extra};dump(W/'stage.json',state)
    if not DRY_RUN:dump(DRIVE_RUN/'stage.json',state)
    print('STAGE',name,extra,flush=True)
''').strip()+'\nPARAMETERS = '+repr(parameters)),
md('''## Steps
### 2. Verify and extract only the twenty approved native inputs
No new owner audio or credential file is transferred. The four echo-only clips
remain outside this package. The inherited train/validation labels are retained
as provenance, but **every output here is evaluation-only**. Matched content
tokens and requested seeds do not imply identical flow noise when ref lengths differ.'''),
code(textwrap.dedent('''
assert sha(INPUT/'pilot_bundle.tar')==PARAMETERS['package_sha256']
assert sha(PAYLOAD)==PARAMETERS['payload_sha256']
CODE=W/'code';CODE.mkdir()
with tarfile.open(PAYLOAD) as archive:
    assert {m.name for m in archive.getmembers()}==set(PARAMETERS['files_sha256'])
    for member in archive.getmembers():
        assert member.isfile() and pathlib.Path(member.name).name==member.name
        content=archive.extractfile(member).read()
        assert hashlib.sha256(content).hexdigest()==PARAMETERS['files_sha256'][member.name]
        (CODE/member.name).write_bytes(content)
native=[json.loads(line) for line in (CODE/'native_manifest.jsonl').read_text().splitlines()]
assert len(native)==20 and [r['prompt_id'] for r in native]==PARAMETERS['native_items']
DATA=W/'native';DATA.mkdir()
with tarfile.open(INPUT/'pilot_bundle.tar') as archive:
    for row in native:
        relative=pathlib.PurePosixPath(row['audio'])
        assert not relative.is_absolute() and '..' not in relative.parts
        content=archive.extractfile('pilot/data/'+row['audio']).read()
        assert hashlib.sha256(content).hexdigest()==row['audio_sha256']
        path=DATA/row['audio'];path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
        with wave.open(str(path)) as audio:
            assert (audio.getframerate(),audio.getnchannels(),audio.getsampwidth())==(16000,1,2)
for name,expected in PARAMETERS['reference_sha256'].items():assert sha(INPUT/name)==expected
dump(W/'preflight.json',{'native_clips':20,'source_splits':{'train':15,'val':5},
    'planned_outputs':80,'T3_bypassed':True,'eligible_for_training':False,'parameters':PARAMETERS})
stage('inputs_verified')
''').strip()),
md('''### 3. Prepare the isolated inference runtime
Read the unchanged acoustic weights from private Drive. T3 weights and tokenizer
training artifacts are not copied or instantiated. Package versions and source
hashes are retained. The serving PC is untouched.'''),
code(textwrap.dedent('''
if not DRY_RUN:
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-deps','chatterbox-tts==0.1.7'],check=True)
    dependencies=['s3tokenizer==0.3.0','conformer==0.3.2','transformers==5.19.0',
        'diffusers==0.41.0','accelerate==1.15.0','pykakasi==2.3.0','resemble-perth',
        'pyloudnorm','omegaconf','einops','onnx','soundfile','librosa','num2words','safetensors']
    subprocess.run([sys.executable,'-m','pip','install','--quiet',*dependencies],check=True)
    sys.path.insert(0,str(CODE))
    from question_codec_colab import gpu_budget
    free=gpu_budget(initial=True)
    import torch,importlib.metadata as metadata
    dump(W/'accelerator.json',{'name':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
        'free_bytes_before_loading':free,'total_bytes':torch.cuda.get_device_properties(0).total_memory})
    dump(W/'dependencies.json',{name:metadata.version(name) for name in
        ('torch','torchaudio','chatterbox-tts','transformers','diffusers','s3tokenizer','numpy','librosa','soundfile')})
    WEIGHTS=W/'s3gen.pt'
    shutil.copyfile(DRIVE_ROOT/'base-model/s3gen.pt',WEIGHTS)
    assert sha(WEIGHTS)==PARAMETERS['weights_sha256']
    shutil.copytree(DATA,DRIVE_RUN/'native_sources')
    shutil.copyfile(CODE/'native_manifest.jsonl',DRIVE_RUN/'native_manifest.jsonl')
stage('runtime_prepared')
''').strip()),
md('''### 4. Execute one bounded 80-take diagnostic
One subprocess, no duplicate GPU worker. Logs and WAVs are written directly to
the fresh private Drive run. A 30-minute timer terminates the owned process group.
If execution fails, inspect the retained log/output before retrying or releasing
the runtime; do not overwrite partial results or silently normalize clipped audio.'''),
code(textwrap.dedent('''
if not DRY_RUN:
    import threading,signal
    command=[sys.executable,CODE/'question_codec_colab.py','--allow-colab-l4',
        '--manifest',CODE/'native_manifest.jsonl','--audio-root',DATA,'--out',DRIVE_RUN/'conversions',
        '--weights',WEIGHTS,'--ref-original',INPUT/'product_ref_original.wav',
        '--ref-clean',INPUT/'product_ref_clean.wav','--cfm-steps','10','--seeds','0','1',
        '--items',*PARAMETERS['native_items']]
    dump(W/'command.json',{'argv':list(map(str,command))})
    stage('codec_synthesis')
    with (DRIVE_RUN/'codec.log').open('w') as log:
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
        assert not timed_out.is_set() and status==0,'Inspect private codec.log and outputs; do not blindly resubmit'
else:stage('cpu_dry_run_validated',gpu_executed=False)
''').strip()),
md('''## Checks
### 5. Verify exact keys and hashes, back up provenance, release successful GPU
This validates execution and pairing, not naturalness or a decoder-only cause.
ASR and pitch analysis plus native listening remain separate. No training or
production promotion is performed.'''),
code(textwrap.dedent('''
if not DRY_RUN:
    root=DRIVE_RUN/'conversions'
    complete=json.loads((root/'matched_complete.json').read_text())
    assert complete['completed']==80 and complete['identity']['device']=='cuda'
    assert complete['identity']['T3_bypassed'] and not complete['identity']['eligible_for_training']
    variants={}
    for label in ('original','clean'):
        current=[json.loads(line) for line in (root/label/'conversions.jsonl').read_text().splitlines()]
        assert len(current)==len({(r['prompt_id'],r['seed']) for r in current})==40
        assert {(r['prompt_id'],r['seed']) for r in current}=={(item,seed) for item in PARAMETERS['native_items'] for seed in (0,1)}
        for row in current:assert sha(root/label/row['audio'])==row['audio_sha256']
        variants[label]={(r['prompt_id'],r['seed']):r for r in current}
    for key,a in variants['original'].items():
        b=variants['clean'][key]
        assert a['content_tokens_sha256']==b['content_tokens_sha256'] and a['source_sha256']==b['source_sha256']
    stage('codec_complete_unverified_naturalness',completed=80)
    shutil.copytree(W/'code',DRIVE_RUN/'code')
    metadata_out=DRIVE_RUN/'metadata';metadata_out.mkdir()
    for name in ('preflight.json','accelerator.json','dependencies.json','command.json','stage.json'):
        shutil.copyfile(W/name,metadata_out/name)
    dump(DRIVE_RUN/'colab_complete.json',{'completed':80,'naturalness_verified':False,
        'T3_bypassed':True,'automatic_production_promotion':False})
    print('Saved complete private native codec diagnostic:',DRIVE_RUN)
    if RELEASE_GPU_AFTER_SUCCESS:
        from google.colab import runtime
        runtime.unassign()
''').strip()),
md('''## Next Steps
Compare native and converted audio using exact ASR counts and cross-checked pitch,
grouping repeated seeds by source utterance. This jointly tests the content
tokenizer and acoustic reconstruction, so do not blame S3Gen alone. Do not pool
CPU/GPU results or infer human approval from tracker availability. Owner will
complete the existing checkpoint review during the day; no additional immediate
recording/review request is needed. Original recordings and serving stay unchanged.''')]
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
    nb.metadata['colab']={'name':'Avaz-native-codec-L4-20261020.ipynb'}
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    nbf.validate(nb);nbf.write(nb,out/'native_codec_l4.ipynb')
    return parameters


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('package','native-manifest','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();print(json.dumps(build(args.package,args.native_manifest,args.out),indent=2))


if __name__=='__main__':main()
