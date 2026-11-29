"""Port the immutable owner-v3 pilot to Colab without a Kaggle/rclone secret.

GPU execution requires the explicit notebook confirmation toggle. The CPU dry-run
validates the unchanged package and experiment commands, not GPU execution or
perceptual quality. No remote files or notebook are created by this generator.
"""
import argparse
import ast
import copy
from pathlib import Path
import textwrap

import nbformat as nbf

from question_lab import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    notebook=copy.deepcopy(nbf.read(args.source,as_version=4))
    source=notebook.cells[2].source
    parsed=ast.parse(source)
    parameters=next(ast.literal_eval(node.value) for node in parsed.body if isinstance(node,ast.Assign)
                    and any(isinstance(target,ast.Name) and target.id=='PARAMETERS' for target in node.targets))
    assert parameters['max_steps']==100 and parameters['prefer_separate_prompts'] is True
    assert parameters['automatic_production_promotion'] is False
    notebook.cells[0].source+='\n\nColab port of the same frozen pilot. GPU execution and naturalness improvement are unverified.'
    notebook.cells[1].source=textwrap.dedent('''
        ## Setup
        Owner-confirmed Google account (redacted).
        This notebook requests access to that account's mounted Drive. It reads the
        existing private Avaz model backup and the pinned owner-v3 research package,
        including consenting-owner recordings. It does not upload any Kaggle token,
        rclone credential or API key. All research outputs stay in private Drive;
        no sharing or production model change is performed.

        Before GPU execution: confirm the upload, dependency installation and Drive
        access with the owner, verify the assigned accelerator, and resolve the
        queued Kaggle version so the same pilot is not executed twice. Merely waiting
        in Kaggle's queue is not a terminal failure and does not authorize cancellation.

        `AVAZ_QPILOT_DRY_RUN=1` runs local CPU packaging checks without Drive access,
        installations, GPU allocation, training or synthesis. Those checks do not
        validate the unexecuted GPU path. The GPU toggle deliberately defaults off.
        ''').strip()
    notebook.cells[2].source=textwrap.dedent('''
        import os,sys,json,hashlib,pathlib,tarfile,shutil,subprocess,time,tempfile
        from collections import Counter
        START_GPU_PILOT = False # @param {type:"boolean"}
        RELEASE_GPU_AFTER_SUCCESS = True # @param {type:"boolean"}
        DRY_RUN=os.environ.get('AVAZ_QPILOT_DRY_RUN')=='1'
        RUN_NAME='owner-question-pilot-colab-20261019-v1'
        W=pathlib.Path(os.environ.get('AVAZ_QPILOT_OUTPUT','/content/avaz-question-pilot-owner-v3-output'))
        W.mkdir(parents=True,exist_ok=True)
        def sha(path):
            h=hashlib.sha256()
            with open(path,'rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            return h.hexdigest()
        def dump(path,data):
            pathlib.Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\\n')
        def stage(name,**extra):
            record={'stage':name,'dry_run':DRY_RUN,**extra}
            dump(W/'stage.json',record)
            if not DRY_RUN and 'DRIVE_RUN' in globals():dump(DRIVE_RUN/'stage.json',record)
            print('STAGE',name,extra,flush=True)
        if not DRY_RUN:
            assert START_GPU_PILOT,'Owner approval is required before enabling the GPU pilot'
            from google.colab import drive
            drive.mount('/content/drive')
            DRIVE_ROOT=pathlib.Path('/content/drive/MyDrive/AzCall-backup/tts')
            INPUT=DRIVE_ROOT/'research/question-sft-owner-v3'
            PACKAGE=INPUT/'pilot_bundle.tar'
            DRIVE_RUN=DRIVE_ROOT/'research'/RUN_NAME
            # Reserve a fresh research destination, never overwrite an old run.
            DRIVE_RUN.mkdir(parents=True,exist_ok=False)
            DEADLINE=time.monotonic()+7200
        else:
            PACKAGE=pathlib.Path(os.environ['AVAZ_QPILOT_PACKAGE'])
            INPUT=PACKAGE.parent
        ''').strip()+'\nPARAMETERS = '+repr(parameters)
    notebook.cells[6].source=notebook.cells[6].source.replace(
        '/kaggle/temp/avaz-question-pilot-v1','/content/avaz-question-pilot-owner-v3')
    notebook.cells[6].source+='\nif not DRY_RUN:\n    import torch\n    assert torch.cuda.is_available(), "No GPU assigned; stop before extracting features"\n    dump(W/"accelerator.json", {"name":torch.cuda.get_device_name(0), "cuda":torch.version.cuda})'
    notebook.cells[7].source=textwrap.dedent('''
        ### 2. Read the frozen initialization and acoustic model from private Drive
        The source directories are the same backup used by the queued Kaggle pilot.
        Native Drive access replaces rclone and its credential dataset. The exact
        trained tokenizer and initialization hash remain unchanged. Source backups
        are read-only. Only this fresh research run receives outputs.
        ''').strip()
    notebook.cells[8].source=textwrap.dedent('''
        if not DRY_RUN:
            BASE,INIT=T/'base-model',T/'init'
            BASE.mkdir(exist_ok=True);INIT.mkdir(exist_ok=True)
            def copy_verified_source(source,destination):
                assert source.is_file(),f'Missing private backup asset: {source.name}'
                temporary=destination.with_suffix(destination.suffix+'.copying')
                shutil.copyfile(source,temporary);temporary.replace(destination)
            for name in ['ve.pt','s3gen.pt','t3_mtl23ls_v2.safetensors','grapheme_mtl_merged_expanded_v1.json','conds.pt','Cangjie5_TC.json']:
                copy_verified_source(DRIVE_ROOT/'base-model'/name,BASE/name)
            for name in ['t3_mtl23ls_v2.safetensors','grapheme_mtl_merged_expanded_v1.json','export.json']:
                copy_verified_source(DRIVE_ROOT/'runs/az-t3-v5s/s1250'/name,INIT/name)
            assert sha(INIT/'t3_mtl23ls_v2.safetensors')==PARAMETERS['init_t3_sha256']
            shutil.copyfile(INIT/'grapheme_mtl_merged_expanded_v1.json',BASE/'grapheme_mtl_merged_expanded_v1.json')
            dump(W/'model_assets.json',{str(p.relative_to(T)):sha(p) for folder in (BASE,INIT) for p in folder.iterdir() if p.is_file()})
        stage('initialization_verified')
        ''').strip()
    training=notebook.cells[10].source
    start=training.index('    def logged(')
    end=training.index('    stage("extracting_features")',start)
    training=training[:start]+textwrap.dedent('''
        def logged(command,name,cwd=CODE):
            import threading,signal
            remaining=DEADLINE-time.monotonic()
            assert remaining>0,'Two-hour research execution limit reached; checkpoints remain in Drive'
            with (DRIVE_RUN/name).open('w') as log:
                process=subprocess.Popen(list(map(str,command)),cwd=cwd,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
                timed_out=threading.Event()
                def terminate_owned_process():
                    timed_out.set()
                    try:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                timer=threading.Timer(remaining,terminate_owned_process);timer.daemon=True;timer.start()
                try:
                    for line in process.stdout:
                        log.write(line);log.flush();print(line.rstrip(),flush=True)
                    result=process.wait()
                finally:
                    timer.cancel()
                    if process.poll() is None:
                        try:os.killpg(process.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                        try:process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid,signal.SIGKILL);process.wait()
                    process.stdout.close()
                assert not timed_out.is_set(),f'{name} exceeded the two-hour limit; inspect retained checkpoints'
                assert result==0,f'{name} failed; see its private Drive log'
        ''').replace('\n','\n    ').rstrip()+'\n'+training[end:]
    # The original block is nested under `if not DRY_RUN:`.
    training=training.replace('\ndef logged(','\n    def logged(')
    training=training.replace('TRAIN = W/"run"','TRAIN = DRIVE_RUN/"run"')
    notebook.cells[10].source=training
    notebook.cells[12].source=notebook.cells[12].source.replace('W/"evaluation"/label','DRIVE_RUN/"evaluation"/label')
    notebook.cells[13].source+='\n\nFeature extraction, training and synthesis subprocesses share a two-hour execution deadline. Dependency installation, Drive setup and file copying are not hard-time-limited by that subprocess timer. Training checkpoints, logs and evaluation WAVs are written into the fresh private Drive run. On failure, inspect these before any retry, and release the idle runtime after preserving outputs. Do not cancel or duplicate the queued Kaggle pilot without explicit direction.'
    notebook.cells.append(nbf.v4.new_markdown_cell('''### Preserve provenance and release the successful runtime
Metadata is copied only after the complete pilot. No automatic production promotion
or perceptual-quality approval occurs. The temporary Colab VM is released only
after confirming all retained checkpoint and evaluation output markers.'''))
    notebook.cells.append(nbf.v4.new_code_cell(textwrap.dedent('''
        if not DRY_RUN:
            for label in ('initialization','best_validation'):
                assert (DRIVE_RUN/'evaluation'/label/'synthesis_complete.json').is_file()
            for label in ('best','final'):
                assert (TRAIN/label/'t3_mtl23ls_v2.safetensors').is_file()
            shutil.copytree(W,DRIVE_RUN/'metadata',dirs_exist_ok=False)
            dump(DRIVE_RUN/'colab_complete.json',{'research_only':True,'naturalness_verified':False,
                'automatic_production_promotion':False,'source_notebook_sha256':SOURCE_NOTEBOOK_SHA256})
            print('Saved complete research outputs to private Drive:',DRIVE_RUN)
            if RELEASE_GPU_AFTER_SUCCESS:
                from google.colab import runtime
                runtime.unassign()
        else:
            stage('colab_cpu_dry_run_validated')
        ''').strip()))
    notebook.cells[2].source+='\nSOURCE_NOTEBOOK_SHA256 = '+repr(digest(args.source))
    notebook.metadata['colab']={'name':'Avaz v1 Owner Question Pilot (Colab).ipynb'}
    notebook.metadata['avaz']={'source_notebook_sha256':digest(args.source),'gpu_executed':False,
                              'owner_approval_required':True,'package_sha256':parameters['package_sha256']}
    for cell in notebook.cells:
        if cell.cell_type=='code':
            ast.parse(cell.source)
            cell.execution_count=None;cell.outputs=[]
    nbf.validate(notebook)
    args.out.parent.mkdir(parents=True,exist_ok=True);nbf.write(notebook,args.out)
    print(args.out)


if __name__=='__main__':main()
