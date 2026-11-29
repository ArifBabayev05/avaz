"""CPU-only, matched-reference S3 diagnostic. Never loads T3 or modifies serving.

Use a memory-limited systemd unit on the serving PC. Outputs are diagnostic only,
not automatically approved training material. Each reference has a compatible
audit_question_codec.py journal; the same input tokens and seeds serve both.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import soundfile as sf

from question_lab import digest, read_jsonl, wait_idle, write_json


def cpu_budget(min_available_mb=2500):
    """Fail before loading weights without a verified hard cgroup memory limit."""
    lines=Path('/proc/self/cgroup').read_text().splitlines()
    group=next(line.split(':',2)[2] for line in lines if line.startswith('0::'))
    limit=Path('/sys/fs/cgroup')/group.lstrip('/')/'memory.max'
    value=limit.read_text().strip()
    if not value.isdigit() or not 1_000_000_000<=int(value)<=4_000_000_000:
        raise RuntimeError('CPU diagnostic requires an isolated cgroup MemoryMax between 1 and 4 GB')
    stats={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
    if stats['MemAvailable']<min_available_mb*1024:
        raise RuntimeError('Insufficient available RAM; leave Studio alone and retry the same run later')
    return int(value)


class AcousticCPU:
    def __init__(self,weights,threads):
        os.environ['CUDA_VISIBLE_DEVICES']=''
        import torch
        import librosa
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        self.torch,self.librosa=torch,librosa
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        self.gen=S3Gen().cpu().eval()
        self.gen.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.ref_limit=ChatterboxMultilingualTTS.DEC_COND_LEN
        self.references={}
        self.provenance={
            'packages':{name:importlib.metadata.version(name) for name in
                        ('torch','torchaudio','chatterbox-tts','s3tokenizer','librosa','soundfile','numpy')},
            'source_sha256':{str(p):digest(p) for p in {Path(inspect.getfile(type(self.gen))),
                Path(inspect.getfile(type(self.gen.tokenizer))),Path(inspect.getfile(type(self.gen.flow))),
                Path(inspect.getfile(type(self.gen.flow.decoder))),Path(inspect.getfile(ChatterboxMultilingualTTS))}},
            'cpu_threads':threads,'deterministic_algorithms':True,'reference_samples_24k':self.ref_limit}

    def reference(self,path):
        signal,_=self.librosa.load(path,sr=24000)
        # Same decoder reference construction as installed mtl_tts.prepare_conditionals.
        with self.torch.inference_mode():
            self.references[str(path)]=self.gen.embed_ref(signal[:self.ref_limit],24000,device='cpu')

    def tokenize(self,signal):
        with self.torch.inference_mode():
            tokens,lengths=self.gen.tokenizer(self.torch.from_numpy(signal).float()[None,:])
        from chatterbox.models.s3tokenizer import SPEECH_VOCAB_SIZE
        tokens=tokens[:,:int(lengths[0])].long().contiguous()
        if tokens.numel()==0 or not bool(((tokens>=0)&(tokens<SPEECH_VOCAB_SIZE)).all()):
            raise ValueError('native speech tokenizer returned empty/invalid content tokens')
        return tokens

    def render(self,tokens,path,seed,steps):
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            output,_=self.gen.inference(speech_tokens=tokens.clone(),ref_dict=self.references[str(path)],
                                        n_cfm_timesteps=steps)
        return output.squeeze(0).detach().cpu().numpy().astype(np.float32)


def run(args,backend_factory=AcousticCPU,budget_check=cpu_budget,idle_check=wait_idle,
        execution_metadata=None,reference_labels=('original','clean')):
    # The default stays CPU-only and guarded. An isolated Colab adapter must
    # explicitly identify its different arithmetic; never label GPU output CPU.
    if execution_metadata is not None:
        if (set(execution_metadata)!={'device','isolation','accelerator'}
                or execution_metadata['device']!='cuda'
                or execution_metadata['isolation']!='colab_L4'):
            raise ValueError('invalid isolated CUDA execution metadata')
    if (len(reference_labels)!=2 or len(set(reference_labels))!=2
            or any(not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',label) for label in reference_labels)):
        raise ValueError('need two distinct safe reference labels')
    if not args.seeds or len(args.seeds)!=len(set(args.seeds)) or any(s<0 for s in args.seeds):
        raise ValueError('need unique nonnegative seeds')
    if not 1<=args.cfm_steps<=30 or not 1<=args.threads<=2 or args.idle_grace<0:
        raise ValueError('invalid CPU diagnostic settings')
    manifest=read_jsonl(args.manifest)
    rows=[r for r in manifest if r['prompt_id'] in set(args.items)]
    if len(rows)!=len(set(args.items)) or len({r['prompt_id'] for r in rows})!=len(rows):
        raise ValueError('require exactly one native take per requested item')
    references=dict(zip(reference_labels,(args.ref_original,args.ref_clean)))
    assets={str(path):digest(path) for path in (args.weights,*references.values())}
    for row in rows:
        path=args.audio_root/row['audio']
        if digest(path)!=row['audio_sha256']:raise ValueError('native waveform changed')
        info=sf.info(path)
        if info.samplerate!=16000 or info.channels!=1 or info.subtype!='PCM_16':
            raise ValueError('prepare antialiased mono PCM16 16k inputs first')
    limit=budget_check()
    idle_check(args.server,args.studio,args.idle_grace)
    backend=backend_factory(args.weights,args.threads)
    common={'schema':'matched_cpu_codec_v1','manifest_sha256':digest(args.manifest),
        'items':[r['prompt_id'] for r in rows],'repeats':len(args.seeds),'seeds':args.seeds,
        'assets_sha256':assets,'probe_code_sha256':digest(Path(__file__)),
        'T3_bypassed':True,'eligible_for_training':False,'evaluation_role':'codec_bottleneck_diagnostic',
        'source_rate':16000,'output_rate':24000,'device':'cpu','memory_max_bytes':limit,
        'cfm_steps':args.cfm_steps,'runtime':backend.provenance,
        'seed_control':'torch.manual_seed reset before each reference with identical content tokens',
        'limitations':['CPU diagnostic is not identical to GPU arithmetic.',
                       'Only the paired reference differs; tokenizer, decoder weights, CFM steps and seeds are fixed.',
                       'This tests tokenizer plus decoder, not T3 or naturalness; requires native listening.']}
    if execution_metadata is not None:
        common.update(schema='matched_cuda_codec_v1',device='cuda',memory_max_bytes=None,
            isolation=execution_metadata['isolation'],accelerator=execution_metadata['accelerator'],
            limitations=['Isolated Colab CUDA run; do not pool with previous CPU diagnostic results.',
                'Only the paired reference differs; tokenizer, decoder weights, CFM steps and requested seeds are fixed.',
                'Different reference lengths can yield different flow-noise shapes despite equal seeds.',
                'This tests the tokenizer plus acoustic decoder together, not a decoder-only cause.',
                'No naturalness approval, training eligibility or production promotion follows.'])
    states={}
    for label,path in references.items():
        out=args.out/label;out.mkdir(parents=True,exist_ok=True)
        identity={**common,'target_reference':label,'target_reference_sha256':digest(path)}
        config=out/'run.json'
        if config.exists() and json.loads(config.read_text())['identity']!=identity:
            raise ValueError('matched codec recipe changed; preserve old output and choose a fresh run')
        write_json(config,{'identity':identity})
        journal=out/'conversions.jsonl'
        previous=read_jsonl(journal) if journal.exists() else []
        done={(r['prompt_id'],r['repeat']):r for r in previous}
        expected={(row['prompt_id'],i) for row in rows for i in range(len(args.seeds))}
        if len(previous)!=len(done) or set(done)-expected:raise ValueError('invalid prior diagnostic keys')
        for key,row in done.items():
            if digest(out/row['audio'])!=row['audio_sha256']:raise ValueError('previous waveform changed')
            source=next(r for r in rows if r['prompt_id']==key[0])
            if row['source_sha256']!=source['audio_sha256'] or row['seed']!=args.seeds[key[1]]:
                raise ValueError('previous source/seed changed')
        states[label]=(out,identity,journal,done)
        budget_check();idle_check(args.server,args.studio,args.idle_grace)
        backend.reference(path)
    for row in rows:
        signal,_=sf.read(args.audio_root/row['audio'],dtype='float32')
        budget_check();idle_check(args.server,args.studio,args.idle_grace)
        tokens=backend.tokenize(signal)
        array=tokens.detach().cpu().numpy().astype('<i8',copy=False)
        token_hash=hashlib.sha256(array.tobytes()).hexdigest()
        for repeat,seed in enumerate(args.seeds):
            for label,path in references.items():
                out,identity,journal,done=states[label]
                key=(row['prompt_id'],repeat)
                if key in done:
                    if done[key]['content_tokens_sha256']!=token_hash:raise ValueError('content tokenizer changed')
                    continue
                budget_check();idle_check(args.server,args.studio,args.idle_grace)
                started=time.monotonic()
                output=backend.render(tokens,path,seed,args.cfm_steps)
                if output.ndim!=1 or not len(output) or not np.isfinite(output).all():
                    raise ValueError('invalid decoder waveform')
                if np.max(np.abs(output))>=1:raise ValueError('decoder would clip PCM16; do not normalize it silently')
                name=f"{row['prompt_id']}-codec-r{repeat}.wav"
                temp=out/(name+'.tmp')
                sf.write(temp,output,24000,subtype='PCM_16',format='WAV');temp.replace(out/name)
                result={**row,'repeat':repeat,'seed':seed,'reference':label,'audio':name,
                    'source_sha256':row['audio_sha256'],'audio_sha256':digest(out/name),
                    'content_tokens_sha256':token_hash,'content_tokens':int(array.size),
                    'audio_s':len(output)/24000,'wall_s':time.monotonic()-started,
                    'evaluation_role':'codec_bottleneck_diagnostic','eligible_for_training':False}
                with journal.open('a') as stream:
                    stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
                    stream.flush();os.fsync(stream.fileno())
                done[key]=result
                print(json.dumps({'reference':label,'prompt':row['prompt_id'],'seed':seed,
                    'completed':sum(len(v[3]) for v in states.values()),'total':len(rows)*len(args.seeds)*2}),flush=True)
    for out,identity,_,done in states.values():
        write_json(out/'complete.json',{'identity':identity,'completed':len(done)})
    write_json(args.out/'matched_complete.json',{'identity':common,'completed':sum(len(v[3]) for v in states.values())})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','audio-root','out','weights','ref-original','ref-clean'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--items',nargs='+',default=['oq-05','oq-06'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1])
    parser.add_argument('--cfm-steps',type=int,default=10)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--idle-grace',type=float,default=5)
    parser.add_argument('--server',default='http://127.0.0.1:8000')
    parser.add_argument('--studio',default='http://127.0.0.1:8900')
    run(parser.parse_args())


if __name__=='__main__':main()
