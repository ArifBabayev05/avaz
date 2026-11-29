"""Explicit, isolated Colab L4 adapter for the matched native codec diagnostic.

Never starts the T3 model or talks to the serving PC. The CPU runner remains the
default elsewhere; an L4 VRAM guard rejects the serving RTX4070 before weights load.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import os
from pathlib import Path

import numpy as np

from question_lab import digest
from question_codec_matched import run


def gpu_budget(initial=False):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Explicit Colab L4 diagnostic requires CUDA; do not fall back to the serving PC')
    props=torch.cuda.get_device_properties(0)
    if props.name!='NVIDIA L4' or props.total_memory<20*1024**3:
        raise RuntimeError('Only the approved isolated L4 with >=20GiB VRAM is supported')
    free,total=torch.cuda.mem_get_info(0)
    minimum=(16 if initial else 4)*1024**3
    if free<minimum:
        raise RuntimeError('Insufficient free diagnostic VRAM; do not disturb another model')
    return int(free)


class AcousticCUDA:
    def __init__(self,weights,threads):
        gpu_budget(initial=True)
        import torch
        import librosa
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        self.torch,self.librosa=torch,librosa
        torch.set_num_threads(threads);torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.gen=S3Gen().to('cuda').eval()
        self.gen.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.ref_limit=ChatterboxMultilingualTTS.DEC_COND_LEN
        self.references={}
        self.provenance={'packages':{name:importlib.metadata.version(name) for name in
            ('torch','torchaudio','chatterbox-tts','s3tokenizer','librosa','soundfile','numpy')},
            'source_sha256':{str(p):digest(p) for p in {Path(inspect.getfile(type(self.gen))),
                Path(inspect.getfile(type(self.gen.tokenizer))),Path(inspect.getfile(type(self.gen.flow))),
                Path(inspect.getfile(type(self.gen.flow.decoder))),Path(inspect.getfile(ChatterboxMultilingualTTS))}},
            'adapter_sha256':digest(Path(__file__)),'device':'cuda','gpu':torch.cuda.get_device_name(0),
            'cuda':torch.version.cuda,'cpu_threads':threads,'deterministic_algorithms':True,
            'tf32':False,'reference_samples_24k':self.ref_limit}

    def reference(self,path):
        signal,_=self.librosa.load(path,sr=24000)
        with self.torch.inference_mode():
            self.references[str(path)]=self.gen.embed_ref(signal[:self.ref_limit],24000,device='cuda')

    def tokenize(self,signal):
        with self.torch.inference_mode():
            audio=self.torch.from_numpy(signal).float()[None,:].to('cuda')
            tokens,lengths=self.gen.tokenizer(audio)
        from chatterbox.models.s3tokenizer import SPEECH_VOCAB_SIZE
        tokens=tokens[:,:int(lengths[0])].long().contiguous()
        if tokens.numel()==0 or not bool(((tokens>=0)&(tokens<SPEECH_VOCAB_SIZE)).all()):
            raise ValueError('native content tokens are empty/invalid')
        return tokens

    def render(self,tokens,path,seed,steps):
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            output,_=self.gen.inference(speech_tokens=tokens.clone(),ref_dict=self.references[str(path)],
                                      n_cfm_timesteps=steps)
        return output.squeeze(0).detach().cpu().numpy().astype(np.float32)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','audio-root','out','weights','ref-original','ref-clean'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--items',nargs='+',required=True)
    parser.add_argument('--allow-colab-l4',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1])
    parser.add_argument('--cfm-steps',type=int,default=10)
    args=parser.parse_args()
    if not args.allow_colab_l4:parser.error('Explicit --allow-colab-l4 required')
    args.threads=2;args.idle_grace=0;args.server='';args.studio=''
    free=gpu_budget(initial=True)
    import torch
    metadata={'device':'cuda','isolation':'colab_L4','accelerator':{
        'name':torch.cuda.get_device_name(0),'total_bytes':int(torch.cuda.get_device_properties(0).total_memory)}}
    print(f'Isolated L4 preflight free VRAM bytes: {free}',flush=True)
    run(args,backend_factory=AcousticCUDA,budget_check=gpu_budget,idle_check=lambda *_:None,
        execution_metadata=metadata)


if __name__=='__main__':main()
