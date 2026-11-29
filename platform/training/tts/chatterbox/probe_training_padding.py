"""Read-only tiny-tensor probe of installed T3 text-padding positions; no weights."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from chatterbox.models.t3 import T3


def fake(batch):
    text=torch.nn.Embedding(300,1);speech=torch.nn.Embedding(1000,1)
    with torch.no_grad():
        text.weight[:,0]=torch.arange(300)
        speech.weight[:,0]=1000+torch.arange(1000)
    return SimpleNamespace(prepare_conditioning=lambda _:torch.zeros(batch,1,1),
        text_emb=text,speech_emb=speech,hp=SimpleNamespace(input_pos_emb='none'))


def probe():
    assert not torch.cuda.is_available(),'Run with CUDA_VISIBLE_DEVICES empty'
    torch.set_num_threads(1)
    # 0 is the real text-EOS ID and also collate's padding value.
    text=torch.tensor([[255,3,0,0],[255,3,4,0]])
    speech=torch.tensor([[998,11,999],[998,21,999]])
    with torch.no_grad():
        batch,cond=T3.prepare_input_embeds(fake(2),t3_cond=None,text_tokens=text,speech_tokens=speech)
        single,_=T3.prepare_input_embeds(fake(1),t3_cond=None,text_tokens=text[:1,:3],speech_tokens=speech[:1])
    batch_values=batch[0,:,0].tolist();single_values=single[0,:,0].tolist()
    # Toy speech embedding998 is1998,distinct from every text embedding.
    batch_start=batch_values.index(1998.);single_start=single_values.index(1998.)
    assert batch_start==cond+4==5 and single_start==cond+3==4
    source=Path(inspect.getfile(T3)).read_bytes()
    tree=ast.parse(source.decode())
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='T3')
    forward=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='forward')
    backbone_calls=[node for node in ast.walk(forward) if isinstance(node,ast.Call)
        and isinstance(node.func,ast.Attribute) and node.func.attr=='forward'
        and isinstance(node.func.value,ast.Attribute) and node.func.value.attr=='tfmr']
    assert len(backbone_calls)==1
    keywords=[k.arg for k in backbone_calls[0].keywords]
    return {'installed_t3_sha256':hashlib.sha256(source).hexdigest(),
        'probe_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'batch_short_row_embeddings':batch_values,'single_unpadded_row_embeddings':single_values,
        'batch_speech_start':batch_start,'single_speech_start':single_start,
        'text_padding_before_speech':batch_start-single_start,
        'explicit_backbone_attention_mask':'attention_mask' in keywords,
        'model_weights_loaded':False,'GPU_used':False,'production_changed':False,
        'finding':'Installed input packing retains padded text positions before speech; forward passes no explicit padding attention mask.',
        'caveat':'Structural mismatch only,not proof of the cause of question-naturalness failures. Do not mix a packing change into a claimed BOS-only ablation.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    result=probe()
    with parser.parse_args().out.open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))
