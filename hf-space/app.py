"""Avaz on Hugging Face Spaces (ZeroGPU): the always-on public text-to-speech demo for when the owner's PC is off.

The Space gets a GPU slice only while a request runs (`@spaces.GPU`), so idle time costs nothing beyond HF PRO ($9/month).
Weights: the Chatterbox base files from ResembleAI/chatterbox + the Avaz T3 checkpoint from the public model repo
(Space variable AVAZ_MODEL_REPO, e.g. "<user>/avaz-tts"; HF_TOKEN only if that repo is made private again).
Code: code/ holds cb_models.py, az_tts_text.py, rerank.py, prosody_stats.py and tts_plan.py (copied by prepare.ps1).
"""
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import spaces
from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from az_tts_text import normalize  # noqa: E402
from cb_models import load_engine, tokenizer_json  # noqa: E402
from rerank import synthesize  # noqa: E402
from tts_plan import plan_chunks  # noqa: E402

BASE = Path(snapshot_download("ResembleAI/chatterbox", allow_patterns=[
    "ve.pt", "s3gen.pt", "t3_mtl23ls_v2.safetensors", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"]))
REPO = os.environ.get("AVAZ_MODEL_REPO", "ArifBabayev/avaz-tts")
TOKEN = os.environ.get("HF_TOKEN")
CKPT = Path(hf_hub_download(REPO, "t3_mtl23ls_v2.safetensors", token=TOKEN)).parent
VOICES = {"Avaz · kişi": hf_hub_download(REPO, "refs/arif.wav", token=TOKEN),
          "Avaz · qadın": hf_hub_download(REPO, "refs/female2.wav", token=TOKEN)}
GEN = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2}
TOK = tokenizer_json(BASE, "az", HERE / "tokenizer")
ENGINE = load_engine(BASE, "cuda", CKPT, TOK, "az")
EXAMPLES = [
    "Salam, Kontakt çağrı mərkəzinə xoş gəlmisiniz. Sizə necə kömək edə bilərəm?",
    "Sifarişiniz artıq yola çıxıb?",
    "Kuryer sabah saat on birdən on dördə qədər ünvanınıza çatacaq.",
    "Narahat olmayın, bu məsələni indi birlikdə həll edəcəyik.",
]


@spaces.GPU(duration=60)
def tts(text: str, voice: str):
    text = (text or "").strip()[:400]
    if not text:
        raise gr.Error("Mətn yazın.")
    ENGINE.prepare_conditionals(VOICES[voice], exaggeration=0.5)
    parts = []
    for i, ch in enumerate(plan_chunks(normalize(text))):
        wav, _ = synthesize(ENGINE, ch.text, language_id="az", best_of=1, retries=3, seed=i, gen_kwargs=GEN)
        parts += [np.asarray(wav, np.float32), np.zeros(int(ENGINE.sr * ch.gap_ms / 1000), np.float32)]
    return ENGINE.sr, np.concatenate(parts)


with gr.Blocks(title="Avaz — Azərbaycanca danışan süni intellekt") as demo:
    gr.Markdown("## Avaz\nAzərbaycan dilində mətni təbii səsə çevirir.")
    with gr.Row():
        inp = gr.Textbox(label="Mətn", lines=4, value=EXAMPLES[0])
        voice = gr.Radio(list(VOICES), value="Avaz · kişi", label="Səs")
    out = gr.Audio(label="Nəticə", autoplay=True)
    gr.Button("Səsləndir", variant="primary").click(tts, [inp, voice], out)
    gr.Examples(EXAMPLES, inp)

demo.queue(max_size=20).launch()
