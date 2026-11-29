"""fast_t3 decode-step variants on the product T3: fused q/k/v + gate/up matmuls, torch.compile on top.
Logit agreement (fp32, vs HuggingFace), graph replay ms per step (bf16), and STT read-back of the fastest variant.
WSL: ~/azcall/venv/bin/python bench_fast_t3_v2.py"""
import copy
import json
import sys
import time
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "azcall/repo/training/tts/chatterbox"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def replay_ms(fast, torch, n=200):
    with torch.inference_mode():
        e = torch.zeros(2, 1, fast.C, device="cuda", dtype=fast.dtype)
        for _ in range(5):
            fast.step(e, 300)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fast.step(e, 300)
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / n * 1000, 2)


def main():
    import torch
    from cb_models import TOKENIZER_FILE, load_engine, set_repetition_guard

    import fast_t3

    set_repetition_guard("relaxed")
    ckpt = HOME / "azcall/models/avaz-5-s1250"
    base = next((HOME / "azcall/hf/hub/models--ResembleAI--chatterbox/snapshots").iterdir())
    engine = load_engine(base, "cuda", ckpt, ckpt / TOKENIZER_FILE, "az")
    engine.prepare_conditionals(str(HOME / "azcall/repo/work/tts-data/chatterbox-v1/refs/arif.wav"), exaggeration=0.5)
    t3 = engine.t3
    toks = engine.tokenizer.text_to_tokens("Sifarişiniz artıq yoldadır, təxminən yarım saata çatacaq.", language_id="az").to("cuda")
    toks = torch.cat([toks, toks])
    toks = torch.nn.functional.pad(toks, (1, 0), value=t3.hp.start_text_token)
    toks = torch.nn.functional.pad(toks, (0, 1), value=t3.hp.stop_text_token)
    res = {}
    with torch.inference_mode():
        f32 = fast_t3.FastT3(t3, fuse=True)
        t3._fast = f32
        res["verify_fp32_fused"] = fast_t3.verify(t3, engine.conds.t3, toks)
        del t3._fast
    print(json.dumps(res), flush=True)
    del f32
    torch.cuda.empty_cache()

    t3b = copy.deepcopy(t3).to(torch.bfloat16)
    for name, kw in (("bf16", dict(fuse=False)), ("bf16_fused", dict(fuse=True)), ("bf16_fused_compiled", dict(fuse=True, compile=True))):
        try:
            fast = fast_t3.FastT3(t3b, **kw)
            t0 = time.perf_counter()
            ms = replay_ms(fast, torch)
            res[name] = {"replay_ms": ms, "first_capture_s": round(time.perf_counter() - t0, 1)}
        except Exception as exc:  # noqa: BLE001
            res[name] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        print(name, json.dumps(res[name]), flush=True)
        fast = None
        torch.cuda.empty_cache()
    (Path(__file__).resolve().parent / "eval/fast_t3_v2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
