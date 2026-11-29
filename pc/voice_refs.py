"""Voice conditioning shared by the landing / showcase / eval scripts.

"Hybrid" voice (as the Studio's arif-hybrid in tools/tts-server): T3 conditioning (speaker embedding + prompt tokens:
what is said and how it is phrased) from the product reference, S3Gen prompt (how it sounds) from a cleaner recording
of the same speaker. models/refs/arif.wav DNSMOS OVRL 2.60, arif-clean.wav 3.37.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OWNER_T3 = ROOT / "models/refs/arif.wav"
OWNER_GEN = ROOT / "models/refs/arif-clean.wav"


def prepare_voice(engine, t3_ref, gen_ref=None, exaggeration: float = 0.5):
    """Sets engine.conds for t3_ref, with the S3Gen half taken from gen_ref when given; returns engine.conds."""
    engine.prepare_conditionals(str(t3_ref), exaggeration=exaggeration)
    if gen_ref and Path(gen_ref) != Path(t3_ref):
        t3 = engine.conds.t3
        engine.prepare_conditionals(str(gen_ref), exaggeration=exaggeration)
        engine.conds = type(engine.conds)(t3, engine.conds.gen)
    return engine.conds
