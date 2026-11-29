import base64
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

from question_recorder import Collection, HERE, inspect_wav


def audio(rate=48000, channels=1, seconds=1, constant=None):
    output = io.BytesIO()
    samples = [constant if constant is not None else round(5000*math.sin(2*math.pi*180*i/rate))
               for i in range(round(rate*seconds))]
    with wave.open(output, "wb") as f:
        f.setnchannels(channels); f.setsampwidth(2); f.setframerate(rate)
        f.writeframes(struct.pack("<"+"h"*len(samples)*channels, *[s for s in samples for _ in range(channels)]))
    return output.getvalue()


class RecorderTest(unittest.TestCase):
    def test_original_format_consent_pending_review_and_immutable_retakes(self):
        with tempfile.TemporaryDirectory() as folder:
            collection = Collection(folder)
            prompt_id = collection.spec["prompts"][0]["id"]
            payload = {"prompt_id":prompt_id, "prompts_sha256":collection.spec_hash,
                       "consent":True,"self_checked":True,"wav_base64":base64.b64encode(audio()).decode()}
            first = collection.save(payload)
            second = collection.save(payload)
            self.assertNotEqual(first["take"], second["take"])
            rows = collection.rows()
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(not r["eligible_for_training"] for r in rows))
            self.assertTrue(all(r["sample_rate"] == 48000 for r in rows))
            self.assertEqual(collection.state()["completed"], 1)
            self.assertEqual(collection.state()["takes"], 2)
            self.assertTrue(all((Path(folder)/r["audio"]).is_file() for r in rows))
            for bad in ({"consent":False},{"self_checked":False},{"prompts_sha256":"changed"},
                        {"prompt_id":"../outside"},{"wav_base64":"not valid base64"}):
                with self.assertRaises(ValueError): collection.save({**payload,**bad})
            self.assertEqual(len(collection.rows()), 2)

    def test_silent_clipped_stereo_and_truncated_audio_are_rejected(self):
        for wav in (audio(constant=0), audio(constant=32767), audio(channels=2), audio(seconds=.2), audio()[:-100]):
            with self.assertRaises(ValueError): inspect_wav(wav)
        self.assertEqual(inspect_wav(audio(rate=44100))["sample_rate"],44100)

    def test_recording_script_has_no_frozen_benchmark_overlap_or_group_leak(self):
        sys.path.insert(0,str(HERE.parents[1]/"training/tts"))
        from mine_question_data import lexical
        spec=json.loads((HERE/"question_prompts_v1.json").read_text())
        benchmark=HERE.parents[1]/"training/tts/benchmarks/question_eval_v1.jsonl"
        blocked={lexical(json.loads(s)["text"]) for s in benchmark.read_text().splitlines()}
        self.assertEqual(len(spec["prompts"]),24)
        self.assertFalse(blocked & {lexical(p["text"]) for p in spec["prompts"]})
        groups={}
        for p in spec["prompts"]:
            groups.setdefault(p["group"],set()).add(p["split"])
        self.assertTrue(all(len(splits)==1 for splits in groups.values()))
        self.assertEqual(sum(p["type"]=="Q_ECHO" and p["split"]=="diagnostic_only" for p in spec["prompts"]),4)


if __name__ == "__main__": unittest.main()
