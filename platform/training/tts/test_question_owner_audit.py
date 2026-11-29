import base64
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

import numpy as np

from audit_owner_question_recordings import RECORDER, scan, reference_bounds
from question_recorder import Collection
from question_lab import HERE


def fake_wav():
    samples=np.sin(2*np.pi*180*np.arange(48000)/48000)*6000
    buffer=io.BytesIO()
    with wave.open(buffer,"wb") as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(48000)
        f.writeframes(struct.pack("<"+"h"*len(samples),*samples.astype(int)))
    return base64.b64encode(buffer.getvalue()).decode()


class OwnerAuditTest(unittest.TestCase):
    def test_quiet_background_is_not_the_phrase_boundary(self):
        sr=16000; t=np.arange(sr*4)/sr
        y=.001*np.sin(2*np.pi*55*t)
        voiced=(t>=1)&(t<3)
        y[voiced]+=.1*np.sin(2*np.pi*150*t[voiced])
        start,end,noise=reference_bounds(y,sr)
        self.assertTrue(.9<start<1.1)
        self.assertTrue(2.9<end<3.1)
        self.assertGreater(noise,0)

    def save(self,collection,prompt):
        return collection.save({"consent":True,"self_checked":True,"prompts_sha256":collection.spec_hash,
                                "prompt_id":prompt,"wav_base64":fake_wav()})

    def test_real_contract_checks_without_an_asr_or_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); collection=Collection(root)
            self.save(collection,"oq-01"); self.save(collection,"oq-02")
            rows=scan(root,RECORDER/"question_prompts_v1.json",HERE/"benchmarks/question_eval_v1.jsonl")
            self.assertEqual(len(rows),2)
            self.assertEqual({r["planned_split"] for r in rows},{"train"})
            self.assertTrue(all(not r["eligible_for_training"] for r in rows))
            path=root/rows[0]["audio"]
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"modified"):
                scan(root,RECORDER/"question_prompts_v1.json",HERE/"benchmarks/question_eval_v1.jsonl")

    def test_same_words_different_punctuation_cannot_leak_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            spec=json.loads((RECORDER/"question_prompts_v1.json").read_text())
            spec["prompts"][1]["group"]="different-source"
            spec["prompts"][1]["split"]="validation"
            prompts=root/"prompts.json";prompts.write_text(json.dumps(spec))
            collection=Collection(root/"data",prompts)
            self.save(collection,"oq-01");self.save(collection,"oq-02")
            with self.assertRaisesRegex(ValueError,"leakage"):
                scan(root/"data",prompts,HERE/"benchmarks/question_eval_v1.jsonl")


if __name__ == "__main__":unittest.main()
