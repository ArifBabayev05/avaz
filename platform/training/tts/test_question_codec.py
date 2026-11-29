import argparse
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
import numpy as np

import question_codec_probe as probe
from audit_question_codec import compare_traces
from question_lab import digest


def wav(rate):
    buffer=io.BytesIO()
    with wave.open(buffer,"wb") as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate)
        f.writeframes(b"\x01\x00"*rate)
    return buffer.getvalue()


class CodecProbeTest(unittest.TestCase):
    def test_shape_comparison_ignores_register_shift_but_not_missing_pitch(self):
        time=np.linspace(0,2,201)
        hz=130*2**(3*np.sin(time*np.pi)/12)
        a={"times_s":time.tolist(),"f0_hz":hz.tolist(),"duration_s":2}
        b={**a,"f0_hz":(hz*2).tolist()}
        result=compare_traces(a,b)
        self.assertAlmostEqual(result["pitch_correlation"],1)
        self.assertAlmostEqual(result["median_abs_shape_difference_st"],0)
        missing=compare_traces(a,{**b,"f0_hz":[None]*len(time)})
        self.assertIsNone(missing["pitch_correlation"])
        self.assertIsNone(missing["median_abs_shape_difference_st"])

    def test_no_t3_request_and_hash_checked_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/"base").mkdir()
            (root/"base/s3gen.pt").write_bytes(b"test acoustic asset")
            (root/"ref.wav").write_bytes(b"test reference")
            (root/"input.wav").write_bytes(wav(16000))
            row={"prompt_id":"oq-01","text":"Sənədləri mühasibə göndərmisiz.","question_type":"DECL",
                 "audio":"input.wav","audio_sha256":digest(root/"input.wav")}
            (root/"manifest.jsonl").write_text(json.dumps(row)+"\n")
            args=argparse.Namespace(manifest=root/"manifest.jsonl",audio_root=root,out=root/"out",items=["oq-01"],
                                    repeats=2,idle_grace=5,server="http://127.0.0.1:8000",studio="http://127.0.0.1:8900")
            health={"status":"ready","model":"test-resident","base":str(root/"base"),"ref":str(root/"ref.wav")}
            class Response:
                headers={"X-VC-Source-S":"1","X-VC-Audio-S":"1","X-VC-Wall-S":".1"}
                def __enter__(self):return self
                def __exit__(self,*_):pass
                def read(self):return wav(24000)
            with patch.object(probe,"get_json",return_value=health),patch.object(probe,"wait_idle",return_value=health), \
                 patch.object(probe.urllib.request,"urlopen",return_value=Response()) as request:
                probe.run(args)
                self.assertEqual(request.call_count,2)
                self.assertEqual(request.call_args.args[0].full_url,"http://127.0.0.1:8000/vc")
                self.assertEqual(request.call_args.args[0].data,wav(16000))
                probe.run(args)
                self.assertEqual(request.call_count,2)
            complete=json.loads((args.out/"complete.json").read_text())
            self.assertTrue(complete["identity"]["T3_bypassed"])
            self.assertFalse(complete["identity"]["eligible_for_training"])
            self.assertEqual(complete["completed"],2)


if __name__ == "__main__":unittest.main()
