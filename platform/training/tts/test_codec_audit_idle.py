"""Scheduling guards must run before ASR loading and before pending clips."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import audit_question_codec as audit
from question_lab import digest


class CodecAuditIdleTest(unittest.TestCase):
    def fixture(self,p):
        native=p/'native';native.mkdir();run=p/'run';run.mkdir();model=p/'asr';model.mkdir()
        (model/'fixture.bin').write_bytes(b'not real ASR')
        sf.write(native/'native.wav',np.ones(16000)*.05,16000,subtype='PCM_16')
        row={'prompt_id':'oq-06','text':'Salam','question_type':'Q_YN',
             'audio':'native.wav','audio_sha256':digest(native/'native.wav')}
        (native/'manifest.jsonl').write_text(json.dumps(row)+'\n')
        identity={'items':['oq-06'],'repeats':1,'manifest_sha256':digest(native/'manifest.jsonl'),
                  'T3_bypassed':True,'target_reference':'original','limitations':[]}
        (run/'run.json').write_text(json.dumps({'identity':identity}))
        (run/'complete.json').write_text(json.dumps({'identity':identity,'completed':1}))
        sf.write(run/'converted.wav',np.ones(24000)*.05,24000,subtype='PCM_16')
        converted={**row,'audio':'converted.wav','source_sha256':row['audio_sha256'],
                   'audio_sha256':digest(run/'converted.wav'),'repeat':0}
        (run/'conversions.jsonl').write_text(json.dumps(converted)+'\n')
        return Namespace(run=run,native_root=native,stt_model=model,out=p/'out',threads=2)

    def test_yields_before_model_and_each_pending_clip(self):
        with tempfile.TemporaryDirectory() as d:
            args=self.fixture(Path(d));calls=[]
            contour={'reliable':False,'trace':{'f0_hz':[],'times_s':[],'duration_s':1.}}
            with patch.object(audit,'Scorer') as scorer,patch.object(audit,'analyze_audio',return_value=contour),patch.object(audit,'reference_bounds',return_value=(0.,1.,None)):
                scorer.return_value.transcribe.return_value=('Salam',[])
                audit.analyze(args,idle_check=lambda:calls.append('idle'))
                self.assertEqual(len(calls),3)
                self.assertEqual(scorer.return_value.transcribe.call_count,2)
            summary=json.loads((args.out/'summary.json').read_text())
            self.assertFalse(summary['automatic_production_promotion'])

    def test_rejected_guard_never_loads_asr(self):
        with tempfile.TemporaryDirectory() as d:
            args=self.fixture(Path(d))
            def guard():raise RuntimeError('not idle')
            with patch.object(audit,'Scorer') as load,self.assertRaisesRegex(RuntimeError,'not idle'):
                audit.analyze(args,idle_check=guard)
            load.assert_not_called()


if __name__=='__main__':unittest.main()
