import json
from pathlib import Path
import tempfile
import unittest

from question_codec_pc_audit import verified_summary
from question_lab import digest


class VerifiedBranchTests(unittest.TestCase):
    def fixture(self,p,extra_reference=False):
        n=p/'native_sources';n.mkdir();r=p/'conversions/original';r.mkdir(parents=True)
        a=p/'audit/original';a.mkdir(parents=True)
        (n/'n.wav').write_bytes(b'native fixture');(r/'c.wav').write_bytes(b'codec fixture')
        native={'prompt_id':'x','audio':'n.wav','audio_sha256':digest(n/'n.wav')}
        converted={'prompt_id':'x','audio':'c.wav','repeat':0,'audio_sha256':digest(r/'c.wav')}
        natives=[native]
        if extra_reference:
            (n/'ref.wav').write_bytes(b'excluded reference fixture')
            natives.append({'prompt_id':'ref','audio':'ref.wav','audio_sha256':digest(n/'ref.wav')})
        (n/'manifest.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in natives))
        (r/'conversions.jsonl').write_text(json.dumps(converted)+'\n')
        ident={'manifest_sha256':digest(n/'manifest.jsonl'),'items':['x']}
        (r/'run.json').write_text(json.dumps({'identity':ident}))
        (r/'complete.json').write_text(json.dumps({'identity':ident,'completed':1}))
        measurements=[{'key':'x:native','audio_sha256':native['audio_sha256']},
                      {'key':'x:codec:0','audio_sha256':converted['audio_sha256']}]
        (a/'measurements.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in measurements))
        cfg={'run_sha256':digest(r/'run.json'),'conversions_sha256':digest(r/'conversions.jsonl')}
        (a/'analysis_config.json').write_text(json.dumps(cfg))
        summary={'measurements_sha256':digest(a/'measurements.jsonl'),
                 'config_sha256':digest(a/'analysis_config.json')}
        (a/'summary.json').write_text(json.dumps(summary))
        return summary

    def test_complete_branch_verified_without_asr(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);expected=self.fixture(root)
            self.assertEqual(verified_summary(root,'original'),expected)

    def test_changed_waveform_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            (root/'conversions/original/c.wav').write_bytes(b'changed')
            with self.assertRaises(AssertionError):verified_summary(root,'original')

    def test_changed_measurement_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            (root/'audit/original/measurements.jsonl').write_text('{}\n')
            with self.assertRaises(AssertionError):verified_summary(root,'original')

    def test_excluded_reference_not_required_as_native_measurement(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);expected=self.fixture(root,extra_reference=True)
            self.assertEqual(verified_summary(root,'original'),expected)
            (root/'native_sources/ref.wav').write_bytes(b'mutated excluded reference')
            with self.assertRaises(AssertionError):verified_summary(root,'original')


if __name__=='__main__':unittest.main()
