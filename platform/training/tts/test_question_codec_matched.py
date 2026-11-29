import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import question_codec_matched as probe
from question_lab import digest,read_jsonl


class Tokens:
    def __init__(self):self.array=np.array([[2,4,7]],dtype=np.int64)
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return self.array


class MatchedCodecTest(unittest.TestCase):
    def fixture(self,root):
        sf.write(root/'native.wav',np.ones(16000)*.05,16000,subtype='PCM_16')
        row={'prompt_id':'oq-06','text':'Açarı qoymusuz?','question_type':'Q_YN',
             'audio':'native.wav','audio_sha256':digest(root/'native.wav')}
        (root/'manifest.jsonl').write_text(json.dumps(row)+'\n')
        for name in ('weights.pt','original.wav','clean.wav'):(root/name).write_bytes(name.encode())
        return argparse.Namespace(manifest=root/'manifest.jsonl',audio_root=root,out=root/'out',
            weights=root/'weights.pt',ref_original=root/'original.wav',ref_clean=root/'clean.wav',
            items=['oq-06'],seeds=[0,1],cfm_steps=10,threads=2,idle_grace=0,server='test',studio='test')

    def test_matched_reference_seed_tokens_and_hash_checked_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);args=self.fixture(root);calls=[]
            class Backend:
                provenance={'fixture_only':True}
                def __init__(self,*_):pass
                def reference(self,path):pass
                def tokenize(self,signal):return Tokens()
                def render(self,tokens,path,seed,steps):
                    calls.append((path.name,seed,steps,tokens.numpy().tolist()))
                    return np.ones(24000,dtype=np.float32)*.05
            options={'backend_factory':Backend,'budget_check':lambda:3758096384,'idle_check':lambda *_:None}
            probe.run(args,**options)
            self.assertEqual([(p,s) for p,s,*_ in calls],[('original.wav',0),('clean.wav',0),('original.wav',1),('clean.wav',1)])
            all_rows=[read_jsonl(args.out/label/'conversions.jsonl') for label in ('original','clean')]
            for a,b in zip(*all_rows):
                self.assertEqual(a['content_tokens_sha256'],b['content_tokens_sha256'])
                self.assertEqual(a['seed'],b['seed'])
                self.assertFalse(a['eligible_for_training'])
            probe.run(args,**options)
            self.assertEqual(len(calls),4)
            (args.out/'clean'/all_rows[1][0]['audio']).write_bytes(b'corrupt fixture')
            with self.assertRaisesRegex(ValueError,'previous waveform changed'):probe.run(args,**options)

    def test_no_weights_load_without_resource_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.fixture(Path(directory))
            def reject():raise RuntimeError('no memory limit')
            with patch.object(probe,'AcousticCPU') as load:
                with self.assertRaisesRegex(RuntimeError,'no memory limit'):
                    probe.run(args,budget_check=reject)
                load.assert_not_called()

    def test_invalid_cuda_metadata_rejected_before_any_load(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.fixture(Path(directory))
            def load(*_):self.fail('Must not load weights')
            with self.assertRaisesRegex(ValueError,'execution metadata'):
                probe.run(args,backend_factory=load,execution_metadata={'device':'cuda'})

    def test_explicit_cuda_identity_is_not_mislabeled_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.fixture(Path(directory))
            class Backend:
                provenance={'fixture_only':True}
                def __init__(self,*_):pass
                def reference(self,path):pass
                def tokenize(self,signal):return Tokens()
                def render(self,*_):return np.ones(24000,dtype=np.float32)*.05
            probe.run(args,backend_factory=Backend,budget_check=lambda:20000000000,
                idle_check=lambda *_:None,execution_metadata={
                    'device':'cuda','isolation':'colab_L4','accelerator':{'fixture_only':True}})
            identity=json.loads((args.out/'matched_complete.json').read_text())['identity']
            self.assertEqual(identity['schema'],'matched_cuda_codec_v1')
            self.assertEqual(identity['device'],'cuda')
            self.assertIsNone(identity['memory_max_bytes'])
            self.assertTrue(identity['T3_bypassed'])
            self.assertFalse(identity['eligible_for_training'])

    def test_real_budget_guard_rejects_unbounded_cgroup(self):
        def read(path,*_,**__):
            if str(path)=='/proc/self/cgroup':return '0::/fixture\n'
            if str(path).endswith('/memory.max'):return 'max\n'
            raise AssertionError(path)
        with patch.object(Path,'read_text',read),self.assertRaisesRegex(RuntimeError,'isolated cgroup'):
            probe.cpu_budget()

    def test_unsafe_or_duplicate_arm_labels_rejected_before_load(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.fixture(Path(directory))
            for labels in [('same','same'),('../escape','valid'),('only',)]:
                with self.assertRaisesRegex(ValueError,'reference labels'):
                    probe.run(args,reference_labels=labels)

    def test_custom_reference_identity_preserves_real_arm_names(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.fixture(Path(directory))
            class Backend:
                provenance={'fixture_only':True}
                def __init__(self,*_):pass
                def reference(self,*_):pass
                def tokenize(self,*_):return Tokens()
                def render(self,*_):return np.ones(24000,dtype=np.float32)*.05
            labels=('product_clean','independent_owner')
            probe.run(args,backend_factory=Backend,budget_check=lambda:3758096384,
                idle_check=lambda *_:None,reference_labels=labels)
            for label in labels:
                identity=json.loads((args.out/label/'run.json').read_text())['identity']
                self.assertEqual(identity['target_reference'],label)
                self.assertEqual({r['reference'] for r in read_jsonl(args.out/label/'conversions.jsonl')},{label})
            self.assertFalse((args.out/'original').exists())


if __name__=='__main__':unittest.main()
