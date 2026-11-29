import json
from pathlib import Path
import tempfile
import unittest

from native_reference_control_colab import validate_protocol,ARMS
from question_lab import digest


class ControlProtocolTest(unittest.TestCase):
    def fixture(self,root):
        (root/'ref.wav').write_bytes(b'private fixture ref')
        (root/'s3gen.pt').write_bytes(b'fixture weights')
        (root/'product_ref_clean.wav').write_bytes(b'fixture product ref')
        rows=[{'prompt_id':f'oq-{i:02}','audio':'ref.wav','audio_sha256':digest(root/'ref.wav'),
               'consent':True,'eligible_for_training':False} for i in range(1,21)]
        manifest=root/'native_manifest.jsonl'
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        protocol={'arms':list(ARMS),'native_utterances':18,'lexical_bootstrap_families':15,
            'planned_converted_takes':72,'seeds':[0,1],'cfm_steps':10,'T3_bypassed':True,
            'eligible_for_training':False,'exclude_whole_reference_lexical_family':['oq-07','oq-08'],
            'source_manifest_sha256':digest(manifest),
            'evaluation_ids':[r['prompt_id'] for r in rows if r['prompt_id'] not in ('oq-07','oq-08')],
            'independent_reference':{'prompt_id':'oq-07','audio':'ref.wav','sha256':digest(root/'ref.wav')},
            'frozen_acoustic_and_product_assets_sha256':{
                '/frozen/s3gen.pt':digest(root/'s3gen.pt'),
                '/frozen/product_ref_clean.wav':digest(root/'product_ref_clean.wav')}}
        return protocol,(manifest,root,root/'s3gen.pt',root/'product_ref_clean.wav')

    def test_frozen_reference_assets_and_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);protocol,args=self.fixture(root)
            self.assertEqual(validate_protocol(protocol,*args),root/'ref.wav')

    def test_reference_lexical_family_leak_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol,args=self.fixture(Path(tmp));protocol['evaluation_ids'][0]='oq-08'
            with self.assertRaises(AssertionError):validate_protocol(protocol,*args)

    def test_changed_weight_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);protocol,args=self.fixture(root);(root/'s3gen.pt').write_bytes(b'mutated')
            with self.assertRaises(AssertionError):validate_protocol(protocol,*args)


if __name__=='__main__':unittest.main()
