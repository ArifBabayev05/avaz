import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import checkpoint_question_probe as probe


class CheckpointProbeTest(unittest.TestCase):
    def test_product_contract_journal_and_resume_without_a_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder, names in (("ckpt", ["t3_mtl23ls_v2.safetensors", "grapheme_mtl_merged_expanded_v1.json"]),
                                  ("base", ["s3gen.pt", "ve.pt"])):
                (root/folder).mkdir()
                for name in names:
                    (root/folder/name).write_bytes(b"test asset")
            for name in ("original.wav", "clean.wav"):
                (root/name).write_bytes(b"test reference")
            (root/"manifest.jsonl").write_text(json.dumps({"id": "test", "text": "Bu xidmət hazırdır?"})+"\n")
            (root/"plan.json").write_text(json.dumps({"items": ["test"]}))
            args = argparse.Namespace(manifest=root/"manifest.jsonl", plan=root/"plan.json", ckpt=root/"ckpt",
                                      base=root/"base", ref_original=root/"original.wav", ref_clean=root/"clean.wav",
                                      out=root/"out", name="test-checkpoint")

            class FakeSynth:
                sr = 24000
                def __init__(self, cfg):
                    self.cfg = cfg
                    assert cfg.repetition_guard == "relaxed" and not cfg.fix_dotless_i
                    assert cfg.voices["arif-hybrid"] == str(args.ref_original)+"|"+str(args.ref_clean)
                def load(self):
                    pass
                def generate(self, text, seed, params):
                    raise AssertionError("GPU generation is mocked by the retry boundary")

            with patch.object(probe.server, "ChatterboxSynth", FakeSynth), \
                 patch.object(probe.server, "_load_normalizer", return_value=lambda text: text), \
                 patch.object(probe.server, "synth_with_retry", return_value=(np.zeros(24000), {"test_only": True})) as retry:
                probe.run(args)
                self.assertEqual(retry.call_count, 2)
                self.assertEqual(retry.call_args.args[3], 4)
                probe.run(args)
                self.assertEqual(retry.call_count, 2)
            completed = json.loads((args.out/"synthesis_complete.json").read_text())
            self.assertEqual(completed["completed"], 2)
            self.assertEqual(completed["identity"]["options"]["lead_ms"], 180)
            self.assertEqual(len((args.out/"synthesis.jsonl").read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
