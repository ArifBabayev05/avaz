import copy
import json
from pathlib import Path
import tempfile
import unittest

from import_question_votes import validate
from question_lab import digest


class VoteTest(unittest.TestCase):
    def test_side_mapping_hash_validation_and_no_training_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"run.json").write_text("{}")
            records = []
            for seed in (0, 1):
                audio = f"q-s{seed}.wav"
                (root/audio).write_bytes(bytes([seed]))
                records.append({"id": "q", "text": "Hazırsınız?", "question_type": "Q_YN",
                                "seed": seed, "audio": audio, "audio_sha256": digest(root/audio),
                                "split": "held_out_eval"})
            (root/"synthesis.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
            export = {"run_sha256": digest(root/"run.json"), "votes": [{
                "id": "q", "text": "Hazırsınız?", "question_type": "Q_YN",
                "files": [r["audio"] for r in records], "order": [1, 0], "choice": "A",
                "chosen_file": "q-s1.wav", "note": "both still poor"}]}
            result = validate(root, export)
            self.assertEqual(result["votes"][0]["selected_seed"], 1)
            self.assertFalse(result["votes"][0]["eligible_for_training"])
            self.assertIsNone(result["votes"][0]["absolute_quality_approved"])
            for mutation in ("chosen_file", "text", "run_sha256", "duplicate"):
                bad = copy.deepcopy(export)
                if mutation == "run_sha256":
                    bad[mutation] = "bad"
                elif mutation == "duplicate":
                    bad["votes"] *= 2
                else:
                    bad["votes"][0][mutation] = "bad"
                with self.assertRaises(ValueError):
                    validate(root, bad)
            (root/"q-s1.wav").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "audio content changed"):
                validate(root, export)


if __name__ == "__main__":
    unittest.main()
