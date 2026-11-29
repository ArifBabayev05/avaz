from pathlib import Path
import tempfile
import unittest
import copy
import json

from rank_question_data import rank
from review_question_data import import_reviews
from question_lab import digest, write_json


class DataRankTest(unittest.TestCase):
    def test_clean_metrics_do_not_authorize_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"a.flac").write_bytes(b"audio")
            c = {"id": "a", "audio": "a.flac", "duration": 4, "question_type": "Q_YN"}
            m = {"audio": "a.flac", "agreement": .99, "snr_db": 35, "ovrl_mos": 3.8, "clip_ratio": 0}
            row = rank([c], [m], root)[0]
            self.assertEqual(row["triage_flags"], [])
            self.assertFalse(row["eligible_for_training"])
            self.assertEqual(row["review_status"], "pending")
            with self.assertRaisesRegex(ValueError, "conflicting"):
                rank([c], [m, {**m, "agreement": .4}], root)
            self.assertIn("missing_quality_evidence", rank([c], [], root)[0]["triage_flags"])

    def test_human_acceptance_requires_checks_hash_and_no_eval_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"q.flac").write_bytes(b"natural audio")
            heldout = root/"heldout.jsonl"
            heldout.write_text(json.dumps({"text": "Bu xidmət artıq hazırdır?"})+"\n")
            row = {"id": "q", "audio": "q.flac", "audio_sha256": digest(root/"q.flac"),
                   "text": "Bu müqaviləni imzalaya bilərsiniz?", "question_type": "Q_YN"}
            write_json(root/"manifest.json", {"cases": [row], "heldout_sha256": digest(heldout)})
            checks = {k: True for k in ("transcript_correct", "single_speaker", "question_audible",
                                       "question_type_correct", "clean_audio")}
            votes = {"manifest_sha256": digest(root/"manifest.json"), "reviews": [
                {"id": "q", "audio_sha256": row["audio_sha256"], "text": row["text"],
                 "decision": "accept", "checks": checks}]}
            path = root/"votes.json"
            write_json(path, votes)
            result = import_reviews(root, path, heldout, root/"accepted.json")
            self.assertEqual(result["accepted"], 1)
            qualified = copy.deepcopy(votes)
            qualified["reviews"][0]["note"] = "Yalnız yoxsa keçidi yaxşıdır, sonluğu deyil."
            write_json(path, qualified)
            import_reviews(root, path, heldout, root/"qualified.json")
            item = json.loads((root/"qualified.json").read_text())["accepted"][0]
            self.assertFalse(item["eligible_for_training"])
            self.assertEqual(item["supervision_scope"], "needs_note_resolution")
            for case in ("unchecked", "eval_overlap", "changed_audio"):
                bad = copy.deepcopy(votes)
                if case == "unchecked":
                    bad["reviews"][0]["checks"]["question_audible"] = False
                elif case == "eval_overlap":
                    bad["reviews"][0]["text"] = "Bu xidmət artıq hazırdır?"
                else:
                    (root/"q.flac").write_bytes(b"changed")
                write_json(path, bad)
                with self.assertRaises(ValueError):
                    import_reviews(root, path, heldout, root/(case+".json"))


if __name__ == "__main__":
    unittest.main()
