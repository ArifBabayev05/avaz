import json
from pathlib import Path
import tempfile
import unittest
import hashlib
import tarfile
import io
import copy

from compare_question_runs import build
from import_question_votes import validate
from question_lab import digest, write_json


class ComparisonTest(unittest.TestCase):
    def test_checkpoint_mode_freezes_acoustics_tokenizer_runtime_and_test_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=b"# frozen serving runtime\n"
            snapshot=root/"snapshot.tar"
            with tarfile.open(snapshot,"w") as tar:
                info=tarfile.TarInfo("tools/tts-server/server.py");info.size=len(source)
                tar.addfile(info,io.BytesIO(source))
            plan=root/"plan.json"
            write_json(plan,{"items":["dev","confirm"],"development_ids":["dev"],"confirmation_ids":["confirm"]})
            names=["t3_mtl23ls_v2.safetensors","grapheme_mtl_merged_expanded_v1.json","s3gen.pt","ve.pt",
                   "product_ref_original.wav","product_ref_clean.wav"]
            runs=[root/"initialization",root/"best"]
            identities=[]
            for i,run in enumerate(runs):
                run.mkdir()
                assets={str(run/name):hashlib.sha256((name+(str(i) if name==names[0] else "")).encode()).hexdigest() for name in names}
                identity={"manifest_sha256":"corpus","model":run.name+":"+assets[str(run/names[0])],
                          "plan_sha256":digest(plan),"items":["dev","confirm"],"seeds":[0],
                          "options":{"temperature":.8},"duration_retries":4,"repetition_guard":"relaxed",
                          "serving_code_sha256":hashlib.sha256(source).hexdigest(),"assets_sha256":assets}
                identities.append(identity)
                write_json(run/"run.json",{"identity":identity})
                write_json(run/"synthesis_complete.json",{"identity":identity,"completed":2})
                rows=[]
                for item,text in (("dev","Hazırsınız?"),("confirm","Sifarişi seçirsiniz?")):
                    filename=item+".wav";(run/filename).write_bytes((item+str(i)).encode())
                    rows.append({"id":item,"text":text,"question_type":"Q_YN","split":"held_out_eval",
                                 "seed":0,"audio":filename,"audio_sha256":digest(run/filename)})
                (run/"synthesis.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            kwargs=dict(checkpoint_comparison=True,serving_snapshot=snapshot,evaluation_plan=plan,role="confirmation")
            result=build(*runs,root/"review",**kwargs)
            self.assertEqual(result["pairs"],1)
            records=[json.loads(s) for s in (root/"review/comparison.jsonl").read_text().splitlines()]
            self.assertEqual({r["evaluation_role"] for r in records},{"confirmation_held_out"})
            self.assertTrue(all(r["id"]=="confirm" for r in records))
            with self.assertRaisesRegex(ValueError,"uncontrolled experiment"):
                build(*runs,root/"not_opted_in")
            for filename in ("s3gen.pt","grapheme_mtl_merged_expanded_v1.json","product_ref_clean.wav"):
                bad=copy.deepcopy(identities[1]);bad["assets_sha256"][str(runs[1]/filename)]="f"*64
                write_json(runs[1]/"run.json",{"identity":bad})
                with self.assertRaisesRegex(ValueError,"frozen asset"):
                    build(*runs,root/("bad-"+filename),**kwargs)
            bad=copy.deepcopy(identities[1]);bad["options"]["temperature"]=.7
            write_json(runs[1]/"run.json",{"identity":bad})
            with self.assertRaisesRegex(ValueError,"options"):
                build(*runs,root/"changed_sampling",**kwargs)
            write_json(runs[1]/"run.json",{"identity":identities[1]})
            with self.assertRaisesRegex(ValueError,"requires the frozen"):
                build(*runs,root/"no_proof",checkpoint_comparison=True)

    def test_matching_and_vote_roundtrip_without_new_synthesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = [root/name for name in ("control", "challenger")]
            identity = {"manifest_sha256": "corpus", "model": "v1", "assets_sha256": {},
                        "duration_retries": 4, "repetition_guard": "relaxed"}
            for i, run in enumerate(runs):
                run.mkdir()
                write_json(run/"run.json", {"identity": {**identity, "options": {"exaggeration": .5+i*.2}}})
                write_json(run/"synthesis_complete.json", {})
                (run/"q-s0.wav").write_bytes(bytes([i]))
                row = {"id": "q", "text": "Hazırsınız?", "question_type": "Q_YN", "split": "held_out_eval",
                       "seed": 0, "audio": "q-s0.wav", "audio_sha256": digest(run/"q-s0.wav")}
                (run/"synthesis.jsonl").write_text(json.dumps(row)+"\n")
            out = root/"comparison"
            self.assertEqual(build(*runs, out)["pairs"], 1)
            vote = {"id": "q", "text": "Hazırsınız?", "question_type": "Q_YN",
                    "files": ["q-s0-take0.wav", "q-s0-take1.wav"], "order": [1, 0], "choice": "B",
                    "chosen_file": "q-s0-take0.wav"}
            imported = validate(out, {"run_sha256": digest(out/"run.json"), "votes": [vote]})
            self.assertFalse(imported["votes"][0]["eligible_for_training"])
            with self.assertRaisesRegex(ValueError, "preserve"):
                build(*runs, out)
            record = json.loads((runs[1]/"synthesis.jsonl").read_text())
            record["text"] = "Mismatched text?"
            (runs[1]/"synthesis.jsonl").write_text(json.dumps(record)+"\n")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                build(*runs, root/"bad")
            self.assertFalse((root/"bad").exists())


if __name__ == "__main__":
    unittest.main()
