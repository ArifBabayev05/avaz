from pathlib import Path
import unittest

from prepare_question_pilot import select
from mine_question_data import lexical


class PilotTest(unittest.TestCase):
    def test_statement_question_minimal_pair_survives_but_never_crosses_partitions(self):
        root = Path("/unused-test-audio")
        questions = [({"audio": f"q{i}.flac", "speaker": f"s{i}", "duration": 4,
                       "text": f"Bu xidmət {i} üçün hazırdır?", "triage_flags": [],
                       "quality_evidence": {"media": f"v{i}"}}, root) for i in range(40)]
        replay = [({"audio": f"r{i}.flac", "speaker": f"s{i}", "duration": 5,
                    "text": f"Bu xidmət {i} üçün hazırdır."}, root) for i in range(40)]
        evidence = {r["audio"]: {"agreement":.99,"snr_db":30,"ovrl_mos":3.8,"clip_ratio":0,"media":f"v{i}"}
                    for i,(r,_) in enumerate(replay)}
        rows = select(questions, replay, evidence, [], [], 100)
        statement_zero = next(r for r in rows if r["source"] == "normal-replay-v1")
        question_zero = next(r for r in rows if r["source"] == "question-weak-v1" and lexical(r["text"]) == lexical(statement_zero["text"]))
        self.assertEqual(question_zero["split"], statement_zero["split"])
        self.assertNotEqual(question_zero["text"][-1], statement_zero["text"][-1])
        cross_source = dict(evidence)
        from prepare_question_pilot import group_split
        opposite = next(f"opposite{i}" for i in range(100) if group_split("media:"+f"opposite{i}") != question_zero["split"])
        replay_audio = Path(statement_zero["src"]).name
        cross_source[replay_audio] = {**evidence[replay_audio], "media":opposite}
        crossed = select(questions,replay,cross_source,[],[],100)
        self.assertFalse(any(r["text_raw"] == statement_zero["text_raw"] for r in crossed))

    def test_human_pilot_excludes_qualified_and_pending_questions(self):
        root = Path("/unused-test-audio")
        questions = [({"audio": f"q{i}.flac", "original_audio": f"original{i}.flac",
                       "speaker": f"s{i}", "duration": 4, "text": f"Bu xidmət {i} üçün hazırdır?",
                       "triage_flags": [], "quality_evidence": {"media": f"v{i}"},
                       "question_type": "Q_YN",
                       "review_status": "human_accepted", "eligible_for_training": True,
                       "supervision_scope": "whole_utterance", "human_note": ""}, root) for i in range(8)]
        questions[0][0].update(human_note="Only the transition", eligible_for_training=False)
        questions[1][0].update(review_status="pending")
        replay = [({"audio": f"r{i}.flac", "speaker": f"s{i}", "duration": 5,
                    "text": f"Bu xidmət {i} üçün artıq hazırdır."}, root) for i in range(40)]
        evidence = {r["audio"]: {"agreement": .99, "snr_db": 30, "ovrl_mos": 3.8,
                                 "clip_ratio": 0, "media": f"v{i}"} for i, (r, _) in enumerate(replay)}
        # A qualified question's original audio must not sneak in through replay.
        replay.append(({"audio": "original0.flac", "speaker": "s0", "duration": 5,
                        "text": "Bu keçid yaxşıdır, amma sonluğu uyğun deyil."}, root))
        evidence["original0.flac"] = evidence["r0.flac"]
        rows = select(questions, replay, evidence, [], [], 20, human_only=True)
        gold = [r for r in rows if r["source"] == "question-human-v2"]
        self.assertEqual(len(gold), 6)
        self.assertTrue(all(r["human_question_approved"] for r in gold))
        self.assertEqual({r["split"] for r in gold}, {"train", "val"})
        self.assertFalse(any("original0.flac" in r["src"] for r in rows))
        groups = {s: {r["split_group"] for r in rows if r["split"] == s} for s in ("train", "val")}
        self.assertFalse(groups["train"] & groups["val"])

    def test_weak_research_is_explicit_replay_is_required_and_eval_is_excluded(self):
        root = Path("/unused-test-audio")
        q = [({"audio": f"q{i}.flac", "speaker": f"s{i}", "duration": 4,
               "text": f"Bu xidmət {i} üçün hazırdır?", "triage_flags": [],
               "quality_evidence": {"media": f"v{i}"}}, root) for i in range(40)]
        r = [({"audio": f"r{i}.flac", "speaker": f"s{i}", "duration": 5,
               "text": f"Bu xidmət {i} üçün artıq hazırdır."}, root) for i in range(40)]
        evidence = {row["audio"]: {"agreement": .99, "snr_db": 30, "ovrl_mos": 3.8,
                                    "clip_ratio": 0, "media": f"rv{i}"}
                    for i, (row, _) in enumerate(r)}
        rows = select(q, r, evidence, [], [{"text": q[0][0]["text"]}], 20)
        self.assertTrue(all(row["eligible_for_research_training"] for row in rows))
        self.assertTrue(all(not row["production_quality_approved"] for row in rows))
        self.assertTrue(any(row["source"] == "normal-replay-v1" for row in rows))
        self.assertFalse(any(lexical(row["text"]) == lexical("Bu xidmət sıfır üçün hazırdır?") for row in rows))
        groups = {s: {x["split_group"] for x in rows if x["split"] == s} for s in ("train", "val")}
        self.assertFalse(groups["train"] & groups["val"])
        with self.assertRaisesRegex(ValueError, "insufficient normal replay"):
            select(q, [], {}, [], [], 20)

    def test_targeted_owner_pairs_honor_declared_split_and_require_qc(self):
        root=Path("/unused-test-audio")
        q=[({"audio":f"q{i}.flac","speaker":f"s{i}","duration":4,
             "text":f"Bu xidmət {i} üçün hazırdır?","triage_flags":[],
             "quality_evidence":{"media":f"v{i}"}},root) for i in range(40)]
        replay=[({"audio":f"r{i}.flac","speaker":f"s{i}","duration":5,
                  "text":f"Bu xidmət {i} üçün artıq hazırdır."},root) for i in range(40)]
        evidence={r["audio"]:{"agreement":.99,"snr_db":30,"ovrl_mos":3.8,"clip_ratio":0,"media":f"rv{i}"}
                  for i,(r,_) in enumerate(replay)}
        common={"speaker":"arif","duration":4,"consent":True,"split_group":"documents-pair",
                "planned_split":"validation","eligible_for_training":True,"review_status":"human_accepted_after_signal_qc"}
        owner=[({**common,"audio":"o1.wav","text":"Sənədləri mühasibə göndərmisiniz.","question_type":"DECL"},root),
               ({**common,"audio":"o2.wav","text":"Sənədləri mühasibə göndərmisiniz?","question_type":"Q_YN"},root),
               ({**common,"audio":"pending.wav","text":"Başqa sənədi də vermisiniz?","eligible_for_training":False},root),
               ({**common,"audio":"echo.wav","text":"O sənədi də itirmisiniz?","planned_split":"diagnostic_only"},root)]
        rows=select(q,replay,evidence,owner,[],20)
        selected=[r for r in rows if r["speaker"]=="arif"]
        self.assertEqual(len(selected),2)
        self.assertEqual({r["split"] for r in selected},{"val"})
        self.assertEqual(len({r["split_group"] for r in selected}),1)
        self.assertTrue(all(r["human_prosody_approved"] for r in selected))
        self.assertEqual(sum(r["human_question_approved"] for r in selected),1)


if __name__ == "__main__":
    unittest.main()
