import copy
import unittest

from audit_question_ablations import bootstrap_by_text, compare


class AblationAuditTest(unittest.TestCase):
    def fixture(self):
        identity={"manifest_sha256":"corpus","model":"frozen","assets_sha256":{},
                  "duration_retries":4,"repetition_guard":"relaxed","options":{"temperature":.8}}
        rows={}
        for index in range(3):
            for seed in (0,1):
                rows[str(index),seed]={"id":str(index),"seed":seed,"text":f"Question {index}?",
                                      "question_type":"Q_YN","split":"held_out_eval",
                                      "exact_wer":0,"word_errors":0,"reference_words":5}
        return {"identity":identity,"analysis":{"stt_model_sha256":"asr","dependencies":{},
                "code_sha256":{"rerank.py":"scorer","question_prosody.py":"pitch"}},
                "rows":rows,"run_sha256":"run","analysis_sha256":"analysis"}

    def test_repeated_seeds_remain_inside_the_text_bootstrap_cluster(self):
        control=self.fixture(); challenger=copy.deepcopy(control)
        challenger["identity"]["options"]["temperature"]=.65
        for r in challenger["rows"].values():
            r.update(exact_wer=.2,word_errors=1)
        result=compare(control,challenger)
        self.assertEqual(result["texts"],3)
        self.assertEqual(result["paired_takes"],6)
        self.assertEqual(result["text_cluster_bootstrap_95_interval"],[.2,.2])
        self.assertAlmostEqual(result["challenger"]["micro_wer"],.2)
        self.assertFalse(result["intonation_improvement_proven"])
        self.assertIsNone(bootstrap_by_text({"single text":.2}))
        bad=copy.deepcopy(challenger);bad["identity"]["model"]="different model"
        with self.assertRaisesRegex(ValueError,"uncontrolled"):compare(control,bad)
        bad=copy.deepcopy(challenger);bad["rows"]["0",0]["split"]="train"
        with self.assertRaisesRegex(ValueError,"unmatched"):compare(control,bad)


if __name__ == "__main__":unittest.main()
