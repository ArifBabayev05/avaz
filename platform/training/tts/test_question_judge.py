import copy
import unittest

from judge_question_audio import output_text, parse_judgement
from calibrate_question_judge import strict_question_pass


class JudgeTest(unittest.TestCase):
    def test_parse_interactions_and_keep_word_accuracy_separate(self):
        row = {"transcript": "Hazırsınız?", "question_intonation": 4, "audible_question": "yes",
               "naturalness": 4, "pronunciation_errors": [], "artifacts": [], "reason": "clear"}
        import json
        data = {"A": row, "B": copy.deepcopy(row), "preferred": "tie", "confidence": .9}
        raw = "```json\n"+json.dumps(data)+"\n```"
        response = {"steps": [{"type": "thought", "signature": "opaque"},
                              {"type": "model_output", "content": [{"type": "text", "text": raw}]}]}
        parsed = parse_judgement(output_text(response))
        self.assertTrue(strict_question_pass(parsed["A"], .9))
        parsed["A"]["pronunciation_errors"] = ["wrong vowel"]
        self.assertFalse(strict_question_pass(parsed["A"], .9))
        self.assertFalse(strict_question_pass(parsed["B"], .6))
        parsed["B"]["question_intonation"] = 3
        self.assertFalse(strict_question_pass(parsed["B"], .9))
        data["preferred"] = "invalid"
        with self.assertRaises(ValueError):
            parse_judgement(json.dumps(data))


if __name__ == "__main__":
    unittest.main()
