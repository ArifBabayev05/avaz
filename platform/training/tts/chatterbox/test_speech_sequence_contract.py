import json
from pathlib import Path
import tempfile
import unittest

from feature_contract import speech_training_ids,validate_training_sequence_resume


class SpeechSequenceTest(unittest.TestCase):
    def sequence(self,tokens,**kwargs):
        return speech_training_ids(tokens,start_token=6561,stop_token=6562,max_len=10,**kwargs)

    def test_first_content_and_eos_are_both_shifted_targets(self):
        tokens=[12,42,6562];sequence=self.sequence(tokens)
        self.assertEqual(sequence,[6561,12,42,6562])
        self.assertEqual(sequence[1:],tokens)
        self.assertEqual(tokens,[12,42,6562])

    def test_legacy_recipe_preserves_old_contract(self):
        self.assertEqual(self.sequence([12,42,6562],recipe='legacy-no-bos'),[12,42,6562])

    def test_bad_specials_empty_or_missing_eos_rejected(self):
        for tokens in ([],[6562],[1,2],[6561,1,6562],[1,6562,6562],[-1,6562],[9000,6562],[1.5,6562]):
            with self.subTest(tokens=tokens),self.assertRaises(ValueError):self.sequence(tokens)

    def test_overlength_is_not_silently_truncated(self):
        with self.assertRaisesRegex(ValueError,'silently truncate'):
            speech_training_ids([1,2,3,6562],start_token=6561,stop_token=6562,max_len=4)

    def test_old_run_cannot_silently_resume_new_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'run_config.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'fresh output'):validate_training_sequence_resume(root,'bos-v1')
            validate_training_sequence_resume(root,'legacy-no-bos')
            (root/'run_config.json').write_text(json.dumps({'speech_sequence_recipe':'bos-v1'}))
            validate_training_sequence_resume(root,'bos-v1')


if __name__=='__main__':unittest.main()
