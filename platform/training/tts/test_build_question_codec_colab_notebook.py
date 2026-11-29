"""Split spelling must not silently reassign owner training/evaluation roles."""
import unittest

from build_question_codec_colab_notebook import canonical_split


class NativeSplitTests(unittest.TestCase):
    def test_verified_source_spelling(self):
        self.assertEqual(canonical_split('validation'),'val')
        self.assertEqual(canonical_split('val'),'val')
        self.assertEqual(canonical_split('train'),'train')

    def test_unknown_or_diagnostic_role_rejected(self):
        for value in ('echo','test','confirmation','',None):
            with self.subTest(value=value),self.assertRaises(ValueError):
                canonical_split(value)


if __name__=='__main__':unittest.main()
