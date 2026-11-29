import unittest

from extract_question_spans import align_span, questions
from question_prosody import classify


class SpanTest(unittest.TestCase):
    def test_exact_unique_alignment_and_boundaries(self):
        words = [("Salam", .1, .4), ("Bu", .7, .9), ("xidmət", 1., 1.5),
                 ("artıq", 1.6, 1.9), ("hazırdır?", 2., 2.5), ("Bəli", 2.8, 3.)]
        bounds, reason = align_span("Bu xidmət artıq hazırdır?", words, 3.2)
        self.assertIsNone(reason)
        self.assertGreater(bounds[0], .4)
        self.assertLess(bounds[0], .7)
        self.assertGreater(bounds[1], 2.5)
        self.assertLess(bounds[1], 2.8)
        self.assertIsNone(align_span("Başqa xidmət artıq hazırdır?", words, 3.2)[0])
        self.assertIsNone(align_span("Bu xidmət artıq hazırdır?", words+words, 6.4)[0])
        bad = list(words)
        bad[-1] = ("Bəli", 2.52, 3.)
        self.assertEqual(align_span("Bu xidmət artıq hazırdır?", bad, 3.2)[1], "no_end_gap")

    def test_extract_only_complete_short_question_sentences(self):
        spans = questions("Salam. Hansı filialdan götürəcəksiniz? Təşəkkür edirəm.")
        self.assertEqual(spans, [("Hansı filialdan götürəcəksiniz?", "Q_WH")])
        self.assertEqual(questions("Nə vaxt?"), [])
        self.assertEqual(classify("Hal-hazırda harda torpaq almaq sərfəlidir?")["kind"], "Q_WH")
        self.assertEqual(classify("Bu təklif əslində nədi?")["kind"], "Q_WH")


if __name__ == "__main__":
    unittest.main()
