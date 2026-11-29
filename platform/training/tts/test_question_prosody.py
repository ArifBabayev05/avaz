"""Synthetic acoustic checks and content-preserving selection invariants, no model/GPU."""
import unittest
from collections import Counter

import numpy as np

from build_question_benchmark import build
from question_lab import balanced
from question_prosody import analyze_audio, choose_candidate, classify, contour_from_f0, unwrap_octaves


class TextAndCorpusTest(unittest.TestCase):
    def test_types_and_embedded_questions(self):
        cases = {"Kartınız hazırdır?": "Q_YN", "Qəbul nə vaxtdır?": "Q_WH",
                 "Nəticələr hansılardır?": "Q_WH", "Binanız neçənci mərtəbədədir?": "Q_WH",
                 "Sabah gəlirsiniz, elə deyil?": "Q_TAG", "Bu gün, yoxsa sabah?": "Q_ALT",
                 "Sifarişin nə vaxt gələcəyini bilirsiniz?": "UNKNOWN",
                 "Mən nə vaxt gələcəyini bilirəm.": "DECL", "Hazırdır? Bəli.": "UNKNOWN",
                 "Salam. Kartınız hazırdır?": "UNKNOWN", "3.50 manat ödəmisiniz?": "Q_YN"}
        for text, kind in cases.items():
            with self.subTest(text=text):
                self.assertEqual(classify(text)["kind"], kind)

    def test_benchmark_counts_pairs_and_unique_ids(self):
        rows = build()
        self.assertEqual(len(rows), 240)
        self.assertEqual(len({r["id"] for r in rows}), 240)
        pairs = {}
        for row in rows:
            self.assertEqual(row["split"], "held_out_eval")
            if row["pair_id"]:
                pairs.setdefault(row["pair_id"], []).append(row)
        self.assertEqual(len(pairs), 40)
        for items in pairs.values():
            self.assertEqual({r["question_type"] for r in items}, {"DECL", "Q_YN"})
            self.assertEqual(items[0]["text"][:-1], items[1]["text"][:-1])

    def test_small_probe_covers_every_type_not_only_bank(self):
        probe = balanced(build(), 24)
        self.assertEqual(Counter(r["question_type"] for r in probe),
                         {"DECL": 4, "Q_ALT": 4, "Q_ECHO": 4, "Q_TAG": 4, "Q_WH": 4, "Q_YN": 4})
        self.assertGreaterEqual(len({r["domain"] for r in probe}), 5)


class ContourTest(unittest.TestCase):
    def contour(self, rise, kind):
        t = np.arange(0, 2, .01)
        st = rise * np.clip((t-1.5)/.5, 0, 1)
        return contour_from_f0(130*2**(st/12), t, kind=kind)

    def test_questions_are_not_all_final_rises(self):
        self.assertLess(self.contour(5, "Q_YN")["contour_penalty"], self.contour(-5, "Q_YN")["contour_penalty"])
        self.assertLess(self.contour(-5, "Q_WH")["contour_penalty"], self.contour(5, "Q_WH")["contour_penalty"])
        self.assertIsNone(self.contour(5, "Q_ALT")["contour_penalty"])
        self.assertIsNone(self.contour(5, "Q_ECHO")["contour_penalty"])

    def test_silence_is_not_pitch_or_a_perfect_score(self):
        r = contour_from_f0(np.full(200, np.nan), np.arange(200)*.01, kind="Q_YN")
        self.assertFalse(r["reliable"])
        self.assertIsNone(r["contour_penalty"])

    def test_padding_does_not_change_final_contour(self):
        t = np.arange(200)*.01
        f0 = 130*2**(np.arange(200)/200*3/12)
        original = contour_from_f0(f0, t, kind="Q_YN")
        padded = contour_from_f0(np.r_[np.full(20, np.nan), f0, np.full(80, np.nan)],
                                 np.arange(300)*.01, kind="Q_YN")
        for key in ("final_delta_st", "final_slope_st_s", "contour_penalty"):
            self.assertEqual(original[key], padded[key])

    def test_correct_isolated_octave_but_preserve_real_register(self):
        _, n = unwrap_octaves(np.array([130, 130, 260, 130, 130]))
        self.assertEqual(n, 1)
        st, n = unwrap_octaves(np.array([130, 130, 260, 260, 260]))
        self.assertEqual(n, 0)
        self.assertAlmostEqual(st[-1]-st[0], 12)

    def test_audio_pitch_extraction_and_clipping(self):
        sr = 16000
        t = np.arange(sr*2)/sr
        y = .4*np.sin(2*np.pi*(120*t + 8*t*t))
        r = analyze_audio(y, sr, text="Bu vaxt sizə uyğundur?", kind="Q_YN")
        self.assertTrue(r["reliable"])
        self.assertGreater(r["final_delta_st"], 0)
        self.assertEqual(r["clipped_fraction"], 0)
        with self.assertRaises(ValueError):
            analyze_audio(np.array([np.nan]), sr, text="a")


class CandidateTest(unittest.TestCase):
    def row(self, **kw):
        return {"early_stop": False, "wer": 0, "score": .01, "audio_s": 3.,
                "reliable": True, "contour_penalty": .7, "prosody_penalty": .1,
                "syl_per_s": 7.4, "pause_ratio": .2, **kw}

    def test_contour_never_buys_a_word_error_or_early_stop(self):
        for bad in (self.row(wer=.05, contour_penalty=0), self.row(early_stop=True, contour_penalty=0)):
            self.assertEqual(choose_candidate([self.row(), bad]), 0)

    def test_choose_better_contour_at_same_wer_and_preserve_pace(self):
        self.assertEqual(choose_candidate([self.row(), self.row(score=.02, contour_penalty=0)]), 1)
        self.assertEqual(choose_candidate([self.row(), self.row(score=.02, contour_penalty=0, syl_per_s=5.8)]), 0)
        self.assertEqual(choose_candidate([self.row(), self.row(score=.02, contour_penalty=0, audio_s=5.)]), 0)

    def test_missing_pitch_and_unmeasured_content_fail_closed(self):
        self.assertEqual(choose_candidate([self.row(reliable=False, contour_penalty=None),
                                           self.row(score=.02, contour_penalty=0)]), 0)
        with self.assertRaises(ValueError):
            choose_candidate([self.row(wer=None)])
        self.assertEqual(choose_candidate([self.row(), self.row(score=.02, contour_penalty=0, clipped_fraction=.1)]), 0)


if __name__ == "__main__":
    unittest.main()
