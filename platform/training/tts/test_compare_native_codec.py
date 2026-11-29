import unittest
from compare_native_codec import cluster_delta,counts


class ClusteredComparisonTest(unittest.TestCase):
    def test_seed_repeats_not_independent_units(self):
        result=cluster_delta({'a':[0.],'b':[.5]},{'a':[.1,.3],'b':[.7,.9]})
        self.assertEqual(result['text_clusters'],2)
        self.assertAlmostEqual(result['macro_delta_right_minus_left'],.25)
        self.assertEqual(result,cluster_delta({'b':[.5],'a':[0.]},{'b':[.7,.9],'a':[.1,.3]}))

    def test_mismatched_or_empty_clusters_rejected(self):
        for left,right in [({},{}),({'a':[0.]},{'b':[0.]})]:
            with self.assertRaises(ValueError):cluster_delta(left,right)

    def test_nonfinite_cluster_rejected(self):
        with self.assertRaises(ValueError):cluster_delta({'a':[0.]},{'a':[float('nan')]})

    def test_word_weighted_rate_is_not_mean_sentence_rate(self):
        result=counts([{'word_errors':1,'reference_words':2,'asr_wer':.5},
                       {'word_errors':1,'reference_words':10,'asr_wer':.1}])
        self.assertAlmostEqual(result['micro_asr_wer'],2/12)
        self.assertAlmostEqual(result['macro_asr_wer'],.3)

    def test_minimal_pairs_resampled_together_without_changing_estimand(self):
        result=cluster_delta({'a':[0.],'b':[0.],'c':[0.]},
            {'a':[0.,0.],'b':[0.,0.],'c':[1.,1.]},families={'a':'same','b':'same','c':'other'})
        self.assertEqual(result['bootstrap_clusters'],2)
        self.assertEqual(sorted(result['utterances_per_cluster']),[1,2])
        self.assertAlmostEqual(result['macro_delta_right_minus_left'],1/3)
        self.assertEqual(result['cluster_unit'],'normalized_lexical_family')

    def test_incomplete_family_assignment_rejected(self):
        with self.assertRaises(ValueError):cluster_delta({'a':[0.]},{'a':[0.]},families={})


if __name__=='__main__':unittest.main()
