import unittest

from compare_reference_control import matched_terminal_pitch,ARMS


class MatchedPitchTest(unittest.TestCase):
    def fixture(self):
        def row(item,repeat,good,delta):
            return {'prompt_id':item,'repeat':repeat,'terminal_pitch_both_reliable':good,
                'native_terminal_delta_st':2. if good else None,'codec_terminal_delta_st':delta if good else None}
        return {ARMS[0]:{'pairs':[row('one',0,True,6.),row('two',0,False,0.)]},
                ARMS[1]:{'pairs':[row('one',0,True,3.),row('two',0,True,2.)]}}

    def test_only_identical_reliable_triples_are_compared(self):
        result=matched_terminal_pitch(self.fixture())
        self.assertEqual(result['common_reliable_native_product_owner_triples'],1)
        self.assertEqual(result['possible_triples'],2)
        self.assertEqual(result['median_abs_terminal_error_st'],{ARMS[0]:4.,ARMS[1]:1.})
        self.assertEqual(result['median_paired_abs_error_change_owner_minus_product_st'],-3.)

    def test_empty_intersection_is_missing_not_zero(self):
        source=self.fixture();source[ARMS[1]]['pairs'][0]['terminal_pitch_both_reliable']=False
        result=matched_terminal_pitch(source)
        self.assertEqual(result['common_reliable_native_product_owner_triples'],0)
        self.assertIsNone(result['median_paired_abs_error_change_owner_minus_product_st'])

    def test_mismatched_source_keys_rejected(self):
        source=self.fixture();source[ARMS[1]]['pairs'].pop()
        with self.assertRaises(AssertionError):matched_terminal_pitch(source)


if __name__=='__main__':unittest.main()
