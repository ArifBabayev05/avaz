import unittest
import numpy as np

from prepare_owner_question_data import colloquial_transcript, training_bounds


class OwnerPreparationTest(unittest.TestCase):
    def test_only_owner_confirmed_suffixes_change_not_question_punctuation(self):
        text="Sənədləri mühasibə göndərmisiniz."
        hyp="Sənədləri mühasibə göndərmisiz?"
        actual,edits=colloquial_transcript(text,hyp,True)
        self.assertEqual(actual,"Sənədləri mühasibə göndərmisiz.")
        self.assertEqual(len(edits),1)
        self.assertEqual(colloquial_transcript(text,hyp,False),(text,[]))
        self.assertEqual(colloquial_transcript("Qonaqlar bazar ertəsi gələcəklər.","Qonaqlar bazar ötəsi gələcəklər.",True),
                         ("Qonaqlar bazar ertəsi gələcəklər.",[]))
        self.assertEqual(colloquial_transcript(text,"Başqa cümlə dedim.",True),(text,[]))
        self.assertEqual(colloquial_transcript("Açarı qoymusunuz?","Açarı qoymusuz.",True)[0],"Açarı qoymusuz?")

    def test_nonstationary_background_does_not_choose_the_quietest_edge(self):
        sr=16000;t=np.arange(4*sr)/sr
        noise=np.where(t<.3,.0003,.0015)
        y=noise*np.sin(2*np.pi*55*t)
        active=(t>=1)&(t<3)
        y[active]+=.1*np.sin(2*np.pi*150*t[active])
        (start,end),info=training_bounds(y,sr)
        self.assertTrue(.6<start<1)
        self.assertTrue(3<end<3.4)
        self.assertTrue(info["reliable_quiet_edges"])


if __name__ == "__main__":unittest.main()
