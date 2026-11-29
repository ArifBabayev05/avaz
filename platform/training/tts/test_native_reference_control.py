import tempfile
from pathlib import Path
import unittest

import numpy as np
import soundfile as sf

from prepare_native_reference_control import choose_reference


class ReferenceSelectionTest(unittest.TestCase):
    def test_duration_selection_excludes_entire_minimal_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for key,text,kind,duration in [('a','Sən gəlirsən.','DECL',4),
                ('b','Sən gəlirsən?','Q_YN',5),('c','O gedir.','DECL',3),('d','Kim gəlir?','Q_WH',6)]:
                sf.write(root/(key+'.wav'),np.zeros(duration*16000),16000,subtype='PCM_16')
                rows.append({'prompt_id':key,'text':text,'question_type':kind,'audio':key+'.wav'})
            reference,excluded,evaluation=choose_reference(rows,root)
            self.assertEqual(reference['prompt_id'],'a')
            self.assertEqual(excluded,['a','b'])
            self.assertEqual([r['prompt_id'] for r in evaluation],['c','d'])

    def test_no_statement_rejected(self):
        with self.assertRaises(ValueError):choose_reference([],Path('.'))


if __name__=='__main__':unittest.main()
