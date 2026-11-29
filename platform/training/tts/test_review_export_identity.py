import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from import_question_votes import verified_review_cases
from question_lab import digest


class ReviewIdentityTest(unittest.TestCase):
    def fixture(self,root):
        (root/'run.json').write_text('{"schema":"question_comparison_v1"}')
        run_id=digest(root/'run.json')
        cases=[{'id':'q1','text':'Sən gəlirsən?','files':['a.wav','b.wav']}]
        data=json.dumps(cases,ensure_ascii=False)
        review=hashlib.sha256((run_id+data).encode()).hexdigest()
        (root/'review.html').write_text("const cases="+data+",run='"+run_id+"',review='"+review+"',key='x';")
        return {'review_sha256':review},cases

    def test_exact_review_and_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);export,cases=self.fixture(root)
            self.assertEqual(verified_review_cases(root,export),{'q1':cases[0]})
            self.assertIsNone(verified_review_cases(root,{}))

    def test_export_from_other_review_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);export,_=self.fixture(root);export['review_sha256']='0'*64
            with self.assertRaises(ValueError):verified_review_cases(root,export)

    def test_page_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);export,_=self.fixture(root)
            page=root/'review.html';page.write_text(page.read_text().replace('Sən gəlirsən?','O gəlir?'))
            with self.assertRaises(ValueError):verified_review_cases(root,export)


if __name__=='__main__':unittest.main()
