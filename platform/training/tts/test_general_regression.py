import copy
import json
from pathlib import Path
import unittest

from audit_general_regression import validate_rows


class RegressionRoleTest(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('general_regression_v1.jsonl')
        self.rows=[json.loads(x) for x in path.read_text().splitlines()]

    def test_valid_frozen_input(self):validate_rows(self.rows)

    def test_duplicates_rejected(self):
        rows=copy.deepcopy(self.rows);rows[-1]=rows[0]
        with self.assertRaisesRegex(ValueError,'unique'):validate_rows(rows)

    def test_never_training_material(self):
        rows=copy.deepcopy(self.rows);rows[0]['eligible_for_training']=True
        with self.assertRaisesRegex(ValueError,'evaluation'):validate_rows(rows)

    def test_question_role_rejected(self):
        rows=copy.deepcopy(self.rows);rows[0]['question_type']='Q_YN'
        with self.assertRaisesRegex(ValueError,'statement'):validate_rows(rows)


if __name__=='__main__':unittest.main()
