import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import nbformat


HERE=Path(__file__).resolve().parent


def parameters(notebook):
    tree=ast.parse(notebook.cells[2].source)
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='PARAMETERS' for t in node.targets))


class ColabPilotTest(unittest.TestCase):
    def setUp(self):
        self.colab=nbformat.read(HERE/'colab/question_pilot_owner_v3/question_pilot.ipynb',as_version=4)

    def test_preserves_pilot_and_has_no_secret_dataset_or_default_gpu_execution(self):
        original=nbformat.read(HERE/'kaggle/question_pilot_owner_v3/question_pilot.ipynb',as_version=4)
        self.assertEqual(parameters(self.colab),parameters(original))
        self.assertEqual(self.colab.cells[4].source,original.cells[4].source)
        code='\n'.join(cell.source for cell in self.colab.cells if cell.cell_type=='code')
        self.assertIn('START_GPU_PILOT = False',code)
        self.assertIn('assert START_GPU_PILOT',code)
        self.assertIn('exist_ok=False',code)
        self.assertNotIn('rclone.conf',code)
        self.assertNotIn('/kaggle/input',code)
        self.assertIn('TRAIN = DRIVE_RUN/"run"',code)
        self.assertFalse(self.colab.metadata['avaz']['gpu_executed'])
        for cell in self.colab.cells:
            if cell.cell_type=='code':ast.parse(cell.source)

    def logger(self,folder,seconds):
        nested=ast.parse(self.colab.cells[10].source).body[0].body
        function=next(node for node in nested if isinstance(node,ast.FunctionDef) and node.name=='logged')
        module=ast.Module(body=[function],type_ignores=[])
        namespace={'CODE':folder,'DRIVE_RUN':folder,'DEADLINE':time.monotonic()+seconds,
                   'time':time,'subprocess':subprocess,'os':os}
        exec(compile(module,'colab-logger-fixture','exec'),namespace)
        return namespace['logged']

    def test_logger_retains_successful_subprocess_output(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            self.logger(folder,5)([sys.executable,'-c','print("cpu_fixture_only")'],'fixture.log')
            self.assertEqual((folder/'fixture.log').read_text().strip(),'cpu_fixture_only')

    def test_logger_terminates_its_own_process_at_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);started=time.monotonic()
            with self.assertRaisesRegex(AssertionError,'two-hour limit'):
                self.logger(folder,.1)([sys.executable,'-c','import time; time.sleep(10)'],'timeout.log')
            self.assertLess(time.monotonic()-started,5)


if __name__=='__main__':unittest.main()
