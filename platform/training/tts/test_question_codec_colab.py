import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from question_codec_colab import gpu_budget


class GPUIsolationTest(unittest.TestCase):
    def cuda(self,name='NVIDIA L4',total=23034*1024**2,free=20*1024**3,available=True):
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:available,
            get_device_properties=lambda _:SimpleNamespace(name=name,total_memory=total),
            mem_get_info=lambda _:(free,total)))

    def test_no_cuda_no_fallback(self):
        with patch.dict(sys.modules,torch=self.cuda(available=False)),self.assertRaisesRegex(RuntimeError,'requires CUDA'):
            gpu_budget()

    def test_serving_pc_rejected(self):
        with patch.dict(sys.modules,torch=self.cuda(name='NVIDIA GeForce RTX 4070 SUPER',total=12*1024**3)),self.assertRaisesRegex(RuntimeError,'isolated L4'):
            gpu_budget()

    def test_low_free_memory_rejected(self):
        with patch.dict(sys.modules,torch=self.cuda(free=1024**3)),self.assertRaisesRegex(RuntimeError,'Insufficient'):
            gpu_budget()

    def test_l4_allowed(self):
        with patch.dict(sys.modules,torch=self.cuda()):self.assertEqual(gpu_budget(),20*1024**3)

    def test_occupied_l4_rejected_before_loading(self):
        with patch.dict(sys.modules,torch=self.cuda(free=8*1024**3)),self.assertRaisesRegex(RuntimeError,'Insufficient'):
            gpu_budget(initial=True)


if __name__=='__main__':unittest.main()
