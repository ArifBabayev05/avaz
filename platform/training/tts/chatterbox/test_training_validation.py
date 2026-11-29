"""CPU-only checks for deterministic validation reference selection, no model weights."""
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import torch

from train_t3 import FeatureDataset,T3Trainee,collate


class ValidationPromptTest(unittest.TestCase):
    def test_short_question_uses_available_other_clip_not_random_short_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            ids=["target"]+[f"short{i}" for i in range(10)]+["long"]
            for clip in ids:
                speech=torch.tensor([101,102,103,104,105,106,999]) if clip=="long" else torch.tensor([11,12,999])
                torch.save({"text_tokens":torch.tensor([3,4]),"speech_tokens":speech,
                            "speaker_emb":torch.ones(256),"prompt_tokens":torch.tensor([1,2])},root/f"{clip}.pt")
            data=FeatureDataset(root,ids,SimpleNamespace(start_text_token=1,stop_text_token=2,start_speech_token=998,stop_speech_token=999),
                                40,100,0,speaker_of={clip:"arif" for clip in ids},prompt_len=6,prefer_separate_prompts=True)
            for seed in range(10):
                random.seed(seed)
                self.assertEqual(data[0]["prompt_tokens"].tolist(),[101,102,103,104,105,106])
                self.assertNotIn(999,data[0]["prompt_tokens"].tolist())

    def test_validation_repeats_without_consuming_training_rng(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, clip in enumerate(("a", "b", "c")):
                torch.save({"text_tokens": torch.tensor([3, 4]), "speech_tokens": torch.cat([torch.arange(60)+i*100,torch.tensor([999])]),
                            "speaker_emb": torch.ones(256), "prompt_tokens": torch.arange(10)}, root/f"{clip}.pt")
            kwargs = dict(feature_dir=root, ids=["a", "b", "c"], hp=SimpleNamespace(start_text_token=1, stop_text_token=2,start_speech_token=998,stop_speech_token=999),
                          max_text_len=40, max_speech_len=100, cond_dropout=0, text_dropout=0,
                          speaker_of={c: "speaker" for c in ("a", "b", "c")}, prompt_len=10)
            val = FeatureDataset(**kwargs, deterministic=True)
            expected = val[0]["prompt_tokens"]
            self.assertGreaterEqual(int(expected.min()), 100)  # another clip, not the target's own onset
            for seed in range(5):
                random.seed(seed)
                before = random.getstate()
                self.assertTrue(torch.equal(val[0]["prompt_tokens"], expected))
                self.assertEqual(random.getstate(), before)
            train = FeatureDataset(**kwargs)
            prompts = {tuple(train[0]["prompt_tokens"].tolist()) for _ in range(20)}
            self.assertGreater(len(prompts), 1)

    def test_bos_and_first_content_are_aligned_without_mutating_prompt_features(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=torch.tensor([11,12,999])
            torch.save({'text_tokens':torch.tensor([3,4]),'speech_tokens':raw,
                'speaker_emb':torch.ones(256),'prompt_tokens':torch.tensor([11,12])},root/'x.pt')
            hp=SimpleNamespace(start_text_token=1,stop_text_token=2,start_speech_token=998,stop_speech_token=999)
            data=FeatureDataset(root,['x'],hp,40,100,0,prompt_len=2)
            row=data[0]
            self.assertEqual(row['speech_tokens'].tolist(),[998,11,12,999])
            self.assertEqual(row['speech_tokens'][1:].tolist(),[11,12,999])
            self.assertEqual(row['prompt_tokens'].tolist(),[11,12])
            self.assertTrue(torch.equal(torch.load(root/'x.pt',weights_only=True)['speech_tokens'],raw))
            legacy=FeatureDataset(root,['x'],hp,40,100,0,prompt_len=2,speech_sequence_recipe='legacy-no-bos')
            self.assertEqual(legacy[0]['speech_tokens'].tolist(),[11,12,999])

    def test_first_content_eos_and_padding_gradients_follow_real_loss_path(self):
        """Use installed T3Cond and the real trainer loss, but no backbone weights."""
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name,tokens in [('a',[11,12,999]),('b',[21,999])]:
                torch.save({'text_tokens':torch.tensor([3,4]),'speech_tokens':torch.tensor(tokens),
                    'speaker_emb':torch.ones(256),'prompt_tokens':torch.tensor([11,12])},root/f'{name}.pt')
            hp=SimpleNamespace(start_text_token=1,stop_text_token=2,start_speech_token=998,stop_speech_token=999)
            data=FeatureDataset(root,['a','b'],hp,40,100,0,prompt_len=2)
            batch=collate([data[0],data[1]])
            class TinyLogits(torch.nn.Module):
                def __init__(self):
                    super().__init__();self.text_emb=torch.nn.Embedding(8,4)
                    self.speech_logits=torch.nn.Parameter(torch.zeros(2,4,1000))
                    self.text_logits=torch.nn.Parameter(torch.zeros(2,4,8))
                def forward(self,**_):
                    return SimpleNamespace(speech_logits=self.speech_logits,text_logits=self.text_logits)
            model=TinyLogits();loss=T3Trainee(model)(**batch)['loss'];loss.backward()
            self.assertLess(float(model.speech_logits.grad[0,0,11]),0.) # First content after BOS.
            self.assertGreater(float(model.speech_logits.grad[0,0,998]),0.) # BOS is input, not target.
            self.assertLess(float(model.speech_logits.grad[0,2,999]),0.) # EOS remains supervised.
            self.assertTrue(torch.equal(model.speech_logits.grad[1,2],torch.zeros(1000))) # Padding ignored.


if __name__ == "__main__":
    unittest.main()
