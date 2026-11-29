from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from azcall.public_telephony_train_cli import (
    _save_inference_checkpoint,
    configure_model_freezing,
    resolve_training_runtime,
    smoke_rows,
)


class _Availability:
    def __init__(self, available: bool):
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _Cuda(_Availability):
    def __init__(self, available: bool, bf16: bool = False):
        super().__init__(available)
        self._bf16 = bf16

    def is_bf16_supported(self) -> bool:
        return self._bf16


class _Backends:
    def __init__(self, mps: bool):
        self.mps = _Availability(mps)


class _Torch:
    def __init__(self, *, cuda: bool, mps: bool, bf16: bool = False):
        self.cuda = _Cuda(cuda, bf16)
        self.backends = _Backends(mps)


class _Config:
    use_cache = False


class _Model:
    def __init__(self):
        self.config = _Config()
        self.saved_use_cache: list[bool] = []

    def save_pretrained(self, output: Path, *, safe_serialization: bool) -> None:
        self.saved_use_cache.append(self.config.use_cache)
        self.output = output
        self.safe_serialization = safe_serialization


class _Processor:
    def save_pretrained(self, output: Path) -> None:
        self.output = output


class _Parameter:
    def __init__(self, size: int):
        self.size = size
        self.requires_grad = True

    def numel(self) -> int:
        return self.size


class _ParameterGroup:
    def __init__(self, *sizes: int):
        self.values = [_Parameter(size) for size in sizes]

    def parameters(self):
        return iter(self.values)


class _WhisperParts:
    def __init__(self):
        self.encoder = _ParameterGroup(11, 13)
        self.decoder = _ParameterGroup(17, 19)

    def parameters(self):
        return iter(self.encoder.values + self.decoder.values)


class _FreezableModel:
    def __init__(self):
        self.model = _WhisperParts()
        self.proj_out = _ParameterGroup(23)

    def parameters(self):
        return iter(
            self.model.encoder.values
            + self.model.decoder.values
            + self.proj_out.values
        )

    def freeze_encoder(self) -> None:
        for parameter in self.model.encoder.parameters():
            parameter.requires_grad = False


class PublicTelephonyTrainingRuntimeTests(unittest.TestCase):
    def test_auto_prefers_cuda_bfloat16(self) -> None:
        runtime = resolve_training_runtime(
            _Torch(cuda=True, mps=True, bf16=True), "auto"
        )
        self.assertEqual(runtime.device, "cuda:0")
        self.assertEqual(runtime.dtype_name, "bfloat16")
        self.assertEqual(runtime.autocast_device_type, "cuda")

    def test_auto_uses_stable_mps_float32(self) -> None:
        runtime = resolve_training_runtime(_Torch(cuda=False, mps=True), "auto")
        self.assertEqual(runtime.device, "mps")
        self.assertEqual(runtime.dtype_name, "float32")
        self.assertIsNone(runtime.autocast_device_type)

    def test_auto_falls_back_to_cpu(self) -> None:
        runtime = resolve_training_runtime(_Torch(cuda=False, mps=False), "auto")
        self.assertEqual(runtime.device, "cpu")
        self.assertEqual(runtime.dtype_name, "float32")

    def test_unavailable_requested_device_fails_closed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "MPS.*unavailable"):
            resolve_training_runtime(_Torch(cuda=False, mps=False), "mps")
        with self.assertRaisesRegex(RuntimeError, "CUDA.*unavailable"):
            resolve_training_runtime(_Torch(cuda=False, mps=True), "cuda:1")

    def test_smoke_rows_are_deterministic_and_bounded(self) -> None:
        rows = [{"example_id": f"example-{index}"} for index in range(10)]
        first = smoke_rows(rows, 3)
        second = smoke_rows(list(reversed(rows)), 3)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        with self.assertRaisesRegex(ValueError, "exceeds available"):
            smoke_rows(rows, 11)

    def test_saved_checkpoint_enables_cache_without_changing_training_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "checkpoint"
            model = _Model()
            processor = _Processor()
            _save_inference_checkpoint(model, processor, output)
            self.assertEqual(model.saved_use_cache, [True])
            self.assertFalse(model.config.use_cache)
            self.assertEqual(model.output, output)
            self.assertEqual(processor.output, output)
            self.assertTrue(model.safe_serialization)

    def test_decoder_freeze_preserves_language_side_and_output_head(self) -> None:
        model = _FreezableModel()
        result = configure_model_freezing(
            model,
            freeze_encoder=False,
            freeze_decoder=True,
        )
        self.assertTrue(all(p.requires_grad for p in model.model.encoder.parameters()))
        self.assertTrue(
            all(not p.requires_grad for p in model.model.decoder.parameters())
        )
        self.assertTrue(all(not p.requires_grad for p in model.proj_out.parameters()))
        self.assertEqual(result["trainable_parameter_count"], 24)
        self.assertEqual(result["frozen_parameter_count"], 59)

    def test_encoder_and_decoder_cannot_both_be_frozen(self) -> None:
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            configure_model_freezing(
                _FreezableModel(),
                freeze_encoder=True,
                freeze_decoder=True,
            )


if __name__ == "__main__":
    unittest.main()
