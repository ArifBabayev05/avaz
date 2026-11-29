from __future__ import annotations

import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from azcall.model_bootstrap import (
    SEGMENTATION_MEMBER,
    extract_segmentation,
    file_sha256,
)


class ModelBootstrapTests(unittest.TestCase):
    def test_file_sha256_reads_complete_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            path.write_bytes(b"azcall-model")
            self.assertEqual(
                file_sha256(path),
                hashlib.sha256(b"azcall-model").hexdigest(),
            )

    def test_extracts_only_the_expected_segmentation_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "segmentation.tar.bz2"
            payload = b"onnx-model"
            with tarfile.open(archive, mode="w:bz2") as bundle:
                info = tarfile.TarInfo(SEGMENTATION_MEMBER)
                info.size = len(payload)
                bundle.addfile(info, io.BytesIO(payload))
                ignored = tarfile.TarInfo("../ignored.txt")
                ignored.size = 7
                bundle.addfile(ignored, io.BytesIO(b"ignored"))

            destination = root / "models" / "segmentation.onnx"
            extract_segmentation(archive, destination)

            self.assertEqual(destination.read_bytes(), payload)
            self.assertFalse((root / "ignored.txt").exists())


if __name__ == "__main__":
    unittest.main()
