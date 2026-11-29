from __future__ import annotations

import json
import unittest

import numpy as np

from azcall.models import _json_safe


class JsonSerializationTests(unittest.TestCase):
    def test_converts_numpy_scalars_and_mapping_keys(self) -> None:
        value = {
            np.int64(1): np.float32(2.5),
            "flag": np.bool_(True),
            "items": [np.int32(3)],
        }
        converted = _json_safe(value)
        self.assertEqual(converted, {1: 2.5, "flag": True, "items": [3]})
        json.dumps(converted)


if __name__ == "__main__":
    unittest.main()
