"""数据来源、划分和网页记录的检查。"""

from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_course_data, split_digits  # noqa: E402


class DataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_course_data()
        self.rows = self.data["digits"]
        self.train, self.test = split_digits(self.rows)

    def test_pixel_shape_and_binary_values(self) -> None:
        for row in self.rows:
            self.assertEqual(len(row["pixels"]), 35)
            self.assertTrue(set(row["pixels"]) <= {0, 1})

    def test_split_is_fixed_and_balanced(self) -> None:
        self.assertEqual(len(self.train), 30)
        self.assertEqual(len(self.test), 10)
        self.assertEqual(Counter(row["label"] for row in self.train), {0: 15, 1: 15})
        self.assertEqual(Counter(row["label"] for row in self.test), {0: 5, 1: 5})

    def test_playground_records_match_sample_pixels(self) -> None:
        observations = json.loads(
            (ROOT / "data" / "playground_observations.json").read_text(encoding="utf-8")
        )
        self.assertEqual(observations["knn"]["test_case"]["pixels"], self.test[0]["pixels"])
        self.assertEqual(observations["knn"]["test_case"]["true_label"], self.test[0]["label"])
        self.assertEqual([run["k"] for run in observations["knn"]["runs"]], [1, 3, 7, 15])


if __name__ == "__main__":
    unittest.main()
