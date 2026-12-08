"""KNN 核心规则的回归测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import course_features  # noqa: E402
from knn import majority_vote, nearest_neighbors, predict, squared_euclidean  # noqa: E402


class DistanceTests(unittest.TestCase):
    def test_squared_euclidean(self) -> None:
        self.assertEqual(squared_euclidean([0, 0], [3, 4]), 25)
        self.assertEqual(squared_euclidean([1, 2, 3], [1, 2, 3]), 0)

    def test_dimension_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            squared_euclidean([0], [0, 1])


class NeighborTests(unittest.TestCase):
    def test_equal_distance_uses_training_order(self) -> None:
        points = [[0.0], [1.0], [1.0]]
        neighbors = nearest_neighbors(points, [0.0], 3)
        self.assertEqual([index for _, index in neighbors], [0, 1, 2])
        self.assertEqual([distance for distance, _ in neighbors], [0.0, 1.0, 1.0])

    def test_k_must_be_in_range(self) -> None:
        with self.assertRaises(ValueError):
            nearest_neighbors([[0.0]], [0.0], 2)


class VoteTests(unittest.TestCase):
    def test_majority(self) -> None:
        self.assertEqual(majority_vote([0, 0, 1])[0], 0)
        self.assertEqual(majority_vote([0, 1, 1])[0], 1)

    def test_vote_tie_keeps_first_neighbor_class(self) -> None:
        winner, votes = majority_vote([1, 0])
        self.assertEqual(winner, 1)
        self.assertEqual(votes, {1: 1, 0: 1})
        winner, _ = majority_vote([0, 1])
        self.assertEqual(winner, 0)

    def test_predict_returns_votes_and_neighbors(self) -> None:
        points = [[0.0], [1.0], [2.0]]
        labels = [0, 0, 1]
        winner, neighbors, votes = predict(points, labels, [0.2], 2)
        self.assertEqual(winner, 0)
        self.assertEqual([index for _, index in neighbors], [0, 1])
        self.assertEqual(votes, {0: 2})


class FeatureTests(unittest.TestCase):
    def test_course_feature_denominators(self) -> None:
        # 全部 35 个像素，外侧两列是下标 0、4、5、9、...、30、34，共 14 个。
        pixels = [1] * 35
        self.assertEqual(course_features(pixels), [1.0, 1.0])
        pixels = [0] * 35
        self.assertEqual(course_features(pixels), [0.0, 0.0])
        pixels = [0] * 35
        for index in (0, 4, 5, 9, 10, 14, 15, 19, 20, 24, 25, 29, 30, 34):
            pixels[index] = 1
        self.assertEqual(course_features(pixels), [14 / 35, 1.0])


if __name__ == "__main__":
    unittest.main()
