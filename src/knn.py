"""K 近邻分类器（仅使用 Python 标准库）。

这里刻意把课程页面的三条规则写成可检查的代码：

1. 距离用平方欧氏距离，排序与开方后的欧氏距离完全一致；
2. 距离相同时按训练样本在输入列表中的先后顺序决定谁先被选中；
3. 票数相同时，选“最近邻序列中先出现”的类别。

第 2、3 条与课程 `python/algorithms.py` 的 `sorted((distance, i))`
和 `max(..., key=votes.get)` 行为一致，便于逐项核对网页结果。
"""

from __future__ import annotations

from collections import Counter
from typing import Hashable, Iterable, Sequence


def squared_euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    """返回两个等长向量的平方欧氏距离。"""
    if len(a) != len(b):
        raise ValueError(f"向量维度不一致：{len(a)} != {len(b)}")
    return sum((x - y) ** 2 for x, y in zip(a, b))


def nearest_neighbors(
    points: Sequence[Sequence[float]],
    query: Sequence[float],
    k: int,
) -> list[tuple[float, int]]:
    """返回 ``(平方距离, 训练样本下标)``，按距离升序、下标升序排列。

    显式把下标作为第二排序键，复现课程实现的“距离相同看样本顺序”。
    """
    if not points:
        raise ValueError("训练集为空")
    if not 1 <= k <= len(points):
        raise ValueError(f"K 必须位于 1..{len(points)}，收到 {k}")
    return sorted(
        (squared_euclidean(point, query), index)
        for index, point in enumerate(points)
    )[:k]


def majority_vote(
    neighbor_labels: Sequence[Hashable],
) -> tuple[Hashable, dict[Hashable, int]]:
    """按最近邻出现顺序计票，平票时返回先出现的类别。"""
    if not neighbor_labels:
        raise ValueError("没有可投票的邻居")
    votes = Counter(neighbor_labels)
    winner = neighbor_labels[0]
    for label in neighbor_labels[1:]:
        # 只有严格更多票才替换，因而平票保留先出现的类别。
        if votes[label] > votes[winner]:
            winner = label
    return winner, dict(votes)


def predict(
    points: Sequence[Sequence[float]],
    labels: Sequence[Hashable],
    query: Sequence[float],
    k: int,
) -> tuple[Hashable, list[tuple[float, int]], dict[Hashable, int]]:
    """预测一个样本，返回 ``(类别, 最近邻, 票数)``。"""
    if len(points) != len(labels):
        raise ValueError("训练特征与标签数量不一致")
    neighbors = nearest_neighbors(points, query, k)
    winner, votes = majority_vote([labels[index] for _, index in neighbors])
    return winner, neighbors, votes


def predict_many(
    points: Sequence[Sequence[float]],
    labels: Sequence[Hashable],
    queries: Iterable[Sequence[float]],
    k: int,
) -> list[tuple[Hashable, list[tuple[float, int]], dict[Hashable, int]]]:
    """对多个查询样本逐一预测。"""
    return [predict(points, labels, query, k) for query in queries]
