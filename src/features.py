"""课程数字字形的两种输入表示。

字形是 5 列 × 7 行 = 35 个二值像素，按“从左到右、从上到下”的行优先顺序
存成一维列表。方案 A 与课程网页保持一致：

    全部墨迹占比   = 35 个像素中 1 的个数 / 35
    外侧两列占比 = 第 0 列与第 4 列共 14 个像素中 1 的个数 / 14

方案 B 直接使用 35 维二值像素向量。两种表示都使用同一个 KNN、同一个平方
欧氏距离和同一套训练/测试划分，只改变输入特征。
"""

from __future__ import annotations

from typing import Sequence

ROWS = 7
COLS = 5
PIXEL_COUNT = ROWS * COLS
OUTER_PIXEL_COUNT = ROWS * 2


def validate_pixels(pixels: Sequence[int]) -> list[int]:
    """检查字形长度与二值取值，返回普通 list。"""
    values = list(pixels)
    if len(values) != PIXEL_COUNT:
        raise ValueError(f"字形应有 {PIXEL_COUNT} 个像素，收到 {len(values)}")
    if any(value not in (0, 1) for value in values):
        raise ValueError("字形像素必须是 0 或 1")
    return values


def course_features(pixels: Sequence[int]) -> list[float]:
    """方案 A：课程定义的两个墨迹占比特征。"""
    values = validate_pixels(pixels)
    all_ink = sum(values) / PIXEL_COUNT
    outer_ink = sum(
        value for index, value in enumerate(values) if index % COLS in (0, COLS - 1)
    ) / OUTER_PIXEL_COUNT
    return [all_ink, outer_ink]


def pixel_features(pixels: Sequence[int]) -> list[int]:
    """方案 B：保留全部 35 个二值像素。"""
    return validate_pixels(pixels)


def pixels_to_rows(pixels: Sequence[int]) -> list[list[int]]:
    """把 35 维行优先向量还原成 7 行 × 5 列，便于绘图和终端打印。"""
    values = validate_pixels(pixels)
    return [values[row * COLS : (row + 1) * COLS] for row in range(ROWS)]
