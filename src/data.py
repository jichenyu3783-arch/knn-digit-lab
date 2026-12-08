"""读取课程原始数据并检查划分。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "course_data.json"
SOURCE_URL = "https://relumeow.top/AIIntroduceCourse/ch5-ml/data.json"
COURSE_URL = "https://relumeow.top/AIIntroduceCourse/ch5-ml/index.html"


def load_course_data(path: Path = DATA_PATH) -> dict[str, Any]:
    """返回课程 data.json 的完整内容。"""
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if "digits" not in data:
        raise ValueError("数据文件缺少 digits 字段")
    return data


def load_digits(path: Path = DATA_PATH) -> list[dict[str, Any]]:
    """只返回数字字形记录。"""
    return load_course_data(path)["digits"]


def split_digits(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按原始 split 字段划分，保持文件中的样本顺序。"""
    train = [row for row in rows if row.get("split") == "train"]
    test = [row for row in rows if row.get("split") == "test"]
    if len(train) + len(test) != len(rows):
        raise ValueError("存在 split 既不是 train 也不是 test 的记录")
    return train, test
