"""复现并扩展课程 KNN 数字字形实验。

运行：

    python src/experiment.py

产物全部写入 results/ 与 figures/。脚本只用标准库和 Pillow（绘图）。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DATA_PATH, SOURCE_URL, load_course_data, split_digits  # noqa: E402
from features import PIXEL_COUNT, course_features, pixel_features, pixels_to_rows  # noqa: E402
from knn import predict  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
K_VALUES = (1, 3, 7, 15)
REPRESENTATIONS = {
    "A": ("课程二维墨迹占比", course_features),
    "B": ("完整 35 维像素", pixel_features),
}
WEB_PATH = ROOT / "data" / "playground_observations.json"


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_markdown_table(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def glyph_text(pixels: list[int]) -> str:
    """用 # 和 . 打印字形，便于终端核对。"""
    return "\n".join("".join("#" if value else "." for value in row) for row in pixels_to_rows(pixels))


def describe_run(
    test_row: dict[str, Any],
    test_index: int,
    representation: str,
    feature_fn: Any,
    train: list[dict[str, Any]],
    k: int,
    web_runs: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    x_train = [feature_fn(row["pixels"]) for row in train]
    y_train = [row["label"] for row in train]
    predicted, neighbors, votes = predict(x_train, y_train, feature_fn(test_row["pixels"]), k)
    correct = predicted == test_row["label"]
    web = web_runs[k]
    return {
        "representation": representation,
        "k": k,
        "test_index": test_index,
        "page_label": f"样本 {test_index + 1}",
        "true_label": test_row["label"],
        "predicted_label": predicted,
        "correct": correct,
        "votes": {str(label): votes.get(label, 0) for label in (0, 1)},
        "neighbor_indices": [index for _, index in neighbors],
        "neighbor_labels": [y_train[index] for _, index in neighbors],
        "distances_squared": [round(distance, 8) for distance, _ in neighbors],
        "distances": [round(math.sqrt(distance), 6) for distance, _ in neighbors],
        "kth_distance_rounded": round(math.sqrt(neighbors[-1][0]), 2),
        "web": {
            "predicted_label": web["predicted_label"],
            "votes": {str(label): web["votes"][str(label)] for label in (0, 1)},
            "correct": web["correct"],
            "total": web["total"],
            "accuracy_percent": web["accuracy_percent"],
            "kth_distance": web["kth_distance"],
        },
        "matches_web_sample": (
            predicted == web["predicted_label"]
            and votes.get(0, 0) == web["votes"]["0"]
            and votes.get(1, 0) == web["votes"]["1"]
        ),
    }


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    data = load_course_data()
    rows = data["digits"]
    train, test = split_digits(rows)
    web = json.loads(WEB_PATH.read_text(encoding="utf-8"))
    web_runs = {run["k"]: run for run in web["knn"]["runs"]}

    counts = {
        split: {str(label): sum(1 for row in part if row["label"] == label) for label in (0, 1)}
        for split, part in (("train", train), ("test", test))
    }
    if (counts["train"], counts["test"]) != ({"0": 15, "1": 15}, {"0": 5, "1": 5}):
        raise RuntimeError(f"数据划分与预期不符：{counts}")

    main_rows: list[list[Any]] = []
    prediction_rows: list[list[Any]] = []
    web_rows: list[list[Any]] = []
    confusion: dict[str, Counter[tuple[int, int]]] = {}
    all_runs: list[dict[str, Any]] = []

    for representation, (name, feature_fn) in REPRESENTATIONS.items():
        x_train = [feature_fn(row["pixels"]) for row in train]
        y_train = [row["label"] for row in train]
        for k in K_VALUES:
            predictions: list[int] = []
            for test_index, row in enumerate(test):
                predicted, neighbors, votes = predict(
                    x_train, y_train, feature_fn(row["pixels"]), k
                )
                predictions.append(predicted)
                prediction_rows.append(
                    [
                        representation,
                        k,
                        test_index + 1,
                        row["label"],
                        predicted,
                        int(predicted == row["label"]),
                        votes.get(0, 0),
                        votes.get(1, 0),
                        " ".join(str(index) for _, index in neighbors),
                        " ".join(f"{math.sqrt(distance):.4f}" for distance, _ in neighbors),
                    ]
                )
            correct = sum(int(predicted == row["label"]) for predicted, row in zip(predictions, test))
            total = len(test)
            accuracy = correct / total
            main_rows.append([name, k, correct, total, f"{accuracy:.1%}"])
            if k == 3:
                confusion[representation] = Counter(
                    (row["label"], predicted) for row, predicted in zip(test, predictions)
                )
            sample_run = describe_run(
                test[0], 0, representation, feature_fn, train, k, web_runs
            )
            all_runs.append(sample_run)
            web_rows.append(
                [
                    representation,
                    k,
                    web_runs[k]["correct"],
                    web_runs[k]["total"],
                    f"{web_runs[k]['accuracy_percent']:.1f}%",
                    correct,
                    total,
                    f"{accuracy:.1%}",
                    "是" if (correct == web_runs[k]["correct"] and total == web_runs[k]["total"]) else "否",
                    "是" if sample_run["matches_web_sample"] else "否",
                ]
            )

    write_csv(
        RESULTS / "main_table.csv",
        ["表示方式", "K", "正确数", "测试总数", "准确率"],
        main_rows,
    )
    write_markdown_table(
        RESULTS / "main_table.md",
        ["表示方式", "K", "正确数", "测试总数", "准确率"],
        main_rows,
    )
    write_csv(
        RESULTS / "predictions.csv",
        [
            "表示",
            "K",
            "测试样本",
            "真实标签",
            "预测标签",
            "是否正确",
            "0票",
            "1票",
            "邻居训练下标",
            "邻居距离",
        ],
        prediction_rows,
    )
    write_csv(
        RESULTS / "web_crosscheck.csv",
        [
            "表示",
            "K",
            "网页正确数",
            "网页总数",
            "网页准确率",
            "本地正确数",
            "本地总数",
            "本地准确率",
            "整体一致",
            "样本1票数一致",
        ],
        web_rows,
    )

    confusion_rows: list[list[Any]] = []
    for representation, (name, _feature_fn) in REPRESENTATIONS.items():
        for true_label in (0, 1):
            for predicted_label in (0, 1):
                confusion_rows.append(
                    [name, true_label, predicted_label, confusion[representation][(true_label, predicted_label)]]
                )
    write_csv(
        RESULTS / "confusion_k3.csv",
        ["表示方式", "真实类别", "预测类别", "样本数"],
        confusion_rows,
    )

    # 检查是否存在两种表示预测不同的样本，或者 K=3 的平票。
    prediction_map: dict[tuple[str, int, int], int] = {}
    for row in prediction_rows:
        representation, k, test_index, _true, predicted = row[:5]
        prediction_map[(representation, int(k), int(test_index) - 1)] = int(predicted)
    disagreements = []
    for k in K_VALUES:
        for test_index in range(len(test)):
            if prediction_map[("A", k, test_index)] != prediction_map[("B", k, test_index)]:
                disagreements.append({"k": k, "test_index": test_index})

    vote_ties = []
    for run in all_runs:
        votes = run["votes"]
        if votes["0"] == votes["1"]:
            vote_ties.append(
                {"representation": run["representation"], "k": run["k"], "votes": votes}
            )

    # 没有分歧时按题目要求选“投票最接近”的样本；本数据上所有邻居同类，
    # 因此所有样本的少数票都是 0，选网页核对的样本 1 做展示。
    sample_rows = []
    for representation, (name, feature_fn) in REPRESENTATIONS.items():
        sample_run = next(
            run for run in all_runs if run["representation"] == representation and run["k"] == 3
        )
        neighbors = []
        for rank, (distance, index) in enumerate(
            zip(sample_run["distances_squared"], sample_run["neighbor_indices"]), start=1
        ):
            neighbors.append(
                {
                    "rank": rank,
                    "train_index": index,
                    "label": train[index]["label"],
                    "distance_squared": distance,
                    "distance": round(math.sqrt(distance), 6),
                    "pixels": train[index]["pixels"],
                }
            )
        sample_rows.append(
            {
                "representation": representation,
                "representation_name": name,
                "votes": sample_run["votes"],
                "predicted_label": sample_run["predicted_label"],
                "neighbors": neighbors,
            }
        )

    summary = {
        "source_url": SOURCE_URL,
        "data_file": str(DATA_PATH.relative_to(ROOT)).replace("\\", "/"),
        "data_sha256": sha256(DATA_PATH),
        "python": platform.python_version(),
        "dataset": {
            "total": len(rows),
            "train": len(train),
            "test": len(test),
            "counts": counts,
            "shape": "5 列 × 7 行 = 35 个二值像素",
            "note": "课程生成的教学字形，不是真实手写数字扫描件。",
        },
        "k_values": list(K_VALUES),
        "main_table": [
            {
                "representation": row[0],
                "k": row[1],
                "correct": row[2],
                "total": row[3],
                "accuracy": row[4],
            }
            for row in main_rows
        ],
        "prediction_disagreements": disagreements,
        "vote_ties": vote_ties,
        "sample_analysis": {
            "has_disagreement": bool(disagreements),
            "selection_reason": (
                "两种表示在全部预设 K 上预测相同，且没有相反票；"
                "因此按题目要求分析投票最接近的情形，并选网页核对过的样本 1。"
                if not disagreements
                else "以下样本在两种表示下预测不同。"
            ),
            "test_index": 0,
            "page_label": "样本 1",
            "true_label": test[0]["label"],
            "pixels": test[0]["pixels"],
            "glyph": glyph_text(test[0]["pixels"]),
            "course_features": [round(value, 6) for value in course_features(test[0]["pixels"])],
            "representations": sample_rows,
        },
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 控制台摘要：真实运行时截图会包含这些行。
    print("课程数据：", DATA_PATH)
    print("来源：", SOURCE_URL)
    print(f"样本：{len(rows)}（训练 {len(train)}，测试 {len(test)}）")
    print(f"训练集 0/1：{counts['train']['0']}/{counts['train']['1']}；测试集 0/1：{counts['test']['0']}/{counts['test']['1']}")
    print()
    print("表示方式,K,正确数,测试总数,准确率")
    for row in main_rows:
        print(",".join(str(cell) for cell in row))
    print()
    print("样本 1（真实标签 0）字形（# 为墨迹）：")
    print(" / ".join(summary["sample_analysis"]["glyph"].splitlines()))
    print("课程二维特征 (全部墨迹, 外侧两列) =", summary["sample_analysis"]["course_features"])
    for item in sample_rows:
        print(
            f"{item['representation']} {item['representation_name']}："
            f"投票 0:{item['votes']['0']} / 1:{item['votes']['1']}，预测 {item['predicted_label']}"
        )
    print()
    web_ok = all(row[-2] == "是" and row[-1] == "是" for row in web_rows)
    print("网页核对：", "全部一致" if web_ok else "存在不一致")
    print("两种表示预测分歧：", disagreements if disagreements else "无")
    print("投票平票：", vote_ties if vote_ties else "无（K 均为奇数）")

    # 生成图表；把绘图失败与实验失败区分开。
    try:
        from plots import make_all_figures

        made = make_all_figures(data, train, test, summary, FIGURES)
        print("已生成图表：", f"{len(made)} 张，位于 figures/")
    except Exception as exc:  # pragma: no cover - 仅在 Pillow/字体异常时触发
        print(f"绘图失败：{exc}", file=sys.stderr)
        raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
