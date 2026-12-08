"""用 Pillow 生成实验图表。

项目不依赖 matplotlib：中文字体、图例、坐标轴和标注全部显式绘制，
这样换一台机器只要系统里有微软雅黑/黑体就能复现同样的 PNG。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

from features import course_features, pixels_to_rows

S = 2  # 以 2 倍分辨率绘制，插入 PDF 后仍清晰
BG = "#ffffff"
PANEL = "#f7f9fc"
INK = "#17253a"
MUTED = "#5c6f82"
GRID = "#dbe4ee"
BLUE = "#2365d9"
ORANGE = "#b75424"
PURPLE = "#6b3cc4"
GREEN = "#087e67"
LIGHT_BLUE = "#eaf1fc"
LIGHT_ORANGE = "#fbefe9"

FONT_PATHS = {
    False: [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ],
    True: [
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
    ],
}
_FONT_CACHE: dict[tuple[bool, int], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (bold, size * S)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for path in FONT_PATHS[bold]:
        if path.exists():
            loaded = ImageFont.truetype(str(path), size * S)
            _FONT_CACHE[key] = loaded
            return loaded
    fallback = ImageFont.load_default(size=size * S)
    _FONT_CACHE[key] = fallback
    return fallback


def canvas(width: int, height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (width * S, height * S), BG)
    return image, ImageDraw.Draw(image)


def xy(value: float) -> int:
    return int(round(value * S))


def text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    value: str,
    size: int = 22,
    fill: str = INK,
    bold: bool = False,
    anchor: str | None = None,
) -> None:
    draw.text((xy(x), xy(y)), value, font=font(size, bold), fill=fill, anchor=anchor)


def rounded(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    fill: str = PANEL,
    outline: str | None = None,
    radius: float = 12,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(
        tuple(xy(value) for value in box),
        radius=xy(radius),
        fill=fill,
        outline=outline,
        width=width * S,
    )


def line(
    draw: ImageDraw.ImageDraw,
    points: Iterable[tuple[float, float]],
    fill: str = GRID,
    width: int = 1,
) -> None:
    draw.line([(xy(x), xy(y)) for x, y in points], fill=fill, width=width * S)


def glyph(
    draw: ImageDraw.ImageDraw,
    pixels: Sequence[int],
    left: float,
    top: float,
    cell: float,
    color: str = INK,
    empty: str = "#eef3f8",
    outline: str = "#c7d4e2",
    highlight_outer: bool = False,
    highlight_color: str = ORANGE,
) -> None:
    """画 5×7 字形；可选高亮外侧两列。"""
    rows = pixels_to_rows(pixels)
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            x0 = left + col_index * cell
            y0 = top + row_index * cell
            is_outer = col_index in (0, 4)
            fill = color if value else (LIGHT_ORANGE if highlight_outer and is_outer else empty)
            edge = highlight_color if highlight_outer and is_outer else outline
            draw.rectangle(
                (xy(x0), xy(y0), xy(x0 + cell), xy(y0 + cell)),
                fill=fill,
                outline=edge,
                width=(2 if highlight_outer and is_outer else 1) * S,
            )


def wrapped(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    lines: Sequence[str],
    size: int = 18,
    fill: str = MUTED,
    leading: float = 1.5,
    bold: bool = False,
) -> None:
    for index, value in enumerate(lines):
        text(draw, x, y + index * size * leading, value, size=size, fill=fill, bold=bold)


def save(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "PNG", optimize=True)
    return path


def fig_glyph_features(train: list[dict[str, Any]], test: list[dict[str, Any]], out: Path) -> Path:
    sample = test[0]
    pixels = sample["pixels"]
    all_ink = sum(pixels)
    outer_ink = sum(value for index, value in enumerate(pixels) if index % 5 in (0, 4))
    image, draw = canvas(1200, 640)
    text(draw, 55, 35, "一个 5×7 字形怎样变成两个特征", 30, INK, True)
    text(draw, 55, 80, "样本 1 来自课程留出集，真实标签为 0；像素按行优先顺序读取。", 19, MUTED)

    rounded(draw, (55, 120, 430, 590), "#ffffff", GRID)
    text(draw, 78, 138, "样本 1 的字形", 21, INK, True)
    text(draw, 78, 166, "橙色框：外侧第 0、4 列（14 个像素）", 14, ORANGE)
    glyph(draw, pixels, 128, 198, 46, INK, LIGHT_BLUE, "#b9c9dc", True, ORANGE)
    text(draw, 78, 524, "5 列 × 7 行 = 35 个二值像素", 17, MUTED)
    text(draw, 78, 554, "按行优先读成一维向量", 16, MUTED)

    rounded(draw, (465, 120, 1145, 245), LIGHT_BLUE, "#c9daf3")
    text(draw, 490, 139, "方案 A：课程定义的两个墨迹占比", 21, BLUE, True)
    text(draw, 490, 176, f"全部墨迹 = {all_ink} / 35 = {all_ink / 35:.4f}", 21, INK, True)
    text(draw, 490, 208, f"外侧两列 = {outer_ink} / 14 = {outer_ink / 14:.4f}", 21, INK, True)

    rounded(draw, (465, 265, 1145, 390), LIGHT_ORANGE, "#efd3c4")
    text(draw, 490, 284, "方案 B：同一字形的完整像素向量", 21, ORANGE, True)
    text(draw, 490, 321, "x = (p[0], p[1], …, p[34])，每个 p[i] ∈ {0, 1}", 20, INK)
    text(draw, 490, 352, "特征维数 35；不做 PCA，也不做手工压缩。", 18, MUTED)

    rounded(draw, (465, 410, 1145, 505), "#ffffff", GRID)
    text(draw, 490, 426, "同一个距离定义", 19, INK, True)
    text(draw, 490, 460, "d²(q, x) = (q[0]−x[0])² + (q[1]−x[1])²", 22, PURPLE, True)

    text(draw, 465, 535, "两种方案只改变输入特征；训练/测试划分、KNN 和投票规则完全相同。", 18, MUTED)
    return save(image, out / "fig1_glyph_features.png")


def fig_dataset(train: list[dict[str, Any]], test: list[dict[str, Any]], out: Path) -> Path:
    image, draw = canvas(1200, 670)
    text(draw, 55, 35, "课程数据：40 个合成教学字形，沿用原始划分", 30, INK, True)
    text(draw, 55, 80, "数字 0 与 1 各 20 个；训练集和测试集各自类别平衡。", 19, MUTED)

    cards = [
        ("总样本", "40", "0：20 / 1：20", BLUE),
        ("训练集", "30", "0：15 / 1：15", GREEN),
        ("测试集", "10", "0：5 / 1：5", ORANGE),
    ]
    for index, (label, value, detail, color) in enumerate(cards):
        x = 55 + index * 245
        rounded(draw, (x, 120, x + 220, 255), PANEL, GRID)
        text(draw, x + 20, 138, label, 18, MUTED)
        text(draw, x + 20, 166, value, 40, color, True)
        text(draw, x + 20, 220, detail, 16, INK)

    rounded(draw, (55, 282, 1145, 648), "#ffffff", GRID)
    text(draw, 80, 300, "测试集 10 个字形（用于所有 K 与两种表示）", 20, INK, True)
    cell = 14
    start_x = 88
    for index, row in enumerate(test):
        col = index % 5
        line_index = index // 5
        x = start_x + col * 210
        y = 338 + line_index * 125
        glyph(draw, row["pixels"], x, y, cell, BLUE if row["label"] == 0 else ORANGE, "#f4f7fb", "#c9d6e3")
        text(draw, x, y + 7 * cell + 5, f"样本 {index + 1} · 标签 {row['label']}", 15, MUTED)
    text(draw, 80, 610, "这些字形由 5×7 模板加随机扰动生成，不是 MNIST 或真实手写扫描件。", 16, ORANGE)
    return save(image, out / "fig2_dataset.png")


def _draw_matrix(
    draw: ImageDraw.ImageDraw,
    origin_x: float,
    origin_y: float,
    title: str,
    matrix: list[list[int]],
    color: str,
) -> None:
    text(draw, origin_x, origin_y, title, 20, INK, True)
    cell_w, cell_h = 145, 112
    top = origin_y + 58
    text(draw, origin_x + 55, top - 32, "预测 0", 16, MUTED)
    text(draw, origin_x + 200, top - 32, "预测 1", 16, MUTED)
    for row in range(2):
        text(draw, origin_x, top + row * cell_h + 38, f"真实 {row}", 16, MUTED)
        for col in range(2):
            count = matrix[row][col]
            correct = row == col
            fill = "#e8f3ee" if correct else "#fbe9e2"
            edge = GREEN if correct else ORANGE
            x0 = origin_x + 55 + col * cell_w
            y0 = top + row * cell_h
            draw.rectangle(
                (xy(x0), xy(y0), xy(x0 + cell_w - 6), xy(y0 + cell_h - 6)),
                fill=fill,
                outline=edge,
                width=2 * S,
            )
            text(draw, x0 + (cell_w - 6) / 2, y0 + 18, str(count), 36, edge, True, anchor="ma")


def fig_confusion(out: Path) -> Path:
    image, draw = canvas(1200, 560)
    text(draw, 55, 32, "K=3 的混淆矩阵：两种表示都把所有测试样本分对", 29, INK, True)
    text(draw, 55, 76, "行是真实类别，列是预测类别；测试集只有 10 个样本，矩阵格子很小。", 18, MUTED)
    _draw_matrix(draw, 65, 125, "A 课程二维特征", [[5, 0], [0, 5]], BLUE)
    _draw_matrix(draw, 625, 125, "B 完整 35 维像素", [[5, 0], [0, 5]], ORANGE)
    text(draw, 65, 485, "两图的 4 个格子完全相同；对角线 5+5=10，非对角线 0。", 17, MUTED)
    text(draw, 65, 515, "因此在这批数据上，“保留全部像素”没有带来可观测的准确率提升。", 17, ORANGE, True)
    return save(image, out / "fig3_confusion_k3.png")


def fig_sample(out: Path, summary: dict[str, Any], train: list[dict[str, Any]]) -> Path:
    analysis = summary["sample_analysis"]
    image, draw = canvas(1200, 720)
    text(draw, 55, 30, "样本 1：邻居换了，票数没有换", 30, INK, True)
    text(draw, 55, 75, "K=3；两种表示都预测 0，但选中的三个训练样本并不相同。", 19, MUTED)

    rounded(draw, (55, 112, 330, 650), "#ffffff", GRID)
    text(draw, 78, 130, "原字形", 20, INK, True)
    glyph(draw, analysis["pixels"], 88, 175, 40, INK, LIGHT_BLUE, "#b9c9dc")
    text(draw, 78, 490, "样本 1 · 真实标签 0", 17, MUTED)
    text(draw, 78, 522, "A 特征 (0.6857, 0.7143)", 16, MUTED)
    text(draw, 78, 554, "B 特征：35 个 0/1 像素", 16, MUTED)
    text(draw, 78, 600, "5×7 字形", 15, MUTED)

    for panel_index, item in enumerate(analysis["representations"]):
        x0 = 365 + panel_index * 405
        rounded(draw, (x0, 112, x0 + 375, 650), "#ffffff", GRID)
        color = BLUE if item["representation"] == "A" else ORANGE
        text(draw, x0 + 20, 130, f"方案 {item['representation']}：{item['representation_name']}", 17, color, True)
        text(draw, x0 + 20, 162, "最近的 3 个训练样本", 15, MUTED)
        for rank, neighbor in enumerate(item["neighbors"]):
            y = 195 + rank * 118
            glyph(draw, neighbor["pixels"], x0 + 22, y, 9, color if neighbor["label"] else BLUE, "#f4f7fb", "#c9d6e3")
            text(draw, x0 + 102, y + 4, f"训练 #{neighbor['train_index']} · 标签 {neighbor['label']}", 16, INK, True)
            text(draw, x0 + 102, y + 32, f"d² = {neighbor['distance_squared']:.4f}", 15, MUTED)
            text(draw, x0 + 102, y + 55, f"d = {neighbor['distance']:.4f}", 15, MUTED)
        votes = item["votes"]
        rounded(draw, (x0 + 20, 555, x0 + 355, 620), LIGHT_BLUE if item["representation"] == "A" else LIGHT_ORANGE)
        text(draw, x0 + 36, 567, f"投票 0：{votes['0']} 票 / 1：{votes['1']} 票", 16, INK, True)
        text(draw, x0 + 36, 594, f"预测类别 {item['predicted_label']}", 16, color, True)

    text(draw, 55, 675, "A 选 #12/#7/#10，B 选 #1/#0/#3；三个邻居全是 0，所以投票结果均为 3:0。", 17, MUTED)
    return save(image, out / "fig4_sample_k3.png")


def fig_feature_space(train: list[dict[str, Any]], test: list[dict[str, Any]], out: Path) -> Path:
    image, draw = canvas(980, 770)
    text(draw, 48, 28, "方案 A 的二维特征平面：两类已经分开", 28, INK, True)
    text(draw, 48, 70, "点越靠右墨迹越多，越靠上外侧两列墨迹越多；测试集用空心点表示。", 17, MUTED)
    left, top, right, bottom = 105, 120, 900, 620
    for tick in (0, 0.25, 0.5, 0.75, 1):
        x = left + tick * (right - left)
        y = bottom - tick * (bottom - top)
        line(draw, [(x, top), (x, bottom)], GRID, 1)
        line(draw, [(left, y), (right, y)], GRID, 1)
        text(draw, x, bottom + 12, f"{tick:g}", 14, MUTED, anchor="ma")
        text(draw, left - 14, y, f"{tick:g}", 14, MUTED, anchor="rm")
    line(draw, [(left, top), (left, bottom), (right, bottom)], MUTED, 2)
    text(draw, (left + right) / 2, bottom + 45, "全部墨迹占比", 18, INK, anchor="ma")
    # 竖排轴标题
    for index, char in enumerate("外侧两列占比"):
        text(draw, 55, 200 + index * 22, char, 17, INK, anchor="ma")

    def point(pixels: list[int]) -> tuple[float, float]:
        a, b = course_features(pixels)
        return left + a * (right - left), bottom - b * (bottom - top)

    # K=15 的近邻范围（以样本 1 为圆心，第 15 近距离为半径）
    sample_x, sample_y = point(test[0]["pixels"])
    distances = sorted(
        math.sqrt(sum((a - b) ** 2 for a, b in zip(course_features(row["pixels"]), course_features(test[0]["pixels"]))))
        for row in train
    )
    radius = distances[14] / 1.0 * (right - left)
    draw.ellipse(
        (xy(sample_x - radius), xy(sample_y - radius), xy(sample_x + radius), xy(sample_y + radius)),
        outline=PURPLE,
        width=2 * S,
    )

    for row in train:
        x, y = point(row["pixels"])
        color = BLUE if row["label"] == 0 else ORANGE
        draw.ellipse((xy(x - 8), xy(y - 8), xy(x + 8), xy(y + 8)), fill=color)
    for row in test:
        x, y = point(row["pixels"])
        color = BLUE if row["label"] == 0 else ORANGE
        draw.ellipse((xy(x - 9), xy(y - 9), xy(x + 9), xy(y + 9)), fill="#ffffff", outline=color, width=2 * S)
    draw.ellipse(
        (xy(sample_x - 13), xy(sample_y - 13), xy(sample_x + 13), xy(sample_y + 13)),
        fill=INK,
        outline="#ffffff",
        width=2 * S,
    )
    text(draw, sample_x + 22, sample_y + 8, "样本 1", 16, INK, True)

    # 图例
    legend_y = 720
    for index, (color, label, hollow) in enumerate(
        [(BLUE, "训练样本 0", False), (ORANGE, "训练样本 1", False),
         (BLUE, "测试样本（真实类别）", True), (PURPLE, "样本 1 的 K=15 邻域", True)]
    ):
        x = 60 + index * 230
        if hollow:
            draw.ellipse((xy(x), xy(legend_y - 8), xy(x + 16), xy(legend_y + 8)), fill="#ffffff", outline=color, width=2 * S)
        else:
            draw.ellipse((xy(x), xy(legend_y - 8), xy(x + 16), xy(legend_y + 8)), fill=color)
        text(draw, x + 24, legend_y - 10, label, 15, MUTED)
    return save(image, out / "fig5_feature_space.png")


def make_all_figures(
    data: dict[str, Any],
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    summary: dict[str, Any],
    out: Path,
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        fig_glyph_features(train, test, out),
        fig_dataset(train, test, out),
        fig_confusion(out),
        fig_sample(out, summary, train),
        fig_feature_space(train, test, out),
    ]


if __name__ == "__main__":
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import split_digits, load_digits

    rows = load_digits()
    train, test = split_digits(rows)
    summary = json.loads((Path(__file__).resolve().parent.parent / "results" / "summary.json").read_text(encoding="utf-8"))
    print(make_all_figures({}, train, test, summary, Path(__file__).resolve().parent.parent / "figures"))
