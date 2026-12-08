# 数据说明

- `course_data.json`：课程页面“下载原始数据”提供的完整 JSON，本实验只使用其中的 `digits` 字段。
- 来源：<https://relumeow.top/AIIntroduceCourse/ch5-ml/data.json>
- 下载日期：2026-12-08
- SHA-256：`dffe916b82ccea78f6a7233610bced009410e2bd965a04023342de7a903a2f2f`
- 数字字形：5 列 × 7 行 = 35 个二值像素，标签 0/1，保留原始 `split` 字段。
- 这些是课程生成的合成教学字形，不是 MNIST 或真实手写扫描件。

如不希望依赖仓库内缓存，可运行 `python src/download_data.py --force` 从来源刷新。课程站点不可达时，缓存副本仍足以复现实验。
