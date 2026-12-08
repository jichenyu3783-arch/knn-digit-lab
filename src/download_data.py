"""从课程网站重新下载原始 data.json。

仓库已经附带 `data/course_data.json`，所以正常复现不需要联网。
如果要从源头刷新数据：

    python src/download_data.py --force

课程站点的连接可能不稳定，脚本会重试 3 次并给出明确错误；失败时保留
仓库内的缓存副本即可，实验仍可复现。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "course_data.json"
URL = "https://relumeow.top/AIIntroduceCourse/ch5-ml/data.json"


def fetch(url: str, attempts: int = 3, timeout: int = 45) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/158.0 Safari/537.36",
                "Accept": "application/json,*/*",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                return response.read()
        except (urllib.error.URLError, TimeoutError, RuntimeError, ConnectionError) as exc:
            last_error = exc
            print(f"第 {attempt}/{attempts} 次下载失败：{exc}", file=sys.stderr)
            if attempt < attempts:
                time.sleep(2 * attempt)
    raise SystemExit(
        "无法从课程网站下载 data.json。请检查网络后重试；"
        "仓库自带的 data/course_data.json 可直接用于复现。"
        f"\n最后错误：{last_error}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="下载课程 KNN 数字字形原始数据")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="覆盖已有文件")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        print(f"已存在：{args.out}（加 --force 覆盖）")
        return 0

    payload = fetch(args.url)
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"下载内容不是合法 JSON：{exc}")
    if "digits" not in data:
        raise SystemExit("下载内容缺少 digits 字段，可能不是课程数据。")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    print(f"已保存：{args.out}")
    print(f"bytes={len(payload)} sha256={digest} digits={len(data['digits'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
