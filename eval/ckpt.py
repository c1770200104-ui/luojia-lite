"""评测断点续跑的公共件。

本机 3060 Laptop 在 WDDM 下会随机抛 `illegal memory access` /
`CUBLAS_STATUS_INTERNAL_ERROR`（已排除显存增长：allocated 全程稳在 1184M）。
一旦抛出，CUDA context 就废了，同一进程后面每题都失败。
所以凡是跑 GPU 的评测，都要**逐题落盘**，崩了重启接着跑。
"""

import json
from pathlib import Path


def load(path: Path) -> dict:
    """读回已完成项，按题号索引。半截行直接丢掉。"""
    done = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        done[int(d["i"])] = d["rec"]
    return done


def append(path: Path, i: int, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"i": i, "rec": rec}, ensure_ascii=False) + "\n")
        f.flush()
