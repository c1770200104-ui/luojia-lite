"""离线重算评分。

口径一变（比如把拒答模板里的咨询电话从"编造数字"白名单里剔掉），
不必把模型重跑一遍——答案原文就在 `results/detail_*.json` 里，
重新判一次即可。检索是确定性的（字符 bigram TF-IDF，无随机），
所以能复现出评测当时的上下文。

用法：python eval/rejudge.py [A B C D E] [--tag _b8]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from judge import judge  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import build_context  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
EMPTY = "（校内资料中没有检索到相关内容）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*", default=list("ABCDE"))
    ap.add_argument("--tag", default="", help="口径后缀，如 _b8（批量口径的明细文件）")
    args = ap.parse_args()
    groups = args.groups or list("ABCDE")
    r = Retriever()
    for g in groups:
        p = RES / f"detail_{g}{args.tag}.json"
        if not p.exists():
            print(f"{g}{args.tag}: 无明细，跳过")
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        before = sum(x["ok"] for x in rows) / len(rows) * 100
        for row in rows:
            chunks = r.search(row["q"], top_k=3)
            ctx = build_context(chunks) if chunks else EMPTY
            row.update(judge(row, row["answer"], ctx))
        after = sum(x["ok"] for x in rows) / len(rows) * 100
        p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{g}{args.tag}: n={len(rows)} 准确 {before:.1f}% -> {after:.1f}%（仅口径变化，答案未动）")


if __name__ == "__main__":
    main()
