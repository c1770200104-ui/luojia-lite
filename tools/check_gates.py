"""路由四道门 + 依据闸门的离线自检，不加载任何模型。

为什么要有这个文件：门 6 现在是线上默认（`CITE_GATE=1`），
它一条判据就能把 33% 的题送去大模型——判错了是**成片**的，
而单元测试是最便宜的兜底。原来这类检查都是临时写在 `tmp/` 里的一次性脚本，
跑完就丢，改一行代码没人知道它坏了。

用法：.venv/Scripts/python.exe tools/check_gates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from router import _cite_in_context, _squash  # noqa: E402

CTX = (
    "[资料 1] 毕业论文的参考文献中，电子文献的标识代码为 ［DB/OL］——联机网上数据库。\n"
    "[资料 2] 图的分图号用 a、b、c 标注，分图题置于分图之下。"
)

CASES = [
    # (说明, 答案, 期望: True=判为"依据在原文里")
    ("逐字引用（全角括号也算）",
     "结论：［DB/OL］。\n依据：电子文献的标识代码为 ［DB/OL］——联机网上数据库", True),
    ("分号拆开后每段都在原文里",
     "结论：见两条。\n依据：图的分图号用 a、b、c 标注；分图题置于分图之下", True),
    ("把两条规则揉成一句（原文里没有这句）",
     "结论：用 a、b。\n依据：分图号用 a、b、c 标注且分图题置于图上方", False),
    ("改写过、不是原文",
     "结论：DB/OL。\n依据：电子文献应该标成联机网上数据库", False),
    ("完全无关的引用",
     "结论：随便。\n依据：学校规定奖学金每年八千元", False),
    ("没有「依据」这一段",
     "结论：［DB/OL］", False),
    ("依据为空",
     "结论：［DB/OL］\n依据：", False),
    ("只有一两个字的依据（太短，不作判据）",
     "结论：好\n依据：好的", False),
    ("拒答句（按定义不在原文里，调用方应跳过）",
     "结论：资料中没有涉及。\n依据：资料中没有涉及", False),
]

# 空白差异不该影响判断：模型经常多打一个空格
CASES.append((
    "中间多一个空格",
    "结论：x\n依据：电子文献的标识代码 为［DB/OL］——联机网上数据库",
    True,
))


def main() -> int:
    bad = 0
    for name, ans, want in CASES:
        got = _cite_in_context(ans, CTX)
        flag = "OK " if got == want else "NG "
        if got != want:
            bad += 1
        print(f"{flag}{name:<28} 期望 {want!s:<5} 实际 {got}")

    # 顺手验一下 _squash：所有空白都要被吃掉
    if _squash(" a b\t c\n") != "abc":
        print("NG _squash 没有吃掉全部空白")
        bad += 1

    print()
    if bad:
        print(f"!! {bad} 条不符合预期")
        return 1
    print(f"全部 {len(CASES)} 条通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
