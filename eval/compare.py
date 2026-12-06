"""两个版本逐题对比：光看总分看不出"是把对的改错了，还是把错的改对了"。

用法：
  python eval/compare.py detail_C_b8_v2baseline.json detail_C_b8_topk3.json

为什么需要它：
28 日出现过一次假象——C 组连跑两次总分都是 43/56，但中间有 4 题翻面。
总分相同 ≠ 模型变稳定。所以任何"改了一处再跑"的结论，都必须看逐题 diff，
而不是只看表头那两行数字。66% 和 66% 可以是完全不同的 66%。
"""

import json
import sys
from pathlib import Path

RESULT = Path(__file__).resolve().parent / "results"


def load(name):
    p = Path(name)
    if not p.exists():
        p = RESULT / name
    rows = json.loads(p.read_text(encoding="utf-8"))
    return {r["q"]: r for r in rows}, len(rows)


def side(a, b, key, fmt="{:.1f}"):
    if key in a and key in b:
        print(f"  {key:<14}{fmt.format(a[key]):>12}{fmt.format(b[key]):>12}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    A, na = load(sys.argv[1])
    B, nb = load(sys.argv[2])
    print(f"A={Path(sys.argv[1]).stem} ({na} 题)   B={Path(sys.argv[2]).stem} ({nb} 题)")

    common = [q for q in A if q in B]
    print(f"共同题目 {len(common)} 条" + ("" if len(common) == na == nb else "  !! 条数不一致，对比不可信"))

    # 1) 关键指标
    def m(rows, qs):
        ans = [rows[q] for q in qs if not rows[q].get("expect_refusal")]
        ref = [rows[q] for q in qs if rows[q].get("expect_refusal")]
        out = [r for r in ans if r.get("nums_outside", 0) > 0]
        return {
            "可答题数": len(ans),
            "答对数": sum(r["ok"] for r in ans),
            "可答准确率": sum(r["ok"] for r in ans) / max(1, len(ans)) * 100,
            "拒答题数": len(ref),
            "拒答正确": sum(r["ok"] for r in ref),
            "空答案": sum(bool(r.get("empty")) for r in rows.values()),
            "资料外数字题": len(out),
            "平均 recall": sum(r.get("recall", 0) for r in ans) / max(1, len(ans)),
            "平均答案字数": sum(len(r.get("answer", "")) for r in rows.values()) / max(1, len(rows)),
        }

    ma, mb = m(A, common), m(B, common)
    # 注意：60 题主集里只有 4 条拒答题，这一列的"拒答正确"几乎不携带信息。
    # 30 条拒答子集是 eval/refusal.py 单独跑的，两边的 28/30 不能与这里的 4/4 混为一谈。
    print(f"\n{'指标':<16}{'A':>12}{'B':>12}{'变化':>12}")
    for k in ma:
        d = mb[k] - ma[k]
        unit = "pt" if "率" in k else ""
        print(f"  {k:<14}{ma[k]:>12.1f}{mb[k]:>12.1f}{d:>+11.1f}{unit}")

    # 2) 逐题翻面
    fix = [q for q in common if not A[q]["ok"] and B[q]["ok"]]
    brk = [q for q in common if A[q]["ok"] and not B[q]["ok"]]
    print(f"\n变对 {len(fix)} 题 / 变错 {len(brk)} 题（净 {len(fix) - len(brk):+d}）")

    for title, qs in (("变对（B 修正了 A 的错误）", fix), ("变错（B 引入了新错误）", brk)):
        if not qs:
            continue
        print(f"\n--- {title} ---")
        for q in qs:
            a, b = A[q], B[q]
            tag = "拒答题" if a.get("expect_refusal") else "可答题"
            print(f"  [{tag}] recall {a.get('recall', 0):.2f} -> {b.get('recall', 0):.2f}  {q[:48]}")
            print(f"      A: {a.get('answer', '')[:110].replace(chr(10), ' / ')}")
            print(f"      B: {b.get('answer', '')[:110].replace(chr(10), ' / ')}")

    # 3) 同一题答案是否逐字相同（判断改动的真实影响面）
    same = sum(1 for q in common if A[q].get("answer") == B[q].get("answer"))
    print(f"\n答案逐字相同 {same}/{len(common)} 题，不同 {len(common) - same} 题")


if __name__ == "__main__":
    main()
