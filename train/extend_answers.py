"""v6 数据：训练答案只抄了规则的「第一段」，把它补成**完整那一句**。

30 日量的一个结构性错配：

    评测里 173 道可答题，平均 **1.98 个要点**（115 道正好 2 个、27 道 3 个）
    训练里 488 条可答样本，依据平均只有 **1.03 个分句**（472 条是单句）

而判分器是 `recall >= 0.6`：2 个要点命中 1 个 = 0.5 < 0.6 → **判错**。
也就是说，训练答案的平均形态，放在评测里就是不及格——这正好对上错题解剖里
「P 只抄了一半」占 42%。

v5 是这条链的反向证据：把 65 条依据改得更"严格照抄"（很多变成了更短的单句），
结果要点召回 81.5% → 78.2%（M41）。如果"答案覆盖度跟着训练目标走"这个机制成立，
那往反方向推——**把依据补全**——召回应该上去。

做法（只改一处）：找到依据所在的那一句原文，如果它含 ≥2 个分句、而依据只覆盖了其中一部分，
就用**整句**替换依据。整句是原文，所以改完仍然逐字；不新增任何资料外的内容。
结论行不动（它是摘要，判分读的是整条答案）。

用法：
  python train/extend_answers.py            # 只报告
  python train/extend_answers.py --write    # 写 train/sft_v6.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from config import CORPUS  # noqa: E402


def norm(s):
    return re.sub(r"\s+", "", s or "")


def part(a, key):
    m = re.search(key + r"[：:]\s*(.+)", a or "")
    return m.group(1).strip() if m else ""


def set_part(a, key, val):
    return re.sub(key + r"[：:]\s*.+", f"{key}：{val}", a, count=1)


def clauses(s):
    return [x.strip() for x in re.split(r"[；;]", s) if len(norm(x)) >= 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "sft_v4.jsonl"))
    ap.add_argument("--out", default=str(HERE / "sft_v6.jsonl"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--show", type=int, default=5)
    a = ap.parse_args()

    cor = {c["id"]: c for c in (json.loads(l) for l in
                                Path(CORPUS).read_text(encoding="utf-8").splitlines() if l.strip())}
    rows = [json.loads(l) for l in Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]

    stat = {"kept": 0, "extended": 0, "no_locate": 0, "single_clause": 0}
    out_rows, shown = [], 0
    for r in rows:
        cid = r.get("chunk")
        if r.get("refusal") or not cid or cid == "None":
            out_rows.append(r)
            continue
        c = cor.get(cid)
        if not c:
            out_rows.append(r)
            continue
        basis = part(r["a"], "依据")
        nb = norm(basis)
        hit = None
        for s in re.split(r"[。\n]", c["text"]):
            if nb and nb in norm(s):
                hit = s
                break
        if hit is None:
            # 依据跨了两句、或经过改写：这一类不碰。v5 的教训是"只改能验的那部分"。
            stat["no_locate"] += 1
            out_rows.append(r)
            continue
        cl = clauses(hit)
        if len(cl) < 2:
            stat["single_clause"] += 1
            out_rows.append(r)
            continue
        covered = sum(1 for x in cl if norm(x) in nb)
        if covered >= len(cl):          # 已经覆盖整句
            stat["kept"] += 1
            out_rows.append(r)
            continue
        if covered == 0:
            # 依据只是某个分句里的一个片段（"6 号窗口"），不是"少抄了一段"。
            # 这类补成整句会把无关的材料清单也塞进去——不做。
            stat["fragment"] = stat.get("fragment", 0) + 1
            out_rows.append(r)
            continue
        new = hit.strip()
        if shown < a.show:
            shown += 1
            print(f"— {r['q'][:30]}")
            print(f"   旧（{len(basis)}字/{covered} 段）：{basis[:80]}")
            print(f"   新（{len(new)}字/{len(cl)} 段）：{new[:80]}")
        r = dict(r)
        r["a"] = set_part(r["a"], "依据", new)
        r["src_fix"] = "extend"
        stat["extended"] += 1
        out_rows.append(r)

    print("\n处置统计：")
    for k, v in sorted(stat.items(), key=lambda kv: -kv[1]):
        print(f"  {k:14} {v}")
    n_ans = sum(1 for x in out_rows if not x.get("refusal"))
    print(f"可答 {n_ans}（改动 {stat['extended']} 条，占 {stat['extended'] / max(1, n_ans) * 100:.1f}%）")

    # 复验：改完的每条依据都还得是原文子串
    bad = 0
    for r in out_rows:
        cid = r.get("chunk")
        if r.get("refusal") or not cid or cid == "None":
            continue
        c = cor.get(cid)
        if c and norm(part(r["a"], "依据")) not in norm(c["text"]):
            bad += 1
    print(f"复验：依据不逐字 {bad} 条")

    if a.write:
        Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
                               encoding="utf-8")
        print(f"写入 {a.out}：{len(out_rows)} 条")


if __name__ == "__main__":
    main()
