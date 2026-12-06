"""v5 数据：把训练答案里的「依据」改成**原文里逐字存在的那一句**。

为什么只改这一处：

27 日晚上在 C 组 203 题上量过一个数——把每条答案的「依据」里最长的那句拿去和
它自己的检索上下文比，看是不是逐字存在：

    答对的 135 题：逐字 111 条（82.2%）
    答错的 38 题：逐字 14 条（36.8%）

**判对的答案八成在抄原文，判错的答案只有三成七在抄。** 也就是说「依据是否逐字」
是模型自己都能给出来的一个强信号，而我们在训练时没有把它当成硬约束：
v4 的 488 条可答样本里，只有 423 条（86.7%）的依据是逐字的，剩下 65 条是
改写、揉合、或者干脆写成「资料中明确列出……」这种元叙述——
**这 65 条正是在教模型"可以揉着写"**，而评测里 11 道错题（6.5 的 W 类）就是这个毛病。

为什么不在训练脚本里加 loss 项、而是改数据：
这是"答案该长什么样"的问题，不是"哪个 token 概率该高"的问题。
改数据可以让约束在训练前就被检查（这一条能 100% 验），改 loss 只能训完看指标。

做法（逐条）：
1. 已逐字 → 不动。
2. 不逐字但能对上原文某句（相似度 ≥ 0.6）→ 用原文那句替换。
3. 只能对上原文的一段连续片段（覆盖率 ≥ 0.6）→ 用那段片段替换。
4. 对不上（含「资料中明确列出」这类元叙述）→ **丢掉这条**，不修。
   丢样本会少一点数据，但留下的每一条都自洽——比"为了凑数保留错样本"划算。

用法：
  python train/fix_citations.py            # 只报告，不写文件
  python train/fix_citations.py --write    # 写 train/sft_v5.jsonl
"""

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from config import CORPUS  # noqa: E402

META = ("资料中明确列出", "资料仅引用", "资料原文仅描述", "资料中没有", "未包含具体",
        "资料中未", "资料显示为", "资料指出该", "无法从资料")


def part(a, key):
    m = re.search(key + r"[：:]\s*(.+)", a or "")
    return m.group(1).strip() if m else ""


def set_part(a, key, val):
    return re.sub(key + r"[：:]\s*.+", f"{key}：{val}", a, count=1)


def norm(s):
    return re.sub(r"\s+", "", s or "")


def sentences(text):
    out = []
    for s in re.split(r"[。；;！？\n]", text):
        s = s.strip(" ，,、")
        if len(norm(s)) >= 6:
            out.append(s)
    return out


def lcs(a, b):
    """最长公共子串（返回子串本身）。语料句子都在 200 字以内，直接 DP 够快。"""
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return a[m.a:m.a + m.size]


def repair(basis, text):
    """返回 (新依据 or None, 处置标签)。None 表示放弃这条样本。"""
    if not basis:
        return None, "no_basis"
    nt = norm(text)
    if norm(basis) in nt:
        return basis, "kept"
    # 先试「拆成分句、保留仍然逐字的那些」。
    # 逐字保留比"只留最像的一句"更安全：很多依据是两句拼起来的
    # （「由本科生院审核后安排地点；学生根据培养方案选课」），
    # 只留最像的一句会丢半条信息，模型学到的依据就变短了。
    frags = [f.strip(" ，,、") for f in re.split(r"[；;。]", basis) if len(norm(f)) >= 4]
    good = [f for f in frags if norm(f) in nt]
    if frags and sum(len(norm(f)) for f in good) / sum(len(norm(f)) for f in frags) >= 0.6:
        return "；".join(good), "frag_join"
    best, best_r = None, 0.0
    for s in sentences(text):
        r = difflib.SequenceMatcher(None, norm(basis), norm(s), autojunk=False).ratio()
        if r > best_r:
            best, best_r = s, r
    if best and best_r >= 0.6:
        return best, "replaced"
    span = lcs(norm(basis), nt)
    if span and len(span) / max(1, len(norm(basis))) >= 0.6:
        return span, "span"
    if any(k in basis for k in META):
        return None, "dropped_meta"
    return None, "dropped_nomatch"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "sft_v4.jsonl"))
    ap.add_argument("--out", default=str(HERE / "sft_v5.jsonl"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--show", type=int, default=6)
    a = ap.parse_args()

    cor = {c["id"]: c for c in (json.loads(l) for l in
                                Path(CORPUS).read_text(encoding="utf-8").splitlines() if l.strip())}
    rows = [json.loads(l) for l in Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]

    stat = {}
    kept_rows, shown = [], 0
    for r in rows:
        cid = r.get("chunk")
        if r.get("refusal") or not cid or cid == "None":
            kept_rows.append(r)
            stat["refusal"] = stat.get("refusal", 0) + 1
            continue
        c = cor.get(cid)
        if not c:
            stat["dropped_nochunk"] = stat.get("dropped_nochunk", 0) + 1
            continue
        basis = part(r["a"], "依据")
        new, tag = repair(basis, c["text"])
        stat[tag] = stat.get(tag, 0) + 1
        if new is None:
            continue
        if tag != "kept" and shown < a.show:
            shown += 1
            print(f"—[{tag}] {r['q'][:34]}")
            print(f"   旧：{basis[:70]}")
            print(f"   新：{new[:70]}")
        r = dict(r)
        r["a"] = set_part(r["a"], "依据", new)
        r["src_fix"] = tag
        kept_rows.append(r)

    print("\n处置统计：")
    for k, v in sorted(stat.items(), key=lambda kv: -kv[1]):
        print(f"  {k:18} {v}")

    # 写出后必须再验一遍：脚本"以为改好了"和"真的逐字了"是两件事
    # （今天栽过三次这种跟头）。这里逐条重查，不依赖 repair() 的返回值。
    # 判据按**分句**来：多句拼接的依据（"A；B"）整体不是原文子串，但每句都是。
    bad, multi = 0, 0
    for r in kept_rows:
        cid = r.get("chunk")
        if r.get("refusal") or not cid or cid == "None":
            continue
        c = cor.get(cid)
        if not c:
            continue
        frags = [f for f in re.split(r"[；;]", part(r["a"], "依据")) if len(norm(f)) >= 4]
        multi += len(frags) > 1
        if any(norm(f) not in norm(c["text"]) for f in frags):
            bad += 1
    n_ans = sum(1 for r in kept_rows if not r.get("refusal") and r.get("chunk"))
    print(f"复验：可答 {n_ans} 条里依据不逐字的有 {bad} 条"
          f"（{bad / max(1, n_ans) * 100:.1f}%）；其中多句拼接 {multi} 条（每句各自逐字）")
    if a.write:
        Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + "\n",
                               encoding="utf-8")
        n_ans = sum(1 for r in kept_rows if not r.get("refusal"))
        n_ref = sum(1 for r in kept_rows if r.get("refusal"))
        print(f"\n写入 {a.out}：可答 {n_ans} + 拒答 {n_ref} = {len(kept_rows)} 条")


if __name__ == "__main__":
    main()
