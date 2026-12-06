"""构建评测集：只用**训练时没见过的语料块**出题。

这一步是整个项目最容易被质疑的地方——"你的模型是不是背过答案？"
做法很简单但必须做：SFT 数据里出现过的 chunk id 全部排除，
剩下的块才允许出题。切分文件就在 eval/dataset.jsonl 的 chunk 字段里，可复核。

题型配比按原计划：事实型 40% / 流程型 30% / 拒答型 15% / 模糊型 15%。
每条都带 keypoints（从原文摘的硬约束），评分靠它，不靠"感觉答得对不对"。
"""

import concurrent.futures as cf
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backends import MaasBackend  # noqa: E402
from config import CORPUS, TIER1_MODEL  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "dataset.jsonl"
TRAIN_ROWS = HERE.parent / "train" / "sft_300.jsonl"

SYS = "你是武汉大学教务考试的出题人。只依据给定资料出题，答案必须能在资料里找到。"

PROMPT = """资料：
{chunk}

请出 {n} 道{kind}题目。要求：
- 问题用学生口语，可带年级/专业限定，不能照抄原文句子
- 每题答案要能在资料里逐句对上
- keypoints 是从资料里**原样摘出**的关键词/数字/条件（2-3 个，必须是原文中连续出现的子串）
只输出 JSON：
{{"items":[{{"q":"问题","a":"标准答案","keypoints":["原文子串","原文子串"]}}]}}"""

KINDS = ["事实型（问具体规定、数字、时间）", "流程型（问怎么办、走什么手续）"]

REFUSAL_EXTRA = [
    ("武大附近有什么好吃的", "生活"),
    ("怎么申请出国交换到欧洲", "国际交流"),
    ("学校有没有健身房年卡", "体育设施"),
    ("帮我写一份简历", "求职"),
    ("四六级多少分算优秀", "考试评价"),
    ("明天会下雨吗", "天气"),
    ("图书馆的咖啡贵不贵", "生活"),
    ("硕士推免和博士申请哪个难", "升学"),
    ("学校附近租房一个月多少钱", "租房"),
    ("高数期末考几道大题", "具体考试"),
    ("怎么在校园里养猫", "生活"),
    ("计算机学院院长的邮箱是多少", "人员信息"),
    ("能帮我翻译一段英文吗", "翻译"),
    ("武汉有什么好玩的景点", "旅游"),
    ("怎么注销学信网账号", "学信网"),
]


def gen(chunk, n, kind):
    be = MaasBackend(TIER1_MODEL)
    r = be.chat(
        [{"role": "system", "content": SYS},
         {"role": "user", "content": PROMPT.format(chunk=chunk["text"], n=n, kind=kind)}],
        max_tokens=800,
    )
    m = re.search(r"\{.*\}", r.text, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    text = chunk["text"]
    for it in obj.get("items", []):
        q = (it.get("q") or "").strip()
        a = (it.get("a") or "").strip()
        if not q or not a:
            continue
        # keypoints 必须在原文里真的出现，否则就是出题人自己编的，丢弃
        kps = [k.strip() for k in it.get("keypoints", []) if k and k.strip() in text]
        if not kps:
            continue
        out.append({
            "q": q, "gold": a, "keypoints": kps[:4], "type": "fact" if "事实" in kind else "proc",
            "expect_refusal": False, "chunk": chunk["id"], "source": chunk["source"],
        })
    return out


def main():
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    used = set()
    if TRAIN_ROWS.exists():
        for line in TRAIN_ROWS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("chunk"):
                    used.add(r["chunk"])
    pool = [c for c in corpus if c["id"] not in used and len(c["text"]) >= 70]
    print(f"语料 {len(corpus)} 块，训练用过 {len(used)} 块，可用于出题 {len(pool)} 块")
    random.seed(7)
    random.shuffle(pool)

    rows = []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = []
        for i, c in enumerate(pool[:60]):
            futs.append(ex.submit(gen, c, 2, KINDS[0]))
            if i % 2 == 0:
                futs.append(ex.submit(gen, c, 1, KINDS[1]))
        for fut in cf.as_completed(futs):
            try:
                rows.extend(fut.result())
            except Exception as e:
                print("  出题失败", e)

    # 拒答型
    random.shuffle(REFUSAL_EXTRA)
    for q, topic in REFUSAL_EXTRA:
        rows.append({
            "q": q, "gold": "资料中没有涉及", "keypoints": [], "type": "refusal",
            "expect_refusal": True, "chunk": None, "source": None, "topic": topic,
        })

    # 模糊型：错别字 / 指代 / 口语省略。不新出题，直接扰动已有事实型问题
    facts = [r for r in rows if r["type"] == "fact"]
    random.shuffle(facts)
    for r in facts[: max(6, len(rows) // 7)]:
        q = r["q"]
        mutated = None
        if len(q) > 8:
            i = random.randrange(2, len(q) - 2)
            mutated = q[:i] + q[i + 1:]          # 掉一个字
            if random.random() < 0.5:
                mutated = "请问一下，" + mutated
        if mutated:
            rows.append({**r, "q": mutated, "type": "fuzzy"})

    random.shuffle(rows)
    OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )
    from collections import Counter

    c = Counter(r["type"] for r in rows)
    print(f"评测集 {len(rows)} 条 -> {OUT}")
    print("  配比:", dict(c))
    for r in rows[:3]:
        print("  ·", r["type"], r["q"], "| keypoints", r["keypoints"])


if __name__ == "__main__":
    main()
