"""v4 数据：在 v3 的配方上加两条——多个问法、以及一道"数字必须能在原文里找到"的闸门。

为什么要动数据：v3 只有 175 条，训练种子的波动就有 6~7 道题（docs/自查报告 M26）。
语料能用于训练的只有 82 个块（67 个够长），**块数扩不了，只能扩"每块问几次"**。

为什么加数字闸门：v3 的配方只在 prompt 里写"不得引入资料以外的数字"，靠模型自觉。
这里改成事后校验——答案里的数字必须出现在原文块里，出现不了就丢掉这条。
这条正好对应主表最看重的那条指标（资料外数字率 0.0%），
而且它是个**训练前就能查的错**，没必要等训完再看指标。

用法：
  python train/build_sft_v4.py --passes 2 --pairs 4 --out train/sft_v4.jsonl
"""

import argparse
import concurrent.futures as cf
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "eval"))

from backends import MaasBackend  # noqa: E402
from config import CORPUS, TIER1_MODEL  # noqa: E402
from judge import numbers_outside  # noqa: E402 复用评测侧的数字口径，别另写一套

SYS = (
    "你是武汉大学本科生院的教务老师。任务是把规章原文改写成学生真实会问的问答对。"
    "铁律：答案只能来自给定资料，不得补充资料以外的任何数字、日期、条件。"
)

# 每块的第二次、第三次问法要换视角，否则会生成"同一句话换几个词"的重复样本。
# 视角是**提问人**的差别，不是让模型编故事。
ANGLES = [
    ("大一新生", "问流程怎么走、要交什么材料，口吻偏小心"),
    ("毕业班学生", "问条件、时间节点、卡在最后一步怎么办，口吻偏急"),
    ("帮同学代问", "复述别人的情况，句子里常带「我同学」「他」"),
    ("辅导员转述", "把学生原话转成正式一点的问法，问的是例外情况"),
]

PROMPT = """资料原文：
{chunk}

请以{who}的身份（{tone}）生成 {n} 个学生真的会问的问题，以及严格基于资料的答案。
要求：问题口语化、带具体限定（专业/年级/时间）；答案只准用资料里的数字和条件。
只输出 JSON，不要解释：
{{"pairs":[{{"q":"问题","conclusion":"一句话结论","basis":"依据原文的条件/数字","cite":"出处章节名"}}]}}"""


def gen(chunk, n, who, tone):
    be = MaasBackend(TIER1_MODEL)
    r = be.chat(
        [{"role": "system", "content": SYS},
         {"role": "user", "content": PROMPT.format(chunk=chunk["text"], n=n, who=who, tone=tone)}],
        max_tokens=900,
    )
    m = re.search(r"\{.*\}", r.text, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for p in obj.get("pairs", []):
        q, c = (p.get("q") or "").strip(), (p.get("conclusion") or "").strip()
        if not q or not c:
            continue
        answer = (f"结论：{c}\n"
                  f"依据：{(p.get('basis') or '').strip()}\n"
                  f"出处：{chunk['title']}（{chunk['source']}）")
        out.append({"q": q, "a": answer, "chunk": chunk["id"], "src": chunk["source"]})
    return out


def bigrams(s):
    s = re.sub(r"[\s，。；：、（）()【】\[\]“”\"'！？!?·—_\-,.:;/]+", "", s or "")
    return {s[i:i + 2] for i in range(len(s) - 1)}


def too_similar(q, kept, thresh=0.82):
    """问题层面的去重。换视角生成最容易产出"同一句话换几个词"，
    这类样本喂进去只会让模型更偏向某一种问法。"""
    a = bigrams(q)
    if not a:
        return True
    for k in kept:
        b = bigrams(k)
        if b and len(a & b) / len(a | b) >= thresh:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "sft_v4.jsonl"))
    ap.add_argument("--holdout", default="15_毕业论文设计,20_学科竞赛")
    ap.add_argument("--passes", type=int, default=2, help="每个块生成几轮")
    ap.add_argument("--pairs", type=int, default=4, help="每轮要几个问题")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refusal-ratio", type=float, default=0.15)
    ap.add_argument("--dry-run", action="store_true", help="只打印块数与预估调用次数")
    args = ap.parse_args()

    chunks = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    hold = tuple(h.strip() for h in args.holdout.split(",") if h.strip())
    pool = [c for c in chunks if not c["id"].startswith(hold) and len(c["text"]) >= 60]
    random.seed(42)
    random.shuffle(pool)
    print(f"训练块 {len(pool)} 个（已排除留出文档 {hold}）")
    print(f"计划 {len(pool)} 块 × {args.passes} 轮 × {args.pairs} 问 ≈ 最多 {len(pool) * args.passes * args.pairs} 条，"
          f"调用 {len(pool) * args.passes} 次")
    if args.dry_run:
        return

    jobs = []
    for c in pool:
        for p in range(args.passes):
            who, tone = ANGLES[p % len(ANGLES)]
            jobs.append((c, who, tone))

    raw, fails = [], 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(gen, c, args.pairs, who, tone): c for c, who, tone in jobs}
        done = 0
        for fut in cf.as_completed(futs):
            done += 1
            try:
                raw.extend(fut.result())
            except Exception as e:
                fails += 1
                print("  · 失败", futs[fut]["id"], str(e)[:80])
            if done % 20 == 0:
                print(f"  进度 {done}/{len(jobs)}，原始 {len(raw)} 条，失败 {fails}")
    print(f"\n原始产出 {len(raw)} 条，调用失败 {fails} 次")

    # ---- 三道闸门 ----
    by_id = {c["id"]: c for c in chunks}
    st = {"no_chunk": 0, "short": 0, "dirty": 0, "num_outside": 0, "dup": 0, "ok": 0}
    kept, kept_q = [], []
    for r in raw:
        c = by_id.get(r["chunk"])
        if c is None:
            st["no_chunk"] += 1
            continue
        body = r["a"].split("出处：")[0]
        if len(body) < 20:
            st["short"] += 1
            continue
        # 训练目标里出现图片语法/链接，模型会学着吐 "![](" 这类碎片
        if "![" in body or "http" in body:
            st["dirty"] += 1
            continue
        # 数字闸门：答案里的每个数字都要能在原文块里找到
        out_n, _tot = numbers_outside(r["a"], c["text"])
        if out_n:
            st["num_outside"] += 1
            continue
        if too_similar(r["q"], kept_q):
            st["dup"] += 1
            continue
        kept.append(r)
        kept_q.append(r["q"])
        st["ok"] += 1

    print("闸门：" + "  ".join(f"{k}={v}" for k, v in st.items()))

    # ---- 拒答样本 ----
    from build_sft import REFUSAL  # 复用 v3 的拒答清单，别另起一套

    n_ref = max(len(REFUSAL), int(len(kept) * args.refusal_ratio))
    refusals = []
    for i in range(n_ref):
        q, topic = REFUSAL[i % len(REFUSAL)]
        if i >= len(REFUSAL):
            q = f"{q}（第 {i} 次问）"
        refusals.append({
            "q": q,
            "a": "结论：资料中没有涉及，建议咨询本科生院（027-68756893）\n"
                 f"依据：校内教务规章中未收录与「{topic}」相关的内容\n出处：无",
            "chunk": None, "src": None, "refusal": True,
        })

    allrows = kept + refusals
    random.shuffle(allrows)
    Path(args.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in allrows) + "\n", encoding="utf-8")
    print(f"\n写入 {args.out}：问答 {len(kept)} 条 + 拒答 {len(refusals)} 条 = {len(allrows)} 条")
    per_doc = {}
    for r in kept:
        d = r["chunk"].split("#")[0].split("_", 1)[-1]
        per_doc[d] = per_doc.get(d, 0) + 1
    print("按文档分布（前 8）：", sorted(per_doc.items(), key=lambda x: -x[1])[:8])
    print("样例 Q:", allrows[0]["q"])
    print("     A:", allrows[0]["a"].replace("\n", " | ")[:120])


if __name__ == "__main__":
    main()
