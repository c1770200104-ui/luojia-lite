"""用 MaaS 的 qwen-flash 合成 SFT 数据。

做法不是"让大模型自由发挥"，而是：给一段真实规章原文，让它改写成学生口吻的问答，
答案必须是「结论 / 依据 / 出处」三段式，且不得引入资料以外的数字。

另外按 15% 掺入"拒答样本"——资料没有的就明确说没有。
这一条直接决定模型会不会乱编，很多开源数据里没有，是这份数据的差异点。
"""

import argparse
import concurrent.futures as cf
import json
import random
import re
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "src"))

from backends import MaasBackend  # noqa: E402
from config import CORPUS, TIER1_MODEL  # noqa: E402

OUT = __import__("pathlib").Path(__file__).resolve().parent / "sft_300.jsonl"

SYS = (
    "你是武汉大学本科生院的教务老师。任务是把规章原文改写成学生真实会问的问答对。"
    "铁律：答案只能来自给定资料，不得补充资料以外的任何数字、日期、条件。"
)

PROMPT = """资料原文：
{chunk}

请生成 {n} 个学生真的会问的问题（口语化，带专业/年级等具体限定），以及严格基于资料的答案。
只输出 JSON，不要解释：
{{"pairs":[{{"q":"问题","conclusion":"一句话结论","basis":"依据原文的条件/数字","cite":"出处章节名"}}]}}"""

REFUSAL = [
    ("明天武汉的天气怎么样", "天气"),
    ("学校哪个食堂最好吃", "饮食"),
    ("宿舍的热水器坏了找谁修", "后勤报修"),
    ("帮我写一篇关于人工智能的论文", "写作"),
    ("今天足球比赛结果是多少", "体育赛事"),
    ("武汉大学有几个校区", "校情概况"),
    ("从武汉站怎么坐车到学校", "交通"),
    ("推荐几本机器学习入门书", "书单推荐"),
    ("我的银行卡丢了怎么办", "银行"),
    ("明天的高数课在哪个教室", "临时课表"),
    ("研究生宿舍怎么申请", "研究生事务"),
    ("校园网密码忘了怎么改", "网络"),
]


def gen_pairs(chunk, n=2):
    be = MaasBackend(TIER1_MODEL)
    r = be.chat(
        [{"role": "system", "content": SYS},
         {"role": "user", "content": PROMPT.format(chunk=chunk["text"], n=n)}],
        max_tokens=700,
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
        answer = (
            f"结论：{c}\n"
            f"依据：{(p.get('basis') or '').strip()}\n"
            f"出处：{chunk['title']}（{chunk['source']}）"
        )
        # 训练目标里只要出现图片语法/多余链接，模型就会学着吐 "![](" 这类碎片。
        # 宁可丢掉这一条，也别把噪声喂进去。
        body = answer.split("出处：")[0]
        if "![" in body or "http" in body or len(c) < 6:
            continue
        out.append({"q": q, "a": answer, "chunk": chunk["id"], "src": chunk["source"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--holdout", default="15_毕业论文设计,20_学科竞赛",
                    help="按文档前缀留出评测域，这些文档的语料绝不进训练集")
    ap.add_argument("--max-chunks", type=int, default=150)
    args = ap.parse_args()

    chunks = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    hold = tuple(h.strip() for h in args.holdout.split(",") if h.strip())
    chunks = [c for c in chunks if not c["id"].startswith(hold)]
    print(f"排除留出文档 {hold} 后剩 {len(chunks)} 块")
    random.seed(42)
    # 长块更有信息量，优先生成；短块跳过能省 token
    pool = [c for c in chunks if len(c["text"]) >= 60]
    random.shuffle(pool)
    pool = pool[: args.max_chunks]

    rows = []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(gen_pairs, c, 3 if len(c["text"]) > 120 else 2): c for c in pool}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                rows.extend(fut.result())
            except Exception as e:
                print("  · 失败", futs[fut]["id"], e)
            if i % 20 == 0:
                print(f"  进度 {i}/{len(pool)}，已产出 {len(rows)} 条")

    # 拒答样本：占 15%，混进去让模型学会"不知道就说不知道"
    n_ref = max(len(REFUSAL), int(len(rows) * 0.15))
    refusals = []
    for i in range(n_ref):
        q, topic = REFUSAL[i % len(REFUSAL)]
        if i >= len(REFUSAL):
            q = q + "（" + str(i) + "）"  # 避免完全重复
        refusals.append({
            "q": q,
            "a": "结论：资料中没有涉及，建议咨询本科生院（027-68756893）\n"
                 "依据：校内教务规章中未收录与「%s」相关的内容\n出处：无" % topic,
            "chunk": None,
            "src": None,
            "refusal": True,
        })

    allrows = rows + refusals
    random.shuffle(allrows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n写入 {OUT}：问答 {len(rows)} 条 + 拒答 {len(refusals)} 条 = {len(allrows)} 条")
    for r in allrows[:3]:
        print("  样例 Q:", r["q"])
        print("      A:", r["a"].replace("\n", " | ")[:120])


if __name__ == "__main__":
    main()
