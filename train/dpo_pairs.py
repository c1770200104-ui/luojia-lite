"""构造 DPO 偏好对：不靠人工标注，用拒绝采样。

流程（每一题）：
1. 让 SFT 模型对同一问题采样 N 条答案（--samples，默认 2）
2. 用规则打分：三段式格式、是否带出处、是否命中标准答案的关键数字、有没有资料外数字
3. **chosen 用数据集里那条被规则校验过的标准答案**，rejected 用采样里分最低的一条。
   一开始我让模型自己选最好的一条当 chosen，结果 45 个问题只凑出 1 对——
   同一个模型两次采样的质量太接近，规则分打不出差距。换成标准答案做 chosen 才有信号。

为什么要规则打分而不是"让 GPT 评"：可获得、可复现、零成本，
而且规则正好对着我们要模型学会的三件事——格式、引用、不编数字。

27 日补记：v1 只产出 14 对（60 题，缺陷筛选太严），14 对不够 DPO 用，
D 组拒答从 28/30 掉到 16/30 大概率就是这个量级造成的，不是算法问题。
重造时必须同时把 --samples 提到 4~6，并且**换新的输出文件**（下面的续跑逻辑
按问题去重，往旧文件里追加会得到 top_k 混用的数据集）。
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from config import LOCAL_MODEL_DIR, SFT_ADAPTER  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import SYSTEM, build_context  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "dpo_pairs.jsonl"
NUM = __import__("re").compile(r"\d+(?:\.\d+)?")

# 必须和 src/router.py、eval/run.py 的 top_k=3 一致。
# 现有 dpo_pairs.jsonl（14 对）是 top_k=2 时代生成的，每条记录里存了当时的 ctx，
# 所以旧数据本身自洽，只是与线上分布差一段资料；重造时才会用上这个值。
TOP_K = 3


def score(text, gold, ctx):
    s = 0.0
    if "结论" in text:
        s += 0.6
    if "依据" in text:
        s += 0.6
    if "出处" in text:
        s += 0.6
    if "uc.whu.edu.cn" in text or "http" in text:
        s += 0.6
    gold_nums = set(NUM.findall(gold))
    if gold_nums:
        hit = sum(1 for n in gold_nums if n in text)
        s += 1.0 * hit / len(gold_nums)
    ctx_nums = set(NUM.findall(ctx))
    ans_nums = set(NUM.findall(text))
    s -= 0.8 * len([n for n in ans_nums if n not in ctx_nums and n not in gold_nums])
    if len(text) < 20:
        s -= 1.0
    if len(text) > 500:
        s -= 0.3
    return round(s, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--data", default=str(HERE / "sft_v2.jsonl"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(SFT_ADAPTER))
    base = AutoModelForCausalLM.from_pretrained(
        str(LOCAL_MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, str(SFT_ADAPTER))
    model.eval()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"配对来源 {Path(args.data).name}，top_k={TOP_K}，每题采样 {args.samples} 条")
    rows = [r for r in rows if not r.get("refusal")]
    random.seed(11)
    random.shuffle(rows)
    rows = rows[: args.limit]
    retriever = Retriever()

    done = set()
    outp = Path(args.out)
    if outp.exists():
        # 一行一个 JSON；早期版本可能把多条写在同一行，所以按行再逐个解析
        for line in outp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            dec, idx = json.JSONDecoder(), 0
            while idx < len(line):
                try:
                    obj, end = dec.raw_decode(line, idx)
                except json.JSONDecodeError:
                    break
                if isinstance(obj, dict) and obj.get("q"):
                    done.add(obj["q"])
                idx = end
        print(f"续跑：已有 {len(done)} 对，跳过这些题")
    fh = outp.open("a", encoding="utf-8")
    pairs = []
    for i, row in enumerate(rows, 1):
        if row["q"] in done:
            continue
        q = row["q"]
        chunks = retriever.search(q, top_k=TOP_K)
        ctx = build_context(chunks) if chunks else "（校内资料中没有检索到相关内容）"
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{q}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        cands = []
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=180, do_sample=True, temperature=1.15, top_p=0.95,
                num_return_sequences=args.samples,
                pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for seq in out:
            text = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            cands.append((score(text, row["a"], ctx), text))
        cands.sort(key=lambda x: -x[0])
        worst = cands[-1]
        # chosen 用"合成数据里那条被规则校验过的标准答案"，
        # rejected 用模型自己采样出的最差分答案。
        # 一开始我让模型自己选最好的一条当 chosen，结果 45 个问题只凑出 1 对——
        # 因为同一个模型两次采样的质量太接近，规则分打不出差距。改用标准答案做 chosen 才有信号。
        s_gold = score(row["a"], row["a"], ctx)
        bad = worst[1]
        ctx_nums = set(NUM.findall(ctx))
        defects = []
        if "出处" not in bad:
            defects.append("缺出处")
        if len(bad) < 25:
            defects.append("过短")
        if any(n not in ctx_nums for n in NUM.findall(bad)):
            defects.append("资料外数字")
        if "资料中没有" in bad and "资料中没有" not in row["a"]:
            defects.append("误判资料缺失")
        if not defects or worst[1].strip() == row["a"].strip():
            continue
        rec = {"q": q, "prompt": prompt, "chosen": row["a"], "rejected": worst[1],
               "s_chosen": s_gold, "s_rejected": worst[0], "defects": defects,
               "gold": row["a"], "ctx": ctx}
        pairs.append(rec)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        if i % 10 == 0:
            print(f"  {i}/{len(rows)} 已生成 {len(pairs)} 对")

    fh.close()
    print(f"{args.out} 累计 {len(done) + len(pairs)} 对（本次新增 {len(pairs)}）")
    if pairs:
        p = pairs[0]
        print("  样例 chosen:", p["chosen"][:100].replace("\n", " | "))
        print("  样例 rejected:", p["rejected"][:100].replace("\n", " | "))


if __name__ == "__main__":
    main()
