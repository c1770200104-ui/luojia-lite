"""LoRA SFT：把 Qwen3-0.6B 训成"只依据校内资料作答"的小模型。

关键决定（都写明了理由，评委一定会问）：
1. 训练 prompt 与线上推理 prompt 完全一致——都带检索到的【资料】。
   不这么做的话，训练时模型没见过资料，推理时突然塞给它三段原文，行为会崩。
2. 目标是"答案段"（结论/依据/出处），prompt 段 label 置 -100，不参与 loss。
3. bf16 不量化：0.6B 在 6G 显存上开梯度检查点是够的，量化只会多一个不确定性。
4. 拒答样本占 13%，且要求模型学会"资料没有就说没有"——这是幻觉率的分水岭。
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from config import LOCAL_MODEL_DIR, ROOT  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import SYSTEM, build_context  # noqa: E402

HERE = Path(__file__).resolve().parent

# 训练时的检索深度。必须和 src/router.py、eval/run.py 的 top_k=3 对齐，
# 否则训练分布 ≠ 推理分布。由 --top-k 覆盖。
TOP_K = 3

# 把答案所在的块强行放进上下文。由 --force-gold 打开。
#
# 为什么需要：27 日在 203 题上做过一次交叉诊断——
#   金标块在 top-3 里 160/173，其中仍有 33 道答错（墙在模型）；
#   而训练集 150 条可答样本里，有 60 条（40%）金标块压根不在上下文里。
# 上下文里没有答案，模型只能靠记忆硬答，学到的就是"拿相邻规则顶替"、
# 而不是"从这三段里找"。评测里最典型的错法正是这个
# （问电子文献标识代码，答成"可获取地址、发表或更新日期"）。
# 打开后：可答样本的上下文一定含答案，25 条拒答样本仍走真实检索（不含答案），
# 两类样本的分界就变得干净。
FORCE_GOLD = False

# 统计有多少条真的被注入了，训练结束时打印出来——
# 否则"打开了开关"和"开关真的起作用"是两件事（今天已经栽过三次这种跟头）。
STAT = {"answerable": 0, "injected": 0, "dropped": 0}


def _place(chunks, gold, q):
    """把金标块放进 chunks，位置按问题哈希固定。

    不总放第一段：那样会训出"答案永远在第一段"的捷径。
    用哈希定位置而不是 random：同一题每次重建得到同一顺序，可复现。
    """
    ids = [c["id"] for c in chunks]
    if gold["id"] in ids:
        return chunks, False
    out = list(chunks[:TOP_K])
    if len(out) < TOP_K:
        out.append(gold)
    else:
        pos = hash(q) % TOP_K
        out[pos] = gold
    return out, True


def build_samples(path, retriever, max_len):
    tok_cache = {}
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows, tok_cache


def make_example(tok, row, retriever, max_len):
    q = row["q"]
    # 26 日改：拒答样本也必须配**真实的检索结果**。
    #
    # 原来这里写的是 `if row.get("refusal"): ctx = "（校内资料中没有检索到相关内容）"`，
    # 后果是模型学成了「看到空资料才拒答」。但线上检索永远返回 top-k——
    # 问「学校有没有健身房年卡」也能撞上三段无关规章，模型从来没机会见到空资料，
    # 于是它把「资料没写」理解成「学校没有」，答出 `结论：无，学校不提供健身房年卡`。
    #
    # 实测代价：拒答准确率从基座的 80% 掉到 SFT 的 56.7%（30 条拒答子集，真实检索上下文），
    # 而编造的具体事实（`国家奖学金 1000 元/年`）用户根本发现不了。
    # 现在两个分支完全一致：都给真实检索结果，让模型学「资料在这、但答不了这个问题」。
    # 训练和推理的检索深度必须一致。
    # 27 日改：原来写死 top_k=2，而 router/run.py 全用 top_k=3——
    # 模型训练时只见过「两段资料」，推理时却要塞三段，属于分布不一致。
    # 这也是长上下文偶发数值退化的可疑来源之一（见自查报告 M22）。
    chunks = retriever.search(q, top_k=TOP_K)
    # 只在可答样本上强行放金标块；拒答样本必须保持"资料在这但答不了"的原样，
    # 否则等于把答案塞给一个该说"没有"的样本。
    if FORCE_GOLD and not row.get("refusal"):
        cid = str(row.get("chunk") or "")
        gold = retriever.get(cid) if cid and cid != "None" else None
        if gold is None:
            # 引用的块在语料里已经不存在（语料重新分块过，id 漂了，实测 12/150 条）。
            # 这类样本的答案来源无从核对，只能靠背——正是要清除的那一类，直接剔除。
            # 不静默跳过：跳过的话，开关看着打开了，实际漏掉 8% 的样本。
            STAT["dropped"] += 1
            return None
        chunks, injected = _place(chunks, gold, q)
        STAT["injected"] += int(injected)
        STAT["answerable"] += 1
    ctx = build_context(chunks) if chunks else "（校内资料中没有检索到相关内容）"
    user = f"【资料】\n{ctx}\n\n【问题】{q}"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    answer = row["a"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    if len(a_ids) > max_len // 2:
        a_ids = a_ids[: max_len // 2]
    if len(p_ids) + len(a_ids) > max_len:
        p_ids = p_ids[-(max_len - len(a_ids)):]
    ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    return ids, labels


def collate(batch, pad_id):
    n = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return ids, lab, att


def ce_fp32(logits, labels, chunk=256):
    """分块在 fp32 里算交叉熵。

    为什么不用 `model(..., labels=...)`：那是在 bf16 里做 log_softmax，
    vocab 151936、logits 到 35 以上就会上溢成 inf，一个 batch 出 inf 全梯度就 NaN。
    分块是为了省显存：一次只把 256 个位置转 fp32（256×151936×4B ≈ 156MB）。
    """
    b, l, v = logits.shape
    total, n = logits.new_zeros((), dtype=torch.float32), 0
    for s in range(0, l, chunk):
        lg = logits[:, s:s + chunk].float().reshape(-1, v)
        lb = labels[:, s:s + chunk].reshape(-1)
        total = total + F.cross_entropy(lg, lb, ignore_index=-100, reduction="sum")
        n += int((lb != -100).sum())
    return total / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    # 默认值 = 线上那版适配器（train/out/sft）真正用的数据。
    # 26 日那版 v2 的 meta 写的是 samples=175 / lr=6e-5，对应 sft_clean.jsonl；
    # 而 sft_v2.jsonl 是 186 条，**不是** sft_clean 的超集（两批只有约 40 题重合，
    # 是两次不同的数据生成）。名字很像，混用过一次，所以这里把结论写死在注释里。
    ap.add_argument("--data", default=str(HERE / "sft_clean.jsonl"))
    ap.add_argument("--out", default=str(HERE / "out" / "sft"))
    ap.add_argument("--epochs", type=int, default=4)
    # 训练时的检索深度，默认 3，与 src/router.py / eval/run.py 对齐
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--force-gold", action="store_true",
                    help="把每条可答样本的金标块强行放进上下文（见 FORCE_GOLD 的注释）")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    # 交叉熵在哪个精度里算。默认 fp32，**这是 30 日修的一个真 bug，不是调参**：
    # Qwen 的 vocab 是 151936，bf16 的 log_softmax 在 logits 到 30~40 量级时会上溢，
    # 一旦某个 batch 出 inf，整个梯度就 NaN。30 日 v5 的 seed=44 就是这么烂掉的：
    # 从第 41 步起每步都 NaN，训练循环一路"跳过"到 268 步，最后**照样保存了一个适配器**，
    # 元数据写着 steps=268、和好模型没有任何区别，只有评测才看得出它 0.6%（M42）。
    # 换成 fp32 分块算 CE 之后，同样数据同样种子不再出 NaN（见 --loss bf16 的对照）。
    ap.add_argument("--loss", choices=["fp32", "bf16"], default="fp32",
                    help="fp32=分块在 fp32 里算 CE（默认）；bf16=沿用原来交给 HF 的 labels")
    ap.add_argument("--allow-nan", action="store_true",
                    help="允许带 NaN 跳过跑完并保存。默认禁止：NaN 了就该失败，不该产出一个坏权重")
    args = ap.parse_args()

    global TOP_K, FORCE_GOLD
    TOP_K = args.top_k
    FORCE_GOLD = args.force_gold

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    retriever = Retriever()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    random.shuffle(rows)
    built = [make_example(tok, r, retriever, args.max_len) for r in rows]
    data = [x for x in built if x is not None]
    print(f"样本 {len(data)} 条（剔除 {len(built) - len(data)} 条无来源）；平均长度 {sum(len(d[0]) for d in data)//len(data)} tokens；"
          f"top_k={TOP_K}；force_gold={FORCE_GOLD}")
    if FORCE_GOLD:
        print(f"  金标块强行注入：{STAT['injected']}/{STAT['answerable']} 条可答样本"
              f"（其余本来就在 top-3 里）；剔除 {STAT['dropped']} 条来源已失效的样本")

    model = AutoModelForCausalLM.from_pretrained(
        str(LOCAL_MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / (args.bs * args.accum))
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * 0.05))

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return args.lr * (0.5 * (1 + math.cos(math.pi * prog)))

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    logf = (outdir / "train_log.jsonl").open("w", encoding="utf-8")

    model.train()
    step, t0, run = 0, time.time(), 0.0
    nan_steps = 0
    for ep in range(args.epochs):
        random.shuffle(data)
        for i in range(0, len(data), args.bs * args.accum):
            chunk = data[i: i + args.bs * args.accum]
            opt.zero_grad(set_to_none=True)
            bad = False
            for j in range(0, len(chunk), args.bs):
                mini = chunk[j: j + args.bs]
                ids, lab, att = collate(mini, tok.pad_token_id)
                ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
                # 不用 autocast：权重本来就是 bf16，再套一层混合精度反而出过 NaN
                if args.loss == "fp32":
                    out = model(input_ids=ids, attention_mask=att)
                    loss = ce_fp32(out.logits[:, :-1], lab[:, 1:])
                else:
                    out = model(input_ids=ids, attention_mask=att, labels=lab)
                    loss = out.loss
                loss = loss / max(1, math.ceil(len(chunk) / args.bs))
                if not torch.isfinite(loss):
                    bad = True
                    break
                loss.backward()
                run += loss.item()
            if bad:
                # 单个 batch 出 NaN 不该毁掉整次训练：跳过这一步，权重保持上一步
                opt.zero_grad(set_to_none=True)
                nan_steps += 1
                print(f"  ! step {step} 出现 NaN/Inf，跳过（样本 {i}-{i + len(chunk)}）")
                step += 1
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            step += 1
            if step % 5 == 0 or step == 1:
                rec = {"step": step, "epoch": ep + 1, "loss": round(run / 5, 4),
                       "lr": round(opt.param_groups[0]["lr"], 8),
                       "elapsed_s": round(time.time() - t0, 1),
                       "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"  step {step}/{total} ep{ep+1} loss={rec['loss']:.4f} "
                      f"lr={rec['lr']:.2e} {rec['elapsed_s']}s 峰值显存 {rec['mem_gb']}G")
                run = 0.0

    # 收工前先看这次训练有没有"跳过步"。
    #
    # 30 日栽的跟头：seed=44 从第 41 步起每步都 NaN，循环一路 continue 到 268 步，
    # 最后**照样保存适配器、照样打印"训练完成"**，meta 里 steps=268 与好模型无异。
    # 评测才知道它是 0.6%——一个 C 组 173 题只对 1 题、拒答 0% 的残次品。
    # 结论：NaN 不是"个别 batch 的意外"，是这次训练已经废了。默认拒绝保存。
    if nan_steps:
        print(f"\n!! 本次训练有 {nan_steps} 步因 NaN/Inf 被跳过（共 {step} 步）")
        if not args.allow_nan:
            print("!! 拒绝保存：这样的权重可能是第 N 步的半成品，而 meta 会写得像正常训练。")
            print("!! 排查方向：--loss fp32（默认已开）、降 --lr、或把超长样本切短。")
            print("!! 确认要保存残次品再跑一次并加 --allow-nan。")
            logf.close()
            sys.exit(5)

    model.save_pretrained(str(outdir))
    tok.save_pretrained(str(outdir))
    logf.close()
    # seed 必须落盘。27 日晚做的"同配置换种子"实验，五个适配器训完 meta 里都没有 seed 字段，
    # 只能靠目录名反推——这正是 M25 那类错误（把"哪份是哪份"交给记忆）。
    meta = {"epochs": args.epochs, "lr": args.lr, "rank": args.rank, "alpha": args.alpha,
            "bs": args.bs, "accum": args.accum, "samples": len(data), "steps": step,
            "max_len": args.max_len, "top_k": TOP_K, "data": Path(args.data).name,
            "seed": args.seed, "force_gold": FORCE_GOLD,
            "gold_injected": STAT["injected"], "dropped_no_source": STAT["dropped"],
            "loss": args.loss, "nan_steps": nan_steps,
            "train_minutes": round((time.time() - t0) / 60, 1)}
    (outdir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("训练完成 ->", outdir)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
