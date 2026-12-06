"""DPO：在 SFT 权重上继续训，让模型更偏向"带出处、不编数字"的那一条。

实现细节（都跟显存有关，6G 上必须抠）：
1. 参考模型不额外加载一份，直接用 peft 的 disable_adapter() 现算——
   等价于"未加 LoRA 的基座"，但省掉一份 1.2G 权重，这是 6G 能跑起来的关键。
2. beta=0.1：偏离 SFT 太远会开始胡说，这个值试过 0.5 明显过拟合偏好数据。
3. 只训 LoRA，冻结基座；学习率比 SFT 再低一半。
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
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from config import LOCAL_MODEL_DIR, SFT_ADAPTER  # noqa: E402

HERE = Path(__file__).resolve().parent


def seq_logp(model, ids, labels, att):
    out = model(input_ids=ids, attention_mask=att)
    logits = out.logits[:, :-1, :].float()
    tgt = ids[:, 1:]
    mask = labels[:, 1:] != -100
    lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(HERE / "dpo_pairs.jsonl"))
    ap.add_argument("--out", default=str(HERE / "out" / "dpo"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=900)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.pairs).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"偏好对 {len(rows)} 条")

    tok = AutoTokenizer.from_pretrained(str(SFT_ADAPTER))
    base = AutoModelForCausalLM.from_pretrained(
        str(LOCAL_MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, str(SFT_ADAPTER), is_trainable=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"可训练参数 {sum(p.numel() for p in params)/1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=args.lr)

    def encode(prompt, answer):
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        a = tok(answer + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(p) + len(a) > args.max_len:
            p = p[-(args.max_len - min(len(a), args.max_len // 2)):]
            a = a[: args.max_len // 2]
        ids = p + a
        lab = [-100] * len(p) + a
        return ids, lab

    random.seed(3)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    logf = (outdir / "train_log.jsonl").open("w", encoding="utf-8")

    step, t0 = 0, time.time()
    model.train()
    for ep in range(args.epochs):
        random.shuffle(rows)
        run, run_margin = 0.0, 0.0
        for row in rows:
            ci, cl = encode(row["prompt"], row["chosen"])
            ri, rl = encode(row["prompt"], row["rejected"])
            n = max(len(ci), len(ri))
            pad = tok.pad_token_id or tok.eos_token_id

            def mk(ids, lab):
                t = torch.full((1, n), pad, dtype=torch.long)
                l = torch.full((1, n), -100, dtype=torch.long)
                a = torch.zeros((1, n), dtype=torch.long)
                t[0, : len(ids)] = torch.tensor(ids)
                l[0, : len(lab)] = torch.tensor(lab)
                a[0, : len(ids)] = 1
                return t.cuda(), l.cuda(), a.cuda()

            ci_t, cl_t, ca_t = mk(ci, cl)
            ri_t, rl_t, ra_t = mk(ri, rl)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp_c = seq_logp(model, ci_t, cl_t, ca_t)
                lp_r = seq_logp(model, ri_t, rl_t, ra_t)
                with model.disable_adapter():
                    with torch.no_grad():
                        ref_c = seq_logp(model, ci_t, cl_t, ca_t)
                        ref_r = seq_logp(model, ri_t, rl_t, ra_t)
                margin = (lp_c - ref_c) - (lp_r - ref_r)
                loss = -F.logsigmoid(args.beta * margin).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            run += loss.item()
            run_margin += margin.mean().item()
            if step % 5 == 0:
                rec = {"step": step, "epoch": ep + 1, "loss": round(run / 5, 4),
                       "margin": round(run_margin / 5, 4),
                       "elapsed_s": round(time.time() - t0, 1),
                       "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"  step {step}/{len(rows)*args.epochs} ep{ep+1} loss={rec['loss']:.4f} "
                      f"margin={rec['margin']:.3f} {rec['elapsed_s']}s 显存 {rec['mem_gb']}G")
                run = run_margin = 0.0

    model.save_pretrained(str(outdir))
    tok.save_pretrained(str(outdir))
    logf.close()
    meta = {"pairs": len(rows), "epochs": args.epochs, "beta": args.beta, "lr": args.lr,
            "steps": step, "minutes": round((time.time() - t0) / 60, 1)}
    (outdir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DPO 完成 ->", outdir, meta)


if __name__ == "__main__":
    main()
