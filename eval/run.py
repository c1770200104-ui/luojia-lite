"""五组对照实验 runner。

A 纯大模型（deepseek-flash，同样的检索上下文）
B 本地基座 Qwen3-0.6B
C +LoRA SFT
D +SFT+DPO
E 完整级联（一级=本地 SFT，二级=deepseek-flash）

A~D 都给同一份检索结果，唯一变量是"谁在答"。
E 才走缓存+升级逻辑——这样每一层的增量贡献才看得出来。

用法：
  python run.py --groups A B C          # 只跑指定组
  python run.py --limit 20              # 先小样本验证链路
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backends import build_backend  # noqa: E402
from config import DOMAIN_MIN_SCORE, MAX_NEW_TOKENS, TIER2_MODEL  # noqa: E402
from judge import judge  # noqa: E402
from meter import cost_of  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import SYSTEM, Cascade, build_context  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset.jsonl"
RESULT = HERE / "results"


GROUPS = {
    "A": ("纯大模型 deepseek-flash", "maas:deepseek-flash"),
    "B": ("本地基座 Qwen3-0.6B", "local:base"),
    "C": ("+LoRA SFT", "local:sft"),
    "D": ("+SFT+DPO", "local:dpo"),
    "E": ("完整级联（本地SFT + 大模型兜底）", "cascade"),
}


# 批大小 > 1 时结果单独存一份，绝不覆盖 batch=1 的旧口径数据。
# 两套数字要能并存对照，这是"改测量条件"和"改模型"的区别所在。
BATCH_TAG = ""


# 这些错误一旦出现，**整个 CUDA context 就废了**，同进程里后面每一题都会失败。
# 以前没区分，把异常字符串当答案一条条写进断点：D 组 60 题里 57 条是
# `[ERROR] CUDA error: an illegal memory access`，落盘后重跑还会被当成"已完成"跳过，
# 汇总出来 D 组准确率 0.0%，看起来像"DPO 训崩了"，其实是评测脚本在骗人。
FATAL_MARKS = (
    "cuda", "illegal memory access", "cublas", "cudnn",
    "out of memory", "device-side assert", "nvml",
)


def _fatal(e):
    s = str(e).lower()
    return any(k in s for k in FATAL_MARKS)


def _abort(g, i, e):
    """致命错误：不写断点，直接退出，让 rerun.sh 重启进程从最后一个好点接着跑。"""
    print(f"\n  !! {g} 第 {i} 题触发致命错误，CUDA 上下文已损坏，中止本组："
          f"{str(e)[:100]}", flush=True)
    raise SystemExit(3)


def _suffix(g):
    return f"{g}{BATCH_TAG}"


def _retry(fn, times=3, wait=1.0):
    """单条重试，返回 (结果, 最后一次异常)。

    为什么一定要有这一段：30 日跑 `CITE_GATE=0 CONF_THRESHOLD=-0.05`，14 条答案是
    `[ERROR] 单条也失败`，评测照常计分，于是 **81.5% 被当成"降阈值没用"的证据**——
    其实那 14 条是 WDDM 上的偶发解码异常，重跑就好。
    基础设施失败和模型答错是两件事，混在一起会把一次抖动读成一次退化。
    """
    last = None
    for k in range(times):
        try:
            return fn(), None
        except Exception as e:  # noqa: BLE001
            last = e
            if _fatal(e):
                raise
            if k + 1 < times:
                print(f"    · 重试 {k + 1}/{times - 1}（{str(e)[:60]}）", flush=True)
                time.sleep(wait * (k + 1))
    return None, last

def _partial_path(g):
    return RESULT / f"partial_{_suffix(g)}.jsonl"


def load_partial(g):
    """断点续跑：把已经跑完的题读回来，按题号索引。

    为什么必须有这个：这台 3060 Laptop 在 WDDM 下**随机**抛
    `CUBLAS_STATUS_INTERNAL_ERROR` / `illegal memory access`（不是显存涨，
    探针看 allocated 一直稳在 1184M）。一旦抛出来，整个 CUDA context 就废了，
    同一进程里后面每一题都失败——E 组因此白跑过三次。
    所以每题落盘，崩了就重启进程接着跑。
    """
    p = _partial_path(g)
    done = {}
    if not p.exists():
        return done
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue  # 正好崩在写一半的那一行，丢掉重跑
        rec = d["rec"]
        # 旧版本会把异常文本当答案落盘，读到这种记录必须作废重跑，
        # 否则"崩在哪停在哪"就会变成"崩了也当跑完了"。
        if str(rec.get("answer", "")).startswith("[ERROR]"):
            continue
        done[int(d["i"])] = rec
    return done


def append_partial(g, i, rec):
    with _partial_path(g).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"i": i, "rec": rec}, ensure_ascii=False) + "\n")
        f.flush()


def _probe(be, g, label):
    """开跑前先确认后端真的能出字，否则拒绝开跑。

    28 日踩的坑：SFT_ADAPTER 传了相对路径，而 rerun.sh 会先 cd 到 eval/，
    于是适配器在 eval/train/out/sft_topk3 找不到。这个错误被当成"单题异常"，
    60 题全部落成 [ERROR]、latency 0ms、准确率 3.6%，detail 文件照写、断点照删——
    一个路径错误完整伪装成了"top_k=3 把模型训废了"。
    凡是"整组一起失败"的错，都必须在写第一行结果之前拦住。
    """
    try:
        r = be.chat([{"role": "user", "content": "只回答两个字：在线"}], max_tokens=8)
    except Exception as e:
        msg = str(e)[:200]
        hint = ""
        if "adapter_config" in msg or "adapter_model" in msg:
            hint = "\n     适配器路径不对。注意 rerun.sh 会 cd 到 eval/，请用 ../train/out/xxx 或绝对路径。"
        print(f"\n  !! 组 {g} 的后端 {label} 不可用，拒绝开跑：{msg}{hint}", flush=True)
        raise SystemExit(4)
    if not (r.text or "").strip():
        print(f"\n  !! 组 {g} 的后端 {label} 探活返回空字符串，拒绝开跑", flush=True)
        raise SystemExit(4)
    print(f"  探活 OK：{label} -> {r.text.strip()[:24]!r} {r.latency_ms}ms", flush=True)


def run_single(g, spec, rows, retriever, batch_size=1):
    done = load_partial(g)
    if len(done) >= len(rows):
        print(f"  断点里已有全部 {len(rows)} 题，直接汇总")
        return [done[i] for i in range(1, len(rows) + 1)]
    be = build_backend(spec)
    _probe(be, g, spec)
    out = []
    pending = [(i, row) for i, row in enumerate(rows, 1) if i not in done]
    out_map = {}
    for start in range(0, len(pending), max(1, batch_size)):
        chunk = pending[start:start + max(1, batch_size)]
        ctxs, msgs_list = [], []
        for _, row in chunk:
            chunks = retriever.search(row["q"], top_k=3)
            ctx = build_context(chunks) if chunks else "（校内资料中没有检索到相关内容）"
            ctxs.append(ctx)
            msgs_list.append([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{row['q']}"}])
        try:
            if batch_size > 1 and hasattr(be, "batch_chat"):
                replies = be.batch_chat(msgs_list, max_tokens=MAX_NEW_TOKENS)
            else:
                replies = [be.chat(m, max_tokens=MAX_NEW_TOKENS) for m in msgs_list]
        except Exception as e:
            # 整批失败就退化成逐条，别让一个坏 batch 吞掉 8 题
            print(f"    ! 批 {chunk[0][0]} 失败（{str(e)[:60]}），退化为逐条", flush=True)
            if _fatal(e):
                _abort(g, chunk[0][0], e)
            replies = []
            for m in msgs_list:
                try:
                    replies.append(be.chat(m, max_tokens=MAX_NEW_TOKENS))
                except Exception as e2:
                    if _fatal(e2):
                        _abort(g, chunk[0][0], e2)
                    replies.append(e2)
        for (i, row), ctx, rep in zip(chunk, ctxs, replies):
            if isinstance(rep, Exception):
                if _fatal(rep):
                    _abort(g, i, rep)
                ans, lat, tin, tout, cost = f"[ERROR] {rep}", 0, 0, 0, 0.0
            else:
                ans, lat, tin, tout = rep.text, rep.latency_ms, rep.tok_in, rep.tok_out
                cost = cost_of(rep.backend, rep.model, tin, tout, lat, rep.cost_ms)
            m = judge(row, ans, ctx)
            rec = {**row, **m, "answer": ans, "latency_ms": lat,
                   "tok_in": tin, "tok_out": tout, "cost": cost}
            append_partial(g, i, rec)
            out_map[i] = rec
            print(f"    {i}/{len(rows)} {lat:5d}ms {'OK ' if m['ok'] else 'NG '} "
                  f"{row['q'][:16]}", flush=True)
    out = [done[i] if i in done else out_map[i] for i in range(1, len(rows) + 1)]
    return out


def run_cascade(g, rows, retriever, batch_size=1, tier1="local:sft"):
    from cache import Cache
    from meter import Meter

    done = load_partial(g)
    if len(done) >= len(rows):
        print(f"  断点里已有全部 {len(rows)} 题，直接汇总")
        return [done[i] for i in range(1, len(rows) + 1)]

    # 评测**必须关缓存**。开着的话，同一份题第二次跑会全命中：
    # 成本掉到 0、延迟掉到 3ms、准确率还是上一轮那份答案，看上去"优化成功"，
    # 其实只是把上一次的结果读了回来；而且结果不可复现（取决于上次跑过什么）。
    cascade = Cascade(tier1=tier1, tier2=f"maas:{TIER2_MODEL}", retriever=retriever,
                      cache=Cache(HERE / "results" / "eval_cache.json", enabled=False),
                      meter=Meter(HERE / "results" / "eval_meter.jsonl"))
    # 级联的第一级是本地 SFT，它加载不上同样会让 60 题全废，所以先单独探活
    _probe(build_backend(tier1), g, tier1)

    if batch_size <= 1:
        out = []
        for i, row in enumerate(rows, 1):
            if i in done:
                out.append(done[i])
                continue
            chunks = retriever.search(row["q"], top_k=3)
            ctx = build_context(chunks) if chunks else "（校内资料中没有检索到相关内容）"
            try:
                r = cascade.answer(row["q"])
                ans, lat = r["answer"], r["latency_ms"]
                tin, tout, cost = r["tok_in"], r["tok_out"], r["cost"]
                esc, tier, reason = r["escalated"], r["tier"], r["reason"]
            except Exception as e:
                # 一道题炸掉不该带走整组（这条以前没写，白跑过三次）
                # 但 CUDA 崩了就是另一回事：后面必然全废，必须重启而不是硬记
                if _fatal(e):
                    _abort(g, i, e)
                ans, lat, tin, tout, cost = f"[ERROR] {e}", 0, 0, 0, 0.0
                esc, tier, reason = False, "error", "异常"
                print(f"    ! {i} 异常：{str(e)[:120]}", flush=True)
            m = judge(row, ans, ctx)
            rec = {**row, **m, "answer": ans, "latency_ms": lat,
                   "tok_in": tin, "tok_out": tout, "cost": cost,
                   "escalated": esc, "tier": tier, "reason": reason}
            append_partial(g, i, rec)
            out.append(rec)
            print(f"    {i}/{len(rows)} {tier:5s} {lat:5d}ms "
                  f"{'OK ' if m['ok'] else 'NG '} {row['q'][:16]}", flush=True)
        return out

    # ---- 批量级联 ----
    out_map = {}
    pending = [(i, row) for i, row in enumerate(rows, 1) if i not in done]
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        try:
            res = cascade.answer_many([row["q"] for _, row in chunk], batch_size=batch_size)
        except Exception as e:
            print(f"    ! 批 {chunk[0][0]} 失败（{str(e)[:60]}），退化为单条", flush=True)
            if _fatal(e):
                _abort(g, chunk[0][0], e)
            res = []
            for _, row in chunk:
                # 单条也要重试：WDDM 上偶发的解码异常重跑一次通常就好了。
                # 不重试的代价见 `_retry` 的注释——14 条基础设施故障被算成 14 道错题。
                r, err = _retry(lambda row=row: cascade.answer(row["q"]))
                if r is None:
                    print(f"    ! {row['q'][:12]} 重试后仍失败：{str(err)[:80]}", flush=True)
                    if err is not None and _fatal(err):
                        _abort(g, chunk[0][0], err)
                    res.append({"__err": str(err)})
                else:
                    res.append(r)
        for (i, row), r in zip(chunk, res):
            chunks = retriever.search(row["q"], top_k=3)
            ctx = build_context(chunks) if chunks else "（校内资料中没有检索到相关内容）"
            failed = False
            if r is None or "__err" in r:
                # 基础设施失败**不是答错**。以前这里存一句 "[ERROR] 单条也失败" 就当答案，
                # 评测照常计分，于是"机器抖了 14 次"被读成"准确率掉了 8 个点"（30 日踩过）。
                ans, lat, tin, tout, cost = f"[ERROR] {r.get('__err', '单条也失败') if r else '单条也失败'}", 0, 0, 0, 0.0
                esc, tier, reason = False, "error", "异常"
                failed = True
            else:
                ans, lat = r["answer"], r["latency_ms"]
                tin, tout, cost = r["tok_in"], r["tok_out"], r["cost"]
                esc, tier, reason = r["escalated"], r["tier"], r["reason"]
            m = judge(row, ans, ctx)
            rec = {**row, **m, "answer": ans, "latency_ms": lat,
                   "tok_in": tin, "tok_out": tout, "cost": cost,
                   "escalated": esc, "tier": tier, "reason": reason}
            if failed:
                rec["failed"] = True
            append_partial(g, i, rec)
            out_map[i] = rec
            print(f"    {i}/{len(rows)} {tier:5s} {lat:5d}ms "
                  f"{'OK ' if m['ok'] else 'NG '} {row['q'][:16]}", flush=True)
    return [done[i] if i in done else out_map[i] for i in range(1, len(rows) + 1)]


def summarize(name, rows):
    n = len(rows)
    # 基础设施失败（重试后仍 `[ERROR]`）**不进分母**：它不是模型答错，
    # 计进去等于让机器抖动直接扣分。数目单独报出来，谁看都能复核。
    failed = [r for r in rows if r.get("failed")]
    rows = [r for r in rows if not r.get("failed")] or rows
    lat = sorted(r["latency_ms"] for r in rows)
    nonref = [r for r in rows if not r["expect_refusal"]]
    ref = [r for r in rows if r["expect_refusal"]]
    tot_nums = sum(r["nums_total"] for r in nonref) or 1
    out_nums = sum(r["nums_outside"] for r in nonref)
    return {
        "group": name,
        "n": n,
        "n_failed": len(failed),
        "n_valid": len(rows),
        "acc_all": round(sum(r["ok"] for r in rows) / len(rows) * 100, 1),
        "acc_answerable": round(sum(r["ok"] for r in nonref) / len(nonref) * 100, 1) if nonref else 0,
        "refusal_acc": round(sum(r["ok"] for r in ref) / len(ref) * 100, 1) if ref else 0,
        "num_outside_rate": round(out_nums / tot_nums * 100, 1),
        "p50_ms": lat[len(lat) // 2],
        "p95_ms": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
        "per_1k_cost": round(sum(r["cost"] for r in rows) / len(rows) * 1000, 4),
        "tokens_per_req": round(sum(r["tok_in"] + r["tok_out"] for r in rows) / len(rows)),
        **({"escalate_rate": round(sum(r.get("escalated", False) for r in rows) / len(rows) * 100, 1)}
           if any("escalated" in r for r in rows) else {}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["A", "B", "C", "D", "E"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1,
                    help="本地组的批大小。1=串行（旧口径），8=批处理（新口径，成本按 GPU 时间分摊）")
    # 同一分组跑多个模型版本时，必须能把结果分开放。
    # 原来文件名只有 detail_{组}{_b批大小}，跑一版新的就把上一版覆盖掉——
    # 26 日 detail_A.json 混进 120 条、以及"拿错基线对比"都是这么来的。
    ap.add_argument("--tag", default="",
                    help="结果文件名后缀，例：--tag topk3 -> detail_C_b8_topk3.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    RESULT.mkdir(parents=True, exist_ok=True)
    global BATCH_TAG
    BATCH_TAG = "" if args.batch <= 1 else f"_b{args.batch}"
    if args.tag:
        BATCH_TAG += "_" + re.sub(r"[^0-9A-Za-z_.-]", "", args.tag)
    retriever = Retriever()
    print(f"评测集 {len(rows)} 条；分组 {args.groups}；批大小 {args.batch}")

    summary = []
    for g in args.groups:
        if g not in GROUPS:
            print("跳过未知分组", g)
            continue
        name, spec = GROUPS[g]
        print(f"\n=== {g} {name} ({spec}) ===")
        t0 = time.time()
        # 6G 显存放不下两份 0.6B 权重，换组前先把上一组的模型从显存里清掉
        try:
            from backends import LocalBackend

            LocalBackend._cache.clear()
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            if spec == "cascade":
                out = run_cascade(g, rows, retriever, batch_size=args.batch)
            else:
                out = run_single(g, spec, rows, retriever, batch_size=args.batch)
        except Exception as e:
            # 崩溃时**保留** partial 文件，重启进程就能接着跑
            print(f"  组 {g} 失败：{e}（已完成 {len(load_partial(g))} 题，可断点续跑）")
            continue
        s = summarize(name, out)
        # 第二道防线：探活能过、但整组仍然大面积异常时，不写 detail。
        # 否则"全组 [ERROR]"会以一份合法 JSON 的形式留在 results/ 里，
        # 下次有人拿它当基线，就会得出"这个改动把准确率打到 3%"的反向结论。
        # 30 日把门槛从 80% 收紧到 5%（且至少 3 条）：203 题口径下 1 题就是 0.58 个点，
        # 14 条异常（6.9%）远没到 80%，却足以把 88.7% 压成 81.5%——**门槛太松等于没有**。
        bad = sum(1 for r in out if str(r.get("answer", "")).startswith("[ERROR]"))
        if bad > max(3, len(out) * 0.05):
            print(f"  !! 组 {g} 有 {bad}/{len(out)} 题是异常占位（{bad / len(out) * 100:.1f}%），"
                  f"超过 5% 门槛，判断本次运行不可引用：不写 detail、保留断点，重跑即可")
            continue
        if bad:
            print(f"  !! 组 {g} 有 {bad} 条重试后仍失败：已从分母剔除（`n_failed`），"
                  f"明细里带 `failed=true`，复核先看这几条的错误文本")
        s["group_key"] = g
        s["batch"] = args.batch
        s["elapsed_s"] = round(time.time() - t0, 1)
        summary.append(s)
        (RESULT / f"detail_{_suffix(g)}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        _partial_path(g).unlink(missing_ok=True)  # 跑完才清断点
        print("  ->", json.dumps(s, ensure_ascii=False))

    if summary:
        sum_name = f"summary_{re.sub(r'[^0-9A-Za-z_.-]', '', args.tag)}.json" if args.tag else "summary.json"
        (RESULT / sum_name).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n" + "=" * 78)
        print(f"{'组':<26}{'可答准确':>9}{'拒答':>7}{'资料外数字':>10}{'P50':>8}{'P95':>8}{'千次成本':>10}")
        for s in summary:
            print(f"{s['group'][:24]:<26}{s['acc_answerable']:>8.1f}%{s['refusal_acc']:>6.1f}%"
                  f"{s['num_outside_rate']:>9.1f}%{s['p50_ms']:>7}ms{s['p95_ms']:>7}ms"
                  f"{s['per_1k_cost']:>9.4f}元")


if __name__ == "__main__":
    main()
