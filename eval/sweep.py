"""置信度阈值扫描：画出「成本—质量曲线」。

做法（为什么便宜）：只跑一遍一级小模型，记录每条的 avg_logprob 与是否正确；
然后**用算术**模拟不同阈值——阈值 t 下，logprob < t 的样本升级到二级，
成本变成"一级 + 二级"，准确率换成二级那条的判定结果。

这样扫 10 个阈值只要一次推理，而不用真的跑 10 遍。
前提是"升级后由二级作答"，这跟线上门 4 的行为一致，所以模拟是可信的。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backends import build_backend  # noqa: E402
from config import MAX_NEW_TOKENS, SFT_ADAPTER, TIER2_MODEL  # noqa: E402
import ckpt  # noqa: E402
from judge import judge  # noqa: E402
from meter import cost_of  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import SYSTEM, build_context  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "curve.json"  # 由 main 里按批大小覆盖


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--tier1", default="local:sft")
    ap.add_argument("--batch", type=int, default=1, help="批大小；与线上运行口径保持一致")
    # 二级（大模型）的答案直接复用 A 组的 detail，不另外花钱重跑。
    # 必须和 --limit 口径一致：60 题的口径要用 detail_A.json，203 题的要用 _n203 那份，
    # 否则按问题文本去 detail 里找不到，`ok_big` 会**静默变成 False**——整条曲线被压低。
    ap.add_argument("--big", default="detail_A.json")
    # 断点与输出文件名都要带 tag。27 日踩过：60 题和 203 题共用一份断点，
    # 前 60 条会被当成"已完成"直接复用（那是旧模型、旧解码器算的），后 143 条才是新的。
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rows = [json.loads(l) for l in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.limit]
    big = json.loads((HERE / "results" / args.big).read_text(encoding="utf-8"))
    big_by_q = {r["q"]: r for r in big}
    # 复用别人跑出来的 detail 有个前提：两边问的是同一批题。缺一条就说明口径对不上，
    # 不能让 `ok_big` 静默变成 False（那会让"全大模型"端点的准确率凭空掉一截）。
    missing = [r["q"] for r in rows if r["q"] not in big_by_q]
    if missing:
        raise SystemExit(
            f"{args.big} 里缺 {len(missing)} 条题（第一条：{missing[0][:40]}）"
            f"——--limit={args.limit} 与 --big 的口径不一致"
        )

    r = Retriever()
    be = build_backend(args.tier1)
    sfx = (f"_b{args.batch}" if args.batch > 1 else "") + args.tag
    ck = HERE / "results" / f"sweep_pts{sfx}.jsonl"
    done = ckpt.load(ck)
    if done:
        print(f"  断点续跑：已有 {len(done)} 题")
        # 断点里存的是 1-based 序号。--limit 变小会让序号超出题数，
        # 直接静默丢弃这些条目说不清"少了什么"，所以显式喊出来。
        over = [k for k in done if k > len(rows)]
        if over:
            raise SystemExit(f"{ck.name} 里有 {len(over)} 条超出 --limit={len(rows)}，"
                             f"换个 --tag 或删掉断点重跑")
    pts = []
    todo = [i for i in range(1, len(rows) + 1) if i not in done]
    for start in range(0, len(todo), max(1, args.batch)):
        idxs = todo[start:start + max(1, args.batch)]
        ctxs, msgs_list = [], []
        for i in idxs:
            row = rows[i - 1]
            chunks = r.search(row["q"], top_k=3)
            ctx = build_context(chunks) if chunks else "（校内资料中没有检索到相关内容）"
            ctxs.append(ctx)
            msgs_list.append([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{row['q']}"}])
        if args.batch > 1 and hasattr(be, "batch_chat"):
            reps = be.batch_chat(msgs_list, max_tokens=MAX_NEW_TOKENS)
        else:
            reps = [be.chat(mm, max_tokens=MAX_NEW_TOKENS) for mm in msgs_list]
        for i, ctx, rep in zip(idxs, ctxs, reps):
            row = rows[i - 1]
            m = judge(row, rep.text, ctx)
            small_cost = cost_of(rep.backend, rep.model, rep.tok_in, rep.tok_out,
                                 rep.latency_ms, rep.cost_ms)
            b = big_by_q.get(row["q"])
            rec = {
                "q": row["q"], "logp": rep.avg_logprob, "ok_small": m["ok"],
                "cost_small": small_cost, "lat_ms_small": rep.latency_ms,
                "ok_big": (b or {}).get("ok", False),
                "cost_big": (b or {}).get("cost", 0.0),
                "lat_ms_big": (b or {}).get("latency_ms", 0),
            }
            ckpt.append(ck, i, rec)
            print(f"  {i}/{len(rows)} logp={rep.avg_logprob} {'OK' if m['ok'] else 'NG'}", flush=True)
    pts = [done[i] if i in done else None for i in range(1, len(rows) + 1)]
    pts = [x for x in pts if x]
    pts_by_q = {x["q"]: x for x in ckpt.load(ck).values()}
    global OUT
    OUT = HERE / "results" / f"curve{sfx}.json"
    pts = [pts_by_q[row["q"]] for row in rows if row["q"] in pts_by_q]

    curve = []
    for t in [-1.20, -1.00, -0.80, -0.65, -0.55, -0.45, -0.35, -0.25, -0.15, -0.05, 0.0]:
        cost = acc = lat = 0
        esc = 0
        for p in pts:
            if p["logp"] is not None and p["logp"] < t:
                esc += 1
                cost += p["cost_small"] + p["cost_big"]
                acc += bool(p["ok_big"])
                lat += p["lat_ms_small"] + p["lat_ms_big"]
            else:
                cost += p["cost_small"]
                acc += bool(p["ok_small"])
                lat += p["lat_ms_small"]
        curve.append({
            "threshold": t,
            "escalate_pct": round(esc / len(pts) * 100, 1),
            "accuracy": round(acc / len(pts) * 100, 1),
            "per_1k_cost": round(cost / len(pts) * 1000, 4),
            "avg_latency_ms": round(lat / len(pts)),
        })

    # 端点：全小模型 / 全大模型
    base_small = {
        "threshold": None,
        "escalate_pct": 0.0,
        "accuracy": round(sum(p["ok_small"] for p in pts) / len(pts) * 100, 1),
        "per_1k_cost": round(sum(p["cost_small"] for p in pts) / len(pts) * 1000, 4),
        "avg_latency_ms": round(sum(p["lat_ms_small"] for p in pts) / len(pts)),
    }
    base_big = {
        "threshold": None,
        "escalate_pct": 100.0,
        "accuracy": round(sum(p["ok_big"] for p in pts) / len(pts) * 100, 1),
        "per_1k_cost": round(sum(p["cost_big"] for p in pts) / len(pts) * 1000, 4),
        "avg_latency_ms": round(sum(p["lat_ms_big"] for p in pts) / len(pts)),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    # 权重名必须写进结果文件。27 日换到 v4 之后，报告里那句"这张表是 v3 权重"还留在原处，
    # 而代码早就改读 v4 的曲线了——靠"记得改文案"维持一致性，迟早会忘（M25 同一类错误）。
    # 写进来之后，报告从数据里读，不再靠人记。
    OUT.write_text(json.dumps({"n": len(pts), "curve": curve, "all_small": base_small,
                               "all_big": base_big,
                               "adapter": SFT_ADAPTER.name, "batch": args.batch,
                               "tier1": args.tier1, "max_tokens": 160,
                               "big_src": args.big,
                               "points": pts},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  权重 {SFT_ADAPTER.name} / batch={args.batch} / 二级答案取自 {args.big}")

    print(f"\n{'阈值':>6}{'升级率':>8}{'准确率':>8}{'每千次成本':>12}{'平均延迟':>10}")
    print(f"{'全小':>6}{0:>7.1f}%{base_small['accuracy']:>7.1f}%{base_small['per_1k_cost']:>11.4f}元{base_small['avg_latency_ms']:>9}ms")
    for c in curve:
        print(f"{c['threshold']:>6.2f}{c['escalate_pct']:>7.1f}%{c['accuracy']:>7.1f}%"
              f"{c['per_1k_cost']:>11.4f}元{c['avg_latency_ms']:>9}ms")
    print(f"{'全大':>6}{100.0:>7.1f}%{base_big['accuracy']:>7.1f}%{base_big['per_1k_cost']:>11.4f}元{base_big['avg_latency_ms']:>9}ms")
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    main()
