"""把"改了哪一处 → 指标动了多少"排成阶梯表，再把"这点差距算不算数"排成波动表。

为什么不用 summary.json：summary 只有一版的结果，而这里要做的是**单变量归因**——
每一步只改一个变量，看是哪一步带来了提升。同时改三处再比总分，涨了也不知道记在谁头上
（27 日就干过一次：数据、学习率、检索深度一起动了）。

三张表：
  · 60 题口径：早期归因用的，样本小、偏容易，只作历史对照
  · 203 题口径：现在的主口径
  · 种子波动：同一份数据同一套超参，只换 --seed。它决定前两张表里哪些 Δ 值得当真

用法：python eval/ladder.py
"""

import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parent.parent / "train" / "out"

# (标签, detail 文件名, 适配器目录)
L60 = [
    ("v2 基线", "detail_C_b8_v2.json", "sft"),
    ("+ top_k=3", "detail_C_b8_k3lr6.json", "abl_k3_lr6"),
    ("+ lr 1e-4", "detail_C_b8_k3lr1e4.json", "abl_k3_lr1e4"),
    ("+ 换 186 数据", "detail_C_b8_topk3.json", "sft_topk3"),
    ("对照：原配置重训", "detail_C_b8_k2lr6.json", "abl_k2_lr6"),
]

L203 = [
    ("v2 基线（26 日）", "detail_C_b8_n203v2.json", "sft"),
    ("对照：原配置重训", "detail_C_b8_n203k2.json", "abl_k2_lr6"),
    ("+ top_k=3", "detail_C_b8_n203k3.json", "abl_k3_lr6"),
    ("+ lr 1e-4（= v3）", "detail_C_b8_n203.json", "abl_k3_lr1e4"),
    ("+ 换 186 数据", "detail_C_b8_n203best.json", "sft_topk3"),
    ("  ── 以下为 27 日下午 ──", None, None),
    ("v3 @ 5 epoch", "detail_C_b8_n203ep5.json", "abl_ep5"),
    ("v3 @ 6 epoch", "detail_C_b8_n203ep6.json", "abl_ep6"),
    ("v3 + 上下文含答案 *", "detail_C_b8_n203fg.json", "abl_fg"),
    ("  ── 以下为 27 日傍晚 ──", None, None),
    ("v4 · 561 条数据（3.2×）", "detail_C_b8_n203v4.json", "sft_v4"),
]

# 每组：标签 -> [(种子, detail, 适配器), ...]
# 只有两组的区间**不重叠**时，"采纳"才有依据；重叠就等于没做。
# v2 那组是 27 日傍晚补的：量出噪声底之后，回头查"v3 的 +6 题算不算数"。
NOISE = [
    ("v2（k=2, lr 6e-5）", [
        ("s42", "detail_C_b8_n203k2.json", "abl_k2_lr6"),
        ("s44", "detail_C_b8_n203k2s44.json", "abl_k2s44"),
    ]),
    ("v3（k=3, lr 1e-4）", [
        ("s42", "detail_C_b8_n203.json", "abl_k3_lr1e4"),
        ("s44", "detail_C_b8_n203v3s44.json", "abl_v3s44"),
    ]),
    ("v3 + 上下文含答案", [
        ("s42", "detail_C_b8_n203fg.json", "abl_fg"),
        ("s43", "detail_C_b8_n203fg43.json", "abl_fg43"),
        ("s44", "detail_C_b8_n203fg44.json", "abl_fg44"),
    ]),
    ("v4（561 条数据）", [
        ("s42", "detail_C_b8_n203v4.json", "sft_v4"),
        ("s44", "detail_C_b8_n203v4s44.json", "sft_v4s44"),
    ]),
]


def read_detail(name):
    p = R / name
    if not p.exists():
        return None
    rows = json.loads(p.read_text(encoding="utf-8"))
    ans = [r for r in rows if not r.get("expect_refusal")]
    ref = [r for r in rows if r.get("expect_refusal")]
    ok = sum(r["ok"] for r in ans)
    lat = sorted(r.get("latency_ms", 0) for r in rows)
    return {
        "n": len(rows), "ok": ok, "nans": len(ans),
        "acc": ok / max(1, len(ans)) * 100,
        "ref": f"{sum(r['ok'] for r in ref)}/{len(ref)}",
        "outside": sum(1 for r in ans if r.get("nums_outside", 0) > 0),
        "p50": lat[len(lat) // 2] if lat else 0,
        "chars": sum(len(r.get("answer", "")) for r in rows) / max(1, len(rows)),
        "cost": sum(r.get("cost", 0) for r in rows) / max(1, len(rows)) * 1000,
    }


def read_meta(adapter):
    p = OUT / adapter / "train_meta.json"
    if not p.exists():
        # 不要静默返回 {}：27 日因为"查不到就当空"连栽三次
        # （评测写 60 行 NG、read_meta 打出一排 ?、shell 拼错文件名）。缺文件就让它响。
        raise SystemExit(f"缺少 {p}——适配器目录名写错，或训练没跑完")
    return json.loads(p.read_text(encoding="utf-8"))


def table(title, rows):
    print(f"\n### {title}")
    print(f"{'版本':<22}{'lr':>7}{'k':>3}{'样本':>5}{'可答%':>8}{'对/可答':>9}"
          f"{'拒答':>7}{'资料外':>7}{'P50':>8}{'千次¥':>8}")
    prev = None
    ref_ok = None   # 基准行的答对数（v3）
    after = False   # 是否已过"以下为下午"的分隔线
    for label, fname, adapter in rows:
        if fname is None:
            # 分隔线之后一律和 v3 比：那一段是并行试的三个方向，
            # 拿前一行当基准会得出"6 epoch +7 题"这种被 5 epoch 低点撑出来的假增量。
            after = True
            print(label)
            continue
        d = read_detail(fname)
        if d is None:
            print(f"{label:<22}（无 {fname}，未跑）")
            continue
        m = read_meta(adapter)
        base = ref_ok if (after and ref_ok is not None) else (prev["ok"] if prev else None)
        delta = "" if base is None else f"  ({d['ok'] - base:+d} 题)"
        pair = f"{d['ok']}/{d['nans']}"
        print(f"{label:<22}{m.get('lr', 0):>7.0e}{m.get('top_k', '?'):>3}{m.get('samples', '?'):>5}"
              f"{d['acc']:>7.1f}%{pair:>9}"
              f"{d['ref']:>7}{d['outside']:>7}{d['p50']:>7}ms{d['cost']:>8.4f}{delta}")
        if "= v3" in label:
            ref_ok = d["ok"]
        prev = d


def noise_table():
    print("\n### 种子波动（同数据同超参，只换 --seed）")
    print(f"{'配置':<20}{'种子':>5}{'可答%':>8}{'对/可答':>9}{'拒答':>7}{'资料外':>7}")
    spans = []
    for label, arms in NOISE:
        oks, accs = [], []
        for seed, fname, adapter in arms:
            p = OUT / adapter / "train_meta.json"
            m = json.loads(p.read_text(encoding="utf-8"))
            if "seed" not in m:
                raise SystemExit(f"{adapter} 的 meta 没有 seed 字段——跑 tmp/backfill_seed.py")
            d = read_detail(fname)
            if d is None:
                print(f"{label:<20}{seed:>5}（无 {fname}，未跑）")
                continue
            pair = f"{d['ok']}/{d['nans']}"
            print(f"{label:<20}{seed:>5}{d['acc']:>7.1f}%{pair:>9}"
                  f"{d['ref']:>7}{d['outside']:>7}")
            oks.append(d["ok"])
            accs.append(d["acc"])
        if accs:
            spans.append((label, accs, oks))

    print()
    for label, accs, oks in spans:
        n = len(accs)
        print(f"{label:<20} 均值 {sum(accs) / n:>5.1f}%  "
              f"范围 {min(accs):.1f}~{max(accs):.1f}%  次数 {n}  "
              f"极差 {max(oks) - min(oks)} 题")

    # 两两比一遍，不写死"只比两组"——组数会随实验增加，判定逻辑不该跟着改。
    print()
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            la, aa, _ = spans[i]
            lb, ab, _ = spans[j]
            ma, mb = sum(aa) / len(aa), sum(ab) / len(ab)
            overlap = min(ab) <= max(aa) and min(aa) <= max(ab)
            verdict = "重叠，不构成结论" if overlap else "不重叠，可以采纳"
            print(f"  {la} vs {lb}：均值 {ma:.1f}% -> {mb:.1f}%（{mb - ma:+.1f} 点），"
                  f"区间 {min(aa):.1f}~{max(aa):.1f} / {min(ab):.1f}~{max(ab):.1f}，{verdict}")

    # 噪声底 = 同一配置内部的极差。取所有组里最大的那个，作为全局阈值。
    worst = max((max(o) - min(o), max(a) - min(a)) for _, a, o in spans)
    print(f"  -> 噪声底 {worst[0]} 题（{worst[1]:.1f} 点）：任何小于它的 Δ 都当 0 看。")


def main():
    table("60 题口径（历史，归因用）", L60)
    table("203 题口径（现主口径）", L203)
    noise_table()
    print("\n注：")
    print("  · 60 题那张卷子偏容易——同一模型 60 题 82.1%、203 题 71.7%，两表不可对读。")
    print("  · epoch 不是干净的旋钮：total=steps×epochs 会同时改变余弦调度的长度，")
    print("    所以 5 epoch 比 4/6 都差，是非单调的，不代表「5 是个坏数字」。")
    print("  · 阶梯表的 Δ 一律先过第三张表的噪声底，再看正负。")
    print("  · 带 * 的行只有单一种子，其 Δ 已由第三张表判定为不显著。")


if __name__ == "__main__":
    main()
