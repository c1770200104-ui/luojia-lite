"""把 README 里那两块「会随评测变化」的段落，改成从结果文件生成。

为什么需要这个脚本：README 是唯一还在**手抄数字**的地方。27 日一天里它错了三轮——
「级联比纯 API 贵 32%」在合并 LoRA 之后反了、「P50 9.4s」实际是 5.4s、
运行点表整张还是合并前的。报告已经把这类数字全部改成算的（M29），README 不能例外。

做法：只重写 `<!--AUTO:xxx-->` 与 `<!--/AUTO:xxx-->` 之间的内容，其余文字原样保留，
所以人还是可以正常编辑 README，只要不删标记。

用法：.venv/Scripts/python.exe report/render_readme.py
"""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "eval" / "results"
README = ROOT / "README.md"


def jload(p, d=None):
    p = Path(p)
    if not p.exists():
        return d
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return d


def agg(name):
    """从明细文件算 (n, 千次成本, 可答准确率, 升级率, P50)。和 eval/run.py 的汇总同口径。"""
    rows = jload(RES / name, []) or []
    # 剔掉基础设施失败（重试后仍是 `[ERROR] …`），和报告 `_drop_failed`、PPT `_clean` 同一套规矩。
    # 不剔的话 README 会和报告差 0.1~1 个点，三处并排读会被当成算错了。
    rows = [r for r in rows
            if not str(r.get("answer", "")).startswith("[ERROR]") and not r.get("failed")]
    if not rows:
        return {}
    n = len(rows)
    ans = [r for r in rows if not r.get("expect_refusal")]
    return {
        "n": n,
        "per_1k": round(sum(r.get("cost", 0) for r in rows) / n * 1000, 4),
        "acc": round(sum(r["ok"] for r in ans) / max(1, len(ans)) * 100, 1),
        "esc": round(sum(1 for r in rows if r.get("escalated")) / n * 100, 1),
        "p50": round(statistics.median([r["latency_ms"] for r in rows])),
    }


def block_boundary():
    """边界 2：本地推理快到什么程度、批处理还值不值。"""
    st = jload(RES / "bench_step.json", {}) or {}
    rows = {r["batch"]: r for r in st.get("rows") or []}
    ba = jload(RES / "bench_arrival.json", {}) or {}
    md = ba.get("median_ms") or {}
    bat = agg("detail_E_b8_n203.json")   # 批量 203 题（离线主表口径）
    ser = agg("detail_E.json")           # 串行 60 题（batch=1）
    cser = agg("detail_C.json")
    cbat = agg("detail_C_b8_n203.json")
    api = agg("detail_A_b8_n203.json")   # 纯 API
    L = ["   本机 6G 显卡原来串行只有 18 token/s——时间不在算力上，而在 Windows WDDM 下",
         "   每个 token 要发约 200 个小内核的启动开销上。所以压它的顺序是「先减内核、再摊墙」，"]
    if rows.get(1) and rows.get(16):
        L.append(f"   不是先上批处理：同一张卡 matmul 有 18.3 TFLOPS，batch 1→16 单步几乎不变"
                 f"（{rows[1]['step_ms']}ms→{rows[16]['step_ms']}ms），算力一直没吃满。")
    L.append("   **两轮减法**：把 LoRA 合进基座（快 1.8×）+ 单条解码套 CUDA graph（单步 55→9ms）。")
    if md.get("1"):
        L.append(f"   结果：**单人独问 {md['1'] / 1000:.1f}s**"
                 f"（8 人同时 {md.get('8', 0) / 1000:.1f}s），比最早的 6.9s 好了 5 倍。")
    if cser and cbat and ser and bat and api:
        L.append("")
        L.append(f"   **批处理不再是省钱的前提**：纯本地千次成本 ¥{cser['per_1k']}（串行）→ "
                 f"¥{cbat['per_1k']}（批 8 路），只省 {100 - cbat['per_1k'] / cser['per_1k'] * 100:.0f}%，"
                 f"代价是每人多等 {cbat['p50'] / max(1, cser['p50']):.1f} 倍；")
        L.append(f"   级联上甚至**反了**：串行 ¥{ser['per_1k']} vs 批量 ¥{bat['per_1k']}"
                 f"（批量贵 {abs(bat['per_1k'] / ser['per_1k'] - 1) * 100:.0f}%），"
                 f"因为同一阈值在批量下多升了一倍的题。")
        L.append(f"   所以线上只在 ≥5 人同时到达时才凑批，1~4 人逐条跑（`src/server.py`）。")
        L.append("   （上面这两个级联成本是**闸门关**的口径；开闸门后批量比串行贵 95%，"
                 "但大头是新加的质检、不是批大小，见报告 6.1b。）")
        L.append(f"   级联串行 ¥{ser['per_1k']} vs 纯 API ¥{api['per_1k']}——"
                 f"**便宜 {100 - ser['per_1k'] / api['per_1k'] * 100:.0f}%**，这条现在不需要批处理背书了。")
    return "\n".join(L)


def block_points():
    """运行点：两个旋钮（阈值 × 依据闸门）。

    30 日之后这里必须带上闸门那一维——`CITE_GATE=1` 是默认值，所以"只改阈值"的
    三档表已经不是现役配置了。原来那张表还建议"用准确档 -0.05"，那条建议
    在闸门上线后变成了坑：同样是 86.7%，开闸门要 ¥0.6432，关闸门压到 -0.05 要 ¥0.9306、
    升级率 50.7%，而且**会撞 MaaS 限流**（跑不完）。
    """
    on15 = agg("detail_E_b8_n203g5off.json")      # 现役：闸门开 + -0.15 + 门 5 关（2 日）
    # -0.25 也按门 5 关重跑了：不补这一跑，这一行会标着「省钱」却比默认更贵（旧读数是门 5 开着的）。
    on25 = agg("detail_E_b8_n203g5t25.json")      # 闸门开 + -0.25 + 门 5 关
    off15 = agg("detail_E_b8_n203.json")          # 对照：闸门关 + -0.15
    # 注意要读 `nogate_t05` 那次（重跑过）：`v4t05` 是重跑前那份，
    # 里面混着 14 条解码异常，把 87.7% 压成 86.7%（自查报告 M45）。
    off05 = agg("detail_E_b8_n203nogate_t05.json")  # 对照：闸门关 + -0.05
    api = agg("detail_A_b8_n203.json")
    out = ["| 配置 | 阈值 | 依据闸门 | 升级率 | 可答准确率 | 千次成本 | 一年花费（1000 次/天） |",
           "|---|---|---|---|---|---|---|"]
    for name, th, gate, s in (
        ("对照（同价）", "-0.25", "开", on25),
        ("**默认（现役）**", "-0.15", "开", on15),
        ("对照", "-0.15", "关", off15),
        ("对照", "-0.05", "关", off05),
    ):
        if not s:
            continue
        out.append(f"| {name} | {th} | {gate} | {s['esc']}% | {s['acc']}% | ¥{s['per_1k']} | "
                   f"¥{round(s['per_1k'] * 365)} |")
    out.append("")
    out.append("（全部是 **batch=8 口径**、203 题全量实测；线上的 1~4 人逐条跑，钱会更低一点、准确率在同一条线上。）")
    out.append("**前两行是 2 日的新基线（门 5 已关）**：门 5 实测纯亏——触发 10 次全落在该拒答的题上，"
               "关掉后准确率一字不差、成本 −10.4%（报告 6.1f）。后面两行「对照」是 30 日那批（门 5 还开着），"
               "同一档现在会更便宜，但没有重跑。")
    if api:
        out.append(f"纯 API 是 {api['acc']}% / ¥{api['per_1k']}（每天 1000 次约 ¥{round(api['per_1k'] * 365)}/年）。")
    out.append("")
    out.append("```bash")
    out.append('CITE_GATE=0 CONF_THRESHOLD=-0.25 .venv/Scripts/python.exe src/server.py 8848   # 不用改代码')
    out.append("```")
    out.append("")
    if on15 and off05 and api:
        out.append(f"**别再用 -0.05 换分**：它 {off05['acc']}%、但要 ¥{off05['per_1k']}/千次"
                   f"（是现役的 {off05['per_1k'] / on15['per_1k']:.1f} 倍），升级率 {off05['esc']}% "
                   f"会撞 MaaS 限流——**线上跑不完的运行点不算运行点**。"
                   f"要更高的分，闸门已经在做同一件事，而且只花 {on15['per_1k'] / off05['per_1k'] * 100:.0f}% 的钱。")
    if on15 and on25:
        _d25 = abs(on25["per_1k"] / on15["per_1k"] - 1) * 100
        if _d25 < 2:
            # 2 日实测：-0.25 和 -0.15 升级总数都是 56，成本差 0.1%。
            # 不是巧合：阈值放掉的 8 道，被依据闸门原样接走了。旋钮之间会互相接管。
            out.append(f"`-0.25` 和默认**其实是同一个运行点**：{on25['acc']}% / 升级 {on25['esc']}% / "
                       f"¥{on25['per_1k']}，与默认差 {_d25:.1f}%。"
                       "不是巧合——**阈值放掉的那几道，被依据闸门原样接走了**（报告 6.6）。"
                       "所以这个旋钮在当前配置下已经调不动东西，默认值不动。")
        else:
            out.append(f"想要更省可以试 `-0.25`：它和默认同为 {on25['acc']}%，成本只差 "
                       f"{_d25:.0f}%——**这个差距在重跑抖动内，所以默认值不动**。")
    out.append("")
    # 两句「别再试了」的话。写在 README 而不是只写进报告，是因为下一个人动手前只会读这里。
    out.append("**准确率这条线已经走到头**：现役 86.7% 之上，五个廉价改法全试过、全为负"
               "（并列条款检测误伤 86%、提示词要求完整枚举 78.0→75.7%、四个事后信号精确率 20%、"
               "检索权重 +2 道、按句检索净 −27 道，详见报告 6.5b）。"
               "剩下的错是**语义错**：升级确实能修（本地只答一半的题，升级后 recall 8/8 抬到 1.0），"
               "但认不出哪些该升。再往上只有语义判据一条路（大模型当裁判 / 训 verifier）。")
    out.append("")
    out.append("想单变量调提示词不用改代码：`LUOJIA_SYSTEM_EXTRA=@/绝对路径/prompt.txt`"
               "（`@` 表示从文件读 UTF-8，避开 Windows 下 shell 传中文的乱码）。"
               "**默认空串，系统提示与历史逐字一致**，所以既有数字不受影响。")
    out.append("详见报告 6.1d（闸门逐题对账）/ 6.5b（五个负结果）/ 6.6（两个旋钮的二维表）。")
    return "\n".join(out)


def replace(text, key, body):
    a, b = f"<!--AUTO:{key}-->", f"<!--/AUTO:{key}-->"
    if a not in text or b not in text:
        print(f"  ! README 里没有 {key} 的标记，跳过")
        return text
    head, tail = text.split(a, 1)[0], text.split(b, 1)[1]
    return head + a + "\n" + body + "\n" + b + tail


def main():
    t = README.read_text(encoding="utf-8")
    t = replace(t, "边界2", block_boundary())
    t = replace(t, "运行点", block_points())
    README.write_text(t, encoding="utf-8")
    print(f"已刷新 {README.relative_to(ROOT)} 的 2 个自动段落")


if __name__ == "__main__":
    main()
