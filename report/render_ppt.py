"""生成 10 页 PPT 大纲 + 3 分钟视频脚本。

同样从实测结果生成，避免手抄数字。
用法：python report/render_ppt.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "eval" / "results"
TRAIN = ROOT / "train" / "out"
OUT = Path(__file__).resolve().parent / "ppt_outline.md"

NAMES = {"A": "纯大模型", "B": "本地基座 0.6B", "C": "+LoRA SFT", "D": "+SFT+DPO", "E": "完整级联"}


def jload(p, d=None):
    p = Path(p)
    if not p.exists():
        return d
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return d


def _clean(rows, tag=""):
    """剔掉基础设施失败（重试后仍是 `[ERROR]`），和报告 `_drop_failed` 同一套规矩。

    不能只在一个脚本里剔：PPT 和报告各读一次明细，两边口径不一致就又会'打架'。
    """
    bad = [r for r in rows if str(r.get("answer", "")).startswith("[ERROR]") or r.get("failed")]
    if bad:
        print(f"  ! {tag}: 剔除 {len(bad)} 条基础设施失败")
        ids = {id(r) for r in bad}
        return [r for r in rows if id(r) not in ids]
    return rows


def pstats(rows):
    """复用报告的 stats，保证 PPT 和报告的百分比是同一套算法。

    自己再写一遍「可答准确率」的分母，迟早会和报告差 0.1 个点，
    评审并排看两页会当成算错了。
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import render_report as R

    return R.stats(rows)


def common_stats():
    """直接从 render_report 的装载器取数，保证 PPT 和报告永远同一套数字。

    手抄两遍迟早不一致——这份 PPT 之前就还留着「拒答 60%→100%」这种早被推翻的说法。
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import render_report as R

    raw, nc = R._align(R._load(""))
    # 27 日：和报告主表同步，换成 203 题口径（A/B/C/E）。
    # 60 题那张卷子偏容易——同一模型 60 题 82.1%、203 题 71.7%，两页数字对不上会被问死。
    # 30 日：E 组跟报告 6.1 一样读**开闸门**那次（`CITE_GATE=1` 是线上默认），
    # 否则 PPT 说 79.2%、报告说 86.7%，同一个项目两套数字。
    # 2 日：E 组再跟一次——门 5 实测纯亏已关（6.1f），主表和这里都换到 `_b8_n203g5off`。
    _tags = {"A": "_b8_n203", "B": "_b8_n203", "C": "_b8_n203", "E": "_b8_n203g5off"}
    rawb = {g: R._drop_failed(R.jload(RES / f"detail_{g}{t}.json", []), f"{g}{t}")
            for g, t in _tags.items()}
    rawb = {g: v for g, v in rawb.items() if v}
    if not rawb:
        rawb = R._load("_b8", "ABCDE")
    merged = dict(rawb)
    if "A" not in merged and "A" in raw:
        merged["A"] = raw["A"]
    merged, nc2 = R._align(merged)
    out = {}
    for g, rows in merged.items():
        s = R.stats(rows)
        if s:
            out[g] = s
    # 串行口径单独留一份，给「不批处理会怎样」那页用
    out["_serial"] = {g: R.stats(rows) for g, rows in raw.items() if R.stats(rows)}
    return out, nc2 or nc


def main():
    st, n = common_stats()
    # 曲线必须和当前部署权重同源。27 日晚这里的路径还指着 v3 的曲线，
    # 而报告已经换了 v4——同一份错误在报告里刚修过（自查报告 M29），PPT 里也有。
    curve = (jload(RES / "curve_b8n203v4.json", {})
             or jload(RES / "curve_b8n203.json", {})
             or jload(RES / "curve_b8.json", {}) or {})  # 批量口径（线上）
    _w = {"sft": "v2", "sft_v3": "v3", "sft_v4": "v4"}.get(curve.get("adapter"), curve.get("adapter") or "?")
    # 训练元数据必须跟曲线同源：上一版这里写死读 sft_v3（175 条 / 5.6 分钟），
    # 而第 4 页正文写「561 条」、线上跑的是 sft_v4（561 条 / 16.5 分钟）——
    # **同一张表里两行互相打脸**，和自查 M29 是同一个毛病。改成一件事决定另一件事。
    _ck = curve.get("adapter") or "sft_v4"
    sft_meta = jload(TRAIN / _ck / "train_meta.json", {}) or jload(TRAIN / "sft_v4" / "train_meta.json", {}) or {}
    A, B, C, D, E = (st.get(g, {}) for g in "ABCDE")
    # 拒答 30 条的单独成绩（主表里只有 4 条，不可靠）
    REF = {}
    for _g in "ABCDE":
        _rr = jload(RES / f"refusal_{_g}.json", [])
        if _rr:
            REF[_g] = f"{sum(x['ok'] for x in _rr)}/{len(_rr)}"

    # 第 4 页那两个数（561 / 488+73）原来写死在正文里。改成从数据文件数出来：
    # 换一版数据、训一个新 ckpt，这行会自动跟着变，而不是等人想起来手改。
    _data_f = TRAIN.parent / (sft_meta.get("data") or "sft_v4.jsonl")
    _n_all = _n_ref = 0
    if _data_f.exists():
        for _ln in _data_f.read_text(encoding="utf-8").splitlines():
            if not _ln.strip():
                continue
            _n_all += 1
            if "资料中没有涉及" in (_ln.split('"a": "', 1)[-1][:40] if '"a": "' in _ln else ""):
                _n_ref += 1
    if not _n_all:
        _n_all, _n_ref = sft_meta.get("samples", 561), 73

    L = []
    a = L.append
    a("# 珞珈速答 · 10 页 PPT 大纲 + 3 分钟视频脚本")
    a("")
    a(f"> 数字来自 `eval/results/`，各组取共有的 {n} 条。改代码后重跑评测，再执行本脚本即可刷新。")
    a("")
    a("---")
    a("")
    a("## 第 1 页 · 封面")
    a("")
    a("- 主标题：**珞珈速答** —— 一个会算账的校园问答助手")
    a("- 副标题：后训练一个 0.6B 小模型 + 级联路由，把每次问答的成本写在用户眼前")
    a("- 角标：姓名 / 学院 / 学号 / 日期 / 项目仓库地址")
    a("- 讲稿一句：*“校园里被问十万遍的问题，不该每次都动用最贵的模型。”*")
    a("")
    a("## 第 2 页 · 场景与痛点")
    a("")
    a("| 痛点 | 具体表现 |")
    a("|---|---|")
    a("| 重复 | 选课、退课、重修、缓考的规定年年一样，却被反复问 |")
    a("| 昂贵 | 每次问答都调大模型，500 token 上下，一天两千次就是一笔钱 |")
    a("| 不可控 | 大模型会补充“常识”，在规章场景里这就是幻觉 |")
    a("")
    a("**一句话立论**：不是所有问题都值得用最贵的模型回答，也**不能靠猜**决定用哪个。")
    a("")
    a("## 第 3 页 · 架构：五道门")
    a("")
    a("```")
    a("问题 ──▶ ① 语义缓存 ──命中──▶ 直接返回（成本 0）")
    a("          │未命中")
    a("          ▼")
    a("        ② 检索 + 域外判断 ──域外──▶ 二级大模型（并明确拒答）")
    a("          │域内")
    a("          ▼")
    a("        ③ 一级：Qwen3-0.6B + LoRA 作答")
    a("          ▼")
    a("        ④ 置信度闸门 avg_logprob < 阈值 ──是──▶ ⑤ 二级 deepseek-flash 兜底")
    a("          │否")
    a("          ▼")
    a("        直接返回（回答下方标注 模型/耗时/成本/是否升级）")
    a("```")
    a("")
    a("**演示重点**：每条回答下面那行灰色小字——评委 3 秒就能看懂“你在省钱”。")
    a("")
    a("## 第 4 页 · 后训练做了什么")
    a("")
    a("| 项 | 内容 |")
    a("|---|---|")
    a("| 数据来源 | 武汉大学本科生院办事指南 16 篇公开规章，184 个检索块 |")
    a("| 切分 | 留出 `毕业论文设计`、`学科竞赛` 共 97 块**只做评测**，不进训练 |")
    a(f"| SFT 数据 | {_n_all} 条（{_n_all - _n_ref} 条问答 + {_n_ref} 条拒答），答案固定三段式：结论 / 依据 / 出处；"
      "生成时加了「答案里的数字必须能在原文找到」的闸门，丢掉了 44 条编数字的样本 |")
    a("| 训练 | Qwen3-0.6B，LoRA r16 α32，4 epoch，**"
      f"{sft_meta.get('train_minutes', '-')} 分钟**，峰值显存 **{sft_meta.get('mem_gb', 4.6)}G** |")
    a("| 正常问答样本 | 训练 prompt 与推理 prompt 一致：都带检索到的三段资料 |")
    a("| **拒答样本（有问题）** | **当时配的是空资料**，而线上永远有非空资料 → SFT 学成「看到空资料才拒答」，拒答准确率反而从 80% 掉到 56.7%（见第 7 页） |")
    a("")
    a("**要强调的一句话**：*“数据不是让大模型自由发挥，而是给它规章原文，让它改写——答案里的每个数字都能在原文里找到。”*")
    a("")
    a("**但也要主动承认**：*“拒答那部分数据我们做错了，训练和推理的分布不一致。")
    a("这一条是答辩时最容易被追问的，不如自己先讲。”*")
    a("")
    a("## 第 5 页 · 推理优化：七个开关（全部已上线）")
    a("")
    a("| 手段 | 做法 | 效果 |")
    a("|---|---|---|")
    a("| 语义缓存 | 0.95 阈值 + 实体校验 + TTL + 原子写 | 近似重复问题成本归零 |")
    a("| 域外前置判断 | 余弦 × 覆盖率，双阈值 0.10 / 0.24（中间留灰区） | 只挡真无关问题，不误杀可答题 |")
    a("| 置信度路由 | avg_logprob 低于阈值才升级 | 只把真难题送大模型 |")
    # 这一行原来把成本写死成 ¥0.6432（30 日门 5 还开着那次）。2 日关掉门 5 之后
    # 同一个 86.7% 只要 ¥0.5766——**写死的数字又一次过期**，所以改成现算。
    _gt6 = pstats(_clean(jload(RES / "detail_E_b8_n203g5off.json", []), "ppt E"))
    a("| **依据闸门**（30 日上线） | 答案里那句「依据」不是资料原文就升级；纯字符串比对，零成本零延迟 "
      f"| 可答 **79.2% → {_gt6['acc_answerable']}%**，成本 ¥0.3565 → ¥{_gt6['per_1k']}；"
      "同样一分升级预算比「降阈值」划算 1.7 倍 |")
    a("| 关闭思考模式 | `chat_template_kwargs.enable_thinking=false` | reasoning token 45–65 → 0 |")
    # 这行原来写「8 题 53~68s → 8.0s」「单请求成本 ÷8」——两处都过期了：
    # 合并 LoRA（1.8×）+ CUDA graph（2.8×）之后，串行自己就已经很快，
    # 批量的边际收益只剩 28%，代价是每个人多等 5.7 倍。数字全部现算。
    _st9 = jload(RES / "bench_step.json", {}) or {}
    _r1 = next((r for r in (_st9.get("rows") or []) if r.get("batch") == 1), {})
    _ba9 = jload(RES / "bench_arrival.json", {}) or {}
    _k1a = (_ba9.get("median_ms") or {}).get("1") or 0
    _c_ser = ((st.get("_serial") or {}).get("C") or {}).get("per_1k") or 0
    _c_bat = (st.get("C") or {}).get("per_1k") or 0
    if _r1 and _k1a and _c_ser and _c_bat:
        a(f"| 单条解码走 CUDA graph（已上线） | 一个解码步整段捕获，200 次内核启动 → 1 次 | "
          f"单步 {_r1['step_ms']} → 9ms；**单人独问 {_k1a / 1000:.1f}s** |")
        a(f"| 批处理（只在 ≥5 人时启用） | 左填充 + 逐序列取 logprob，batch=8 | "
          f"纯本地千次成本 ¥{_c_ser} → ¥{_c_bat}（省 {100 - _c_bat / _c_ser * 100:.0f}%），"
          f"但每个人要多等 5 倍 |")
    a("")
    a("**踩坑一句话**：*“网关不认 `enable_thinking` 参数，试了三种写法才找到能生效的那一个。”*")
    a("")
    a("## 第 6 页 · 成本—质量曲线（核心页）")
    a("")
    if curve.get("curve"):
        ab = curve.get("all_small", {})
        bb = curve.get("all_big", {})
        S = ab.get("per_1k_cost") or 0.0
        Bg = bb.get("per_1k_cost") or 0.0
        a("| 阈值 | 升级率 | 准确率 | 千次成本(batch=8) | 平均延迟 |")
        a("|---|---|---|---|---|")
        a(f"| 全用小模型 | 0% | {ab.get('accuracy')}% | ¥{S} | {ab.get('avg_latency_ms')}ms |")
        for c in curve["curve"]:
            mark = " **← 采用**" if abs(c["threshold"] + 0.15) < 1e-6 else ""
            a(f"| {c['threshold']:.2f} | {c['escalate_pct']}% | {c['accuracy']}% | ¥{c['per_1k_cost']} | {c['avg_latency_ms']}ms{mark} |")
        a(f"| 全用大模型 | 100% | {bb.get('accuracy')}% | ¥{Bg} | {bb.get('avg_latency_ms')}ms |")
        a("")
        a("**三句话，缺一不可**：")
        a("")
        pick = next((c for c in curve["curve"] if abs(c["threshold"] + 0.15) < 1e-6), None)
        pick55 = next((c for c in curve["curve"] if abs(c["threshold"] + 0.55) < 1e-6), None)
        if pick55:
            a(f"1. **旧阈值 -0.55 在新口径下彻底失效**：升级率 {pick55['escalate_pct']}%，"
              f"准确率 {pick55['accuracy']}%——等于什么都没做。"
              "阈值是按批大小标的，换口径必须重扫。")
        if pick:
            # 两套口径必须分开说：曲线给的是模拟值（分母 203、不含依据闸门），E 组是真跑。
            # 30 日修正：原来拿曲线的 82.8% 直接和 E 组的 86.7% 比，把「加了闸门」的功劳
            # 记在了「调阈值」上。现在先和**关闸门**的实测对账，再单独说闸门贡献多少。
            _cost_e, _acc_e = E.get("per_1k"), E.get("acc_answerable")
            _acc_a = A.get("acc_answerable")
            _ng = _clean(jload(RES / "detail_E_b8_n203.json", []), "E nogate")
            _ng_all = round(sum(1 for r in _ng if r["ok"]) / len(_ng) * 100, 1) if _ng else None
            _ng_cost = round(sum(r.get("cost", 0) for r in _ng) / len(_ng) * 1000, 4) if _ng else None
            if _ng_all and _ng_cost:
                a(f"2. **-0.15 是我们的选择**：曲线模拟 ¥{pick['per_1k_cost']}/千次、"
                  f"{pick['accuracy']}%（全题口径）；**同阈值真跑（关闸门）是 ¥{_ng_cost}、"
                  f"{_ng_all}%**——准确率对得上，成本差 "
                  f"{abs(_ng_cost / pick['per_1k_cost'] - 1) * 100:.0f}%（模拟只建模了五道门里的第四道）。")
                if _cost_e and _acc_a and Bg:
                    a(f"   30 日又加了一道**依据闸门**：同样 -0.15，真跑是 ¥{_cost_e}、可答 {_acc_e}%"
                      f"——纯 API 的 {_cost_e / Bg * 100:.0f}% 的钱、{_acc_e / _acc_a * 100:.0f}% 的可答准确率。"
                      "**这不是调阈值调出来的，是一条免费的质检换来的**（报告 6.1d）。")
            elif _cost_e and _acc_a and Bg:
                a(f"2. **-0.15 是我们的选择**：曲线模拟 ¥{pick['per_1k_cost']}/千次、"
                  f"{pick['accuracy']}%；真跑是 E 组 ¥{_cost_e}、可答 {_acc_e}%——"
                  f"**纯 API 的 {_cost_e / Bg * 100:.0f}% 的钱，{_acc_e / _acc_a * 100:.0f}% 的可答准确率**。")
        _b1q = ((jload(RES / "bench_arrival.json", {}) or {}).get("median_ms", {}) or {}).get("1") or 0
        a("3. **但延迟要靠另一条路解决**：这条曲线是 batch=8 的口径，P50 "
          f"{ab.get('avg_latency_ms')}ms vs 纯 API {bb.get('avg_latency_ms')}ms——"
          "批处理省的是钱，不是时间。"
          + (f"真正把等待压下来的是单条解码的 CUDA graph：**单人独问现在 {_b1q / 1000:.1f}s**。" if _b1q else ""))
        a("")
        # 同一份权重、只动一个旋钮的实测档位——这是"成本可调"最硬的证据，一句话带过。
        # 30 日改成读**当前代码**跑出来的三个点（旧的那批是动态 LoRA/无图解码时代的，
        # 同一个" -0.05"在新代码上是 87.7% 而不是 86.7%）。
        _ng05d = _clean(jload(RES / "detail_E_b8_n203nogate_t05.json", []), "E ng05")
        _ng25d = _clean(jload(RES / "detail_E_b8_n203nogate_t25.json", []), "E ng25")
        _ng15d = _clean(jload(RES / "detail_E_b8_n203.json", []), "E ng15")

        def _q(rows):
            if not rows:
                return None
            ans = [r for r in rows if not r.get("expect_refusal")]
            return {
                "acc": round(sum(r["ok"] for r in ans) / len(ans) * 100, 1),
                "per_1k": round(sum(r.get("cost", 0) for r in rows) / len(rows) * 1000, 4),
                "esc": round(sum(1 for r in rows if r["escalated"]) / len(rows) * 100, 1),
            }

        _s05, _s25, _s15 = _q(_ng05d), _q(_ng25d), _q(_ng15d)
        if _s05 and _s15 and E.get("per_1k"):
            _dp = _s05["acc"] - (E.get("acc_answerable") or 0)
            _dc = (_s05["per_1k"] / E["per_1k"] - 1) * 100
            a(f"**补一句（被问「能不能更准」时答）**：**关掉闸门**、只把阈值从 -0.15 放到 -0.05，"
              f"真跑是 **{_s05['acc']}% / ¥{_s05['per_1k']}/千次**（升级率 {_s05['esc']}%）——"
              f"和「开闸门、阈值不动」的 {E.get('acc_answerable')}% 比，"
              f"**只多 {_dp:+.1f} 个点，却贵 {_dc:.0f}%**。"
              "**所以准不准主要不靠阈值，靠那道质检。**（报告 6.6 有六个实测点。）")
            if _s25:
                a(f"**还有更省的一档**：关掉闸门、阈值收紧到 -0.25，{_s25['acc']}% / "
                  f"¥{_s25['per_1k']}/千次——比默认档（开闸门）少 "
                  f"{(E.get('acc_answerable') or 0) - _s25['acc']:.1f} 个点，钱省 "
                  f"{(1 - _s25['per_1k'] / (E.get('per_1k') or 1)) * 100:.0f}%。")
            a("")
        a("**这张图的说法**：*“横轴成本、纵轴准确率，越往左上越好。"
          "我们把本地推理批到 8 路之后，这条曲线才真正压到 API 左边——"
          "不是模型变小了，是把 GPU 的等待时间摊给了同批的其他请求。”*")
        a("")
        a("> 口径提醒（被问到就答，这句必须主动说）：")
        if (curve.get("n") or 0) >= 200:
            a(f"> 这张曲线是 **{curve.get('n')} 题全集、{_w} 权重、修完 eos/NaN 之后重扫的**，和第 7 页同一批题、同一份权重。")
            a("> 但它的准确率分母是 **203**（含 30 条拒答），第 7 页是 **173**（只算可答）。")
            a(f"> 「全小」{ab.get('accuracy')}% 换成可答口径就是第 7 页 C 组的那个数——**两边自洽**。")
            a(f"> 所以第 7 页比「可答准确率」时，别拿这张表的 {ab.get('accuracy')}% 去打它的 {E.get('acc_answerable')}%。")
        else:
            a("> 这张曲线是 **60 题、修 eos/NaN 两个 bug 之前**扫的；第 7 页那张实测表是 **203 题、修完之后**。")
            a("> 同一模型在 60 题上 82.1%、203 题上 71.7%——**两页的绝对值不是一把尺子，不能对读**。")
            a("> 这张图只用来看**趋势和量级**：阈值往下压，升级率和成本怎么涨。")
            a("> 别在表里找「最优点」——这条曲线是阶梯不是斜坡，见报告 6.3 第二条。")
    else:
        a("（跑 `python eval/sweep.py --limit 203 --batch 8 --tag n203 --big detail_A_b8_n203.json` "
          "生成曲线数据后，这里会自动填表）")
    a("")
    a("## 第 7 页 · 真实数据（batch=8，线上口径）")
    a("")
    a("| 组 | 可答准确率 | 要点召回 | 拒答(30条) | 资料外数字率 | P50 | 每千次成本 | 答案长度 |")
    a("|---|---|---|---|---|---|---|---|")
    for g in "ABCDE":
        s2 = st.get(g)
        if not s2:
            continue
        a(f"| {NAMES[g]} | **{s2['acc_answerable']}%** | {s2['mean_recall']}% | "
          f"{REF.get(g, '-')} | {s2['num_outside_rate']}% | {s2['p50']}ms | ¥{s2['per_1k']} | {s2['chars']} 字 |")
    a("")
    a("**三句结论**：")
    a("")
    _B, _C, _E = st.get("B", {}), st.get("C", {}), st.get("E", {})
    _A = st.get("A", {})
    if _B and _C:
        a(f"1. **后训练把「能答的题」提上去了，但第一版把「该拒的题」打坏了，重训才修好**："
          f"可答准确率 {_B['acc_answerable']}% → {_C['acc_answerable']}%；"
          f"拒答基座 {REF.get('B', '-')}，v1 掉到 56.7%，改用真实检索上下文重训后回到 {REF.get('C', '-')}。"
          "根因是拒答样本配的是空资料，线上永远有非空资料。**这是最重要的一条。**")
    if _E and _A:
        a(f"2. **级联把两头都补回来了**：可答 {_E['acc_answerable']}%、拒答 {REF.get('E', '-')}，"
          f"成本 ¥{_E['per_1k']} vs 纯 API ¥{_A['per_1k']}"
          f"（{_E['per_1k'] / _A['per_1k'] * 100:.0f}% 的钱，"
          f"{_E['acc_answerable'] / _A['acc_answerable'] * 100:.0f}% 的准确率）。")
    if _E:
        # 这两个数原来写死成 76% / 95%，换权重之后就假了。改成从 detail 里算。
        #
        # 分母必须和报告 0 章第 3 条一致：**全部 203 题**（含拒答），
        # 不是只算可答题。只算可答的话是 14 题 / 57%，同一件事会出两个数，
        # 评审对照着读会以为哪边算错了。
        # 30 日：这里原来读 `detail_E_b8_n203.json`（关闸门那次），而第 7 页的表已经换成
        # 开闸门那次——两段数字并排就打架。统一读线上配置那一次。
        _er = _clean(jload(RES / "detail_E_b8_n203v4gate.json", []), "E gate")
        _esc = [r for r in _er if r.get("escalated")]
        _t1 = [r for r in _er if r.get("tier") == "tier1"]
        if _esc and _t1:
            _pe = sum(r["ok"] for r in _esc) / len(_esc) * 100
            _p1 = sum(r["ok"] for r in _t1) / len(_t1) * 100
            a(f"3. **升级不是银弹**：升上去的 {len(_esc)} 题对了 {_pe:.0f}%，"
              f"留下的 {len(_t1)} 题对了 {_p1:.0f}%——"
              "**二级的答对率并不比一级高**，因为它接的全是难题。"
              "大模型也会「多此一拒」，该答的时候说资料没有。")
        else:
            a("3. **升级不是银弹**：闸门专门挑难题送上去，二级的答对率并不比一级高。")
    a("")
    # 第 4 句：1.7B 那一轮。加进 PPT 的理由不是「我们也试了大模型」，
    # 而是**它示范了「单模型涨 8 道、级联只涨 2 道」这件事**——这是判断"该优化哪一段"的分水岭。
    _e17 = _clean(jload(RES / "detail_E_b8_q17e4gate.json", []), "E q17gate")
    if _E and _e17:
        _s17 = pstats(_e17)
        a(f"4. **换更大的基座，被级联吃掉了**：本地 0.6B → 1.7B 单模型 78.0% → 82.7%（+4.7 点），"
          f"但放进级联只从 {_E['acc_answerable']}% 到 {_s17['acc_answerable']}%"
          f"（+{_s17['acc_answerable'] - _E['acc_answerable']:.1f} 点，噪声内），"
          f"P50 反而从 {_E['p50']}ms 涨到 {_s17['p50']}ms。"
          "**级联本来就是替本地兜底的，本地变强的那几道，兜底本来也会救回来。"
          "所以瓶颈不在本地模型，在「哪道该升级」这个判断上。**")
        a("")
    a("## 第 8 页 · 个人贡献边界")
    a("")
    a("| 部分 | 谁做的 |")
    a("|---|---|")
    a("| 场景选择、技术路线、指标设计 | 本人（与 AI 讨论后确定） |")
    a("| 语料抓取、数据合成、训练/评测脚本、前端 | AI 生成代码，本人逐条审阅并修正 |")
    a("| 真实训练与实验 | 本人机器上实跑（RTX 3060 6G），AI 指导 |")
    a("| 踩坑记录与局限分析 | 二者共同，问题由实测暴露 |")
    a("")
    a("**这页别空着**——团委审核最看重“不是拿 AI 一键生成的”。")
    a("")
    a("## 第 9 页 · 迭代记录（九个最有代表性的坑，报告里共十八条）")
    a("")
    a("| # | 失败 | 怎么发现 | 怎么改 |")
    a("|---|---|---|---|")
    a("| 1 | 训练数据泄漏：全部语料既训练又评测 | 意识到“准确率 100% 不正常” | 按文档留出 97 块只做评测 |")
    a("| 2 | 小模型复读 `…_sj_.htm）!1!）` | 抽查失败样本 | repetition_penalty + 按出处行截断 |")
    a("| 3 | 为治复读加 no_repeat_ngram，模型改用「...」省略正文 | 逐条看输出 | 移除该参数，改后处理 |")
    a("| 4 | **CUDA 崩溃后的报错文本被当成答案落盘**，D 组假出 0.0% | 起疑：0% 太整齐，翻原始答案 | 区分致命错误，中止且不写断点 |")
    a("| 5 | **成本字段 `cost_override` 写了没人读**，升级题被重复收费 | 曲线模拟 ¥0.75 vs 实测 ¥1.04，对不上 | `Meter.record()` 优先读它 |")
    a("| 6 | **拒答子集把上下文置空**，C 组假出 100% | 和主集 75% 矛盾 | 改走真实检索，样本扩到 30 条 |")
    a("| 7 | 阈值按 batch=1 扫，搬到 batch=8 后完全失效 | 升级率从 28% 掉到 0% | 重扫：-0.55 → -0.15 |")
    a("| 8 | **模型吐 `<\\|endoftext\\|>` 但 `generate` 只认 `<\\|im_end\\|>`**，原地复读到上限、过滤后成空答案 | 串行比批量低 3.5 点，翻答案长度发现 1 条是 0 字 | 两个 eos 一起给；decode 空了不过滤再审一次 |")
    a("| 9 | **bf16 长上下文偶发 NaN logits**，`argmax(NaN)` 返回 0，整条答案变成 token 0 乱码 | 同一题连跑 6 次跑出 5 种答案 | `_SanitizeLogits` 挡 NaN；仍不完美，如实写进局限 |")
    a("")
    a("**这页的重点不是“我们踩了坑”，是“我们抓出了自己的假数字”。**")
    a("")
    a("第 4、5、6 条有一个共同点：**它们给出的都是「符合预期」的坏结果**——")
    a("DPO 数据少所以训崩、级联本来就贵、SFT 应该学会拒答。正因为符合预期，")
    a("差一点就被当成正常结论写进报告。第 8、9 条更阴：指标全都正常，只有答案是垃圾。")

    a("")
    a("## 第 10 页 · 下一步")
    a("")
    # 这一页原来写「P50 12 秒」「评测集 60 → 300」「SFT 175 → 400+」「曲线是修 bug 前扫的」，
    # 四条在 27 日全部过期：合并 LoRA 后 P50 是 5 秒级、评测已 203 题、数据已 561 条、曲线已重扫。
    # 和报告 6/8 章一样，这页的数字也改成算出来的。
    _p50e = (st.get("E") or {}).get("p50") or 0
    _b1 = ((jload(RES / "bench_arrival.json", {}) or {}).get("median_ms", {}) or {}).get("1") or 0
    a(f"- **本地推理再往下压，得换引擎**：单条已经做到 {_b1 / 1000:.1f}s（CUDA graph），"
      f"但 batch=8 的口径仍是 {_p50e / 1000:.1f}s——静态批的墙钟省不掉。"
      "下一步是 vLLM / 连续批处理，顺带能把报告 8.7 里那类「接近平局题」稳定在同一侧")
    a("- 评测集 203 → 400+；SFT 数据 561 → 800+，加入「多要点」样本提升召回")
    a("- **已排除：换更大的基座**。1.7B 实测单模型 +4.7 点、级联只 +1.2 点（噪声内），"
      "P50 还涨 39%——**这条路量过了，不走**（第 6.1e 节）")
    a("- **已排除：五个廉价的准确率改法**（都量过，全负）：并列条款检测（误伤 86%）、"
      "提示词要求「完整枚举」（78.0→75.7%）、题干覆盖率等 4 个事后信号（精确率 20%，基线 12.5%）、"
      "检索权重 7 组（+2 道）、按句检索（净 −27 道）。见第 6.5b 节")
    a("- **残错不能全归成「语义错」**：23 道错题中，13 道的金标块就在 top-3（生成问题），"
      "另有 7 道在 rank 4–9、3 道连 top-10 都没有——**10 道的正确答案根本没送进上下文**。"
      "检索侧先动，语义判据（大模型当裁判 / 训 verifier）排在后面（报告 6.5c）")
    a("- **升级能修但认不出该升哪些**：本地只答一半的 8 道，升级后 recall 8/8 抬到 1.0；"
      "但看字符串、看分值的判据都分不开，得先有更大的评测集才敢算这笔账")
    a("- **阈值该在留出集上选**：现在的 -0.15 是在这 203 题上挑的，严格说要留一批没见过的题（8.3）")
    a("- DPO 重造数据（现有 14 对是 top_k=2 时代的产物，基座也已经换成 v4）")
    a("- 语料补图书馆域（现在是 JS 站点，需人工整理）")
    a("- 重置 API Key，服务加持久化限流")
    a("")
    a("---")
    a("")
    a("## 附：3 分钟视频脚本")
    a("")
    a("| 时间 | 画面 | 旁白 |")
    a("|---|---|---|")
    a("| 0:00–0:25 | 打开聊天页，问“考试不及格怎么办”，展示回答下方的成本条 | “这是我们做的一个校园问答助手。注意回答下面这行小字：谁答的、花了多久、花了多少钱。” |")
    a("| 0:25–0:50 | 再问一个资料外的“明天天气怎么样”，展示升级与拒答 | “答不了的会自动升级，并且明确告诉你资料里没有——它不会编。” |")
    a("| 0:50–1:25 | 打开训练日志与 loss 曲线 | “小模型不是现成的。我们抓了教务处 16 篇规章，合成 561 条三段式问答，在 6G 显存的笔记本上训了 16 分钟。” |")
    a("| 1:25–2:05 | 打开仪表盘与成本-质量曲线 | “缓存、域外判断、置信度路由、依据闸门、关思考、CUDA graph、批处理，七个开关决定了成本。这条曲线是扫阈值扫出来的，不是拍的。” |")
    # 视频脚本这一格原来写死「93.6% / ¥1.52 / ¥0.49 / 32% / 85%」——全是合并前的数。
    # 旁白里的每个数字都从表里取，否则重跑一次评测就要重新录音。
    if _A and _E:
        _ref_w = ("拒答都是 " + REF["E"]) if REF.get("A") == REF.get("E") and REF.get("E") \
            else f"拒答 {REF.get('A', '-')} → {REF.get('E', '-')}"
        a(f"| 2:05–2:35 | 展示对照表 | “同一套 {n} 道题：纯大模型 {_A['acc_answerable']}% 花 ¥{_A['per_1k']:.2f}，"
          f"级联 {_E['acc_answerable']}% 花 ¥{_E['per_1k']:.2f}——"
          f"{_E['per_1k'] / _A['per_1k'] * 100:.0f}% 的钱、"
          f"{_E['acc_answerable'] / _A['acc_answerable'] * 100:.0f}% 的准确率，"
          f"{_ref_w}。” |")
    else:
        a("| 2:05–2:35 | 展示对照表 | “同一套题：纯大模型一个价，级联只花不到三成的钱，准确率仍在八成以上。” |")
    a("| 2:35–2:50 | 翻到第 9 页迭代记录 | “但我们最想讲的是这一页：我们抓出了自己五个假数字。"
      "DPO 的 0%、级联的成本、SFT 的 100% 拒答——全是测量错误，"
      "还有两个更阴的：模型悄悄吐空答案、悄悄吐乱码，指标却全正常。” |")
    a("| 2:50–3:00 | 回到聊天页 | “下一步是换推理引擎把延迟压下来，然后评测扩到 400 题。” |")
    a("")
    a("> 录像时用**同一台机器、同一次会话**，不要剪接；评委问“现场能不能跑”时直接重跑一次最稳。")
    a("")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"写入 {OUT}，{len(L)} 行；分组 {sorted(st)}，共同样本 {n} 条")


if __name__ == "__main__":
    main()
