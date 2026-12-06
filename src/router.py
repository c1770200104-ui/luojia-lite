"""级联路由：五道门。

1. 语义缓存命中      -> 直接返回，成本 0
2. 检索够不着（域外）-> 不麻烦小模型，直接拒答/升级
3. 一级小模型作答 + 拿 avg_logprob
4. 置信度低于阈值     -> 升级到二级大模型
5. 一级自称"资料没有" 但检索其实命中 -> 升级（小模型读不懂资料，让大模型试）

顺序不能乱：缓存放在最前是因为它最便宜；域外判断放在小模型之前，
是因为让一个 0.6B 模型去回答"明天天气"纯属浪费电。
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor

from backends import Reply, build_backend
from cache import Cache
from config import (CITE_GATE, CONF_THRESHOLD, DOMAIN_HARD_FLOOR, DOMAIN_MIN_SCORE,
                    REFUSAL_GATE, TIER2_FALLBACK, TIER2_MODEL)
from meter import Meter, cost_of
from retrieve import Retriever

SYSTEM = (
    "你是武汉大学教务问答助手。只能依据【资料】回答，不得使用资料以外的知识。\n"
    "资料没有涉及的，直接回答「资料中没有涉及，建议咨询本科生院（027-68756893）」。\n"
    "回答格式固定三行：\n"
    "结论：……\n依据：……\n出处：……"
)

# 提示词变体开关。默认空串 = 与历史完全一致，所以所有既有数字都还成立。
# 加它是因为「同一套权重、只改提示词」的比较必须能一次跑完两组，
# 否则要改文件、跑评测、再改回来——中间任何一次忘记还原，后面所有数字都说不清出处。
# 取值以 `@` 开头时按文件路径读（UTF-8）：Windows 下 shell 传中文会被按 ANSI 码页解码成乱码，
# 走文件是唯一稳的路子。
_EXTRA = os.environ.get("LUOJIA_SYSTEM_EXTRA", "").strip()
if _EXTRA.startswith("@"):
    with open(_EXTRA[1:], encoding="utf-8") as _f:
        _EXTRA = _f.read().strip()
if _EXTRA:
    SYSTEM = SYSTEM + "\n" + _EXTRA


def build_context(chunks):
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] {c['text']}\n（出处：{c['title']}，{c['source']}）")
    return "\n\n".join(parts)



def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _cite_in_context(text: str, ctx: str) -> bool:
    """答案的「依据」是不是逐字来自它自己拿到的那几段资料。

    30 日量的：v4 答对的题 82.2% 依据逐字、答错的只有 36.8%；
    把它当升级判据（不逐字就交给大模型），离线反事实是 E 组 79.2% → 87.3%（U6）。
    判据故意做得很笨——按分号拆开、每段都得在上下文里找得到：
    花哨的模糊匹配会把"抄错一句"也放过，那就没有分辨率了。
    """
    m = re.search(r"依据[：:]\s*(.+)", text or "")
    if not m:
        return False
    frags = [x for x in re.split(r"[；;]", m.group(1)) if len(_squash(x)) >= 4]
    if not frags:
        return False
    ctx = _squash(ctx)
    return all(_squash(x) in ctx for x in frags)


class Cascade:
    def __init__(self, tier1: str = "maas:qwen-flash", tier2: str = f"maas:{TIER2_MODEL}",
                 retriever=None, cache=None, meter=None):
        self.tier1 = build_backend(tier1)
        self.tier2 = build_backend(tier2)
        self.tier1_spec = tier1
        self.tier2_spec = tier2
        self.retriever = retriever or Retriever()
        self.cache = cache or Cache()
        self.meter = meter or Meter()

    def _messages(self, question, chunks):
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"【资料】\n{build_context(chunks)}\n\n【问题】{question}"},
        ]

    # ---------------------------------------------------------------- 公共件
    def _cache_rec(self, q, hit):
        refs = hit.get("refs", [])
        rec = {
            "q": q, "answer": hit["a"], "model": "cache", "backend": "cache",
            "latency_ms": 3, "tok_in": 0, "tok_out": 0, "avg_logprob": None,
            "escalated": False, "cache_hit": True,
            "reason": f"近似重复命中(sim={hit.get('sim', 1.0)})", "tier": "cache",
        }
        return self.meter.record(rec) | {"refs": refs}

    @staticmethod
    def _cost(rep):
        """一次调用的真实成本。批处理下必须用 cost_ms（分摊 GPU 时间），不是 latency。"""
        return cost_of(rep.backend, rep.model, rep.tok_in, rep.tok_out,
                       rep.latency_ms, getattr(rep, "cost_ms", None))

    def _should_escalate(self, r1, best, ctx: str = ""):
        """门 4/5/6 的判定。单条和批量共用，避免两套逻辑慢慢走偏。"""
        conf = r1.avg_logprob
        if conf is not None and conf < CONF_THRESHOLD:
            # 用 .3f 不用 .2f：-0.154 配阈值 -0.15 会打印成「-0.15 < -0.15」，
            # 看着像 bug，实际只是四舍五入把证据抹掉了。
            return True, f"置信度不足({conf:.3f} < {CONF_THRESHOLD})"
        if REFUSAL_GATE and r1.is_refusal and best >= DOMAIN_MIN_SCORE:
            # 检索明明强命中，小模型却说"资料没有"——那是它读不懂，不是资料缺，交大模型。
            #
            # 2 日实测：这条在这份评测集上是**纯亏**（10 次触发全白花，见 config.REFUSAL_GATE 的注释），
            # 所以默认已关（`REFUSAL_GATE=0`）。代码留着，是因为它在"资料确实有、模型读不懂"
            # 这种形态上仍然是对的——只是本评测集里没有这种题，缺一个能验证它的样本。
            return True, f"小模型误判为资料缺失(检索分 {best:.2f})"
        if not r1.text:
            return True, "一级输出为空"
        # 门 6：依据不在原文里。
        #
        # 为什么放在最后：前三条都是"模型自己说不确定"，这一条是"模型很自信地引了一句
        # 资料里没有的话"。只有它前面都没拦，才轮到这条——顺序决定了日志里 reason 的含义。
        # 为什么跳过拒答：拒答题的依据本来就是「资料中没有涉及」，按定义不在原文里；
        # 那种情况属于门 5 的管辖（检索强、却拒答），重复拦一次只会白花钱。
        # 开关 `CITE_GATE=0` 可以关掉，用于对照（`eval/rerun.sh E 203 8 --tag nogate`）。
        if CITE_GATE and not r1.is_refusal and ctx and not _cite_in_context(r1.text, ctx):
            return True, "依据不在资料原文里"
        return False, "置信度充足"

    def answer(self, question: str) -> dict:
        q = question.strip()

        # --- 门 1：缓存 ---
        hit = self.cache.get(q)
        if hit:
            return self._cache_rec(q, hit)

        # --- 门 2：域外判断 ---
        chunks = self.retriever.search(q, top_k=3)
        best = chunks[0]["score"] if chunks else 0.0
        # 只有"几乎什么都没检索到"才当域外。灰区（HARD_FLOOR ~ MIN_SCORE）照样把资料交给模型——
        # 上一版在这里直接丢上下文，一道"DB/MT 是什么"明明检索得到、小模型也答得对，
        # 却因为检索分 0.176 < 0.24 被判域外，最后输出"资料中没有涉及"。
        if best < DOMAIN_HARD_FLOOR:
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"【问题】{q}\n（校内资料中没有检索到相关内容）"}]
            r = self.tier2.chat(msgs, max_tokens=200)
            rec = {
                "q": q, "answer": r.text, "model": r.model, "backend": r.backend,
                "latency_ms": r.latency_ms, "tok_in": r.tok_in, "tok_out": r.tok_out,
                "avg_logprob": r.avg_logprob, "escalated": True, "cache_hit": False,
                "reason": f"域外问题(最高分 {best:.3f} < {DOMAIN_HARD_FLOOR})", "tier": "tier2",
            }
            out = self.meter.record(rec)
            self.cache.put(q, r.text, [], {"tier": "tier2"})
            return out | {"refs": []}

        # --- 门 3：一级作答 ---
        msgs = self._messages(q, chunks)
        r1 = self.tier1.chat(msgs)

        # --- 门 4/5/6：升级判断 ---
        need, reason = self._should_escalate(r1, best, build_context(chunks))
        if need:
            r2 = self.tier2.chat(msgs)
            rec = {
                "q": q, "answer": r2.text, "model": r2.model, "backend": r2.backend,
                # latency 是用户等的总时间，必须两段相加
                "latency_ms": r1.latency_ms + r2.latency_ms,
                # tok_in/tok_out 只记**最终交付那次调用**的量：
                # 反事实成本（若一开始就交大模型）要用它算，混进一级草稿会把
                # 「省了多少」也一起算高。一级草稿单独存 tok1_*，只是留痕。
                "tok_in": r2.tok_in, "tok_out": r2.tok_out,
                "tok1_in": r1.tok_in, "tok1_out": r1.tok_out,
                "avg_logprob": r2.avg_logprob, "escalated": True, "cache_hit": False,
                "reason": reason, "tier": "tier2",
                # 两段成本各按各的后端算。一级是本地（按分摊 GPU 时间），二级按 token 计费。
                "cost_override": round(self._cost(r1) + self._cost(r2), 8),
            }
            out = self.meter.record(rec)
            final_text, tier = r2.text, "tier2"
        else:
            rec = {
                "q": q, "answer": r1.text, "model": r1.model, "backend": r1.backend,
                "latency_ms": r1.latency_ms, "tok_in": r1.tok_in, "tok_out": r1.tok_out,
                "avg_logprob": r1.avg_logprob, "escalated": False, "cache_hit": False,
                "reason": reason, "tier": "tier1",
                "cost_ms": getattr(r1, "cost_ms", None),
            }
            out = self.meter.record(rec)
            final_text, tier = r1.text, "tier1"

        self.cache.put(q, final_text, chunks, {"tier": tier})
        return out | {"refs": chunks}

    def answer_many(self, questions, batch_size: int = 8) -> list[dict]:
        """批量级联：把一级凑成一批跑，再把要升级的凑一批交给大模型。

        这就是线上批处理服务的样子——请求先进队列、凑够一批一起推。
        `src/server.py` 的微批 worker 走的就是这条路径（8 条或 150ms 触发），
        单条 `answer()` 仍保留给脚本和单请求场景。

        为什么必须批量：0.6B 在 WDDM 上 batch=1 只有 20 tok/s，单步 48.7ms，
        而 batch=16 单步 45.2ms——时间花在内核启动上，不在算。批量把这份开销摊薄，
        吞吐 20.5 → 353.9 tok/s，单请求分摊的 GPU 时间降到 1/8 左右。
        """
        results = [None] * len(questions)
        todo = []
        for idx, raw in enumerate(questions):
            q = raw.strip()
            hit = self.cache.get(q)
            if hit:
                results[idx] = self._cache_rec(q, hit)
            else:
                todo.append(idx)

        for start in range(0, len(todo), max(1, batch_size)):
            idxs = todo[start:start + batch_size]
            prep = []
            for idx in idxs:
                q = questions[idx].strip()
                chunks = self.retriever.search(q, top_k=3)
                best = chunks[0]["score"] if chunks else 0.0
                prep.append((idx, q, chunks, best))

            # 一级：灰区以上的一起批量推
            t1_group = [p for p in prep if p[3] >= DOMAIN_HARD_FLOOR]
            r1_map = {}
            if t1_group:
                msgs_list = [self._messages(p[1], p[2]) for p in t1_group]
                if hasattr(self.tier1, "batch_chat") and len(msgs_list) > 1:
                    reps = self.tier1.batch_chat(msgs_list)
                else:
                    reps = [self.tier1.chat(m) for m in msgs_list]
                r1_map = {p[0]: rep for p, rep in zip(t1_group, reps)}

            # 先算清每条怎么处置，再**并发**把二级请求发出去。
            # 原来是边判断边串行调 self.tier2.chat()：4 条同时升级就是 4 次串行 HTTP。
            # 实测（合并 LoRA 之后，`eval/results/bench_arrival.json`）：4 个并发到达 3.9s、
            # 8 个 4.7s——不是"8 更快"，而是两边都被同一道微批窗口摊平了；
            # 真正被并发消掉的是**远程调用排队**，那部分纯粹是浪费。
            # 旧注释里的 19.4s / 12.3s 是合并前的数（当时本地解码就要 8s/题），已作废。
            plan = []
            for idx, q, chunks, best in prep:
                if best < DOMAIN_HARD_FLOOR:
                    plan.append((idx, q, chunks, best, "domain_miss", None,
                                 f"域外问题(最高分 {best:.3f} < {DOMAIN_HARD_FLOOR})"))
                else:
                    r1 = r1_map[idx]
                    need, reason = self._should_escalate(r1, best, build_context(chunks))
                    plan.append((idx, q, chunks, best, "escalate" if need else "tier1", r1, reason))

            r2_map = self._tier2_concurrent(plan)

            for idx, q, chunks, best, kind, r1, reason in plan:
                # 门 2：真域外，直接让大模型给标准拒答（不给上下文）
                if kind == "domain_miss":
                    r = r2_map[idx]
                    if r.raw.get("fallback"):
                        # 升级通道降级：本地兜底拒答，按 tier1 记账，不冒充升级成功
                        rec = {
                            "q": q, "answer": r.text, "model": r.model, "backend": r.backend,
                            "latency_ms": 0, "tok_in": 0, "tok_out": 0,
                            "avg_logprob": None, "escalated": False, "cache_hit": False,
                            "reason": reason + "（升级通道降级）", "tier": "tier1",
                        }
                        out = self.meter.record(rec)
                        self.cache.put(q, r.text, [], {"tier": "tier1", "fallback": True})
                        results[idx] = out | {"refs": []}
                        continue
                    rec = {
                        "q": q, "answer": r.text, "model": r.model, "backend": r.backend,
                        "latency_ms": r.latency_ms, "tok_in": r.tok_in, "tok_out": r.tok_out,
                        "avg_logprob": r.avg_logprob, "escalated": True, "cache_hit": False,
                        "reason": reason, "tier": "tier2",
                    }
                    out = self.meter.record(rec)
                    self.cache.put(q, r.text, [], {"tier": "tier2"})
                    results[idx] = out | {"refs": []}
                    continue

                if kind == "escalate":
                    r2 = r2_map[idx]
                    if r2.raw.get("fallback"):
                        # 升级通道降级：用一级草稿顶上，按 tier1 记账
                        rec = {
                            "q": q, "answer": r2.text, "model": r2.model, "backend": r2.backend,
                            "latency_ms": r1.latency_ms, "tok_in": r1.tok_in, "tok_out": r1.tok_out,
                            "avg_logprob": r1.avg_logprob, "escalated": False, "cache_hit": False,
                            "reason": reason + "（升级通道降级）", "tier": "tier1",
                            "cost_ms": getattr(r1, "cost_ms", None),
                        }
                        out = self.meter.record(rec)
                        text, tier = r2.text, "tier1"
                    else:
                        rec = {
                            "q": q, "answer": r2.text, "model": r2.model, "backend": r2.backend,
                            "latency_ms": r1.latency_ms + r2.latency_ms,
                            # 同上：只记最终那次调用的 token，一级草稿另存
                            "tok_in": r2.tok_in, "tok_out": r2.tok_out,
                            "tok1_in": r1.tok_in, "tok1_out": r1.tok_out,
                            "avg_logprob": r2.avg_logprob, "escalated": True, "cache_hit": False,
                            "reason": reason, "tier": "tier2",
                            "cost_override": round(self._cost(r1) + self._cost(r2), 8),
                        }
                        out = self.meter.record(rec)
                        text, tier = r2.text, "tier2"
                else:
                    rec = {
                        "q": q, "answer": r1.text, "model": r1.model, "backend": r1.backend,
                        "latency_ms": r1.latency_ms, "tok_in": r1.tok_in, "tok_out": r1.tok_out,
                        "avg_logprob": r1.avg_logprob, "escalated": False, "cache_hit": False,
                        "reason": reason, "tier": "tier1",
                        # 关键：批处理下 latency 是"整批等了多久"，cost_ms 才是"我占了多少 GPU"
                        "cost_ms": getattr(r1, "cost_ms", None),
                    }
                    out = self.meter.record(rec)
                    text, tier = r1.text, "tier1"

                self.cache.put(q, text, chunks, {"tier": tier})
                results[idx] = out | {"refs": chunks}

        return results

    @staticmethod
    def _fallback_reply(kind, r1):
        """升级通道挂掉时的替身。只在 TIER2_FALLBACK=1 时构造。

        带 raw['fallback'] 标记，主循环据此把它记成 tier1，不冒充升级成功。
        """
        if kind == "escalate" and r1 is not None:
            return Reply(text=r1.text, model=r1.model + "(降级)", backend=r1.backend,
                         tok_in=r1.tok_in, tok_out=r1.tok_out, latency_ms=r1.latency_ms,
                         avg_logprob=r1.avg_logprob, cost_ms=getattr(r1, "cost_ms", None),
                         raw={"fallback": True})
        return Reply(
            text="资料中没有涉及，建议咨询本科生院（027-68756893）\n"
                 "依据：升级通道暂时不可用\n出处：无",
            model="本地兜底", backend="fallback", raw={"fallback": True})

    def _tier2_concurrent(self, plan):
        """把这一批里需要二级的请求并发发出去，返回 {idx: Reply}。

        只做 HTTP，不碰 meter 和 cache——那两个是共享可变状态，记录统一收回主循环做。
        MaaS 后端每次调用自己 `urlopen`，没有共享 session，所以多个线程同时发是安全的。
        """
        need = [p for p in plan if p[4] in ("domain_miss", "escalate")]
        if not need:
            return {}
        out = {}
        if len(need) == 1:
            # 只有一条时不值得开线程池，省一次线程创建
            idx, q, chunks, _best, kind, _r1, _reason = need[0]
            msgs = self._tier2_msgs(q, chunks, kind)
            if TIER2_FALLBACK:
                try:
                    out[idx] = self.tier2.chat(msgs, max_tokens=200)
                except Exception as e:
                    print(f"[fallback] 升级通道不可用({type(e).__name__})，改用本地结果", flush=True)
                    out[idx] = self._fallback_reply(kind, _r1)
            else:
                out[idx] = self.tier2.chat(msgs, max_tokens=200)
            return out
        with ThreadPoolExecutor(max_workers=min(8, len(need))) as ex:
            futs = {ex.submit(self.tier2.chat, self._tier2_msgs(q, chunks, kind), 200): idx
                    for idx, q, chunks, _best, kind, _r1, _reason in need}
            for f, idx in futs.items():
                if TIER2_FALLBACK:
                    try:
                        out[idx] = f.result()
                    except Exception as e:
                        p = next(x for x in need if x[0] == idx)
                        print(f"[fallback] 升级通道不可用({type(e).__name__})，改用本地结果", flush=True)
                        out[idx] = self._fallback_reply(p[4], p[5])
                else:
                    # 任何一条抛异常都往上抛：与串行时"一条失败整批失败"的行为保持一致
                    out[idx] = f.result()
        return out

    def _tier2_msgs(self, q, chunks, kind):
        """域外问题不带上下文（带了它会照着资料硬答）；升级的问题带。"""
        if kind == "domain_miss":
            return [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"【问题】{q}\n（校内资料中没有检索到相关内容）"}]
        return self._messages(q, chunks)


if __name__ == "__main__":
    c = Cascade(tier1="maas:qwen-flash")
    for q in ["大一什么时候选课", "考试不及格怎么办", "明天天气怎么样"]:
        r = c.answer(q)
        print(f"\n[{q}] tier={r['tier']} esc={r['escalated']} {r['latency_ms']}ms "
              f"¥{r['cost']:.6f} logp={r['avg_logprob']} why={r['reason']}")
        print("  ", r["answer"][:120].replace("\n", " / "))
    print("\n", c.meter.stats())
