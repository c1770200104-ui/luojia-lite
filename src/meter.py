"""成本与埋点。

这个文件看着最不起眼，但"会算账"这个卖点就落在这里。
没有它，仪表盘上的省钱曲线就是编的。

计价口径（写清楚比数字大更重要）：
- API：按 token 单价折算，价格表在 config.PRICE
- 本地：GPU 时租 ÷ 实测吞吐。串行服务下，一次请求占用 GPU 的时间≈它的延迟，
  所以单次成本 = 时租 × 延迟秒数 / 3600。不把本地算成 0，是这个项目最容易被问穿的点。
"""

import json
import time

from config import GPU_YUAN_PER_HOUR, LOG, PRICE


def api_cost(model: str, tok_in: int, tok_out: int) -> float:
    p = PRICE.get(model)
    if not p:
        # 没登记的模型不许悄悄按 0 算，宁可报错
        raise KeyError(f"PRICE 里没有 {model} 的单价")
    return tok_in / 1e6 * p["in"] + tok_out / 1e6 * p["out"]


def local_cost(latency_ms: int) -> float:
    return GPU_YUAN_PER_HOUR * (latency_ms / 1000.0) / 3600.0


def cost_of(backend: str, model: str, tok_in: int, tok_out: int, latency_ms: int,
            cost_ms: float | None = None) -> float:
    """算一次请求的钱。

    `cost_ms` 是「这次请求分摊到的 GPU 时间」，和用户感知的延迟不是一回事：
    批处理下 8 个请求一起跑 3 秒，每个人都要等 3 秒（latency），
    但每个人只占 0.375 秒 GPU（cost_ms）。混用会把成本算成 8 倍。
    """
    if backend == "local":
        return local_cost(cost_ms if cost_ms is not None else latency_ms)
    if backend == "cache":
        # 语义缓存命中：这次没有调 GPU、也没有调 API，边际成本就是 0。
        # 但**不等于"免费"**——那份答案的钱在第一次真实调用时已经记过了，
        # 这里再收一次就是重复计费。所以返回 0，并在报告里单列命中率。
        #
        # 26 日补：原来这里直接落到 api_cost("cache", …)，PRICE 里没有这个键，
        # 抛 KeyError。评测第一次跑（缓存空）不会命中，所以一直没暴露；
        # 第二次跑全命中，60 题全变 [ERROR]。生产环境里只要有重复提问就崩。
        return 0.0
    return api_cost(model, tok_in, tok_out)


class Meter:
    def __init__(self, path=None):
        self.path = path or LOG
        self.rows = []

    def record(self, rec: dict) -> dict:
        rec["ts"] = time.time()
        # `cost_override` 是调用方已经分段算好的真实成本（一级本地 + 二级 API 各按各的价）。
        # 这个分支以前漏了：router 写了 cost_override，meter 却不读，
        # 于是升级题按 `tok_in=r1.tok_in+r2.tok_in` 全量套 API 单价，
        # **把一级小模型的 token 也按大模型收了一次钱**——E 组 60 题因此虚高 42%。
        override = rec.get("cost_override")
        if override is not None:
            cost = float(override)
        else:
            cost = cost_of(
                rec.get("backend", "maas"),
                rec.get("model", ""),
                rec.get("tok_in", 0),
                rec.get("tok_out", 0),
                rec.get("latency_ms", 0),
                rec.get("cost_ms"),
            )
        rec["cost"] = round(cost, 8)
        # 若不升级，本来要付多少：按二级模型同等 token 计。
        # 注意用 tok_in/tok_out——升级记录的这两个字段已经改成「最终那次调用」的量，
        # 一级草稿的 token 单独存在 tok1_in/tok1_out，不能拿来当反事实。
        from config import TIER2_MODEL

        rec["cost_if_no_cascade"] = round(api_cost(TIER2_MODEL, rec["tok_in"], rec["tok_out"]), 8)
        self.rows.append(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def stats(self) -> dict:
        rows = self.rows
        n = len(rows)
        if not n:
            return {"n": 0}
        lat = sorted(r["latency_ms"] for r in rows)
        saved = sum(r["cost_if_no_cascade"] - r["cost"] for r in rows)
        base = sum(r["cost_if_no_cascade"] for r in rows) or 1e-9
        return {
            "n": n,
            "cost": round(sum(r["cost"] for r in rows), 6),
            "cost_if_no_cascade": round(sum(r["cost_if_no_cascade"] for r in rows), 6),
            "saved": round(saved, 6),
            "saved_pct": round(saved / base * 100, 1),
            "cache_hit_rate": round(sum(r["cache_hit"] for r in rows) / n * 100, 1),
            "escalate_rate": round(sum(r["escalated"] for r in rows) / n * 100, 1),
            "p50_ms": lat[n // 2],
            "p95_ms": lat[min(n - 1, int(n * 0.95))],
            "per_1k_cost": round(sum(r["cost"] for r in rows) / n * 1000, 4),
        }

    def load(self):
        if self.path.exists():
            self.rows = [
                json.loads(line)
                for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return self
