"""语义缓存：近似重复问题直接复用答案。

两个坑都写在这里，因为它们比"缓存能省多少钱"更值得讲：
1. 假命中 —— "图书馆几点关门" 与 "几点开门" 相似度能到 0.9，答案完全相反。
   解法：阈值提到 0.95，只放行近似重复；再加实体校验，年级/学期/年份/数字必须一致。
2. 半个文件 —— 之前实体存成 set，json.dump 写到一半抛异常，留下半个 JSON，
   服务直接起不来。解法：先写临时文件，再原子替换。
"""

import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

from config import CACHE_DIR, CACHE_SIM

ENT_PATTERNS = {
    "grade": r"(大一|大二|大三|大四|研一|研二|研三|新生|\d{4}级)",
    "term": r"(第一学期|第二学期|第三学期|上学期|下学期|秋季|春季|暑假|寒假)",
    "year": r"(\d{4})年",
    "college": r"([\u4e00-\u9fa5]{2,6}(?:学院|学部|系))",
    "num": r"(\d+)\s*(?:门|个|学分|册|本|次|天|周|小时|分钟|元)",
}
# 这些实体一变，答案就可能完全不同，必须拦
STRICT = ("grade", "term", "year", "num")


def entities(text: str) -> dict:
    out = {}
    for k, pat in ENT_PATTERNS.items():
        found = sorted(set(re.findall(pat, text)))
        if found:
            out[k] = found
    return out


def _vec(text: str) -> Counter:
    t = re.sub(r"\s+", "", text.lower())
    return Counter(t[i:i + 2] for i in range(max(0, len(t) - 1)))


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class Cache:
    def __init__(self, path: Path | None = None, ttl_days: int = 180, enabled: bool = True):
        """`enabled=False` 给评测用。

        评测必须关缓存，否则 **同一份题第二次跑会全命中**，成本掉到 0、
        延迟掉到 3ms，指标看上去变好了，其实只是把上一次的答案读了回来。
        更糟的是它让结果不可复现：这次的数字取决于上次跑过什么。
        """
        self.enabled = enabled
        self.path = path or (CACHE_DIR / "semantic.json")
        self.ttl = ttl_days * 86400
        self.items = []
        if self.enabled and self.path.exists():
            try:
                self.items = json.loads(self.path.read_text(encoding="utf-8")).get("items", [])
            except (json.JSONDecodeError, OSError):
                # 读到坏文件不能让整个服务起不来，丢掉重建
                self.items = []
        self.hits = 0
        self.lookups = 0

    def _fresh(self, item) -> bool:
        return time.time() - item.get("ts", 0) < self.ttl

    def get(self, question: str):
        if not self.enabled:
            return None
        self.lookups += 1
        norm = re.sub(r"\s+", "", question)
        # 1) 完全一致
        for it in self.items:
            if it["q_norm"] == norm and self._fresh(it):
                self.hits += 1
                return it
        # 2) 近似重复 + 实体一致
        qv = _vec(question)
        qe = entities(question)
        best, best_sim = None, 0.0
        for it in self.items:
            if not self._fresh(it):
                continue
            sim = _cos(qv, _vec(it["q"]))
            if sim < CACHE_SIM or sim <= best_sim:
                continue
            same = True
            for k in STRICT:
                if set(qe.get(k, [])) != set(it.get("ent", {}).get(k, [])):
                    same = False
                    break
            if same:
                best, best_sim = it, sim
        if best:
            self.hits += 1
            best = dict(best)
            best["sim"] = round(best_sim, 4)
            return best
        return None

    def put(self, question: str, answer: str, refs, meta: dict):
        if not self.enabled:
            return
        item = {
            "q": question,
            "q_norm": re.sub(r"\s+", "", question),
            "a": answer,
            "refs": [{"id": r.get("id"), "title": r.get("title"), "source": r.get("source")} for r in refs],
            "ent": entities(question),
            "ts": time.time(),
            "meta": meta,
        }
        self.items = [it for it in self.items if it["q_norm"] != item["q_norm"]]
        self.items.append(item)
        if len(self.items) > 2000:
            self.items = self.items[-2000:]
        self._flush()

    def _flush(self):
        """原子写：临时文件 + os.replace，断电也只会丢新数据，不会毁掉旧数据。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"items": self.items}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0
