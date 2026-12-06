"""检索层：字符 bigram TF-IDF + 查询覆盖率。

为什么不用向量库：语料只有一百来块，装 2GB 的 bge + faiss 换不来收益。
真正决定成败的不是"向量好不好"，而是**域外问题要能被识别出来**——
纯余弦相似度在这件事上不可靠（"明天天气"和"图书馆几点关门"能撞上），
所以最终打分 = 余弦 × 覆盖率，覆盖率是那道保险。
"""

import json
import math
import re
from collections import Counter

from config import CORPUS

LATIN = re.compile(r"[a-zA-Z]{2,}")
CJK = re.compile(r"[\u4e00-\u9fa5]")

# 检索时忽略的功能词，保留会被当成实体的词
STOP = set("的了是在和与或及对于关于请问一下我你他她们怎么什么哪些多少可以能不能是否如何以及这个那个有没")


def terms(text: str) -> Counter:
    text = text.lower()
    bag = Counter()
    for w in LATIN.findall(text):
        bag[w] += 1
    chars = CJK.findall(text)
    for a, b in zip(chars, chars[1:]):
        bg = a + b
        if a in STOP and b in STOP:
            continue
        bag[bg] += 1
    for c in chars:
        if c not in STOP:
            bag[c] += 0.5
    return bag


class Retriever:
    def __init__(self, corpus_path=CORPUS):
        self.docs = []
        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.docs.append(json.loads(line))
        self.doc_tf = [terms(d["text"] + " " + d["title"]) for d in self.docs]
        df = Counter()
        for tf in self.doc_tf:
            df.update(set(tf))
        n = len(self.docs)
        self.idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
        self.doc_vec = [self._vec(tf) for tf in self.doc_tf]
        self.doc_norm = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.doc_vec]

    def _vec(self, tf: Counter):
        return {t: (1 + math.log(c)) * self.idf.get(t, math.log(len(self.docs) + 1)) for t, c in tf.items()}

    def get(self, doc_id: str):
        """按 id 取回原始块；取不到返回 None。

        训练时要用：合成数据的那条答案来自某个块，但那个块**不一定**在 top-3 里。
        27 日量过：150 条可答训练样本里有 60 条（40%）金标块根本不在上下文里，
        模型只能靠记忆硬答——教出来的正是"读不仔细、拿相邻规则顶替"。
        见 train/sft.py 的 --force-gold。
        """
        if not hasattr(self, "_by_id"):
            self._by_id = {d["id"]: d for d in self.docs}
        d = self._by_id.get(doc_id)
        if d is None:
            return None
        out = dict(d)
        out.setdefault("score", 0.0)
        out.setdefault("cos", 0.0)
        out.setdefault("cover", 0.0)
        return out

    def search(self, query: str, top_k: int = 3):
        qtf = terms(query)
        if not qtf:
            return []
        qvec = self._vec(qtf)
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        out = []
        for i, dvec in enumerate(self.doc_vec):
            dot = sum(v * dvec.get(t, 0.0) for t, v in qvec.items())
            cos = dot / (qnorm * self.doc_norm[i])
            # 覆盖率：查询里的实词有多少被这块文档接住了
            hit = sum(1 for t in qvec if t in dvec)
            cover = hit / len(qvec)
            score = 0.35 * cos + 0.65 * cover
            if score > 0:
                out.append((score, cos, cover, i))
        out.sort(reverse=True)
        res = []
        for score, cos, cover, i in out[:top_k]:
            doc = dict(self.docs[i])
            doc["score"] = round(score, 4)
            doc["cos"] = round(cos, 4)
            doc["cover"] = round(cover, 4)
            res.append(doc)
        return res


if __name__ == "__main__":
    r = Retriever()
    for q in ["大一什么时候选课", "图书馆几点关门", "明天天气怎么样", "保研需要什么条件", "考试不及格怎么办"]:
        top = r.search(q, 2)
        best = top[0] if top else {"score": 0}
        print(f"\n{q}  -> best={best['score']}")
        for t in top:
            print(f"   {t['score']:.3f} (cos {t['cos']:.2f}/cov {t['cover']:.2f}) {t['text'][:40]}")
