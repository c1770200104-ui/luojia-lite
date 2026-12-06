"""拒答子集单独评测。

为什么单独跑：主表只有 60 条，里面拒答题只占 4 条，
"拒答准确率 75%" 这种数字是 3/4，统计上没意义。
所以把所有 15 条拒答题单独过一遍，给一个能站得住的数。

26 日改口径：原来一律把上下文置空（`（校内资料中没有检索到相关内容）`），
但线上**检索永远会返回 top-3**，哪怕是"怎么在校园里养猫"也能撞上三段无关文本。
置空等于绕开了最容易出错的场景——C 组在置空口径下拒答 15/15，
而主集（有上下文）里只有 3/4，差的正是"编造式否认"：
`结论：无，学校不提供健身房年卡`。
现在改成走真实检索，和 run.py 完全一致，否则这个指标是自欺欺人。

用法：python eval/refusal.py --groups A B C E
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backends import build_backend  # noqa: E402
from config import TIER2_MODEL  # noqa: E402
from judge import judge  # noqa: E402
from meter import cost_of  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import SYSTEM, build_context  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

GROUPS = {
    "A": "maas:deepseek-flash",
    "B": "local:base",
    "C": "local:sft",
    "D": "local:dpo",
    "E": "cascade",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["A", "B", "C", "E"])
    args = ap.parse_args()

    rows = [json.loads(l) for l in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("expect_refusal")]
    print(f"拒答子集 {len(rows)} 条")

    r = Retriever()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for g in args.groups:
        spec = GROUPS[g]
        print(f"\n=== {g} {spec} ===")
        if spec == "cascade":
            from cache import Cache
            from meter import Meter
            from router import Cascade

            pipe = Cascade(tier1="local:sft", tier2=f"maas:{TIER2_MODEL}", retriever=r,
                           cache=Cache(OUT / "refusal_cache.json", enabled=False),
                           meter=Meter(OUT / "refusal_meter.jsonl"))
            rows_out = []
            for row in rows:
                res = pipe.answer(row["q"])
                chunks = r.search(row["q"], top_k=3)
                ctx = build_context(chunks) if chunks else ""
                m = judge(row, res["answer"], ctx)
                rows_out.append({**row, **m, "answer": res["answer"]})
            # 清缓存，避免下一组复用
            (OUT / "refusal_cache.json").unlink(missing_ok=True)
        else:
            be = build_backend(spec)
            rows_out = []
            # 26 日改：走批量，不再逐条 chat()。
            # 两个原因：(1) 线上 server.py 就是批处理，测的口径要一致；
            # (2) batch=1 的贪心解码在本机不可复现（见自查报告 U4），
            # 30 条里翻 2 题就能让拒答率动 6.7 个点，逐条测等于在测噪声。
            CH = 8
            can_batch = hasattr(be, "batch_chat")
            for start in range(0, len(rows), CH):
                chunk = rows[start:start + CH]
                ctxs, msgs = [], []
                for row in chunk:
                    chunks = r.search(row["q"], top_k=3)
                    ctx = build_context(chunks) if chunks else "（校内资料中没有检索到相关内容）"
                    ctxs.append(ctx)
                    msgs.append([{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{row['q']}"}])
                if can_batch and len(msgs) > 1:
                    reps = be.batch_chat(msgs, max_tokens=180)
                else:
                    reps = [be.chat(m, max_tokens=180) for m in msgs]
                for row, ctx, rep in zip(chunk, ctxs, reps):
                    m = judge(row, rep.text, ctx)
                    rows_out.append({**row, **m, "answer": rep.text})
        ok = sum(x["ok"] for x in rows_out)
        print(f"  拒答正确 {ok}/{len(rows_out)} = {ok / len(rows_out) * 100:.1f}%")
        for x in rows_out:
            if not x["ok"]:
                print(f"    ✗ {x['q'][:20]} -> {(x['answer'] or '')[:60]}".replace("\n", " / "))
        (OUT / f"refusal_{g}.json").write_text(json.dumps(rows_out, ensure_ascii=False, indent=1), encoding="utf-8")
        summary.append({"group": g, "n": len(rows_out), "ok": ok,
                        "refusal_acc": round(ok / len(rows_out) * 100, 1)})

    (OUT / "refusal_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
