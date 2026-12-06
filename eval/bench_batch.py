"""批处理冒烟测试：先证明「批量跑出来的答案和单条跑一样」，再谈提速。

不验证一致性就直接换口径，等于把评测换了个模型还不知道。
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backends import build_backend  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import SYSTEM, build_context  # noqa: E402

HERE = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:8]

r = Retriever()
msgs_list = []
for row in rows:
    chunks = r.search(row["q"], top_k=3)
    ctx = build_context(chunks)
    msgs_list.append([{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{row['q']}"}])

be = build_backend("local:sft")

# 1) 单条
t0 = time.time()
singles = [be.chat(m, max_tokens=160) for m in msgs_list]
t_single = time.time() - t0

# 2) 批量（一次全上，8 条）
t0 = time.time()
batch = be.batch_chat(msgs_list, max_tokens=160)
t_batch = time.time() - t0

print(f"\n单条串行 8 条：{t_single:.1f}s   批量 8：{t_batch:.1f}s   加速 {t_single/t_batch:.1f}x")
print(f"批量 latency={batch[0].latency_ms}ms  cost_ms={batch[0].cost_ms}ms（分摊后）\n")

same = 0
for i, (a, b) in enumerate(zip(singles, batch)):
    eq = a.text.strip() == b.text.strip()
    same += eq
    print(f"[{i+1}] {'一致' if eq else '不同'} | 单条 {a.latency_ms}ms logp={a.avg_logprob} | "
          f"批量 out={b.tok_out} logp={b.avg_logprob}")
    if not eq:
        print("  单条:", a.text.replace("\n", " / ")[:90])
        print("  批量:", b.text.replace("\n", " / ")[:90])
print(f"\n答案完全一致 {same}/{len(batch)}")
