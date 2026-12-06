"""定位本地推理 CUDA CUBLAS_STATUS_INTERNAL_ERROR。

逐题打印 token 数 + 显存 allocated/reserved，看是不是随题目累积增长。
用法：python probe_local.py [max_tokens] [limit] [empty_cache]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402

from backends import build_backend  # noqa: E402
from retrieve import Retriever  # noqa: E402
from router import SYSTEM, build_context  # noqa: E402

HERE = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

max_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 200
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 15
do_empty = len(sys.argv) > 3 and sys.argv[3] == "1"


def mem(tag):
    a = torch.cuda.memory_allocated() / 2**20
    r = torch.cuda.memory_reserved() / 2**20
    print(f"      [{tag}] allocated={a:6.0f}M reserved={r:6.0f}M", flush=True)


be = build_backend("local:sft")
r = Retriever()
mem("start")
for i, row in enumerate(rows[:limit], 1):
    chunks = r.search(row["q"], top_k=3)
    ctx = build_context(chunks)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"【资料】\n{ctx}\n\n【问题】{row['q']}"}]
    try:
        rep = be.chat(msgs, max_tokens=max_tokens)
        print(f"  {i}/{limit} {rep.latency_ms:5d}ms in={rep.tok_in:4d} out={rep.tok_out:3d} "
              f"logp={rep.avg_logprob} {row['q'][:14]}", flush=True)
        mem(f"after {i}")
        if do_empty:
            torch.cuda.empty_cache()
            mem(f"emptied {i}")
    except Exception as e:
        print(f"  {i}/{limit} 崩溃：{e}", flush=True)
        break
