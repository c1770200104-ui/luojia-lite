"""量一下「每步 decode 一次」到底吃掉多少时间。

对比：
  A 用 _StopAfterCitation（每步 tok.decode 整个尾巴）
  B 完全不用停止条件
同一题、同一模型、同一 max_new_tokens。
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402
from transformers import StoppingCriteriaList  # noqa: E402

from backends import LocalBackend, _StopAfterCitation  # noqa: E402

be = LocalBackend.__new__(LocalBackend)
be.adapter = str(Path(__file__).resolve().parent.parent / "train" / "out" / "sft")
be.name = "bench"
tok, model = be._load()

msgs = [{"role": "system", "content": "只输出两行：结论：……\n出处：……"},
        {"role": "user", "content": "【资料】\n[1] 论文题目应简明扼要，一般不超过25个字。\n【问题】论文题目有字数限制吗"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")

for tag, stop in (("with_stop", StoppingCriteriaList([_StopAfterCitation(tok)])), ("no_stop", None)):
    ts = []
    for _ in range(2):
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=120, stopping_criteria=stop,
                                 do_sample=False, repetition_penalty=1.08,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        ts.append(time.time() - t0)
    n = out.shape[1] - enc["input_ids"].shape[1]
    t = min(ts)
    print(f"{tag:10s} {t*1000:6.0f}ms  {n:3d} tok  -> {n/t:5.1f} tok/s")
