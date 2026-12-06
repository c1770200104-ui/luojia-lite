"""本地推理吞吐诊断：到底是算力不够，还是单步开销太大。"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from config import LOCAL_MODEL_DIR  # noqa: E402

print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("torch:", torch.__version__, "| capability:", torch.cuda.get_device_capability(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())

# 1) 纯算力基准：一个大 matmul
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(3):
    c = a @ b
torch.cuda.synchronize()
t0 = time.time()
for _ in range(20):
    c = a @ b
torch.cuda.synchronize()
dt = (time.time() - t0) / 20
print(f"matmul 4096^3: {dt*1000:.1f}ms -> {2*4096**3/dt/1e12:.1f} TFLOPS")

tok = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
msgs = [{"role": "user", "content": "论文题目有字数限制吗？请简短回答。"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")

for impl in ("eager", "sdpa"):
    model = AutoModelForCausalLM.from_pretrained(
        str(LOCAL_MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=impl)
    model.eval()
    print("  device:", next(model.parameters()).device, "| attn:", model.config._attn_implementation)
    with torch.no_grad():
        model.generate(**enc, max_new_tokens=8, do_sample=False,
                       pad_token_id=tok.pad_token_id or tok.eos_token_id)  # 预热
        ts = []
        for _ in range(3):
            t0 = time.time()
            out = model.generate(**enc, max_new_tokens=64, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
            ts.append(time.time() - t0)
    n = out.shape[1] - enc["input_ids"].shape[1]
    print(f"  {impl:5s}: {min(ts)*1000:5.0f}ms / {n} tok -> {n/min(ts):5.1f} tok/s")
    del model
    torch.cuda.empty_cache()
