"""模型后端：一个接口，两种实现。

后端 A：武大 MaaS（OpenAI 兼容）。qwen-flash 便宜，deepseek-flash 强。
后端 B：本地 HF 模型（Qwen3-0.6B ± LoRA），跑在自己那张 3060 上。

两者都要吐出同一个 Reply，尤其要吐出 **avg_logprob**——
级联的置信度闸门全靠它，拿不到这个数，整套"什么时候该升级"就是空话。
"""

import concurrent.futures
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from config import MAAS_BASE, MAAS_KEY, TIER1_MODEL, TIER2_MODEL

# 硬超时用的线程池。注意：**不能**用 with ThreadPoolExecutor()，
# 那样退出时会 join 掉卡死的线程，等于没超时；这里常驻、超时就丢下那个 future 不管。
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4)

REFUSAL_MARKS = ("我没有找到", "资料中没有", "未涉及", "无法回答", "不清楚", "没有相关信息", "建议咨询")

# markdown 图片：`![alt](url)`。模型会从资料里抄这个，整段没有信息量。
_MD_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")


@dataclass
class Reply:
    text: str
    model: str
    backend: str
    tok_in: int = 0
    tok_out: int = 0
    latency_ms: int = 0
    avg_logprob: float | None = None
    reasoning_tok: int = 0
    # 分摊到的 GPU 时间（毫秒）。批处理下 latency_ms 是"用户等多久"，
    # cost_ms 是"这次请求占了多少 GPU"，计费只能用后者。
    cost_ms: float | None = None
    raw: dict = field(default_factory=dict)

    @property
    def is_refusal(self) -> bool:
        head = self.text[:60]
        return any(m in head for m in REFUSAL_MARKS)


def clean_output(text: str) -> str:
    """裁掉小模型生成尾巴上的重复垃圾。

    现象：`出处：毕业论文设计（https://..._sj_.htm）!1!）` 然后开始复读，
    或者 `![](https://uc.whu.edu![](https://![](https://`。
    这不影响"答得对不对"，但会把延迟和字数拉爆，评分器也会被带偏。
    处理方式保守：只截断，不改写内容——改写就等于我在替模型答题。
    """
    t = (text or "").strip()
    orig = t
    # markdown 图片整段删掉，**不是**「截到 ![ 之前」。
    # 26 日修：模型有时把答案写成 `![](url)\n结论：…`，图片在第一个字符上，
    # 原来的 `t[:t.find("![")]` 直接切出空串，等于把正常答案也扔了。
    t = _MD_IMG.sub("", t).strip()
    if "![" in t:
        t = t[: t.find("![")]
    # 出处行之后的内容不是必须的，截到该行行尾
    i = t.find("出处")
    if i >= 0:
        j = t.find("\n", i)
        if j >= 0:
            t = t[:j]
    # 出处里只保留 URL 本体：URL 允许的字符之外一律视为垃圾
    k = t.rfind("http")
    if k >= 0:
        url_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/._~:%-?=&")
        end = k
        while end < len(t) and t[end] in url_chars:
            end += 1
        tail = t[end:]
        if tail:  # URL 被拦腰截断时，退回最近的路径分隔符，别留半截文件名
            cut = t.rfind("/", k, end)
            if cut > k + 8:
                end = cut + 1
        keep = "）" if tail.startswith("）") else (")" if tail.startswith(")") else "")
        t = t[:end] + keep
    t = t.strip()
    # 截断把内容清空了，退回原文。
    # 交白卷是最坏的结果：对评测是 0 分，对用户是「系统坏了」。
    return t or orig


class _StopAfterCitation:
    """生成到「出处」这一行结束就停。

    这不是投机：输出格式是固定的三段式，第四行开始都是废话。
    实测能省掉 30%-40% 的生成 token——**结构化输出可以让模型提前收敛**，
    这条比任何采样参数的调优都管用。

    26 日修了一个 bug：原来只看 `input_ids[0][-24:]`，那是**整个序列**的尾巴，
    包含了 prompt。而 prompt 里的检索资料本来就带「出处：…（http://…）」，
    所以生成第一个 token 时判据就成立，直接返回空答案——
    C 组串行有一题 len 0 就是这么来的，不是模型不会答。
    现在只 decode `prompt_len` 之后的生成段。

    批量下 transformers 是**整批一起停**（`stopping_criteria(...)` 返回一个 bool），
    所以这里用 `all()`：只有每条都写完出处行才收工；先写完的那几条靠
    `clean_output` 截断，文本和串行口径一致。
    """

    def __init__(self, tok, prompt_len: int = 0):
        self.tok = tok
        self.prompt_len = prompt_len

    def _done(self, seq) -> bool:
        if len(seq) <= self.prompt_len:  # 还没开始生成
            return False
        lo = max(self.prompt_len, len(seq) - 24)
        tail = self.tok.decode(seq[lo:], skip_special_tokens=True)
        i = tail.find("出处")
        return i >= 0 and ("\n" in tail[i:] or "）" in tail[i:])

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return all(self._done(row) for row in input_ids)


class MaasBackend:
    """武大 MaaS。两个踩过的坑写在代码里，别改坏：
    1. 它不认 enable_thinking，只认 chat_template_kwargs 里的同名参数；
       不关的话 qwen-flash 会先吐 40-60 个 reasoning token，"快"就没了。
    2. logprobs 要给 top_logprobs=1，给 0 会直接报错。
    """

    def __init__(self, model: str | None = None, thinking: bool = False):
        self.model = model or TIER1_MODEL
        self.thinking = thinking
        self.base = MAAS_BASE.rstrip("/")
        self.key = MAAS_KEY

    def _post(self, body, timeout):
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            raise RuntimeError(f"MaaS {e.code}: {detail}") from None

    def chat(self, messages, max_tokens=200, temperature=0.0, timeout=60) -> Reply:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": True,
            "top_logprobs": 1,
        }
        if not self.thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}

        # urlopen 的 timeout 只对**单次 socket 读**生效。上游"涓流"式卡死
        # （每 30 秒挤一个字节）时它永远不会触发，进程就那么挂着——
        # 25 日 09:12 的 E 组评测正是这么躺了 5 分钟不动，log 一行没涨。
        # 所以再加一道 wall-clock 硬超时。
        hard = max(timeout + 20, 80)
        t0 = time.time()
        fut = _POOL.submit(self._post, body, timeout)
        try:
            data = fut.result(timeout=hard)
        except concurrent.futures.TimeoutError:
            raise RuntimeError(f"MaaS 硬超时 {hard}s（上游卡死，已放弃等待）") from None
        latency = int((time.time() - t0) * 1000)

        ch = data["choices"][0]
        msg = ch.get("message", {})
        text = (msg.get("content") or "").strip()
        lp = ch.get("logprobs") or {}
        content = lp.get("content") or []
        lps = [c.get("logprob") for c in content if isinstance(c.get("logprob"), (int, float))]
        usage = data.get("usage", {})
        rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        return Reply(
            text=text,
            model=data.get("model", self.model),
            backend="maas",
            tok_in=usage.get("prompt_tokens", 0),
            tok_out=usage.get("completion_tokens", 0),
            latency_ms=latency,
            avg_logprob=round(sum(lps) / len(lps), 4) if lps else None,
            reasoning_tok=rt,
            raw={"finish_reason": ch.get("finish_reason")},
        )


class _SanitizeLogits:
    """把 NaN/Inf 的 logits 挡在 softmax 之前。

    为什么需要它：bf16 + 600 多个 token 的上下文时，attention score 会偶发溢出，
    整行 logits 变成 NaN。`argmax(NaN)` 在 PyTorch 里返回 **0**，
    于是模型开始输出 id=0 的 token 串成的乱码——而 `tok_out`、`latency`、
    `finish_reason` 全都正常，只有答案内容是垃圾。

    实测：同一 prompt 连跑 6 次，最多能出 5 种不同答案；其中一次第 0 步 logits
    与另一次的差值是 **27.9**（不是 1e-3 量级），argmax 从 106073 掉到 0。

    这里把 NaN/±Inf 换成 -1e4（近似禁止），正常 logits 一个都不动。
    """

    def __call__(self, input_ids, scores):
        import torch

        if torch.isfinite(scores).all():
            return scores
        return torch.nan_to_num(scores, nan=-1e4, posinf=-1e4, neginf=-1e4)


def _eos_ids(tok) -> list[int]:
    """把「模型可能吐出来的所有结束符」一次给全。

    26 日踩的坑：Qwen3 的 `tok.eos_token` 是 `<|im_end|>`（151645），
    但 `tok.pad_token` 是 `<|endoftext|>`（151643），而 `generate()` 默认只认
    config 里那**一个** eos。模型只要吐 151643，就不算结束，于是原地复读
    151643 直到 `max_new_tokens`——`skip_special_tokens=True` 一过滤，
    整条答案变成空字符串，评测里表现为「生成 116 个 token，答案是 0 字」。

    这种题在旧跑里是正常的，属于概率性触发（bf16 下不同批次调度会翻转）；
    批量路径同样中招，只是批内其他序列把它盖住了。
    """
    ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")}
    ids.discard(None)
    return sorted(i for i in ids if isinstance(i, int) and i >= 0)


class _GraphDecode:
    """把一个解码步整段捕成 CUDA graph，把 200 次内核启动压成 1 次。

    为什么值得这么麻烦：合并 LoRA 之后单步仍有 55ms，而这张卡 matmul 有 18.3 TFLOPS,
    算力远没吃满——时间花在"每个 token 发约 200 个小 kernel"的启动开销上（报告 8.1）。
    实测把「模型前向 + 重复惩罚 + argmax + log_softmax」整段捕获后：
    **batch=1 53.5 → 9.3ms/step（5.7×）、batch=8 49.5 → 20.7ms/step（2.4×）**
    （`tmp/try_graph_decode.py`，落盘 `eval/results/bench_graph.json`）。

    为什么 torch.compile 没用：`generate()` 的采样循环在 Python 里、逐 step 变 shape，
    捕获不进去，只有 1.06×（`tmp/try_compile.py`）。所以这里是手写的静态循环。

    三个必须保留的细节，改坏了结果会变：
      1. **重复惩罚**（`repetition_penalty=1.08`）——不做的话模型会复读到上限，
         这正是 25 日把准确率打到 46% 的那个坑。惩罚按 HF 的口径：
         对 prompt + 已生成 token 生效，正数除、负数乘。
      2. **NaN 清洗**——bf16 长上下文偶发 NaN logits，`argmax(NaN)` 返回 0（8.7）。
      3. **到「出处」行就停**——结构化输出能省 30~40% 的 token，不比任何采样参数调优差。
    """

    PENALTY = 1.08

    def __init__(self, model, max_cache_len: int):
        import torch
        from transformers import StaticCache

        self.model = model
        self.LMAX = max_cache_len
        self.cache = StaticCache(config=model.config, max_batch_size=1,
                                 max_cache_len=max_cache_len, device="cuda",
                                 dtype=torch.bfloat16)
        self.mask = torch.zeros((1, max_cache_len), dtype=torch.long, device="cuda")
        self.pos = torch.full((1,), 0, dtype=torch.long, device="cuda")
        self.x = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.pen = torch.ones((1, model.config.vocab_size), device="cuda", dtype=torch.float32)
        self.graph = None
        self.tokid = None
        self.logp = None

    def prefill(self, ids):
        """预填充走 eager（一次前向摊掉 444 个 token，本来就不慢），顺带算第 1 个 token。"""
        import torch

        self.L = int(ids.shape[1])
        self.mask.zero_()
        self.mask[0, :self.L] = 1
        self.pen.fill_(1.0)
        self.pen[0, torch.unique(ids)] = self.PENALTY
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=self.mask[:, :self.L],
                             past_key_values=self.cache,
                             cache_position=torch.arange(self.L, device="cuda"),
                             use_cache=True)
            lp = self._post(out.logits[:, -1].float())
        return lp.argmax(-1, keepdim=True), lp

    def _post(self, lg):
        import torch

        lg = torch.nan_to_num(lg, nan=-1e4, posinf=-1e4, neginf=-1e4)
        lg = torch.where(lg > 0, lg / self.pen, lg * self.pen)
        return torch.log_softmax(lg, dim=-1)

    def capture(self):
        """捕获「一个解码步」。捕获不会真的执行，所以 cache 仍停在 prefill 之后的状态。"""
        import torch

        # 热身要在另一条 stream 上、用另一份 cache——否则热身写脏真 cache 的位置。
        warm = _GraphDecode.__new__(_GraphDecode)
        warm.__dict__.update({k: v for k, v in self.__dict__.items()
                              if k in ("model", "LMAX", "pen")})
        from transformers import StaticCache
        warm.cache = StaticCache(config=self.model.config, max_batch_size=1,
                                 max_cache_len=self.LMAX, device="cuda", dtype=torch.bfloat16)
        wmask = self.mask.clone()
        wpos = torch.full((1,), self.L, dtype=torch.long, device="cuda")
        wx = self.x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                self.model(input_ids=wx, attention_mask=wmask, past_key_values=warm.cache,
                           cache_position=wpos, use_cache=True)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.pos.fill_(self.L)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                out = self.model(input_ids=self.x, attention_mask=self.mask,
                                 past_key_values=self.cache, cache_position=self.pos,
                                 use_cache=True)
                lp = self._post(out.logits[:, -1].float())
            self.tokid = lp.argmax(-1, keepdim=True)
            self.logp = lp.gather(1, self.tokid)
        self.graph = g

    def step(self, t: int):
        """推进一个 token：更新位置/掩码/输入，重放图。返回 (token_id, logprob)。"""
        import torch

        pos = self.L + t
        self.pos.fill_(pos)
        self.mask[0, pos] = 1
        self.graph.replay()
        tid = int(self.tokid.item())
        lp = float(self.logp.item())
        self.x.copy_(self.tokid)
        self.pen[0, tid] = self.PENALTY
        return tid, lp


class _GraphDecodeB:
    """`_GraphDecode` 的批量版：左填充后 B 条一起解码，整段捕成一张图。

    为什么批量更值得捕：单条版把 55ms 压到 9ms，但**批量的单步是 49ms、只摊到 8 个请求**，
    主机侧要发的内核数并没有变——真正的浪费在批量里一样存在。实测 49.5 → 20.7ms/step（2.4×）。

    左填充的语义要留住：`attention_mask` 前导 0 表示 pad，pad 位不参与注意力。
    cache 的写入下标对所有行是同一个 `cache_position`，所以每行的真实 token 都占用
    「pad 长度之后」的那段槽位——行与行之间错开，正是我们要的（它们本来就长短不一）。
    """

    PENALTY = 1.08

    def __init__(self, model, batch: int, max_cache_len: int):
        import torch
        from transformers import StaticCache

        self.model = model
        self.B = batch
        self.LMAX = max_cache_len
        self.cache = StaticCache(config=model.config, max_batch_size=batch,
                                 max_cache_len=max_cache_len, device="cuda",
                                 dtype=torch.bfloat16)
        self.mask = torch.zeros((batch, max_cache_len), dtype=torch.long, device="cuda")
        self.pos = torch.full((1,), 0, dtype=torch.long, device="cuda")
        self.x = torch.zeros((batch, 1), dtype=torch.long, device="cuda")
        self.pen = torch.ones((batch, model.config.vocab_size), device="cuda",
                              dtype=torch.float32)
        self.rows = torch.arange(batch, device="cuda")
        self.graph = None

    def prefill(self, enc):
        import torch

        self.L = int(enc["input_ids"].shape[1])
        self.mask.zero_()
        self.mask[:, :self.L] = enc["attention_mask"]
        self.pen.fill_(1.0)
        for i in range(self.B):
            self.pen[i, torch.unique(enc["input_ids"][i])] = self.PENALTY
        with torch.no_grad():
            out = self.model(input_ids=enc["input_ids"], attention_mask=self.mask[:, :self.L],
                             past_key_values=self.cache,
                             cache_position=torch.arange(self.L, device="cuda"),
                             use_cache=True)
            lp = self._post(out.logits[:, -1].float())
        return lp.argmax(-1, keepdim=True), lp

    def _post(self, lg):
        import torch

        lg = torch.nan_to_num(lg, nan=-1e4, posinf=-1e4, neginf=-1e4)
        lg = torch.where(lg > 0, lg / self.pen, lg * self.pen)
        return torch.log_softmax(lg, dim=-1)

    def capture(self):
        import torch
        from transformers import StaticCache

        warm = _GraphDecodeB.__new__(_GraphDecodeB)
        warm.model, warm.LMAX, warm.pen, warm.rows = self.model, self.LMAX, self.pen, self.rows
        warm.cache = StaticCache(config=self.model.config, max_batch_size=self.B,
                                 max_cache_len=self.LMAX, device="cuda", dtype=torch.bfloat16)
        wmask = self.mask.clone()
        wpos = torch.full((1,), self.L, dtype=torch.long, device="cuda")
        wx = self.x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                self.model(input_ids=wx, attention_mask=wmask, past_key_values=warm.cache,
                           cache_position=wpos, use_cache=True)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.pos.fill_(self.L)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                out = self.model(input_ids=self.x, attention_mask=self.mask,
                                 past_key_values=self.cache, cache_position=self.pos,
                                 use_cache=True)
                lp = self._post(out.logits[:, -1].float())
            self.tokid = lp.argmax(-1, keepdim=True)
            self.logp = lp.gather(1, self.tokid)
        self.graph = g

    def step(self, t: int):
        """推进一批一个 token。返回 (token_ids(list), logprobs(list))。

        2 日试过把这里改成「不在每步回读 GPU，先写显存缓冲、每 4 步 drain 一次」，
        理由看起来充分：每步两次 `.tolist()` 各带一次同步，而 WDDM 下同步很贵。
        **实测没用：2842ms → 2824ms（0.6%，在噪声里）**。所以回退了这一版——
        39ms/步是 GPU 真在算（或者真在等内核），不是主机在等回读。
        改回去的另一个理由：改的时候 `out[:, t]` 和 `out[:, 0]=prefill` 撞了下标，
        少写一格又多读一格，靠 clean_output 截断才没在答案里露出来。
        **零收益的改动不值得背这个风险。**
        """
        pos = self.L + t
        self.pos.fill_(pos)
        self.mask[:, pos] = 1
        self.graph.replay()
        tids = self.tokid.squeeze(1).tolist()
        lps = self.logp.squeeze(1).tolist()
        self.x.copy_(self.tokid)
        self.pen[self.rows, self.tokid.squeeze(1)] = self.PENALTY
        return tids, lps


class LocalBackend:
    """本地 Qwen3-0.6B，可选挂 LoRA。bf16，不量化——
    6G 显存跑 0.6B 全精度 LoRA 是够的，量化反而多一个不确定性。"""

    _cache = {}

    def __init__(self, adapter: str | None = None, name: str | None = None):
        self.adapter = str(adapter) if adapter else None
        self.name = name or ("local-sft" if adapter else "local-base")
        # CUDA graph 单条解码（见 `_GraphDecode`）。默认开；在捕获不支持的机器上会自动降级一次并关掉。
        # 环境变量 `GRAPH_DECODE=0` 可以强制走 generate()，用于对照。
        from config import GRAPH_DECODE, GRAPH_DECODE_BATCH

        self.graph = bool(GRAPH_DECODE)
        # 批量那条路另有一个开关，默认关（理由见 config：只快 1.23×，却要重跑全部主表）
        self.graph_batch = bool(GRAPH_DECODE_BATCH)

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from config import LOCAL_MODEL_DIR

        key = (str(LOCAL_MODEL_DIR), self.adapter)
        if key in self._cache:
            return self._cache[key]
        tok = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
        model = AutoModelForCausalLM.from_pretrained(
            str(LOCAL_MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda"
        )
        if self.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter)
            # 把 LoRA 合进基座权重（W + BA），不要留在外面。
            #
            # 这一步不是"优化技巧"，是**这张卡上的必需动作**：PeftModel 在线时，
            # 每个 Linear 都要额外做一次低秩 matmul 再加回输出，kernel 数差不多翻倍。
            # 而 0.6B 在 WDDM 下每个 token 本来就要发约 200 个小 kernel、时间几乎全花在
            # 启动开销上（见报告 8.1），多一倍 kernel 就是多一倍等待。
            # 实测：104ms/token -> 56ms/token（1.8×），batch=8 下的端到端也跟着降。
            #
            # 数学上等价，数值上不完全等价：合并先在 fp32 里算 W+BA 再转 bf16，
            # 和"bf16 基座 + bf16 delta 分别算再相加"的舍入不同，
            # 贪心解码会在个别题上分叉。所以换到合并之后，历史评测数字要重跑一遍才对得上
            # （见自查报告 M33）。
            model = model.merge_and_unload()
        model.eval()
        # 加载后先跑一次「接近真实长度」的前向。
        #
        # 不做这一步的话，**同一输入的前几次调用结果会不一样**：
        # 实测同一个 prompt 连跑 4 次，第 1 次的 logits 和后面差 0.4（绝对值），
        # 而这点差足以让贪心解码在第 30 个 token 附近分叉到完全不同的答案。
        # 原因不是我们的代码：cuBLAS 会在头几次同 shape 调用里试不同 kernel/切分策略，
        # 定下来之后就是确定的（实测稳定后连跑 8 次逐位相同）。
        #
        # 512 是历史值。这里**只热了 prefill**（一次 512 token 的前向），
        # 原来那句「warm 到 512 能覆盖 decode 段的主要 kernel」是错的——
        # prefill 是 (1,512) 的大 GEMM，decode 是 (1,1) 的 GEMV，两种 shape 的 kernel
        # 各挑各的，热一个不等于热另一个。27 日深夜那道翻面的题，就落在这段没热的区间里。
        with torch.no_grad():
            dummy = torch.ones((1, 512), dtype=torch.long, device="cuda")
            model(input_ids=dummy, attention_mask=torch.ones_like(dummy))

            # 上面那次只热了 **prefill**，没热 **decode**（(1,1) 那一步）。补两步真解码。
            #
            # 但先说清楚：**这两步没有证明能修好 8.7 那个「连跑两次有题翻面」。**
            # 27 日深夜实测（同一份权重、同一批 60 题、每支新进程跑两遍）：
            #   不热身：59/60（第 33 题第一遍 60 token、第二遍 61 token，差一个空格）、
            #           另一次 60/60
            #   热身后：60/60
            #   图解码：60/60
            # 五支进程 300 对比较里只有 1 次不一致，且那一次是一道 top1-top2 只差
            # 0.116 nats 的接近平局。**热身与不热身分不出差别**——样本不够，翻不翻是概率事件。
            # 所以留着它只当卫生习惯：decode 和 prefill 是两套 kernel，热一个不等于热另一个，
            # 这点是确定的；但别把 8.7 标成「已修」。证据与边界见自查报告 M40。
            # 代价 0.15 秒，一次加载只付一次；700 是因为评测 prompt 大多 600~750 token。
            #
            # `WARM_DECODE=0` 可以关掉，用于对照。注意它**复现不出「一定翻面」**：
            # 不热身的两支进程里只有一支翻了一道。见 `tmp/determinism.py`。平时不要关。
            if os.getenv("WARM_DECODE", "1") != "0":
                dummy2 = torch.ones((1, 700), dtype=torch.long, device="cuda")
                model.generate(input_ids=dummy2, attention_mask=torch.ones_like(dummy2),
                               max_new_tokens=2, do_sample=False,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
        self._cache[key] = (tok, model)
        return tok, model

    def chat(self, messages, max_tokens=180, temperature=0.0, timeout=60) -> Reply:
        """单条贪心解码。max_tokens 默认值和 batch_chat 对齐——
        两条路径默认值不一样（200 / 180）时，同一个模型会答出两种长度的答案，
        串行和批量的指标就没法互相解释了。

        `graph=True` 时走 CUDA graph 那条路（见 `_GraphDecode`）：单步 55ms → 9ms。
        只在贪心（temperature=0）下可用；采样还是要回 `generate()`。
        """
        import torch

        tok, model = self._load()
        text_in = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = tok(text_in, return_tensors="pt", add_special_tokens=False).to("cuda")
        if self.graph and temperature <= 0:
            try:
                return self._chat_graph(tok, model, enc, max_tokens)
            except Exception as e:  # noqa: BLE001
                # 图捕获在别人的机器上可能不支持（驱动/显卡不同）。
                # **不要吞掉错误**：留一行日志、降级到 generate()，别让线上静默变慢。
                print(f"[warn] CUDA graph 解码不可用，降级到 generate(): {type(e).__name__}: {e}")
                self.graph = False
        t0 = time.time()
        try:
            from transformers import LogitsProcessorList, StoppingCriteriaList

            stop = StoppingCriteriaList([_StopAfterCitation(tok, enc["input_ids"].shape[1])])
            lps_proc = LogitsProcessorList([_SanitizeLogits()])
        except Exception:
            stop, lps_proc = None, None
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                stopping_criteria=stop,
                logits_processor=lps_proc,
                do_sample=temperature > 0,
                temperature=temperature or None,
                top_k=None,
                top_p=None,
                # 小模型会陷进重复循环：URL 后面接 "_sj_.htm）!1!）" 一直复读到 max_new_tokens。
                # 上一版评测就是被这个坑拖死的（C 组准确率被压到 46%）。
                # 两道保险：repetition_penalty 抑制 + 生成后按「出处」行截断。
                # 注意：曾经加过 no_repeat_ngram_size=6，结果模型为了不重复 6-gram
                # 开始用「...」省略正文（"分图号（a）、（b）、... 位于分图下"），
                # 质量掉得比复读还厉害，已移除。
                repetition_penalty=1.08,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
                eos_token_id=_eos_ids(tok),
            )
        latency = int((time.time() - t0) * 1000)
        gen = out.sequences[0][enc["input_ids"].shape[1]:]
        text = clean_output(tok.decode(gen, skip_special_tokens=True))
        if not text.strip() and len(gen) > 0:
            # 生成了一堆 token 却一个字都没有 = 全是 special token。
            # 不静默交白卷：至少把原始 token 数记进 raw，便于事后定位；
            # 同时不过滤 special 再 decode 一次，能看清它到底在复读什么。
            text = clean_output(tok.decode(gen, skip_special_tokens=False))

        # 自己算 avg logprob：和 OpenAI 的 logprobs 口径对齐（对生成 token 取均值）
        lps = []
        if out.scores:
            for step, scores in enumerate(out.scores):
                if step >= len(gen):
                    break
                logp = torch.log_softmax(scores[0].float(), dim=-1)
                lps.append(logp[gen[step]].item())
        avg = round(sum(lps) / len(lps), 4) if lps else None
        return Reply(
            text=text,
            model=self.name,
            backend="local",
            tok_in=int(enc["input_ids"].shape[1]),
            tok_out=int(len(gen)),
            latency_ms=latency,
            avg_logprob=avg,
        )

    def _chat_graph(self, tok, model, enc, max_tokens):
        """CUDA graph 版单条解码。语义必须和 `generate()` 那条路逐位一致才能替换：
        同一个 prompt 两条路的输出做过对比（`tmp/check_graph_equiv.py`）。
        """
        import torch

        t0 = time.time()
        L = int(enc["input_ids"].shape[1])
        dec = _GraphDecode(model, L + max_tokens + 8)
        nxt, lp = dec.prefill(enc["input_ids"])
        # prefill 顺带产出的**第一个 token** 必须自己记下来。
        # 第一版漏了这一步：循环里的第 1 次 replay 消费它、吐出第 2 个，
        # 于是每条答案都少了开头那个 token（"结论"），tok 数少 1、判分全错。
        # 这种错不会报异常、也不会崩，只有逐条对文本才看得见——和 11 号坑同一类。
        ids_out, lps = [], []
        first = int(nxt.item())
        dec.x.copy_(nxt)
        if first not in _eos_ids(tok):
            ids_out.append(first)
            lps.append(float(lp.gather(1, nxt).item()))
        dec.capture()

        for t in range(max(0, max_tokens - 1)):
            tid, v = dec.step(t)
            if tid in _eos_ids(tok):
                break
            ids_out.append(tid)
            lps.append(v)
            # 到「出处」行就收工：比跑满 max_tokens 省 30~40% 的 token。
            # 判据和 `_StopAfterCitation` 一致，只是这里没有 input_ids 可用，用生成段自己拼。
            if t >= 8 and t % 2 == 0:
                tail = tok.decode(ids_out[-24:], skip_special_tokens=True)
                i = tail.find("出处")
                if i >= 0 and ("\n" in tail[i:] or "）" in tail[i:]):
                    break
        latency = int((time.time() - t0) * 1000)
        gen = torch.tensor(ids_out, dtype=torch.long, device="cuda")
        text = clean_output(tok.decode(gen, skip_special_tokens=True)) if len(ids_out) else ""
        if not text.strip() and len(ids_out):
            text = clean_output(tok.decode(gen, skip_special_tokens=False))
        avg = round(sum(lps) / len(lps), 4) if lps else None
        return Reply(text=text, model=self.name, backend="local",
                     tok_in=L, tok_out=len(ids_out), latency_ms=latency, avg_logprob=avg)

    # ------------------------------------------------------------------ 批处理
    def _batch_graph(self, tok, model, enc, max_tokens):
        """CUDA graph 版批量解码。语义与 `generate()` 那条路对齐：
        整批同停（先写完的靠 clean_output 截断）、logprob 取施加惩罚后的分布。
        """
        import torch

        t0 = time.time()
        B = int(enc["input_ids"].shape[0])
        L = int(enc["input_ids"].shape[1])
        dec = _GraphDecodeB(model, B, L + max_tokens + 8)
        nxt, lp = dec.prefill(enc)
        # 第一个 token（prefill 顺带产出）要自己记——和单条版同一个坑。
        tids = nxt.squeeze(1).tolist()
        lps = lp.gather(1, nxt).squeeze(1).tolist()
        dec.x.copy_(nxt)
        dec.capture()

        eos = set(_eos_ids(tok))
        out_ids = [[t] if t not in eos else [] for t in tids]
        out_lps = [[v] if t not in eos else [] for t, v in zip(tids, lps)]

        for t in range(max(0, max_tokens - 1)):
            tids, lps = dec.step(t)
            for i in range(B):
                if out_ids[i] and out_ids[i][-1] in eos:
                    continue  # 这条已经停了，图还在替它跑，但结果丢掉
                if tids[i] in eos:
                    out_ids[i].append(tids[i])
                    continue
                out_ids[i].append(tids[i])
                out_lps[i].append(lps[i])
            # 整批都「生成完了」才收工。判据要包含**已经吐 eos 的行**——
            # 第一版只看「出处」行，而拒答题结尾是「出处：无」（没有右括号、也没有换行），
            # 于是那一行永远不算完，整批白跑满 180 步（实测 7.9s vs 5.0s）。
            # 这是 `_StopAfterCitation` 在批量下的一个盲点：它只看文本，不看 eos。
            if t >= 8 and t % 4 == 0:
                done = True
                for i in range(B):
                    if out_ids[i] and out_ids[i][-1] in eos:
                        continue
                    tail = tok.decode([x for x in out_ids[i][-24:] if x not in eos],
                                      skip_special_tokens=True)
                    j = tail.find("出处")
                    if not (j >= 0 and ("\n" in tail[j:] or "）" in tail[j:])):
                        done = False
                        break
                if done:
                    break

        wall_ms = int((time.time() - t0) * 1000)
        share_ms = wall_ms / max(1, B)
        replies = []
        for i in range(B):
            ids = [x for x in out_ids[i] if x not in eos]
            gen = torch.tensor(ids, dtype=torch.long, device="cuda") if ids else None
            text = clean_output(tok.decode(gen, skip_special_tokens=True)) if ids else ""
            if not text.strip() and ids:
                text = clean_output(tok.decode(gen, skip_special_tokens=False))
            n_real = int(enc["attention_mask"][i].sum())
            vals = out_lps[i]
            replies.append(Reply(
                text=text, model=self.name, backend="local",
                tok_in=n_real, tok_out=len(ids), latency_ms=wall_ms,
                avg_logprob=round(sum(vals) / len(vals), 4) if vals else None,
                cost_ms=round(share_ms, 2),
            ))
        return replies

    def batch_chat(self, batch, max_tokens=180, need_logprob=True) -> list[Reply]:
        """批量贪心解码。这是把 20 tok/s 拉回可用区间的唯一办法。

        为什么单写一个方法：batch=1 时 0.6B 生成一个 token 要发约 200 个小 GEMM，
        Windows WDDM 下每次 launch 约 0.2ms，时间全花在启动上、算力单元在空转。
        实测 batch 1→16 单步耗时几乎不变（48.7→45.2ms），吞吐 20.5→353.9 tok/s。

        两个必须分开记的量：
        - `latency_ms`：用户等多久。批处理下 8 个人一起等，**不会变快**。
        - `cost_ms`   ：这次请求分摊到多少 GPU 时间 = 整批耗时 / 批大小，**这才是钱**。
        把这两个混成一个字段，成本会算成 8 倍——这正是主表之前"本地比 API 贵"的另一半原因。
        """
        import torch

        tok, model = self._load()
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for m in batch]
        # 左填充：decoder-only 模型必须保证"最后一个位置"是真实 token
        tok.pad_token = tok.pad_token or tok.eos_token
        tok.padding_side = "left"
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

        if self.graph and self.graph_batch:
            try:
                return self._batch_graph(tok, model, enc, max_tokens)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] CUDA graph 批量解码不可用，降级到 generate(): {type(e).__name__}: {e}")
                self.graph = False

        t0 = time.time()
        # 和 chat() 用同一个停止判据。批量下是整批同停，先写完的靠 clean_output 截断，
        # 这样两条解码路径产出的文本才是同一套规则，指标才可比。
        try:
            from transformers import LogitsProcessorList, StoppingCriteriaList

            stop = StoppingCriteriaList([_StopAfterCitation(tok, enc["input_ids"].shape[1])])
            lps_proc = LogitsProcessorList([_SanitizeLogits()])
        except Exception:
            stop, lps_proc = None, None
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=False,
                stopping_criteria=stop,
                logits_processor=lps_proc,
                repetition_penalty=1.08,
                pad_token_id=tok.pad_token_id,
                eos_token_id=_eos_ids(tok),
                # 置信度必须取「生成时真正用的那个分布」。
                # 一开始图省事，生成完再做一次 teacher-forcing 前向算 logprob，
                # 结果是**没施加 repetition_penalty 的原始分布**，置信度系统性偏高约 0.2，
                # 导致 -0.55 的闸门在批量口径下几乎不触发（升级率 6.7% → 0%）。
                output_scores=True,
                return_dict_in_generate=True,
            )
        wall_ms = int((time.time() - t0) * 1000)
        share_ms = wall_ms / max(1, len(batch))

        prompt_len = enc["input_ids"].shape[1]
        gen = out.sequences[:, prompt_len:]
        scores = out.scores or ()
        eos_set = set(_eos_ids(tok))
        replies = []
        for i in range(len(batch)):
            ids = []
            for t in gen[i].tolist():
                if t in eos_set:
                    break
                ids.append(t)
            text = clean_output(tok.decode(ids, skip_special_tokens=True))
            if not text.strip() and ids:
                text = clean_output(tok.decode(ids, skip_special_tokens=False))
            n_real = int(enc["attention_mask"][i].sum())
            lp = None
            if need_logprob and ids:
                lps = []
                for step in range(min(len(ids), len(scores))):
                    logp = torch.log_softmax(scores[step][i].float(), dim=-1)
                    lps.append(logp[gen[i][step]].item())
                lp = round(sum(lps) / len(lps), 4) if lps else None
            replies.append(Reply(
                text=text, model=self.name, backend="local",
                tok_in=n_real, tok_out=len(ids), latency_ms=wall_ms,
                avg_logprob=lp, cost_ms=round(share_ms, 2),
            ))
        del out, scores
        return replies


def build_backend(spec: str):
    """spec 形如 'maas:qwen-flash' / 'maas:deepseek-flash' / 'local:base' / 'local:sft' / 'local:dpo'。

    统一入口的意义：路由层不关心一级到底是 API 还是本地权重，
    这样"小模型换掉"这件事只需要改一行字符串。
    """
    from config import DPO_ADAPTER, SFT_ADAPTER

    kind, _, arg = spec.partition(":")
    if kind == "maas":
        return MaasBackend(arg or TIER1_MODEL)
    if kind == "local":
        if arg == "sft":
            return LocalBackend(SFT_ADAPTER, "Qwen3-0.6B+SFT")
        if arg == "dpo":
            return LocalBackend(DPO_ADAPTER, "Qwen3-0.6B+SFT+DPO")
        return LocalBackend(None, "Qwen3-0.6B")
    raise ValueError(f"未知后端 {spec}")


if __name__ == "__main__":
    msgs = [{"role": "user", "content": "只回答两个字：在线"}]
    for spec in ("maas:qwen-flash", "maas:deepseek-flash"):
        try:
            r = build_backend(spec).chat(msgs)
            print(spec, "->", repr(r.text[:30]), r.latency_ms, "ms", "logp", r.avg_logprob, "reason", r.reasoning_tok)
        except Exception as e:
            print(spec, "FAILED", e)
