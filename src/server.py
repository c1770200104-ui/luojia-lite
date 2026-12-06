"""HTTP 服务：聊天页 + 仪表盘 + 两个接口。

三道闸（公开链接最怕被转发到群里刷额度）：
1. 单 IP 每分钟 20 次、两次请求间隔 ≥1.5 秒
2. 全站每日 800 次
3. 问题长度 ≤200 字、请求体 ≤4KB

另外：Key 只在服务端读，不写进任何前端文件，静态文件走白名单。

**26 日改：把「单卡串行」换成了微批队列。**
原来这里是一把全局锁（注释写的是"单卡串行，并发反而更慢"），那是批处理之前的事实。
批处理落地后，串行才是慢的那个：0.6B 在 WDDM 上单条 20 tok/s，8 路一起跑只多花 5%。
所以改成「请求进队列 → 凑够 8 条或等 150ms → 一起推」。
单人来问会多等最多 150ms，但每个请求分摊的 GPU 时间降到 1/8——
报告里"batch=8，线上就是这么跑的"这句话，现在才是真的。
"""

import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import MAX_QCHARS, PORT, SFT_ADAPTER, TIER2_MODEL  # noqa: E402
from meter import Meter  # noqa: E402
from router import Cascade  # noqa: E402

WEB = Path(__file__).resolve().parent.parent / "web"
STATE = {"cascade": None, "lock": threading.Lock()}
LIMITS = {"per_min": 20, "min_gap": 1.5, "daily": 800}
_buckets: dict[str, list] = {}
_day = {"date": "", "n": 0}

# 微批参数：窗口太短攒不到批，太长单人要等。150ms / 8 条是折中。
BATCH = {"queue": queue.Queue(), "size": 8, "window": 0.15, "thread": None}


def get_cascade():
    # 加锁的原因很具体：27 日写 bench_arrival.py 时，`start_worker()` 里的线程和主线程
    # 几乎同时调到这里，两边都看到 None，于是**各建了一个 Cascade**——日志里两行 [init]，
    # 6GB 的卡上等于把权重加载了两遍。生产路径靠 main() 里先 init 再起线程的顺序躲过了，
    # 但那是"靠调用顺序"，不是"靠代码正确"。
    with STATE["lock"]:
        if STATE["cascade"] is None:
            # 一级默认用自己训的 SFT 模型；没有 adapter 就退回平台小模型
            t1 = "local:sft" if Path(SFT_ADAPTER, "adapter_model.safetensors").exists() else "maas:qwen-flash"
            STATE["cascade"] = Cascade(tier1=t1, tier2=f"maas:{TIER2_MODEL}")
            print(f"[init] tier1={t1} tier2={TIER2_MODEL}")
        return STATE["cascade"]


def _batch_worker():
    """唯一的推理线程：攒批 → 一起推 → 逐个唤醒等待的请求。"""
    casc = get_cascade()
    while True:
        first = BATCH["queue"].get()
        if first is None:
            return
        items = [first]
        deadline = time.time() + BATCH["window"]
        while len(items) < BATCH["size"]:
            remain = deadline - time.time()
            if remain <= 0:
                break
            try:
                items.append(BATCH["queue"].get(timeout=remain))
            except queue.Empty:
                break
        qs = [q for q, _ in items]
        try:
            # 凑不满 6 条就**逐条**跑，不要硬批。
            #
            # 27 日晚上加了 CUDA graph 之后这条边界变了：单条 1.2s，而 8 条一起仍是 4.9s
            # （`eval/results/bench_arrival.json`）。所以 2~4 个人同时到达时，
            # 批着跑要大家等 4.3s；逐条跑则是 1.2/2.4/3.6s，**前 3 个人都更快**。
            # 批量的收益（8 条摊一堵墙）只有在人真的多、且大家愿意一起等的时候才存在。
            # 阈值 5 是实测断点：5 条批着 4.5s vs 逐条 5.0s，才刚过盈亏线。
            if len(qs) < 5:
                res = [casc.answer(q) for q in qs]
            else:
                res = casc.answer_many(qs, batch_size=BATCH["size"])
        except Exception as e:  # 整批失败不该带走所有人
            for _, fut in items:
                fut["err"] = e
                fut["evt"].set()
            continue
        for (_, fut), r in zip(items, res):
            fut["res"] = r
            fut["evt"].set()


def start_worker():
    if BATCH["thread"] is None:
        t = threading.Thread(target=_batch_worker, daemon=True, name="batch-worker")
        t.start()
        BATCH["thread"] = t
        print(f"[init] 微批队列 size={BATCH['size']} window={int(BATCH['window'] * 1000)}ms")


def submit(q: str, timeout: float = 120.0):
    """把请求丢进队列，等它被处理完。"""
    fut = {"evt": threading.Event(), "res": None, "err": None}
    BATCH["queue"].put((q, fut))
    if not fut["evt"].wait(timeout=timeout):
        raise TimeoutError("排队超时")
    if fut["err"]:
        raise fut["err"]
    return fut["res"]



def allowed(ip: str):
    now = time.time()
    day = time.strftime("%Y-%m-%d")
    if _day["date"] != day:
        _day.update(date=day, n=0)
    if _day["n"] >= LIMITS["daily"]:
        return False, "今日全站额度已用完（800 次），请明天再来"
    ts = [t for t in _buckets.get(ip, []) if now - t < 60]
    if ts and now - ts[-1] < LIMITS["min_gap"]:
        return False, "提问太快了，间隔至少 1.5 秒"
    if len(ts) >= LIMITS["per_min"]:
        return False, "本机每分钟最多 20 次"
    ts.append(now)
    _buckets[ip] = ts
    _day["n"] += 1
    return True, ""


class Handler(BaseHTTPRequestHandler):
    server_version = "luojia-lite/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        raw = body if isinstance(body, bytes) else str(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html", "/dashboard"):
            html = WEB / ("dashboard.html" if path == "/dashboard" else "index.html")
            if not html.exists():
                return self._send(404, "web 文件缺失", "text/plain; charset=utf-8")
            return self._send(200, html.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/stats":
            m = get_cascade().meter
            return self._json({"stats": m.stats(), "recent": m.rows[-20:]})
        if path == "/api/curve":
            # 阈值扫描结果由 eval/sweep.py 产出，前端只读不算。
            # 顺序 = 与线上权重同源的那份优先：仪表盘上画的线必须和正在跑的模型对得上，
            # 否则「-0.15 处 ¥0.42」会和仪表盘实测的成本打架（M29 的同一个坑）。
            base = Path(__file__).resolve().parent.parent / "eval" / "results"
            f = base / "curve_b8n203v4.json"
            if not f.exists():
                f = base / "curve_b8n203.json"
            if not f.exists():
                f = base / "curve_b8.json"
            if not f.exists():
                f = base / "curve.json"
            if not f.exists():
                return self._json({"error": "还没跑 sweep.py"}, 404)
            data = json.loads(f.read_text(encoding="utf-8"))
            data.pop("points", None)
            return self._json(data)
        if path == "/healthz":
            return self._json({"ok": True, "tier1": get_cascade().tier1_spec})
        return self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path.split("?")[0] != "/api/chat":
            return self._send(404, "not found", "text/plain; charset=utf-8")
        n = int(self.headers.get("Content-Length", 0))
        if n > 4096:
            return self._json({"error": "请求过大"}, 413)
        try:
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return self._json({"error": "请求格式错误"}, 400)
        q = (payload.get("q") or "").strip()
        if not q:
            return self._json({"error": "问题为空"}, 400)
        if len(q) > MAX_QCHARS:
            return self._json({"error": f"问题最长 {MAX_QCHARS} 字"}, 400)

        ip = self.client_address[0]
        ok, why = allowed(ip)
        if not ok:
            return self._json({"error": why}, 429)
        try:
            r = submit(q)  # 进微批队列；攒满 8 条或等 150ms 后一起推
        except TimeoutError:
            return self._json({"error": "排队超时，请重试"}, 504)
        except Exception as e:
            return self._json({"error": f"服务异常：{e}"}, 500)
        return self._json(r)


def main():
    port = PORT
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    get_cascade()
    start_worker()
    # 端口占用时重试：发布环境里旧进程还没退，bind 会直接抛异常把服务打死
    for attempt in range(8):
        try:
            srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
            break
        except OSError as e:
            print(f"端口 {port} 占用中（{e}），2 秒后重试 {attempt+1}/8")
            time.sleep(2)
    else:
        print("端口一直起不来，放弃")
        return
    print(f"serving on http://127.0.0.1:{port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
