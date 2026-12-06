"""测"并发到达"下的真实单请求延迟——离线主表那个 10s 到底是不是用户感受到的。

为什么必须测：报告主表的 P50（C 组 10.2s）是**静态批**跑出来的——`eval/run.py`
把 203 题按 8 条一组硬切，每组都必然凑满 8 条。但线上 `server.py` 是**微批队列**：
凑够 8 条或等 150ms 就推。所以单人独问时批里只有 1 条，延迟应该接近串行那档；
只有高峰期同时来 8 个人，才会退化成主表那个数。

不测就写"批处理让每个人多等"，等于把测试工装的代价算到产品头上。

用法：python eval/bench_arrival.py
"""

import json
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import server  # noqa: E402
from cache import Cache
from config import SFT_ADAPTER  # noqa: E402

QS = [json.loads(l)["q"]
      for l in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

# 两个必须做的隔离措施，否则测出来的是缓存不是推理：
# 1) 关掉语义缓存（下面 main 里替换 cascade.cache）——第一次跑没关，k=1 只花 155ms、
#    答案 198 字，那不是"快"，是脚本异常退出前问过同一句，直接从缓存回了。
# 2) 每轮换新题（next_q）——同一句问第二遍必然命中。
# 缓存命中和"模型算得多快"是两个正交的量，混在一起测出来的延迟没有意义。
_CURSOR = {"i": 0}


def next_q():
    i = _CURSOR["i"]
    _CURSOR["i"] = i + 1
    return QS[i % len(QS)]


def run_one_round(k):
    """k 个线程同时 submit，记录各自的端到端耗时。"""
    lat, errs, texts, hits = [], [], [], []

    def worker(q):
        t0 = time.time()
        try:
            r = server.submit(q)
            lat.append((time.time() - t0) * 1000)
            # submit 返回的是给前端用的 dict，不是 Response 对象
            texts.append(len(r.get("answer") or ""))
            hits.append(bool(r.get("cache_hit")))
        except Exception as e:  # 整批失败会同时抛给所有人
            errs.append(str(e)[:120])

    ths = [threading.Thread(target=worker, args=(next_q(),)) for _ in range(k)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = (time.time() - t0) * 1000
    if errs:
        raise RuntimeError(f"k={k} 有 {len(errs)} 条失败：{errs[0]}")
    if any(hits):
        raise RuntimeError(f"k={k} 里有 {sum(hits)} 条撞了缓存——隔离没生效，本次数据不可用")
    return {"k": k, "wall": wall, "lat": lat, "chars": texts}


def main():
    t0 = time.time()
    server.start_worker()
    print(f"启动微批队列（size={server.BATCH['size']} window={server.BATCH['window'] * 1000:.0f}ms）")
    # 关缓存：不关的话重复提问 155ms 就返回，测的是字典查找不是 GPU。
    # 要改的是**队列线程正在用的那个** Cascade——所以等 STATE 里那个建好再改；
    # 自己 new 一个改它的 cache 是无效的（线程用的是 STATE 里那个）。
    while server.STATE["cascade"] is None:
        time.sleep(0.05)
    server.STATE["cascade"].cache = Cache(path=None, enabled=False)
    # 预热：第一次调用要加载 adapter + 编译 kernel，别算进延迟
    t = time.time()
    server.submit("只回答两个字：在线")
    print(f"预热完成 {time.time() - t:.1f}s（含加载权重）\n")

    print(f"{'同时到达':>8}{'整轮耗时':>10}{'单请求中位':>12}{'最快':>8}{'最慢':>8}{'答案均长':>9}")
    rows = []
    for k in (1, 2, 4, 8, 16):
        r = run_one_round(k)
        med = statistics.median(r["lat"])
        rows.append((k, r, med))
        print(f"{k:>8}{r['wall']:>9.0f}ms{med:>10.0f}ms"
              f"{min(r['lat']):>7.0f}ms{max(r['lat']):>7.0f}ms"
              f"{sum(r['chars']) / len(r['chars']):>8.0f}字")
        time.sleep(1.0)

    print("\n读法：")
    print("  · k=1 是「一个人来问」的真实体验；k=8 才是主表那个静态批口径。")
    print("  · 两者之比就是微批队列替用户省下等待的比例；同时到达越多，越接近离线主表。")
    print(f"\n总耗时 {time.time() - t0:.1f}s")

    # 落一份结果，报告 6.1c 直接读它。
    # 这三个数（单人 / 8 人 / 16 人）在报告里是写死的字符串写了三轮，
    # 每次换权重都要人肉去改——和 M29 是同一类毛病，这里一并断掉。
    out = {"median_ms": {str(k): round(med) for k, _r, med in rows},
           "wall_ms": {str(k): round(r["wall"]) for k, r, _m in rows},
           "chars": {str(k): round(sum(r["chars"]) / len(r["chars"])) for k, r, _m in rows},
           "batch": server.BATCH["size"], "window_ms": round(server.BATCH["window"] * 1000),
           "adapter": str(SFT_ADAPTER.name), "note": "关缓存、每轮换新题"}
    (Path(__file__).resolve().parent / "results" / "bench_arrival.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  -> eval/results/bench_arrival.json")


if __name__ == "__main__":
    main()
