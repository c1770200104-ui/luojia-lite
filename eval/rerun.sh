#!/bin/sh
# 断点续跑外壳：本机 WDDM 下 CUDA 会随机崩，崩一次就把整组结果作废太亏。
# 用法：sh rerun.sh E 60 [批大小] [额外参数...]
#   例：sh rerun.sh D 60 8    -> 输出 detail_D_b8.json
#       sh rerun.sh C 60 8 --tag topk3 -> 输出 detail_C_b8_topk3.json
#
# run.py 现在遇到 CUDA 致命错误会 SystemExit(3) 且**不写断点**，
# 所以这个循环每轮都是从最后一个好点接着跑，不会把错误文本当成已完成。
cd "$(dirname "$0")" || exit 1
GROUP="$1"
LIMIT="${2:-60}"
BATCH="${3:-1}"
shift 3 2>/dev/null || shift $#
EXTRA="$*"
PY=../.venv/Scripts/python.exe
TAG=""
[ "$BATCH" -gt 1 ] && TAG="_b$BATCH"
# 断点文件名必须和 run.py 的 _suffix 一致（批大小 + tag），否则崩溃后循环以为跑完了
prev=""
for a in $EXTRA; do
  # 注意必须写 ${TAG}_ 而不是 $TAG_——下划线是合法的变量名字符，
  # $TAG_$a 会被 shell 解析成「变量 TAG_ 的值 + $a」，静默变成 topk3
  if [ "$prev" = "--tag" ]; then TAG="${TAG}_$a"; fi
  prev="$a"
done

for k in $(seq 1 30); do
  echo "===== 第 $k 次尝试 $(date +%H:%M:%S)"
  $PY run.py --groups "$GROUP" --limit "$LIMIT" --batch "$BATCH" $EXTRA
  RC=$?
  # 3 = CUDA context 崩了，重试有意义（换个新进程）；4 = 后端根本加载不上，重试 30 次也一样
  if [ "$RC" -eq 4 ]; then
    echo "组 $GROUP 终止：后端不可用（配置类错误，重试无意义）"
    exit 4
  fi
  # 判"跑完了没有"要看**断点文件还在不在**，不能只看 detail 有没有 60 条：
  # 上一轮的 detail 会原地留着，崩溃后照样是 60 条，于是循环以为成功了直接退出。
  # run.py 只在整组跑完时才 unlink 断点，所以「断点不存在 + detail 存在」才算完。
  if [ -f "results/partial_$GROUP$TAG.jsonl" ]; then
    N=$(wc -l < "results/partial_$GROUP$TAG.jsonl" | tr -d ' ')
    echo "----- 断点里有 $N / $LIMIT，未完成"
  else
    N=$($PY -c "import json,os;p='results/detail_$GROUP$TAG.json';print(len(json.load(open(p,encoding='utf-8'))) if os.path.exists(p) else 0)")
    echo "----- 无断点，detail 有 $N / $LIMIT"
    if [ "$N" -ge "$LIMIT" ]; then
      echo "组 $GROUP 完成"
      break
    fi
  fi
done
