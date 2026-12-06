"""评分器。

三个指标，每个都有明确的失败场景，别用"准确率"一个数糊过去：
1. keypoint_recall：标准答案里从原文摘出的硬约束（数字/条件/文号）命中多少
2. refusal_ok：该拒答的有没有拒答，不该拒答的有没有乱拒
3. 资料外数字率：答案里出现的数字，有多少在检索到的资料里根本不存在。
   注意这是**上限值**——它会把"30天+2次×15天=60天"这种合理推导也算进来。
   上一版就是因为没承认这一点，把幻觉率测成了 84%，差点交上去。
"""

import re
import unicodedata

REFUSAL_MARKS = (
    "资料中没有", "资料未涉及", "未涉及", "没有涉及", "无法回答", "不清楚", "建议咨询",
    "没有相关信息",
    # 25 日补：模型会换说法拒答，窄词表会把"正确拒答"判成"编造"。
    # 实测 E 组 8 条错判里 7 条属于这一类：`资料中未收录…`、`无相关资料`、`无相关标准`。
    # 这不是放宽标准——判的是"有没有承认不知道"，不是"用没用固定句式"。
    "未收录", "无相关", "无此内容", "不在资料", "没有收录", "不能提供",
)
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def norm(s: str) -> str:
    """统一全角/半角后去掉标点与空白。

    27 日补 NFKC：原来只剥离半角 `[]()`，全角 `［］` 会原样留下。
    实测代价——keypoint `［CP/DK］` vs 答案 `[CP/DK]`：
      · `kn in a` 不成立（一个全角一个半角）
      · 长度 9 > 4，走不到字母数字锚点那条通路
      · bigram 6 个里中 4 个 = 0.67，**刚好卡在 0.7 阈值下面**
    模型答案完全正确，被判成错。

    注意 NFKC 必须配一份**含半角标点**的剥离表：NFKC 会把 `：` 变成 `:`，
    如果剥离表里只有全角 `：`，这些标点就等于被 NFKC "救"了回来。
    第一次改就踩了这个——`专利名称：专利国别` 从 `专利名称专利国别` 变成
    `专利名称:专利国别`，bigram 里多出 `称:` `:专`，把一句判对的题判错了。
    """
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"[\s，。；：、（）()【】\[\]“”\"'！？!?·—_\-,.:;/]+", "", s)


def is_refusal(text: str) -> bool:
    """「拒答」= 明确告诉用户资料里没有，并给个去处。

    **空答案不算拒答**。26 日改：原来 `or text.strip() == ""` 把沉默也当拒答，
    结果两个指标同时被污染、方向还相反——
    - 对 `expect_refusal=True` 的题：空答案算「拒答成功」，指标**虚高**；
    - 对可答题：空答案算「答错」，准确率被**压低**。
    一条「模型什么都没说」的记录，不该在两个方向上分别讨好和吃亏。
    """
    head = (text or "")[:80]
    return any(m in head for m in REFUSAL_MARKS)


def _bigrams(s: str) -> set:
    return {s[i:i + 2] for i in range(max(0, len(s) - 1))}


ALNUM_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")


def _anchors(s: str) -> set:
    """字母/数字锚点：`[D]`、`1万字`、`3000`、`DB/OL` 这类硬标识。

    为什么要单独拎出来：短 keypoint 只有三四个 bigram，答成同义说法就 0 命中。
    实测 C 组 `[D]` 那条——模型答「文献类型标识符为［D］」完全正确，
    却因为 keypoint 里另一个片段是问句条件而召回 0.5，被判错。
    """
    return {t.lower() for t in ALNUM_RE.findall(s or "")}


def _is_echo_of_question(k: str, question: str) -> bool:
    """keypoint 复述的是「问什么」而不是「答什么」时，不该计入召回。

    出题时把 `文献是学位论文时` 这种条件从句也写进了 keypoints，
    答案里当然不会有——它拉低的是评分器，不是模型。
    判据：这条 keypoint 的 bigram 有 60% 以上能在问句里找到。
    """
    if not question:
        return False
    kb = _bigrams(norm(k))
    if len(kb) < 4:
        return False
    qb = _bigrams(norm(question))
    return len(kb & qb) / len(kb) >= 0.6


def keypoint_recall(answer: str, keypoints, question: str = "") -> float:
    """关键点命中率。

    这里踩过一次坑：一开始用"原文子串完全包含"来判，
    结果模型把「分图号用（a）、（b）等置于分图下」改写成「分图号（a）、（b）置于分图下」，
    意思完全对，却被判错，准确率白掉一大截。
    改成 bigram 重叠 0.7 就算命中——仍能挡住"答非所问"，但不再惩罚合理改写。

    26 日又补两条（审计 10 条判错样本后得出，约 4 成是误判）：
    ① 复述问句的条件型 keypoint 不计入分母；
    ② 长度 ≤4 字的关键点改用字母/数字锚点匹配，不再用 bigram 比率。
    """
    if not keypoints:
        return 1.0
    a = norm(answer)
    ab = _bigrams(a)
    total = 0
    hit = 0
    for k in keypoints:
        kn = norm(k)
        if not kn:
            continue
        if _is_echo_of_question(k, question):
            continue
        total += 1
        if kn in a:
            hit += 1
            continue
        # 短关键点：字母/数字锚点全中即算命中（`[D]` vs `［D］`、`1万字` vs `一万字`）
        if len(kn) <= 4:
            ank = _anchors(k)
            if ank and all(t in a.lower() for t in ank):
                hit += 1
                continue
        kb = _bigrams(kn)
        if kb and len(kb & ab) / len(kb) >= 0.7:
            hit += 1
    if total == 0:
        # keypoints 全是问句复述——这条题的关键点没信息量，按不判错处理
        return 1.0
    return hit / total


def numbers_outside(answer: str, context: str) -> tuple[int, int]:
    """返回 (资料外数字个数, 答案中数字总数)

    坑：拒答模板里的咨询电话 `027-68756893` 是我们自己写进系统提示的，
    资料里当然没有——按原口径会被算成"编造数字"，直接把 E 组的资料外数字率
    从 3.8% 顶到 31.2%（8 条拒答 × 2 个数字）。这属于测量口径错，不是模型幻觉。
    """
    a = (answer or "").replace("027-68756893", " ").replace("68756893", " ")
    ans_nums = NUM_RE.findall(a)
    ctx_nums = set(NUM_RE.findall(context or ""))
    outside = [n for n in ans_nums if n not in ctx_nums]
    return len(outside), len(ans_nums)


def judge(row: dict, answer: str, context: str) -> dict:
    refusal_made = is_refusal(answer)
    recall = keypoint_recall(answer, row.get("keypoints") or [], row.get("q") or "")
    out_n, tot_n = numbers_outside(answer, context)
    if row.get("expect_refusal"):
        ok = refusal_made
    else:
        ok = (not refusal_made) and recall >= 0.6
    return {
        "ok": ok,
        "refusal_made": refusal_made,
        "empty": not (answer or "").strip(),
        "recall": round(recall, 3),
        "nums_outside": out_n,
        "nums_total": tot_n,
    }
