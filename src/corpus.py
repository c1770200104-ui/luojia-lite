"""语料构建：把 data/raw/*.md 切成检索单元，写 data/corpus.jsonl。

每条记录：id / text / title / source / fetched
切分策略偏保守——宁可块大一点，也不要让一条规则被截成两半。
"""

import json
import re

from config import CORPUS, RAW


def read_doc(path):
    text = path.read_text(encoding="utf-8")
    meta = {}
    m = re.match(r"<!--(.*?)-->", text, re.S)
    if m:
        for line in m.group(1).strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        text = text[m.end():]
    title = meta.get("标题") or path.stem.split("_", 1)[-1]
    return title, meta.get("来源", ""), meta.get("抓取日期", ""), text


NOISE = [
    (r"!\[[^\]]*\]\([^)]*\)", " "),          # markdown 图片
    (r"\.\./images/[^\s，。；、）]*", " "),      # 相对图片路径
    (r"https?://\S+", " "),                     # 裸链接（出处单独记在 meta 里）
    (r"[（(]\s*[)）]", " "),                     # 空括号
]


def clean(text):
    """去掉网页噪声。不清的话，模型会把"![]("和图片路径当正文背下来——
    第一版就踩了这个坑，SFT 之后模型会吐出 "![]（https://...images/12/12" 这种碎片。

    注意：必须逐行清洗，不能整体压缩空白，否则会把分段结构抹平，
    后面按空行切块就切不出东西（这个坑当场就踩了一次，切块数变成 0）。
    """
    import re

    out = []
    for line in text.splitlines():
        for pat, rep in NOISE:
            line = re.sub(pat, rep, line)
        line = re.sub(r"[ \t]{2,}", " ", line).strip()
        out.append(line)
    return "\n".join(out)


def split_blocks(text):
    """按空行切段，再把过短的段落并到上一段，避免出现只有"三、其他"这种碎块。"""
    blocks, buf = [], []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            if buf:
                blocks.append(" ".join(buf))
                buf = []
            continue
        if s.startswith("#"):
            continue
        buf.append(s)
    if buf:
        blocks.append(" ".join(buf))

    merged = []
    for b in blocks:
        if merged and len(b) < 40:
            merged[-1] = merged[-1] + " " + b
        else:
            merged.append(b)
    return [b for b in merged if len(b) >= 30]


def main():
    docs = sorted(RAW.glob("*.md"))
    rows = []
    for path in docs:
        title, source, fetched, text = read_doc(path)
        for i, block in enumerate(split_blocks(clean(text))):
            rows.append(
                {
                    "id": f"{path.stem}#{i}",
                    "text": block,
                    "title": title,
                    "source": source,
                    "fetched": fetched,
                }
            )
    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    with CORPUS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"文档 {len(docs)} 篇 -> 切块 {len(rows)} 条 -> {CORPUS}")
    lens = [len(r["text"]) for r in rows]
    if lens:
        print(f"块长度: 最短 {min(lens)} / 中位 {sorted(lens)[len(lens)//2]} / 最长 {max(lens)}")


if __name__ == "__main__":
    main()
