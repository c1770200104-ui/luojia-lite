"""抓取武汉大学本科生院"办事指南"页面，转成纯文本语料。

只做一件事：把真实网页正文落成 data/raw/*.md，并记录来源与抓取时间。
不做任何改写 —— 语料必须是原文，否则后面所有指标都不成立。
"""

import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

PAGES = [
    ("选课", "https://uc.whu.edu.cn/xs/xkytk/xk.htm"),
    ("中期退课", "https://uc.whu.edu.cn/xs/xkytk/zqtk.htm"),
    ("重修", "https://uc.whu.edu.cn/xs/xkytk/zx.htm"),
    ("缓考", "https://uc.whu.edu.cn/xs/xkytk/hk.htm"),
    ("辅修报名及要求", "https://uc.whu.edu.cn/xs/sxw_fx/fx_fxxwbmjyq.htm"),
    ("辅修证与辅修学位申请", "https://uc.whu.edu.cn/xs/sxw_fx/fxz_fxxwsq.htm"),
    ("四六级报考", "https://uc.whu.edu.cn/xs/sljbk.htm"),
    ("创新学分冲抵选修课学分", "https://uc.whu.edu.cn/xs/xyxf/cxxfcdxxkcxf.htm"),
    ("学业预警", "https://uc.whu.edu.cn/xs/xyxf/xyyj.htm"),
    ("学生证相关业务", "https://uc.whu.edu.cn/xs/zjhzm/xszxgyw.htm"),
    ("在校生学籍信息修改", "https://uc.whu.edu.cn/xs/xjxl/zxsxjxgxxxg.htm"),
    ("转学与转专业", "https://uc.whu.edu.cn/xs/xjxl/zx_zzy.htm"),
    ("本科生学籍异动办理", "https://uc.whu.edu.cn/xs/xjxl/bksxjydbl.htm"),
    ("推免工作", "https://uc.whu.edu.cn/xs/xjxl/tmgz.htm"),
    ("毕业论文设计", "https://uc.whu.edu.cn/xs/bylw_sj_.htm"),
    ("实习", "https://uc.whu.edu.cn/xs/sx1.htm"),
    ("学生评教", "https://uc.whu.edu.cn/xs/xspj.htm"),
    ("通识教育", "https://uc.whu.edu.cn/xs/tsjy.htm"),
    ("创新创业训练项目", "https://uc.whu.edu.cn/xs/cxsj/cxcyxlxm.htm"),
    ("学科竞赛", "https://uc.whu.edu.cn/xs/cxsj/xkjs.htm"),
]

# 正文两侧的锚点：从"服务描述"开始，到"联系电话/院内链接"为止
START_MARK = "服务描述"
END_MARKS = ("联系电话", "院内链接", "Copyright")


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=25) as r:
        raw = r.read()
    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def to_lines(html: str) -> list[str]:
    html = re.sub(r"(?is)<(script|style|head).*?</\1>", "", html)
    m = re.search(r"(?is)<body.*?>(.*)</body>", html)
    body = m.group(1) if m else html
    body = re.sub(r"(?is)<(br|/p|/div|/li|/tr|/h\d)[^>]*>", "\n", body)
    text = re.sub(r"(?s)<[^>]+>", "", body)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&#160;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
    )
    lines = [ln.strip(" \t\u3000") for ln in text.split("\n")]
    return [ln for ln in lines if ln]


def cut_body(lines: list[str], title: str = "") -> list[str]:
    out, started = [], False
    for ln in lines:
        if not started:
            if ln == START_MARK or ln.startswith(START_MARK):
                started = True
                out.append(ln)
            continue
        if any(ln.startswith(m) for m in END_MARKS):
            break
        out.append(ln)
    if out:
        return out

    # 部分页面没有"服务描述"小节，正文直接跟在面包屑+标题之后
    hits = [i for i, ln in enumerate(lines) if title and ln == title]
    if not hits:
        return []
    start = hits[-1] + 1
    tail = []
    for ln in lines[start:]:
        if any(ln.startswith(m) for m in END_MARKS):
            break
        tail.append(ln)
    return tail


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, []
    stamp = time.strftime("%Y-%m-%d")
    for idx, (title, url) in enumerate(PAGES, 1):
        clean = re.sub(r"[^\w\u4e00-\u9fa5]", "", title)
        slug = "%02d_%s" % (idx, clean)
        try:
            html = fetch(url)
            body = cut_body(to_lines(html), title)
            if len("".join(body)) < 80:
                fail.append((title, url, "正文过短，可能改版或需登录"))
                continue
            text = "\n".join(body)
            text = re.sub(r"\n{3,}", "\n\n", text)
            path = RAW / f"{slug}.md"
            path.write_text(
                f"<!--\n标题: {title}\n来源: {url}\n抓取日期: {stamp}\n-->\n\n# {title}\n\n{text}\n",
                encoding="utf-8",
            )
            ok += 1
            print(f"[OK]   {title}  {len(text)} 字")
        except Exception as e:  # 网络问题不该中断整批
            fail.append((title, url, str(e)))
            print(f"[FAIL] {title}  {e}")
        time.sleep(0.6)

    print(f"\n成功 {ok}/{len(PAGES)}")
    for t, u, why in fail:
        print(f"  失败: {t} | {why} | {u}")


if __name__ == "__main__":
    main()
