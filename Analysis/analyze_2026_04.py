#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2026-04 哮喘队列分析入口。

实际统计实现沿用工程根目录的 ``analyze_2026_04.py``，本入口负责从
``analysis`` 目录运行分析，并把生成的 Markdown 报告转换为独立 HTML。

用法（在工程根目录执行）：
    python analysis/analyze_2026_04.py

输出：
    report_2026_04.md / report_2026_04.html
    analysis_2026_04/ 下的 CSV 和 PNG 结果
"""

import base64
import html
import mimetypes
import re
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analyze_2026_04.py"
MD = ROOT / "report_2026_04.md"
HTML = ROOT / "report_2026_04.html"


def inline(text: str) -> str:
    """处理报告中常用的少量 Markdown 行内语法。"""
    value = html.escape(text, quote=False)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", value)
    return value


def image_tag(relative: str, caption: str) -> str:
    path = (ROOT / relative).resolve()
    if not path.exists():
        return f"<p class='missing-image'>图像文件不存在：{html.escape(relative)}</p>"
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f"<figure><img src='data:{mime};base64,{data}' alt='{html.escape(caption)}'>"
        f"<figcaption>{inline(caption)}</figcaption></figure>"
    )


def markdown_to_html(markdown: str) -> str:
    out = []
    in_table = False
    in_list = None

    def close_table():
        nonlocal in_table
        if in_table:
            out.append("</tbody></table>")
            in_table = False

    def close_list():
        nonlocal in_list
        if in_list:
            out.append(f"</{in_list}>")
            in_list = None

    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            close_table(); close_list()
            continue

        image = re.match(r"!\[([^]]*)\]\(([^)]+)\)", line)
        if image:
            close_table(); close_list()
            out.append(image_tag(image.group(2), image.group(1)))
            continue

        if line.startswith("# "):
            close_table(); close_list(); out.append(f"<h1>{inline(line[2:])}</h1>"); continue
        if line.startswith("## "):
            close_table(); close_list(); out.append(f"<h2>{inline(line[3:])}</h2>"); continue
        if line.startswith("### "):
            close_table(); close_list(); out.append(f"<h3>{inline(line[4:])}</h3>"); continue
        if line.startswith(">"):
            close_table(); close_list(); out.append(f"<blockquote>{inline(line[1:].strip())}</blockquote>"); continue

        if line.startswith("|") and line.endswith("|"):
            if re.fullmatch(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?", line):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not in_table:
                close_list()
                out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue

        close_table()
        bullet = re.match(r"^-\s+(.*)$", line)
        numbered = re.match(r"^\d+\.\s+(.*)$", line)
        if bullet or numbered:
            kind = "ul" if bullet else "ol"
            if in_list != kind:
                close_list(); out.append(f"<{kind}>"); in_list = kind
            out.append(f"<li>{inline((bullet or numbered).group(1))}</li>")
            continue

        close_list()
        out.append(f"<p>{inline(line)}</p>")

    close_table(); close_list()
    return "\n".join(out)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    # 运行既有统计实现，保持与此前 CSV/Markdown 结果完全一致。
    runpy.run_path(str(SOURCE), run_name="__main__")
    if not MD.exists():
        raise FileNotFoundError(MD)

    body = markdown_to_html(MD.read_text(encoding="utf-8"))
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2026-04 哮喘队列临床标签与组学分析</title>
<style>
body {{ font-family: "Segoe UI", "Microsoft YaHei", sans-serif; max-width: 1180px; margin: 24px auto; padding: 0 24px; color: #202124; line-height: 1.65; }}
h1 {{ color: #1f3b6b; border-bottom: 3px solid #4472c4; padding-bottom: 8px; }}
h2 {{ color: #1f3b6b; border-bottom: 2px solid #9bb7df; padding-bottom: 4px; margin-top: 32px; }}
h3 {{ color: #2f5f9e; margin-top: 24px; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px; font-size: 0.92em; overflow-wrap: anywhere; }}
th, td {{ border: 1px solid #c9d1db; padding: 6px 9px; text-align: left; vertical-align: top; }}
th {{ background: #eef3f8; color: #1f3b6b; }}
tr:nth-child(even) td {{ background: #fafbfd; }}
code {{ background: #f1f3f4; padding: 1px 4px; border-radius: 3px; }}
blockquote {{ background: #f6f8fb; border-left: 4px solid #4472c4; margin: 12px 0; padding: 8px 14px; color: #4a5560; }}
figure {{ margin: 18px auto 26px; text-align: center; }}
figure img {{ max-width: 96%; height: auto; border: 1px solid #ddd; }}
figcaption {{ color: #606770; margin-top: 5px; }}
.missing-image {{ color: #a33; background: #fff5f5; padding: 8px; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""
    HTML.write_text(document, encoding="utf-8")
    print(f"HTML report={HTML}")


if __name__ == "__main__":
    main()
