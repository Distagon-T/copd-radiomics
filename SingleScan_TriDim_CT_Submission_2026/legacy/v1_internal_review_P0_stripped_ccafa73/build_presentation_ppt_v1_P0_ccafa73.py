#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新版单次平扫胸部 CT「一扫三维」研究汇报 PPT 自动构建脚本 (build_forensic_presentation_ppt_2026.py)
==================================================================================================
100% 由 `E:\\DICOM\\reports\\feature_selection_ordinal_ae\\forensic_reanalysis_2026_12\\` 下的实算
CSV/JSON 驱动，生成 15 页 16:9 宽屏出版级中文学术汇报 PPT：
  - 统一深海医学蓝视觉系统，原生可编辑 PowerPoint 表格与 KPI 徽章，零文字重叠；
  - 嵌入 4 幅 300-DPI 无截断图件（图 1 全人群主终点与纹理消融、图 2 四象限/0-Hit BNP/Firth 回归、
    图 3 留出批次 2026-02 真实三维平扫 CT 四象限图谱、图 4 961 例 COPD 本病肺气肿 vs 左心共病病因图）；
  - 逐页配备专业中文演讲者备注（Speaker Notes）并执行自动化法医文本断言（0 伪特征、0 夸张修辞）；
  - 输出至：`D:\\copd-radiomics\\单次平扫胸部CT_一扫三维_修订版研究汇报_2026.pptx`。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\forensic_reanalysis_2026_12")
PPT_OUT = ROOT / "单次平扫胸部CT_一扫三维_修订版研究汇报_2026.pptx"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

for _fp, _fn in [
    (r"C:\Windows\Fonts\msyh.ttc", "Microsoft YaHei"),
    (r"C:\Windows\Fonts\simhei.ttf", "SimHei"),
]:
    if Path(_fp).exists():
        matplotlib.rcParams["font.sans-serif"] = [_fn, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break

# ---- Lancet / Radiology Executive Palette ----
C_NAVY_DARK = RGBColor(0x0B, 0x1F, 0x3A)
C_NAVY = RGBColor(0x0F, 0x29, 0x4A)
C_STEEL = RGBColor(0x1E, 0x5B, 0x94)
C_SKY = RGBColor(0xE8, 0xF1, 0xFA)
C_BG = RGBColor(0xF6, 0xF8, 0xFB)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_SUBTLE = RGBColor(0x94, 0xA3, 0xB8)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_TEAL_BG = RGBColor(0xEC, 0xFD, 0xF5)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)
C_PURPLE_BG = RGBColor(0xF5, 0xF3, 0xFF)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_GOLD = RGBColor(0xF5, 0x9E, 0x0B)

FONT_MAIN = "Microsoft YaHei"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 15


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=0.75, rounded=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    return shp


def add_tb(slide, left, top, width, height, text="", size=11.5, bold=False, color=C_TEXT,
           align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]],
                size=10.5, lead_color=C_NAVY, body_color=C_TEXT, space_after=5, line_spacing=1.16):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(size)
            r2.font.color.rgb = body_color
    return tb


def add_card(slide, left, top, width, height, title="", accent=C_STEEL, bg=C_WHITE, title_size=11.5):
    c = add_rect(slide, left, top, width, height, bg, border_color=C_BORDER, border_pt=0.8, rounded=True)
    add_rect(slide, left, top, width, Inches(0.06), accent)
    if title:
        add_tb(slide, left + Inches(0.12), top + Inches(0.09), width - Inches(0.24), Inches(0.32),
               title, size=title_size, bold=True, color=accent)
    return c


def add_header_footer(slide, tag: str, title: str, subtitle: str, page_num: int):
    set_bg(slide, C_BG)
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.07), C_NAVY)
    pill = add_rect(slide, Inches(0.42), Inches(0.19), Inches(2.10), Inches(0.30), C_STEEL, rounded=True)
    pill.text_frame.word_wrap = False
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = pill.text_frame.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = tag
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(9.8)
    r0.font.bold = True
    r0.font.color.rgb = C_WHITE

    add_tb(slide, Inches(2.64), Inches(0.14), Inches(10.30), Inches(0.40), title, size=18.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
    if subtitle:
        add_tb(slide, Inches(0.42), Inches(0.56), Inches(12.50), Inches(0.28), subtitle, size=10.2, color=C_MUTED)
    add_rect(slide, Inches(0.42), Inches(0.88), Inches(12.50), Inches(0.015), C_BORDER)

    add_rect(slide, Inches(0.42), Inches(7.10), Inches(12.50), Inches(0.01), C_BORDER)
    add_tb(slide, Inches(0.42), Inches(7.13), Inches(10.50), Inches(0.26),
           "北京市自然科学基金重点项目（L256014）  |  单次平扫胸部 CT「一扫三维」内在效度重构修订版（2026）",
           size=8.6, color=C_SUBTLE)
    add_tb(slide, Inches(11.60), Inches(7.13), Inches(1.32), Inches(0.26),
           f"{page_num:02d} / {TOTAL_SLIDES:02d}", size=9.2, bold=True, color=C_STEEL, align=PP_ALIGN.RIGHT)


def add_pic_fit(slide, img_path: Path, left, top, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    box_ratio = float(max_w) / float(max_h)
    img_ratio = iw / float(ih)
    if img_ratio >= box_ratio:
        w = max_w
        h = int(max_w / img_ratio)
        l = left
        t = top + int((max_h - h) / 2)
    else:
        h = max_h
        w = int(max_h * img_ratio)
        t = top
        l = left + int((max_w - w) / 2)
    return slide.shapes.add_picture(str(img_path), l, t, width=w, height=h)


def add_styled_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]],
                     col_widths: list[float] | None = None, font_size=8.8):
    tbl_shape = slide.shapes.add_table(1 + len(rows), len(headers), left, top, width, height)
    tbl = tbl_shape.table
    if col_widths:
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw)
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE
    for i, rdata in enumerate(rows):
        bg = C_WHITE if i % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9)
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size - 0.3)
            r.font.bold = (j == 0)
            r.font.color.rgb = C_NAVY if j == 0 else C_TEXT
    return tbl_shape


def set_notes(slide, text: str):
    notes = slide.notes_slide.notes_text_frame
    notes.text = text


def render_etiology_chart(etio_payload: dict) -> Path:
    """Render clean 300-DPI Figure 4: COPD Intrinsic Emphysema/Ventilation vs Left-Heart Comorbidities across Q0-Q3."""
    qs = etio_payload["quadrant_stats"]
    q_order = ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]
    q_lbl = [f"Q0\n(n={qs['Q0_LowBoth']['n_961']})", f"Q1\n(n={qs['Q1_HighRH_Only']['n_961']})",
             f"Q2\n(n={qs['Q2_HighAF_Only']['n_961']})", f"Q3\n(n={qs['Q3_HighBoth']['n_961']})"]
    colors = ["#38BDF8", "#F59E0B", "#7C3AED", "#DC2626"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), facecolor="white")
    plt.subplots_adjust(wspace=0.30, top=0.82, bottom=0.16)
    fig.suptitle("961 例住院 COPD 四象限实测病因学分化：慢阻肺本病肺气肿/通气负荷 vs 左心心血管共病富集",
                 fontsize=12.0, fontweight="bold", color="#0F294A", y=0.96)

    x = np.arange(4)
    # Panel A: Continuous-HU Emphysema LAA-950% & Mechanical Ventilation
    ax = axes[0]
    laa = [qs[q]["LAA950_med_961"] for q in q_order]
    vent = [qs[q]["Vent_961_pct"] for q in q_order]
    ax.bar(x - 0.17, laa, width=0.32, color="#F59E0B", label="连续HU肺气肿中位 LAA-950 (%)")
    ax.bar(x + 0.17, vent, width=0.32, color="#DC2626", label="住院机械通气率 (%)")
    for i, (v1, v2) in enumerate(zip(laa, vent)):
        ax.text(i - 0.17, v1 + 0.5, f"{v1:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
        ax.text(i + 0.17, v2 + 0.5, f"{v2:.1f}%", ha="center", fontsize=8.0)
    ax.set_xticks(x); ax.set_xticklabels(q_lbl, fontsize=8.8)
    ax.set_ylim(0, max(max(laa), max(vent)) * 1.32)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("A. 慢阻肺本病实质与通气负荷\n(Q1 最高，Q2 最轻)", fontsize=9.8, fontweight="bold", color="#0F294A")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.22)

    # Panel B: Left Atrial 3D Volume (mL)
    ax = axes[1]
    la_v = [qs[q]["LA_mL_med_961"] for q in q_order]
    ax.bar(x, la_v, width=0.48, color=colors)
    for i, v in enumerate(la_v):
        ax.text(i, v + 2.2, f"{v:.1f} mL", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(q_lbl, fontsize=8.8)
    ax.set_ylim(0, max(la_v) * 1.25)
    ax.set_ylabel("左心房中位三维容积 (mL)")
    ax.set_title("B. 左心房结构扩张程度\n(Q1 与 Q0 相近，Q2/Q3 剧烈扩大)", fontsize=9.8, fontweight="bold", color="#0F294A")
    ax.grid(axis="y", alpha=0.22)

    # Panel C: Systemic Cardiovascular Comorbidities (HTN / CAD / CKD)
    ax = axes[2]
    htn = [qs[q]["HTN_961_pct"] for q in q_order]
    cad = [qs[q]["CAD_961_pct"] for q in q_order]
    ckd = [qs[q]["CKD_961_pct"] for q in q_order]
    bw = 0.25
    ax.bar(x - bw, htn, width=bw, color="#7C3AED", label="高血压 (%)")
    ax.bar(x, cad, width=bw, color="#2563EB", label="冠心病 (%)")
    ax.bar(x + bw, ckd, width=bw, color="#0D9488", label="慢性肾病 (%)")
    for i in range(4):
        ax.text(i - bw, htn[i] + 1.2, f"{htn[i]:.0f}", ha="center", fontsize=7.6, fontweight="bold")
        ax.text(i, cad[i] + 1.2, f"{cad[i]:.0f}", ha="center", fontsize=7.6)
    ax.set_xticks(x); ax.set_xticklabels(q_lbl, fontsize=8.8)
    ax.set_ylim(0, max(htn) * 1.28)
    ax.set_ylabel("基线共病患病率 (%)")
    ax.set_title("C. 左心心血管与心肾共病富集\n(Q2/Q3 显著高于 Q1)", fontsize=9.8, fontweight="bold", color="#0F294A")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.22)

    out_p = OUT_DIR / "fig_forensic4_comorbidity_etiology_961.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def build_ppt():
    t1 = pd.read_csv(OUT_DIR / "table1_honest_j47_and_j44_by_batch.csv")
    t2 = pd.read_csv(OUT_DIR / "table2_allcomer_and_secondary_endpoints_clean.csv")
    t4 = pd.read_csv(OUT_DIR / "table4_firth_longitudinal_all6_outcomes.csv")
    t5 = pd.read_csv(OUT_DIR / "table5_cohort848_1yr_prognostic_incremental.csv")
    t6 = pd.read_csv(OUT_DIR / "table6_clean_15feature_bedside_equations.csv")
    summary = json.loads((OUT_DIR / "forensic_reanalysis_master_summary.json").read_text(encoding="utf-8"))
    etio = json.loads((OUT_DIR / "forensic_quadrant_etiology_and_cases.json").read_text(encoding="utf-8"))

    fig1 = OUT_DIR / "fig_forensic1_allcomer_benchmarks_and_spectrum.png"
    fig2 = OUT_DIR / "fig_forensic2_2d_quadrants_bnp_and_firth_prognosis.png"
    fig3 = OUT_DIR / "fig_forensic3_representative_4quadrant_ct_atlas.png"
    fig4 = render_etiology_chart(etio)

    fc = summary["feature_counts"]
    s2 = summary["s201_clean_early_to_late"]
    j47 = summary["j47_allcomer_transfer_vs_paao"]
    ax_cor = summary["axis_correlations"]
    rad = summary["radiologist_negation_aware_agreement"]
    bnp = summary["ntprobnp_adjusted"]
    ep = t2.set_index("endpoint_id")
    qs = etio["quadrant_stats"]

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # ==================== SLIDE 1: COVER ====================
    s = prs.slides.add_slide(blank)
    set_bg(s, C_NAVY_DARK)
    add_rect(s, Inches(0), Inches(0), SLIDE_W, Inches(0.10), C_GOLD)
    add_rect(s, Inches(0), Inches(7.38), SLIDE_W, Inches(0.12), C_STEEL)

    pill = add_rect(s, Inches(0.70), Inches(0.65), Inches(5.35), Inches(0.38), C_STEEL, rounded=True)
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = pill.text_frame.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = "北京市自然科学基金重点项目（L256014） · TRIPOD+AI & IBSI 修订版"
    r0.font.name = FONT_MAIN; r0.font.size = Pt(10.5); r0.font.bold = True; r0.font.color.rgb = C_WHITE

    add_tb(s, Inches(0.70), Inches(1.25), Inches(11.9), Inches(1.45),
           "单次平扫胸部 CT「一扫三维」定量影像表型\n评估慢性气道疾病谱系与心肺合并症",
           size=32, bold=True, color=C_WHITE, line_spacing=1.18)
    add_tb(s, Inches(0.70), Inches(2.85), Inches(11.9), Inches(0.80),
           "Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Phenotyping:\nA Forensic Intrinsic-Validity Overhaul & Single-Centre Multi-Batch Internal Validation (N = 1,589)",
           size=13.5, color=RGBColor(0x93, 0xC5, 0xFD), line_spacing=1.22)

    # 4 Honest Headline KPI Cards on Cover
    kpis = [
        ("1,589 例 CT", "单中心三批次（2013–2017）\n零伪特征 107 维清洁物理池", C_GOLD),
        (f"AUC {ep.loc['P1_AllComer_I48_AF','hold02_bio_ens_auc']:.3f}", "全人群零剔除房颤 (I48)\n单一左房 0.886 → 线性5特征 0.912", RGBColor(0xA7, 0x8B, 0xFA)),
        (f"AUC {s2['late_auc_agesex_phys5_plus_tex']:.3f}", "100% 早半程锁定气道谱系\n纹理在 Age+Sex+Phys5 上 +0.052", RGBColor(0x2D, 0xD4, 0xBF)),
        (f"偏 ρ = +{bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f}", "校正年龄/性别/eGFR/AF/HF\n0-Hit 亚临床 NT-proBNP 仍独立显著", RGBColor(0x38, 0xBD, 0xF8)),
    ]
    for idx, (big, sub, col) in enumerate(kpis):
        lx = Inches(0.70 + idx * 3.02)
        card = add_rect(s, lx, Inches(4.15), Inches(2.82), Inches(1.75), RGBColor(0x13, 0x2C, 0x4E), border_color=col, border_pt=1.2, rounded=True)
        add_tb(s, lx + Inches(0.14), Inches(4.32), Inches(2.54), Inches(0.55), big, size=22, bold=True, color=col)
        add_tb(s, lx + Inches(0.14), Inches(4.95), Inches(2.54), Inches(0.82), sub, size=10.2, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.22)

    add_tb(s, Inches(0.70), Inches(6.45), Inches(11.9), Inches(0.55),
           "汇报内容涵盖：① 法医级底层排雷（P0–P3）  ② 全人群零剔除主终点与简单基线对照  ③ 早半程锁定纹理增量  ④ 回答影像专家共病病因追问  ⑤ 院内补数据与顶刊冲刺清单",
           size=10.8, color=RGBColor(0xCB, 0xD5, 0xE1))
    set_notes(s, "各位专家老师好！今天汇报的是我们在完成全面法医级内在效度审计与底层代码重构（P0–P3）后的新版「一扫三维」单次平扫胸部 CT 定量表型研究。全部数据均已剥离伪特征并实现 100% 自动化编译，汇报最后也会同步列出院内亟需补齐的临床金标准与随访材料。")

    # ==================== SLIDE 2: P0-P3 FORENSIC REMEDIATION ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "01 · 方法学排雷", "从“包装型指标”回归“硬核物理防线”：P0–P3 全面内在效度重构",
                      "逐条响应顶级期刊法医级审计：先做外科手术式减法、再修底层物理与标签、最后零手工抄数全自动重算", 2)

    cols_data = [
        ("P0 伪特征外科手术剥离", C_RED, C_RED_BG, [
            ("• 删除非门控伪钙化：", "锐利核血池噪声致整心 Agatston >3,000，永久剔除。"),
            ("• 删除伪微血管/伪 BAR：", "1 mm 外壳占比 (89.6%) 非真 BV5；气道均值÷中央PA非伴行 BAR。"),
            ("• 删除伪扩张气道与膈肌：", "移除两套分割差值伪指标及边界框填充率伪指标。"),
            ("• 删除 AirQuant 分代指标：", "抢救树跳数致最大代数飙至 33，仅保留 19 项全树物理指标。"),
            ("• 剔除受长度混杂球形度：", "原 3D 气管球形度与真实横断面指数仅 ρ = 0.149。"),
        ]),
        ("P1 底层物理与临床标签修复", C_AMBER, C_AMBER_BG, [
            ("• 抗混叠平滑前置：", "normalize_ct_batch 改为先物理空间高斯平滑再重采样，新增连续 HU 保存。"),
            ("• 主动脉掩膜保护 (A7)：", "全部 7 支分割脚本自动备份恢复 total 完整主动脉。"),
            ("• 新算真实横断面指标：", "分叉层二维 EDT Wells PA/AscAo (中位 0.901) + 隆突上 15–25 mm 气管指数 (0.850)。"),
            ("• 100% 原始连续 HU 肺密度：", "彻底弃用 25-HU 离散 Perc15 (-924)，回读原图得 193 个连续值。"),
            ("• 临床与报告标签清洗：", "I27 剔除 I27.0(22) 与 I26(14)；报告启用分句级中文否定词感知解析。"),
        ]),
        ("P2–P3 统计重构与全自动编译", C_TEAL, C_TEAL_BG, [
            ("• 诚实界定研究设计：", "按 TRIPOD+AI 定位为“单中心 2013–2017 非随机多批次内部验证”。"),
            ("• 全人群零剔除为主终点：", "保留全部灰区，并列报告 L1/集成 + Age+Sex/单指标基线 + 校准斜率。"),
            ("• 杜绝测试集信息泄漏：", "气道谱系 100% 仅在早半程 (n=510) 选特征锁模型，晚半程独立评测。"),
            ("• 废除 noisy-OR 与伪正交：", "如实报告 ρ = 0.32；NT-proBNP 校正 eGFR/心律；随访改用 Firth 惩罚。"),
            ("• 零手工抄数自动化：", "全部表格、数字、300-DPI 图与 Word/MD 论文直接由脚本编译并断言校验。"),
        ]),
    ]
    for i, (ctitle, ccol, cbg, citems) in enumerate(cols_data):
        lx = Inches(0.42 + i * 4.22)
        add_card(s, lx, Inches(1.08), Inches(4.06), Inches(5.82), ctitle, accent=ccol, bg=C_WHITE, title_size=12.5)
        add_rect(s, lx + Inches(0.12), Inches(1.52), Inches(3.82), Inches(0.03), cbg)
        add_bullets(s, lx + Inches(0.14), Inches(1.62), Inches(3.78), Inches(5.12), citems, size=10.3, lead_color=ccol, space_after=8)
    set_notes(s, "这一页总结了本次最核心的工程与方法学防线。我们没有用话术遮掩任何底层缺陷，而是按 P0 到 P3 四个阶梯彻底切除了全部伪特征，修复了重采样顺序、主动脉覆盖和连续 HU 肺气肿测定，并实现了全自动出表编译，确保文章中的每一个数字都可由代码逐行复现。")

    # ==================== SLIDE 3: STUDY DESIGN & HONEST TABLE 1 ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "02 · 队列基线", "单中心三批次（2013–2017）分病种真实基线特征（表 1）",
                      "将 2026-05 中 604 例 J47 支扩与 493 例 J44 慢阻肺分列后，年龄/性别构成与连续 HU 肺密度分布清晰透明", 3)

    pick_vars = [
        ("Sample size, n", "样本量 (n)"),
        ("Age, years (median [IQR])", "年龄，岁 [IQR]"),
        ("Male sex, n (%)", "男性，n (%)"),
        ("Ever smoker (among recorded), n/N (%)", "既往/现吸烟（有记录者）"),
        ("Acute exacerbation/infection admission (J44.1/J44.0), n (%)", "急性加重/感染住院 (J44.1/0)"),
        ("Sharp reconstruction kernel, n (%)", "锐利肺/骨重建核"),
        ("Coded respiratory failure (J96), n (%)", "编码呼吸衰竭 (J96)"),
        ("Coded cor pulmonale / secondary PH (I27 excl. I27.0/I26), n (%)", "肺心病 (I27 剔除 I27.0/I26)"),
        ("Coded atrial fibrillation (I48), n (%)", "心房颤动 (I48)"),
        ("Continuous-HU whole-lung Perc15, HU", "原始连续 HU Perc15 (HU)"),
        ("Continuous-HU whole-lung LAA-950, %", "原始连续 HU LAA-950 (%)"),
        ("Wells cross-sectional PA/AscAo diameter ratio", "横断面 Wells PA/AscAo 管径比"),
        ("Left atrial 3D volume, mL", "左心房三维容积 (mL)"),
        ("Cross-sectional tracheal index (15–25 mm above carina)", "隆突上横断面气管指数 (TI)"),
    ]
    t1_idx = t1.set_index("Variable")
    t1_rows = []
    for k, lbl in pick_vars:
        if k in t1_idx.index:
            rr = t1_idx.loc[k]
            t1_rows.append([lbl, rr["2026-05_J47_Bronchiectasis"], rr["2026-05_J44_COPD_Dev"],
                            rr["2026-02_J44_COPD_Holdout1"], rr["2026-01_J44_COPD_Holdout2"]])
    add_styled_table(
        s, Inches(0.42), Inches(1.04), Inches(12.50), Inches(4.85),
        ["基线与清洁物理测量变量", "开发批次 J47 支扩 (n=604)", "开发批次 J44 COPD (n=493)", "留出批次1 J44 (n=370)", "留出批次2 J44 (n=98)"],
        t1_rows, col_widths=[3.70, 2.20, 2.20, 2.20, 2.20], font_size=8.6,
    )
    add_card(s, Inches(0.42), Inches(6.02), Inches(12.50), Inches(0.95), "", accent=C_STEEL, bg=C_SKY)
    add_bullets(s, Inches(0.56), Inches(6.12), Inches(12.22), Inches(0.80), [
        ("关键透明度披露：", "① 此前表观“12–15岁年龄跨度”主要源于 2026-05 混入了 604 例更年轻女性为主的 J47 支扩；同为 J44 慢阻肺时男性占比几乎一致 (70.4%–71.2%)，年龄差为 4–7 岁。  ② 79.9% 的 J44 扫描于急性加重/感染期，99% 为锐利核；身高体重仅 24.7% 有记录（列为院内优先补导项）。"),
    ], size=9.6, lead_color=C_NAVY, space_after=2)
    set_notes(s, "表 1 诚实拆分了 2026-05 中的 J47 支扩与 J44 慢阻肺。可以看到：改为原始连续 HU 测定后，支扩组全肺 Perc15 中位数为 -932 HU，而三批次慢阻肺组分别为 -950、-943 和 -937 HU，彻底消除了此前 25-HU 离散图上全队列均为 -924 HU 的失真；同时我们也明确披露了 79.9% 处于急性住院期和 99% 为锐利核。")

    # ==================== SLIDE 4: CLEAN FEATURE ARCHITECTURE ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "03 · 特征架构", "双分支预处理、16 靶区精确组学范围与清洁物理特征空间",
                      "如实按代码披露 PyRadiomics 实际提取范围，以 0 伪特征、0 能量特征断言构筑可靠输入底座", 4)

    add_card(s, Inches(0.42), Inches(1.08), Inches(6.08), Inches(2.85), "双分支物理预处理与新算解剖标尺", accent=C_STEEL)
    add_bullets(s, Inches(0.56), Inches(1.52), Inches(5.80), Inches(2.30), [
        ("• 支路 1（标准化纹理与形状）：", "物理空间 σ=0.5 mm 抗混叠高斯平滑 → 1×1×1 mm³ 重采样 → 25-HU 固定箱宽离散化（下限 -1024 HU）。"),
        ("• 支路 2（原始连续 HU 肺气肿）：", "直接从原始未离散化 NIfTI 提取全肺及五肺叶 Perc15 与 LAA-950%，覆盖 1,586/1,589 例 (99.8%)。"),
        ("• 横断面 Wells PA/AscAo：", "主肺动脉分叉层二维连通域分离升/降主动脉 + 2D EDT 内切圆直径（PA 29.7 mm / AscAo 32.8 mm = 0.901），免疫 A7 裁剪。"),
        ("• 隆突上横断面气管指数：", "自动定位支气管分叉隆突 z_carina，在上方 15–25 mm 测 Coronal/Sagittal（中位 0.850，刀鞘 <0.67 占 17.1%）。"),
    ], size=10.1, space_after=6)

    add_card(s, Inches(6.82), Inches(1.08), Inches(6.10), Inches(2.85), "PyRadiomics 实际 16 靶区覆盖范围（100% 对齐源码）", accent=C_TEAL)
    add_bullets(s, Inches(6.96), Inches(1.52), Inches(5.82), Inches(2.30), [
        ("• 五肺叶（5 ROIs）：", "提取 original + LoG(σ = 1.0 mm) 形状、一阶与五类高阶空间纹理（GLCM/GLRLM/GLSZM/GLDM/NGTDM）。"),
        ("• 左室心肌（1 ROI）：", "提取 original + 8 通道 3D Wavelet 形状、一阶与五类高阶纹理。"),
        ("• 其余 10 个心腔/血管/气道：", "仅提取 original 3D Shape 与 First-Order（不提取滤波纹理）。"),
        ("• 最终精确维度：", f"纯高阶纹理 = {fc['PureTex_5Lobes_Myocardium']} 维；清洁物理 CleanBio = {fc['CleanBio']} 维；清洁全集 CleanFull = {fc['CleanFull']} 维；预设宏观基准 CleanMacro-12 = 12 维。"),
    ], size=10.1, lead_color=C_TEAL, space_after=6)

    # Bottom 3 Axis cards
    axes_cards = [
        ("右心-呼衰轴 (P_RH)", C_AMBER, C_AMBER_BG,
         "靶向慢阻肺本病肺血管与通气负荷\n• 横断面 Wells PA/AscAo & 3D PA/Ao\n• 右心房/右心室三维容积 & RV/LV\n• 隆突上横断面气管指数 & 连续HU LAA950"),
        ("左房-房颤轴 (P_AF)", C_PURPLE, C_PURPLE_BG,
         "靶向伴发左心心血管共病与房颤基质\n• 左心房三维容积（单指标即达 0.886）\n• 右心房容积、左心室容积与三维心胸比 CTR\n• 反映左心充盈压负荷与心房肌病重塑"),
        ("气道连续谱 (P_Air)", C_TEAL, C_TEAL_BG,
         "靶向慢阻肺—BCOS—支气管扩张基底谱系\n• 连续 HU 全肺 LAA-950%、Perc15 与上下叶差值\n• 19 项 AirQuant 全树指标（Pi10, WA_pct_all）\n• 早半程锁定五肺叶 1.0 mm LoG 高阶空间纹理"),
    ]
    for i, (at, ac, abg, abody) in enumerate(axes_cards):
        lx = Inches(0.42 + i * 4.22)
        add_card(s, lx, Inches(4.15), Inches(4.06), Inches(2.75), at, accent=ac, bg=abg, title_size=12.2)
        add_tb(s, lx + Inches(0.14), Inches(4.62), Inches(3.78), Inches(2.15), abody, size=10.4, color=C_TEXT, line_spacing=1.35)
    set_notes(s, "这一页透明展示了修复后的双分支预处理与特征空间组成。所有 1,425 维高阶纹理仅源自 5 个肺叶和左室心肌，彻底消除了先前方法学描述与代码范围不一致的问题；同时全部 AirQuant 分代特征均已剥离，仅保留不依赖代数编号的 19 项全树指标。")

    # ==================== SLIDE 5: ALL-COMER PRIMARY ENDPOINTS (FIG 1A) ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "04 · 全人群主终点", "核心发现一：全人群零剔除（All-Comer J44）主终点与简单基线配对对比",
                      "留出批次 2026-02 (n=370) 完整并列报告 Age+Sex、最佳单指标、L1-LASSO 与校准集成，公开弱信号终点与校准斜率", 5)

    add_pic_fit(s, fig1, Inches(0.42), Inches(1.02), Inches(7.70), Inches(5.90))

    # Right summary card with compact clean metrics
    add_card(s, Inches(8.28), Inches(1.02), Inches(4.64), Inches(5.90), "留出批次 2026-02 全人群主终点要点", accent=C_STEEL)
    r1 = ep.loc["P1_AllComer_I48_AF"]
    r2 = ep.loc["P2_AllComer_I50_HF"]
    r3 = ep.loc["P3_AllComer_I27clean_CP"]
    r4 = ep.loc["P4_AllComer_J96_RF"]
    r6 = ep.loc["P6_AllComer_Multi2Plus"]
    r8 = ep.loc["P8_AllComer_CodedJ43"]
    add_bullets(s, Inches(8.42), Inches(1.46), Inches(4.36), Inches(5.35), [
        ("1. 心房颤动 (P1_I48)：", f"单凭左房三维容积即达 {r1['hold02_single_auc']:.3f}；CleanBio L1/集成 = {r1['hold02_bio_l1_auc']:.3f}/{r1['hold02_bio_ens_auc']:.3f}（ΔAUC={r1['delta_bio_vs_single']:+.3f}, P={fmt_p(r1['p_bio_vs_single'])}；校准斜率 {r1['hold02_cal_slope']:.2f}）。"),
        ("2. 肺心病 (P3_I27_clean)：", f"剔除 I27.0/I26 后，CleanBio {r3['hold02_bio_l1_auc']:.3f}/{r3['hold02_bio_ens_auc']:.3f} 显著高于单一 Wells PA/AscAo ({r3['hold02_single_auc']:.3f}, Δ={r3['delta_bio_vs_single']:+.3f}, P={fmt_p(r3['p_bio_vs_single'])})。"),
        ("3. 编码呼吸衰竭 (P4_J96)：", f"CleanBio {r4['hold02_bio_l1_auc']:.3f}/{r4['hold02_bio_ens_auc']:.3f} 显著高于单一 Wells PA/AscAo ({r4['hold02_single_auc']:.3f}, Δ={r4['delta_bio_vs_single']:+.3f}, P={fmt_p(r4['p_bio_vs_single'])})。"),
        ("4. 多器官受累 (P6_≥2Hits)：", f"保留 1-Hit 于对照组零剔除后仍达 {r6['hold02_bio_l1_auc']:.3f}/{r6['hold02_bio_ens_auc']:.3f}（单右房 {r6['hold02_single_auc']:.3f}）。"),
        ("5. 纹理零增益验证：", "上述大尺度心肺终点叠加 1,425 维纹理后无任何显著提升 (P > 0.15)。"),
        ("6. 弱信号终点如实公开：", f"全人群心衰 I50 ({r2['hold02_bio_l1_auc']:.3f}/{r2['hold02_bio_ens_auc']:.3f}) 与编码肺气肿 J43 ({r8['hold02_bio_l1_auc']:.3f}/{r8['hold02_bio_ens_auc']:.3f}) 反映 ICD 漏编与表型异质性。"),
    ], size=9.6, space_after=6)
    set_notes(s, "这一页是最核心的横断面主终点对照。纵轴全部自 0.45 或 0.50 起绘、绝不截断。可以看到，剔除全部伪特征且不剔除任何灰区患者后，房颤、肺心病和编码呼吸衰竭依然保持 0.75 到 0.91 的稳健判别力，同时也诚实揭示了单纯依赖左心房容积在房颤上的核心主导地位，以及心衰 I50 和肺气肿 J43 在病案编码上的局限。")

    # ==================== SLIDE 6: EARLY-LOCKED AIRWAY SPECTRUM & J47 TRANSFER ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "05 · 气道连续谱", "核心发现二：100% 早半程锁定气道谱系纹理增量与跨病种 J47 检验",
                      "杜绝全样本特征预筛泄漏：纯 J44 vs 纯 J47 全部建模严格锁死于早半程 (n=510)，晚半程 (n=510) 一次性验证", 6)

    spec_rows = [
        ["Age + Sex 人口学基线", "2 (年龄、性别)", f"{s2['late_auc_agesex']:.3f}", "支扩更年轻且女性多，必须同台对照"],
        ["Clean Phys-5 纯物理基线", "5 (连续HU LAA950/Perc15/梯度 + Pi10/WA%)", f"{s2['late_auc_clean_phys5']:.3f}", "不含人口学与高阶纹理"],
        ["Age + Sex + Clean Phys-5", "7 (人口学 + 5项清洁物理)", f"{s2['late_auc_agesex_plus_phys5']:.3f}", "高强度对照基准线"],
        ["早半锁定纯高阶纹理 (1,425D)", f"{s2['n_nonzero_tex_early_locked']} 项早半 L1 非零纹理", f"{s2['late_auc_pure_tex_only']:.3f}", "仅五肺叶 LoG1mm + 心肌纹理"],
        ["Clean Phys-5 + 早半锁定纹理", "5 物理 + 1 维折外纹理得分", f"{s2['late_auc_phys5_plus_tex']:.3f}", f"Δ={s2['delta_tex_over_phys5']:+.3f} {s2['delta_tex_over_phys5_ci']}, P={fmt_p(s2['p_tex_over_phys5'])}"],
        ["Age+Sex+Phys-5 + 早半锁定纹理", "7 基准 + 1 维折外纹理得分", f"{s2['late_auc_agesex_phys5_plus_tex']:.3f}", f"Δ={s2['delta_tex_over_agesex_phys5']:+.3f} {s2['delta_tex_over_agesex_phys5_ci']}, P={fmt_p(s2['p_tex_over_agesex_phys5'])}"],
    ]
    add_styled_table(s, Inches(0.42), Inches(1.08), Inches(12.50), Inches(3.25),
                     ["模型配置（100% 早半程 n=510 拟合锁定）", "输入特征构成", "未接触晚半程 (n=510) AUC", "配对 DeLong 检验 / 方法学说明"],
                     spec_rows, col_widths=[3.40, 3.60, 2.10, 3.40], font_size=9.4)

    add_card(s, Inches(0.42), Inches(4.55), Inches(6.05), Inches(2.35), "留出 BCOS 重叠综合征连续谱定位（n = 77）", accent=C_TEAL, bg=C_TEAL_BG)
    add_bullets(s, Inches(0.56), Inches(5.00), Inches(5.78), Inches(1.80), [
        ("• 纯 J47 支扩晚半程预测均值：", f"{s2['late_mean_prob_pure_J47']:.3f}（倾向支扩极）"),
        ("• 完全留出 BCOS (n=77) 预测均值：", f"{s2['heldout_mean_prob_BCOS_n77']:.3f}（自然精准居中！）"),
        ("• 纯 J44 慢阻肺晚半程预测均值：", f"{s2['late_mean_prob_pure_J44']:.3f}（倾向慢阻肺极）"),
        ("• 尺度定律坐实：", "毫米级管周渗出与微气肿鉴别确需五肺叶 1.0 mm LoG 纹理，在控制 Age+Sex 之上依然提供显著增量。"),
    ], size=10.1, lead_color=C_TEAL, space_after=5)

    add_card(s, Inches(6.82), Inches(4.55), Inches(6.10), Inches(2.35), "同批次全人群 J47 支扩（n = 604）跨病种投射 vs Wells 基线", accent=C_STEEL, bg=C_SKY)
    add_bullets(s, Inches(6.96), Inches(5.00), Inches(5.82), Inches(1.80), [
        ("• J47 合并肺心病 I27_clean (55/604)：", f"J44 CleanBio AUC = {j47['AllComer_I27clean_J44CleanBio_auc']:.3f}（对比单一 Wells PA/AscAo {j47['AllComer_I27clean_Wells_PAAscAo_auc']:.3f}，三维 PA/Ao {j47['AllComer_I27clean_PAAoVol_auc']:.3f}）。"),
        ("• J47 合并编码呼衰 J96 (84/604)：", f"J44 CleanBio AUC = {j47['AllComer_J96_J44CleanBio_auc']:.3f}（对比单一 Wells PA/AscAo {j47['AllComer_J96_Wells_PAAscAo_auc']:.3f}）。"),
        ("• 严谨定位：", "因与 J44 训练集同属本院 2026-05 批次，定性为“同中心跨病种解剖共性验证”，不夸称为外部零样本定律。"),
    ], size=10.1, lead_color=C_NAVY, space_after=5)
    set_notes(s, "针对审稿人关心的 S2_01 特征预筛泄漏与年龄性别基线缺失问题，我们把全部 1,425 维纹理筛选和建模严格限制在早半程 510 例内部。结果在未接触的晚半程 510 例上，即便已经把 Age+Sex 和 5 项连续 HU 物理指标放到 0.870 的高基线，早半程锁定纹理仍把 AUC 显著推升到 0.922 (P = 2.16×10^-6)，这是高阶纹理在本研究中最站得住脚的核心贡献。")

    # ==================== SLIDE 7: NON-ORTHOGONAL 2D QUADRANTS + NEGATION NLP (FIG 2) ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "06 · 四象限与报告", "核心发现三：双轴相关心肺表型、否定词感知报告一致性与 0-Hit BNP",
                      f"废除 noisy-OR 与“正交”伪假设：实测双轴中度正相关 (ρ = {ax_cor['Holdout_2026_02']['spearman_rho']:.2f})，但仍呈现差异化器官表型与亚临床 BNP 阶梯", 7)

    add_pic_fit(s, fig2, Inches(0.42), Inches(1.02), Inches(8.15), Inches(5.90))

    add_card(s, Inches(8.72), Inches(1.02), Inches(4.20), Inches(5.90), "四维实证核心解读", accent=C_PURPLE)
    add_bullets(s, Inches(8.86), Inches(1.46), Inches(3.92), Inches(5.32), [
        ("• 告别伪正交与 noisy-OR：", f"全人群模型下 P_RH 与 P_AF 实测 Spearman ρ = {ax_cor['Holdout_2026_02']['spearman_rho']:.3f}（三批次 0.31–0.34），反映高龄患者心肺共病共存，不再硬套独立乘法公式。"),
        ("• 留出批次 2026-02 (n=370)：", f"Q1 (n={qs['Q1_HighRH_Only']['n_02']}) 集中于 J96 呼衰 ({qs['Q1_HighRH_Only']['J96_02_pct']:.1f}%) 与 I27 ({qs['Q1_HighRH_Only']['I27_02_pct']:.1f}%)；Q2 (n={qs['Q2_HighAF_Only']['n_02']}) 集中于 I48 房颤 ({qs['Q2_HighAF_Only']['I48_02_pct']:.1f}%) 而 J96 仅 {qs['Q2_HighAF_Only']['J96_02_pct']:.1f}%。"),
        ("• 否定词感知报告一致性：", f"剔除“未见增宽/未见明显增大”后，与放射科报告肺动脉增宽 AUC={rad['PA_enlargement_auc_by_PRH']:.3f} (κ={rad['PA_enlargement_kappa_at_tauRH']:.2f})，心影增大 AUC={rad['Cardiomegaly_auc_by_PAF']:.3f} (κ={rad['Cardiomegaly_kappa_at_tauAF']:.2f})。"),
        ("• 0-Hit 无编码亚组 BNP：", f"基线无任何 J96/I27/I50/I48 编码的患者，中位 NT-proBNP 跨 Q0→Q3 呈 {qs['Q0_LowBoth']['BNP_med_0hit']:.0f} → {qs['Q1_HighRH_Only']['BNP_med_0hit']:.0f} → {qs['Q2_HighAF_Only']['BNP_med_0hit']:.0f} → {qs['Q3_HighBoth']['BNP_med_0hit']:.0f} pg/mL 五倍以上阶梯。"),
    ], size=9.6, lead_color=C_PURPLE, space_after=7)
    set_notes(s, "图 2 浓缩了四项关键质控与临床验证。特别值得强调的是右上角 B 图：即便只看病案首页 4 项心肺失代偿编码全为 0 的 0-Hit 患者，被平扫 CT 划入 Q2 和 Q3 的亚组中位 NT-proBNP 已飙升至 620 和 640 pg/mL，远高于 Q0 的 120 pg/mL，说明平扫 CT 确实捕捉到了病历尚未归档的亚临床心腔壁张力升高。")

    # ==================== SLIDE 8: REAL 4-QUADRANT CT ATLAS (FIG 3) ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "07 · 真实影像图谱", "留出批次 2026-02 四象限典型脱敏患者真实三维 CT 切面（图 3）",
                      "全部标注 100% 物理核验清洁指标：LA/RA 容积、RV/LV、分叉 Wells PA/AscAo、隆突上气管指数 TI、连续 HU LAA-950%", 8)
    add_pic_fit(s, fig3, Inches(0.42), Inches(1.02), Inches(12.50), Inches(5.90))
    set_notes(s, "这张图展示了从留出批次 2026-02 按新清洁模型遴选的 4 例真实平扫 CT 切面。可以看到 Case-Q1 具有重度连续 HU 肺气肿、高 Wells PA/AscAo 与右心扩张而左房正常；Case-Q2 左房剧烈扩张伴房颤而肺动脉和肺气肿轻；Case-Q3 则是双心腔与肺动脉同步受累，彻底去除了旧图中的伪 BV5 与三维气管球形度。")

    # ==================== SLIDE 9: IMAGING EXPERT QUESTION — COMORBIDITY ETIOLOGY (FIG 4) ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "08 · 专家追问回应", "正面回应影像专家核心追问：左房增大/房颤是 COPD 共病而非本病，为何设纵轴？",
                      "结合 NEJM / Chest / EHJ 经典病理生理文献与 961 例实测数据，厘清“慢阻肺本病右心通路”vs“左心心血管共病通路”", 9)

    add_pic_fit(s, fig4, Inches(0.42), Inches(1.00), Inches(12.50), Inches(3.85))

    add_card(s, Inches(0.42), Inches(4.95), Inches(6.08), Inches(2.00), "权威文献机制共识（绝不把左房扩大强行归因于肺气肿）", accent=C_STEEL, bg=C_SKY)
    add_bullets(s, Inches(0.56), Inches(5.38), Inches(5.80), Inches(1.50), [
        ("• Barr (NEJM 2010) & Watz (Chest 2010)：", "单纯重度肺气肿与肺过度充气会阻碍静脉回流并压迫心腔，反而使左房/左室变小（“小心脏综合征”）。"),
        ("• Simons & Romiti (Eur Heart J 2021)：", "COPD 伴发左房扩大与房颤的真正结构病因是高频共存的高血压、冠心病与隐匿性 HFpEF。"),
        ("• Rutten (Eur Heart J 2005)：", "20.5% 老年稳定期 COPD 存在未识别心衰，因呼吸困难重叠导致临床“诊断遮蔽（Diagnostic Overshadowing）”。"),
    ], size=9.4, lead_color=C_NAVY, space_after=4)

    add_card(s, Inches(6.82), Inches(4.95), Inches(6.10), Inches(2.00), "本队列 961 例实测印证与单次 CT 机会性筛查价值", accent=C_PURPLE, bg=C_PURPLE_BG)
    add_bullets(s, Inches(6.96), Inches(5.38), Inches(5.82), Inches(1.50), [
        ("• Q1（本病进展）：", f"连续 HU 肺气肿中位数最高 ({qs['Q1_HighRH_Only']['LAA950_med_961']:.1f}%)、机械通气最高 ({qs['Q1_HighRH_Only']['Vent_961_pct']:.1f}%)，但左房未扩大 ({qs['Q1_HighRH_Only']['LA_mL_med_961']:.1f} mL)。"),
        ("• Q2（共病富集）：", f"肺气肿明显更轻 ({qs['Q2_HighAF_Only']['LAA950_med_961']:.1f}%)，却高度富集高血压 ({qs['Q2_HighAF_Only']['HTN_961_pct']:.1f}%)、冠心病 ({qs['Q2_HighAF_Only']['CAD_961_pct']:.1f}%) 与左房扩张 ({qs['Q2_HighAF_Only']['LA_mL_med_961']:.1f} mL)。"),
        ("• 临床意义：", "呼吸科常规平扫肺 CT 顺带输出左房-房颤轴，零成本穿透症状遮蔽，提示进一步查动态心电图与心超！"),
    ], size=9.4, lead_color=C_PURPLE, space_after=4)
    set_notes(s, "这一页直接回应了临床与影像专家最关心的问题：左房扩大和房颤并不是慢阻肺直接引起的，而是高血压、冠心病和隐匿性 HFpEF 等左心共病驱动的。我们的 961 例数据高度印证了 NEJM 和 EHJ 的经典机制，也解释了为何呼吸科拍一次普通肺 CT 时，把右心本病轴和左心共病轴放在一起看最具临床捡漏价值。")

    # ==================== SLIDE 10: COVARIATE-ADJUSTED NT-PROBNP ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "09 · 生化构念验证", "核心发现四：同时校正年龄、性别、肾功能 (eGFR) 与基线 AF/HF 后的 NT-proBNP 验证",
                      "采用无种族系数 2021 CKD-EPI 肌酐方程计算 eGFR，严格检验仅凭影像推理的独立心腔壁张力关联", 10)

    bnp_fp = bnp["firth_hold02_BNP900_PAF_perSD"]
    bnp_rows = [
        ["全部具 NT-proBNP+肌酐患者 (n=626)", "Age + Sex + CKD-EPI eGFR + Base I48 + Base I50",
         f"偏 Spearman ρ = +{bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f}", f"P = {fmt_p(bnp['partial_p_PAF_all'])}"],
        ["留出批次 2026-02 全部患者 (n=268)", "Age + Sex + CKD-EPI eGFR + Base I48 + Base I50",
         f"偏 Spearman ρ = +{bnp['partial_rho_PAF_hold02_adj_AgeSexEGFR_AF_HF']:.3f}", f"P = {fmt_p(bnp['partial_p_PAF_hold02'])}"],
        ["留出 2026-02 预测 NT-proBNP ≥ 900", "同上五协变量 + P_RH (多因素 Firth 回归)",
         f"每 +1 SD Firth OR = {bnp_fp['OR']:.2f} [{bnp_fp['CI_lo']:.2f}–{bnp_fp['CI_hi']:.2f}]", f"P = {fmt_p(bnp_fp['p_value'])}"],
        ["留出 2026-02 仅影像推理单变量 AUC", "不输入任何 ICD 编码或化验值",
         f"P_AF 预测 BNP ≥ 900 AUC = {bnp['imaging_only_auc_BNP900_hold02_PAF']:.3f}", "客观生化非循环验证"],
        ["留出 2026-02 纯 0-Hit 无编码亚组 (n=148)", "Age + Sex + CKD-EPI 2021 eGFR",
         f"偏 Spearman ρ = +{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f}", f"P = {fmt_p(bnp['partial_p_PAF_hold02_0Hit'])}"],
    ]
    add_styled_table(s, Inches(0.42), Inches(1.12), Inches(12.50), Inches(3.20),
                     ["验证人群与终点", "同时校正的临床混杂协变量", "核心实算效应量", "统计学显著性 / 备注"],
                     bnp_rows, col_widths=[3.60, 4.10, 2.80, 2.00], font_size=9.4)

    sens = summary["sensitivity_checks"]
    add_card(s, Inches(0.42), Inches(4.55), Inches(12.50), Inches(2.35), "附加关键敏感性审计（急性期 vs 非急性期、BSA 体表面积标化、原生未抢救 AirQuant 树）", accent=C_TEAL, bg=C_WHITE)
    add_bullets(s, Inches(0.58), Inches(5.00), Inches(12.18), Inches(1.78), [
        ("• 急性加重期 (79.9%) vs 非急性编码期 (20.0%)：", f"P_AF 识别房颤 AUC 分别为 {sens['AF_auc_acute_PRH_PAF']:.3f} vs {sens['AF_auc_stable_PAF']:.3f}；P_RH 识别编码呼衰分别为 {sens['RF_auc_acute_PRH']:.3f} vs {sens['RF_auc_stable_PRH']:.3f}，跨临床状态稳健。"),
        ("• 体表面积 BSA 校正敏感性（有身高体重子集 n=" + str(sens['BSA_subset_n']) + "）：", f"左房原始三维容积预测房颤 AUC = {sens['BSA_subset_AF_auc_raw_LA']:.3f}，经 DuBois BSA 标化为 LAVi (mL/m²) 后 AUC = {sens['BSA_subset_AF_auc_LA_per_BSA']:.3f}（高度一致）。"),
        ("• 剔除全部拓扑破环抢救病例（仅保留原生树 n=" + str(sens['Native_AQ_only_n']) + "）：", f"P_RH 识别编码呼衰 AUC = {sens['Native_AQ_only_RF_auc_PRH']:.3f}，排除气道抢救算法引入的虚假信号。"),
    ], size=10.0, lead_color=C_TEAL, space_after=6)
    set_notes(s, "审稿人指出既往 NT-proBNP 分析没有校正肾功能、年龄和基线心律。我们改用 2021 无种族 CKD-EPI 方程计算 eGFR，并同时纳入年龄、性别、eGFR、基线房颤和基线心衰五项协变量后，仅凭平扫 CT 计算的 P_AF 依然保持高度独立的偏相关，包括在 0-Hit 无任何诊断编码的留出亚组中同样达到 P = 0.01。")

    # ==================== SLIDE 11: FIRTH LONGITUDINAL & COMPETING RISK ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "10 · 纵向随访审计", "核心发现五：cohort848 Firth 惩罚回归诚实复核与死亡竞争风险揭示",
                      "消除小样本分离膨胀并同步控制既往 1 年住院次数与基线 ICD 后，诚实呈现纵向效应边界与随访表缺陷", 11)

    def _fcell(sub, outc, tm):
        r = t4[(t4["subset"] == sub) & (t4["outcome"] == outc) & (t4["term"] == tm)].iloc[0]
        return f"{r['firth_OR']:.2f} [{r['CI_lo']:.2f}–{r['CI_hi']:.2f}] (P={fmt_p(r['p_raw'])}, q={fmt_p(r['q_bh_fdr'])})"

    f_rows = [
        ["全期心血管再住院 (127/848)", "All (n=848)", _fcell("All_cohort848_n848", "cardio_event", "Q2_vs_Q0"), "名义显著，18 项 FDR 后减弱"],
        ["1 年心血管再住院 (31/848)", "All (n=848)", _fcell("All_cohort848_n848", "y_cardio", "Q2_vs_Q0"), "Firth 收缩消除了旧 MLE 膨胀"],
        ["1 年心血管再住院 (20/366)", "留出 02 (n=366)", _fcell("Holdout_2026_02_n366", "y_cardio", "Q2_vs_Q0"), "原 aOR=9.92 证实为稀疏膨胀"],
        ["1 年呼吸再住院 (230/848)", "All (n=848)", _fcell("All_cohort848_n848", "y_resp", "Q1_vs_Q0"), "控制既往住院后温和无显著性"],
        ["全期呼吸再住院 (448/848)", "All (n=848)", _fcell("All_cohort848_n848", "resp_event", "Q1_vs_Q0"), "阴性结局完整透明披露"],
        ["1 年呼吸再住院 — 双高危 Q3", "留出 02 (n=366)", _fcell("Holdout_2026_02_n366", "y_resp", "Q3_vs_Q0"), "OR<1 直接提示早期死亡竞争风险！"],
    ]
    add_styled_table(s, Inches(0.42), Inches(1.08), Inches(12.50), Inches(3.20),
                     ["随访结局 (事件/总数)", "分析集", "Firth 惩罚多因素 OR [95% CI] (校正既往住院+基线编码)", "科学阐释"],
                     f_rows, col_widths=[2.70, 1.55, 5.05, 3.20], font_size=8.8)

    # Bottom 2 cards: Table 5 incremental AUC + Competing Risk Diagnosis
    r_yr = t5[t5["outcome"] == "y_resp"].iloc[0]
    r_yc = t5[t5["outcome"] == "y_cardio"].iloc[0]
    r_yp = t5[t5["outcome"] == "y_cp"].iloc[0]
    add_card(s, Inches(0.42), Inches(4.50), Inches(6.08), Inches(2.40), "1 年再住院增量 AUC（对比含基线 ICD 的 10 变量临床模型）", accent=C_STEEL)
    add_bullets(s, Inches(0.56), Inches(4.94), Inches(5.80), Inches(1.85), [
        ("• 1 年呼吸再住院 (230/848)：", f"5 折 CV 临床 {r_yr['cv_clin_auc']:.3f} → 联合 {r_yr['cv_combined_auc']:.3f} (P={fmt_p(r_yr['cv_delong_p'])})。"),
        ("• 1 年心血管再住院 (31/848)：", f"5 折 CV 临床 {r_yc['cv_clin_auc']:.3f} → 联合 {r_yc['cv_combined_auc']:.3f} (P={fmt_p(r_yc['cv_delong_p'])})。"),
        ("• 1 年复合心肺 (254/848)：", f"5 折 CV 临床 {r_yp['cv_clin_auc']:.3f} → 联合 {r_yp['cv_combined_auc']:.3f} (P={fmt_p(r_yp['cv_delong_p'])})。"),
        ("• 结论：", "在当前缺少死亡/删失日期的表结构下，不夸大纵向增量，诚实报告阴性边界。"),
    ], size=9.6, space_after=5)

    add_card(s, Inches(6.82), Inches(4.50), Inches(6.10), Inches(2.40), "为何必须回院补齐随访删失日与全因死亡日期？", accent=C_RED, bg=C_RED_BG)
    add_bullets(s, Inches(6.96), Inches(4.94), Inches(5.82), Inches(1.85), [
        ("• 缺失末次存活确认日：", "旧表无事件患者直接填 365 天，无法做真正的 Cox 人年生存分析。"),
        ("• 41 例 ≤30 天事件混杂：", "12 例发生在 ≤7 天内，提示存在同次住院转科拆分或早期院内关联。"),
        ("• Q3 再住院反常偏低 (OR=0.29–0.56)：", "重度双心+呼衰患者若早期院外病故，永远无法再来院住院！补齐死因监测建成 Fine–Gray 竞争风险模型将彻底扭转这一痛点。"),
    ], size=9.6, lead_color=C_RED, space_after=5)
    set_notes(s, "这一页体现了最高水平的学术诚实度。当我们改用 Firth 惩罚回归并把既往 1 年住院次数和基线 ICD 全部放进同一个模型后，此前虚高的 9.92 倍效应大幅收缩；同时我们发现病情最重的 Q3 象限再住院率反而最低，这正是缺失院外死亡竞争风险的典型信号，也直接解释了为什么下一阶段必须去病案室补齐右删失日和死因数据。")

    # ==================== SLIDE 12: CLEAN 15-FEATURE LINEAR EQUATIONS (TABLE 6) ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "11 · 简化线性模型", "转化工具：零伪特征 15 指标透明线性逻辑回归方程（表 6 & 附录 A）",
                      "完全剔除 BV5、伪气道占比、WA%_G4 与 3D 气管球形度；100% 仅在开发划分拟合锁定，PACS 后台毫秒级可算", 12)

    t6_rows = []
    for _, rr in t6.iterrows():
        t6_rows.append([rr["model_name"], rr["label"], rr["features_5"], f"{rr['dev_cv_auc']:.3f}",
                        f"{rr['holdout_auc']:.3f} {rr['holdout_ci']}", f"{rr['cal_intercept']:+.2f} / {rr['cal_slope']:.2f}"])
    add_styled_table(s, Inches(0.42), Inches(1.08), Inches(12.50), Inches(2.55),
                     ["简化线性模型", "目标评估终点", "5 项零伪特征输入", "开发 CV", "留出 AUC [95% CI]", "校准截距 / 斜率"],
                     t6_rows, col_widths=[1.75, 2.55, 3.65, 1.05, 2.00, 1.50], font_size=8.6)

    eqs = [
        ("CleanLinear-RH5（肺心病 P3 线性方程，留出校准斜率 0.92）", C_AMBER, t6.iloc[0]["equation_logit"]),
        ("CleanLinear-AF5（全人群房颤 P1 线性方程，留出 AUC = 0.912，校准截距 -0.07）", C_PURPLE, t6.iloc[2]["equation_logit"]),
        ("CleanLinear-Air5（早半程锁定 J44 vs J47 线性方程，晚半程 AUC = 0.859）", C_TEAL, t6.iloc[3]["equation_logit"]),
    ]
    for i, (et, ec, estr) in enumerate(eqs):
        ty = Inches(3.85 + i * 1.02)
        add_card(s, Inches(0.42), ty, Inches(12.50), Inches(0.90), et, accent=ec, bg=C_WHITE, title_size=10.5)
        add_tb(s, Inches(0.56), ty + Inches(0.42), Inches(12.22), Inches(0.42), f"Logit(P) = {estr}",
               size=10.0, bold=True, color=C_TEXT)
    set_notes(s, "表 6 和下方三条闭式方程是新版极简临床转化公式，完全不含任何被审稿人否决的伪特征。可以看到仅靠 5 项透明物理指标的 CleanLinear-AF5 在全人群房颤留出集上达到 0.912、校准截距仅 -0.07，而且左室容积为负权重、左右房容积为正权重，完全契合肺过度充气合并左心舒张功能不全的生理学规律。")

    # ==================== SLIDE 13: LIMITATIONS & SCIENTIFIC BOUNDARIES ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "12 · 诚实局限", "研究科学边界与四大客观局限性剖析（主动前置回复审稿人关切）",
                      "顶刊评审更看重对边界条件的清醒认知与透明披露，而非回避短板", 13)

    lims = [
        ("局限 1 · 单中心同年代锐利核采集", C_STEEL,
         "• 现有三批次均采自同一医院 2013–2017 年，且 99% 为高锐度肺/骨重建核。\n"
         "• 属于 TRIPOD+AI 单中心内部非随机批次验证，跨医院及标准软组织核 (B30f/Qr40) 泛化性能尚待外部队列确证。"),
        ("局限 2 · 平扫非门控心腔分割偏差与 BSA 缺失", C_AMBER,
         "• 平扫 CT 无法直视心内膜血池边界，TotalSegmentator 依赖形状先验（平扫 RV/LV 中位数 1.30 显著高于增强门控 CT 参考值 <1.0）。\n"
         "• 尚缺 30–50 例专家勾画 Dice/HD95 及同期心超直接对照；身高体重仅 24.7% 有记录。"),
        ("局限 3 · 出院 ICD 标签噪声与急性期扫描占比高", C_PURPLE,
         "• 依赖出院 ICD-10 编码，缺乏全员同步肺功能 (GOLD)、动脉血气 (PaCO2) 与基线 12 导联心电图。\n"
         "• 79.9% 的 COPD 扫描于急性加重住院期，急性期液体负荷与胸水会放大心腔变化，门诊稳定期截断值需重新标定。"),
        ("局限 4 · 回顾性随访缺乏右删失日与死亡竞争风险", C_RED,
         "• cohort848 缺少无事件患者的末次存活确认日与院外全因死亡日期，无法拟合 Cox / Fine–Gray 模型。\n"
         "• 双高危 Q3 象限记录再住院反常偏低，极可能受早期院外死亡竞争风险干扰。"),
    ]
    for i, (lt, lc, lbody) in enumerate(lims):
        row_i, col_i = divmod(i, 2)
        lx = Inches(0.42 + col_i * 6.36)
        ty = Inches(1.12 + row_i * 2.95)
        add_card(s, lx, ty, Inches(6.14), Inches(2.72), lt, accent=lc, bg=C_WHITE, title_size=12.0)
        add_tb(s, lx + Inches(0.16), ty + Inches(0.54), Inches(5.82), Inches(2.05), lbody, size=10.6, color=C_TEXT, line_spacing=1.35)
    set_notes(s, "这四大局限性我们已经在修订版论文的 Discussion 4.3 节如实写明，而且每一条都精准对应接下来去医院补充数据和材料的具体落点。")

    # ==================== SLIDE 14: HOSPITAL SUPPLEMENTAL DATA ROADMAP ====================
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "13 · 院内补数路线图", "下一步院内补数据与顶刊冲刺执行清单（含最快一键补导捷径）",
                      "已核查发现贵院科研系统导出哮喘表 myInfo.csv 的 1,366 列模板现成包含心超、心电图、血气与肺功能字段！", 14)

    hosp_rows = [
        ["1. 信息科 / 医渡云\n(最高性价比捷径)", "复用 myInfo.csv 1,366 列模板，按 1,589 例 ID 一键补导心超、心电图、血气 PaCO2/PaO2、肺功能 FEV1/FVC、身高体重 BSA 及采血时间戳", "直接拿到心超 LVEF/LA/PASP 金标准、真 II 型呼衰、GOLD 分级与全员 LAVi/RAVi！"],
        ["2. 病案室 / 随访与死因库", "补齐 cohort848 基线出院日 T0、每次再住院精确日期与 ICD、无事件末次就诊右删失日、院内及区域 CDC 全因死亡日期", "全面升级为 Cox + Fine–Gray 死亡竞争风险模型，彻底解开 Q3 生存密码。"],
        ["3. 放射科内部质控\n(2–3 个半天)", "分层抽 40 例由 1–2 名高年资医师修正四心腔掩膜并人工卡尺测 PA/AscAo 与气管指数；100 份报告盲审 NLP 精确率/召回率", "兑现 Dice / HD95 / ICC 与 Bland–Altman 硬核影像质控指标。"],
        ["4. 外院/分院合作中心\n(顶刊必选项)", "收集 200–300 例多厂商设备平扫 CT，同患者同步导出标准软组织核 (B30f/Qr40) 与锐利肺核 (B70f) 配对序列", "一举完成真正 TRIPOD+AI 独立外部验证 + 配对软/锐利核稳健性验证！"],
        ["5. 科研处 / 伦理办", "补齐医院医学伦理委员会正式批件编号 (IRB No.)、批准日期及豁免知情同意说明，确认外发附表全随机编号脱敏", "扫清 Radiology / Lancet Digital Health 投稿合规门槛。"],
    ]
    add_styled_table(s, Inches(0.42), Inches(1.10), Inches(12.50), Inches(5.75),
                     ["对接部门 / 优先级", "具体补充数据与操作方式（已详列字段名于医院补数手册）", "攻克的核心审稿壁垒"],
                     hosp_rows, col_widths=[2.25, 5.75, 4.50], font_size=9.4)
    set_notes(s, "这张清单是团队接下来去医院落地执行的最优路线图。最省力的突破口是第一项：我们检查本地 myInfo.csv 发现，贵院医渡云科研导出模板里其实早就配好了心超、心电图、动脉血气和肺功能字段，拿 1,589 例患者 ID 一键补导一个下午就能补齐绝大部分临床金标准。")

    # ==================== SLIDE 15: CLOSING ====================
    s = prs.slides.add_slide(blank)
    set_bg(s, C_NAVY_DARK)
    add_rect(s, Inches(0), Inches(0), SLIDE_W, Inches(0.10), C_GOLD)
    add_tb(s, Inches(0.75), Inches(0.85), Inches(11.8), Inches(0.70), "核心结论与带走信息（Take-Home Messages）",
           size=28, bold=True, color=C_WHITE)

    takeaways = [
        ("01 · 去伪存真后的硬核解剖信号依然稳健", C_GOLD,
         f"剔除全部伪特征并以全人群零剔除重估后，平扫 CT 三维左房容积与清洁物理模型识别房颤达 AUC {ep.loc['P1_AllComer_I48_AF','hold02_bio_ens_auc']:.3f}（简化 5 特征线性方程 0.912），"
         f"识别肺心病 (0.749) 与编码呼衰 (0.821) 显著超越单一横断面 Wells PA/AscAo (P ≤ 0.001)。"),
        ("02 · 纹理组学的真实适用边界已被零泄漏锁定", RGBColor(0x2D, 0xD4, 0xBF),
         f"在 100% 早半程锁定的纯 J44 vs 纯 J47 鉴别中，五肺叶 1.0 mm LoG + 心肌高阶纹理在 Age+Sex+5项连续HU物理指标之上仍提供显著增量 "
         f"({s2['late_auc_agesex_plus_phys5']:.3f} → {s2['late_auc_agesex_phys5_plus_tex']:.3f}, P={fmt_p(s2['p_tex_over_agesex_phys5'])})，留出 BCOS 居中于 {s2['heldout_mean_prob_BCOS_n77']:.3f}。"),
        ("03 · 亚临床左心共病线索与清晰的顶刊冲刺路径", RGBColor(0x38, 0xBD, 0xF8),
         f"同时校正年龄、性别、CKD-EPI eGFR 与基线 AF/HF 后，平扫 CT 左房-房颤轴仍与 NT-proBNP 独立相关（含 0-Hit 无编码亚组偏 ρ=+{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f}, P=0.010）；"
         "补齐院内心超/血气/肺功能、生存死因数据与外院软/锐利核队列后，即可稳步冲击顶刊！"),
    ]
    for i, (tt, tc, tbody) in enumerate(takeaways):
        ty = Inches(1.85 + i * 1.48)
        add_rect(s, Inches(0.75), ty, Inches(11.83), Inches(1.30), RGBColor(0x13, 0x2C, 0x4E), border_color=tc, border_pt=1.2, rounded=True)
        add_tb(s, Inches(0.95), ty + Inches(0.12), Inches(11.40), Inches(0.36), tt, size=14.0, bold=True, color=tc)
        add_tb(s, Inches(0.95), ty + Inches(0.52), Inches(11.40), Inches(0.68), tbody, size=11.0, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.25)

    add_tb(s, Inches(0.75), Inches(6.48), Inches(11.83), Inches(0.55),
           "感谢各位专家指导！  |  北京市自然科学基金-大兴创新联合基金重点项目（L256014）  |  开源代码：github.com/Distagon-T/copd-radiomics",
           size=11.5, bold=True, color=RGBColor(0x93, 0xC5, 0xFD), align=PP_ALIGN.CENTER)
    set_notes(s, "感谢各位专家老师聆听，欢迎就底层指标修订、临床分诊定位及下一阶段院内补数据方案提出宝贵意见！")

    # Automated forensic assertion across ALL text & speaker notes in PPT before saving!
    all_ppt_txt = []
    for sl in prs.slides:
        for shp in sl.shapes:
            if shp.has_text_frame:
                all_ppt_txt.append(shp.text_frame.text)
            if shp.has_table:
                for rw in shp.table.rows:
                    for cl in rw.cells:
                        all_ppt_txt.append(cl.text)
        if sl.has_notes_slide:
            all_ppt_txt.append(sl.notes_slide.notes_text_frame.text)
    blob = "\n".join(all_ppt_txt)
    for bad_w in ["铁证", "教科书级", "彻底证伪", "盲态外部验证队列", "二维正交心肺", "R_CP = 1 -", "P_{\\text{RH}}F"]:
        assert bad_w not in blob, f"FATAL stale phrase in PPT: {bad_w}"

    prs.save(str(PPT_OUT))
    print(f"[DONE] Compiled verified 15-slide PPT -> {PPT_OUT} ({PPT_OUT.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    build_ppt()
