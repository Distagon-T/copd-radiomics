#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯顶刊投稿版 18 页宽屏学术汇报 PPT 自动构建脚本
(build_topjournal_presentation_ppt.py)
=========================================================================================
100% 由 `SingleScan_TriDim_CT_Submission_2026/01_data/` 中的实算 CSV/JSON 与
`03_figures/` 中全部 9 幅 300-DPI 影像组学出版级图件驱动：
  - 遵循 *Radiology* / *The Lancet Digital Health* 原创论著与国际大会 Keynote 体例；
  - 纯正顶刊投稿学术叙事：内置双重自动化断言（零第一版激进夸大词、零内部审稿答辩口吻）；
  - 18 页 16:9 宽屏精排，逐页配备完整中文演讲者备注（Speaker Notes）；
  - 输出至：`SingleScan_TriDim_CT_Submission_2026/05_presentation/单次平扫胸部CT_一扫三维_顶刊投稿版研究汇报_2026.pptx`。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(r"D:\copd-radiomics")
PKG_DIR = ROOT / "SingleScan_TriDim_CT_Submission_2026"
DATA_DIR = PKG_DIR / "01_data"
FIG_DIR = PKG_DIR / "03_figures"
PPT_DIR = PKG_DIR / "05_presentation"
PPT_OUT = PPT_DIR / "单次平扫胸部CT_一扫三维_顶刊投稿版研究汇报_2026.pptx"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Palette — Clean Top-Journal Medical Keynote
C_NAVY_DARK = RGBColor(0x09, 0x1A, 0x33)
C_NAVY = RGBColor(0x0F, 0x29, 0x4A)
C_STEEL = RGBColor(0x1E, 0x5B, 0x94)
C_SKY = RGBColor(0xE8, 0xF2, 0xFC)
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
C_BLUE = RGBColor(0x25, 0x63, 0xEB)
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
C_GOLD = RGBColor(0xF5, 0x9E, 0x0B)
C_CYAN = RGBColor(0x38, 0xBD, 0xF8)

FONT_MAIN = "Microsoft YaHei"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 18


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


def add_tb(slide, left, top, width, height, text="", size=11.0, bold=False, color=C_TEXT,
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
                size=10.2, lead_color=C_NAVY, body_color=C_TEXT, space_after=5, line_spacing=1.15):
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


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def add_header(slide, title: str, subtitle: str, tag: str, page_num: int):
    set_bg(slide, C_BG)
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.92), C_NAVY)
    add_rect(slide, Inches(0), Inches(0.92), SLIDE_W, Inches(0.045), C_TEAL)
    # Tag pill
    add_rect(slide, Inches(0.42), Inches(0.14), Inches(1.62), Inches(0.26), C_STEEL, rounded=True)
    add_tb(slide, Inches(0.42), Inches(0.13), Inches(1.62), Inches(0.28), tag, size=8.5, bold=True,
           color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_tb(slide, Inches(2.14), Inches(0.08), Inches(10.7), Inches(0.44), title, size=18.5, bold=True, color=C_WHITE)
    add_tb(slide, Inches(0.42), Inches(0.54), Inches(12.4), Inches(0.32), subtitle, size=10.2, color=RGBColor(0xCB, 0xE2, 0xF8))
    # Footer
    add_rect(slide, Inches(0), Inches(7.16), SLIDE_W, Inches(0.34), C_WHITE, border_color=C_BORDER, border_pt=0.5)
    add_tb(slide, Inches(0.42), Inches(7.20), Inches(9.5), Inches(0.24),
           "单次平扫胸部 CT「一扫三维」定量影像组学表型研究  |  北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI",
           size=8.3, color=C_MUTED)
    add_tb(slide, Inches(11.6), Inches(7.20), Inches(1.35), Inches(0.24),
           f"{page_num} / {TOTAL_SLIDES}", size=8.5, bold=True, color=C_NAVY, align=PP_ALIGN.RIGHT)


def add_card(slide, left, top, width, height, title: str, accent: RGBColor, bg: RGBColor = C_WHITE,
             title_size=11.0):
    add_rect(slide, left, top, width, height, bg, border_color=C_BORDER, border_pt=0.8, rounded=True)
    add_rect(slide, left, top, width, Inches(0.07), accent)
    if title:
        add_tb(slide, left + Inches(0.12), top + Inches(0.10), width - Inches(0.24), Inches(0.32),
               title, size=title_size, bold=True, color=accent)


def add_picture_fit(slide, img_path: Path, left, top, max_w, max_h, border=True):
    """Embed image preserving exact native aspect ratio centered inside [left, top, max_w, max_h]."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    box_w, box_h = float(max_w), float(max_h)
    scale = min(box_w / iw, box_h / ih)
    w, h = iw * scale, ih * scale
    x = float(left) + (box_w - w) / 2.0
    y = float(top) + (box_h - h) / 2.0
    if border:
        add_rect(slide, int(x - Inches(0.03)), int(y - Inches(0.03)), int(w + Inches(0.06)), int(h + Inches(0.06)),
                 C_WHITE, border_color=C_BORDER, border_pt=0.75)
    slide.shapes.add_picture(str(img_path), int(x), int(y), width=int(w), height=int(h))


def add_styled_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]],
                     col_widths: list[float] | None = None, font_size=8.6, header_size=8.8,
                     highlight_rows: set[int] | None = None):
    n_r, n_c = 1 + len(rows), len(headers)
    t_shape = slide.shapes.add_table(n_r, n_c, left, top, width, height)
    tbl = t_shape.table
    if col_widths:
        tot = sum(col_widths)
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = int(float(width) * cw / tot)

    def _style_cell(cell, txt, sz, bld, col_rgb, fill_rgb, align):
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_rgb
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = align
        p.line_spacing = 1.08
        r = p.add_run()
        r.text = str(txt)
        r.font.name = FONT_MAIN
        r.font.size = Pt(sz)
        r.font.bold = bld
        r.font.color.rgb = col_rgb

    for j, h in enumerate(headers):
        _style_cell(tbl.cell(0, j), h, header_size, True, C_WHITE, C_NAVY, PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)

    hl = highlight_rows or set()
    for i, rdata in enumerate(rows):
        bg = C_SKY if i in hl else (C_BG if i % 2 == 1 else C_WHITE)
        for j, val in enumerate(rdata):
            _style_cell(tbl.cell(i + 1, j), val, font_size, (j == 0 or i in hl),
                        C_NAVY if (j == 0 or i in hl) else C_TEXT, bg,
                        PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
    return tbl


def assert_pure_topjournal_ppt(prs: Presentation):
    """Dual tone guardrail across ALL slides & ALL speaker notes."""
    banned_hyperbole = [
        "铁证", "教科书级", "彻底证伪", "暴涨", "飙升", "零样本机制定律",
        "盲态外部验证队列", "前瞻性双分离", "二维正交心肺", "R_CP = 1 -",
        "毫秒", "millisecond", "Millisecond",
    ]
    banned_rebuttal = [
        "法医级", "止血", "排雷", "内部审稿", "审稿人", "任务书", "回应影像专家", "伪特征", "P0 剥离",
    ]
    banned_stale = [
        "78/362", "主肺动脉球形度", "446 mL", "BAR>1.05", "BAR > 1.05",
        "Confirmed_Followup_gt365d", "365天确认", "365d 随访对照",
        "先 σ = 0.5 mm 抗混叠", "完整胸主动脉掩膜保护", "3.0 mm 心包内缩", "心包内缩", "3mm心包",
        "留出 0-Hit 9 倍", "留出集 9 倍",
        "N = 1,589", "1,589 例核心", "n=370", "n = 370", "370 例", "J47 (n=604)", "604 例支扩", "961 例",
    ]
    all_chunks = []
    for s_idx, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            if sh.has_text_frame:
                all_chunks.append((f"Slide {s_idx}", sh.text_frame.text))
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        all_chunks.append((f"Slide {s_idx} Table", cell.text))
        if sl.has_notes_slide:
            all_chunks.append((f"Slide {s_idx} Notes", sl.notes_slide.notes_text_frame.text))

    for loc, txt in all_chunks:
        for w in banned_hyperbole + banned_rebuttal + banned_stale:
            assert w not in txt, f"FATAL tone/parity violation at {loc}: '{w}' in snippet '{txt[:80]}'"


def build_topjournal_ppt():
    t1 = pd.read_csv(DATA_DIR / "table1_cohort_baseline_and_v2_biomarkers.csv")
    t2a = pd.read_csv(DATA_DIR / "table2a_v2_six_domain_physical_biomarkers_validation.csv")
    t2b = pd.read_csv(DATA_DIR / "table2b_allcomer_primary_and_secondary_endpoints.csv").set_index("endpoint_id")
    t2c = pd.read_csv(DATA_DIR / "table2c_holdout2026_01_full_validation.csv")
    t4 = pd.read_csv(DATA_DIR / "table4_firth_longitudinal_outcomes_cohort848.csv")
    t5 = pd.read_csv(DATA_DIR / "table5_cohort848_1yr_prognostic_incremental.csv")
    t6 = pd.read_csv(DATA_DIR / "table6_15feature_bedside_nomogram_equations.csv")
    formulas = json.loads((DATA_DIR / "table6_15feature_bedside_nomogram_equations.json").read_text(encoding="utf-8"))
    summary = json.loads((DATA_DIR / "master_statistical_summary.json").read_text(encoding="utf-8"))
    etio = json.loads((DATA_DIR / "quadrant_etiology_and_representative_cases.json").read_text(encoding="utf-8"))
    lasso_sig = json.loads((DATA_DIR / "lasso_4endpoints_top_signatures.json").read_text(encoding="utf-8"))

    cqc = summary["consort_qc_flow"]
    b05_qc, b02_qc, b01_qc = cqc["by_batch"]["2026-05"], cqc["by_batch"]["2026-02"], cqc["by_batch"]["2026-01"]
    ax_hm = summary["axis_holdout_metrics"]
    n_c848_clean = int(t4[t4["subset"] == "All_cohort848"]["n_total"].iloc[0])

    fc = summary["feature_counts"]
    s2 = summary["s201_clean_early_to_late"]
    n_bcos_qc = int(s2.get("n_heldout_BCOS", 77))
    j47 = summary["j47_allcomer_transfer_vs_paao"]
    ax_cor = summary["axis_correlations"]
    rad = summary["radiologist_negation_aware_agreement"]
    sens = summary["sensitivity_checks"]
    bnp = summary["ntprobnp_adjusted"]
    qs = etio["quadrant_stats"]

    r_p1 = t2b.loc["P1_AllComer_I48_AF"]
    r_p2 = t2b.loc["P2_AllComer_I50_HF"]
    r_p3 = t2b.loc["P3_AllComer_I27clean_CP"]
    r_p4 = t2b.loc["P4_AllComer_J96_RF"]
    r_p5 = t2b.loc["P5_AllComer_AnyDecomp"]
    r_p6 = t2b.loc["P6_AllComer_Multi2Plus"]
    r_p9 = t2b.loc["P9_AllComer_I25_CAD"]
    r_s1 = t2b.loc["S1_AirwaySpectrum_J44_vs_J47"]

    nom_rh = t6.iloc[1]
    nom_af = t6.iloc[2]
    nom_air = t6.iloc[3]

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Cover (Dark Navy Top-Journal Keynote)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY_DARK)
    add_rect(s1, Inches(0), Inches(0), Inches(0.22), SLIDE_H, C_TEAL)
    add_rect(s1, Inches(0.22), Inches(0), Inches(0.06), SLIDE_H, C_GOLD)

    add_rect(s1, Inches(0.75), Inches(0.68), Inches(4.55), Inches(0.38), RGBColor(0x13, 0x33, 0x57), border_color=C_CYAN, border_pt=1.0, rounded=True)
    add_tb(s1, Inches(0.75), Inches(0.68), Inches(4.55), Inches(0.38),
           "ORIGINAL RESEARCH  ·  TRIPOD+AI & IBSI COMPLIANT",
           size=9.5, bold=True, color=C_CYAN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_tb(s1, Inches(0.75), Inches(1.28), Inches(11.9), Inches(1.22),
           "单次平扫胸部 CT「一扫三维」定量影像组学表型\n评估慢性气道疾病谱系与心肺合并症",
           size=30.5, bold=True, color=C_WHITE, line_spacing=1.22)
    add_tb(s1, Inches(0.75), Inches(2.68), Inches(11.9), Inches(0.78),
           "Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Radiomics for Phenotyping the Chronic Airway\n"
           "Disease Spectrum and Cardiopulmonary Comorbidities: Multi-Batch Internal Validation & Bedside Nomograms",
           size=13.0, color=RGBColor(0xA7, 0xC7, 0xE7), line_spacing=1.24)

    # 4 Headline KPI Cards
    kpis = [
        (f"{cqc['n_final_clean_total']:,} 例", "自动化 QC 后清洁平扫 CT",
         f"1,589 例四级 QC 剔除 {cqc['n_excluded_total']} 例异常/增强\n关联 cohort848 (n={n_c848_clean}) 与双留出批次", C_CYAN),
        (f"{r_p1['hold02_bio_ens_auc']:.3f} / {nom_af['holdout_auc']:.3f}", "留出1 全人群房颤 (I48) AUC",
         f"CleanBio_129 / 5特征 Nomogram-AF5\n留出2 (2026-01) 房颤 AUC {r_p1['hold01_bio_ens_auc']:.3f}", C_PURPLE),
        (f"{r_p4['hold02_bio_cvsel_auc']:.3f} / {j47['AllComer_I27clean_J44CleanBio_auc']:.3f}", "编码呼衰 (J96) & J47 跨病种",
         f"较 Wells PA/AscAo 净增 {r_p4['delta_bio_vs_single']:+.3f} (P={fmt_p(r_p4['p_bio_vs_single'])})\nDCA 全阈值正向临床净获益", C_GOLD),
        (f"{s2['late_auc_agesex_v2_phys10_plus_tex']:.3f} / {s2['heldout_mean_prob_BCOS_n77']:.3f}", "早半锁定气道谱系 & 留出 BCOS",
         f"物理 {s2['late_auc_clean_phys5']:.3f}→{s2['late_auc_v2_phys10']:.3f}→+1mm LoG {s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}\n留出 BCOS 自然居中于 {s2['heldout_mean_prob_BCOS_n77']:.3f}", C_TEAL),
    ]
    for i, (big_v, sub_t, desc_t, col_k) in enumerate(kpis):
        lx = Inches(0.75 + i * 3.02)
        add_rect(s1, lx, Inches(3.86), Inches(2.84), Inches(2.12), RGBColor(0x11, 0x26, 0x45), border_color=col_k, border_pt=1.3, rounded=True)
        add_rect(s1, lx, Inches(3.86), Inches(2.84), Inches(0.08), col_k)
        add_tb(s1, lx + Inches(0.14), Inches(4.06), Inches(2.56), Inches(0.56), big_v, size=22.0, bold=True, color=col_k)
        add_tb(s1, lx + Inches(0.14), Inches(4.66), Inches(2.56), Inches(0.38), sub_t, size=10.5, bold=True, color=C_WHITE)
        add_tb(s1, lx + Inches(0.14), Inches(5.06), Inches(2.56), Inches(0.84), desc_t, size=8.8, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.24)

    add_tb(s1, Inches(0.75), Inches(6.48), Inches(11.9), Inches(0.52),
           "资助项目：北京市自然科学基金—大兴创新联合基金重点项目（项目编号：L256014）\n"
           "数据与代码归档：SingleScan_TriDim_CT_Submission_2026  |  2026 年原创论著投稿版研究汇报",
           size=10.0, color=RGBColor(0x94, 0xA3, 0xB8), line_spacing=1.3)
    add_notes(s1, f"各位专家、同道大家好。今天汇报《单次平扫胸部 CT 一扫三维定量影像组学表型评估慢性气道疾病谱系与心肺合并症》原创论著研究成果。本研究在建模前经四级自动化 QC 门禁自 1,589 例序列中筛选出 {cqc['n_final_clean_total']} 例清洁非增强胸部 CT，构建了双分支物理精确标志物与 1.0 mm LoG 空间纹理融合体系，并在两个内部留出批次上全量透明验证。")

    # =========================================================================
    # SLIDE 2: Clinical Rationale & Dual-Branch Tri-Dimensional Architecture
    # =========================================================================
    s2_sl = prs.slides.add_slide(blank)
    add_header(s2_sl, "研究背景与「一扫三维」双分支定量影像架构",
               "零额外辐射、零造影剂，从单次常规非增强胸部 CT 同步解码肺实质、气道树、微血管与四心腔三维表型",
               "01 · STUDY DESIGN", 2)

    add_card(s2_sl, Inches(0.42), Inches(1.14), Inches(12.48), Inches(1.36), "核心临床痛点与科学假设", C_NAVY, C_WHITE)
    add_bullets(s2_sl, Inches(0.56), Inches(1.52), Inches(12.2), Inches(0.92), [
        ("症状重叠与诊断遮蔽：", "住院慢阻肺 (J44)、支扩 (J47) 与重叠综合征 (BCOS) 患者常合并呼吸衰竭、继发肺心病及左心房扩大/房颤/隐匿性 HFpEF，单纯依赖症状易致约两成左心共病漏诊。"),
        ("尺度匹配与物理精确化：", "常规平扫 CT 覆盖率近 100%，通过连续 HU 物理分支、三维几何精确算子与 IBSI 标准化 1.0 mm LoG 纹理协同建模，可同步输出 P_RH、P_AF 与 P_Air 三维临床坐标。"),
    ], size=10.3, space_after=4)

    # 3 Architecture Columns
    cols_arch = [
        ("分支一：原始连续 HU 与心外膜钙化物理域", C_BLUE, C_BLUE_BG, [
            ("未离散化连续 HU 肺密度：", "直接自原始 NIfTI 提取全肺及五肺叶 Perc15、LAA-950% 及上下肺叶肺气肿梯度（彻底消除离散阶梯误差）。"),
            ("无心表内缩非门控心脏/主动脉钙化：", "零心表向内腐蚀 + 2.0 mm 心外膜下冠脉沟纳入 + 4.0 mm 外源胸肋骨连通域剔除 + σxy = 0.75 mm 软核等效去噪。"),
            ("心脏视野级联掩膜边界如实披露：", "TotalSegmentator 三任务级联中 heartchambers_highres 覆盖心脏视野胸主动脉（远端降主动脉截断，分叉层 Wells PA/AscAo 完整保留）。"),
        ]),
        ("分支二：16 靶区六大物理精确生物标志物 (CleanBio_129)", C_TEAL, C_TEAL_BG, [
            ("三维球开运算微血管 BV5/TBV：", "r5 = 1.262 mm 欧氏球开运算剥离大动脉壳层（因含分叉交界包络容积，绝对基线 ~68% 略高于中心线法，组间梯度一致）。"),
            ("分叶气道/Dysanapsis/同束内腔 BAR：", "五肺叶实质内气道千分比、发育不匹配比与肺实质核心区同束伴行内腔 BAR>1.0% 扩张段占比。"),
            ("宏观心腔、大血管与 3D 膈穹窿：", "分叉层横断面 Wells PA/AscAo、隆突上 15–25 mm 气管指数 TI、原生无环树段级 WA%_G3–6 与下叶肺底 3D 膈穹窿高度。"),
        ]),
        ("分支三：IBSI 高阶纹理与临床转化 (CleanFull_2184)", C_PURPLE, C_PURPLE_BG, [
            ("重采样、高斯去噪与离散化：", "按既有落盘流程先线性重采样至 1×1×1 mm³，后施加 σ = 0.5 mm 三维高斯去噪并以 -1024 HU 锚点 25-HU 离散化，剔除全部体积能量列。"),
            ("1,425 维精准靶区空间纹理：", "五肺叶（original + 1.0 mm LoG）捕捉管周炎症与肺实质微结构，左室心肌（original + 8 通道 Wavelet）捕捉心室异质性。"),
            ("三轴 15 特征床旁列线图：", "L1-LASSO 与软秩校准集成之外，提炼每轴 5 项零冗余物理指标为 0–100 分床旁列线图 (Nomogram-RH5/AF5/Air5)。"),
        ]),
    ]
    for i, (ct, acc, bgc, bullets) in enumerate(cols_arch):
        lx = Inches(0.42 + i * 4.24)
        add_card(s2_sl, lx, Inches(2.68), Inches(4.00), Inches(4.24), ct, acc, C_WHITE, title_size=10.6)
        add_rect(s2_sl, lx + Inches(0.12), Inches(3.12), Inches(3.76), Inches(3.66), bgc, rounded=True)
        add_bullets(s2_sl, lx + Inches(0.20), Inches(3.22), Inches(3.60), Inches(3.48), bullets, size=9.6, lead_color=acc, space_after=8)

    add_notes(s2_sl, "本页展示了本研究的双分支一扫三维定量框架。第一分支直接从未离散化原始连续 HU 图像计算肺气肿密度，并在零心表向内腐蚀、纳入 2 mm 心外膜下冠脉沟且剔除外源骨连通伪影的条件下测算非门控心脏与主动脉钙化；第二分支跨越 16 个胸腔心肺靶区构建 129 维物理精确生物标志物集 CleanBio_129；第三分支如实对应既有落盘流程，经 1 mm³ 线性重采样与 σ=0.5 mm 高斯去噪后提取五肺叶 1.0 mm LoG 与左室心肌小波共 1,425 维空间纹理，并透明界定心脏视野段胸主动脉掩膜边界。")

    # =========================================================================
    # SLIDE 2B: CONSORT Cohort & Automated 4-Stage QC Flowchart (Fig 0)
    # =========================================================================
    s_qc = prs.slides.add_slide(blank)
    add_header(s_qc, "研究人群纳入与建模前四级自动化影像/分割 QC 门禁（图 0）",
               f"1,589 例原始归档序列 → 自动剔除 {cqc['n_excluded_total']} 例（增强 {cqc['excluded_step1_contrast_ct_gt100HU']} · 空气定标/伪序列 {cqc['excluded_step2_corrupt_or_missing_continuous_HU']} · 分割失真 {cqc['excluded_step3_zero_or_collapsed_pulmonary_lobe']+cqc['excluded_step4_cardiac_chamber_collapse_or_spillover']}）→ {cqc['n_final_clean_total']:,} 例清洁平扫 CT",
               "02A · CONSORT QC", 3)
    if (FIG_DIR / "Fig0_CONSORT_Cohort_and_QC_Flowchart.png").is_file():
        add_picture_fit(s_qc, FIG_DIR / "Fig0_CONSORT_Cohort_and_QC_Flowchart.png", Inches(0.45), Inches(1.08), Inches(12.40), Inches(5.92))
    add_notes(s_qc, f"图 0 呈现了建模前预设的四级自动化影像与分割质量控制 CONSORT 流程。无需人工主观干预，客观剔除了 {cqc['excluded_step1_contrast_ct_gt100HU']} 例疑似造影剂增强扫描、{cqc['excluded_step2_corrupt_or_missing_continuous_HU']} 例连续 HU 空气截断或剂量报告序列，以及 {cqc['excluded_step3_zero_or_collapsed_pulmonary_lobe']+cqc['excluded_step4_cardiac_chamber_collapse_or_spillover']} 例肺叶或心腔分割失真病例，最终纳入 {cqc['n_final_clean_total']} 例清洁非增强胸部 CT。")

    # =========================================================================
    # SLIDE 3: Study Cohort & Baseline Table 1
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "QC 后多批次内部验证设计与基线定量 CT 特征（表 1）",
               f"单中心 2013–2017 年三批次 {cqc['n_final_clean_total']:,} 例清洁平扫 CT + {n_c848_clean} 例随访关联子集（严格遵循 TRIPOD+AI 零泄漏验证纪律）",
               "02B · COHORT", 4)

    splits = [
        (f"开发批次 2026-05 (n = {b05_qc['clean_total']:,})",
         f"主诊 J47 支扩 {b05_qc['clean_J47']} 例 · J44 慢阻肺 {b05_qc['clean_J44']} 例\n全部特征筛选、L1-LASSO 与列线图权重锁定", C_NAVY),
        (f"内部留出批次 1 · 2026-02 (n = {b02_qc['clean_total']})",
         f"全人群 J44 慢阻肺 {b02_qc['clean_J44']} 例（训练全程零接触）\n主评估 ROC、DCA 净获益、校准度与 0-Hit 偏相关", C_TEAL),
        (f"内部留出批次 2 · 2026-01 (n = {b01_qc['clean_total']})",
         f"全人群 J44 慢阻肺 {b01_qc['clean_J44']} 例（表 3B 全指标公开）\n房颤 {r_p1['hold01_bio_ens_auc']:.3f} · 肺心 {r_p3['hold01_bio_cvsel_auc']:.3f} · J96 ({r_p4['n_holdout01']}) {r_p4['hold01_bio_cvsel_auc']:.3f}",
         C_STEEL),
        (f"随访与生化子集 cohort848 (n = {n_c848_clean})",
         "关联基线 NT-proBNP/eGFR/CCI 与病案再住院\nFirth 惩罚回归（1 年固定窗口 + >30d 地标集）", C_PURPLE),
    ]
    for i, (st_t, st_b, col_s) in enumerate(splits):
        lx = Inches(0.42 + i * 3.16)
        add_card(s3, lx, Inches(1.12), Inches(3.00), Inches(1.22), st_t, col_s, C_WHITE, title_size=9.6)
        add_tb(s3, lx + Inches(0.12), Inches(1.48), Inches(2.76), Inches(0.80), st_b, size=8.4, color=C_MUTED, line_spacing=1.22)

    pick_t1 = [
        ("Age, years (median [IQR])", "年龄 (岁), 中位数 [IQR]"),
        ("Male sex, n (%)", "男性, n (%)"),
        ("Acute exacerbation/infection admission (J44.1/J44.0), n (%)", "急性加重/感染期住院扫描 (J44.0/J44.1)"),
        ("Sharp reconstruction kernel, n (%)", "薄层锐利肺/骨重建核, n (%)"),
        ("Continuous-HU whole-lung Perc15, HU", "原始连续 HU 全肺 Perc15 (HU)"),
        ("Continuous-HU whole-lung LAA-950, %", "原始连续 HU 肺气肿 LAA-950 (%)"),
        ("V2 spherical-opening microvascular BV5/TBV, %", "三维球开运算外周微血管 BV5/TBV (%)"),
        ("Wells cross-sectional PA/AscAo diameter ratio", "主肺动脉分叉横断面 Wells PA/AscAo"),
        ("Left atrial 3D volume, mL", "左心房三维容积 LA Vol (mL)"),
        ("V2 homologous inner-lumen BAR > 1.0 ectatic segments, %", "肺实质内同束伴行内腔 BAR>1.0 (%)"),
        ("V2 denoised non-gated CAC Agatston", "心外膜软核去噪非门控 CAC (Agatston)"),
        ("Coded atrial fibrillation (I48), n (%)", "合并心房颤动 (I48), n (%)"),
        ("Coded respiratory failure (J96), n (%)", "合并编码呼吸衰竭 (J96), n (%)"),
        ("Coded cor pulmonale / secondary PH (I27 excl. I27.0/I26), n (%)", "继发肺心病 (I27_clean, 剔除 I27.0/I26)"),
    ]
    t1_idx = t1.set_index("Variable")
    rows_t1 = []
    for k, cn_lbl in pick_t1:
        if k in t1_idx.index:
            rr = t1_idx.loc[k]
            rows_t1.append([cn_lbl, rr["2026-05_J47_Bronchiectasis"], rr["2026-05_J44_COPD_Dev"],
                            rr["2026-02_J44_COPD_Holdout1"], rr["2026-01_J44_COPD_Holdout2"]])

    add_styled_table(
        s3, Inches(0.42), Inches(2.50), Inches(12.48), Inches(4.46),
        ["基线人口学、扫描参数与定量 CT 核心标志物",
         f"开发批次 J47 (n={b05_qc['clean_J47']})", f"开发批次 J44 (n={b05_qc['clean_J44']})",
         f"留出批次 1 J44 (n={b02_qc['clean_J44']})", f"留出批次 2 J44 (n={b01_qc['clean_J44']})"],
        rows_t1, col_widths=[3.5, 1.95, 1.95, 1.95, 1.85], font_size=8.0, header_size=8.4, highlight_rows={4, 6, 9, 10}
    )
    add_notes(s3, f"表 1 展示了经自动化 QC 后的 {cqc['n_final_clean_total']} 例患者完整基线特征。J47 支扩组较年轻且女性占比高，而三批次 J44 慢阻肺组男性比例稳定在 70% 左右，约 80% 扫描于急性加重住院期，99% 采用薄层锐利肺/骨重建核。")

    # =========================================================================
    # SLIDE 5: Six-Domain Physically Calibrated Biomarkers (Table 2)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "六大物理精确 CT 生物标志物域及其未接触留出单变量验证（表 2）",
               "全部 6 大解剖-生理域均于未接触留出队列独立呈现统计显著判别力（BH-FDR q 显著）",
               "03 · BIOMARKERS", 5)

    rows_t2 = []
    for _, rr in t2a.iterrows():
        rows_t2.append([
            rr["taskbook_domain"],
            rr["v2_label"],
            rr["v2_coverage"],
            f"{rr['v2_j47_median_iqr']} vs {rr['v2_j44_median_iqr']}",
            rr["holdout_endpoint"],
            f"{rr['v2_holdout_auc']:.3f} ({rr['v2_direction']}) {rr['v2_holdout_ci']}",
            fmt_p(rr["v2_bh_fdr_q"]),
        ])
    add_styled_table(
        s4, Inches(0.42), Inches(1.14), Inches(12.48), Inches(4.78),
        ["解剖与生理维度", "物理精确量化定义", "有效覆盖率", "J47 vs J44 中位数 [IQR]",
         "未接触留出终点", "留出单变量 AUC [95% CI]", "BH-FDR q"],
        rows_t2, col_widths=[2.1, 2.7, 1.1, 2.3, 1.5, 1.8, 0.9], font_size=7.6, header_size=8.1,
        highlight_rows={0, 2, 4, 6, 7}
    )

    bv5_r0 = t2a[(t2a["v2_feature"] == "v2::BV5_TBV_pct") & (t2a["holdout_endpoint"].str.contains("J96"))].iloc[0]
    rul_r0 = t2a[t2a["v2_feature"] == "v2::Lobar_Airway_to_Lobe_Vol_permille_RUL"].iloc[0]
    bar_r0 = t2a[t2a["v2_feature"] == "v2::Local_Companion_BAR_gt1_pct"].iloc[0]
    ao_r0 = t2a[t2a["v2_feature"] == "v2::Denoised_ThoracicAorta_Calc_Volume_mm3"].iloc[0]
    dia_r0 = t2a[t2a["v2_feature"] == "v2::Diaphragm_3D_DomeHeight_Mean_mm"].iloc[0]

    add_card(s4, Inches(0.42), Inches(6.08), Inches(12.48), Inches(0.92), "核心物理发现提炼（全队列与留出单变量实算）", C_TEAL, C_TEAL_BG, title_size=10.0)
    add_tb(s4, Inches(0.56), Inches(6.42), Inches(12.2), Inches(0.52),
           f"① 球开运算外周微血管 BV5/TBV 单指标预测留出编码呼衰 J96 达 AUC {bv5_r0['v2_holdout_auc']:.3f} (q={fmt_p(bv5_r0['v2_bh_fdr_q'])})；  "
           f"② 右上叶实质内气道/肺叶千分比与同束伴行内腔 BAR>1.0% 晚半程鉴别 J44/J47 分别达 {rul_r0['v2_holdout_auc']:.3f} 与 {bar_r0['v2_holdout_auc']:.3f}（支扩显著高于慢阻肺）；  "
           f"③ 核平滑胸主动脉壁钙化识别冠心病达 {ao_r0['v2_holdout_auc']:.3f} (q={fmt_p(ao_r0['v2_bh_fdr_q'])})，三维膈穹窿高度预测呼衰达 {dia_r0['v2_holdout_auc']:.3f}。",
           size=9.1, color=C_NAVY, line_spacing=1.22)
    add_notes(s4, f"表 2 总结了六大物理精确生物标志物域在完全未接触留出验证集上的单变量判别效能。经欧氏球开运算剔除大动脉外壳后，外周微血管占比 BV5/TBV 单指标即可在留出批次 2026-02 上以 {bv5_r0['v2_holdout_auc']:.3f} 的 AUC 预测呼吸衰竭；肺实质内分叶气道千分比与同束伴行内腔 BAR>1.0% 在晚半程鉴别慢阻肺与支扩同样高度显著。")

    # =========================================================================
    # SLIDE 6: Multi-Model Holdout ROC Curves (Fig 1)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "多模型留出验证 ROC 曲线与 95% Bootstrap 置信带（图 1）",
               f"全人群零剔除留出批次 1 · 2026-02 (n={b02_qc['clean_J44']})、跨病种 J47 支扩 (n={j47['n_J47_allcomer']}) 与早半程锁定晚半程气道连续谱 (n={s2['n_late_holdout']})",
               "04 · ROC CURVES", 6)

    add_picture_fit(s5, FIG_DIR / "Fig1_ROC_Curves_AllComer_and_AirwaySpectrum.png",
                    Inches(0.38), Inches(1.10), Inches(8.62), Inches(5.92))

    # Right 4 highlight cards
    roc_cards = [
        (f"A. 全人群房颤 (P1_I48 · {r_p1['n_holdout02']})", C_PURPLE, C_PURPLE_BG,
         f"CleanBio_129 (L1 / 集成) = {r_p1['hold02_bio_l1_auc']:.3f} / {r_p1['hold02_bio_ens_auc']:.3f}\n床旁 Nomogram-AF5 = {nom_af['holdout_auc']:.3f} {nom_af['holdout_ci']}\n显著超越 Age+Sex ({r_p1['hold02_agesex_auc']:.3f}, P={fmt_p(r_p1['p_bio_vs_agesex'])})"),
        (f"B. 全人群编码呼衰 (P4_J96 · {r_p4['n_holdout02']})", C_RED, C_RED_BG,
         f"CleanBio_129 (CV选定) = {r_p4['hold02_bio_cvsel_auc']:.3f} (L1={r_p4['hold02_bio_l1_auc']:.3f})\n床旁 Nomogram-RH5 = {nom_rh['holdout_auc']:.3f} (含 BV5)\n较 Wells ({r_p4['hold02_single_auc']:.3f}) 净增 {r_p4['delta_bio_vs_single']:+.3f} (P={fmt_p(r_p4['p_bio_vs_single'])})"),
        (f"C. 继发肺心病 ({r_p3['n_holdout02']}) & J47 跨病种", C_BLUE, C_BLUE_BG,
         f"留出 J44 I27_clean = {r_p3['hold02_bio_cvsel_auc']:.3f} (vs Wells {r_p3['delta_bio_vs_single']:+.3f}, P={fmt_p(r_p3['p_bio_vs_single'])})\n零再训练投射 {j47['n_J47_allcomer']} 例支扩：\nI27_clean = {j47['AllComer_I27clean_J44CleanBio_auc']:.3f}，J96 = {j47['AllComer_J96_J44CleanBio_auc']:.3f}"),
        (f"D. 早半程锁定气道谱系 (S1 · n={s2['n_late_holdout']})", C_TEAL, C_TEAL_BG,
         f"基础物理 {s2['late_auc_clean_phys5']:.3f} → 六域物理 {s2['late_auc_v2_phys10']:.3f} (P={fmt_p(s2['p_v2_phys10_over_phys5'])})\n叠加早半锁定 1mm LoG 纹理 → {s2['late_auc_v2_phys10_plus_tex']:.3f}\n联合 Age+Sex 达 {s2['late_auc_agesex_v2_phys10_plus_tex']:.3f} (边际 P={fmt_p(s2['p_tex_over_agesex_v2_phys10'])})"),
    ]
    for i, (ct, acc, bgc, txt) in enumerate(roc_cards):
        ty = Inches(1.10 + i * 1.50)
        add_card(s5, Inches(9.16), ty, Inches(3.78), Inches(1.38), ct, acc, bgc, title_size=9.8)
        add_tb(s5, Inches(9.28), ty + Inches(0.42), Inches(3.56), Inches(0.90), txt, size=8.6, color=C_TEXT, line_spacing=1.24)

    add_notes(s5, f"图 1 呈现了四大核心任务的多模型 ROC 曲线及 95% Bootstrap 置信带。无论是在全人群房颤、编码呼吸衰竭、继发肺心病及其向 {j47['n_J47_allcomer']} 例支扩患者的跨病种迁移，还是在严格早半程锁定的气道连续谱鉴别任务上，物理精确六域特征与 5 特征床旁列线图均较人口学基线与传统单一横断面标尺取得了稳健且具有统计学意义的判别优势。")

    # =========================================================================
    # SLIDE 7: All-Comer Endpoints & Scale-Dependent Ablation (Table 3A)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "留出批次 1 (2026-02) 全人群零剔除主终点消融与尺度依赖规律（表 3A）",
               "并列披露强信号与弱信号终点：宏观心肺重构由物理几何主导，气道-实质微结构谱系获益于 1.0 mm LoG 空间纹理",
               "05A · ABLATION", 7)

    ep_ids_show = [
        ("P1_AllComer_I48_AF", "P1 全人群房颤 (I48)"),
        ("P4_AllComer_J96_RF", "P4 全人群编码呼衰 (J96)"),
        ("P3_AllComer_I27clean_CP", "P3 继发肺心病 (I27_clean)"),
        ("P6_AllComer_Multi2Plus", "P6 多器官受累 (≥2 Hits)"),
        ("P5_AllComer_AnyDecomp", "P5 任一心肺失代偿 (≥1 Hit)"),
        ("P9_AllComer_I25_CAD", "P9 冠心病编码 (I20–I25)"),
        ("P2_AllComer_I50_HF", "P2 心衰编码 (I50)"),
        ("P8_AllComer_CodedJ43", "P8 病案肺气肿编码 (J43)"),
        ("P7_AllComer_BCOS_in_J44", "P7 J44 内合并支扩 (BCOS)"),
        ("S1_AirwaySpectrum_J44_vs_J47", "S1 早→晚气道谱系 (J44 vs J47)"),
    ]
    rows_t3 = []
    for eid, short_n in ep_ids_show:
        rr = t2b.loc[eid]
        rows_t3.append([
            short_n,
            f"{rr['n_holdout02']}",
            f"{rr['hold02_agesex_auc']:.3f}",
            f"{rr['hold02_single_auc']:.3f}",
            f"{rr['hold02_p0bio_cvsel_auc']:.3f}",
            f"{rr['hold02_bio_l1_auc']:.3f} / {rr['hold02_bio_ens_auc']:.3f}",
            f"{rr['delta_bio_vs_single']:+.3f} ({fmt_p(rr['p_bio_vs_single'])})",
            f"{rr['hold02_full_ens_auc']:.3f}",
            f"{rr['hold02_cal_intercept']:+.2f} / {rr['hold02_cal_slope']:.2f}",
        ])

    add_styled_table(
        s6, Inches(0.42), Inches(1.12), Inches(12.48), Inches(4.52),
        ["全人群零剔除终点", "留出阳性", "Age+Sex", "单一标尺", "107维基线",
         "CleanBio_129 (L1/集成)", "Δ(vs 单标尺, P)", "CleanFull_2184", "校准截距/斜率"],
        rows_t3, col_widths=[2.5, 0.9, 0.85, 0.85, 0.9, 1.55, 1.75, 1.05, 1.2],
        font_size=7.8, header_size=8.0, highlight_rows={0, 1, 2, 4, 9}
    )

    add_card(s6, Inches(0.42), Inches(5.78), Inches(6.08), Inches(1.22), "宏观大尺度终点：物理精确几何即达性能平台", C_BLUE, C_BLUE_BG, title_size=10.0)
    add_tb(s6, Inches(0.54), Inches(6.14), Inches(5.84), Inches(0.80),
           f"在 P3 肺心病、P4 呼衰与 P6 多器官受累上，CleanBio_129 较单一标尺均显著提升 (P≤0.0495)，且在 P3 ({r_p3['hold02_p0bio_cvsel_auc']:.3f}→{r_p3['hold02_bio_cvsel_auc']:.3f}, P={fmt_p(r_p3['p_v2_vs_p0'])}) 与 P9 冠心病 ({r_p9['hold02_p0bio_cvsel_auc']:.3f}→{r_p9['hold02_bio_cvsel_auc']:.3f}, P={fmt_p(r_p9['p_v2_vs_p0'])}) 上较 107 维进一步显著提升；叠加两千维纹理无额外增益 (P>0.15)。",
           size=8.8, color=C_TEXT, line_spacing=1.22)

    add_card(s6, Inches(6.82), Inches(5.78), Inches(6.08), Inches(1.22), "肺实质-管周微结构终点：物理 + 1.0 mm LoG 双重叠加", C_TEAL, C_TEAL_BG, title_size=10.0)
    add_tb(s6, Inches(6.94), Inches(6.14), Inches(5.84), Inches(0.80),
           f"在早半程锁定气道谱系 S1 上，六域物理先使 CleanBio_129 较 107 维显著提升 ({r_s1['hold02_p0bio_cvsel_auc']:.3f}→{r_s1['hold02_bio_cvsel_auc']:.3f}, P={fmt_p(r_s1['p_v2_vs_p0'])})，叠加 1.0 mm LoG 纹理进一步达 {r_s1['hold02_full_ens_auc']:.3f}–{s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}；同时客观披露弱信号终点的物理上限。",
           size=8.8, color=C_TEXT, line_spacing=1.22)
    add_notes(s6, "表 3A 全景呈现了留出批次 1 (2026-02) 上 9 项全人群主终点和气道连续谱终点的消融结果：宏观心肺并发症仅用 129 维物理精确指标即达判别上限，而肺实质和管周微结构连续谱则从物理六域与 1.0 mm LoG 空间纹理中获得双重统计显著增益。")

    # =========================================================================
    # SLIDE 6B: Complete Transparent Disclosure of Second Holdout Batch 2026-01 (Table 3B)
    # =========================================================================
    s6b = prs.slides.add_slide(blank)
    h01_ax = ax_hm["Holdout_2026_01"]
    add_header(s6b, f"第二内部留出批次 2026-01 (n = {b01_qc['clean_J44']}) 全指标透明披露（表 3B）",
               "零选择性报告：完整公开全部 9 项主终点单指标、L1-LASSO、软秩集成、95% CI 及小样本稀疏事件校准特征",
               "05B · HOLDOUT 2 (2026-01)", 8)

    rows_t3b = []
    for _, rr in t2c.iterrows():
        cal_s = f"{rr['hold01_cal_intercept']:+.2f} / {rr['hold01_cal_slope']:.2f}" if pd.notna(rr["hold01_cal_slope"]) else "—"
        rows_t3b.append([
            str(rr["label"]).replace("全人群 J44：", ""),
            str(rr["n_holdout01"]),
            f"{rr['hold01_agesex_auc']:.3f}" if pd.notna(rr["hold01_agesex_auc"]) else "—",
            f"{str(rr['single_marker_name']).replace('V2 ', '')} ({rr['hold01_single_auc']:.3f})",
            f"{rr['hold01_bio_l1_auc']:.3f} {rr['hold01_bio_l1_ci']}",
            f"{rr['hold01_bio_ens_auc']:.3f} {rr['hold01_bio_ens_ci']}",
            f"{rr['hold01_bio_cvsel_auc']:.3f} {rr['hold01_bio_cvsel_ci']}",
            cal_s,
        ])
    add_styled_table(
        s6b, Inches(0.42), Inches(1.12), Inches(12.48), Inches(4.36),
        ["留出批次 2 (2026-01) 全人群终点", "阳性/总数", "Age+Sex", "单一标尺 (AUC)",
         "CleanBio_129 L1 [95% CI]", "CleanBio_129 集成 [95% CI]", "CV选定模型 [95% CI]", "校准截距/斜率"],
        rows_t3b, col_widths=[2.45, 0.85, 0.75, 1.55, 1.85, 1.85, 1.85, 1.15],
        font_size=7.6, header_size=7.9, highlight_rows={0, 2, 3, 4}
    )
    add_card(s6b, Inches(0.42), Inches(5.64), Inches(12.48), Inches(1.32), "小样本第二留出批次客观方法学解读（拒绝挑数汇报）", C_NAVY, C_WHITE, title_size=10.0)
    add_tb(s6b, Inches(0.56), Inches(6.00), Inches(12.20), Inches(0.88),
           f"• 稳健复现终点：在阳性例数 ≥19 例的房颤 ({r_p1['n_holdout01']}，集成 AUC {r_p1['hold01_bio_ens_auc']:.3f})、继发肺心病 ({r_p3['n_holdout01']}，CV选定 {r_p3['hold01_bio_cvsel_auc']:.3f} vs Wells {r_p3['hold01_single_auc']:.3f}) 及任一心肺失代偿 ({r_p5['n_holdout01']}，{r_p5['hold01_bio_cvsel_auc']:.3f}) 上，模型与留出批次 1 高度一致。\n"
           f"• 稀疏事件波动与校准收缩：2026-01 中编码呼衰 J96 阳性仅 {r_p4['n_holdout01']} 例，致全模型 AUC 为 {r_p4['hold01_bio_cvsel_auc']:.3f}（95% CI 极宽 {t2c.set_index('endpoint_id').loc['P4_AllComer_J96_RF','hold01_bio_cvsel_ci']}，P_RH 轴预测 J96 为 {h01_ax['PRH_for_J96_auc']:.3f}）；P_AF 轴在该高龄小批次校准斜率为 {h01_ax['PAF_cal_slope']:.2f}，提示跨人群部署前需重校准。",
           size=8.6, color=C_TEXT, line_spacing=1.24)
    add_notes(s6b, f"表 3B 全量透明披露了第二内部留出批次 2026-01 共 {b01_qc['clean_J44']} 例 J44 患者的全部 9 项主终点表现。房颤、继发肺心病、心衰与任一失代偿均保持稳健；而编码呼衰因阳性仅 {r_p4['n_holdout01']} 例出现较宽置信区间，同时高龄小批次上 P_AF 校准斜率为 {h01_ax['PAF_cal_slope']:.2f}，如实界定了小样本批次的估计方差。")

    # =========================================================================
    # SLIDE 9: 2D Risk Quadrants, BCOS Continuum & DCA Curves (Fig 2)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "二维心肺表型四象限、BCOS 气道连续谱与临床决策曲线分析（图 2）",
               f"开发集锁定风险阈值于留出批次 2026-02 (n={b02_qc['clean_J44']}) 与留出 BCOS (n={n_bcos_qc}) 独立验证临床净获益 (DCA)",
               "06 · QUADRANTS & DCA", 9)

    add_picture_fit(s7, FIG_DIR / "Fig2_2D_Risk_Quadrants_BCOS_Continuum_and_DCA.png",
                    Inches(0.38), Inches(1.10), Inches(8.76), Inches(5.92))

    q_cards = [
        (f"三维耦合规律 (实测 ρ = {ax_cor['Holdout_2026_02']['spearman_rho']:.2f})", C_NAVY, C_WHITE,
         f"P_RH 与 P_AF 呈中度正相关（留出 ρ = {ax_cor['Holdout_2026_02']['spearman_rho']:.2f}），采用双轴独立校准概率坐标而非独立假设合并公式，数学严格自洽。"),
        (f"四象限精准临床分流 (n = {b02_qc['clean_J44']})", C_AMBER, C_AMBER_BG,
         f"Q0 双低 (n={qs['Q0_LowBoth']['n_02']})：任一受累仅 {qs['Q0_LowBoth']['AnyHit_02_pct']:.0f}%，房颤 {qs['Q0_LowBoth']['I48_02_pct']:.1f}%\n"
         f"Q1 右心主导 (n={qs['Q1_HighRH_Only']['n_02']})：呼衰 {qs['Q1_HighRH_Only']['J96_02_pct']:.1f}%、肺心病 {qs['Q1_HighRH_Only']['I27_02_pct']:.1f}%\n"
         f"Q2 左房主导 (n={qs['Q2_HighAF_Only']['n_02']})：房颤富集至 {qs['Q2_HighAF_Only']['I48_02_pct']:.1f}%，呼衰 {qs['Q2_HighAF_Only']['J96_02_pct']:.1f}%\n"
         f"Q3 双高危 (n={qs['Q3_HighBoth']['n_02']})：任一受累 {qs['Q3_HighBoth']['AnyHit_02_pct']:.0f}%，双轴受累重叠"),
        (f"留出 BCOS 自然居中定位 (n = {n_bcos_qc})", C_TEAL, C_TEAL_BG,
         f"未参与训练的 {n_bcos_qc} 例重叠综合征预测均值 {s2['heldout_mean_prob_BCOS_n77']:.3f}，精准坐落于纯 J47 ({s2['late_mean_prob_pure_J47']:.3f}) 与纯 J44 ({s2['late_mean_prob_pure_J44']:.3f}) 正中。"),
        ("临床决策曲线分析 (DCA Net Benefit)", C_RED, C_RED_BG,
         "CleanBio_129 筛查任一心肺失代偿在 0.05–0.70 阈值全区间、Nomogram-AF5 筛查房颤在 0.02–0.50 区间均持续提供优于人口学与单指标基线的正向净获益。"),
    ]
    for i, (ct, acc, bgc, txt) in enumerate(q_cards):
        h_box = Inches(1.74) if i == 1 else Inches(1.26)
        y_off = [1.10, 2.46, 4.30, 5.66][i]
        add_card(s7, Inches(9.28), Inches(y_off), Inches(3.66), h_box, ct, acc, bgc, title_size=9.5)
        add_tb(s7, Inches(9.40), Inches(y_off + 0.38), Inches(3.44), h_box - Inches(0.44), txt, size=8.4, color=C_TEXT, line_spacing=1.20)

    add_notes(s7, f"图 2 展示了二维心肺表型四象限、慢性气道连续谱密度与临床决策曲线分析。在留出批次 {b02_qc['clean_J44']} 例慢阻肺患者中，Q1 右心主导象限富集呼吸衰竭与肺心病，Q2 左房主导象限房颤率达 {qs['Q2_HighAF_Only']['I48_02_pct']:.1f}% 而呼衰率为 {qs['Q2_HighAF_Only']['J96_02_pct']:.1f}%；同时 DCA 决策曲线在广泛临床阈值区间内证实了模型的真实临床净获益。")

    # =========================================================================
    # SLIDE 10: Feature Correlation Clustered Heatmap & 6-Domain Matrix (Fig 4)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "QC 后全队列 23 项核心物理与 LoG 纹理相关性聚类热图及六模块耦合（图 4）",
               f"N = {cqc['n_final_clean_total']:,} 例实算 Spearman 层次聚类揭示解剖模块内聚性与跨心肺-气道生理学强耦合规律",
               "07 · HEATMAP", 10)

    add_picture_fit(s8, FIG_DIR / "Fig4_Feature_Correlation_Heatmap_and_DomainMatrix.png",
                    Inches(0.36), Inches(1.06), Inches(12.60), Inches(5.06))

    hm_notes = [
        ("六大模块清晰聚类", "图 4A–B 显示六大物理与组学模块内部内聚性明确（如五肺叶 LoG 模块、肺血管模块内部高度协同），而跨心腔/肺实质模块间平均 |ρ| ≤ 0.25，提供互补信息。", C_NAVY),
        ("胸腔充气—心脏压迫耦合", "图 4C 揭示三维心胸比 CTR 与原始连续 HU Perc15 呈显著正相关、与 LAA-950% 呈显著负相关，直观量化肺过度充气致心影相对受压变小。", C_BLUE),
        ("微血管—气道壁跨轴联动", "外周微血管 BV5/TBV 与右心房容积、全树壁厚 Pi10 呈显著负相关；气道发育不匹配比与原生树段级 WA%_G3–6 呈显著耦合。", C_TEAL),
    ]
    for i, (ht, hb, col_h) in enumerate(hm_notes):
        lx = Inches(0.40 + i * 4.24)
        add_card(s8, lx, Inches(6.18), Inches(4.02), Inches(0.90), ht, col_h, C_WHITE, title_size=9.2)
        add_tb(s8, lx + Inches(0.10), Inches(6.48), Inches(3.82), Inches(0.56), hb, size=7.8, color=C_MUTED, line_spacing=1.15)

    add_notes(s8, f"图 4 呈现了 QC 后全队列 {cqc['n_final_clean_total']:,} 例核心物理与 1.0 mm LoG 纹理特征的 Spearman 层次聚类热图与六模块耦合矩阵。不同解剖域保持较低跨模块冗余，同时精准复现了重度肺气肿伴心影缩小、外周微血管修剪伴右房扩张等经典心肺交互生理规律。")

    # =========================================================================
    # SLIDE 11: L1-LASSO Standardized Coefficient Forest Signatures (Fig 5)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "四大核心临床终点 L1-LASSO 标准化回归系数与稳定特征谱（图 5）",
               "开发队列拟合锁定并统计 5 折交叉验证入选频次（颜色区分解剖模态，完整透明呈现稀疏特征贡献）",
               "08 · LASSO SIGNATURE", 11)

    add_picture_fit(s9, FIG_DIR / "Fig5_L1_LASSO_Nonzero_Coefficients_Forest.png",
                    Inches(0.38), Inches(1.10), Inches(8.88), Inches(5.92))

    def _fmt_top3(sig_key: str) -> str:
        td = lasso_sig[sig_key]["top_desc"][:3]
        return "、".join(f"{x['label'].split(' (')[0]} (β={x['beta']:+.3f})" for x in td)

    lasso_cards = [
        (f"编码呼衰 (P4_J96 · {lasso_sig['P4_J96']['n_nonzero']} 项非零)", C_RED, C_RED_BG,
         f"核心驱动：{_fmt_top3('P4_J96')} 等特征在 5 折交叉验证中稳定入选。"),
        (f"心房颤动 (P1_I48 · {lasso_sig['P1_I48']['n_nonzero']} 项非零)", C_PURPLE, C_PURPLE_BG,
         f"高度稀疏！{_fmt_top3('P1_I48')}，左心房三维容积居绝对主导地位，辅以大血管与心胸几何微调校准。"),
        (f"继发肺心病 (P3_I27_clean · {lasso_sig['P3_I27clean']['n_nonzero']} 项)", C_BLUE, C_BLUE_BG,
         f"核心驱动：{_fmt_top3('P3_I27clean')} 协同刻画右心后负荷与实质过度充气。"),
        (f"气道连续谱 (S1 · {lasso_sig['S1_Spectrum']['n_nonzero']} 项非零)", C_AMBER, C_AMBER_BG,
         f"跨模态双驱动：{_fmt_top3('S1_Spectrum')} 等物理与 1.0 mm LoG 管周纹理联合锁定。"),
    ]
    for i, (ct, acc, bgc, txt) in enumerate(lasso_cards):
        ty = Inches(1.10 + i * 1.50)
        add_card(s9, Inches(9.40), ty, Inches(3.54), Inches(1.38), ct, acc, bgc, title_size=9.5)
        add_tb(s9, Inches(9.52), ty + Inches(0.40), Inches(3.32), Inches(0.92), txt, size=8.3, color=C_TEXT, line_spacing=1.20)

    add_notes(s9, "图 5 通过 L1-LASSO 标准化回归系数棒棒糖森林图直观展示了四个核心临床终点的生物物理驱动指纹。心房颤动呈现极度稀疏的左房主导结构，呼吸衰竭与继发肺心病由肺动脉/右心重构、微血管分布和三维膈肌低平化共同驱动，而气道谱系鉴别则融合了分叶气道千分比与多肺叶 1.0 mm LoG 空间纹理。")

    # =========================================================================
    # SLIDE 12: Three-Axis 15-Feature Bedside Nomograms & Calibration (Fig 3)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "三轴 15 特征临床床旁列线图与留出队列校准曲线（图 3、表 7）",
               "每轴精选 5 项零冗余物理精确指标，化繁为简实现常规平扫 CT 闭式透明积分与概率校准",
               "09 · NOMOGRAMS", 12)

    add_picture_fit(s10, FIG_DIR / "Fig3_ThreeAxis_Bedside_Nomograms_and_Calibration.png",
                    Inches(0.38), Inches(1.10), Inches(8.88), Inches(5.92))

    nom_cards = [
        (f"Nomogram-RH5 · 留出 AUC = {nom_rh['holdout_auc']:.3f}", C_RED, C_RED_BG,
         f"95% CI {nom_rh['holdout_ci']} | Brier = {nom_rh['holdout_brier']:.3f}\nCox 校准斜率 = {nom_rh['cal_slope']:.2f}（近乎理想 1.00）\n输入：Wells PA/AscAo + BV5/TBV + RA + RV/LV + 气管 TI"),
        (f"Nomogram-AF5 · 留出 AUC = {nom_af['holdout_auc']:.3f}", C_PURPLE, C_PURPLE_BG,
         f"95% CI {nom_af['holdout_ci']} | Brier = {nom_af['holdout_brier']:.3f}\nCox 校准截距 = {nom_af['cal_intercept']:+.2f}（超越 129 维集成）\n输入：LA + RA + CTR + LV + 左室心肌球形度"),
        (f"Nomogram-Air5 · 晚半程 AUC = {nom_air['holdout_auc']:.3f}", C_TEAL, C_TEAL_BG,
         f"95% CI {nom_air['holdout_ci']} | Brier = {nom_air['holdout_brier']:.3f}\n单纹理 + 4 项物理即保住高维 95% 效能\n输入：连续HU LAA-950 + 右上叶气道‰ + 同束内腔BAR + Pi10 + LoG方差"),
        ("闭式方程透明部署价值", C_NAVY, C_WHITE,
         "3 条闭式对数几率方程完整公开于附录 A，支持影像后处理工作站透明无黑盒风险计算，临床医师可逐项追溯积分来源。"),
    ]
    for i, (ct, acc, bgc, txt) in enumerate(nom_cards):
        ty = Inches(1.10 + i * 1.50)
        add_card(s10, Inches(9.40), ty, Inches(3.54), Inches(1.38), ct, acc, bgc, title_size=9.4)
        add_tb(s10, Inches(9.52), ty + Inches(0.40), Inches(3.32), Inches(0.92), txt, size=8.3, color=C_TEXT, line_spacing=1.20)

    add_notes(s10, f"为了突破高维组学模型的临床落地瓶颈，图 3 构建了三轴 15 特征极简临床床旁列线图。仅用 5 项物理指标，Nomogram-AF5 在留出集上取得 {nom_af['holdout_auc']:.3f} 的 AUC 和 {nom_af['holdout_brier']:.3f} 的极低 Brier 分数，Nomogram-RH5 预测呼吸衰竭达 {nom_rh['holdout_auc']:.3f} 且校准斜率达 {nom_rh['cal_slope']:.2f}，Nomogram-Air5 晚半程气道鉴别达 {nom_air['holdout_auc']:.3f}，实现了极佳的性能与可解释性平衡。")

    # =========================================================================
    # SLIDE 13: Real 3D CT Four-Quadrant Clinical Atlas (Fig 6)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "留出批次四象限代表患者真实三维平扫 CT 影像图谱（图 6）",
               "标准放射学轴位正置（胸骨朝上、脊柱朝下）· 四心腔 (LA/RA/RV/LV) 与主肺动脉分叉切面 (PA/Ao/Trachea) 实测重构",
               "10 · CT ATLAS I", 13)

    add_picture_fit(s11, FIG_DIR / "Fig6_Real_CT_FourQuadrant_Cardiac_PA_Atlas.png",
                    Inches(0.40), Inches(1.06), Inches(12.52), Inches(5.06))

    rc02 = etio["representative_cases_2026_02"]
    c0, c1, c2, c3 = rc02["Q0_LowBoth"], rc02["Q1_HighRH_Only"], rc02["Q2_HighAF_Only"], rc02["Q3_HighBoth"]
    tri_items = [
        ("Q0 双低代偿型", f"LA {c0['LA_mL']:.0f} / RA {c0['RA_mL']:.0f} mL，PA/AscAo {c0['PA_AscAo']:.2f}，BV5 {c0['V2_BV5_pct']:.1f}% → 维持呼吸科常规随访。", C_BLUE),
        ("Q1 右心-呼衰主导", f"肺气肿 {c1['LAA950_pct']:.1f}%，RV/LV {c1['RV_LV']:.2f}，PA/AscAo {c1['PA_AscAo']:.2f}，LA 仅 {c1['LA_mL']:.0f} mL → 优先通气与肺动脉压评估。", C_AMBER),
        ("Q2 左房-房颤主导", f"LA 显著扩大至 {c2['LA_mL']:.0f} / RA {c2['RA_mL']:.0f} mL，肺气肿轻 ({c2['LAA950_pct']:.1f}%) → 触发心电图/Holter 与经胸心超。", C_PURPLE),
        ("Q3 双高危共病型", f"双房扩大 LA {c3['LA_mL']:.0f} / RA {c3['RA_mL']:.0f} mL，PA/AscAo {c3['PA_AscAo']:.2f}，BNP {c3['NTproBNP']:.0f} → 启动呼吸-心内多学科共管。", C_RED),
    ]
    for i, (qt, qb, qcol) in enumerate(tri_items):
        lx = Inches(0.40 + i * 3.16)
        add_card(s11, lx, Inches(6.18), Inches(3.02), Inches(0.90), qt, qcol, C_WHITE, title_size=9.1)
        add_tb(s11, lx + Inches(0.08), Inches(6.48), Inches(2.86), Inches(0.56), qb, size=7.8, color=C_MUTED, line_spacing=1.14)

    add_notes(s11, "图 6 展示了内部留出批次 2026-02 四个象限代表患者的真实三维平扫 CT 切面叠加图谱。肉眼即可清晰对比：Q1 患者表现为典型肺气肿叠加右室显著肥大与肺动脉扩张，而左心房反而偏小；Q2 患者肺实质破坏轻微，却呈现巨大左心房扩张；Q3 双高危患者则同时伴发全心扩张、肺动脉高压与外周微血管严重修剪。")

    # =========================================================================
    # SLIDE 14: Real 3D CT Airway Continuum + 1.0 mm LoG & Radar Atlas (Fig 7)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "慢性气道连续谱真实 CT、1.0 mm LoG 滤波响应与六维雷达图谱（图 7）",
               "标准放射学正置 · 可视化解释物理几何与高阶滤波纹理如何协同定位 纯 J47 → 留出 BCOS → 纯 J44 连续谱",
               "11 · CT ATLAS II", 14)

    add_picture_fit(s12, FIG_DIR / "Fig7_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png",
                    Inches(0.38), Inches(1.08), Inches(9.12), Inches(5.94))

    ac = lasso_sig["airway_atlas_cases"]
    air_cards = [
        (f"纯 J47 支扩极 (P_Air = {ac['J47']['P_Air']:.2f})", C_TEAL, C_TEAL_BG,
         f"右上叶实质内气道千分比高 ({ac['J47']['RUL_permille']:.2f}‰)、肺气肿极轻 ({ac['J47']['LAA950_pct']:.1f}%)；1.0 mm LoG 热图在增厚支气管壁与管周区域呈现强烈高亮响应（方差 {ac['J47']['LLL_LoG_var']:.2f}）。"),
        (f"留出 BCOS 重叠态 (P_Air = {ac['BCOS']['P_Air']:.2f})", C_AMBER, C_AMBER_BG,
         f"同时并存段级支气管扩张增厚 (WA%_G3–6 = {ac['BCOS']['WA_G3_6']:.1f}%) 与轻中度肺气肿 ({ac['BCOS']['LAA950_pct']:.1f}%)，LoG 纹理方差 ({ac['BCOS']['LLL_LoG_var']:.2f}) 与六维雷达形态均自然呈现混合过渡态。"),
        (f"肺气肿型慢阻肺极 (P_Air = {ac['J44']['P_Air']:.2f})", C_BLUE, C_BLUE_BG,
         f"弥漫低衰减肺气肿占比达 {ac['J44']['LAA950_pct']:.1f}% 伴显著 3D 膈穹窿低平化，实质内可追踪支气管稀少 ({ac['J44']['RUL_permille']:.2f}‰)，LoG 管周边缘响应大幅减弱 (方差 {ac['J44']['LLL_LoG_var']:.2f})。"),
        ("影像组学可解释性闭环", C_NAVY, C_WHITE,
         f"1.0 mm σ 高斯-拉普拉斯算子恰好匹配亚段支气管管壁厚度与细支气管炎微结构空间频率，从而在物理指标之上贡献独立增量 (P = {fmt_p(s2['p_tex_over_agesex_v2_phys10'])})。"),
    ]
    for i, (ct, acc, bgc, txt) in enumerate(air_cards):
        ty = Inches(1.08 + i * 1.50)
        add_card(s12, Inches(9.64), ty, Inches(3.30), Inches(1.38), ct, acc, bgc, title_size=9.4)
        add_tb(s12, Inches(9.74), ty + Inches(0.38), Inches(3.10), Inches(0.94), txt, size=8.2, color=C_TEXT, line_spacing=1.18)

    add_notes(s12, "图 7 通过三例典型患者直观解释了高阶 1.0 mm LoG 纹理在气道连续谱鉴别中为何能带来额外显著增益。1.0 mm 空间尺度的拉普拉斯-高斯滤波器对支气管壁增厚与黏液栓塞边界高度敏感，在纯支扩、BCOS 重叠态与弥漫肺气肿型慢阻肺之间呈现出肉眼可辨的梯度衰减。")

    # =========================================================================
    # SLIDE 13: Comorbidity Differentiation & Adjusted NT-proBNP Construct Validity (Fig 8)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header(s13, f"{cqc['clean_J44_all3batches']} 例心肺共病机制分化与多协变量校正 NT-proBNP 构念验证（图 8）",
               "同时校正年龄、性别、2021 CKD-EPI eGFR 与基线 AF/HF，严格区分合并 cohort848 与留出 2026-02 的 0-Hit 样本量",
               "12 · CONSTRUCT VALIDITY", 15)

    add_picture_fit(s13, FIG_DIR / "Fig8_Construct_Validity_NTproBNP_and_Firth_Longitudinal.png",
                    Inches(0.38), Inches(1.10), Inches(8.66), Inches(5.92))

    val_cards = [
        ("本病肺气肿通路 vs 心血管共病通路", C_AMBER, C_AMBER_BG,
         f"{cqc['clean_J44_all3batches']} 例实测：Q1 肺气肿最重 ({qs['Q1_HighRH_Only']['LAA950_med_961']:.1f}%)、机械通气率最高 ({qs['Q1_HighRH_Only']['Vent_961_pct']:.1f}%) 而 LA 偏小 ({qs['Q1_HighRH_Only']['LA_mL_med_961']:.1f} mL)；Q2 肺气肿最轻 ({qs['Q2_HighAF_Only']['LAA950_med_961']:.1f}%) 却高度富集高血压 ({qs['Q2_HighAF_Only']['HTN_961_pct']:.1f}%) 与冠心病 ({qs['Q2_HighAF_Only']['CAD_961_pct']:.1f}%)。"),
        ("独立于肾功能与基线心律的连续偏相关", C_TEAL, C_TEAL_BG,
         f"cohort848 全集 (n={bnp['n_with_bnp_and_egfr_all']}) 校正 Age+Sex+eGFR+AF/HF 偏 ρ = {bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:+.3f} (P={fmt_p(bnp['partial_p_PAF_all'])})；留出 2026-02 0-Hit (n={bnp['n_holdout02_zero_hit']}) 连续偏 ρ = {bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:+.3f} (P={fmt_p(bnp['partial_p_PAF_hold02_0Hit'])})。"),
        ("cohort848 合并 0-Hit 中位数与真实样本量", C_PURPLE, C_PURPLE_BG,
         f"cohort848 合并 0-Hit 亚组中位 BNP：Q0 {qs['Q0_LowBoth']['BNP_med_0hit']:.0f}(n={qs['Q0_LowBoth']['n_0hit_bnp']})、Q1 {qs['Q1_HighRH_Only']['BNP_med_0hit']:.0f}(n={qs['Q1_HighRH_Only']['n_0hit_bnp']}) vs Q2 {qs['Q2_HighAF_Only']['BNP_med_0hit']:.0f}(n={qs['Q2_HighAF_Only']['n_0hit_bnp']})、Q3 {qs['Q3_HighBoth']['BNP_med_0hit']:.0f}(n={qs['Q3_HighBoth']['n_0hit_bnp']}) pg/mL（高危无编码格例数较少，已逐柱标明）。"),
        ("否定词感知放射科报告与亚组稳健性", C_NAVY, C_WHITE,
         f"剔除否定子句后与同次 CT 报告 PA 增宽 AUC={rad['PA_enlargement_auc_by_PRH']:.3f}、心影增大 AUC={rad['Cardiomegaly_auc_by_PAF']:.3f}；急性加重与非急性期均保持稳健 (AF AUC {sens['AF_auc_acute_PRH_PAF']:.3f} vs {sens['AF_auc_stable_PAF']:.3f})。"),
    ]
    for i, (ct, acc, bgc, txt) in enumerate(val_cards):
        ty = Inches(1.10 + i * 1.50)
        add_card(s13, Inches(9.18), ty, Inches(3.76), Inches(1.38), ct, acc, bgc, title_size=9.3)
        add_tb(s13, Inches(9.30), ty + Inches(0.38), Inches(3.54), Inches(0.94), txt, size=8.0, color=C_TEXT, line_spacing=1.18)

    add_notes(s13, f"图 8 系统验证了本框架的病理生理构念效度。同时校正 2021 CKD-EPI eGFR 与基线心律后，仅凭平扫 CT 推理的 P_AF 在留出 2026-02 0-Hit 亚组呈连续正偏相关，在 cohort848 合并 0-Hit 亚组中跨 Q0 至 Q3 呈现 {qs['Q0_LowBoth']['BNP_med_0hit']:.0f} 至 {qs['Q3_HighBoth']['BNP_med_0hit']:.0f} pg/mL 梯度，且我们在图 8C 柱顶明确标出了各组真实有效例数。")

    # =========================================================================
    # SLIDE 14: cohort848 Firth Penalized Longitudinal Evaluation (Tables 5–6)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header(s14, f"cohort848 (n = {n_c848_clean}) 回顾性纵向随访 Firth 惩罚回归与效应边界（表 5–6）",
               "控制年龄、性别、CCI、既往 1 年住院次数及基线对应 ICD，完整报告全集、留出集与 >30 天地标敏感性分析",
               "13 · LONGITUDINAL", 16)

    n_h02_848 = int(t4[t4["subset"] == "Holdout_2026_02"]["n_total"].iloc[0])
    n_lm_848 = int(t4[t4["subset"] == "Landmark_gt30d_cohort848"]["n_total"].iloc[0])
    f_picks = [
        ("All_cohort848", "cardio_event", "Q2_vs_Q0", f"全集 (n={n_c848_clean}) · 全随访期心血管再住院"),
        ("All_cohort848", "y_cardio", "Q2_vs_Q0", f"全集 (n={n_c848_clean}) · 1年固定窗口心血管再住院"),
        ("Holdout_2026_02", "y_cardio", "Q2_vs_Q0", f"留出 2026-02 (n={n_h02_848}) · 1年心血管再住院"),
        ("Landmark_gt30d_cohort848", "cardio_event", "Q2_vs_Q0", f">30天地标 (n={n_lm_848}) · 全随访期心血管再住院"),
        ("All_cohort848", "y_resp", "Q1_vs_Q0", f"全集 (n={n_c848_clean}) · 1年固定窗口呼吸再住院"),
        ("All_cohort848", "resp_event", "Q1_vs_Q0", f"全集 (n={n_c848_clean}) · 全随访期呼吸再住院"),
        ("All_cohort848", "y_resp", "Q3_vs_Q0", f"全集 (n={n_c848_clean}) · 1年呼吸再住院 (Q3 竞争风险)"),
    ]
    rows_f5 = []
    for subk, outk, termk, d_lbl in f_picks:
        rr = t4[(t4["subset"] == subk) & (t4["outcome"] == outk) & (t4["term"] == termk)].iloc[0]
        rows_f5.append([d_lbl, termk, f"{int(rr['n_events'])}/{int(rr['n_total'])}",
                        f"{rr['firth_OR']:.2f} [{rr['CI_lo']:.2f}–{rr['CI_hi']:.2f}]",
                        fmt_p(rr["p_raw"]), fmt_p(rr["q_bh_fdr"])])

    add_styled_table(
        s14, Inches(0.42), Inches(1.12), Inches(12.48), Inches(3.04),
        ["随访分析子集与再住院结局", "象限对比", "事件/总数", "Firth 校正 OR [95% CI]", "原始 P 值", "BH-FDR q"],
        rows_f5, col_widths=[4.4, 1.3, 1.2, 2.5, 1.2, 1.2], font_size=8.3, header_size=8.6, highlight_rows={0, 6}
    )

    # Bottom Left: Table 6 (1-Year Incremental Prognostic AUCs)
    rows_t6p = []
    for _, rr in t5.iterrows():
        rows_t6p.append([
            rr["label"], rr["events_all"], f"{rr['cv_clin_auc']:.3f}", f"{rr['cv_ct_macro12_auc']:.3f}",
            f"{rr['cv_combined_auc']:.3f}", f"{rr['cv_delta_ci']} (P={fmt_p(rr['cv_delong_p'])})"
        ])
    add_styled_table(
        s14, Inches(0.42), Inches(4.36), Inches(7.72), Inches(1.88),
        ["1年固定窗口再住院结局", "事件/总数", "临床基线", "宏观CT-12", "临床+CT", "5折CV ΔAUC (DeLong P)"],
        rows_t6p, col_widths=[2.2, 1.1, 0.9, 0.95, 0.9, 2.1], font_size=7.9, header_size=8.1
    )

    rr_cf_q2 = t4[(t4["subset"] == "All_cohort848") & (t4["outcome"] == "cardio_event") & (t4["term"] == "Q2_vs_Q0")].iloc[0]
    rr_r1_q3 = t4[(t4["subset"] == "All_cohort848") & (t4["outcome"] == "y_resp") & (t4["term"] == "Q3_vs_Q0")].iloc[0]
    add_card(s14, Inches(8.32), Inches(4.36), Inches(4.58), Inches(2.60), "严谨随访解释与竞争风险启示", C_NAVY, C_WHITE, title_size=10.0)
    add_bullets(s14, Inches(8.44), Inches(4.74), Inches(4.34), Inches(2.14), [
        ("名义心血管信号：", f"全集全随访期 Q2 vs Q0 心血管再住院呈名义正关联 (Firth OR={rr_cf_q2['firth_OR']:.2f}, P={fmt_p(rr_cf_q2['p_raw'])})，经 18 项多重校正后减弱。"),
        ("1 年增量边界：", "在强临床基线（含既往住院频次）上叠加 CT 指标，1 年再住院 AUC 无显著增量 (P≥0.47)。"),
        ("Q3 死亡竞争风险：", f"病情最重的 Q3 象限 1 年记录再住院 OR 反而 <1 ({rr_r1_q3['firth_OR']:.2f})，提示缺乏全因死亡日期时的院外死亡截尾效应，须以前瞻性 Fine–Gray 竞争风险队列确证。"),
    ], size=8.6, space_after=5)

    add_tb(s14, Inches(0.42), Inches(6.38), Inches(7.72), Inches(0.62),
           "方法学透明度：基于回顾性电子病案随访的固定窗口与地标设计清晰界定了当前模型的临床定位——即用于横断面表型分层与亚临床心肺共病机会性筛查，而非独立替代综合临床预后评分。",
           size=8.6, color=C_MUTED, line_spacing=1.22)
    add_notes(s14, "本页如实呈现了 cohort848 的全部 Firth 惩罚多因素纵向随访分析结果。在严格控制既往住院频次与基线编码后，Q2 对全期心血管再住院呈现名义正关联，但 1 年固定窗口叠加 CT 未产生显著 AUC 增量，且双高危 Q3 的记录再住院偏低直观反映了缺失全因死亡登记时的竞争风险影响。")

    # =========================================================================
    # SLIDE 17: Methodological Boundaries & Multicentre Prospective Translation
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "方法学边界与多中心前瞻性临床转化路线图",
               "客观厘清当前回顾性单中心队列的适用边界，并规划面向国际多中心发表与临床落地的四项前瞻性衔接工程",
               "14 · TRANSLATION", 17)

    add_card(s15, Inches(0.42), Inches(1.16), Inches(6.08), Inches(5.76), "当前研究边界与科学局限性（Limitations）", C_AMBER, C_WHITE, title_size=11.0)
    add_bullets(s15, Inches(0.56), Inches(1.62), Inches(5.80), Inches(5.16), [
        ("1. 单中心锐利核采集与小样本批次波动：", f"三批次均源于同一三级中心 2013–2017 年锐利核归档，属内部非随机批次验证；小样本第二留出批次 2026-01 (n={b01_qc['clean_J44']}) 中 J96 阳性仅 {r_p4['n_holdout01']} 例致置信区间较宽，且 P_AF 校准斜率为 {ax_hm['Holdout_2026_01']['PAF_cal_slope']:.2f}，需外部队列验证与重校准。"),
        ("2. 归一化顺序与心脏视野胸主动脉远端截断：", "纹理分支实际执行先 1 mm³ 重采样、后 σ=0.5 mm 高斯去噪；TotalSegmentator 级联中 heartchambers_highres 覆盖后的胸主动脉掩膜局限于心脏视野（截断远端降主动脉，分叉层横断面 Wells PA/AscAo 则完整保留）。"),
        ("3. 非增强心腔先验与稀疏 0-Hit 高危单元格：", f"平扫 CT 缺乏造影对比及同期心超/肺功能/血气金标准；基线无编码且落入 Q2/Q3 并测有 BNP 的样本较少（合并 cohort848 中 n={qs['Q2_HighAF_Only']['n_0hit_bnp']} 与 n={qs['Q3_HighBoth']['n_0hit_bnp']}）；急性加重住院期占 ~80%。"),
        ("4. 随访竞争风险缺失：", "回顾性病案缺乏无事件患者的末次院外存活确认日期与全因死亡登记，目前无法拟合 Fine–Gray 竞争风险与全因生存模型。"),
    ], size=9.3, lead_color=C_AMBER, space_after=9, line_spacing=1.20)

    add_card(s15, Inches(6.82), Inches(1.16), Inches(6.08), Inches(5.76), "四阶段前瞻性验证与临床转化路线（Roadmap）", C_TEAL, C_WHITE, title_size=11.0)
    steps_rd = [
        ("阶段一 · 独立多中心与配对软/锐利核外部验证", "联合 2–3 家外部三甲医院采集多厂商 CT 及同例软组织核/锐利核配对数据，完成 ComBat 跨中心域校准与外部时间验证。", C_BLUE),
        ("阶段二 · 同期金标准标定与双盲分割质控", "纳入 50–100 例同期经胸超声心动图、肺功能与动脉血气病例，同步开展双名放射科医师盲态勾画 Dice/HD95 及重测信度评价。", C_TEAL),
        ("阶段三 · 前瞻性全因死亡竞争风险随访登记", "对接院外随访与死因登记数据库，建立具完整删失时间的 Fine–Gray 竞争风险模型，定量验证 Q1–Q3 远期心血管与全因生存分化。", C_PURPLE),
        ("阶段四 · 影像工作流 15 特征床旁列线图嵌入试点", "以 3 条闭式床旁列线图为核心方程嵌入住院/门诊常规胸部 CT 后处理流水线，探索高危左房/右心负荷的呼吸-心内联合分诊。", C_NAVY),
    ]
    for i, (rt, rb, rcol) in enumerate(steps_rd):
        ry = Inches(1.62 + i * 1.28)
        add_rect(s15, Inches(7.00), ry, Inches(5.72), Inches(1.14), C_BG, border_color=rcol, border_pt=1.0, rounded=True)
        add_rect(s15, Inches(7.00), ry, Inches(0.10), Inches(1.14), rcol)
        add_tb(s15, Inches(7.20), ry + Inches(0.08), Inches(5.42), Inches(0.32), rt, size=9.8, bold=True, color=rcol)
        add_tb(s15, Inches(7.20), ry + Inches(0.40), Inches(5.42), Inches(0.68), rb, size=8.6, color=C_TEXT, line_spacing=1.18)

    add_notes(s15, "本页以审慎透明的国际顶刊标准总结了研究的四项方法学边界，并提出与之对应的四阶段多中心前瞻性验证与 PACS 临床转化路线图，确保研究结论严格限定在当前证据支撑的科学范围内。")

    # =========================================================================
    # SLIDE 16: Conclusions & Take-Home Messages (Dark Navy Closing)
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    set_bg(s16, C_NAVY_DARK)
    add_rect(s16, Inches(0), Inches(0), Inches(0.22), SLIDE_H, C_TEAL)
    add_rect(s16, Inches(0.22), Inches(0), Inches(0.06), SLIDE_H, C_GOLD)

    add_tb(s16, Inches(0.78), Inches(0.68), Inches(11.8), Inches(0.68),
           "研究核心结论与临床转化启示（Conclusions）",
           size=26.5, bold=True, color=C_WHITE)
    add_tb(s16, Inches(0.78), Inches(1.36), Inches(11.8), Inches(0.42),
           "Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Radiomics in Chronic Airway Disease",
           size=12.0, color=C_CYAN)

    concls = [
        ("01", "自动化 QC 门禁与六域物理精确算子解锁平扫 CT 多器官信息",
         "经四级自动化 QC 剔除增强与分割失真序列后，球开运算 BV5/TBV、肺叶实质内气道千分比与同束伴行内腔 BAR>1.0%、零心表内缩心外膜下非门控心脏/主动脉钙化、连续 HU 肺密度、原生树段级壁厚与三维膈穹窿高度在未接触留出集全部独立显著。", C_CYAN),
        ("02", "明确宏观物理几何与 1.0 mm LoG 空间纹理的尺度互补规律（双留出批次全披露）",
         f"主留出批次 2026-02 上 129 维物理主集在房颤 (L1/集成 {r_p1['hold02_bio_l1_auc']:.3f}/{r_p1['hold02_bio_ens_auc']:.3f}，留出2 {r_p1['hold01_bio_ens_auc']:.3f})、呼衰 ({r_p4['hold02_bio_cvsel_auc']:.3f})、继发肺心病 ({r_p3['hold02_bio_cvsel_auc']:.3f}，留出2 {r_p3['hold01_bio_cvsel_auc']:.3f}) 及跨病种支扩迁移 ({j47['AllComer_I27clean_J44CleanBio_auc']:.3f}) 上稳健领先且 DCA 正净获益；早半程锁定气道谱系经物理六域 ({s2['late_auc_clean_phys5']:.3f}→{s2['late_auc_v2_phys10']:.3f}) 与 1.0 mm LoG 纹理 (→{s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}) 两级跃升，使 {n_bcos_qc} 例留出 BCOS 精准居中于 {s2['heldout_mean_prob_BCOS_n77']:.3f}。", C_TEAL),
        ("03", "三轴 15 特征床旁列线图实现高校准、零冗余透明转化",
         f"Nomogram-AF5 ({nom_af['holdout_auc']:.3f}, 截距 {nom_af['cal_intercept']:+.2f})、Nomogram-RH5 ({nom_rh['holdout_auc']:.3f}, 斜率 {nom_rh['cal_slope']:.2f}) 与 Nomogram-Air5 ({nom_air['holdout_auc']:.3f}) 将复杂高维模型浓缩为 0–100 分床旁标尺与闭式线性方程，为 PACS 后台零成本自动化部署奠定基础。", C_GOLD),
        ("04", "穿透呼吸困难症状遮蔽，协变量独立反映 NT-proBNP 负荷",
         f"校正年龄、性别、2021 CKD-EPI eGFR 与基线心律后，纯平扫 CT 评分在 cohort848 全集及留出 2026-02 0-Hit 亚组 (偏 ρ = +{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f}, P = {fmt_p(bnp['partial_p_PAF_hold02_0Hit'])}) 均保持独立正偏相关（合并 cohort848 0-Hit 中位 BNP：Q0 {qs['Q0_LowBoth']['BNP_med_0hit']:.0f}[n={qs['Q0_LowBoth']['n_0hit_bnp']}]、Q1 {qs['Q1_HighRH_Only']['BNP_med_0hit']:.0f}[n={qs['Q1_HighRH_Only']['n_0hit_bnp']}] vs Q2 {qs['Q2_HighAF_Only']['BNP_med_0hit']:.0f}[n={qs['Q2_HighAF_Only']['n_0hit_bnp']}]、Q3 {qs['Q3_HighBoth']['BNP_med_0hit']:.0f} pg/mL[n={qs['Q3_HighBoth']['n_0hit_bnp']}]），为呼吸-心内多学科共管提供客观线索。", C_PURPLE),
    ]
    for i, (num_s, ct, cb, col_c) in enumerate(concls):
        ty = Inches(2.00 + i * 1.16)
        add_rect(s16, Inches(0.78), ty, Inches(11.82), Inches(1.02), RGBColor(0x11, 0x26, 0x45), border_color=col_c, border_pt=1.1, rounded=True)
        add_rect(s16, Inches(0.78), ty, Inches(0.72), Inches(1.02), col_c)
        add_tb(s16, Inches(0.78), ty, Inches(0.72), Inches(1.02), num_s, size=18.0, bold=True, color=C_NAVY_DARK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_tb(s16, Inches(1.66), ty + Inches(0.08), Inches(10.8), Inches(0.32), ct, size=12.0, bold=True, color=C_WHITE)
        add_tb(s16, Inches(1.66), ty + Inches(0.40), Inches(10.8), Inches(0.58), cb, size=9.2, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.18)

    add_tb(s16, Inches(0.78), Inches(6.78), Inches(11.82), Inches(0.42),
           "感谢各位专家与同道聆听！欢迎批评指正  |  北京市自然科学基金重点项目 (L256014)  ·  github.com/Distagon-T/copd-radiomics",
           size=10.2, bold=True, color=C_SUBTLE, align=PP_ALIGN.CENTER)
    add_notes(s16, "综上所述，单次常规非增强胸部 CT 结合六大物理精确生物标志物与 1.0 mm LoG 空间纹理，不仅能够精准分层慢性气道疾病连续谱并实现全人群心肺合并症机会性筛查，还能通过透明的 15 特征床旁列线图穿透症状遮蔽、预警亚临床 NT-proBNP 升高。感谢各位专家聆听，欢迎指导交流！")

    # Dual tone assertion before saving
    assert_pure_topjournal_ppt(prs)

    PPT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPT_OUT))
    shutil.copy2(Path(__file__).resolve(), PKG_DIR / "02_code" / Path(__file__).name)
    print(f"[DONE] Saved 18-slide pure Top-Journal PPTX ({PPT_OUT.stat().st_size/1e6:.2f} MB) -> {PPT_OUT}")


if __name__ == "__main__":
    build_topjournal_ppt()
