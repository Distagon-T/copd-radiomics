#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单次平扫胸部 CT「一扫三维」定量影像表型研究汇报 PPT 自动生成脚本
(build_presentation_ppt.py)
==================================================================
生成 16:9 宽屏出版级中文学术/基金汇报演示文稿（16 页），内含：
  - 统一深海医学蓝学术视觉规范与分层信息卡片；
  - 全部 8 大出版级 300-DPI 高清图件（严格保持原始宽高比，零拉伸裁切）；
  - 原生可编辑 PowerPoint 表格、矢量流程图与核心 KPI 徽章；
  - 逐页详细演讲者备注（Speaker Notes），可直接用于项目结题/中期/论文答辩。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---- Palette (Lancet Digital Health / Radiology Inspired) ----
C_NAVY_DARK = RGBColor(0x0B, 0x1F, 0x3A)   # Cover / closing hero bg
C_NAVY = RGBColor(0x0F, 0x29, 0x4A)        # Primary headers
C_STEEL = RGBColor(0x1E, 0x5B, 0x94)       # Secondary blue / pills
C_SKY = RGBColor(0xE8, 0xF1, 0xFA)         # Light blue card fill
C_BG = RGBColor(0xF6, 0xF8, 0xFB)          # Light alabaster slide bg
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)       # Card surface
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)      # Subtle hairline border
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)        # Body slate dark
C_MUTED = RGBColor(0x47, 0x55, 0x69)       # Muted caption text
C_SUBTLE = RGBColor(0x94, 0xA3, 0xB8)      # Footer muted
C_TEAL = RGBColor(0x0D, 0x94, 0x88)        # Axis C / verification teal
C_TEAL_BG = RGBColor(0xEC, 0xFD, 0xF5)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)       # Axis A / Q1 amber
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)      # Axis B / Q2 purple
C_PURPLE_BG = RGBColor(0xF5, 0xF3, 0xFF)
C_RED = RGBColor(0xDC, 0x26, 0x26)         # Q3 / critical alert
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_GOLD = RGBColor(0xF5, 0x9E, 0x0B)        # Gold accent on dark hero

FONT_MAIN = "Microsoft YaHei"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 16

WS_DIR = Path(__file__).resolve().parents[1]
ART_DIR = Path(os.environ["AGY_ARTIFACT_DIR"]) if os.environ.get("AGY_ARTIFACT_DIR") else None
UNIFIED_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study")


def resolve_fig(filename: str) -> Path:
    candidates = [
        UNIFIED_DIR / filename,
        UNIFIED_DIR / "clinical_validation_audit" / filename,
        UNIFIED_DIR / "texture_and_lasso_catalog" / filename,
        UNIFIED_DIR / "atlas_and_bedside_nomogram" / filename,
        UNIFIED_DIR / "feature_clinical_report" / "figs" / filename,
    ]
    if ART_DIR and ART_DIR.exists():
        candidates.insert(0, ART_DIR / filename)
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Figure not found: {filename}")


def set_slide_bg(slide, color: RGBColor):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=0.75, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, left, top, width, height)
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


def add_textbox(slide, left, top, width, height, text="", font_size=12, bold=False,
                color=C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18):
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
    run = p.add_run()
    run.text = text
    run.font.name = FONT_MAIN
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]],
                font_size=11.0, lead_color=C_NAVY, body_color=C_TEXT,
                space_after=5, line_spacing=1.16):
    """Add formatted bullet items where each item is (bold_lead, body_text)."""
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
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = body_color
    return tb


def add_header_footer(slide, section_tag: str, title: str, subtitle: str, page_num: int):
    set_slide_bg(slide, C_BG)
    # Top slim accent bar
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.07), C_NAVY)
    # Section pill
    pill = add_rect(slide, Inches(0.42), Inches(0.20), Inches(2.05), Inches(0.30), C_STEEL, rounded=True)
    pill.text_frame.word_wrap = False
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = pill.text_frame.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = section_tag
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(10.0)
    r0.font.bold = True
    r0.font.color.rgb = C_WHITE

    # Title
    add_textbox(slide, Inches(2.60), Inches(0.15), Inches(10.35), Inches(0.42),
                title, font_size=19.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
    # Subtitle
    if subtitle:
        add_textbox(slide, Inches(0.42), Inches(0.57), Inches(12.50), Inches(0.30),
                    subtitle, font_size=10.5, bold=False, color=C_MUTED)
    # Divider line
    add_rect(slide, Inches(0.42), Inches(0.90), Inches(12.50), Inches(0.015), C_BORDER)

    # Footer divider + text
    add_rect(slide, Inches(0.42), Inches(7.10), Inches(12.50), Inches(0.01), C_BORDER)
    add_textbox(slide, Inches(0.42), Inches(7.13), Inches(10.5), Inches(0.28),
                "北京市自然科学基金-大兴创新联合基金重点项目（L256014）  |  单次平扫胸部 CT「一扫三维」定量影像表型研究",
                font_size=8.8, color=C_SUBTLE)
    add_textbox(slide, Inches(11.6), Inches(7.13), Inches(1.32), Inches(0.28),
                f"{page_num:02d} / {TOTAL_SLIDES:02d}", font_size=9.5, bold=True,
                color=C_STEEL, align=PP_ALIGN.RIGHT)


def add_card(slide, left, top, width, height, title="", accent_color=C_STEEL,
             bg_color=C_WHITE, title_size=12.0):
    card = add_rect(slide, left, top, width, height, bg_color, border_color=C_BORDER, border_pt=0.8, rounded=True)
    # Left or top colored accent strip
    add_rect(slide, left, top, width, Inches(0.06), accent_color)
    if title:
        add_textbox(slide, left + Inches(0.12), top + Inches(0.10), width - Inches(0.24), Inches(0.32),
                    title, font_size=title_size, bold=True, color=accent_color)
    return card


def fit_image_in_box(slide, img_path: Path, left, top, max_w, max_h, frame_bg=C_WHITE):
    """Place image strictly preserving its aspect ratio, centered inside [left, top, max_w, max_h]."""
    add_rect(slide, left, top, max_w, max_h, frame_bg, border_color=C_BORDER, border_pt=0.75, rounded=True)
    pad = Inches(0.08)
    avail_w = max_w - 2 * pad
    avail_h = max_h - 2 * pad
    with Image.open(img_path) as im:
        iw, ih = im.size
    img_ratio = iw / ih
    box_ratio = avail_w / avail_h
    if img_ratio > box_ratio:
        draw_w = avail_w
        draw_h = avail_w / img_ratio
    else:
        draw_h = avail_h
        draw_w = avail_h * img_ratio
    x = left + (max_w - draw_w) / 2
    y = top + (max_h - draw_h) / 2
    slide.shapes.add_picture(str(img_path), x, y, width=draw_w, height=draw_h)


def add_styled_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]],
                     col_widths: list[float] | None = None, font_size=9.5, header_color=C_NAVY,
                     highlight_rows: set[int] | None = None):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = tbl_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    # Header
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_color
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Body
    for i, rdata in enumerate(rows):
        is_hi = highlight_rows is not None and i in highlight_rows
        bg = C_SKY if is_hi else (C_WHITE if i % 2 == 0 else RGBColor(0xF8, 0xFA, 0xFC))
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size - 0.3)
            r.font.bold = is_hi or (j == 0)
            r.font.color.rgb = C_NAVY if (j == 0 or is_hi) else C_TEXT
    return tbl_shape


def add_notes(slide, text: str):
    notes = slide.notes_slide.notes_text_frame
    notes.text = text


def build_deck(out_paths: list[Path]) -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER HERO
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_NAVY_DARK)
    # Decorative geometric accent bars
    add_rect(s1, Inches(0), Inches(0), Inches(0.24), SLIDE_H, C_TEAL)
    add_rect(s1, Inches(0.24), Inches(0), Inches(0.08), SLIDE_H, C_GOLD)
    # Subtle right panel highlight
    add_rect(s1, Inches(9.55), Inches(0), Inches(3.783), SLIDE_H, RGBColor(0x11, 0x2B, 0x4E))

    # Funding pill
    fp = add_rect(s1, Inches(0.85), Inches(0.85), Inches(7.5), Inches(0.42), RGBColor(0x18, 0x3D, 0x6B), border_color=C_GOLD, border_pt=1.0, rounded=True)
    fp.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = fp.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "北京市自然科学基金-大兴创新联合基金重点项目（L256014） · 核心研究进展与论文汇报"
    r.font.name = FONT_MAIN; r.font.size = Pt(11.5); r.font.bold = True; r.font.color.rgb = C_GOLD

    # Main Title
    add_textbox(s1, Inches(0.85), Inches(1.65), Inches(8.45), Inches(1.45),
                "单次平扫胸部 CT「一扫三维」定量影像表型\n解码慢性气道疾病连续谱与正交心肺失代偿",
                font_size=26.5, bold=True, color=C_WHITE, line_spacing=1.28)
    add_textbox(s1, Inches(0.85), Inches(3.45), Inches(8.35), Inches(0.95),
                "Single-Scan Three-Axis Quantitative Non-Contrast Chest CT Phenotyping Decodes the Chronic Airway Disease Continuum and Orthogonal Cardiopulmonary Organ Decompensation:\nA Multi-Cohort Blind Validation, Objective Biomarker & Cross-Disease Zero-Shot Study",
                font_size=12.5, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.28)

    # Bottom info line
    add_rect(s1, Inches(0.85), Inches(4.65), Inches(7.9), Inches(0.02), C_TEAL)
    add_textbox(s1, Inches(0.85), Inches(4.85), Inches(8.3), Inches(1.4),
                "• 遵循国际规范：TRIPOD+AI 预测模型透明报告规范 & IBSI 影像组学标准化倡议\n"
                "• 方法学全闭环：100% 双分支物理归一化 + AirQuant 零腐蚀破环 + 2,088 例原始 DICOM 零错连审计\n"
                "• 临床转化闭环：客观血浆 NT-proBNP 验证 + 前瞻性纵向双分离预后 + 15 特征床旁闭式方程",
                font_size=12.0, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.45)
    add_textbox(s1, Inches(0.85), Inches(6.65), Inches(8.0), Inches(0.4),
                "项目组汇报  |  2026 年 12 月  |  GitHub: Distagon-T/copd-radiomics",
                font_size=11.0, bold=True, color=C_SUBTLE)

    # Right KPI column (4 shining headline metrics)
    kpis = [
        ("1,589 例", "三队列 100% 物理归一化 3D CT\n2,057/2,057 原始 DICOM 零错连", C_TEAL),
        ("0.88–0.96", "高龄域偏移盲态外部验证 AUC\n房颤+心衰 0.967 · 呼衰+肺心 0.945", C_AMBER),
        ("0.984", "纯 COPD → 604 例支扩零样本迁移\n跨病种通用心肺血管失代偿定律", C_PURPLE),
        ("10× & 4.93", "NT-proBNP 10倍分层 (P=1.8e-34)\nQ2 心血管 aOR=4.93 · Q1 呼吸 1.73", C_RED),
    ]
    for idx, (num, desc, col) in enumerate(kpis):
        y = Inches(0.85 + idx * 1.50)
        add_rect(s1, Inches(9.90), y, Inches(3.05), Inches(1.28), RGBColor(0x16, 0x35, 0x5C), border_color=col, border_pt=1.5, rounded=True)
        add_rect(s1, Inches(9.90), y, Inches(0.10), Inches(1.28), col)
        add_textbox(s1, Inches(10.12), y + Inches(0.10), Inches(2.70), Inches(0.50), num, font_size=24.0, bold=True, color=C_WHITE)
        add_textbox(s1, Inches(10.12), y + Inches(0.62), Inches(2.75), Inches(0.58), desc, font_size=9.3, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.20)

    add_notes(s1, "各位专家老师好！今天汇报北京市自然科学基金重点项目 L256014 的核心成果——基于单次常规平扫胸部 CT 的「一扫三维」全自动定量影像表型体系。本研究在 1,589 例 100% 物理归一化三维 CT 与 848 例纵向随访队列上，不仅完成了全库 2,088 例原始 DICOM 切片头零错连审计，还在盲态外部验证、客观血浆 NT-proBNP 与前瞻性心血管/呼吸双分离预后上取得了突破性证据。")

    # =========================================================================
    # SLIDE 2: CLINICAL BACKGROUND & 4 METHODOLOGICAL BOTTLENECKS
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header_footer(s2, "01 研究背景", "临床核心需求与胸部 CT 影像组学四大方法学瓶颈破局",
                      "常规平扫胸部 CT 蕴含多器官定量信号，但既有组学研究长期受困于域偏移、体积混杂与骨架缺失", 2)

    # Left: Clinical Context Card
    add_card(s2, Inches(0.42), Inches(1.08), Inches(5.35), Inches(5.82), "临床痛点：慢性气道疾病隐匿性「心肺事件」漏诊", C_NAVY, title_size=13.5)
    add_bullets(s2, Inches(0.58), Inches(1.56), Inches(5.05), Inches(3.35), [
        ("● 疾病谱系交织：", "慢阻肺（J44）、支气管扩张（J47）及其重叠综合征（BCOS）构成慢性结构性气道疾病连续谱，临床症状高度重叠。"),
        ("● 心肺失代偿致死：", "呼吸衰竭（J96）、肺源性心脏病（I27）、心力衰竭（I50）与心房颤动（I48）构成主要致死性“心肺事件”级联。"),
        ("● 传统筛查断层：", "超声心动图、右心导管与 24h 动态心电图并非呼吸科常规初筛手段，大量隐匿右心负荷过重与左房电重构被漏诊。"),
        ("● 单次平扫 CT 破局：", "常规无对比剂平扫 CT 普及率极高，单次容积扫描即完整覆盖五肺叶、导电气道树、肺微血管床及四心腔结构。"),
    ], font_size=11.5, space_after=8, line_spacing=1.25)

    # Highlight box at bottom of left card
    add_rect(s2, Inches(0.60), Inches(5.15), Inches(4.98), Inches(1.52), C_SKY, border_color=C_STEEL, border_pt=1.0, rounded=True)
    add_textbox(s2, Inches(0.74), Inches(5.24), Inches(4.70), Inches(0.32),
                "核心科学假设：「一扫三维」统一表型框架", font_size=12.0, bold=True, color=C_STEEL)
    add_textbox(s2, Inches(0.74), Inches(5.58), Inches(4.70), Inches(1.00),
                "同一张平扫胸部 CT 可同步、正交地定量解码：\n"
                "① 右心–呼衰轴（P_RH）：慢阻肺本病肺血管–高碳酸失代偿（J96 & I27）\n"
                "② 左房–房颤轴（P_AF）：左心心血管共病驱动心房重构（I48 & I50）\n"
                "③ 气道连续谱（P_Air）：慢性结构性气道疾病基底连续谱（J47 — BCOS — J44）",
                font_size=10.8, color=C_TEXT, line_spacing=1.25)

    # Right: 4 Bottleneck -> Solution Cards (2x2 grid)
    bottlenecks = [
        ("痛点 1：层厚/锐利核引发纹理反转", C_AMBER, C_AMBER_BG,
         "原图混合 BONE/B70s 锐利核与多变层厚，高频小波在外部队列发生符号反转（AUC 跌至 0.292）。",
         "破局：双分支预处理 —— 1×1×1mm³ + σ=0.5mm 平滑 + 25-HU 离散化提取 IBSI 纹理；连续 HU 场保真提取肺气肿/钙化。"),
        ("痛点 2：体积混杂与生态学拼接假象", C_RED, C_RED_BG,
         "Energy/TotalEnergy 受器官体积混杂；跨哮喘+COPD 拼接未校准 LOCO 分数造成虚假高 AUC（0.74 vs 真实 0.55）。",
         "破局：0 Energy 正则强制剔除；2026-04 哮喘作阴性对照隔离；强制报告队列内 Z-score 去中心化 LOCO AUC。"),
        ("痛点 3：粘液栓引发气道 MNAR 缺失", C_TEAL, C_TEAL_BG,
         "急性加重/重度支扩管腔粘液栓导致 AirQuant 拓扑成环崩溃（147 例失败），直接剔除将严重丢失最重患者。",
         "破局：零形态学腐蚀（kernel=0）树干优先最大生成森林破环算法，147/147（100%）无损恢复全部小气道分支。"),
        ("痛点 4：高维纹理与宏观几何边界不清", C_PURPLE, C_PURPLE_BG,
         "盲目堆叠数千维特征导致跨中心过拟合，但纯径线指标又损失毫米级管周炎性微结构。",
         "破局：四层级头对头配对 DeLong 消融（纯纹理 1,425 vs 物理 156 vs 全量 2,212 vs 床旁 15），确立尺度匹配定律。"),
    ]
    for i, (ttl, col, bgc, prob, sol) in enumerate(bottlenecks):
        cx = Inches(5.98 + (i % 2) * 3.55)
        cy = Inches(1.08 + (i // 2) * 3.00)
        add_card(s2, cx, cy, Inches(3.38), Inches(2.82), ttl, col, bg_color=C_WHITE, title_size=11.3)
        add_textbox(s2, cx + Inches(0.12), cy + Inches(0.46), Inches(3.14), Inches(1.02),
                    f"【既往瓶颈】{prob}", font_size=10.0, color=C_MUTED, line_spacing=1.20)
        add_rect(s2, cx + Inches(0.10), cy + Inches(1.52), Inches(3.18), Inches(1.18), bgc, border_color=col, border_pt=0.6, rounded=True)
        add_textbox(s2, cx + Inches(0.16), cy + Inches(1.58), Inches(3.06), Inches(1.06),
                    f"【本研究方案】{sol}", font_size=10.0, bold=False, color=C_TEXT, line_spacing=1.20)

    add_notes(s2, "本研究直面临床和组学领域的双重挑战。临床上慢阻肺和支扩患者心肺失代偿漏诊严重，而常规平扫 CT 普及率极高；方法学上我们系统攻克了重建核纹理反转、Energy 体积混杂与生态学假象、重症气道粘液栓成环导致的 MNAR 缺失以及多模态尺度边界不清四大痛点。")

    # =========================================================================
    # SLIDE 3: MULTI-COHORT DESIGN & TABLE 1 BASELINE DOMAIN SHIFT
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header_footer(s3, "02 队列设计", "四队列 2,088 例全景架构与显著高龄化真实世界域偏移（Table 1）",
                      "主研究三队列 N=1,589 完成 100% 物理归一化闭环；外部验证队列较发现集高龄 12–15 岁（P=1.79e-59）", 3)

    # Top row: 5 Cohort role cards
    cohorts = [
        ("发现与嵌套 CV 队列", "2026-05 (n = 1,106)", C_STEEL,
         "• 主诊 J44 慢阻肺: 493 例\n• 主诊 J47 支扩: 604 例\n• 气道谱系: 纯J47 563 / BCOS 77 / 纯J44 457\n• 中位年龄: 66.0 岁 (男 57.6%)"),
        ("盲态外部验证 I", "2026-02 (n = 383)", C_AMBER,
         "• 主诊 J44 慢阻肺: 370 例\n• 全程特征/阈值盲态隔离\n• 中位年龄: 78.0 岁 (+12岁!)\n• 多器官失代偿: 17.0%"),
        ("盲态外部验证 II", "2026-01 (n = 100)", C_RED,
         "• 主诊 J44 慢阻肺: 98 例\n• 极高龄独立盲态测试\n• 中位年龄: 81.0 岁 (+15岁!)\n• 房颤高达 19.0% / 多器官 22%"),
        ("阴性对照审计集", "2026-04 (n = 499)", C_MUTED,
         "• 纯支气管哮喘队列 (493 匹配)\n• 严格隔离于主模型之外\n• 证伪 2015 年编码与管电流\n  批次混杂及跨病种拼接假象"),
        ("纵向与生化构念集", "cohort848 (n = 848)", C_TEAL,
         "• 05队列 482 + 02队列 366\n• 血浆 NT-proBNP (n=645)\n• 1年呼吸住院 27.1% / 心血 3.7%\n• 全期心血管 15.0% / 心肺 59.1%"),
    ]
    for i, (tag, sub, col, txt) in enumerate(cohorts):
        cx = Inches(0.42 + i * 2.53)
        add_card(s3, cx, Inches(1.06), Inches(2.41), Inches(2.22), f"{tag}", col, title_size=10.8)
        add_textbox(s3, cx + Inches(0.11), Inches(1.44), Inches(2.20), Inches(0.28), sub, font_size=11.0, bold=True, color=C_NAVY)
        add_textbox(s3, cx + Inches(0.10), Inches(1.75), Inches(2.22), Inches(1.45), txt, font_size=9.2, color=C_TEXT, line_spacing=1.22)

    # Bottom: Compact Table 1
    add_textbox(s3, Inches(0.42), Inches(3.40), Inches(12.5), Inches(0.30),
                "表 1 核心摘要：三队列（N = 1,589）人口学高龄偏移 vs 物理归一化定量 CT 基准跨队列高度一致",
                font_size=11.5, bold=True, color=C_NAVY)
    t1_headers = ["基线特征与定量 CT 生物标志物", "三队列总计 (N=1,589)", "发现队列 2026-05 (n=1,106)", "盲态外验 I 2026-02 (n=383)", "盲态外验 II 2026-01 (n=100)", "跨队列 P 值"]
    t1_rows = [
        ["年龄，岁（中位数 [IQR]）", "71.0 [61.0, 79.0]", "66.0 [57.0, 77.0]", "78.0 [72.0, 82.0]", "81.0 [74.0, 84.0]", "1.79e-59"],
        ["男性占比 / 薄层 CT (≤1.5 mm)", "61.0% / 98.4%", "57.6% / 99.0%", "68.7% / 96.3%", "69.0% / 99.0%", "1.55e-04"],
        ["呼吸衰竭 (J96) / 肺心病 (I27)", "18.1% / 18.3%", "18.7% / 16.3%", "18.0% / 21.9%", "11.0% / 26.0%", "0.158 / 0.0056"],
        ["心力衰竭 (I50) / 心房颤动 (I48)", "14.3% / 6.4%", "11.6% / 4.9%", "19.3% / 7.6%", "25.0% / 19.0%", "<1e-05"],
        ["多器官心肺失代偿 (≥2 Hits)", "233 (14.7%)", "146 (13.2%)", "65 (17.0%)", "22 (22.0%)", "0.020"],
        ["PA/Ao 三维容积比（物理稳定）", "0.415 [0.364, 0.481]", "0.414 [0.364, 0.480]", "0.418 [0.367, 0.484]", "0.405 [0.362, 0.472]", "0.421 (稳定)"],
        ["微血管 BV5% / 全肺 Perc15 (HU)", "89.6% / -924", "89.7% / -924", "89.6% / -924", "89.5% / -924", "0.356 (稳定)"],
        ["右房 / 左房三维网格容积 (mL)", "64.7 / 51.9", "62.5 / 49.7", "68.2 / 57.9", "72.3 / 71.4", "<5e-06"],
        ["三维心胸比 CTR / AirQuant Pi10", "0.536 / 6.17 mm", "0.529 / 6.10 mm", "0.552 / 6.31 mm", "0.587 / 6.25 mm", "8.2e-07 / 0.039"],
    ]
    add_styled_table(s3, Inches(0.42), Inches(3.74), Inches(12.50), Inches(3.22),
                     t1_headers, t1_rows, col_widths=[3.10, 1.95, 2.15, 2.05, 1.95, 1.30],
                     font_size=9.3, highlight_rows={0, 5, 6})

    add_notes(s3, "这里展示了全部 2,088 例 CT 的队列架构。重点关注一个极为严苛的外部验证考验：两个盲态外部验证队列 2026-02 和 2026-01 的中位年龄高达 78 岁和 81 岁，比发现集高出 12 到 15 岁，伴随房颤和多器官失代偿率显著上升；但在双分支物理归一化后，肺动脉/主动脉比、微血管 BV5% 和 Perc15 等底层物理标尺在三队列间保持高度一致（P > 0.35）。")

    # =========================================================================
    # SLIDE 4: DATA INTEGRITY & 4 QUALITY AUDITS
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header_footer(s4, "03 质控审计", "数据与方法学基石：2,088 例原始 DICOM 零错连审计与三大反混杂质控",
                      "逐例穿透原始 .dcm 切片头、多源原始临床表与 CT-住院时间窗，彻底杜绝数据错连、MNAR 与批次假阳性", 4)

    audits = [
        ("审计 1：全库 2,088 例原始 DICOM 患者 ID 100% 零错连", C_TEAL, C_TEAL_BG,
         [("● 零重复与零错连：", "2,088/2,088 为严格唯一患者（0 重复）；既有已匹配 2,057/2,057 例原始 DICOM PatientID == 临床患者id（100.00%，0 错连）；StudyDate == 文件夹日期 100%。"),
          ("● 多源原始表完全吻合：", "other-info.xlsx 与三批次分表 ICD 100% 一致；E:\\cohort848.xlsx（n=848）年龄、性别及 I48/I50/I27 与主表 848/848 完全零误差；E:\\myInfo.csv 为纯哮喘库。"),
          ("● 找回 29/31 历史留空：", "旧脚本读到 DICOMDIR 致 31 例表头留空，从真实 .dcm 切片找回 29 例（全库可关联 99.90%，主三队列 99.87%）；新找回 22 例未入模患者零泄漏测试 Nomogram-Air5 达 0.800、A5 多器官达 1.000。")]),
        ("审计 2：CT–住院时间窗核查与 ≤30 天同期敏感性分析", C_STEEL, C_SKY,
         [("● 高度同期扫描：", "主三队列 1,565 例中，CT 扫描日与肺 CT 报告日中位间隔仅 1.0 天（P90 = 4.0 天），1,515/1,565（96.8%）严格处于 ±30 天同期窗口内（01队列 100%、02队列 99.5%）。"),
          ("● 50 例跨期均属同一人：", "仅 50 例（3.2%）间隔 >30 天，50/50 均为 100% 同一患者（44 例为入院前历史 CT）。"),
          ("● 严苛双端剔除纹丝不动：", "将 50 例从训练集与测试集同时剔除重跑 9 项旗舰终点，全部集成模型 |ΔAUC| ≤ 0.006（S1_19 LASSO 0.945→0.944；S1_08 反升 0.930→0.939；S2_01 0.929→0.930）。")]),
        ("审计 3：AirQuant 零腐蚀 (k=0) 破环消除重症 MNAR 偏倚", C_AMBER, C_AMBER_BG,
         [("● 崩溃非随机 (MNAR)：", "原管线 147 例（7.0%）骨架失败中 98.6% 源于粘液栓在掩膜内形成拓扑孔洞（中位 209 条环路），且高度富集于急性加重 COPD（OR=2.30, P=2.04e-6）与急性失代偿（OR=1.74）。"),
          ("● 重症小气道显著狭窄：", "破环恢复后证实该群平均气道内径更窄（5.98 vs 8.29 mm）、Pi10 更厚（6.93 vs 6.26 mm）、WA% 更高（74.0% vs 62.2%）。"),
          ("● 预后增益统计显著：", "147/147（100%）无腐蚀恢复后，纵向心肺事件纯影像预测性能显著提升（DeLong P = 0.0451）。")]),
        ("审计 4：物理归一化修复反转 & 阴性对照证伪批次混杂", C_RED, C_RED_BG,
         [("● 修复跨序列纹理反转：", "未归一化高频小波中位秩相关仅 ρ=0.690（最差 -0.89 倒置）；执行 1×1×1mm³+25-HU 归一化后，跨序列 J44.0 vs J44.9 外部 AUC 从反转态 0.292 恢复至 0.646（P=0.0294）。"),
          ("● 证伪哮喘编码批次假象：", "2026-04 哮喘队列 J45.903 表面 645 个 FDR 显著组学特征实为 2015 年编码切换与管电流（220→200 mA）混杂（日期+设备 AUC=0.937，同质层内归零 0/2,250）。"),
          ("● 杜绝生态学假象：", "隔离 2026-04，严格同病种队列内验证 + Z-Harmonized LOCO 去中心化检验。")]),
    ]
    for i, (ttl, col, bgc, bullets) in enumerate(audits):
        cx = Inches(0.42 + (i % 2) * 6.38)
        cy = Inches(1.06 + (i // 2) * 2.98)
        add_card(s4, cx, cy, Inches(6.14), Inches(2.82), ttl, col, bg_color=C_WHITE, title_size=11.6)
        add_bullets(s4, cx + Inches(0.12), cy + Inches(0.44), Inches(5.90), Inches(2.30),
                    bullets, font_size=9.7, lead_color=col, space_after=5, line_spacing=1.18)

    add_notes(s4, "在进入建模结果之前，我们做了四项非常扎实的底层数据质控。特别是最新的逐例真实 DICOM 切片头审计，证实 2,057 例已关联患者 100% 零错连、2,088 例零重复，并且剔除 50 例非同期扫描后 9 个核心模型 AUC 变动不超过 0.006；同时攻克了气道骨架 MNAR 偏倚、纹理反转与哮喘队列 2015 年批次混杂。")

    # =========================================================================
    # SLIDE 5: DUAL-BRANCH PIPELINE, 16 ROIs & THREE-AXIS ARCHITECTURE
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header_footer(s5, "04 技术体系", "双分支各向同性物理预处理、16 黄金解剖靶区与「一扫三维」设计",
                      "兼顾 IBSI 跨扫描仪纹理稳健性与连续 HU 绝对物理阈值精度，全流程 0 Energy 泄漏、折内严格去冗余", 5)

    # Top: Dual-branch pipeline + 16 ROIs
    add_card(s5, Inches(0.42), Inches(1.05), Inches(6.10), Inches(2.58), "双分支物理预处理与全库 2,088 例标尺重校准", C_STEEL, title_size=12.0)
    add_bullets(s5, Inches(0.56), Inches(1.48), Inches(5.82), Inches(2.08), [
        ("● 分支一（IBSI 纹理/几何）：", "1×1×1 mm³ 线性重采样 + σ=0.5 mm 高斯低通去锐利核噪声 + -1024 HU 锚点 25-HU 固定箱宽离散化，三队列 1,589/1,589（100%）全量提取闭环。"),
        ("● 分支二（连续 HU 密度测定）：", "在未离散化连续 HU 场上提取五叶 LAA-950%、Perc15、心外膜脂肪（[-190,-30] HU）及临床规范心脏钙化（≥130 HU、≥1mm² 斑块滤波与 dz/3.0 层厚加权）。"),
        ("● 物理标尺跨平台校准：", "按真实轴向长度重算 Vessel_CSA 与支气管-肺动脉比 BAR；为三维 CTR 增加肺底窄尖伪影屏蔽（26 项非 GPU 单元测试全通）。"),
    ], font_size=9.9, lead_color=C_NAVY, space_after=5)

    add_card(s5, Inches(6.72), Inches(1.05), Inches(6.20), Inches(2.58), "TotalSegmentator 三引擎 16 黄金靶区 & 四层级消融特征空间", C_TEAL, title_size=12.0)
    add_bullets(s5, Inches(6.86), Inches(1.48), Inches(5.92), Inches(2.08), [
        ("● 16 黄金解剖靶区：", "五肺叶（LUL/LLL/RUL/RML/RLL）+ 肺血管床 & 气道树 + 主动脉/主肺动脉/主气管 + 全心/左室心肌/左房/右房/左室/右室（严格对齐归一化网格）。"),
        ("● 四层级受控特征池（强制 0 Energy/TotalEnergy）：", ""),
        ("   ① PureTex（1,425 维）：", "纯高阶空间纹理（GLCM 456 + GLRLM 304 + GLSZM 304 + GLDM 266 + NGTDM 95），剥离全部体积/形状/血管/气道。"),
        ("   ② Set_Bio（156 维）：", "53 维三维气道（含 AirQuant 破环恢复）+ 103 维心腔/肺血管/肺气肿纯物理指标。"),
        ("   ③ 100%Norm（2,212 维）& ④ Nomogram-15：", "全量融合集 & 每轴 5 项零重叠极简床旁列线图。"),
    ], font_size=9.7, lead_color=C_NAVY, space_after=4)

    # Bottom: Three Axes Cards
    axes_info = [
        ("右心–呼衰轴（P_RH）：肺源性右心–通气失代偿", C_AMBER, C_AMBER_BG,
         "人群：纯 J44 COPD 三队列（05 n=493 训练 → 02 n=370 & 01 n=98 盲态外验）\n"
         "核心终点：\n"
         "• S1_19 呼衰合并肺心病（J96 & I27，四象限 A 轴锚点）\n"
         "• S1_20 / S1_21 多器官失代偿（≥2 Hits vs 代偿/稳定期）\n"
         "• S1_14 慢性 II 型高碳酸呼衰（J96.1）| S1_03 肺心病（I27）"),
        ("左房–房颤轴（P_AF）：左心共病与心房颤动基质", C_PURPLE, C_PURPLE_BG,
         "人群：纯 J44 COPD 三队列（05 n=493 训练 → 02 n=370 & 01 n=98 盲态外验）\n"
         "核心终点：\n"
         "• S1_08 慢阻肺合并房颤（I48 vs 无心脏病，四象限 B 轴锚点）\n"
         "• S1_09 房颤合并心力衰竭双重重构（I48 & I50）\n"
         "• S1_07 全人群 961 例零剔除房颤普筛（不剔除任何共病）"),
        ("气道连续谱（P_Air）：J47–BCOS–J44 与支扩失代偿", C_TEAL, C_TEAL_BG,
         "人群：2026-05 完整气道连续谱（N = 1,097，时序后半程盲态留出）\n"
         "核心终点：\n"
         "• S2_01 纯 J44 (457) vs 纯 J47 (563)，77 例 BCOS 盲态留出定位\n"
         "• S2_06 / S2_04 / S2_03 支扩合并肺心+呼衰 / 呼衰 / 肺心病\n"
         "• 跨病种零样本迁移：纯 J44 右心–呼衰轴 模型零重训 → 604 例 J47 支扩"),
    ]
    for i, (ttl, col, bgc, desc) in enumerate(axes_info):
        cx = Inches(0.42 + i * 4.22)
        add_card(s5, cx, Inches(3.84), Inches(4.06), Inches(3.06), ttl, col, bg_color=C_WHITE, title_size=11.3)
        add_rect(s5, cx + Inches(0.10), Inches(4.30), Inches(3.86), Inches(2.46), bgc, border_color=col, border_pt=0.6, rounded=True)
        add_textbox(s5, cx + Inches(0.18), Inches(4.38), Inches(3.70), Inches(2.30), desc, font_size=9.9, color=C_TEXT, line_spacing=1.28)

    add_notes(s5, "这一页总结我们的双分支物理预处理和一扫三维研究架构。所有特征筛选、Spearman < 0.90 去冗余、L1-LASSO 正则化和 Platt 校准均严格封闭在发现集训练折内完成，2026-02 和 2026-01 全程保持盲态。")

    # =========================================================================
    # SLIDE 6: FINDING 1 - SCALE-MODALITY MATCHING LAW (FIGURE 1)
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header_footer(s6, "05 核心发现一", "解剖尺度–特征模态匹配定律与三队列盲态外部验证（Figure 1）",
                      "宏观心肺失代偿由 156 维三维物理集主导且抗高龄偏移；毫米级气道谱系鉴别由 100% 归一化高阶纹理显著赋能", 6)

    fit_image_in_box(s6, resolve_fig("fig_master1_three_axis_normalized_ablation.png"),
                     Inches(0.42), Inches(1.04), Inches(8.15), Inches(5.90))

    add_card(s6, Inches(8.74), Inches(1.04), Inches(4.18), Inches(5.90), "头对头配对 DeLong 消融核心结论", C_NAVY, title_size=12.0)
    add_bullets(s6, Inches(8.88), Inches(1.50), Inches(3.90), Inches(5.30), [
        ("● 右心–呼衰轴（宏观右心–肺血管，物理集更抗过拟合）：", "盲态 2026-02 呼衰+肺心病（S1_19）Set_Bio LASSO 达 0.945（全集集成 0.926）；多器官失代偿 S1_20/S1_21 达 0.878 / 0.894（S1_20 物理集显著优于高维全集 P=0.0068）；慢性 II 型呼衰 J96.1 达 0.891（极高龄 01 达 0.860）。"),
        ("● 左房–房颤轴（宏观共病心房重构，跨三队列极稳健）：", "慢阻肺合并房颤（S1_08）三队列盲态宏平均 0.937（Z-Harm 0.941）；房颤+心衰（S1_09）高达 0.960（盲态 02 0.967，01 0.946）；全人群 961 例零剔除房颤普筛达 0.902 / 0.867。"),
        ("● 气道连续谱（毫米级管周微病变，归一化纹理显著增益）：", "纯 J44 vs 纯 J47 时序盲态留出 AUC 由物理集 0.908 显著升至 0.929（DeLong P = 0.0141）；支扩呼衰由 0.896 显著升至 0.934（P = 0.0206）；支扩肺心+呼衰达 0.991（NPV=100%）。"),
        ("● 跨病种零样本迁移（Panel C）：", "仅用纯 J44 训练的右心–呼衰轴 模型零重训直接预测 604 例支扩肺心+呼衰、肺心、呼衰，AUC 达 0.984 / 0.930 / 0.901！"),
    ], font_size=9.7, lead_color=C_STEEL, space_after=7, line_spacing=1.20)

    add_notes(s6, "图 1 完整呈现了 13 项临床终点的头对头配对 DeLong 消融。核心发现是一条清晰的解剖尺度匹配定律：大尺度心腔和大血管重构由 156 维物理集即可达到 0.88 到 0.97 的泛化天花板，且显著抗高龄域偏移；而毫米级气道连续谱和支扩呼衰则必须依赖归一化高阶滤波纹理才能显著突破瓶颈（P=0.014 与 0.021）。")

    # =========================================================================
    # SLIDE 7: FINDING 2 - PURE TEXTURE ABLATION & RAD-SCORE (FIGURE 3)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header_footer(s7, "06 核心发现二", "纯高阶空间纹理四方消融与折外 Texture Rad-Score 增量检验（Figure 3）",
                      "严格剥离体积/形状/血管后，1,425 维纯纹理单跑气道连续谱 达 0.88–0.90，并为床旁物理特征带来 +0.095 AUC（P=1.83e-9）", 7)

    fit_image_in_box(s7, resolve_fig("fig_texture_ablation_and_radscore_fusion.png"),
                     Inches(0.42), Inches(1.04), Inches(7.70), Inches(5.90))

    # Right top: Compact ablation table
    add_textbox(s7, Inches(8.30), Inches(1.06), Inches(4.62), Inches(0.30),
                "表 3 摘要：四层级消融与折外 Rad-Score 盲态 AUC", font_size=11.0, bold=True, color=C_NAVY)
    t3_h = ["终点", "PureTex", "Phys5", "Phys5+Tex", "DeLong P"]
    t3_r = [
        ["A: S1_19 呼衰+肺心", "0.854", "0.941", "0.942 (+0.001)", "0.713"],
        ["A: S1_20 多器官", "0.798", "0.868", "0.872 (+0.004)", "0.345"],
        ["A: S1_14 J96.1", "0.786", "0.871", "0.874 (+0.003)", "0.602"],
        ["B: S1_08 房颤", "0.689", "0.944", "0.938 (-0.006)", "0.092"],
        ["C: S2_01 J44 vs J47", "0.880", "0.802", "0.897 (+0.095)", "1.83e-9"],
        ["C: S2_04 支扩+呼衰", "0.899", "0.900", "0.918 (+0.018)", "0.0017"],
    ]
    add_styled_table(s7, Inches(8.30), Inches(1.40), Inches(4.62), Inches(2.58),
                     t3_h, t3_r, col_widths=[1.48, 0.72, 0.68, 1.04, 0.70],
                     font_size=8.6, highlight_rows={4, 5})

    add_card(s7, Inches(8.30), Inches(4.14), Inches(4.62), Inches(2.80), "为什么 LoG(1mm) 归一化纹理专攻气道连续谱？", C_TEAL, title_size=11.5)
    add_bullets(s7, Inches(8.42), Inches(4.56), Inches(4.38), Inches(2.30), [
        ("● 物理尺度精准匹配：", "σ = 1.0 mm 拉普拉斯高斯带通滤波核恰好响应直径 1–3 mm 的细支气管壁印戒征、树芽征黏液栓与管周渗出环。"),
        ("● 补齐 Pi10 重叠盲区：", "纯 J44 与纯 J47 平均气道壁厚 Pi10 高度重叠（6.20 vs 6.02 mm，单变量仅 0.56），叠加折外无泄漏 Texture Rad-Score 即刻跃升 +0.095 AUC。"),
        ("● 临床建模范式启示：", "拒绝“一刀切”堆砌高维纹理——宏观心腔用物理几何保外推，微观肺实质用归一化纹理破上限。"),
    ], font_size=9.6, lead_color=C_NAVY, space_after=5, line_spacing=1.18)

    add_notes(s7, "为了直接回答“高阶空间纹理到底有没有用”，我们专门剥离了一切形状、体积、血管和气道指标，仅用 1,425 维 GLCM/GLRLM/GLSZM/GLDM/NGTDM 纯纹理矩阵做四方消融。结果显示在气道连续谱 上，仅叠加 1 维无泄漏折外纹理 Rad-Score 就将床旁 5 指标的盲态 AUC 从 0.802 推升至 0.897（P = 1.83×10⁻⁹），而在右心–呼衰轴/B 上几乎零增量。")

    # =========================================================================
    # SLIDE 8: FINDING 3 - FINAL L1-LASSO NONZERO CATALOG (FIGURE 4)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header_footer(s8, "07 核心发现三", "最终 L1-LASSO 模型精确非零特征谱与病理生理机制解码（Figure 4）",
                      "从 2,212 维 100% 归一化全池中极致稀疏收敛至 8–47 项非零特征，每项回归系数与临床血流动力学严丝合缝", 8)

    fit_image_in_box(s8, resolve_fig("fig_final_lasso_nonzero_coefficients_forest.png"),
                     Inches(0.42), Inches(1.04), Inches(8.00), Inches(5.90))

    lasso_cards = [
        ("右心–呼衰轴：S1_19 呼衰+肺心（16 项，盲态 0.932）", C_AMBER,
         "#1 PA/Ao 容积比 (+0.614, 盲态单变量 0.857)\n"
         "#2 RV/LV 容积比 (+0.453, 5/5折全中, 室间隔受压)\n"
         "#3 LLL 归一化 GLSZM 方差 (+0.264) & 右房表面积 (+0.217)\n"
         "★ 慢性 II 型呼衰 J96.1（17 项）：主气管球形度（刀鞘气管 β=-0.538, 5/5折）高居全模型 2,212 维榜首第 1 位！"),
        ("左房–房颤轴：S1_08 房颤（极致稀疏 8 项，盲态 0.930）", C_PURPLE,
         "#1 右房三维容积 (+0.808, 房颤组 142 vs 61 mL 达 2.3×)\n"
         "#2 左房表面积体积比 SVR (-0.689, 房颤左房 127 vs 49 mL 达 2.6×，高张力球形化膨胀)\n"
         "#3–5 左房短轴/冠状最大跨径 & 物理校准 CTR (+0.201)\n"
         "★ 前 5 项心房三维几何即占全部绝对系数权重 92%！"),
        ("气道连续谱：S2_01 J44 vs J47（47 项，23 纹理）", C_TEAL,
         "→ 指向 J44：低 Lung_Perc15 (-0.621)、高 LUL LAA-950% (+0.420)、RUL 短游程低密度微气肿纹理 (+0.367)\n"
         "→ 指向 J47：RUL LoG(1mm) RunEntropy (-0.525)、LLL LoG(1mm) 依赖熵 (-0.416) & 灰度方差（全库单变量 #1, 0.793）、RUL 扩张气道占比 (-0.290, 3.4×)"),
    ]
    for i, (ttl, col, txt) in enumerate(lasso_cards):
        cy = Inches(1.04 + i * 2.02)
        add_card(s8, Inches(8.58), cy, Inches(4.34), Inches(1.86), ttl, col, title_size=10.1)
        add_textbox(s8, Inches(8.68), cy + Inches(0.42), Inches(4.14), Inches(1.38), txt, font_size=9.2, color=C_TEXT, line_spacing=1.18)

    add_notes(s8, "这里展示的是全部 2,212 维特征池经严格折内去冗余后 L1-LASSO 选出的最终精确非零特征。特别值得强调三个标志性发现：第一，慢性 II 型高碳酸呼衰排名第一的是主气管三维球形度塌陷（经典放射学刀鞘气管）；第二，房颤仅需 8 项特征，且 92% 权重集中于左右双心房球形化扩张；第三，支扩与慢阻肺鉴别中 23 项归一化滤波纹理占了 43.5% 的总权重。")

    # =========================================================================
    # SLIDE 9: CORRELATION & CROSS-MODALITY COUPLING (FIGURE 5)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header_footer(s9, "08 机制耦合", "气道×组学相关性正交解耦与三大跨模态病理生理耦合定律（Figure 5）",
                      "基于三队列全量 N=1,589 相关性网络审计，揭示小气道重塑与外周微血管修剪、宏观支扩与微观渗出的生物物理偶联", 9)

    fit_image_in_box(s9, resolve_fig("fig3_feature_correlation_and_cross_modality.png"),
                     Inches(0.42), Inches(1.04), Inches(8.15), Inches(5.90))

    add_card(s9, Inches(8.74), Inches(1.04), Inches(4.18), Inches(5.90), "全队列 N=1,589 跨模态机制洞察", C_NAVY, title_size=12.0)
    add_bullets(s9, Inches(8.88), Inches(1.50), Inches(3.90), Inches(5.30), [
        ("● 耦合定律 1（气道炎症 ↔ 微血管修剪）：", "AirQuant 标准气道壁厚 Pi10 与 <5 mm² 外周肺微血管血容量占比 Vessel_BV5% 呈高度显著负相关（ρ = -0.365, P < 10⁻⁴⁰），直接印证小气道阻塞诱发局部低氧性毛细血管床收缩与修剪。"),
        ("● 耦合定律 2（宏观支扩 ↔ 微观渗出）：", "下叶扩张气道容积占比与中下肺叶 1mm LoG 归一化区域非均匀性显著正相关（ρ = +0.445, P < 10⁻⁵⁵），印证宏观柱囊状支扩与微观管周树芽渗出同源共生。"),
        ("● 远端小气道开关（驱动支扩呼衰）：", "常规 Pi10 难以区分 J44 与 J47，但在支扩合并呼衰（S2_04）中，AirQuant 第 5 代以远壁厚比 TD_fwhm_gen5+ 单变量 AUC 陡升至 0.742，揭示远端气道闭塞才是呼衰阈值开关。"),
        ("● 双轴正交的解剖学根源：", "左心房几何模块与肺气肿（|ρ|=0.132）、AirQuant 气道（|ρ|=0.161）近乎完全正交，且中远端气道指标与全部 2,105 维非气道组学最大相关性仅 0.24–0.31。"),
    ], font_size=9.7, lead_color=C_TEAL, space_after=7, line_spacing=1.20)

    add_notes(s9, "图 5 从相关性网络层面解答了为什么我们的右心–呼衰轴 和左房–房颤轴 可以正交分离、以及为什么 AirQuant 不可或缺：左房几何与肺气肿、小气道几乎完全正交（相关系数仅 0.13–0.16）；而 AirQuant 管壁增厚与微血管修剪 BV5% 存在极强的负相关（-0.365），清晰串联起了气道炎症到肺血管重构的病理链条。")

    # =========================================================================
    # SLIDE 10: FINDING 4 - 2D ORTHOGONAL QUADRANTS & DCA (FIGURE 2)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header_footer(s10, "09 核心发现四", "二维正交心肺四象限、气道连续谱与临床 DCA（Figure 2）",
                      "全量 N=961 纯 COPD 零剔除投射：盲态外部 2026-02 多器官失代偿呈 5.9% → 45.1% 陡峭阶梯，Q2 两大外部队列呼衰率均 0%", 10)

    fit_image_in_box(s10, resolve_fig("fig_master2_joint_2d_quadrants_and_dca.png"),
                     Inches(0.42), Inches(1.04), Inches(7.70), Inches(5.90))

    add_textbox(s10, Inches(8.28), Inches(1.06), Inches(4.65), Inches(0.30),
                "表 5：盲态外部 2026-02 全员（N=370，零剔除）四象限", font_size=10.5, bold=True, color=C_NAVY)
    t5_h = ["象限 (占比)", "≥1 Hit", "≥2 Hits", "J96 呼衰", "I48 房颤"]
    t5_r = [
        ["Q0 低危 (63.8%)", "25.8%", "5.9% (1×)", "8.5%", "1.3%"],
        ["Q1 右心 (18.1%)", "74.6%", "34.3% (5.8×)", "46.3%", "6.0%"],
        ["Q2 左房 (4.3%)", "75.0%", "31.3% (5.3×)", "0.0%*", "43.8% (34×)"],
        ["Q3 双心 (13.8%)", "84.3%", "45.1% (7.6×)", "35.3%", "29.4%"],
    ]
    add_styled_table(s10, Inches(8.28), Inches(1.40), Inches(4.64), Inches(2.08),
                     t5_h, t5_r, col_widths=[1.36, 0.72, 0.96, 0.74, 0.86],
                     font_size=8.6, highlight_rows={2, 3})

    add_card(s10, Inches(8.28), Inches(3.64), Inches(4.64), Inches(3.30), "四象限临床精准分诊与气道谱系亮点", C_PURPLE, title_size=11.3)
    add_bullets(s10, Inches(8.40), Inches(4.06), Inches(4.40), Inches(2.80), [
        ("● Q2 左房-房颤型极致正交解耦：", "盲态 02 房颤达 43.8%（外部 01 达 66.7%，全集 50.0%），但两大盲态外部队列 J96 呼衰均为 0.0%（0/28）→ 直接转诊 24h 动态心电与抗凝评估。"),
        ("● Q1 右心-呼衰型 vs Q3 双心极高危：", "Q1 集中爆发呼衰（46.3%）与肺心病（43.3%）→ 优先血气与无创通气/心超；Q3 任一器官受累高达 84.3% → 呼吸+心内联合监护。"),
        ("● BCOS 连续谱自然居中（Panel C）：", "未参与训练的 77 例 BCOS 盲态评分均值 0.484，自发定位于纯 J47（0.204）与纯 J44（0.747）正中央（趋势 P < 10⁻¹⁶⁰）。"),
        ("● 临床 DCA 净获益（Panel D）：", "联合指数 R_AB（盲态 AUC 0.817 vs Age+Sex 0.544）在 8%–55% 全临床决策阈值区间持续提供正净获益。"),
    ], font_size=9.3, lead_color=C_NAVY, space_after=5, line_spacing=1.18)

    add_notes(s10, "图 2 展示了我们在全部 961 例纯 COPD 患者零剔除条件下进行的二维正交四象限分型。最引人注目的是 Q2 象限：在 2026-02 和 2026-01 两大盲态外部队列中，Q2 房颤高达 43.8% 至 66.7%，但呼吸衰竭率均为 0.0%（0/28），说明我们精准分离出了独立于低氧通气衰竭之外的左房电重构亚群。")

    # =========================================================================
    # SLIDE 11: FINDING 5 - OBJECTIVE NT-proBNP, RADIOLOGIST & PROSPECTIVE DOUBLE DISSOCIATION (FIGURE 8)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    add_header_footer(s11, "10 核心发现五", "零 ICD 客观 NT-proBNP、放射科报告与纵向双分离（Figure 8）",
                      "完全脱离 ICD 编码验证四象限：血浆 NT-proBNP 近 10 倍阶梯，住院机械通气、放射科阅片与未来心/肺事件全部呈双向双分离", 11)

    fit_image_in_box(s11, resolve_fig("fig_clinical_biochemical_and_longitudinal_quadrant_validation.png"),
                     Inches(0.42), Inches(1.04), Inches(8.15), Inches(5.90))

    add_card(s11, Inches(8.74), Inches(1.04), Inches(4.18), Inches(5.90), "四大零 ICD 独立客观临床铁证（Table 7）", C_RED, title_size=11.8)
    add_bullets(s11, Inches(8.88), Inches(1.48), Inches(3.90), Inches(5.36), [
        ("● 1. 客观血浆 NT-proBNP 10 倍跃升（n=645）：", "Q0 144 → Q1 229 → Q2 1,126 → Q3 1,370 pg/mL（P=1.81e-34；盲态 02 P=8.40e-12）；平扫 CT 左房–房颤轴 零 ICD 直接预测 NT-proBNP ≥900 / ≥1,800 pg/mL 达 AUC 0.822 / 0.847（盲态 0.801 / 0.828）！同时 Q2/Q3 肌酐显著升高（心肾负荷）。"),
        ("● 2. 住院机械通气与重症护理（N=961）：", "Q1 住院机械通气高达 13.8%（Q0 1.9% 的 7.3×，右心–呼衰轴 AUC=0.754）、ICU/特级 14.9%；而 Q2 机械通气仅 2.2%，但 ADL 功能受限（63.0%）与超长住院最高。"),
        ("● 3. 放射科医师盲态报告双分离（N=1,565）：", "Q1 报告肺动脉增宽 23.9%（10×，右心–呼衰轴 一致性 AUC=0.829）；Q2 仅 4.3%，但心影增大达 45.7%（左房–房颤轴 AUC=0.785）、胸水 41.3%；气道连续谱 BCOS 双阳性高达 59.7%。"),
        ("● 4. 前瞻性纵向预后双分离（cohort848, n=848）：", "精确 1 年 KM 全显著（心肺 Log-Rank P=0.0029）。校正 Age+Sex+CCI 后：Q2 独立驱动全期心血管事件（47.1%, 盲态02 56.2%, aOR=4.93, P=1.7e-5）及 1年心血管（aOR=4.21, P=0.020）；Q1 独立驱动 1年呼吸住院（aOR=1.73, P=0.004）与 1年复合心肺（aOR=1.81, P=0.0015）！"),
    ], font_size=9.4, lead_color=C_NAVY, space_after=6, line_spacing=1.18)

    add_notes(s11, "这是全篇最具杀伤力的独立外部构念与预后证据（图 8 与表 7）。它彻底打消了审稿人关于“横断面 ICD 编码循环论证”的顾虑：不依赖任何 ICD 编码，血浆 NT-proBNP 跨四象限呈近 10 倍跃升（P=1.8×10⁻³⁴），左房–房颤轴 零 ICD 预测 NT-proBNP ≥1800 的 AUC 达 0.847；更重要的是，在校正年龄、性别和 CCI 后的前瞻随访中，Q2 特异性驱动未来心血管事件（aOR=4.93），Q1 特异性驱动 1 年呼吸急性加重再住院（aOR=1.73），完美重现了横断面发现的双分离机制！")

    # =========================================================================
    # SLIDE 12: CROSS-DISEASE ZERO-SHOT & COHORT848 1-YR INCREMENTAL VALUE
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_header_footer(s12, "11 泛化与预后", "跨病种零样本迁移（COPD → 支扩）与 cohort848 纵向增量预测价值",
                      "纯 COPD 习得的右心-肺血管定律零样本通用于 604 例支气管扩张（AUC 0.984），且显著提升 1 年临床预后预测", 12)

    # Left half: Zero-Shot Transfer
    add_card(s12, Inches(0.42), Inches(1.06), Inches(6.15), Inches(5.86), "跨病种零样本机制迁移：Pure J44 COPD → 604 例 Pure J47 支扩", C_TEAL, title_size=12.0)
    add_textbox(s12, Inches(0.58), Inches(1.48), Inches(5.85), Inches(0.60),
                "实验设定：模型 100% 仅在纯 J44 慢阻肺（2026-05）上训练，零支气管扩张样本微调（Zero-Shot），直接盲态预测 604 例主诊断 J47 支扩患者心肺失代偿：",
                font_size=10.2, color=C_MUTED, line_spacing=1.22)
    zs_h = ["纯 J44 源模型 → J47 支扩目标终点", "支扩阳性/总计", "Zero-Shot AUC [95% CI]", "Brier"]
    zs_r = [
        ["S1_19 → S2_06 支扩肺心+呼衰", "41 / 510", "0.984 [0.970–0.995]", "0.0305"],
        ["Nomogram-RH5 → S2_06 (仅5特征!)", "41 / 510", "0.980 [0.962–0.994]", "0.0360"],
        ["S1_03 → S2_03 支扩肺源性心脏病", "64 / 533", "0.930 [0.893–0.962]", "0.0724"],
        ["S1_14 → S2_04 支扩呼吸衰竭", "84 / 553", "0.901 [0.861–0.935]", "0.0778"],
    ]
    add_styled_table(s12, Inches(0.58), Inches(2.18), Inches(5.82), Inches(2.15),
                     zs_h, zs_r, col_widths=[2.26, 1.00, 1.80, 0.76], font_size=9.2, highlight_rows={0, 1})

    # Mechanistic cascade diagram box
    add_rect(s12, Inches(0.58), Inches(4.56), Inches(5.82), Inches(2.14), C_TEAL_BG, border_color=C_TEAL, border_pt=1.0, rounded=True)
    add_textbox(s12, Inches(0.72), Inches(4.66), Inches(5.55), Inches(0.32),
                "跨慢性气道疾病共同终末心肺通路（机制解读）", font_size=11.5, bold=True, color=C_TEAL)
    add_textbox(s12, Inches(0.72), Inches(5.02), Inches(5.55), Inches(1.56),
                "尽管慢阻肺（上叶肺气肿）与支扩（中下叶柱囊状扩张+管周渗出）在肺实质基底谱系截然不同，但一旦进展至失代偿阶段，均遵循同一套跨病种三维生物物理定律：\n\n"
                "  气道阻塞/壁厚 (Pi10↑)  →  低氧性外周微血管修剪 (BV5%↓)\n"
                "  →  主肺动脉扩张 (PA/Ao↑)  →  右心重构/室间隔压迫 (RA↑, RV/LV↑)",
                font_size=10.2, bold=False, color=C_TEXT, line_spacing=1.28)

    # Right half: cohort848 unified dual-branch longitudinal incremental value
    add_card(s12, Inches(6.78), Inches(1.06), Inches(6.14), Inches(5.86), "cohort848（n=848）统一双分支校准底座 1 年纵向增量验证", C_STEEL, title_size=12.0)
    add_textbox(s12, Inches(6.94), Inches(1.48), Inches(5.82), Inches(0.60),
                "全部五支 cohort848 纵向分析管线统一接入物理标尺重校准后的双分支归一化 + 100% 破环 AirQuant + BAR 特征底座，在临床基线上评估严格嵌套 CV 增量：",
                font_size=10.2, color=C_MUTED, line_spacing=1.22)
    c8_h = ["纵向随访终点 (事件率)", "纯临床", "纯影像 CT", "临床+CT", "ΔAUC / P 值"]
    c8_r = [
        ["1年呼吸急性加重再住院 (27.1%)", "0.550", "0.618", "0.627", "+0.077 (P=0.0008**)"],
        ["  ┗ 跨批次外推 05→02 (n=366)", "0.564", "0.611", "0.608", "纯影像外推最稳"],
        ["1年主要心血管事件 (3.7%)", "0.642", "0.694", "0.705", "+0.063 (cNRI=0.372)"],
        ["全期复合心肺事件 (59.1%)", "0.560", "0.588", "0.605", "+0.045 (P=0.026*)"],
        ["1年复合心肺事件 (30.0%)", "0.576", "0.617", "0.627", "+0.051 (cNRI=0.325)"],
    ]
    add_styled_table(s12, Inches(6.94), Inches(2.18), Inches(5.82), Inches(2.38),
                     c8_h, c8_r, col_widths=[2.12, 0.72, 0.80, 0.78, 1.40], font_size=8.9, highlight_rows={0, 2, 3})

    add_rect(s12, Inches(6.94), Inches(4.74), Inches(5.82), Inches(1.96), C_SKY, border_color=C_STEEL, border_pt=1.0, rounded=True)
    add_textbox(s12, Inches(7.08), Inches(4.84), Inches(5.55), Inches(0.30),
                "纵向重分类获益（cNRI / IDI）与跨批次稳定性", font_size=11.3, bold=True, color=C_STEEL)
    add_bullets(s12, Inches(7.08), Inches(5.18), Inches(5.55), Inches(1.45), [
        ("● 显著净重分类改善：", "叠加四轴物理 CT 表型后，1 年呼吸再住院 cNRI = 0.325、IDI = 0.049；1 年心血管事件 cNRI = 0.372。"),
        ("● 消除未归一化塌缩：", "双分支 100% 物理归一化（0 Energy）彻底修复了未归一化组学在 2026-05 → 2026-02 跨批次预后外推中的性能塌缩。"),
    ], font_size=9.9, lead_color=C_NAVY, space_after=5)

    add_notes(s12, "这一页从跨病种和跨时间两个维度证明了框架的强大泛化力。左侧仅在纯慢阻肺上训练的模型零样本直接迁移到 604 例支气管扩张患者，预测肺心病合并呼衰的 AUC 高达 0.984，即使只用 5 项床旁物理指标也能达到 0.980；右侧在 848 例纵向随访队列上，校准后的双分支 CT 表型显著提升 1 年呼吸重入院（+0.077, P=0.0008）和全期心肺事件预测。")

    # =========================================================================
    # SLIDE 13: REAL CT CASE ATLAS (FIGURE 6A & 6B)
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    add_header_footer(s13, "12 影像图谱", "盲态外部验证真实三维 CT 16 靶区分割叠加与六维表型雷达图谱（Figure 6）",
                      "直观呈现四象限正交解剖差异（左：Q0–Q3）与气道连续谱（右：Pure J47 — BCOS — Pure J44 及 1mm LoG 管周响应）", 13)

    # Side-by-side images respecting exact aspect ratios: atlas1 (0.84 portrait) and atlas2 (1.20 landscape)
    fit_image_in_box(s13, resolve_fig("fig_atlas1_four_quadrant_ct_radar.png"),
                     Inches(0.42), Inches(1.04), Inches(5.15), Inches(5.22))
    fit_image_in_box(s13, resolve_fig("fig_atlas2_airway_continuum_ct_radar.png"),
                     Inches(5.74), Inches(1.04), Inches(7.18), Inches(5.22))

    # Bottom concise clinical reading bar
    add_rect(s13, Inches(0.42), Inches(6.34), Inches(12.50), Inches(0.68), C_WHITE, border_color=C_STEEL, border_pt=0.9, rounded=True)
    add_textbox(s13, Inches(0.56), Inches(6.40), Inches(12.22), Inches(0.56),
                "典型盲态病例解码：  ① Case-Q1（右心呼衰型）左房仅 52 mL，但右房剧扩至 164 mL、RV/LV=2.32、PA/Ao=0.76、BV5% 降至 85.8%、刀鞘气管 0.425；  "
                "② Case-Q2（左房房颤型）左房球形扩至 115 mL，但 PA/Ao=0.36、BV5%=90.7% 与主气管 0.472 完全正常；  "
                "③ Case-BCOS 同肺兼具上叶气肿空腔与下叶支扩及 1mm LoG 管周炎性高亮环（评分 0.596 居中）。",
                font_size=9.5, color=C_TEXT, line_spacing=1.22)

    add_notes(s13, "图 6 给临床放射科和呼吸科医生提供了极其直观的可解释性。左边是盲态外部队列 2026-02 四个象限代表患者的真实 CT 切面和 16 靶区分割，可以清楚看到 Q1 右房室剧烈扩张而左房正常，Q2 恰好相反左房球形扩大而肺动脉与微血管完全正常；右边则展示了 BCOS 患者在同一双肺中同时出现上叶肺气肿和下叶 LoG 1mm 支扩炎性环。")

    # =========================================================================
    # SLIDE 14: 15-FEATURE BEDSIDE NOMOGRAM & CLOSED-FORM EQUATIONS (FIGURE 7)
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    add_header_footer(s14, "13 床旁转化", "15 特征极简临床床旁列线图与 PACS / HIS 闭式部署方程（Figure 7）",
                      "每轴仅保留 5 项零重叠可解释物理/归一化指标，无损保留 97.0%–100.9% 盲态外部性能，3 条显式线性方程即刻落地", 14)

    fit_image_in_box(s14, resolve_fig("fig_nomogram_three_axis_bedside_scorecard.png"),
                     Inches(0.42), Inches(1.04), Inches(7.35), Inches(5.90))

    # Right top: Retention Table 6
    add_textbox(s14, Inches(7.92), Inches(1.06), Inches(5.00), Inches(0.28),
                "表 6 摘要：15 特征列线图盲态性能保留率（DeLong 全无损）", font_size=10.6, bold=True, color=C_NAVY)
    t6_h = ["床旁列线图与终点", "盲态 AUC [95% CI]", "保留率", "NPV"]
    t6_r = [
        ["Nomogram-RH5 → 呼衰+肺心", "0.941 [0.899–0.976]", "99.6%", "96.4%"],
        ["Nomogram-RH5 → 零样本支扩", "0.980 [0.962–0.994]", "99.6%", "—"],
        ["Nomogram-AF5 → 房颤 I48", "0.944 [0.894–0.980]", "100.6%", "96.9%"],
        ["Nomogram-AF5 → 房颤+心衰", "0.971 [0.935–0.994]", "100.9%", "99.1%"],
        ["Nomogram-Air5 → J44 vs J47", "0.881 [0.849–0.911]", "97.0%", "87.2%"],
    ]
    add_styled_table(s14, Inches(7.92), Inches(1.38), Inches(5.00), Inches(2.12),
                     t6_h, t6_r, col_widths=[2.02, 1.50, 0.74, 0.74], font_size=8.4, highlight_rows={1, 3})

    # Right bottom: 3 Closed-Form Equations
    add_card(s14, Inches(7.92), Inches(3.64), Inches(5.00), Inches(3.30), "PACS / HIS 一秒嵌入闭式线性方程（零黑箱依赖）", C_NAVY, title_size=11.0)
    eqs = [
        ("● 右心–呼衰轴（呼衰+肺心病 Nomogram-RH5）：",
         "Logit(P_RH) = 25.805 + 8.273·(PA/Ao) + 0.0224·RA_mL + 2.006·(RV/LV) − 0.267·BV5% − 26.367·Trachea_Sph"),
        ("● 左房–房颤轴（左心共病房颤重构 Nomogram-AF5）：",
         "Logit(P_AF) = −51.156 + 0.0484·LA_mL + 19.464·LA_Sph + 0.0994·RA_Diam + 6.304·CTR + 44.551·Myo_Sph"),
        ("● 气道连续谱（谱系鉴别 Nomogram-Air5，BCOS≈0.49）：",
         "Logit(P_J44) = 4.170 − 0.478·RUL_Air% − 0.0230·RLL_Air% + 0.0173·WA%_G4 + 0.1168·LUL_LAA950% − 0.4948·LLL_LoG1mmVar"),
        ("● 联合分诊输出：",
         "P_k = 1 / (1 + exp(−Logit(P_k)))；R_CP = 1 − (1−P_RH)(1−P_AF)，自动判定 Q0–Q3 象限并推送床旁分诊建议。"),
    ]
    add_bullets(s14, Inches(8.04), Inches(4.06), Inches(4.76), Inches(2.80),
                eqs, font_size=8.9, lead_color=C_STEEL, space_after=5, line_spacing=1.18)

    add_notes(s14, "为了真正打通临床最后一公里，我们将两千维模型无损压缩成了每轴 5 项零重叠指标的 15 特征床旁列线图。在盲态外部队列上保留了 97.0% 到 100.9% 的判别力，比如 Nomogram-AF5 预测房颤+心衰的盲态 AUC 甚至达到 0.971、NPV 99.1%。右边这三条显式闭式方程无需黑箱 GPU 推理服务器，即可直接集成到医院 PACS/HIS 中实现一秒自动风险分诊。")

    # =========================================================================
    # SLIDE 15: INNOVATION SUMMARY, LIMITATIONS & TRANSLATIONAL ROADMAP
    # =========================================================================
    s15 = prs.slides.add_slide(blank_layout)
    add_header_footer(s15, "14 总结展望", "核心创新体系总结、客观局限性与下一阶段临床转化路线",
                      "已完成从底层影像工程、多队列盲态验证、客观生化与预后验证到论文全稿及开源代码库的完整科研交付", 15)

    # Left: 4 Innovation Pillars
    add_card(s15, Inches(0.42), Inches(1.06), Inches(6.25), Inches(5.86), "四大核心学术创新与可复现交付成果", C_NAVY, title_size=12.5)
    add_bullets(s15, Inches(0.58), Inches(1.54), Inches(5.95), Inches(5.25), [
        ("① 底层工程与数据全闭环：", "完成 1,589 例双分支 100% 物理归一化提取、147/147 例 AirQuant 零腐蚀破环恢复、全库 2,088 例物理标尺重校准及 2,057/2,057 原始 DICOM 零错连审计，全部代码与 26 项单元测试已开源（GitHub）。"),
        ("② 方法学范式突破（尺度匹配定律）：", "通过四方配对 DeLong 消融与折外 Texture Rad-Score 检验，首次定量界定宏观心腔/大血管物理几何 vs 毫米级 1mm LoG 归一化纹理在胸部 CT 中的各自最优作用边界。"),
        ("③ 病理生理与预后双分离新发现：", "通过客观 NT-proBNP（10 倍分层，零 ICD AUC 0.847）、机械通气、放射科盲态报告及前瞻随访，首次证实 Q1（驱动 1 年呼吸再住院 aOR=1.73）与 Q2（驱动未来心血管事件 aOR=4.93）的正交双分离，并发现纯 COPD → 支扩跨病种零样本迁移定律（AUC 0.984）。"),
        ("④ 临床即刻转化与论文全稿就绪：", "凝练 15 特征极简闭式列线图方程与交互式床旁计算器；完整中英文论文稿（Tables 1–7, Figures 1–8）已全部对齐最新校准与验证结果。"),
    ], font_size=10.3, lead_color=C_STEEL, space_after=10, line_spacing=1.24)

    # Right top: Limitations
    add_card(s15, Inches(6.90), Inches(1.06), Inches(6.02), Inches(2.60), "客观研究局限性（主动审慎披露）", C_AMBER, title_size=12.0)
    add_bullets(s15, Inches(7.04), Inches(1.50), Inches(5.74), Inches(2.08), [
        ("● 区域单体系来源：", "虽包含跨年龄（+15 岁）三独立队列及 Z-Harm 去中心化检验，仍需跨省市、多厂商（GE/Siemens/Philips/联影）外部前瞻中心验证。"),
        ("● 同步生理与竞争风险数据：", "回顾性队列已补齐 NT-proBNP、放射科报告与 1 年/全期事件，但尚缺全员基线肺功能（FEV1/FVC、DLCO）、超声 PASP 与院外全因死亡精确日期。"),
        ("● 无门控心脏替代指标：", "平扫整心钙化与心外膜脂肪为非门控形态学替代指标，不等同于心电门控冠脉 CTA Agatston 积分。"),
    ], font_size=9.8, lead_color=C_AMBER, space_after=6, line_spacing=1.20)

    # Right bottom: 3-Step Roadmap
    add_card(s15, Inches(6.90), Inches(3.84), Inches(6.02), Inches(3.08), "下一阶段推进与转化路线（2027 里程碑）", C_TEAL, title_size=12.0)
    steps = [
        ("阶段一 · 顶刊论文投稿", C_STEEL, "锁定 Lancet Digital Health / ERJ / Radiology / AJRCCM，整理 TRIPOD+AI 核对表与开源代码仓 DOI，提交主论文。"),
        ("阶段二 · 多中心前瞻标定", C_TEAL, "联动合作医院前瞻性纳入配对肺功能、超声心动图 PASP 与死亡随访队列，建立竞争风险 Fine-Gray 生存模型。"),
        ("阶段三 · PACS/HIS 静默试点", C_PURPLE, "将 15 特征闭式方程打包为轻量 Docker 插件接入放射科 PACS，开展住院 COPD 心肺四象限自动化预警前瞻临床试验。"),
    ]
    for i, (st, col, desc) in enumerate(steps):
        sy = Inches(4.30 + i * 0.84)
        add_rect(s15, Inches(7.06), sy, Inches(1.88), Inches(0.68), col, rounded=True)
        add_textbox(s15, Inches(7.10), sy, Inches(1.80), Inches(0.68), st, font_size=9.8, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_rect(s15, Inches(9.02), sy, Inches(3.74), Inches(0.68), C_BG, border_color=C_BORDER, border_pt=0.6, rounded=True)
        add_textbox(s15, Inches(9.10), sy + Inches(0.04), Inches(3.58), Inches(0.60), desc, font_size=9.1, color=C_TEXT, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.15)

    add_notes(s15, "最后总结我们的四大核心创新、三点客观局限以及下一阶段的顶刊投稿、多中心前瞻生理标定和 PACS/HIS 临床插件试点路线。")

    # =========================================================================
    # SLIDE 16: CLOSING / Q&A HERO
    # =========================================================================
    s16 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s16, C_NAVY_DARK)
    add_rect(s16, Inches(0), Inches(0), SLIDE_W, Inches(0.14), C_TEAL)
    add_rect(s16, Inches(0), Inches(7.36), SLIDE_W, Inches(0.14), C_GOLD)

    add_textbox(s16, Inches(1.0), Inches(1.85), Inches(11.333), Inches(1.1),
                "敬请各位专家批评指正", font_size=40.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s16, Inches(1.0), Inches(3.00), Inches(11.333), Inches(0.65),
                "Thank You for Your Attention  ·  Questions & Discussion",
                font_size=20.0, color=C_GOLD, align=PP_ALIGN.CENTER)

    add_rect(s16, Inches(3.15), Inches(3.95), Inches(7.033), Inches(0.02), C_TEAL)
    tb16 = s16.shapes.add_textbox(Inches(1.5), Inches(4.25), Inches(10.333), Inches(2.10))
    tf16 = tb16.text_frame
    tf16.word_wrap = True
    closing_lines = [
        ("单次平扫胸部 CT「一扫三维」定量影像表型研究", 15.0, True, C_WHITE),
        ("北京市自然科学基金-大兴创新联合基金重点项目（项目编号：L256014）", 13.5, False, RGBColor(0xE2, 0xE8, 0xF0)),
        ("", 8.0, False, C_SUBTLE),
        ("开源代码与可复现验证仓库：https://github.com/Distagon-T/copd-radiomics", 12.5, False, RGBColor(0xCB, 0xD5, 0xE1)),
        ("全量论文档案：docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md", 12.5, False, RGBColor(0xCB, 0xD5, 0xE1)),
    ]
    for i, (txt, fsz, is_b, col) in enumerate(closing_lines):
        p = tf16.paragraphs[0] if i == 0 else tf16.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(6)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT_MAIN
        r.font.size = Pt(fsz)
        r.font.bold = is_b
        r.font.color.rgb = col

    add_notes(s16, "感谢各位专家老师的聆听与指导！欢迎提问与交流。")

    # Save to all target output paths
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(p))
        print(f"Saved presentation ({len(prs.slides)} slides) -> {p}")


def main():
    ap = argparse.ArgumentParser(description="Build Single-Scan Three-Axis CT 16-slide presentation PPTX")
    ap.add_argument(
        "--out",
        default=str(UNIFIED_DIR / "单次平扫胸部CT一扫三轴研究汇报_2026.pptx"),
        help="Primary output PPTX path",
    )
    args = ap.parse_args()
    out_list = [
        Path(args.out),
        WS_DIR / "单次平扫胸部CT一扫三轴研究汇报_2026.pptx",
    ]
    if ART_DIR and ART_DIR.exists():
        out_list.append(ART_DIR / "单次平扫胸部CT一扫三轴研究汇报_2026.pptx")
    # Deduplicate while preserving order
    seen = set()
    dedup_out = []
    for p in out_list:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            dedup_out.append(p)
    build_deck(dedup_out)


if __name__ == "__main__":
    main()
