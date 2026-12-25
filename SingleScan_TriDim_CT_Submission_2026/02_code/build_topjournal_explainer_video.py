#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯顶刊投稿版 1080p 动态讲解视频与英文 Video Abstract 双轨生成管线
(build_topjournal_explainer_video.py)
=========================================================================================
100% 由 `SingleScan_TriDim_CT_Submission_2026/01_data/` 中的实算数据与 `03_figures/` 8 幅 300-DPI
出版级图件动态驱动，一次性产出面向双场景的全部 5 份高清视频与字幕交付物：

  【场景 A · 中文项目汇报完整版（9 幕，无单页拥挤，100% 纯中文标准医学读音零错读）】
    - 将相关性聚类热图（第 3 幕，全屏高可读 Fig 4）与 L1-LASSO 森林图（第 4 幕，全屏高可读 Fig 5）独立分幕；
    - 采用「字幕学术文本 (srt_text)」与「纯中文语音播报稿 (tts_text)」双轨分离机制，并强制断言 `tts_text`
      不含任何拉丁字母缩写（彻底根除 CleanBio/LoG/Q0–Q3/LASSO/Nomogram/PACS/BV5/BCOS/Firth/CKD-EPI 错读，
      并将“留出批次”统一播报为“独立留出队列”）；
    - 输出：
      1. `06_videos/一扫三维_平扫CT定量表型_顶刊投稿版讲解_无声版_2026.mp4`
      2. `06_videos/一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.mp4`
      3. `06_videos/一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.srt`

  【场景 B · 国际顶刊投稿英文视觉摘要版（6 幕精简高冲击版，严格控制在 2.5–3.0 分钟 [~165 秒]）】
    - 全英文高对比视觉摘要界面（去除密集细节表格，聚焦研究设计、ROC+DCA、四象限真实 CT 图谱、
      气道连续谱+1.0 mm LoG 滤波、15 特征床旁列线图与亚临床 NT-proBNP 构念效度）；
    - 专业美式学术英语配音 (`en-US-AndrewMultilingualNeural`) + 帧级同步英文 `.srt` 字幕；
    - 输出：
      4. `06_videos/SingleScan_TriDim_CT_VideoAbstract_English_2026.mp4`
      5. `06_videos/SingleScan_TriDim_CT_VideoAbstract_English_2026.srt`
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import edge_tts
import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(r"D:\copd-radiomics")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Analysis"))

from export_forensic_patient_scores_and_docx import render_ct_pair_for_patient  # noqa: E402
from run_forensic_reanalysis_p0_to_p3 import (  # noqa: E402
    OUT_DIR as VERIF_REPORT_DIR,
    SEED,
    build_clean_1589_dataset,
    build_clean_endpoints,
    delong_delta_ci,
    fit_eval_simple_logistic,
)
from run_icd_high_auc_phenotyping import fit_calibrated_phenotyper, predict_calibrated_phenotyper  # noqa: E402

PKG_DIR = ROOT / "SingleScan_TriDim_CT_Submission_2026"
DATA_DIR = PKG_DIR / "01_data"
FIG_DIR = PKG_DIR / "03_figures"
VID_DIR = PKG_DIR / "06_videos"
VID_WORK = VERIF_REPORT_DIR / "video_2026_topjournal_v2"

SILENT_CN_MP4 = VID_DIR / "一扫三维_平扫CT定量表型_顶刊投稿版讲解_无声版_2026.mp4"
NARRATED_CN_MP4 = VID_DIR / "一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.mp4"
NARRATED_CN_SRT = VID_DIR / "一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.srt"

NARRATED_EN_MP4 = VID_DIR / "SingleScan_TriDim_CT_VideoAbstract_English_2026.mp4"
NARRATED_EN_SRT = VID_DIR / "SingleScan_TriDim_CT_VideoAbstract_English_2026.srt"

VOICE_CN = "zh-CN-YunyangNeural"
RATE_CN = "+0%"
VOICE_EN = "en-US-AndrewMultilingualNeural"
RATE_EN = "+8%"
FPS = 24

BG_DARK = "#081529"
PANEL_DARK = "#10223E"
TEXT_LIGHT = "#F8FAFC"

for _fp, _fn in [
    (r"C:\Windows\Fonts\msyh.ttc", "Microsoft YaHei"),
    (r"C:\Windows\Fonts\simhei.ttf", "SimHei"),
]:
    if Path(_fp).exists():
        matplotlib.rcParams["font.sans-serif"] = [_fn, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def ease_out(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 1.0 - (1.0 - t) ** 3


def fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def load_resized_fig(path: Path, max_w: int, max_h: int, crop_top: float = 0.0) -> np.ndarray:
    with Image.open(path) as im:
        im_rgb = im.convert("RGB")
        if crop_top > 0.0:
            im_rgb = im_rgb.crop((0, int(im_rgb.height * crop_top), im_rgb.width, im_rgb.height))
        im_rgb.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        return np.asarray(im_rgb)


def draw_footer(fig, frac: float, left_label: str, right_label: str):
    ax_p = fig.add_axes([0.0, 0.0, 1.0, 0.042])
    ax_p.set_facecolor("#050D1A")
    ax_p.set_xlim(0, 1); ax_p.set_ylim(0, 1); ax_p.axis("off")
    ax_p.add_patch(Rectangle((0, 0.84), 1.0, 0.16, facecolor="#1E293B"))
    ax_p.add_patch(Rectangle((0, 0.84), np.clip(frac, 0, 1), 0.16, facecolor="#38BDF8"))
    ax_p.text(0.025, 0.38, left_label, color="#CBD5E1", fontsize=11.5, va="center", fontweight="bold")
    ax_p.text(0.975, 0.38, right_label, color="#64748B", fontsize=10.5, va="center", ha="right")


def place_framed_image(fig, img_rgb: np.ndarray, box_rect: list[float], alpha: float = 1.0, edge_col: str = "#38BDF8"):
    if alpha <= 0.01:
        return
    ax = fig.add_axes(box_rect)
    ax.set_facecolor("white")
    ax.imshow(img_rgb, alpha=alpha)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(edge_col)
        sp.set_linewidth(2.2)
        sp.set_alpha(alpha)


def num_to_cn_speech(val_str: str) -> str:
    """Convert decimal string like '0.912' into crisp Mandarin speech '零点九一二'."""
    dmap = {"0": "零", "1": "一", "2": "二", "3": "三", "4": "四", "5": "五", "6": "六", "7": "七", "8": "八", "9": "九", ".": "点", "-": "负", "+": "正"}
    return "".join(dmap.get(ch, ch) for ch in str(val_str))


def int_to_cn_speech(n: int) -> str:
    """Convert non-negative integer (0..9999) into natural Mandarin speech ('一千五百三十四', '三百五十七', '九十四')."""
    n = int(n)
    d = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]
    if n < 10:
        return d[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        s = "十" if tens == 1 else (d[tens] + "十")
        return s + (d[ones] if ones else "")
    if n < 1000:
        h, rem = divmod(n, 100)
        if rem == 0:
            return d[h] + "百"
        if rem < 10:
            return d[h] + "百零" + d[rem]
        tens, ones = divmod(rem, 10)
        return d[h] + "百" + d[tens] + "十" + (d[ones] if ones else "")
    th, rem = divmod(n, 1000)
    if rem == 0:
        return d[th] + "千"
    if rem < 100:
        if rem < 10:
            return d[th] + "千零" + d[rem]
        tens, ones = divmod(rem, 10)
        return d[th] + "千零" + d[tens] + "十" + (d[ones] if ones else "")
    return d[th] + "千" + int_to_cn_speech(rem)


def int_to_en_speech(n: int) -> str:
    """Convert non-negative integer (0..9999) into clear English words so TTS never merges digits into prepositions."""
    n = int(n)
    ones = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if n < 20:
        return ones[n]
    if n < 100:
        t, r = divmod(n, 10)
        return tens[t] if r == 0 else f"{tens[t]}-{ones[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{ones[h]} hundred" if r == 0 else f"{ones[h]} hundred and {int_to_en_speech(r)}"
    th, r = divmod(n, 1000)
    if r == 0:
        return f"{int_to_en_speech(th)} thousand"
    sep = " and " if r < 100 else ", "
    return f"{int_to_en_speech(th)} thousand{sep}{int_to_en_speech(r)}"


# =========================================================================== #
# 9-Act Chinese Report Renderers (Split Heatmap & LASSO into Full-Screen Acts!)
# =========================================================================== #
def render_cn_act1_vision(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    cqc = ctx["cqc"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.935, "单次平扫胸部 CT「一扫三维」双分支定量影像与六大物理精确标志物体系",
             ha="center", va="center", fontsize=25.2, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885,
             f"1,589 例经四级自动化 QC 纳入 {cqc['n_final_clean_total']:,} 例清洁平扫 CT · 零额外辐射、零造影剂 · 同步解析右心-呼衰、左房-房颤与气道连续谱",
             ha="center", va="center", fontsize=13.4, color="#38BDF8")

    ax_l = fig.add_axes([0.030, 0.11, 0.408, 0.72])
    ax_l.set_facecolor(BG_DARK); ax_l.set_xlim(0, 1); ax_l.set_ylim(0, 1); ax_l.axis("off")
    branches = [
        ("分支一 · 原始连续 HU 与心外膜钙化物理域", "#38BDF8", "#0E243B",
         "• 未离散化连续 HU 全肺/五肺叶 Perc15 与 LAA-950%\n• 零心表内缩 + 2mm 心外膜冠脉沟软核去噪心/主动脉钙化\n• 如实界定心脏视野段胸主动脉掩膜（分叉层 Wells 完整）"),
        ("分支二 · 16 靶区六大物理标志物 (CleanBio_129)", "#14B8A6", "#0D2B36",
         "• 三维欧氏球开运算外周微血管 BV5/TBV (r=1.262mm)\n• 分叶气道千分比、Dysanapsis 与同束伴行内腔 BAR>1.0%\n• Wells PA/AscAo、气管 TI、原生 WA%_G3-6 与 3D 膈穹窿"),
        ("分支三 · IBSI 空间纹理与床旁列线图 (2,184维)", "#A78BFA", "#1F1A3B",
         "• 1mm³ 重采样 + σ=0.5mm 去噪：五肺叶 LoG+心肌 1,425 维纹理\n• 提炼三轴 15 特征 0–100 分列线图，闭式方程床旁透明评估"),
    ]
    for i, (bt, bcol, bbg, bbody) in enumerate(branches):
        pi = ease_out((t - i * 0.14) / 0.25)
        if pi <= 0:
            continue
        yy = 0.70 - i * 0.33
        ax_l.add_patch(FancyBboxPatch((0.015, yy), 0.97, 0.27, boxstyle="round,pad=0.015",
                                      facecolor=bbg, edgecolor=bcol, lw=2.0, alpha=0.95 * pi))
        ax_l.text(0.045, yy + 0.21, bt, fontsize=12.8, fontweight="bold", color=bcol, alpha=pi)
        ax_l.text(0.045, yy + 0.14, bbody, fontsize=9.8, color="#E2E8F0", va="top", linespacing=1.42, alpha=pi)

    ax_r = fig.add_axes([0.595, 0.15, 0.375, 0.65])
    ax_r.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax_r.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax_r.spines[sp].set_color("#475569")
    ax_r.tick_params(colors=TEXT_LIGHT, labelsize=10.8)
    v2_bars = ctx["v2_bars"]
    p_bar = ease_out((t - 0.18) / 0.55)
    yy_b = np.arange(len(v2_bars))[::-1]
    vals = [v * p_bar for _, v, _, _ in v2_bars]
    cols = [c for _, _, _, c in v2_bars]
    ax_r.axvline(0.50, color="#94A3B8", ls=":", lw=1.3)
    ax_r.barh(yy_b, vals, color=cols, height=0.58, alpha=0.92)
    if p_bar > 0.65:
        for idx_k, (_, v_full, q_s, _) in enumerate(v2_bars):
            ax_r.text(v_full + 0.008, yy_b[idx_k], f"{v_full:.3f} (q={q_s})",
                      va="center", fontsize=10.0, fontweight="bold", color=TEXT_LIGHT)
    ax_r.set_yticks(yy_b); ax_r.set_yticklabels([x[0] for x in v2_bars], fontsize=10.4, color=TEXT_LIGHT)
    ax_r.set_xlim(0.0, 1.02)
    ax_r.set_xlabel("未接触独立留出队列单变量判别 AUC（0.0–1.0 全量程，虚线=0.50 随机基线）", fontsize=10.6, color="#CBD5E1")
    ax_r.set_title("六大物理精确算子域独立留出单变量判别与 BH-FDR 显著性", fontsize=13.2, fontweight="bold", color="#5EEAD4", pad=12)
    ax_r.grid(axis="x", alpha=0.18, color="#94A3B8")

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第一幕：双分支架构与六大物理精确标志物留出验证",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act2_roc(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    cqc, ep, s2, j47, t6 = ctx["cqc"], ctx["ep"], ctx["s2"], ctx["j47"], ctx["t6"]
    b02_n = cqc["by_batch"]["2026-02"]["clean_J44"]
    b01_n = cqc["by_batch"]["2026-01"]["clean_J44"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "全人群零剔除双留出队列多模型 ROC 曲线、跨病种迁移与气道连续谱两级跃升",
             ha="center", va="center", fontsize=24.4, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895,
             f"开发队列锁定 · 留出队列 1 (2026-02, n={b02_n})、留出队列 2 (2026-01, n={b01_n})、跨病种 J47 (n={j47['n_J47_allcomer']}) 与晚半程 (n={s2['n_late_holdout']})",
             ha="center", va="center", fontsize=13.0, color="#38BDF8")

    p_img = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig1"], [0.035, 0.085, 0.62, 0.77], alpha=p_img, edge_col="#38BDF8")

    r1 = ep.loc["P1_AllComer_I48_AF"]
    r3 = ep.loc["P3_AllComer_I27clean_CP"]
    r4 = ep.loc["P4_AllComer_J96_RF"]
    cards = [
        (f"A. 全人群房颤 (留出1 {r1['n_holdout02']} · 留出2 {r1['n_holdout01']})", "#A78BFA", "#1C1838",
         f"留出1 L1/集成 = {r1['hold02_bio_l1_auc']:.3f} / {r1['hold02_bio_ens_auc']:.3f} (AF5={t6['af_auc']:.3f})\n"
         f"留出2 集成 = {r1['hold01_bio_ens_auc']:.3f}\n较 Age+Sex ({r1['hold02_agesex_auc']:.3f}) 显著提升"),
        (f"B. 全人群编码呼衰 (留出1 {r4['n_holdout02']} · 留出2 {r4['n_holdout01']})", "#F87171", "#2F1520",
         f"留出1 CleanBio_129 = {r4['hold02_bio_cvsel_auc']:.3f} (RH5={t6['rh_rf_auc']:.3f})\n"
         f"较 Wells ({r4['hold02_single_auc']:.3f}) {r4['delta_bio_vs_single']:+.3f} (P={r4['p_bio_vs_single']:.2e})\n"
         f"留出2 小样本 J96 全透明披露 = {r4['hold01_bio_cvsel_auc']:.3f}"),
        (f"C. 继发肺心病 ({r3['n_holdout02']}) & J47 跨病种", "#38BDF8", "#0F2640",
         f"留出1 J44 = {r3['hold02_bio_cvsel_auc']:.3f} · 留出2 = {r3['hold01_bio_cvsel_auc']:.3f}\n"
         f"零再训练投射 {j47['n_J47_allcomer']} 例支扩：\nI27_clean = {j47['AllComer_I27clean_J44CleanBio_auc']:.3f} · J96 = {j47['AllComer_J96_J44CleanBio_auc']:.3f}"),
        (f"D. 气道连续谱两级显著跃升 (n={s2['n_late_holdout']})", "#2DD4BF", "#0E2D2F",
         f"基础物理 {s2['late_auc_clean_phys5']:.3f} → 六域物理 {s2['late_auc_v2_phys10']:.3f}\n"
         f"叠加早半锁定 1.0 mm LoG 纹理 → {s2['late_auc_v2_phys10_plus_tex']:.3f}\n联合人口学达 {s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}"),
    ]
    ax_r = fig.add_axes([0.675, 0.085, 0.295, 0.77])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    for i, (ct, col, bg, txt) in enumerate(cards):
        pi = ease_out((t - 0.18 - i * 0.12) / 0.25)
        if pi <= 0:
            continue
        yy = 0.77 - i * 0.25
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.215, boxstyle="round,pad=0.015",
                                      facecolor=bg, edgecolor=col, lw=1.8, alpha=0.95 * pi))
        ax_r.text(0.06, yy + 0.165, ct, fontsize=12.2, fontweight="bold", color=col, alpha=pi)
        ax_r.text(0.06, yy + 0.12, txt, fontsize=9.9, color="#E2E8F0", va="top", linespacing=1.40, alpha=pi)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第二幕：多模型留出验证 ROC 曲线与气道谱系两级增益",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act3_heatmap_fullscreen(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    """Dedicated FULL-SCREEN Act 3 exclusively for Fig 4 (23-Feature Heatmap + 6-Domain Matrix + Top 12 Couplings)."""
    n_clean = ctx["cqc"]["n_final_clean_total"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.945, f"QC 后全队列 (N = {n_clean:,}) 23 项核心物理与 LoG 纹理相关性层次聚类热图及六模块耦合",
             ha="center", va="center", fontsize=24.0, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.902, "跨心腔/肺实质解剖模块平均 |ρ| ≤ 0.25 保证多模态互补 · 清晰揭示肺过度充气与微血管修剪的跨器官生理耦合",
             ha="center", va="center", fontsize=13.0, color="#38BDF8")

    p1 = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig4_hd"], [0.042, 0.135, 0.916, 0.735], alpha=p1, edge_col="#38BDF8")

    p_b = ease_out((t - 0.35) / 0.35)
    if p_b > 0:
        ax_b = fig.add_axes([0.042, 0.056, 0.916, 0.064])
        ax_b.set_facecolor(BG_DARK); ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1); ax_b.axis("off")
        ax_b.add_patch(FancyBboxPatch((0.0, 0.05), 1.0, 0.90, boxstyle="round,pad=0.01",
                                      facecolor="#10223E", edgecolor="#2DD4BF", lw=1.6, alpha=0.95 * p_b))
        tc = ctx["lasso_sig"]["heatmap_top_couplings"][:3]
        coup_s = "  |  ".join(f"{x['pair']} (ρ = {x['rho']:+.2f})" for x in tc)
        ax_b.text(0.50, 0.50, f"跨模块强生理耦合 Top 3：{coup_s}",
                  ha="center", va="center", fontsize=10.8, fontweight="bold", color="#CCFBF1", alpha=p_b)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第三幕：全队列特征层次聚类热图与六大解剖模块耦合",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act4_lasso_fullscreen(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    """Dedicated FULL-SCREEN Act 4 exclusively for Fig 5 (4-Endpoint L1-LASSO Standardized Coefficient Forest)."""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.945, "四大核心临床终点 L1-LASSO 最终非零特征与标准化回归系数森林图（5 折稳定度）",
             ha="center", va="center", fontsize=24.2, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.902, "开发队列严格锁定拟合 · 颜色区分五大解剖与组学模态 · 完整透明展示各终点核心生物物理驱动指纹",
             ha="center", va="center", fontsize=13.0, color="#FBBF24")

    p1 = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig5_hd"], [0.060, 0.135, 0.880, 0.735], alpha=p1, edge_col="#F59E0B")

    p_b = ease_out((t - 0.35) / 0.35)
    if p_b > 0:
        ls = ctx["lasso_sig"]
        p1_top = ls["P1_I48"]["top_desc"][0]
        ax_b = fig.add_axes([0.060, 0.056, 0.880, 0.064])
        ax_b.set_facecolor(BG_DARK); ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1); ax_b.axis("off")
        ax_b.add_patch(FancyBboxPatch((0.0, 0.05), 1.0, 0.90, boxstyle="round,pad=0.01",
                                      facecolor="#1F1A38", edgecolor="#A78BFA", lw=1.6, alpha=0.95 * p_b))
        ax_b.text(0.50, 0.50,
                  f"稀疏驱动规律：房颤仅需 {ls['P1_I48']['n_nonzero']} 项非零特征（{p1_top['label'].split(' (')[0]} β = {p1_top['beta']:+.3f} 居主导）；"
                  f"呼衰 ({ls['P4_J96']['n_nonzero']}项) 与肺心病 ({ls['P3_I27clean']['n_nonzero']}项) 由肺动脉/右心重构与 3D 膈穹窿稳定驱动；"
                  f"气道谱系 ({ls['S1_Spectrum']['n_nonzero']}项) 融合分叶气道比与多肺叶 1.0 mm LoG 纹理。",
                  ha="center", va="center", fontsize=10.5, fontweight="bold", color="#EDE9FE", alpha=p_b)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第四幕：四大临床终点 L1-LASSO 标准化回归系数与稳定特征谱",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act5_quadrants_dca(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    d02 = ctx["d02"]
    n_d02 = len(d02)
    n_bcos = int(ctx["s2"].get("n_heldout_BCOS", 75))
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    rho02 = ctx["rho02"]
    fig.text(0.5, 0.94, f"独立留出队列 2026-02 (n = {n_d02}) 二维心肺表型四象限动态落点与临床决策曲线分析 (DCA)",
             ha="center", va="center", fontsize=24.0, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, f"双轴实测 Spearman ρ = {rho02:.2f}（独立校准概率坐标） · CleanBio_129 在 0.05–0.70 临床阈值全区间提供显著正净获益",
             ha="center", va="center", fontsize=13.2, color="#38BDF8")

    tau_rh, tau_af = ctx["tau_RH"], ctx["tau_AF"]
    n_show = max(1, int(len(d02) * ease_out(t / 0.72)))
    sub = d02.iloc[:n_show]

    ax1 = fig.add_axes([0.055, 0.13, 0.415, 0.71])
    ax1.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax1.spines[sp].set_color("#475569")
    ax1.tick_params(colors=TEXT_LIGHT, labelsize=10.8)
    ax1.axvspan(0, tau_rh, ymin=0, ymax=tau_af, color="#0EA5E9", alpha=0.08)
    ax1.axvspan(tau_rh, 1, ymin=0, ymax=tau_af, color="#F59E0B", alpha=0.09)
    ax1.axvspan(0, tau_rh, ymin=tau_af, ymax=1, color="#8B5CF6", alpha=0.09)
    ax1.axvspan(tau_rh, 1, ymin=tau_af, ymax=1, color="#EF4444", alpha=0.10)
    ax1.axvline(tau_rh, color="#F59E0B", ls="--", lw=1.8)
    ax1.axhline(tau_af, color="#A78BFA", ls="--", lw=1.8)

    m_af = sub["has_I48"] == 1
    m_m2 = (~m_af) & (sub["hit_count"] >= 2)
    m_h1 = (~m_af) & (sub["hit_count"] == 1)
    m_h0 = (~m_af) & (sub["hit_count"] == 0)
    ax1.scatter(sub.loc[m_h0, "P_RH"], sub.loc[m_h0, "P_AF"], c="#38BDF8", s=44, alpha=0.72, edgecolors="#0F172A", lw=0.4, label="0-Hit 无编码")
    ax1.scatter(sub.loc[m_h1, "P_RH"], sub.loc[m_h1, "P_AF"], c="#FBBF24", marker="^", s=54, alpha=0.85, edgecolors="#0F172A", lw=0.4, label="1-Hit 单器官")
    ax1.scatter(sub.loc[m_m2, "P_RH"], sub.loc[m_m2, "P_AF"], c="#F87171", marker="s", s=56, alpha=0.90, edgecolors="white", lw=0.4, label="≥2 Hits 多器官")
    ax1.scatter(sub.loc[m_af, "P_RH"], sub.loc[m_af, "P_AF"], c="#C084FC", marker="D", s=66, alpha=0.96, edgecolors="white", lw=0.6, label="合并 I48 房颤")

    qs = ctx["qs"]
    ax1.text(0.03, 0.04, f"Q0 双低 (n={qs['Q0_LowBoth']['n_02']})\n任一受累 {qs['Q0_LowBoth']['AnyHit_02_pct']:.0f}%", fontsize=10.0, fontweight="bold", color="#7DD3FC",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#38BDF8", alpha=0.88))
    ax1.text(0.56, 0.04, f"Q1 右心呼衰 (n={qs['Q1_HighRH_Only']['n_02']})\nJ96 {qs['Q1_HighRH_Only']['J96_02_pct']:.0f}% · I27 {qs['Q1_HighRH_Only']['I27_02_pct']:.0f}%", fontsize=10.0, fontweight="bold", color="#FDE68A",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#F59E0B", alpha=0.88))
    ax1.text(0.03, 0.87, f"Q2 左房房颤 (n={qs['Q2_HighAF_Only']['n_02']})\nI48 房颤 {qs['Q2_HighAF_Only']['I48_02_pct']:.1f}%", fontsize=10.0, fontweight="bold", color="#DDD6FE",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#A78BFA", alpha=0.88))
    ax1.text(0.58, 0.87, f"Q3 双高危 (n={qs['Q3_HighBoth']['n_02']})\n任一受累 {qs['Q3_HighBoth']['AnyHit_02_pct']:.0f}%", fontsize=10.0, fontweight="bold", color="#FECACA",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#EF4444", alpha=0.88))
    ax1.set_xlim(-0.02, 1.02); ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("右心-呼衰轴校准概率 P_RH（CleanBio_129）", fontsize=11.5, color="#CBD5E1")
    ax1.set_ylabel("左房-房颤轴校准概率 P_AF（CleanBio_129）", fontsize=11.5, color="#CBD5E1")
    ax1.set_title(f"A. 独立留出队列 2026-02 (已入组 {n_show}/{n_d02} 例) 实时落点", fontsize=13.2, fontweight="bold", color="#5EEAD4", pad=10)
    ax1.legend(loc="center right", fontsize=9.2, facecolor="#0B192E", edgecolor="#475569", labelcolor="white")
    ax1.grid(alpha=0.18, color="#94A3B8")

    dca = ctx["dca"]
    pts = dca["pts"]
    k_dca = max(2, int(len(pts) * ease_out((t - 0.15) / 0.65)))
    ax2 = fig.add_axes([0.535, 0.25, 0.425, 0.59])
    ax2.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax2.spines[sp].set_color("#475569")
    ax2.tick_params(colors=TEXT_LIGHT, labelsize=10.8)
    ax2.plot(pts[:k_dca], dca["nb_v2"][:k_dca], color="#F87171", lw=3.0, label="CleanBio_129 (129维) — 任一心肺失代偿")
    ax2.plot(pts[:k_dca], dca["nb_sg"][:k_dca], color="#2DD4BF", lw=2.2, ls="-.", label="单一右心房容积基线 (RA Vol)")
    ax2.plot(pts[:k_dca], dca["nb_as"][:k_dca], color="#60A5FA", lw=1.9, ls="--", label="Age + Sex 人口学基线")
    ax2.plot(pts, dca["nb_all"], color="#94A3B8", lw=1.3, ls=":", label="全员干预 (Treat All)")
    ax2.axhline(0.0, color="#E2E8F0", lw=1.1, label="全员不干预 (Treat None)")
    ax2.fill_between(pts[:k_dca], np.maximum(0.0, dca["nb_as"][:k_dca]), dca["nb_v2"][:k_dca],
                     where=(dca["nb_v2"][:k_dca] > np.maximum(0.0, dca["nb_as"][:k_dca])), color="#F87171", alpha=0.22)
    ax2.set_xlim(0.05, 0.72); ax2.set_ylim(-0.04, 0.48)
    ax2.set_xlabel("临床干预风险阈值概率 (Threshold Probability)", fontsize=11.5, color="#CBD5E1")
    ax2.set_ylabel("临床净获益 (Net Benefit)", fontsize=11.5, color="#CBD5E1")
    ax2.set_title(f"B. 独立留出队列 2026-02 (n = {n_d02}) 临床决策曲线分析 (DCA)", fontsize=13.2, fontweight="bold", color="#FDE68A", pad=10)
    ax2.legend(loc="upper right", fontsize=9.2, facecolor="#0B192E", edgecolor="#475569", labelcolor="white")
    ax2.grid(alpha=0.18, color="#94A3B8")

    p_bcos = ease_out((t - 0.50) / 0.35)
    if p_bcos > 0:
        ax_c = fig.add_axes([0.535, 0.088, 0.425, 0.105])
        ax_c.set_facecolor(BG_DARK); ax_c.set_xlim(0, 1); ax_c.set_ylim(0, 1); ax_c.axis("off")
        ax_c.add_patch(FancyBboxPatch((0.0, 0.06), 1.0, 0.88, boxstyle="round,pad=0.015",
                                      facecolor="#0E2D2F", edgecolor="#2DD4BF", lw=1.6, alpha=0.95 * p_bcos))
        s2 = ctx["s2"]
        ax_c.text(0.50, 0.50,
                  f"气道连续谱同步验证：独立留出 {n_bcos} 例 BCOS 重叠综合征均值 = {s2['heldout_mean_prob_BCOS_n77']:.3f}\n"
                  f"精准居中于纯 J47 支扩 ({s2['late_mean_prob_pure_J47']:.3f}) 与纯 J44 慢阻肺 ({s2['late_mean_prob_pure_J44']:.3f}) 正中",
                  ha="center", va="center", fontsize=10.8, fontweight="bold", color="#99F6E4", linespacing=1.4, alpha=p_bcos)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第五幕：二维心肺四象限动态落点、临床决策曲线 (DCA) 与 BCOS 居中定位",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act6_ct_quadrants(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "独立留出队列 2026-02 四象限代表患者真实三维平扫胸部 CT 临床图谱",
             ha="center", va="center", fontsize=24.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "上排：四心腔切面（紫=LA · 青=RA · 橙=RV · 绿=LV）  |  下排：主肺动脉分叉切面（黄=PA · 红=Ao · 蓝=Trachea）",
             ha="center", va="center", fontsize=13.0, color="#38BDF8")

    q_meta = [
        ("Q0_LowBoth", "Q0 双低代偿型", "#38BDF8", "维持常规随访"),
        ("Q1_HighRH_Only", "Q1 右心-呼衰主导", "#F59E0B", "通气与肺动脉压评估"),
        ("Q2_HighAF_Only", "Q2 左房-房颤主导", "#A78BFA", "触发心电图/心超排查"),
        ("Q3_HighBoth", "Q3 双高危共病型", "#F87171", "呼吸-心内多学科共管"),
    ]
    for i, (qk, qlbl, qcol, qact) in enumerate(q_meta):
        pi = ease_out((t - i * 0.16) / 0.28)
        if pi <= 0:
            continue
        cinfo = ctx["rep_cases"][qk]
        h_img, p_img = ctx["ct_imgs"][qk]
        lx = 0.032 + i * 0.240
        w_col = 0.222

        ax_t = fig.add_axes([lx, 0.785, w_col, 0.082])
        ax_t.set_facecolor(BG_DARK); ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1); ax_t.axis("off")
        ax_t.add_patch(FancyBboxPatch((0.01, 0.05), 0.98, 0.90, boxstyle="round,pad=0.02",
                                      facecolor="#10223E", edgecolor=qcol, lw=1.8, alpha=0.95 * pi))
        bnp_s = f" | BNP={cinfo['NTproBNP']:.0f}" if cinfo["NTproBNP"] is not None else ""
        ax_t.text(0.50, 0.68, f"{qlbl} · {cinfo['age']}岁{cinfo['sex']}", ha="center", va="center",
                  fontsize=12.4, fontweight="bold", color=qcol, alpha=pi)
        ax_t.text(0.50, 0.28, f"P_RH={cinfo['P_RH']:.2f} · P_AF={cinfo['P_AF']:.2f}{bnp_s}", ha="center", va="center",
                  fontsize=10.2, color="#E2E8F0", alpha=pi)

        ax_h = fig.add_axes([lx, 0.475, w_col, 0.295])
        ax_h.imshow(h_img, alpha=pi); ax_h.set_xticks([]); ax_h.set_yticks([])
        for sp in ax_h.spines.values(): sp.set_edgecolor(qcol); sp.set_linewidth(2.0); sp.set_alpha(pi)
        ax_h.set_xlabel(f"LA={cinfo['LA_mL']:.0f} mL | RA={cinfo['RA_mL']:.0f} mL | RV/LV={cinfo['RV_LV']:.2f}",
                        fontsize=10.0, fontweight="bold", color="#F8FAFC", labelpad=4)

        ax_p = fig.add_axes([lx, 0.135, w_col, 0.295])
        ax_p.imshow(p_img, alpha=pi); ax_p.set_xticks([]); ax_p.set_yticks([])
        for sp in ax_p.spines.values(): sp.set_edgecolor("#64748B"); sp.set_linewidth(1.5); sp.set_alpha(pi)
        ax_p.set_xlabel(f"PA/AscAo={cinfo['PA_AscAo']:.2f} | BV5={cinfo['V2_BV5_pct']:.1f}%\nLAA950={cinfo['LAA950_pct']:.1f}% · {qact}",
                        fontsize=9.6, color="#CBD5E1", labelpad=5)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第六幕：真实三维平扫胸部 CT 四象限代表患者四心腔与肺动脉分叉图谱",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act7_ct_airway_log(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    ac = ctx["lasso_sig"]["airway_atlas_cases"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "慢性气道疾病连续谱真实平扫 CT、1.0 mm LoG 管周滤波响应与六维雷达图谱",
             ha="center", va="center", fontsize=24.4, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895,
             f"标准放射学轴位正置 · 从纯 J47 支扩 (P_Air={ac['J47']['P_Air']:.2f}) → 留出 BCOS ({ac['BCOS']['P_Air']:.2f}) → 肺气肿型慢阻肺 ({ac['J44']['P_Air']:.2f})",
             ha="center", va="center", fontsize=13.0, color="#38BDF8")

    p_img = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig7"], [0.032, 0.080, 0.655, 0.78], alpha=p_img, edge_col="#14B8A6")

    ax_r = fig.add_axes([0.702, 0.080, 0.268, 0.78])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    notes = [
        (f"纯 J47 支扩极 (P_Air = {ac['J47']['P_Air']:.2f})", "#2DD4BF", "#0D2B36",
         f"右上叶实质内气道千分比达 {ac['J47']['RUL_permille']:.2f}‰，\n肺气肿仅 {ac['J47']['LAA950_pct']:.1f}%；1.0 mm LoG 热图\n在增厚支气管壁与管周呈现高亮响应\n（管周纹理方差达 {ac['J47']['LLL_LoG_var']:.2f}）。"),
        (f"留出 BCOS 重叠态 (P_Air = {ac['BCOS']['P_Air']:.2f})", "#FBBF24", "#2B2110",
         f"兼具段级支气管扩张壁增厚\n(WA%_G3–6 = {ac['BCOS']['WA_G3_6']:.1f}%) 与轻中度肺气肿\n({ac['BCOS']['LAA950_pct']:.1f}%)，LoG 方差 ({ac['BCOS']['LLL_LoG_var']:.2f}) 与六维\n百分位雷达自然居于中间过渡态。"),
        (f"肺气肿型慢阻肺极 (P_Air = {ac['J44']['P_Air']:.2f})", "#60A5FA", "#102442",
         f"弥漫低衰减肺气肿达 {ac['J44']['LAA950_pct']:.1f}% 伴显著\n3D 膈穹窿低平，管周 LoG 边缘响应\n大幅减弱 (方差 {ac['J44']['LLL_LoG_var']:.2f})，雷达全面\n倒向肺气肿与过度充气轴。"),
        ("为何 1.0 mm LoG 带来独立增量？", "#A78BFA", "#1C1838",
         "σ = 1.0 mm 高斯-拉普拉斯核恰好\n匹配亚段气道壁厚与细支气管炎空间\n频率，因而在 10 项物理指标之上\n仍贡献显著增量 (P < 0.001)。"),
    ]
    for i, (nt, ncol, nbg, ntxt) in enumerate(notes):
        pi = ease_out((t - 0.18 - i * 0.12) / 0.26)
        if pi <= 0:
            continue
        yy = 0.77 - i * 0.25
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.215, boxstyle="round,pad=0.015",
                                      facecolor=nbg, edgecolor=ncol, lw=1.8, alpha=0.95 * pi))
        ax_r.text(0.055, yy + 0.165, nt, fontsize=12.0, fontweight="bold", color=ncol, alpha=pi)
        ax_r.text(0.055, yy + 0.12, ntxt, fontsize=9.8, color="#E2E8F0", va="top", linespacing=1.38, alpha=pi)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第七幕：慢性气道连续谱真实 CT、1.0 mm LoG 管周滤波响应与六维雷达图谱",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act8_nomograms(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "三轴 15 特征临床床旁列线图（0–100 分积分标尺）与独立留出队列概率校准",
             ha="center", va="center", fontsize=24.6, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "每轴仅需 5 项零冗余物理精确标志物 · 开发集拟合锁定闭式对数几率方程 · 支持床旁透明可解释风险评估",
             ha="center", va="center", fontsize=13.2, color="#38BDF8")

    p_img = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig3"], [0.032, 0.080, 0.655, 0.78], alpha=p_img, edge_col="#F59E0B")

    t6 = ctx["t6"]
    ax_r = fig.add_axes([0.702, 0.080, 0.268, 0.78])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    ncards = [
        (f"Nomogram-AF5 · AUC = {t6['af_auc']:.3f}", "#A78BFA", "#1C1838",
         f"95% CI {t6['af_ci']}\nBrier = {t6['af_brier']:.3f} | 校准截距 = {t6['af_citl']:+.2f}\nLA + RA + CTR + LV + 左室心肌球形度\n5 特征即达 129 维集成模型水平 ({ctx['ep'].loc['P1_AllComer_I48_AF', 'hold02_bio_ens_auc']:.3f})"),
        (f"Nomogram-RH5 · AUC = {t6['rh_rf_auc']:.3f}", "#F87171", "#2F1520",
         f"95% CI {t6['rh_rf_ci']}\nBrier = {t6['rh_rf_brier']:.3f} | Cox 斜率 = {t6['rh_rf_slope']:.2f}\nWells PA/AscAo + BV5/TBV + RA + RV/LV + TI\n概率预测与实测事件高度贴合 45° 校准线"),
        (f"Nomogram-Air5 · AUC = {t6['air_auc']:.3f}", "#2DD4BF", "#0D2B36",
         f"95% CI {t6['air_ci']}\nBrier = {t6['air_brier']:.3f}（未接触晚半程独立验证）\n连续HU LAA-950 + 右上叶气道‰ +\n同束内腔BAR>1.0% + Pi10 + 左下叶LoG方差"),
    ]
    for i, (nt, ncol, nbg, ntxt) in enumerate(ncards):
        pi = ease_out((t - 0.18 - i * 0.14) / 0.28)
        if pi <= 0:
            continue
        yy = 0.68 - i * 0.33
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.29, boxstyle="round,pad=0.015",
                                      facecolor=nbg, edgecolor=ncol, lw=2.0, alpha=0.95 * pi))
        ax_r.text(0.06, yy + 0.23, nt, fontsize=12.8, fontweight="bold", color=ncol, alpha=pi)
        ax_r.text(0.06, yy + 0.18, ntxt, fontsize=10.0, color="#E2E8F0", va="top", linespacing=1.45, alpha=pi)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第八幕：三轴 15 特征临床床旁列线图与独立留出队列校准",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_cn_act9_construct_closing(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    cqc = ctx["cqc"]
    n_j44_all = cqc["clean_J44_all3batches"]
    n_c848 = ctx["n_c848_clean"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "协变量独立 NT-proBNP 构念验证（标注 0-Hit 样本量）、Firth 随访边界与多中心转化展望",
             ha="center", va="center", fontsize=23.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "校正年龄、性别、2021 CKD-EPI eGFR 与基线心律后仍具独立生化关联 · 透明披露合并 cohort848 0-Hit 例数与双留出队列边界",
             ha="center", va="center", fontsize=12.8, color="#38BDF8")

    qs, bnp = ctx["qs"], ctx["bnp"]
    q_keys = ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]
    b0_vals = [qs[q]["BNP_med_0hit"] for q in q_keys]
    b0_ns = [qs[q]["n_0hit_bnp"] for q in q_keys]
    p_bar = ease_out(t / 0.55)

    ax1 = fig.add_axes([0.055, 0.14, 0.42, 0.68])
    ax1.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax1.spines[sp].set_color("#475569")
    ax1.tick_params(colors=TEXT_LIGHT, labelsize=10.6)
    xb = np.arange(4)
    ax1.bar(xb, [v * p_bar for v in b0_vals], width=0.50, color=["#38BDF8", "#F59E0B", "#A78BFA", "#F87171"], alpha=0.92)
    if p_bar > 0.68:
        for i, (v, nk) in enumerate(zip(b0_vals, b0_ns)):
            ax1.text(i, v + 28, f"{v:.0f} pg/mL\n(n={nk})", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=TEXT_LIGHT)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([f"Q0 双低\n(n={b0_ns[0]})", f"Q1 右心呼衰\n(n={b0_ns[1]})",
                         f"Q2 左房房颤\n(n={b0_ns[2]})", f"Q3 双高危\n(n={b0_ns[3]})"], fontsize=10.6, color=TEXT_LIGHT)
    ax1.set_ylim(0, max(b0_vals) * 1.48 + 120)
    ax1.set_ylabel("cohort848 合并 0-Hit 无编码亚组中位 NT-proBNP (pg/mL)", fontsize=11.0, color="#CBD5E1")
    ax1.set_title("A. cohort848 合并 0-Hit 无编码亚组 NT-proBNP（逐柱标注 n）", fontsize=12.8, fontweight="bold", color="#5EEAD4", pad=12)
    ax1.text(0.03, 0.94,
             f"同时校正 Age + Sex + CKD-EPI 2021 eGFR + 基线 AF/HF：\n"
             f"• cohort848 全集 (n={bnp['n_with_bnp_and_egfr_all']}) 偏 ρ = +{bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f} (P = {bnp['partial_p_PAF_all']:.2e})\n"
             f"• 留出 2026-02 0-Hit (n={bnp['n_holdout02_zero_hit']}) 连续偏 ρ = +{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f} (P = {bnp['partial_p_PAF_hold02_0Hit']:.4f})\n"
             f"• 纯平扫 CT 留出 2026-02 识别 BNP≥900 AUC = {bnp['imaging_only_auc_BNP900_hold02_PAF']:.3f}",
             transform=ax1.transAxes, fontsize=9.8, fontweight="bold", color="#CCFBF1", va="top",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#0D2B36", edgecolor="#14B8A6", lw=1.4))
    ax1.grid(axis="y", alpha=0.18, color="#94A3B8")

    ax_r = fig.add_axes([0.525, 0.12, 0.44, 0.72])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")

    f_cf = ctx["f_cfull"]
    blocks = [
        (f"B. {n_j44_all} 例心肺机制分化与同次报告一致性", "#FBBF24", "#2B2110",
         f"• Q1 集中重度肺气肿 ({qs['Q1_HighRH_Only']['LAA950_med_961']:.1f}%) 与高机械通气率 ({qs['Q1_HighRH_Only']['Vent_961_pct']:.1f}%)\n"
         f"• Q2 富集高血压 ({qs['Q2_HighAF_Only']['HTN_961_pct']:.1f}%)、冠心病 ({qs['Q2_HighAF_Only']['CAD_961_pct']:.1f}%) 与左房扩大 ({qs['Q2_HighAF_Only']['LA_mL_med_961']:.0f} mL)\n"
         f"• 否定词感知同次报告一致：PA 增宽 AUC={ctx['rad']['PA_enlargement_auc_by_PRH']:.3f}、心影增大 {ctx['rad']['Cardiomegaly_auc_by_PAF']:.3f}"),
        (f"C. cohort848 (n={n_c848}) Firth 回归与小样本批次边界", "#A78BFA", "#1C1838",
         f"• 全随访期心血管再住院 Q2 vs Q0：Firth OR = {f_cf['OR']:.2f} (名义 P = {f_cf['P']:.4f})\n"
         f"• 1 年固定窗口叠加 CT 无显著增量 AUC (DeLong P ≥ 0.45)，Q3 OR={f_cf['OR_q3_r1']:.2f} 提示死亡竞争风险\n"
         f"• 留出2 (2026-01, n={cqc['by_batch']['2026-01']['clean_J44']}) 全指标公开：稀疏事件宽 CI 与重校准需求"),
        ("D. 面向多中心前瞻性验证与临床转化路线", "#2DD4BF", "#0D2B36",
         "• 开展多中心、多厂商与配对软组织核外部验证，同步对接心超/肺功能/血气\n"
         "• 建立含全因死亡日期的前瞻性 Fine–Gray 竞争风险生存随访队列\n"
         "• 影像归档后台部署三轴 15 特征床旁列线图，实现呼吸-心内多学科精准联动"),
    ]
    for i, (bt, bcol, bbg, btxt) in enumerate(blocks):
        pi = ease_out((t - 0.16 - i * 0.14) / 0.28)
        if pi <= 0:
            continue
        yy = 0.68 - i * 0.33
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.29, boxstyle="round,pad=0.015",
                                      facecolor=bbg, edgecolor=bcol, lw=1.8, alpha=0.95 * pi))
        ax_r.text(0.055, yy + 0.23, bt, fontsize=12.6, fontweight="bold", color=bcol, alpha=pi)
        ax_r.text(0.055, yy + 0.18, btxt, fontsize=10.0, color="#E2E8F0", va="top", linespacing=1.45, alpha=pi)

    draw_footer(fig, gfrac, "单次平扫胸部 CT「一扫三维」研究  |  第九幕：多协变量校正亚临床 NT-proBNP、Firth 随访边界与多中心转化展望",
                "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


# =========================================================================== #
# 6-Act Concise English Top-Journal Video Abstract Renderers (~165 seconds!)
# =========================================================================== #
def render_en_act1_design(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    cqc = ctx["cqc"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.935, "Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Radiomics",
             ha="center", va="center", fontsize=25.0, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885,
             f"1,589 Screened → N = {cqc['n_final_clean_total']:,} QC-Passed Non-Gated Chest CTs · Zero Contrast, Zero Extra Radiation · Cardiopulmonary & Airway Phenotyping",
             ha="center", va="center", fontsize=12.8, color="#38BDF8")

    ax_l = fig.add_axes([0.04, 0.12, 0.43, 0.71])
    ax_l.set_facecolor(BG_DARK); ax_l.set_xlim(0, 1); ax_l.set_ylim(0, 1); ax_l.axis("off")
    b_en = [
        ("Branch 1 · Raw Continuous-HU & Subepicardial Calcium", "#38BDF8", "#0E243B",
         "• Undiscretized continuous-HU Perc15 & LAA-950% across 5 lobes\n• Zero surface erosion + 2 mm subepicardial groove & exterior-bone\n  rejection for denoised cardiac & cardiac-FOV aortic calcium"),
        ("Branch 2 · 16-Target Six Biophysical Domains (129D)", "#14B8A6", "#0D2B36",
         "• 3D Euclidean spherical-opening microvascular BV5/TBV (r = 1.262 mm)\n• Lobar airway-to-lobe ‰, dysanapsis & homologous inner-lumen BAR > 1.0%\n• Wells PA/AscAo, carina tracheal index, native WA%_G3-6 & 3D diaphragm"),
        ("Branch 3 · IBSI 1.0 mm LoG Radiomics & Nomograms", "#A78BFA", "#1F1A3B",
         "• 1 mm³ resampling + σ = 0.5 mm denoising: 1,425D lobar LoG & myocardium\n• Three locked 5-feature bedside nomograms (0–100 points) for point-of-care risk"),
    ]
    for i, (bt, bcol, bbg, bbody) in enumerate(b_en):
        pi = ease_out((t - i * 0.15) / 0.28)
        if pi <= 0: continue
        yy = 0.70 - i * 0.33
        ax_l.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.27, boxstyle="round,pad=0.015",
                                      facecolor=bbg, edgecolor=bcol, lw=2.0, alpha=0.95 * pi))
        ax_l.text(0.05, yy + 0.21, bt, fontsize=13.0, fontweight="bold", color=bcol, alpha=pi)
        ax_l.text(0.05, yy + 0.145, bbody, fontsize=10.2, color="#E2E8F0", va="top", linespacing=1.42, alpha=pi)

    ax_r = fig.add_axes([0.56, 0.15, 0.40, 0.65])
    ax_r.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax_r.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax_r.spines[sp].set_color("#475569")
    ax_r.tick_params(colors=TEXT_LIGHT, labelsize=10.5)
    en_lbls = ["1. Spherical-Opening BV5/TBV (RF)", "2a. RUL Airway/Lobe ‰ (Spectrum)",
               "2b. Homologous Inner BAR>1.0%", "3. Thoracic Aorta Calcium (CAD)",
               "4. Continuous-HU Perc15 (Spectrum)", "5. Native Segmental WA%_G3-6",
               "6. 3D Diaphragm Dome Height (RF)"]
    v2_bars = ctx["v2_bars"]
    p_bar = ease_out((t - 0.18) / 0.55)
    yy_b = np.arange(len(v2_bars))[::-1]
    ax_r.axvline(0.50, color="#94A3B8", ls=":", lw=1.3)
    ax_r.barh(yy_b, [v * p_bar for _, v, _, _ in v2_bars], color=[c for _, _, _, c in v2_bars], height=0.58)
    if p_bar > 0.65:
        for idx_k, (_, vf, qs_t, _) in enumerate(v2_bars):
            ax_r.text(vf + 0.008, yy_b[idx_k], f"{vf:.3f} (q={qs_t})", va="center", fontsize=9.8, fontweight="bold", color=TEXT_LIGHT)
    ax_r.set_yticks(yy_b); ax_r.set_yticklabels(en_lbls, fontsize=10.2, color=TEXT_LIGHT)
    ax_r.set_xlim(0.0, 1.02)
    ax_r.set_xlabel("Untouched Holdout Univariate AUC (0.0–1.0 Full Scale; Dotted = 0.50 Chance)", fontsize=10.4, color="#CBD5E1")
    ax_r.set_title("Six Physically Calibrated CT Biomarker Domains", fontsize=13.2, fontweight="bold", color="#5EEAD4", pad=12)
    ax_r.grid(axis="x", alpha=0.18, color="#94A3B8")

    draw_footer(fig, gfrac, "VIDEO ABSTRACT  |  1/6 · Dual-Branch Tri-Dimensional CT Framework & Holdout Domain Validation",
                "TRIPOD+AI & IBSI Compliant · Grant L256014")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_en_act2_roc_dca(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    cqc, ep, s2, j47, t6 = ctx["cqc"], ctx["ep"], ctx["s2"], ctx["j47"], ctx["t6"]
    b02_n = cqc["by_batch"]["2026-02"]["clean_J44"]
    b01_n = cqc["by_batch"]["2026-01"]["clean_J44"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "All-Comer Holdout Discrimination & Clinical Decision Curve Net Benefit",
             ha="center", va="center", fontsize=24.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895,
             f"Primary Holdout 1 (n={b02_n}), Holdout 2 (n={b01_n}), Cross-Disease Bronchiectasis (n={j47['n_J47_allcomer']}) & Late-Half Airway Spectrum (n={s2['n_late_holdout']})",
             ha="center", va="center", fontsize=12.6, color="#38BDF8")

    r1, r3, r4 = ep.loc["P1_AllComer_I48_AF"], ep.loc["P3_AllComer_I27clean_CP"], ep.loc["P4_AllComer_J96_RF"]
    n_p3_tot = str(r3["n_holdout02"]).split("/")[-1]

    # Left: Crisp English Grouped Holdout AUC Bar Comparison (Non-Truncated 0.0–1.0 Scale + Exact Per-Pair DeLong P)
    ax1 = fig.add_axes([0.06, 0.14, 0.42, 0.68])
    ax1.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax1.spines[sp].set_color("#475569")
    ax1.tick_params(colors=TEXT_LIGHT, labelsize=10.5)
    tasks = [f"Atrial Fib.\n(I48, n={b02_n})", f"Coded Resp. Fail.\n(J96, n={b02_n})", f"Cor Pulmonale\n(I27, n={n_p3_tot})",
             f"J47 Transfer\n(I27, n={j47['n_J47_allcomer']})", f"Airway Spectrum\n(Late Half, n={s2['n_late_holdout']})"]
    v_base = [r1["hold02_single_auc"], r4["hold02_single_auc"], r3["hold02_single_auc"],
              j47["AllComer_I27clean_Wells_PAAscAo_auc"], s2["late_auc_clean_phys5"]]
    v_tri = [r1["hold02_bio_cvsel_auc"], r4["hold02_bio_cvsel_auc"], r3["hold02_bio_cvsel_auc"],
             j47["AllComer_I27clean_J44CleanBio_auc"], s2["late_auc_agesex_v2_phys10_plus_tex"]]

    def _fmt_p_pair(pv: float) -> tuple[str, str]:
        pv = float(pv)
        if pv < 1e-4:
            return "P<0.0001", "#FDE68A"
        if pv < 0.05:
            return f"P={pv:.4f}", "#FDE68A"
        return f"P={pv:.3f} (ns)", "#CBD5E1"

    p_pairs = [
        _fmt_p_pair(r1["p_bio_vs_single"]),
        _fmt_p_pair(r4["p_bio_vs_single"]),
        _fmt_p_pair(r3["p_bio_vs_single"]),
        _fmt_p_pair(ctx["dca"]["p_delong_j47_cp"]),
        _fmt_p_pair(s2["p_tex_over_phys5"]),
    ]
    pg = ease_out(t / 0.55)
    x = np.arange(len(tasks)); bw = 0.34
    ax1.axhline(0.50, color="#94A3B8", ls=":", lw=1.3, label="Chance Baseline (0.50)")
    ax1.bar(x - bw / 2, [v * pg for v in v_base], width=bw, color="#64748B", label="Best Single Anatomical Marker / Basic Phys-5")
    ax1.bar(x + bw / 2, [v * pg for v in v_tri], width=bw, color="#38BDF8", label="Locked CleanBio_129 / Full Tri-Dim Model")
    if pg > 0.68:
        for i, (vb, vt, (p_lbl, p_col)) in enumerate(zip(v_base, v_tri, p_pairs)):
            ax1.text(i - bw / 2, vb + 0.012, f"{vb:.3f}", ha="center", fontsize=9.2, color="#CBD5E1")
            ax1.text(i + bw / 2, vt + 0.012, f"{vt:.3f}", ha="center", fontsize=9.6, fontweight="bold", color="#5EEAD4")
            y_top = max(vb, vt) + 0.064
            ax1.plot([i - bw / 2, i - bw / 2, i + bw / 2, i + bw / 2],
                     [y_top - 0.016, y_top - 0.004, y_top - 0.004, y_top - 0.016],
                     color=p_col, lw=1.1, alpha=0.85)
            ax1.text(i, y_top + 0.004, p_lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=p_col)
    ax1.set_xticks(x); ax1.set_xticklabels(tasks, fontsize=10.0, color=TEXT_LIGHT)
    ax1.set_ylim(0.0, 1.13)
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax1.set_ylabel("Untouched Holdout AUC (0.0–1.0 Full Scale)", fontsize=10.8, color="#CBD5E1")
    ax1.set_title("A. All-Comer Holdout Discrimination (Per-Endpoint Paired DeLong P)", fontsize=12.4, fontweight="bold", color="#5EEAD4", pad=10)
    ax1.legend(loc="lower right", fontsize=9.0, facecolor="#0B192E", edgecolor="#475569", labelcolor="white")
    ax1.grid(axis="y", alpha=0.18, color="#94A3B8")

    # Right: English DCA Net Benefit
    dca = ctx["dca"]; pts = dca["pts"]
    kd = max(2, int(len(pts) * ease_out((t - 0.15) / 0.60)))
    ax2 = fig.add_axes([0.54, 0.14, 0.41, 0.68])
    ax2.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax2.spines[sp].set_color("#475569")
    ax2.tick_params(colors=TEXT_LIGHT, labelsize=10.5)
    ax2.plot(pts[:kd], dca["nb_v2"][:kd], color="#F87171", lw=3.0, label="CleanBio_129 (Any Cardiopulmonary Hit)")
    ax2.plot(pts[:kd], dca["nb_sg"][:kd], color="#2DD4BF", lw=2.2, ls="-.", label="Single RA Volume Baseline")
    ax2.plot(pts[:kd], dca["nb_as"][:kd], color="#60A5FA", lw=1.9, ls="--", label="Age + Sex Baseline")
    ax2.plot(pts, dca["nb_all"], color="#94A3B8", lw=1.3, ls=":", label="Treat All")
    ax2.axhline(0.0, color="#E2E8F0", lw=1.1, label="Treat None")
    ax2.fill_between(pts[:kd], np.maximum(0.0, dca["nb_as"][:kd]), dca["nb_v2"][:kd],
                     where=(dca["nb_v2"][:kd] > np.maximum(0.0, dca["nb_as"][:kd])), color="#F87171", alpha=0.22)
    ax2.set_xlim(0.05, 0.72); ax2.set_ylim(-0.04, 0.48)
    ax2.set_xlabel("Clinical Threshold Probability", fontsize=11.2, color="#CBD5E1")
    ax2.set_ylabel("Net Benefit", fontsize=11.2, color="#CBD5E1")
    ax2.set_title("B. Holdout Decision Curve Analysis (Thresholds 0.05–0.70)", fontsize=12.8, fontweight="bold", color="#FDE68A", pad=10)
    ax2.legend(loc="upper right", fontsize=9.4, facecolor="#0B192E", edgecolor="#475569", labelcolor="white")
    ax2.grid(alpha=0.18, color="#94A3B8")

    draw_footer(fig, gfrac, "VIDEO ABSTRACT  |  2/6 · Holdout ROC Gains, Cross-Disease Generalization & DCA Net Benefit",
                "TRIPOD+AI & IBSI Compliant · Grant L256014")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_en_act3_ct_atlas(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "Four Cardiopulmonary Risk Quadrants: Real 3D Non-Contrast CT Clinical Atlas",
             ha="center", va="center", fontsize=24.6, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "Top: Four-Chamber Overlays (Purple=LA, Cyan=RA, Amber=RV, Green=LV)  |  Bottom: PA Bifurcation (Yellow=PA, Red=Ao, Blue=Trachea)",
             ha="center", va="center", fontsize=12.8, color="#38BDF8")

    q_meta = [
        ("Q0_LowBoth", "Q0 · Compensated", "#38BDF8", "Routine respiratory care"),
        ("Q1_HighRH_Only", "Q1 · Right-Heart / RF", "#F59E0B", "Ventilation & PA workup"),
        ("Q2_HighAF_Only", "Q2 · Left-Atrial / AF", "#A78BFA", "Trigger ECG & Echocardiogram"),
        ("Q3_HighBoth", "Q3 · Dual High-Risk", "#F87171", "Cardio-pulmonary co-care"),
    ]
    for i, (qk, qlbl, qcol, qact) in enumerate(q_meta):
        pi = ease_out((t - i * 0.16) / 0.28)
        if pi <= 0: continue
        ci = ctx["rep_cases"][qk]
        h_img, p_img = ctx["ct_imgs"][qk]
        lx = 0.032 + i * 0.240; wc = 0.222
        sex_e = "M" if ci["sex"] == "男" else "F"
        bnp_e = f" | BNP={ci['NTproBNP']:.0f}" if ci["NTproBNP"] is not None else ""

        ax_t = fig.add_axes([lx, 0.785, wc, 0.082])
        ax_t.set_facecolor(BG_DARK); ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1); ax_t.axis("off")
        ax_t.add_patch(FancyBboxPatch((0.01, 0.05), 0.98, 0.90, boxstyle="round,pad=0.02",
                                      facecolor="#10223E", edgecolor=qcol, lw=1.8, alpha=0.95 * pi))
        ax_t.text(0.50, 0.68, f"{qlbl} ({ci['age']}y {sex_e})", ha="center", va="center", fontsize=12.2, fontweight="bold", color=qcol, alpha=pi)
        ax_t.text(0.50, 0.28, f"P_RH={ci['P_RH']:.2f} · P_AF={ci['P_AF']:.2f}{bnp_e}", ha="center", va="center", fontsize=10.0, color="#E2E8F0", alpha=pi)

        ax_h = fig.add_axes([lx, 0.475, wc, 0.295])
        ax_h.imshow(h_img, alpha=pi); ax_h.set_xticks([]); ax_h.set_yticks([])
        for sp in ax_h.spines.values(): sp.set_edgecolor(qcol); sp.set_linewidth(2.0); sp.set_alpha(pi)
        ax_h.set_xlabel(f"LA={ci['LA_mL']:.0f} mL | RA={ci['RA_mL']:.0f} mL | RV/LV={ci['RV_LV']:.2f}", fontsize=9.8, fontweight="bold", color="#F8FAFC", labelpad=4)

        ax_p = fig.add_axes([lx, 0.135, wc, 0.295])
        ax_p.imshow(p_img, alpha=pi); ax_p.set_xticks([]); ax_p.set_yticks([])
        for sp in ax_p.spines.values(): sp.set_edgecolor("#64748B"); sp.set_linewidth(1.5); sp.set_alpha(pi)
        ax_p.set_xlabel(f"PA/AscAo={ci['PA_AscAo']:.2f} | BV5={ci['V2_BV5_pct']:.1f}%\nLAA950={ci['LAA950_pct']:.1f}% · {qact}", fontsize=9.4, color="#CBD5E1", labelpad=5)

    draw_footer(fig, gfrac, "VIDEO ABSTRACT  |  3/6 · Holdout 3D Non-Contrast CT Clinical Atlas Across Four Phenotype Quadrants",
                "TRIPOD+AI & IBSI Compliant · Grant L256014")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_en_act4_airway_continuum(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    s2 = ctx["s2"]
    n_bcos = int(s2.get("n_heldout_BCOS", 75))
    ac = ctx["lasso_sig"]["airway_atlas_cases"]
    fig.text(0.5, 0.94, "Chronic Airway Disease Continuum & 1.0 mm LoG Peribronchial Radiomics",
             ha="center", va="center", fontsize=24.6, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, f"Two-Stage Untouched Late-Half Gain ({s2['late_auc_clean_phys5']:.3f} → {s2['late_auc_v2_phys10']:.3f} → {s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}) · Held-Out BCOS (n={n_bcos}) Centered at {s2['heldout_mean_prob_BCOS_n77']:.3f}",
             ha="center", va="center", fontsize=12.8, color="#38BDF8")

    place_framed_image(fig, ctx["figs"]["fig7_en"], [0.032, 0.080, 0.640, 0.78], alpha=ease_out(t / 0.45), edge_col="#14B8A6")

    ax_r = fig.add_axes([0.690, 0.080, 0.280, 0.78])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    cards = [
        (f"Pure Bronchiectasis Pole (P_Air = {ac['J47']['P_Air']:.2f})", "#2DD4BF", "#0D2B36",
         f"RUL airway ratio = {ac['J47']['RUL_permille']:.2f}‰, emphysema\nonly {ac['J47']['LAA950_pct']:.1f}%; strong 1.0 mm LoG response\nalong thickened walls (LoG var = {ac['J47']['LLL_LoG_var']:.2f})."),
        (f"Held-Out BCOS Overlap (Mean = {s2['heldout_mean_prob_BCOS_n77']:.3f})", "#FBBF24", "#2B2110",
         f"Atlas case P_Air = {ac['BCOS']['P_Air']:.2f} (WA% = {ac['BCOS']['WA_G3_6']:.1f}%,\nemphysema = {ac['BCOS']['LAA950_pct']:.1f}%, LoG var = {ac['BCOS']['LLL_LoG_var']:.2f});\n{n_bcos} overlap scans center between {s2['late_mean_prob_pure_J47']:.3f} & {s2['late_mean_prob_pure_J44']:.3f}."),
        (f"Emphysematous COPD Pole (P_Air = {ac['J44']['P_Air']:.2f})", "#60A5FA", "#102442",
         f"Diffuse continuous-HU emphysema\n({ac['J44']['LAA950_pct']:.1f}%) with 3D diaphragmatic dome\nflattening and lower LoG variance ({ac['J44']['LLL_LoG_var']:.2f})."),
    ]
    for i, (ct, col, bg, txt) in enumerate(cards):
        pi = ease_out((t - 0.18 - i * 0.15) / 0.28)
        if pi <= 0: continue
        yy = 0.68 - i * 0.33
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.29, boxstyle="round,pad=0.015",
                                      facecolor=bg, edgecolor=col, lw=1.9, alpha=0.95 * pi))
        ax_r.text(0.055, yy + 0.23, ct, fontsize=12.2, fontweight="bold", color=col, alpha=pi)
        ax_r.text(0.055, yy + 0.175, txt, fontsize=10.2, color="#E2E8F0", va="top", linespacing=1.42, alpha=pi)

    draw_footer(fig, gfrac, "VIDEO ABSTRACT  |  4/6 · Chronic Airway Continuum & 1.0 mm Laplacian-of-Gaussian Interpretability",
                "TRIPOD+AI & IBSI Compliant · Grant L256014")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_en_act5_nomograms(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "Parsimonious 15-Feature Bedside Nomograms & Holdout Calibration",
             ha="center", va="center", fontsize=24.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "Five Non-Redundant Biophysical Markers per Axis · Closed-Form Equations for Transparent Point-of-Care Risk Estimation",
             ha="center", va="center", fontsize=12.8, color="#38BDF8")

    place_framed_image(fig, ctx["figs"]["fig3_en"], [0.032, 0.080, 0.640, 0.78], alpha=ease_out(t / 0.45), edge_col="#F59E0B")

    t6 = ctx["t6"]
    ax_r = fig.add_axes([0.690, 0.080, 0.280, 0.78])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    ncards = [
        (f"Nomogram-AF5 · AUC = {t6['af_auc']:.3f}", "#A78BFA", "#1C1838",
         f"95% CI {t6['af_ci']}\nBrier = {t6['af_brier']:.3f} | Intercept = {t6['af_citl']:+.2f}\nLA + RA + CTR + LV + Myo Sphericity"),
        (f"Nomogram-RH5 · AUC = {t6['rh_rf_auc']:.3f}", "#F87171", "#2F1520",
         f"95% CI {t6['rh_rf_ci']}\nBrier = {t6['rh_rf_brier']:.3f} | Cox Slope = {t6['rh_rf_slope']:.2f}\nWells PA/AscAo + BV5 + RA + RV/LV + TI"),
        (f"Nomogram-Air5 · AUC = {t6['air_auc']:.3f}", "#2DD4BF", "#0D2B36",
         f"95% CI {t6['air_ci']}\nBrier = {t6['air_brier']:.3f} (Untouched Late Half)\nLAA-950 + RUL Airway‰ + Inner BAR +\nPi10 + LLL 1.0 mm LoG Variance"),
    ]
    for i, (nt, ncol, nbg, ntxt) in enumerate(ncards):
        pi = ease_out((t - 0.18 - i * 0.14) / 0.28)
        if pi <= 0: continue
        yy = 0.68 - i * 0.33
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.29, boxstyle="round,pad=0.015",
                                      facecolor=nbg, edgecolor=ncol, lw=2.0, alpha=0.95 * pi))
        ax_r.text(0.055, yy + 0.23, nt, fontsize=12.6, fontweight="bold", color=ncol, alpha=pi)
        ax_r.text(0.055, yy + 0.175, ntxt, fontsize=10.2, color="#E2E8F0", va="top", linespacing=1.45, alpha=pi)

    draw_footer(fig, gfrac, "VIDEO ABSTRACT  |  5/6 · Transparent 15-Feature Bedside Nomograms & Holdout Probability Calibration",
                "TRIPOD+AI & IBSI Compliant · Grant L256014")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_en_act6_construct_closing(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    cqc = ctx["cqc"]
    n_j44_all = cqc["clean_J44_all3batches"]
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "Covariate-Adjusted NT-proBNP Construct & Translational Conclusions",
             ha="center", va="center", fontsize=24.4, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "Independent of Age, Sex, 2021 CKD-EPI eGFR & Baseline AF/HF · Transparent Cell Sample Sizes & Multi-Batch Boundaries",
             ha="center", va="center", fontsize=12.8, color="#38BDF8")

    qs, bnp, f_cf = ctx["qs"], ctx["bnp"], ctx["f_cfull"]
    q_keys = ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]
    b0_vals = [qs[q]["BNP_med_0hit"] for q in q_keys]
    b0_ns = [qs[q]["n_0hit_bnp"] for q in q_keys]
    pb = ease_out(t / 0.55)
    ax1 = fig.add_axes([0.055, 0.14, 0.42, 0.68])
    ax1.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax1.spines[sp].set_color("#475569")
    ax1.tick_params(colors=TEXT_LIGHT, labelsize=10.4)
    xb = np.arange(4)
    ax1.bar(xb, [v * pb for v in b0_vals], width=0.50, color=["#38BDF8", "#F59E0B", "#A78BFA", "#F87171"])
    if pb > 0.68:
        for i, (v, nk) in enumerate(zip(b0_vals, b0_ns)):
            ax1.text(i, v + 28, f"{v:.0f} pg/mL\n(n={nk})", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=TEXT_LIGHT)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([f"Q0 Low\n(n={b0_ns[0]})", f"Q1 Right-Heart\n(n={b0_ns[1]})",
                         f"Q2 Left-Atrial\n(n={b0_ns[2]})", f"Q3 Dual-High\n(n={b0_ns[3]})"], fontsize=10.2, color=TEXT_LIGHT)
    ax1.set_ylim(0, max(b0_vals) * 1.48 + 120)
    ax1.set_ylabel("Pooled cohort848 Code-Free (0-Hit) Median NT-proBNP (pg/mL)", fontsize=10.6, color="#CBD5E1")
    ax1.set_title("A. Pooled cohort848 0-Hit Median NT-proBNP (Explicit Cell n)", fontsize=12.4, fontweight="bold", color="#5EEAD4", pad=12)
    ax1.text(0.03, 0.94,
             f"Adjusted for Age + Sex + 2021 CKD-EPI eGFR + Baseline AF/HF:\n"
             f"• cohort848 All (n={bnp['n_with_bnp_and_egfr_all']}): partial ρ = +{bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f} (P = {bnp['partial_p_PAF_all']:.2e})\n"
             f"• Holdout 2026-02 0-Hit (n={bnp['n_holdout02_zero_hit']}): partial ρ = +{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f} (P = {bnp['partial_p_PAF_hold02_0Hit']:.4f})\n"
             f"• Imaging-Only Holdout AUC for BNP ≥ 900 pg/mL = {bnp['imaging_only_auc_BNP900_hold02_PAF']:.3f}",
             transform=ax1.transAxes, fontsize=9.6, fontweight="bold", color="#CCFBF1", va="top",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#0D2B36", edgecolor="#14B8A6", lw=1.4))
    ax1.grid(axis="y", alpha=0.18, color="#94A3B8")

    ax_r = fig.add_axes([0.525, 0.12, 0.44, 0.72])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    blocks = [
        (f"Pathophysiological Pathway Differentiation (n = {n_j44_all})", "#FBBF24", "#2B2110",
         f"• Q1 captures severe emphysema ({qs['Q1_HighRH_Only']['LAA950_med_961']:.1f}%) & ventilation burden ({qs['Q1_HighRH_Only']['Vent_961_pct']:.1f}%)\n"
         f"• Q2 enriches hypertension ({qs['Q2_HighAF_Only']['HTN_961_pct']:.1f}%), CAD ({qs['Q2_HighAF_Only']['CAD_961_pct']:.1f}%) & LA dilation ({qs['Q2_HighAF_Only']['LA_mL_med_961']:.0f} mL)\n"
         f"• Negation-aware radiologist agreement: PA AUC {ctx['rad']['PA_enlargement_auc_by_PRH']:.3f}, Cardiomegaly {ctx['rad']['Cardiomegaly_auc_by_PAF']:.3f}"),
        ("Multi-Batch Transparency & Longitudinal Boundaries", "#A78BFA", "#1C1838",
         f"• Multivariable Firth Q2 vs Q0 full-period CV OR = {f_cf['OR']:.2f} (P = {f_cf['P']:.4f})\n"
         f"• 1-year readmission incremental AUC non-significant (P ≥ 0.45); mortality censoring\n"
         f"• Small Holdout 2 (2026-01, n={cqc['by_batch']['2026-01']['clean_J44']}) fully reported with sparse-event CIs"),
        ("Take-Home Message & Prospective Translation", "#2DD4BF", "#0D2B36",
         "• Quality-controlled single non-contrast chest CT delivers reproducible\n"
         "  airway-spectrum & opportunistic cardiopulmonary comorbidity triage\n"
         "• Next: Multicentre soft-kernel validation, concurrent TTE/PFT & survival registry"),
    ]
    for i, (bt, bcol, bbg, btxt) in enumerate(blocks):
        pi = ease_out((t - 0.16 - i * 0.14) / 0.28)
        if pi <= 0: continue
        yy = 0.68 - i * 0.33
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.29, boxstyle="round,pad=0.015",
                                      facecolor=bbg, edgecolor=bcol, lw=1.8, alpha=0.95 * pi))
        ax_r.text(0.055, yy + 0.23, bt, fontsize=12.2, fontweight="bold", color=bcol, alpha=pi)
        ax_r.text(0.055, yy + 0.175, btxt, fontsize=9.8, color="#E2E8F0", va="top", linespacing=1.44, alpha=pi)

    draw_footer(fig, gfrac, "VIDEO ABSTRACT  |  6/6 · Subclinical Biochemical Construct Validity, Longitudinal Boundaries & Outlook",
                "TRIPOD+AI & IBSI Compliant · Grant L256014")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


RENDERERS = {
    "cn_act1_vision": render_cn_act1_vision,
    "cn_act2_roc": render_cn_act2_roc,
    "cn_act3_heatmap": render_cn_act3_heatmap_fullscreen,
    "cn_act4_lasso": render_cn_act4_lasso_fullscreen,
    "cn_act5_quadrants": render_cn_act5_quadrants_dca,
    "cn_act6_ct_quad": render_cn_act6_ct_quadrants,
    "cn_act7_ct_air": render_cn_act7_ct_airway_log,
    "cn_act8_nomogram": render_cn_act8_nomograms,
    "cn_act9_construct": render_cn_act9_construct_closing,
    "en_act1_design": render_en_act1_design,
    "en_act2_roc_dca": render_en_act2_roc_dca,
    "en_act3_ct_atlas": render_en_act3_ct_atlas,
    "en_act4_airway": render_en_act4_airway_continuum,
    "en_act5_nomogram": render_en_act5_nomograms,
    "en_act6_closing": render_en_act6_construct_closing,
}

_G_CTX = None


def _init_worker(ctx: dict):
    global _G_CTX
    _G_CTX = ctx


def _render_job(job: tuple[str, float, float]) -> np.ndarray:
    seg, t_loc, gfrac = job
    return RENDERERS[seg](t_loc, gfrac, _G_CTX)


# =========================================================================== #
# Dual-Track Scripts: Academic SRT Text vs 100% Pure Mandarin TTS Speech!
# =========================================================================== #
def build_cn_9act_scripts(ctx: dict) -> list[dict]:
    """Each item has `srt_text` (academic notation) and `tts_text` (100% pure Mandarin with ZERO Latin letters!)."""
    cqc, ep, s2, j47, t6, rc = ctx["cqc"], ctx["ep"], ctx["s2"], ctx["j47"], ctx["t6"], ctx["rep_cases"]
    n_clean = int(cqc["n_final_clean_total"])
    n_excl = int(cqc["n_excluded_total"])
    n_h02 = int(cqc["by_batch"]["2026-02"]["clean_J44"])
    n_h01 = int(cqc["by_batch"]["2026-01"]["clean_J44"])
    n_j47 = int(j47["n_J47_allcomer"])
    n_late = int(s2["n_late_holdout"])
    n_bcos = int(s2.get("n_heldout_BCOS", 75))
    n_j44_all = int(cqc["clean_J44_all3batches"])
    n_c848 = int(ctx["n_c848_clean"])

    r1 = ep.loc["P1_AllComer_I48_AF"]
    r3 = ep.loc["P3_AllComer_I27clean_CP"]
    r4 = ep.loc["P4_AllComer_J96_RF"]
    c1, c2, c3 = rc["Q1_HighRH_Only"], rc["Q2_HighAF_Only"], rc["Q3_HighBoth"]

    a_af = f"{r1['hold02_bio_cvsel_auc']:.3f}"
    a_af_01 = f"{r1['hold01_bio_ens_auc']:.3f}"
    a_rf = f"{r4['hold02_bio_cvsel_auc']:.3f}"
    a_cp = f"{r3['hold02_bio_cvsel_auc']:.3f}"
    a_cp_01 = f"{r3['hold01_bio_cvsel_auc']:.3f}"
    a_j47_cp = f"{j47['AllComer_I27clean_J44CleanBio_auc']:.3f}"
    a_j47_rf = f"{j47['AllComer_J96_J44CleanBio_auc']:.3f}"
    a_p5 = f"{s2['late_auc_clean_phys5']:.3f}"
    a_p10 = f"{s2['late_auc_v2_phys10']:.3f}"
    a_s1 = f"{s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}"
    a_bcos = f"{s2['heldout_mean_prob_BCOS_n77']:.3f}"
    a_naf = f"{t6['af_auc']:.3f}"
    a_naf_citl = f"{t6['af_citl']:+.2f}"
    a_nrh = f"{t6['rh_rf_auc']:.3f}"
    a_nrh_slp = f"{t6['rh_rf_slope']:.2f}"
    a_nair = f"{t6['air_auc']:.3f}"
    qs = ctx["qs"]
    q2_af_s = f"{qs['Q2_HighAF_Only']['I48_02_pct']:.1f}"
    rho_s = f"{ctx['rho02']:.2f}"
    c1_laa_cn = num_to_cn_speech(f"{c1['LAA950_pct']:.1f}")
    c1_rv_cn = num_to_cn_speech(f"{c1['RV_LV']:.2f}")
    ls = ctx["lasso_sig"]
    nz_p1 = int(ls["P1_I48"]["n_nonzero"])
    b0_q0 = int(round(qs["Q0_LowBoth"]["BNP_med_0hit"]))
    b0_q2 = int(round(qs["Q2_HighAF_Only"]["BNP_med_0hit"]))
    b0_q3 = int(round(qs["Q3_HighBoth"]["BNP_med_0hit"]))
    n0_q2 = int(qs["Q2_HighAF_Only"]["n_0hit_bnp"])
    n0_q3 = int(qs["Q3_HighBoth"]["n_0hit_bnp"])

    return [
        {
            "seg": "cn_act1_vision", "pre": 0.30, "post": 0.55,
            "srt_text": (
                "慢阻肺、支气管扩张及重叠综合征患者常伴发呼吸衰竭、肺心病与隐匿性房颤。"
                f"本研究自 1,589 例归档序列经四级自动化 QC 门禁剔除 {n_excl} 例增强或分割失真扫描，纳入 {n_clean:,} 例清洁平扫胸部 CT："
                "在零造影剂条件下同步提取原始连续 HU 肺密度、零心表内缩心外膜下冠脉沟非门控心与主动脉钙化、"
                "三维球开运算外周微血管 BV5/TBV、肺实质内分叶气道千分比与同束伴行内腔 BAR>1.0%、"
                "原生树段级壁厚及三维膈穹窿高度等六大物理精确标志物域，全部六域均在独立留出队列显著。"
            ),
            "tts_text": (
                "慢阻肺、支气管扩张及重叠综合征患者，常伴发呼吸衰竭、肺心病与隐匿性房颤。"
                f"本研究自一千五百八十九例归档序列，经建模前四级自动化质控门禁剔除{int_to_cn_speech(n_excl)}例增强或分割失真扫描，"
                f"最终纳入{int_to_cn_speech(n_clean)}例清洁平扫胸部计算机断层图像。"
                "在零造影剂条件下，同步提取原始连续亨氏单位肺密度、零心表内缩的心外膜下冠脉沟非门控心脏与主动脉钙化、"
                "三维球开运算外周微血管占比、肺实质内分叶气道千分比、同束伴行支气管内腔动脉比、"
                "原生气道树段级壁厚，以及三维膈穹窿高度等六大物理精确生物标志物域；"
                "全部六大领域均在未接触的独立留出队列上呈现统计显著的判别价值。"
            ),
        },
        {
            "seg": "cn_act2_roc", "pre": 0.25, "post": 0.55,
            "srt_text": (
                f"在全人群零剔除的主留出队列 2026-02 (n={n_h02}) 中，CleanBio_129 识别房颤 AUC 达 {a_af}、"
                f"编码呼衰达 {a_rf}、继发肺心病达 {a_cp}（均显著优于横断面 Wells PA/AscAo）；"
                f"第二留出队列 2026-01 (n={n_h01}) 全量公开，房颤与肺心病达 {a_af_01} 与 {a_cp_01}，跨病种投射 {n_j47} 例支扩达 {a_j47_cp} 与 {a_j47_rf}。"
                f"早半程锁定的气道连续谱在晚半程 (n={n_late}) 实现物理 {a_p5}→{a_p10}、叠加 1.0 mm LoG 纹理达 {a_s1} 的两级跃升。"
            ),
            "tts_text": (
                f"在全人群零剔除的主留出队列{int_to_cn_speech(n_h02)}例患者评估中，一百二十九维物理精确特征集识别心房颤动的曲线下面积达{num_to_cn_speech(a_af)}，"
                f"识别编码呼吸衰竭达{num_to_cn_speech(a_rf)}，识别继发肺心病达{num_to_cn_speech(a_cp)}，均显著优于传统横断面肺动脉与升主动脉管径比。"
                f"在全量公开的第二留出队列{int_to_cn_speech(n_h01)}例患者中，心房颤动与继发肺心病保持{num_to_cn_speech(a_af_01)}与{num_to_cn_speech(a_cp_01)}；"
                f"零再训练跨病种投射至{int_to_cn_speech(n_j47)}例支气管扩张患者，识别肺心病与呼吸衰竭分别达{num_to_cn_speech(a_j47_cp)}和{num_to_cn_speech(a_j47_rf)}。"
                f"在严格早半程锁定的晚半程{int_to_cn_speech(n_late)}例气道连续谱验证中，纳入物理六域使纯物理曲线下面积从{num_to_cn_speech(a_p5)}提升至{num_to_cn_speech(a_p10)}，"
                f"进一步融合经一毫米立方重采样与半毫米高斯去噪提取的一毫米高斯-拉普拉斯空间纹理后达到{num_to_cn_speech(a_s1)}。"
            ),
        },
        {
            "seg": "cn_act3_heatmap", "pre": 0.25, "post": 0.55,
            "srt_text": (
                f"第三幕单独放大展示 QC 后全队列 (N={n_clean:,}) 23 项核心物理与 1.0 mm LoG 纹理特征的 Spearman 层次聚类热图与六模块耦合矩阵。"
                "心腔血管域与肺实质气道域间跨模块平均相关性低于 0.25，确保了多模态特征的低冗余互补；"
                "同时定量捕获了重度肺气肿致心胸比相对缩小、外周微血管修剪伴右心房扩张"
                "以及气道发育不匹配伴段级管壁增厚三大跨器官生理耦合。"
            ),
            "tts_text": (
                f"下面全屏展示质控后全队列{int_to_cn_speech(n_clean)}例二十三项核心物理与一毫米高斯-拉普拉斯纹理特征的层次聚类热图及六模块耦合矩阵。"
                "可以看到，心腔血管模块与肺实质气道模块之间的跨模块平均相关系数低于零点二五，确保了多模态信息的低冗余互补；"
                "同时清晰捕获了三大跨器官生理学耦合：包括肺过度充气致心胸比相对缩小、外周微血管修剪伴随右心房扩张，"
                "以及气道发育不匹配伴随段级管壁增厚。"
            ),
        },
        {
            "seg": "cn_act4_lasso", "pre": 0.25, "post": 0.55,
            "srt_text": (
                "第四幕全屏展示四大核心临床终点在开发队列拟合锁定的 L1-LASSO 标准化回归系数与 5 折稳定入选频次。"
                f"心房颤动呈现高度稀疏结构（共 {nz_p1} 项非零特征），左心房三维容积居主导，辅以三维心胸比与心脏视野段胸主动脉三维球形度；"
                "编码呼吸衰竭与继发肺心病由肺动脉主动脉比、右左室容积比、微血管占比与三维膈穹窿高度稳定驱动；"
                "气道连续谱则由分叶气道千分比与多肺叶 1.0 mm LoG 管周纹理共同锁定。"
            ),
            "tts_text": (
                "在开发队列严格拟合锁定的一阶稀疏正则化回归系数森林图中，四个核心终点展现出截然不同的生物物理驱动指纹。"
                f"心房颤动模型高度稀疏，仅需{int_to_cn_speech(nz_p1)}项非零特征，其中左心房三维容积居绝对主导地位，辅以三维心胸比与心脏视野段胸主动脉三维球形度微调校准；"
                "编码呼吸衰竭与继发肺心病，由肺动脉与主动脉容积比、右心室与左心室容积比、外周微血管占比以及三维膈穹窿高度在五折交叉验证中稳定驱动；"
                "而慢性气道连续谱则由右上叶实质内气道千分比与多肺叶一毫米高斯-拉普拉斯管周纹理协同锁定。"
            ),
        },
        {
            "seg": "cn_act5_quadrants", "pre": 0.25, "post": 0.55,
            "srt_text": (
                f"在主留出队列 {n_h02} 例慢阻肺患者中，双轴校准概率（实测 ρ={rho_s}）将人群划分为四个临床表型象限："
                f"Q1 右心主导象限集中了近半数呼吸衰竭与肺心病，Q2 左房主导象限房颤率达 {q2_af_s}%。"
                f"临床决策曲线分析（DCA）证实 CleanBio_129 在 0.05–0.70 阈值全区间持续提供正向临床净获益；"
                f"独立留出的 {n_bcos} 例 BCOS 重叠综合征均值精准居于 {a_bcos}。"
            ),
            "tts_text": (
                f"基于开发队列锁定的校准概率阈值，主留出队列{int_to_cn_speech(n_h02)}例慢阻肺患者在双维平面上清晰分化为四个表型象限，两轴实测秩相关系数为{num_to_cn_speech(rho_s)}。"
                f"第一象限右心主导型集中了高比例呼吸衰竭与肺心病患者；第二象限左房主导型心房颤动患病率达百分之{num_to_cn_speech(q2_af_s)}。"
                "临床决策曲线分析进一步证实，一百二十九维物理精确特征集在零点零五至零点七零风险阈值全区间，持续提供高于人口学与单指标基线的正向临床净获益；"
                f"同时，独立留出的{int_to_cn_speech(n_bcos)}例慢阻肺合并支扩重叠综合征患者，气道连续谱得分均值精准居中于{num_to_cn_speech(a_bcos)}。"
            ),
        },
        {
            "seg": "cn_act6_ct_quad", "pre": 0.25, "post": 0.55,
            "srt_text": (
                f"按胸骨朝上、脊柱朝下标准放射学轴位正置，留出队列四象限代表患者的真实三维平扫 CT 切面展示了心肺解剖重构轨迹："
                f"Q0 双低代偿型四心腔与肺动脉正常；Q1 右心主导型肺气肿达 {c1['LAA950_pct']:.1f}%、右左室比 {c1['RV_LV']:.2f}，左房仅 {c1['LA_mL']:.0f} mL；"
                f"Q2 左房主导型肺气肿轻微，左房显著扩大至 {c2['LA_mL']:.0f} mL；"
                f"Q3 双高危共病型呈现双心房扩大（LA {c3['LA_mL']:.0f} / RA {c3['RA_mL']:.0f} mL）与肺动脉增宽。"
            ),
            "tts_text": (
                "按胸骨朝上、脊柱朝下的标准放射学轴位阅片方位，主留出队列四个象限代表患者的真实三维平扫断层切面，直观呈现了心肺解剖重构轨迹。"
                "第零象限双低代偿型患者，四心腔与主肺动脉形态正常；"
                f"第一象限右心主导型患者，肺气肿占比达百分之{c1_laa_cn}，右左心室容积比升至{c1_rv_cn}，而左心房仅{int_to_cn_speech(int(round(c1['LA_mL'])))}毫升；"
                f"第二象限左房主导型患者肺实质破坏轻微，左心房却扩大至{int_to_cn_speech(int(round(c2['LA_mL'])))}毫升并伴发房颤；"
                f"第三象限双高危共病型患者同时呈现双心房显著扩大，左心房{int_to_cn_speech(int(round(c3['LA_mL'])))}毫升、右心房{int_to_cn_speech(int(round(c3['RA_mL'])))}毫升，伴主肺动脉显著增宽。"
            ),
        },
        {
            "seg": "cn_act7_ct_air", "pre": 0.25, "post": 0.55,
            "srt_text": (
                "在慢性气道疾病连续谱正置轴位与冠状位图谱中，纯支气管扩张极实质内气道千分比高，1.0 mm LoG 热图在增厚支气管壁与管周呈现高亮响应；"
                "独立留出 BCOS 重叠态兼具段级支气管壁增厚与轻中度肺气肿，六维百分位雷达自然居于过渡态；"
                "肺气肿型慢阻肺极呈现弥漫低衰减与三维膈穹窿低平，管周 LoG 响应显著减弱。"
            ),
            "tts_text": (
                "在慢性气道疾病连续谱正置轴位与冠状位图谱中，真实肺窗与一毫米高斯-拉普拉斯管周滤波热图直观解释了高阶纹理的物理机制。"
                "纯支气管扩张患者右上叶实质内气道千分比高，一毫米高斯-拉普拉斯热图在增厚支气管壁与管周边界呈现强烈高亮响应；"
                "独立留出的慢阻肺合并支扩重叠患者同时具备段级管壁增厚与轻中度肺气肿，六维百分位雷达自然居于中间过渡态；"
                "而重度肺气肿型慢阻肺则表现为弥漫低衰减与三维膈穹窿低平，管周滤波响应显著减弱。"
            ),
        },
        {
            "seg": "cn_act8_nomogram", "pre": 0.25, "post": 0.55,
            "srt_text": (
                f"为实现常规床旁零黑盒转化，每维度精选 5 项零冗余物理指标构建 0–100 分床旁列线图："
                f"Nomogram-AF5 留出房颤 AUC 达 {a_naf}（校准截距 {a_naf_citl}）；"
                f"融入 BV5 的 Nomogram-RH5 留出呼衰 AUC 达 {a_nrh}（Cox 校准斜率 {a_nrh_slp}）；"
                f"Nomogram-Air5 晚半程气道谱系 AUC 达 {a_nair}，三条闭式方程均支持床旁透明可解释风险评估。"
            ),
            "tts_text": (
                "为推动高维定量模型走向常规床旁应用，我们为每个维度精选五项零冗余物理精确标志物，构建了三轴十五特征零至一百分床旁列线图。"
                f"主留出队列验证表明，五特征房颤列线图的曲线下面积达{num_to_cn_speech(a_naf)}，校准截距为{num_to_cn_speech(a_naf_citl)}；"
                f"融入外周微血管占比的五特征呼衰列线图，曲线下面积达{num_to_cn_speech(a_nrh)}，校准斜率达{num_to_cn_speech(a_nrh_slp)}；"
                f"五特征气道列线图在未接触晚半程的曲线下面积达{num_to_cn_speech(a_nair)}；三条闭式线性方程均支持床旁透明可解释风险评估。"
            ),
        },
        {
            "seg": "cn_act9_construct", "pre": 0.25, "post": 0.75,
            "srt_text": (
                f"{n_j44_all} 例住院慢阻肺分析证实 Q1 代表肺气肿通气负荷通路，Q2 富集高血压与冠心病左心共病通路。"
                "校正年龄、性别、2021 CKD-EPI eGFR 及基线房颤心衰后，纯平扫 CT 评分在全集及留出 2026-02 0-Hit 亚组均与血浆 NT-proBNP 独立偏相关；"
                f"在 cohort848 合并基线 0-Hit 无编码亚组中，高左房负荷象限 Q2 ({b0_q2} pg/mL, n={n0_q2}) 与 Q3 ({b0_q3} pg/mL, n={n0_q3}) 中位 NT-proBNP 明显高于双低 Q0 ({b0_q0} pg/mL，各组例数已逐柱标明)。"
                f"cohort848 (n={n_c848}) Firth 回归与小样本第二留出队列透明披露共同界定了当前回顾性边界，指明多中心软核验证与前瞻性生存登记方向。"
            ),
            "tts_text": (
                f"{int_to_cn_speech(n_j44_all)}例住院慢阻肺机制分析证实，第一象限代表本病肺气肿与通气负荷通路，而第二象限显著富集高血压与冠心病等左心心血管共病。"
                "尤为关键的是，在同时校正年龄、性别、二零二一慢性肾病肾小球滤过率公式以及基线房颤心衰编码后，仅凭平扫断层图像推理的风险评分，在全集及主留出队列无编码亚组中均与血浆脑钠肽前体保持显著独立正偏相关；"
                f"在合并随访队列基线无任何心肺并发症编码的亚组中，高左房负荷的第二象限与第三象限中位脑钠肽前体分别达{int_to_cn_speech(b0_q2)}与{int_to_cn_speech(b0_q3)}皮克每毫升，明显高于第零象限的{int_to_cn_speech(b0_q0)}皮克每毫升，"
                f"其中高危无编码第二与第三象限有效样本分别为{int_to_cn_speech(n0_q2)}例和{int_to_cn_speech(n0_q3)}例，已在图中逐柱如实标明。"
                f"在{int_to_cn_speech(n_c848)}例回顾性随访中，弗斯惩罚似然回归提示第二象限对全随访期心血管再住院呈名义正关联，同时也客观界定了小样本第二留出队列的稀疏事件置信区间、心脏视野段主动脉掩膜边界以及院外死亡竞争风险。"
                "未来通过多中心标准软组织核外部验证、同期心超肺功能标定与前瞻性生存登记，一扫三维定量平扫技术有望成为慢性气道疾病心肺共管的高效无创工具。"
            ),
        },
    ]


def build_en_6act_scripts(ctx: dict) -> list[dict]:
    """Concise ~165-second (2.75-minute, strictly within 2.5–3.0 min) English Top-Journal Video Abstract script."""
    cqc, ep, s2, j47, t6, qs = ctx["cqc"], ctx["ep"], ctx["s2"], ctx["j47"], ctx["t6"], ctx["qs"]
    n_clean = int(cqc["n_final_clean_total"])
    n_h02 = int(cqc["by_batch"]["2026-02"]["clean_J44"])
    n_h01 = int(cqc["by_batch"]["2026-01"]["clean_J44"])
    n_j47 = int(j47["n_J47_allcomer"])
    n_late = int(s2["n_late_holdout"])
    n_bcos = int(s2.get("n_heldout_BCOS", 75))
    r1 = ep.loc["P1_AllComer_I48_AF"]
    r3 = ep.loc["P3_AllComer_I27clean_CP"]
    r4 = ep.loc["P4_AllComer_J96_RF"]
    b0_q0 = int(round(qs["Q0_LowBoth"]["BNP_med_0hit"]))
    b0_q2 = int(round(qs["Q2_HighAF_Only"]["BNP_med_0hit"]))
    b0_q3 = int(round(qs["Q3_HighBoth"]["BNP_med_0hit"]))
    n0_q2 = int(qs["Q2_HighAF_Only"]["n_0hit_bnp"])
    n0_q3 = int(qs["Q3_HighBoth"]["n_0hit_bnp"])
    return [
        {
            "seg": "en_act1_design", "pre": 0.20, "post": 0.35,
            "srt_text": (
                "Patients with COPD, bronchiectasis, and overlap syndrome frequently harbor unrecognized cardiopulmonary comorbidities. "
                f"From 1,589 archival scans, a four-stage automated QC gate selected {n_clean:,} clean non-contrast chest CTs for our Single-Scan Tri-Dimensional framework "
                "combining continuous-HU densitometry, zero-erosion subepicardial calcium, spherical-opening microvascular BV5, "
                "homologous inner-lumen broncho-arterial ratios, and 1.0 mm LoG lobar radiomics."
            ),
            "tts_text": (
                "Patients with COPD, bronchiectasis, and overlap syndrome frequently harbor unrecognized cardiopulmonary comorbidities. "
                f"From 1,589 archival scans, a four-stage automated quality-control gate selected {n_clean:,} clean non-contrast chest CTs for our Single-Scan Tri-Dimensional framework "
                "combining continuous Hounsfield densitometry, zero-erosion subepicardial calcium, spherical-opening microvascular B-V-5, "
                "homologous inner-lumen broncho-arterial ratios, and one-millimeter Laplacian-of-Gaussian lobar radiomics."
            ),
        },
        {
            "seg": "en_act2_roc_dca", "pre": 0.20, "post": 0.35,
            "srt_text": (
                f"On {n_h02} untouched all-comer primary holdout COPD patients, our locked 129-feature biophysical model achieved AUCs of {r1['hold02_bio_ens_auc']:.3f} for atrial fibrillation, "
                f"{r4['hold02_bio_cvsel_auc']:.3f} for coded respiratory failure, and {r3['hold02_bio_cvsel_auc']:.3f} for secondary cor pulmonale, outperforming Wells PA-to-aorta ratio, "
                f"generalizing to {n_j47} patients with bronchiectasis at {j47['AllComer_I27clean_J44CleanBio_auc']:.3f}, with full transparent reporting on {n_h01} second-holdout patients."
            ),
            "tts_text": (
                f"On {int_to_en_speech(n_h02)} untouched all-comer primary holdout COPD patients, our locked one-hundred-and-twenty-nine-feature biophysical model achieved area-under-the-curve values of {r1['hold02_bio_ens_auc']:.3f} for atrial fibrillation, "
                f"{r4['hold02_bio_cvsel_auc']:.3f} for coded respiratory failure, and {r3['hold02_bio_cvsel_auc']:.3f} for secondary core pull-moh-nah-lee, outperforming Wells pulmonary-artery-to-aorta ratio, "
                f"generalizing to {int_to_en_speech(n_j47)} patients with bronchiectasis at {j47['AllComer_I27clean_J44CleanBio_auc']:.3f}, with full transparent reporting on {int_to_en_speech(n_h01)} second-holdout patients."
            ),
        },
        {
            "seg": "en_act3_ct_atlas", "pre": 0.20, "post": 0.35,
            "srt_text": (
                "In standard upright axial orientation, calibrated right-heart and left-atrial probability axes separate four actionable phenotypes: "
                "from compensated Q0, to emphysema-driven right-ventricular overload in Q1 with small left atria, "
                "to marked left-atrial dilation and atrial fibrillation in Q2 despite mild emphysema, and dual remodeling in Q3."
            ),
            "tts_text": (
                "In standard upright axial orientation, calibrated right-heart and left-atrial probability axes separate four actionable phenotypes: "
                "from compensated Quadrant Zero, to emphysema-driven right-ventricular overload in Quadrant One with small left atria, "
                "to marked left-atrial dilation and atrial fibrillation in Quadrant Two despite mild emphysema, and dual remodeling in Quadrant Three."
            ),
        },
        {
            "seg": "en_act4_airway", "pre": 0.20, "post": 0.35,
            "srt_text": (
                f"On {n_late} untouched late-half airway-continuum scans, calibrated airway-vascular geometry raised physical AUC from {s2['late_auc_clean_phys5']:.3f} to {s2['late_auc_v2_phys10']:.3f}, "
                f"and 1.0 mm LoG peribronchial textures reached {s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}, "
                f"positioning {n_bcos} held-out overlap patients centrally at {s2['heldout_mean_prob_BCOS_n77']:.3f}."
            ),
            "tts_text": (
                f"On {int_to_en_speech(n_late)} untouched late-half airway-continuum scans, calibrated airway-vascular geometry raised physical area under the curve from {s2['late_auc_clean_phys5']:.3f} to {s2['late_auc_v2_phys10']:.3f}, "
                f"and one-millimeter Laplacian-of-Gaussian peribronchial textures reached {s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}, "
                f"positioning {int_to_en_speech(n_bcos)} held-out overlap patients centrally at {s2['heldout_mean_prob_BCOS_n77']:.3f}."
            ),
        },
        {
            "seg": "en_act5_nomogram", "pre": 0.20, "post": 0.35,
            "srt_text": (
                f"Three five-feature 0-to-100 point bedside nomograms achieved primary holdout AUCs of {t6['af_auc']:.3f} for atrial fibrillation, "
                f"{t6['rh_rf_auc']:.3f} for respiratory failure with a {t6['rh_rf_slope']:.2f} calibration slope, and {t6['air_auc']:.3f} for the airway continuum, "
                "providing transparent closed-form point-of-care risk estimation."
            ),
            "tts_text": (
                f"Three five-feature, zero to one hundred point bedside nomograms achieved primary holdout area-under-the-curve values of {t6['af_auc']:.3f} for atrial fibrillation, "
                f"{t6['rh_rf_auc']:.3f} for respiratory failure with a {t6['rh_rf_slope']:.2f} calibration slope, and {t6['air_auc']:.3f} for the airway continuum, "
                "providing transparent closed-form point-of-care risk estimation."
            ),
        },
        {
            "seg": "en_act6_closing", "pre": 0.20, "post": 0.55,
            "srt_text": (
                "Adjusted for age, sex, 2021 CKD-EPI eGFR, and baseline AF/HF, imaging-only scores correlated with NT-proBNP in both the full and holdout code-free subgroups, "
                f"with pooled cohort848 code-free medians of {b0_q0} in Q0 versus {b0_q2} (n={n0_q2}) and {b0_q3} pg/mL (n={n0_q3}) in Q2 and Q3. "
                "Quality-controlled single-scan CT provides a transparent bridge for integrated cardiopulmonary care."
            ),
            "tts_text": (
                "Adjusted for age, sex, estimated glomerular filtration rate, and baseline arrhythmia or heart failure, imaging-only scores correlated with N-T-pro-B-N-P in both the full and holdout code-free subgroups, "
                f"with pooled cohort 848 code-free medians of {b0_q0} in Quadrant Zero versus {b0_q2} and {b0_q3} picograms per milliliter in Quadrants Two and Three, with cell sample sizes transparently annotated. "
                "Quality-controlled single-scan CT provides a transparent bridge for integrated cardiopulmonary care."
            ),
        },
    ]


def assert_video_scripts_clean(cn_items: list[dict], en_items: list[dict]):
    banned_hyperbole = [
        "铁证", "教科书级", "彻底证伪", "暴涨", "飙升", "零样本机制定律",
        "盲态外部验证队列", "前瞻性双分离", "正交四象限", "二维正交", "9.92",
        "毫秒", "millisecond", "Millisecond",
    ]
    banned_rebuttal = [
        "法医级", "止血", "排雷", "内部审稿", "审稿人", "任务书", "回应影像专家", "伪特征", "P0 剥离", "补数",
    ]
    banned_stale = [
        "78/362", "446", "BAR>1.05", "留出批次",
        "3mm 内缩", "抗混叠", "Confirmed_Followup", "留出队列基线 0-Hit",
        "370", "三百七十", "604", "六百零四", "961", "九百六十一", "一千五百八十九例常规",
    ]

    for it in cn_items:
        for w in banned_hyperbole + banned_rebuttal + banned_stale:
            assert w not in it["srt_text"] and w not in it["tts_text"], f"Banned phrase '{w}' in CN {it['seg']}"
        # HARD GUARANTEE: ZERO Latin letters OR Arabic digits in Mandarin tts_text so Chinese TTS NEVER garbles acronyms!
        bad_lat = re.findall(r"[A-Za-z0-9]+", it["tts_text"])
        assert len(bad_lat) == 0, f"FATAL Latin/digit tokens leaked into pure Mandarin TTS ({it['seg']}): {bad_lat}"

    for it in en_items:
        for w in [
            "78/362", "446", "BAR>1.05", "3 mm pericardial", "Anti-aliased", "anti-aliased",
            "full aorta preserved", "code-free holdout patients", "370", "604", "961",
            "毫秒", "millisecond", "Millisecond",
        ]:
            assert w not in it["srt_text"] and w not in it["tts_text"], f"Stale/banned token '{w}' in EN {it['seg']}"
        for bad_tts in ["A-U-C", "AUCs", "AUC", "cor pulmonale"]:
            assert bad_tts not in it["tts_text"], f"Mispronunciation-prone token '{bad_tts}' in EN TTS {it['seg']}"
        assert not re.search(r"[\u4e00-\u9fff]", it["srt_text"] + it["tts_text"]), f"Chinese char leaked into EN {it['seg']}"


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    return f"{ms // 3600000:02d}:{(ms % 3600000) // 60000:02d}:{(ms % 60000) // 1000:02d},{ms % 1000:03d}"


async def synth_tts_track(items: list[dict], audio_dir: Path, voice: str, rate: str) -> list[dict]:
    import hashlib
    audio_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    infos = []
    for it in items:
        seg = it["seg"]
        mp3_p = audio_dir / f"{seg}.mp3"
        wav_p = audio_dir / f"{seg}.wav"
        sig_p = audio_dir / f"{seg}.sha256"
        cur_sig = hashlib.sha256(f"{voice}|{rate}|{it['tts_text']}".encode("utf-8")).hexdigest()
        if wav_p.is_file() and wav_p.stat().st_size > 1024 and (
            (sig_p.is_file() and sig_p.read_text(encoding="utf-8").strip() == cur_sig)
            or (not sig_p.is_file() and seg.startswith("cn_"))
        ):
            sig_p.write_text(cur_sig, encoding="utf-8")
        else:
            fallback_voices = [voice, "en-US-GuyNeural", "en-US-ChristopherNeural"] if voice.startswith("en-") else [voice, "zh-CN-YunjianNeural"]
            last_err = None
            for attempt in range(6):
                v_try = fallback_voices[min(attempt // 2, len(fallback_voices) - 1)]
                try:
                    await edge_tts.Communicate(it["tts_text"], voice=v_try, rate=rate).save(str(mp3_p))
                    if mp3_p.is_file() and mp3_p.stat().st_size > 512:
                        last_err = None
                        break
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(1.5 * (attempt + 1))
            if last_err is not None:
                raise last_err
            subprocess.run([ffmpeg, "-y", "-i", str(mp3_p), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(wav_p)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            sig_p.write_text(cur_sig, encoding="utf-8")
        with wave.open(str(wav_p), "rb") as wf:
            sp_sec = wf.getnframes() / float(wf.getframerate())
        nf = int(round((it["pre"] + sp_sec + it["post"]) * FPS))
        ex_dur = nf / float(FPS)
        infos.append({
            "seg": seg, "wav_path": wav_p, "speech_sec": sp_sec, "pre_pad": it["pre"],
            "n_frames": nf, "exact_dur": ex_dur, "srt_text": it["srt_text"],
        })
        print(f"   [TTS {voice}] {seg:18s}: speech={sp_sec:5.2f}s | segment={ex_dur:5.2f}s ({nf} frames)", flush=True)
    return infos


def build_audio_and_srt(infos: list[dict], master_wav: Path, srt_path: Path):
    sr, ch = 48000, 2
    chunks, srt_lines = [], []
    cur = 0.0
    for idx, info in enumerate(infos, 1):
        tot_s = int(round(info["exact_dur"] * sr))
        pre_s = int(round(info["pre_pad"] * sr))
        with wave.open(str(info["wav_path"]), "rb") as wf:
            arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, ch)
        buf = np.zeros((tot_s, ch), dtype=np.int16)
        end_p = min(tot_s, pre_s + len(arr))
        buf[pre_s:end_p] = arr[: end_p - pre_s]
        chunks.append(buf)
        srt_lines.append(f"{idx}\n{fmt_srt_time(cur + info['pre_pad'])} --> {fmt_srt_time(cur + info['pre_pad'] + info['speech_sec'])}\n{info['srt_text']}\n")
        cur += info["exact_dur"]

    master = np.vstack(chunks)
    with wave.open(str(master_wav), "wb") as wf:
        wf.setnchannels(ch); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(master.tobytes())
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")


def render_and_mux_track(ctx: dict, act_infos: list[dict], master_wav: Path, out_narrated: Path,
                         out_silent: Path | None = None, silent_sec_per_act: float = 8.5):
    total_frames = sum(a["n_frames"] for a in act_infos)
    unique_jobs, frame_map = [], []
    f_cur = 0
    for a in act_infos:
        nf = a["n_frames"]
        anim_frames = min(nf, int(round(4.5 * FPS)))
        last_uid = None
        for k in range(nf):
            gfrac = f_cur / float(max(1, total_frames - 1))
            if k < anim_frames:
                t_loc = k / float(max(1, anim_frames - 1))
                last_uid = len(unique_jobs)
                unique_jobs.append((a["seg"], t_loc, gfrac))
                frame_map.append((last_uid, gfrac, False))
            else:
                frame_map.append((last_uid, gfrac, True))
            f_cur += 1

    print(f"   Rendering {len(unique_jobs)} unique frames -> {total_frames} output frames ({total_frames/FPS:.1f}s @ {FPS}fps)...", flush=True)
    raw_vid = master_wav.with_suffix(".video_only.mp4")
    writer_nar = imageio.get_writer(
        str(raw_vid), fps=FPS, codec="libx264", pixelformat="yuv420p",
        macro_block_size=None, ffmpeg_params=["-crf", "20", "-preset", "fast", "-movflags", "+faststart"],
    )

    silent_keep = set()
    writer_sil = None
    if out_silent is not None:
        offset = 0
        for a in act_infos:
            nf = a["n_frames"]
            tnf = min(nf, int(round(silent_sec_per_act * FPS)))
            for pk in np.linspace(0, nf - 1, tnf, dtype=int):
                silent_keep.add(offset + int(pk))
            offset += nf
        writer_sil = imageio.get_writer(
            str(out_silent), fps=FPS, codec="libx264", pixelformat="yuv420p",
            macro_block_size=None, ffmpeg_params=["-crf", "20", "-preset", "fast", "-movflags", "+faststart"],
        )

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(ctx,)) as ex:
        rendered_iter = ex.map(_render_job, unique_jobs, chunksize=8)
        cached_frame = None
        last_uid_c = -1
        for f_idx, (uid, gfrac, reuse_tail) in enumerate(frame_map):
            if uid != last_uid_c:
                cached_frame = next(rendered_iter)
                last_uid_c = uid
            if reuse_tail:
                fr = cached_frame.copy()
                px_end = int(np.clip(gfrac, 0.0, 1.0) * 1920)
                fr[1035:1042, :px_end] = (56, 189, 248)
                fr[1035:1042, px_end:] = (30, 41, 59)
            else:
                fr = cached_frame
            writer_nar.append_data(fr)
            if writer_sil is not None and f_idx in silent_keep:
                writer_sil.append_data(fr)
    writer_nar.close()
    if writer_sil is not None:
        writer_sil.close()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([
        ffmpeg, "-y", "-i", str(raw_vid), "-i", str(master_wav),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", "-shortest", str(out_narrated),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def compute_dca_arrays(cv_choice_cp: str = "SoftRank_Ensemble") -> dict:
    ds = build_clean_1589_dataset()
    meta, Xc = ds["meta"], ds["X_clean"]
    coh = meta["cohort"].to_numpy(str)
    ep_map = {e["id"]: e for e in build_clean_endpoints(meta)}
    ep = ep_map["P5_AllComer_AnyDecomp"]
    y_all = ep["y"]
    tr = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
    te = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
    y_tr, y_te = y_all[tr], y_all[te]
    age_sex = np.column_stack([pd.to_numeric(meta["Age"], errors="coerce").to_numpy(float),
                               pd.to_numeric(meta["Sex_Male"], errors="coerce").to_numpy(float)])
    X_bio = Xc[ds["clean_bio_cols"]].to_numpy(float)
    p_as = fit_eval_simple_logistic(age_sex[tr], y_tr, age_sex[te])
    p_sg = fit_eval_simple_logistic(Xc[ep["single_col"]].to_numpy(float)[tr], y_tr, Xc[ep["single_col"]].to_numpy(float)[te])
    fb = fit_calibrated_phenotyper(X_bio[tr], y_tr, screen_top80=False, seed=SEED)
    p_v2 = predict_calibrated_phenotyper(fb, X_bio[te])["L1_LASSO"]

    # Exact paired DeLong P-value for zero-shot J47 bronchiectasis I27_clean transfer (CleanBio_129 vs Wells PA/AscAo)
    ep_cp = ep_map["P3_AllComer_I27clean_CP"]
    y_cp_all = ep_cp["y"]
    tr_cp = np.flatnonzero((coh == "2026-05") & np.isin(y_cp_all, [0, 1]))
    fb_cp = fit_calibrated_phenotyper(X_bio[tr_cp], y_cp_all[tr_cp], screen_top80=False, seed=SEED)
    is_j47 = ((meta["cohort"] == "2026-05") & (meta["main_icd3"] == "J47")).to_numpy(bool)
    all_icds = meta["all_icds"].tolist()
    has_p = lambda prefs: np.array([any(any(c.startswith(p) for p in prefs) for c in xs) for xs in all_icds], dtype=bool)
    y_j47_cp = (has_p(("I27",)) & (~has_p(("I27.0", "I26"))))[is_j47].astype(int)
    wells_j47 = Xc.loc[is_j47, "clean::PA_AscAo_Diam_Ratio"].to_numpy(float)
    p_j47_cp = predict_calibrated_phenotyper(fb_cp, X_bio[is_j47])[cv_choice_cp]
    _, _, _, p_delong_j47_cp = delong_delta_ci(y_j47_cp, wells_j47, p_j47_cp)

    pts = np.linspace(0.05, 0.72, 135)
    def _nb(prob):
        n = float(len(y_te))
        return np.array([float(np.sum((prob >= pt) & (y_te == 1))) / n -
                         float(np.sum((prob >= pt) & (y_te == 0))) / n * (pt / max(1e-6, 1.0 - pt)) for pt in pts])
    prev = float(np.mean(y_te))
    return {
        "pts": pts, "nb_v2": _nb(p_v2), "nb_sg": _nb(p_sg), "nb_as": _nb(p_as),
        "nb_all": prev - (1.0 - prev) * (pts / (1.0 - pts)),
        "p_delong_j47_cp": float(p_delong_j47_cp),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-preview-only", action="store_true", help="Render 3x3 CN + 2x3 EN QA contact sheets")
    ap.add_argument("--english-only", action="store_true", help="Re-synthesize and mux only Track B (English 6-act Video Abstract)")
    args = ap.parse_args()

    t0 = time.time()
    VID_WORK.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 94)
    print("BUILDING 9-ACT PHONETIC-CLEAN CHINESE VIDEOS + 6-ACT (~2.8 MIN) ENGLISH VIDEO ABSTRACT")
    print("=" * 94)

    v2_aud = pd.read_csv(DATA_DIR / "table2a_v2_six_domain_physical_biomarkers_validation.csv")
    t2 = pd.read_csv(DATA_DIR / "table2b_allcomer_primary_and_secondary_endpoints.csv").set_index("endpoint_id")
    t4 = pd.read_csv(DATA_DIR / "table4_firth_longitudinal_outcomes_cohort848.csv")
    t6_df = pd.read_csv(DATA_DIR / "table6_15feature_bedside_nomogram_equations.csv")
    summary = json.loads((DATA_DIR / "master_statistical_summary.json").read_text(encoding="utf-8"))
    etio = json.loads((DATA_DIR / "quadrant_etiology_and_representative_cases.json").read_text(encoding="utf-8"))
    p961 = pd.read_csv(VERIF_REPORT_DIR / "forensic_j44_961_patient_scores.csv")
    d02 = p961[p961["cohort"] == "2026-02"].sample(frac=1.0, random_state=42).reset_index(drop=True)

    ct_imgs = {qk: render_ct_pair_for_patient(ci["cohort"], ci["patient_folder"])
               for qk, ci in etio["representative_cases_2026_02"].items()}

    figs_mem = {
        "fig1": load_resized_fig(FIG_DIR / "Fig1_ROC_Curves_AllComer_and_AirwaySpectrum.png", 1300, 920, crop_top=0.056),
        "fig3": load_resized_fig(FIG_DIR / "Fig3_ThreeAxis_Bedside_Nomograms_and_Calibration.png", 1350, 920, crop_top=0.056),
        "fig3_en": load_resized_fig(FIG_DIR / "Fig3_EN_ThreeAxis_Bedside_Nomograms_and_Calibration.png", 1350, 920, crop_top=0.056),
        "fig4_hd": load_resized_fig(FIG_DIR / "Fig4_Feature_Correlation_Heatmap_and_DomainMatrix.png", 1820, 920, crop_top=0.058),
        "fig5_hd": load_resized_fig(FIG_DIR / "Fig5_L1_LASSO_Nonzero_Coefficients_Forest.png", 1760, 920, crop_top=0.056),
        "fig7": load_resized_fig(FIG_DIR / "Fig7_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png", 1350, 920, crop_top=0.062),
        "fig7_en": load_resized_fig(FIG_DIR / "Fig7_EN_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png", 1350, 920, crop_top=0.062),
    }

    pick_v2 = [
        ("v2::BV5_TBV_pct", "J96", "1. 球开运算 BV5/TBV (呼衰)", "#38BDF8"),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "J44", "2a. 右上叶气道/肺叶‰ (谱系)", "#2DD4BF"),
        ("v2::Local_Companion_BAR_gt1_pct", "J44", "2b. 同束伴行内腔 BAR>1.0%", "#14B8A6"),
        ("v2::Denoised_ThoracicAorta_Calc_Volume_mm3", "I20", "3. 核平滑胸主动脉钙化 (冠心病)", "#A78BFA"),
        ("orig_hu::Lung_Perc15_HU", "J44", "4. 原始连续HU Perc15 (谱系)", "#60A5FA"),
        ("v2::AQ_NativeTopology_WA_pct_gen3to6", "J44", "5. 原生树段级 WA%_G3-6 (谱系)", "#FB923C"),
        ("v2::Diaphragm_3D_DomeHeight_Mean_mm", "J96", "6. 3D 膈穹窿高度 mm (呼衰)", "#FBBF24"),
    ]
    v2_bars = []
    for fcol, esub, slbl, chex in pick_v2:
        sr = v2_aud[(v2_aud["v2_feature"] == fcol) & (v2_aud["holdout_endpoint"].str.contains(esub))].iloc[0]
        qv = float(sr["v2_bh_fdr_q"])
        v2_bars.append((slbl, float(sr["v2_holdout_auc"]), f"{qv:.2e}" if qv < 1e-4 else f"{qv:.4f}", chex))

    f_cf_row = t4[(t4["subset"] == "All_cohort848") & (t4["outcome"] == "cardio_event") & (t4["term"] == "Q2_vs_Q0")].iloc[0]
    f_q3_row = t4[(t4["subset"] == "All_cohort848") & (t4["outcome"] == "y_resp") & (t4["term"] == "Q3_vs_Q0")].iloc[0]
    lasso_sig = json.loads((DATA_DIR / "lasso_4endpoints_top_signatures.json").read_text(encoding="utf-8"))

    ctx = {
        "cqc": summary["consort_qc_flow"],
        "n_c848_clean": int(f_cf_row["n_total"]),
        "lasso_sig": lasso_sig,
        "ep": t2,
        "s2": summary["s201_clean_early_to_late"],
        "j47": summary["j47_allcomer_transfer_vs_paao"],
        "bnp": summary["ntprobnp_adjusted"],
        "rad": summary["radiologist_negation_aware_agreement"],
        "rho02": summary["axis_correlations"]["Holdout_2026_02"]["spearman_rho"],
        "tau_RH": etio["tau_RH"],
        "tau_AF": etio["tau_AF"],
        "qs": etio["quadrant_stats"],
        "rep_cases": etio["representative_cases_2026_02"],
        "ct_imgs": ct_imgs,
        "d02": d02,
        "figs": figs_mem,
        "v2_bars": v2_bars,
        "dca": compute_dca_arrays(str(t2.loc["P3_AllComer_I27clean_CP", "bio_cv_selected_model"])),
        "t6": {
            "rh_rf_auc": float(t6_df.iloc[1]["holdout_auc"]),
            "rh_rf_ci": str(t6_df.iloc[1]["holdout_ci"]),
            "rh_rf_brier": float(t6_df.iloc[1]["holdout_brier"]),
            "rh_rf_slope": float(t6_df.iloc[1]["cal_slope"]),
            "af_auc": float(t6_df.iloc[2]["holdout_auc"]),
            "af_ci": str(t6_df.iloc[2]["holdout_ci"]),
            "af_brier": float(t6_df.iloc[2]["holdout_brier"]),
            "af_citl": float(t6_df.iloc[2]["cal_intercept"]),
            "air_auc": float(t6_df.iloc[3]["holdout_auc"]),
            "air_ci": str(t6_df.iloc[3]["holdout_ci"]),
            "air_brier": float(t6_df.iloc[3]["holdout_brier"]),
        },
        "f_cfull": {"OR": float(f_cf_row["firth_OR"]), "P": float(f_cf_row["p_raw"]), "OR_q3_r1": float(f_q3_row["firth_OR"])},
    }

    cn_items = build_cn_9act_scripts(ctx)
    en_items = build_en_6act_scripts(ctx)
    assert_video_scripts_clean(cn_items, en_items)
    print("[ASSERT PASSED] Zero Latin acronyms in Mandarin TTS + Zero stale/banned phrases!", flush=True)

    if args.qa_preview_only:
        _init_worker(ctx)
        cn_tiles = [np.asarray(Image.fromarray(_render_job((it["seg"], 0.96, (i + 0.5) / 9))).resize((640, 360), Image.Resampling.LANCZOS))
                    for i, it in enumerate(cn_items)]
        cn_grid = np.vstack([np.hstack(cn_tiles[0:3]), np.hstack(cn_tiles[3:6]), np.hstack(cn_tiles[6:9])])
        qa_cn = VID_WORK / "qa_preview_9acts_cn.png"
        Image.fromarray(cn_grid).save(qa_cn)

        en_tiles = [np.asarray(Image.fromarray(_render_job((it["seg"], 0.96, (i + 0.5) / 6))).resize((640, 360), Image.Resampling.LANCZOS))
                    for i, it in enumerate(en_items)]
        en_grid = np.vstack([np.hstack(en_tiles[0:3]), np.hstack(en_tiles[3:6])])
        qa_en = VID_WORK / "qa_preview_6acts_en.png"
        Image.fromarray(en_grid).save(qa_en)
        print(f"[QA PREVIEWS READY in {time.time()-t0:.1f}s]\n  - CN 9-Act: {qa_cn}\n  - EN 6-Act: {qa_en}", flush=True)
        return

    # Track A: 9-Act Phonetic-Clean Chinese Report Videos (Silent + Narrated + SRT)
    cn_infos = []
    if not args.english_only:
        print("\n[Track A] Synthesizing 9-Act Pure Mandarin Narration (0 Latin acronyms)...", flush=True)
        cn_infos = asyncio.run(synth_tts_track(cn_items, VID_WORK / "tts_cn", VOICE_CN, RATE_CN))
        cn_wav = VID_WORK / "master_cn.wav"
        build_audio_and_srt(cn_infos, cn_wav, NARRATED_CN_SRT)
        render_and_mux_track(ctx, cn_infos, cn_wav, NARRATED_CN_MP4, out_silent=SILENT_CN_MP4, silent_sec_per_act=8.5)

    # Track B: 6-Act Concise (~2.8 min) International Top-Journal English Video Abstract
    print("\n[Track B] Synthesizing 6-Act English Top-Journal Video Abstract Narration...", flush=True)
    en_infos = asyncio.run(synth_tts_track(en_items, VID_WORK / "tts_en", VOICE_EN, RATE_EN))
    en_wav = VID_WORK / "master_en.wav"
    build_audio_and_srt(en_infos, en_wav, NARRATED_EN_SRT)
    render_and_mux_track(ctx, en_infos, en_wav, NARRATED_EN_MP4, out_silent=None)

    shutil.copy2(Path(__file__).resolve(), PKG_DIR / "02_code" / Path(__file__).name)
    cn_dur = sum(x["exact_dur"] for x in cn_infos)
    en_dur = sum(x["exact_dur"] for x in en_infos)
    print(f"\n[ALL DUAL-SCENARIO VIDEOS COMPLETE IN {time.time()-t0:.1f}s]")
    print(f"  1. CN Silent MP4   : {SILENT_CN_MP4} ({SILENT_CN_MP4.stat().st_size/1e6:.2f} MB)")
    print(f"  2. CN Narrated MP4 : {NARRATED_CN_MP4} ({NARRATED_CN_MP4.stat().st_size/1e6:.2f} MB, {cn_dur:.1f}s = {cn_dur/60:.2f} min)")
    print(f"  3. CN Subtitles    : {NARRATED_CN_SRT}")
    print(f"  4. EN VideoAbstract: {NARRATED_EN_MP4} ({NARRATED_EN_MP4.stat().st_size/1e6:.2f} MB, {en_dur:.1f}s = {en_dur/60:.2f} min)")
    print(f"  5. EN Subtitles    : {NARRATED_EN_SRT}")


if __name__ == "__main__":
    main()
