#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯顶刊投稿版 1080p 视觉摘要动态讲解视频一键生成管线
（同步输出：无声展播版 MP4 + 广播级中文配音解说版 MP4 + SRT 字幕）
(build_topjournal_explainer_video.py)
=========================================================================================
100% 由 `SingleScan_TriDim_CT_Submission_2026/01_data/` 中的实算数据与 `03_figures/` 8 幅 300-DPI
出版级影像组学图件驱动，采用国际顶刊 Visual Abstract / Keynote 叙事风格（8 幕全片约 2 分 40 秒）：
  - Act 1 (act1_vision)       : 「一扫三维」双分支物理精确架构 + 六大生物标志物域留出单变量验证阶梯
  - Act 2 (act2_roc)          : 多模型留出验证 ROC 曲线与 95% 置信带 + 跨病种 J47 迁移与气道两级跃升
  - Act 3 (act3_heatmap_lasso): 全队列 23 特征聚类热图、六模块耦合与四大终点 L1-LASSO 稳定系数森林
  - Act 4 (act4_quadrants_dca): 留出批次 370 例二维四象限实时动态散点 + 临床决策曲线分析 (DCA Net Benefit)
  - Act 5 (act5_ct_quadrants) : 四象限代表患者真实三维平扫 CT 四心腔与主肺动脉分叉切面临床图谱
  - Act 6 (act6_ct_airway_log): 慢性气道连续谱 (纯 J47 → BCOS → 纯 J44) 真实 CT + 1.0 mm LoG 滤波响应与雷达图谱
  - Act 7 (act7_nomograms)    : 三轴 15 特征床旁列线图 (Nomogram-RH5 / AF5 / Air5 0–100 分标尺) 与校准曲线
  - Act 8 (act8_construct)    : 多协变量校正 0-Hit 亚临床 NT-proBNP 9 倍阶梯、Firth 随访边界与多中心转化展望

内置双重自动化语态护栏：零第一版激进夸大词、零内部审稿答辩措辞。
输出目录：`SingleScan_TriDim_CT_Submission_2026/06_videos/`
"""

from __future__ import annotations

import asyncio
import json
import os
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
    fit_eval_simple_logistic,
)
from run_icd_high_auc_phenotyping import fit_calibrated_phenotyper, predict_calibrated_phenotyper  # noqa: E402

PKG_DIR = ROOT / "SingleScan_TriDim_CT_Submission_2026"
DATA_DIR = PKG_DIR / "01_data"
FIG_DIR = PKG_DIR / "03_figures"
VID_DIR = PKG_DIR / "06_videos"
VID_WORK = VERIF_REPORT_DIR / "video_2026_topjournal"

SILENT_MP4 = VID_DIR / "一扫三维_平扫CT定量表型_顶刊投稿版讲解_无声版_2026.mp4"
NARRATED_MP4 = VID_DIR / "一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.mp4"
NARRATED_SRT = VID_DIR / "一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.srt"

VOICE = "zh-CN-YunyangNeural"
RATE = "+6%"
FPS = 24

BG_DARK = "#081529"
PANEL_DARK = "#10223E"
TEXT_LIGHT = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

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


def load_resized_fig(path: Path, max_w: int, max_h: int) -> np.ndarray:
    with Image.open(path) as im:
        im_rgb = im.convert("RGB")
        im_rgb.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        return np.asarray(im_rgb)


def draw_footer(fig, frac: float, label: str):
    ax_p = fig.add_axes([0.0, 0.0, 1.0, 0.042])
    ax_p.set_facecolor("#050D1A")
    ax_p.set_xlim(0, 1); ax_p.set_ylim(0, 1); ax_p.axis("off")
    ax_p.add_patch(Rectangle((0, 0.84), 1.0, 0.16, facecolor="#1E293B"))
    ax_p.add_patch(Rectangle((0, 0.84), np.clip(frac, 0, 1), 0.16, facecolor="#38BDF8"))
    ax_p.text(0.025, 0.38, f"单次平扫胸部 CT「一扫三维」定量影像组学表型研究  |  {label}",
              color="#CBD5E1", fontsize=11.5, va="center", fontweight="bold")
    ax_p.text(0.975, 0.38, "北京市自然科学基金重点项目 (L256014) · TRIPOD+AI & IBSI",
              color="#64748B", fontsize=10.5, va="center", ha="right")


def place_framed_image(fig, img_rgb: np.ndarray, box_rect: list[float], alpha: float = 1.0, edge_col: str = "#38BDF8"):
    """Draw a publication figure centered inside box_rect [x, y, w, h] in figure coords with clean white card border."""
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


# =========================================================================== #
# 8-Act Top-Journal Visual Abstract Scene Renderers (1920x1080)
# =========================================================================== #
def render_act1_vision(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.935, "单次平扫胸部 CT「一扫三维」双分支定量影像与六大物理精确标志物体系",
             ha="center", va="center", fontsize=25.5, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885, "1,589 例常规非心电门控平扫胸部 CT · 零额外辐射、零造影剂 · 同步解析右心-呼衰、左房-房颤与慢性气道连续谱",
             ha="center", va="center", fontsize=13.8, color="#38BDF8")

    # Left: 3-Branch Architecture Cards
    ax_l = fig.add_axes([0.030, 0.11, 0.390, 0.72])
    ax_l.set_facecolor(BG_DARK); ax_l.set_xlim(0, 1); ax_l.set_ylim(0, 1); ax_l.axis("off")
    branches = [
        ("分支一 · 原始连续 HU 与核平滑物理域", "#38BDF8", "#0E243B",
         "• 未离散化连续 HU 全肺/五肺叶 Perc15 与 LAA-950%\n• σ=1.25mm 核平滑 + 3mm 内缩非门控心/主动脉钙化"),
        ("分支二 · 16 靶区六大物理标志物 (CleanBio_129)", "#14B8A6", "#0D2B36",
         "• 三维欧氏球开运算外周微血管 BV5/TBV (r=1.262mm)\n• 分叶气道千分比、Dysanapsis 与伴行 BAR>1.05%\n• Wells PA/AscAo、气管 TI、原生 WA%_G3-6 与 3D 膈穹窿"),
        ("分支三 · IBSI 空间纹理与床旁列线图 (2,184维)", "#A78BFA", "#1F1A3B",
         "• 抗混叠重采样 1mm³，提取五肺叶 LoG+心肌 1,425 维纹理\n• 提炼三轴 15 特征 0–100 分列线图，后台毫秒级转化"),
    ]
    for i, (bt, bcol, bbg, bbody) in enumerate(branches):
        pi = ease_out((t - i * 0.14) / 0.25)
        if pi <= 0:
            continue
        yy = 0.70 - i * 0.33
        ax_l.add_patch(FancyBboxPatch((0.015, yy), 0.97, 0.27, boxstyle="round,pad=0.015",
                                      facecolor=bbg, edgecolor=bcol, lw=2.0, alpha=0.95 * pi))
        ax_l.text(0.045, yy + 0.21, bt, fontsize=12.8, fontweight="bold", color=bcol, alpha=pi)
        ax_l.text(0.045, yy + 0.14, bbody, fontsize=9.9, color="#E2E8F0", va="top", linespacing=1.42, alpha=pi)

    # Right: Animated 6-Domain Holdout Univariate AUC Ladder
    ax_r = fig.add_axes([0.595, 0.15, 0.375, 0.65])
    ax_r.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax_r.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax_r.spines[sp].set_color("#475569")
    ax_r.tick_params(colors=TEXT_LIGHT, labelsize=11.0)
    v2_bars = ctx["v2_bars"]
    p_bar = ease_out((t - 0.18) / 0.55)
    yy_b = np.arange(len(v2_bars))[::-1]
    vals = [0.50 + (v - 0.50) * p_bar for _, v, _, _ in v2_bars]
    cols = [c for _, _, _, c in v2_bars]
    ax_r.barh(yy_b, vals, color=cols, height=0.58, alpha=0.92)
    if p_bar > 0.65:
        for idx_k, (lbl_b, v_full, q_s, _) in enumerate(v2_bars):
            ax_r.text(v_full + 0.006, yy_b[idx_k], f"{v_full:.3f} (q={q_s})",
                      va="center", fontsize=10.5, fontweight="bold", color=TEXT_LIGHT)
    ax_r.set_yticks(yy_b); ax_r.set_yticklabels([x[0] for x in v2_bars], fontsize=10.5, color=TEXT_LIGHT)
    ax_r.set_xlim(0.50, 0.94)
    ax_r.set_xlabel("未接触留出验证集单变量判别 AUC（自 0.50 无截断起绘）", fontsize=11.2, color="#CBD5E1")
    ax_r.set_title("六大物理精确算子域独立留出单变量判别与 BH-FDR 显著性", fontsize=13.5, fontweight="bold", color="#5EEAD4", pad=12)
    ax_r.grid(axis="x", alpha=0.18, color="#94A3B8")

    draw_footer(fig, gfrac, "第一幕：双分支「一扫三维」架构与六大物理精确标志物留出验证")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act2_roc(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "全人群零剔除留出验证多模型 ROC 曲线、跨病种迁移与气道连续谱两级跃升",
             ha="center", va="center", fontsize=24.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "所有模型权重严格锁定于开发队列 · 留出批次 2026-02 (n=370)、跨病种 J47 支扩 (n=604) 与未接触晚半程 (n=510)",
             ha="center", va="center", fontsize=13.2, color="#38BDF8")

    p_img = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig1"], [0.035, 0.085, 0.62, 0.77], alpha=p_img, edge_col="#38BDF8")

    ep, s2, j47, t6 = ctx["ep"], ctx["s2"], ctx["j47"], ctx["t6"]
    cards = [
        ("A. 全人群房颤 (I48, n=29/370)", "#A78BFA", "#1C1838",
         f"CleanBio_129 留出 AUC = {ep.loc['P1_AllComer_I48_AF', 'hold02_bio_ens_auc']:.3f}\n"
         f"床旁 5 特征 Nomogram-AF5 = {t6['af_auc']:.3f}\n较 Age+Sex (0.582) 显著提升 P<10⁻⁹"),
        ("B. 全人群编码呼衰 (J96, n=69/370)", "#F87171", "#2F1520",
         f"CleanBio_129 留出 AUC = {ep.loc['P4_AllComer_J96_RF', 'hold02_bio_l1_auc']:.3f}\n"
         f"较 Wells PA/AscAo (0.689) +0.144 (P<0.0001)\n融入 BV5 的 Nomogram-RH5 = {t6['rh_rf_auc']:.3f}"),
        ("C. 继发肺心病 & 跨病种 J47 支扩", "#38BDF8", "#0F2640",
         f"留出 J44 I27_clean = {ep.loc['P3_AllComer_I27clean_CP', 'hold02_bio_ens_auc']:.3f} (vs Wells +0.131)\n"
         f"零再训练投射 604 例支扩：\nI27_clean = {j47['AllComer_I27clean_J44CleanBio_auc']:.3f} · J96 = {j47['AllComer_J96_J44CleanBio_auc']:.3f}"),
        ("D. 气道连续谱两级显著跃升 (n=510)", "#2DD4BF", "#0E2D2F",
         f"基础物理 0.741 → 六域物理 0.828 (P=4.09e-5)\n"
         f"叠加早半锁定 1.0 mm LoG 纹理 → 0.902\n联合人口学达 0.930 (边际增量 P=0.0004)"),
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
        ax_r.text(0.06, yy + 0.165, ct, fontsize=12.6, fontweight="bold", color=col, alpha=pi)
        ax_r.text(0.06, yy + 0.12, txt, fontsize=10.2, color="#E2E8F0", va="top", linespacing=1.42, alpha=pi)

    draw_footer(fig, gfrac, "第二幕：多模型留出验证 ROC 曲线、跨病种迁移与气道谱系两级增益")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act3_heatmap_lasso(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "特征相关性聚类热图、六大解剖模块耦合与四大终点 L1-LASSO 稳定系数谱",
             ha="center", va="center", fontsize=24.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "N = 1,589 例 Spearman 层次聚类揭示跨心肺-气道生理学强耦合，并定位 5 折稳定入选的核心生物物理驱动指标",
             ha="center", va="center", fontsize=13.2, color="#38BDF8")

    p1 = ease_out(t / 0.42)
    p2 = ease_out((t - 0.22) / 0.42)
    place_framed_image(fig, ctx["figs"]["fig4"], [0.028, 0.165, 0.495, 0.69], alpha=p1, edge_col="#38BDF8")
    place_framed_image(fig, ctx["figs"]["fig5"], [0.535, 0.165, 0.437, 0.69], alpha=p2, edge_col="#F59E0B")

    p_b = ease_out((t - 0.45) / 0.35)
    if p_b > 0:
        ax_b = fig.add_axes([0.028, 0.062, 0.944, 0.088])
        ax_b.set_facecolor(BG_DARK); ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1); ax_b.axis("off")
        ax_b.add_patch(FancyBboxPatch((0.0, 0.06), 1.0, 0.88, boxstyle="round,pad=0.01",
                                      facecolor="#10223E", edgecolor="#2DD4BF", lw=1.6, alpha=0.95 * p_b))
        ax_b.text(0.50, 0.50,
                  "关键组学机制发现：六大解剖模块跨模块平均 |ρ| ≤ 0.25 保证多模态互补；清晰捕获肺过度充气致心影相对缩小 (CTR×Perc15 ρ=+0.55)、微血管修剪伴右房扩张 (BV5×RA ρ=−0.41)。\n"
                  "四终点 L1-LASSO 稳定谱：房颤高度稀疏 (仅 7 项非零，LA β=+1.502)；呼衰与肺心病由 PA/RV/3D 膈穹窿稳定驱动；气道谱系由右上叶气道比与多肺叶 1.0 mm LoG 纹理协同锁定。",
                  ha="center", va="center", fontsize=10.6, fontweight="bold", color="#CCFBF1", linespacing=1.45, alpha=p_b)

    draw_footer(fig, gfrac, "第三幕：全队列特征聚类热图、六模块耦合与 L1-LASSO 标准化回归系数谱")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act4_quadrants_dca(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    rho02 = ctx["rho02"]
    fig.text(0.5, 0.94, "留出批次 2026-02 (n = 370) 二维心肺表型四象限动态落点与临床决策曲线分析 (DCA)",
             ha="center", va="center", fontsize=24.2, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, f"双轴实测 Spearman ρ = {rho02:.2f}（独立校准概率坐标） · CleanBio_129 在 0.05–0.70 临床阈值全区间提供显著正净获益",
             ha="center", va="center", fontsize=13.2, color="#38BDF8")

    # Left: Live animated scatter of 370 holdout patients
    d02 = ctx["d02"]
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
    ax1.text(0.03, 0.04, f"Q0 双低 (n=238)\n任一受累 {qs['Q0_LowBoth']['AnyHit_02_pct']:.0f}%", fontsize=10.0, fontweight="bold", color="#7DD3FC",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#38BDF8", alpha=0.88))
    ax1.text(0.56, 0.04, f"Q1 右心呼衰 (n=95)\nJ96 {qs['Q1_HighRH_Only']['J96_02_pct']:.0f}% · I27 {qs['Q1_HighRH_Only']['I27_02_pct']:.0f}%", fontsize=10.0, fontweight="bold", color="#FDE68A",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#F59E0B", alpha=0.88))
    ax1.text(0.03, 0.87, f"Q2 左房房颤 (n=15)\nI48 房颤 {qs['Q2_HighAF_Only']['I48_02_pct']:.1f}%", fontsize=10.0, fontweight="bold", color="#DDD6FE",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#A78BFA", alpha=0.88))
    ax1.text(0.58, 0.87, f"Q3 双高危 (n=22)\n任一受累 {qs['Q3_HighBoth']['AnyHit_02_pct']:.0f}%", fontsize=10.0, fontweight="bold", color="#FECACA",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#081529", edgecolor="#EF4444", alpha=0.88))
    ax1.set_xlim(-0.02, 1.02); ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("右心-呼衰轴校准概率 P_RH（CleanBio_129）", fontsize=11.5, color="#CBD5E1")
    ax1.set_ylabel("左房-房颤轴校准概率 P_AF（CleanBio_129）", fontsize=11.5, color="#CBD5E1")
    ax1.set_title(f"A. 留出批次 2026-02 全员 (已入组 {n_show}/370 例) 实时落点", fontsize=13.2, fontweight="bold", color="#5EEAD4", pad=10)
    ax1.legend(loc="center right", fontsize=9.2, facecolor="#0B192E", edgecolor="#475569", labelcolor="white")
    ax1.grid(alpha=0.18, color="#94A3B8")

    # Right: Live animated DCA Net Benefit Curves + BCOS Continuum Callout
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
    ax2.set_title("B. 留出批次 2026-02 (n = 370) 临床决策曲线分析 (DCA)", fontsize=13.2, fontweight="bold", color="#FDE68A", pad=10)
    ax2.legend(loc="upper right", fontsize=9.2, facecolor="#0B192E", edgecolor="#475569", labelcolor="white")
    ax2.grid(alpha=0.18, color="#94A3B8")

    # Bottom right BCOS continuum callout bar
    p_bcos = ease_out((t - 0.50) / 0.35)
    if p_bcos > 0:
        ax_c = fig.add_axes([0.535, 0.088, 0.425, 0.105])
        ax_c.set_facecolor(BG_DARK); ax_c.set_xlim(0, 1); ax_c.set_ylim(0, 1); ax_c.axis("off")
        ax_c.add_patch(FancyBboxPatch((0.0, 0.06), 1.0, 0.88, boxstyle="round,pad=0.015",
                                      facecolor="#0E2D2F", edgecolor="#2DD4BF", lw=1.6, alpha=0.95 * p_bcos))
        s2 = ctx["s2"]
        ax_c.text(0.50, 0.50,
                  f"气道连续谱同步验证：独立留出 77 例 BCOS 重叠综合征均值 = {s2['heldout_mean_prob_BCOS_n77']:.3f}\n"
                  f"精准居中于纯 J47 支扩 ({s2['late_mean_prob_pure_J47']:.3f}) 与纯 J44 慢阻肺 ({s2['late_mean_prob_pure_J44']:.3f}) 正中",
                  ha="center", va="center", fontsize=10.8, fontweight="bold", color="#99F6E4", linespacing=1.4, alpha=p_bcos)

    draw_footer(fig, gfrac, "第四幕：二维心肺四象限动态落点、临床决策曲线 (DCA) 与 BCOS 居中定位")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act5_ct_quadrants(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "内部留出批次 2026-02 四象限代表患者真实三维平扫胸部 CT 临床图谱",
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

        # Title Banner
        ax_t = fig.add_axes([lx, 0.785, w_col, 0.082])
        ax_t.set_facecolor(BG_DARK); ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1); ax_t.axis("off")
        ax_t.add_patch(FancyBboxPatch((0.01, 0.05), 0.98, 0.90, boxstyle="round,pad=0.02",
                                      facecolor="#10223E", edgecolor=qcol, lw=1.8, alpha=0.95 * pi))
        bnp_s = f" | BNP={cinfo['NTproBNP']:.0f}" if cinfo["NTproBNP"] is not None else ""
        ax_t.text(0.50, 0.68, f"{qlbl} · {cinfo['age']}岁{cinfo['sex']}", ha="center", va="center",
                  fontsize=12.4, fontweight="bold", color=qcol, alpha=pi)
        ax_t.text(0.50, 0.28, f"P_RH={cinfo['P_RH']:.2f} · P_AF={cinfo['P_AF']:.2f}{bnp_s}", ha="center", va="center",
                  fontsize=10.2, color="#E2E8F0", alpha=pi)

        # Heart CT
        ax_h = fig.add_axes([lx, 0.475, w_col, 0.295])
        ax_h.imshow(h_img, alpha=pi); ax_h.set_xticks([]); ax_h.set_yticks([])
        for sp in ax_h.spines.values(): sp.set_edgecolor(qcol); sp.set_linewidth(2.0); sp.set_alpha(pi)
        ax_h.set_xlabel(f"LA={cinfo['LA_mL']:.0f} mL | RA={cinfo['RA_mL']:.0f} mL | RV/LV={cinfo['RV_LV']:.2f}",
                        fontsize=10.0, fontweight="bold", color="#F8FAFC", labelpad=4)

        # PA Bifurcation CT
        ax_p = fig.add_axes([lx, 0.135, w_col, 0.295])
        ax_p.imshow(p_img, alpha=pi); ax_p.set_xticks([]); ax_p.set_yticks([])
        for sp in ax_p.spines.values(): sp.set_edgecolor("#64748B"); sp.set_linewidth(1.5); sp.set_alpha(pi)
        ax_p.set_xlabel(f"PA/AscAo={cinfo['PA_AscAo']:.2f} | BV5={cinfo['V2_BV5_pct']:.1f}%\nLAA950={cinfo['LAA950_pct']:.1f}% · {qact}",
                        fontsize=9.6, color="#CBD5E1", labelpad=5)

    draw_footer(fig, gfrac, "第五幕：真实三维平扫胸部 CT 四象限代表患者四心腔与肺动脉分叉图谱")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act6_ct_airway_log(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "慢性气道疾病连续谱真实平扫 CT、1.0 mm LoG 管周滤波响应与六维雷达图谱",
             ha="center", va="center", fontsize=24.4, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "从纯 J47 支扩 (P_Air=0.08) → 独立留出 BCOS 重叠态 (0.48) → 肺气肿型纯 J44 慢阻肺 (0.94) 的多模态可视化解剖演进",
             ha="center", va="center", fontsize=13.0, color="#38BDF8")

    p_img = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig7"], [0.032, 0.080, 0.655, 0.78], alpha=p_img, edge_col="#14B8A6")

    ax_r = fig.add_axes([0.702, 0.080, 0.268, 0.78])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    notes = [
        ("纯 J47 支扩极 (P_Air = 0.08)", "#2DD4BF", "#0D2B36",
         "右上叶实质内气道千分比达 0.29‰，\n肺气肿仅 2.3%；1.0 mm LoG 热图\n在增厚支气管壁与管周呈现高亮响应\n（管周纹理方差高达 17.18）。"),
        ("留出 BCOS 重叠态 (P_Air = 0.48)", "#FBBF24", "#2B2110",
         "兼具段级支气管扩张壁增厚\n(WA%_G3–6 = 82.6%) 与轻中度肺气肿\n(9.2%)，LoG 方差 (11.95) 与六维\n百分位雷达自然居于中间过渡态。"),
        ("肺气肿型慢阻肺极 (P_Air = 0.94)", "#60A5FA", "#102442",
         "弥漫低衰减肺气肿达 37.8% 伴显著\n3D 膈穹窿低平，管周 LoG 边缘响应\n大幅减弱 (方差 8.97)，雷达全面\n倒向肺气肿与过度充气轴。"),
        ("为何 1.0 mm LoG 带来独立增量？", "#A78BFA", "#1C1838",
         "σ = 1.0 mm 高斯-拉普拉斯核恰好\n匹配亚段气道壁厚与细支气管炎空间\n频率，因而在 10 项物理指标之上\n仍贡献显著增量 (P = 0.0004)。"),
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

    draw_footer(fig, gfrac, "第六幕：慢性气道连续谱真实 CT、1.0 mm LoG 管周滤波响应与六维雷达图谱")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act7_nomograms(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "三轴 15 特征临床床旁列线图（0–100 分积分标尺）与留出队列概率校准",
             ha="center", va="center", fontsize=24.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "每轴仅需 5 项零冗余物理精确标志物 · 开发集拟合锁定闭式对数几率方程 · 面向 PACS 后台毫秒级零黑盒转化",
             ha="center", va="center", fontsize=13.2, color="#38BDF8")

    p_img = ease_out(t / 0.45)
    place_framed_image(fig, ctx["figs"]["fig3"], [0.032, 0.080, 0.655, 0.78], alpha=p_img, edge_col="#F59E0B")

    t6 = ctx["t6"]
    ax_r = fig.add_axes([0.702, 0.080, 0.268, 0.78])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    ncards = [
        (f"Nomogram-AF5 · AUC = {t6['af_auc']:.3f}", "#A78BFA", "#1C1838",
         f"95% CI {t6['af_ci']}\nBrier = {t6['af_brier']:.3f} | 校准截距 = {t6['af_citl']:+.2f}\nLA + RA + CTR + LV + 左室心肌球形度\n5 特征即超越 129 维集成模型 (0.907)"),
        (f"Nomogram-RH5 · AUC = {t6['rh_rf_auc']:.3f}", "#F87171", "#2F1520",
         f"95% CI {t6['rh_rf_ci']}\nBrier = {t6['rh_rf_brier']:.3f} | Cox 斜率 = {t6['rh_rf_slope']:.2f}\nWells PA/AscAo + BV5/TBV + RA + RV/LV + TI\n概率预测与实测事件高度贴合 45° 校准线"),
        (f"Nomogram-Air5 · AUC = {t6['air_auc']:.3f}", "#2DD4BF", "#0D2B36",
         f"95% CI {t6['air_ci']}\nBrier = {t6['air_brier']:.3f}（未接触晚半程独立验证）\n连续HU LAA-950 + 右上叶气道‰ +\n局部伴行BAR + Pi10 + 左下叶 LoG 方差"),
    ]
    for i, (nt, ncol, nbg, ntxt) in enumerate(ncards):
        pi = ease_out((t - 0.18 - i * 0.14) / 0.28)
        if pi <= 0:
            continue
        yy = 0.68 - i * 0.33
        ax_r.add_patch(FancyBboxPatch((0.02, yy), 0.96, 0.29, boxstyle="round,pad=0.015",
                                      facecolor=nbg, edgecolor=ncol, lw=2.0, alpha=0.95 * pi))
        ax_r.text(0.06, yy + 0.23, nt, fontsize=12.8, fontweight="bold", color=ncol, alpha=pi)
        ax_r.text(0.06, yy + 0.18, ntxt, fontsize=10.2, color="#E2E8F0", va="top", linespacing=1.45, alpha=pi)

    draw_footer(fig, gfrac, "第七幕：三轴 15 特征临床床旁列线图（0–100 分积分标尺）与留出校准")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act8_construct_closing(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "协变量独立亚临床 NT-proBNP 构念验证、Firth 随访边界与多中心临床转化展望",
             ha="center", va="center", fontsize=24.2, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.895, "校正年龄、性别、2021 CKD-EPI eGFR 与基线心律后仍具独立生化关联 · 审慎界定横断面筛查与纵向预后适用边界",
             ha="center", va="center", fontsize=13.0, color="#38BDF8")

    # Left: Animated 0-Hit NT-proBNP Ladder (128 -> 187 -> 776 -> 1199 pg/mL)
    qs, bnp = ctx["qs"], ctx["bnp"]
    b0_vals = [qs["Q0_LowBoth"]["BNP_med_0hit"], qs["Q1_HighRH_Only"]["BNP_med_0hit"],
               qs["Q2_HighAF_Only"]["BNP_med_0hit"], qs["Q3_HighBoth"]["BNP_med_0hit"]]
    p_bar = ease_out(t / 0.55)

    ax1 = fig.add_axes([0.055, 0.14, 0.42, 0.68])
    ax1.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax1.spines[sp].set_color("#475569")
    ax1.tick_params(colors=TEXT_LIGHT, labelsize=11.0)
    xb = np.arange(4)
    ax1.bar(xb, [v * p_bar for v in b0_vals], width=0.50, color=["#38BDF8", "#F59E0B", "#A78BFA", "#F87171"], alpha=0.92)
    if p_bar > 0.68:
        for i, v in enumerate(b0_vals):
            ax1.text(i, v + 32, f"{v:.0f} pg/mL", ha="center", fontsize=12.0, fontweight="bold", color=TEXT_LIGHT)
    ax1.set_xticks(xb); ax1.set_xticklabels(["Q0 双低", "Q1 右心呼衰", "Q2 左房房颤", "Q3 双高危"], fontsize=11.5, color=TEXT_LIGHT)
    ax1.set_ylim(0, 1680)
    ax1.set_ylabel("基线 0-Hit 无编码亚组中位 NT-proBNP (pg/mL)", fontsize=11.4, color="#CBD5E1")
    ax1.set_title("A. 基线无心肺并发症编码 (0-Hit) 亚组逾 9 倍 BNP 阶梯", fontsize=13.2, fontweight="bold", color="#5EEAD4", pad=12)
    ax1.text(0.03, 0.94,
             f"同时校正 Age + Sex + CKD-EPI 2021 eGFR + 基线 AF/HF：\n"
             f"• 全集 (n={bnp['n_with_bnp_and_egfr_all']}) 偏 ρ = +{bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f} (P = {bnp['partial_p_PAF_all']:.2e})\n"
             f"• 留出 0-Hit (n={bnp['n_holdout02_zero_hit']}) 偏 ρ = +{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f} (P = {bnp['partial_p_PAF_hold02_0Hit']:.4f})\n"
             f"• 纯平扫 CT 留出识别 BNP≥900 AUC = {bnp['imaging_only_auc_BNP900_hold02_PAF']:.3f}",
             transform=ax1.transAxes, fontsize=10.2, fontweight="bold", color="#CCFBF1", va="top",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#0D2B36", edgecolor="#14B8A6", lw=1.4))
    ax1.grid(axis="y", alpha=0.18, color="#94A3B8")

    # Right: Longitudinal Firth Boundary + Multicentre Translational Outlook
    ax_r = fig.add_axes([0.525, 0.12, 0.44, 0.72])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")

    f_cf = ctx["f_cfull"]
    blocks = [
        ("B. 961 例心肺机制分化与同次报告一致性", "#FBBF24", "#2B2110",
         f"• Q1 集中重度肺气肿 ({qs['Q1_HighRH_Only']['LAA950_med_961']:.1f}%) 与高机械通气率 ({qs['Q1_HighRH_Only']['Vent_961_pct']:.1f}%)\n"
         f"• Q2 富集高血压 ({qs['Q2_HighAF_Only']['HTN_961_pct']:.1f}%)、冠心病 ({qs['Q2_HighAF_Only']['CAD_961_pct']:.1f}%) 与左房扩大 ({qs['Q2_HighAF_Only']['LA_mL_med_961']:.0f} mL)\n"
         f"• 否定词感知同次放射科报告一致：PA 增宽 AUC=0.833、心影增大 0.835"),
        ("C. cohort848 纵向 Firth 惩罚回归与适用边界", "#A78BFA", "#1C1838",
         f"• 全随访期心血管再住院 Q2 vs Q0：Firth OR = {f_cf['OR']:.2f} (名义 P = {f_cf['P']:.4f})\n"
         f"• 1 年固定窗口叠加 CT 无显著增量 AUC (DeLong P ≥ 0.47)\n"
         f"• 双高危 Q3 记录再住院 OR=0.71，提示院外全因死亡竞争风险影响"),
        ("D. 面向多中心前瞻性验证与临床转化路线", "#2DD4BF", "#0D2B36",
         "• 开展多中心、多厂商与配对软组织核外部验证，同步对接心超/肺功能/血气\n"
         "• 建立含全因死亡日期的前瞻性 Fine–Gray 竞争风险生存随访队列\n"
         "• PACS 后台部署三轴 15 特征床旁列线图，实现呼吸-心内多学科精准联动"),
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

    draw_footer(fig, gfrac, "第八幕：多协变量校正亚临床 NT-proBNP、Firth 随访边界与多中心转化展望")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


RENDERERS = {
    "act1_vision": render_act1_vision,
    "act2_roc": render_act2_roc,
    "act3_heatmap_lasso": render_act3_heatmap_lasso,
    "act4_quadrants_dca": render_act4_quadrants_dca,
    "act5_ct_quadrants": render_act5_ct_quadrants,
    "act6_ct_airway_log": render_act6_ct_airway_log,
    "act7_nomograms": render_act7_nomograms,
    "act8_construct": render_act8_construct_closing,
}

_G_CTX = None


def _init_worker(ctx: dict):
    global _G_CTX
    _G_CTX = ctx


def _render_job(job: tuple[str, float, float]) -> np.ndarray:
    seg, t_loc, gfrac = job
    return RENDERERS[seg](t_loc, gfrac, _G_CTX)


def build_act_scripts(ctx: dict) -> list[tuple[str, float, float, str]]:
    ep, s2, j47, t6, bnp, qs = ctx["ep"], ctx["s2"], ctx["j47"], ctx["t6"], ctx["bnp"], ctx["qs"]
    return [
        (
            "act1_vision", 0.30, 0.55,
            "慢阻肺、支气管扩张及其重叠综合征患者常伴发呼吸衰竭、肺心病与隐匿性房颤等心肺合并症。"
            "本研究基于一千五百八十九例常规非心电门控平扫胸部CT，建立了双分支一扫三维定量影像与组学表型框架。"
            "在零额外辐射、零造影剂条件下，同步提取原始连续HU肺密度、核平滑去噪心与主动脉钙化、三维球开运算外周微血管占比BV5、"
            "肺实质内分叶气道千分比与三维局部伴行支气管动脉比、原生气道树段级壁厚及三维膈穹窿高度等六大物理精确生物标志物域，"
            "全部六域均在未接触留出队列上独立呈现统计显著的判别价值。",
        ),
        (
            "act2_roc", 0.25, 0.55,
            f"在不剔除任何灰区患者的留出批次全人群评估中，一百二十九维物理精确主集CleanBio一百二十九展现出稳健的多终点判别优势。"
            f"识别心房颤动AUC达{ep.loc['P1_AllComer_I48_AF', 'hold02_bio_ens_auc']:.3f}，识别编码呼吸衰竭达{ep.loc['P4_AllComer_J96_RF', 'hold02_bio_l1_auc']:.3f}、"
            f"继发肺心病达{ep.loc['P3_AllComer_I27clean_CP', 'hold02_bio_ens_auc']:.3f}，较传统横断面肺动脉主干比显著提升零点一三至零点一四。"
            f"将该模型零再训练直接跨病种投射至六百零四例支气管扩张患者，识别肺心病与呼衰AUC依然高达{j47['AllComer_I27clean_J44CleanBio_auc']:.3f}和{j47['AllComer_J96_J44CleanBio_auc']:.3f}。"
            f"在严格早半程锁定的气道连续谱验证中，物理六域使纯物理AUC从零点七四一显著跃升至零点八二八，叠加一点零毫米LoG空间纹理后进一步达到零点九三零。",
        ),
        (
            "act3_heatmap_lasso", 0.25, 0.55,
            "全队列相关性层次聚类热图与六模块耦合矩阵揭示了清晰的解剖模块化结构。"
            "心腔血管域与肺实质气道域间跨模块平均相关低于零点二五，保证了多模态特征的互补性；"
            "同时定量捕获了重度肺气肿伴心胸比缩小、外周微血管修剪伴右房扩张以及气道发育不匹配伴管壁增厚等核心心肺交互规律。"
            "四终点L1-LASSO标准化系数森林图进一步印证：房颤高度稀疏地由左心房三维容积主导，呼衰与肺心病由肺动脉容积比、右左室比与三维膈穹窿共同驱动，"
            "而气道谱系则融合了右上叶气道比与多肺叶一点零毫米LoG管周纹理。",
        ),
        (
            "act4_quadrants_dca", 0.25, 0.55,
            f"基于开发集锁定的独立校准概率阈值，留出批次三百七十例慢阻肺患者在右心呼衰轴与左房房颤轴平面清晰分化为四个表型象限，两轴实测相关系数为零点三二。"
            f"Q1右心主导象限集中了近半数呼吸衰竭与肺心病患者，Q2左房主导象限房颤患病率高达百分之六十六点七而呼衰为零。"
            f"留出批次临床决策曲线分析进一步表明，CleanBio一百二十九在零点零五至零点七零风险阈值全区间持续提供优于人口学与单指标基线的正向临床净获益。"
            f"与此同时，独立留出的七十七例重叠综合征患者气道得分均值精准居于纯支扩与纯慢阻肺正中，达{s2['heldout_mean_prob_BCOS_n77']:.3f}。",
        ),
        (
            "act5_ct_quadrants", 0.25, 0.55,
            "真实留出批次四象限代表患者的平扫CT切面直观呈现了心肺解剖重构的演变轨迹。"
            "Q0双低代偿型患者四心腔与肺动脉形态正常、微血管BV5达百分之七十五；"
            "Q1右心主导患者肺气肿达百分之四十三点六，右左室比升至二点九一、主肺动脉明显增宽，而左心房仅四十五毫升；"
            "Q2左房主导患者肺实质破坏轻微，左心房却显著扩大至二百六十九毫升并伴发房颤；"
            "Q3双高危患者同时叠加全心扩大、肺动脉高压与外周微血管严重修剪，提示亟需呼吸与心内科联合管理。",
        ),
        (
            "act6_ct_airway_log", 0.25, 0.55,
            "在慢性气道疾病连续谱上，真实平扫CT与一点零毫米归一化LoG滤波响应图谱直观解释了高阶纹理的物理意义。"
            "纯支气管扩张患者右上叶实质内气道千分比高，一点零毫米LoG热图在增厚支气管壁与管周黏液栓塞边界呈现强烈高亮响应；"
            "留出BCOS重叠患者同时具备段级壁增厚与轻中度肺气肿，六维百分位雷达自然居于中间过渡态；"
            "而重度肺气肿型慢阻肺则表现为弥漫低衰减与膈穹窿低平，管周LoG响应显著衰减。",
        ),
        (
            "act7_nomograms", 0.25, 0.55,
            f"为推动高维组学模型走向常规床旁应用，我们为每个维度精选五项零冗余物理精确标志物，构建了三轴十五特征临床床旁列线图与零至一百分积分标尺。"
            f"留出验证表明，仅凭五项心脏指标的Nomogram-AF5预测房颤AUC达{t6['af_auc']:.3f}、校准截距负零点零七；"
            f"融入外周微血管BV5的Nomogram-RH5预测呼衰达{t6['rh_rf_auc']:.3f}、校准斜率近乎理想的零点九九；"
            f"Nomogram-Air5晚半程鉴别气道谱系达{t6['air_auc']:.3f}，三条闭式方程均支持PACS工作站后台毫秒级透明计算。",
        ),
        (
            "act8_construct", 0.25, 0.75,
            f"病理生理与生化构念验证进一步证实，九百六十一例住院慢阻肺中Q1代表肺气肿通气负荷通路，而Q2富集高血压与冠心病等左心心血管共病。"
            f"尤为重要的是，在同时校正年龄、性别、2021 CKD-EPI肾小球滤过率及基线房颤心衰编码后，纯平扫CT评分仍与血浆NT-proBNP高度独立相关；"
            f"在留出批次基线无任何心肺并发症编码的零编码亚组中，中位NT-proBNP跨四象限依然呈现一百二十八至一千一百九十九皮克每毫升逾九倍的显著阶梯。"
            f"在cohort848回顾性随访中，Firth惩罚回归提示Q2对全期心血管再住院呈名义正关联，同时客观界定了当前单中心回顾性随访在一年增量判别与竞争风险上的边界。"
            f"未来通过多中心软组织核外部验证、同期心超与肺功能标定及完整死亡竞争风险登记，一扫三维定量平扫CT有望成为慢性气道疾病精准心肺共管的高效无创工具。",
        ),
    ]


def assert_pure_topjournal_video_text(act_scripts: list[tuple[str, float, float, str]]):
    banned_hyperbole = [
        "铁证", "教科书级", "彻底证伪", "暴涨", "飙升", "零样本机制定律",
        "盲态外部验证队列", "前瞻性双分离", "正交四象限", "二维正交", "9.92",
    ]
    banned_rebuttal = [
        "法医级", "止血", "排雷", "内部审稿", "审稿人", "任务书", "回应影像专家", "伪特征", "P0 剥离", "补数",
    ]
    blob = "\n".join(s[3] for s in act_scripts)
    for w in banned_hyperbole + banned_rebuttal:
        assert w not in blob, f"FATAL tone violation in Top-Journal video script: {w}"


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    return f"{ms // 3600000:02d}:{(ms % 3600000) // 60000:02d}:{(ms % 60000) // 1000:02d},{ms % 1000:03d}"


async def synth_tts(act_scripts: list[tuple[str, float, float, str]], audio_dir: Path) -> list[dict]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    infos = []
    for seg, pre_p, post_p, txt in act_scripts:
        mp3_p = audio_dir / f"{seg}.mp3"
        wav_p = audio_dir / f"{seg}.wav"
        await edge_tts.Communicate(txt, voice=VOICE, rate=RATE).save(str(mp3_p))
        subprocess.run([ffmpeg, "-y", "-i", str(mp3_p), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(wav_p)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with wave.open(str(wav_p), "rb") as wf:
            sp_sec = wf.getnframes() / float(wf.getframerate())
        nf = int(round((pre_p + sp_sec + post_p) * FPS))
        ex_dur = nf / float(FPS)
        infos.append({
            "seg": seg, "wav_path": wav_p, "speech_sec": sp_sec, "pre_pad": pre_p,
            "n_frames": nf, "exact_dur": ex_dur, "text": txt,
        })
        print(f"   [TTS] {seg:20s}: speech={sp_sec:5.2f}s | segment={ex_dur:5.2f}s ({nf} frames)", flush=True)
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
        srt_lines.append(f"{idx}\n{fmt_srt_time(cur + info['pre_pad'])} --> {fmt_srt_time(cur + info['pre_pad'] + info['speech_sec'])}\n{info['text']}\n")
        cur += info["exact_dur"]

    master = np.vstack(chunks)
    with wave.open(str(master_wav), "wb") as wf:
        wf.setnchannels(ch); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(master.tobytes())
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")


def compute_dca_arrays() -> dict:
    ds = build_clean_1589_dataset()
    meta, Xc = ds["meta"], ds["X_clean"]
    coh = meta["cohort"].to_numpy(str)
    ep = {e["id"]: e for e in build_clean_endpoints(meta)}["P5_AllComer_AnyDecomp"]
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

    pts = np.linspace(0.05, 0.72, 135)
    def _nb(prob):
        n = float(len(y_te))
        return np.array([float(np.sum((prob >= pt) & (y_te == 1))) / n -
                         float(np.sum((prob >= pt) & (y_te == 0))) / n * (pt / max(1e-6, 1.0 - pt)) for pt in pts])
    prev = float(np.mean(y_te))
    return {
        "pts": pts,
        "nb_v2": _nb(p_v2),
        "nb_sg": _nb(p_sg),
        "nb_as": _nb(p_as),
        "nb_all": prev - (1.0 - prev) * (pts / (1.0 - pts)),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-tts", action="store_true", help="Reuse cached TTS wav files")
    ap.add_argument("--qa-preview-only", action="store_true", help="Render 1 settled frame per act into 2x4 QA contact sheet")
    args = ap.parse_args()

    t0 = time.time()
    VID_WORK.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 92)
    print("BUILDING PURE TOP-JOURNAL 1080p VISUAL ABSTRACT VIDEOS (SILENT + NARRATED + SRT)")
    print("=" * 92)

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

    # Preload crisp resized publication figures once into memory
    figs_mem = {
        "fig1": load_resized_fig(FIG_DIR / "Fig1_ROC_Curves_AllComer_and_AirwaySpectrum.png", 1300, 920),
        "fig3": load_resized_fig(FIG_DIR / "Fig3_ThreeAxis_Bedside_Nomograms_and_Calibration.png", 1350, 920),
        "fig4": load_resized_fig(FIG_DIR / "Fig4_Feature_Correlation_Heatmap_and_DomainMatrix.png", 1100, 820),
        "fig5": load_resized_fig(FIG_DIR / "Fig5_L1_LASSO_Nonzero_Coefficients_Forest.png", 1000, 820),
        "fig7": load_resized_fig(FIG_DIR / "Fig7_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png", 1350, 920),
    }

    pick_v2 = [
        ("v2::BV5_TBV_pct", "J96", "1. 球开运算 BV5/TBV (呼衰)", "#38BDF8"),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "J44", "2a. 右上叶气道/肺叶‰ (谱系)", "#2DD4BF"),
        ("v2::Local_Companion_BAR_gt1_pct", "J44", "2b. 局部伴行 BAR>1.05% (谱系)", "#14B8A6"),
        ("v2::Denoised_ThoracicAorta_Calc_Volume_mm3", "I20", "3. 核平滑胸主动脉钙化 (冠心病)", "#A78BFA"),
        ("orig_hu::Lung_Perc15_HU", "J44", "4. 原始连续HU Perc15 (谱系)", "#60A5FA"),
        ("v2::AQ_NativeTopology_WA_pct_gen3to6", "J44", "5. 原生树段级 WA%_G3-6 (谱系)", "#FB923C"),
        ("v2::Diaphragm_3D_DomeHeight_Mean_mm", "J96", "6. 3D 膈穹窿高度 mm (呼衰)", "#FBBF24"),
    ]
    v2_bars = []
    for fcol, esub, slbl, chex in pick_v2:
        sr = v2_aud[(v2_aud["v2_feature"] == fcol) & (v2_aud["holdout_endpoint"].str.contains(esub))].iloc[0]
        qv = float(sr["v2_bh_fdr_q"])
        qs_txt = f"{qv:.2e}" if qv < 1e-4 else f"{qv:.4f}"
        v2_bars.append((slbl, float(sr["v2_holdout_auc"]), qs_txt, chex))

    f_cf_row = t4[(t4["subset"] == "All_cohort848_n848") & (t4["outcome"] == "cardio_event") & (t4["term"] == "Q2_vs_Q0")].iloc[0]
    dca_arrays = compute_dca_arrays()

    ctx = {
        "ep": t2,
        "s2": summary["s201_clean_early_to_late"],
        "j47": summary["j47_allcomer_transfer_vs_paao"],
        "bnp": summary["ntprobnp_adjusted"],
        "rho02": summary["axis_correlations"]["Holdout_2026_02"]["spearman_rho"],
        "tau_RH": etio["tau_RH"],
        "tau_AF": etio["tau_AF"],
        "qs": etio["quadrant_stats"],
        "rep_cases": etio["representative_cases_2026_02"],
        "ct_imgs": ct_imgs,
        "d02": d02,
        "figs": figs_mem,
        "v2_bars": v2_bars,
        "dca": dca_arrays,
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
        "f_cfull": {"OR": float(f_cf_row["firth_OR"]), "P": float(f_cf_row["p_raw"])},
    }

    act_scripts = build_act_scripts(ctx)
    assert_pure_topjournal_video_text(act_scripts)

    if args.qa_preview_only:
        _init_worker(ctx)
        tiles = []
        for idx_a, (seg, _, _, _) in enumerate(act_scripts):
            fr = _render_job((seg, 0.96, (idx_a + 0.5) / len(act_scripts)))
            tiles.append(np.asarray(Image.fromarray(fr).resize((640, 360), Image.Resampling.LANCZOS)))
        grid = np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])])
        qa_p = VID_WORK / "qa_preview_8acts_topjournal.png"
        Image.fromarray(grid).save(qa_p)
        print(f"[QA PREVIEW READY in {time.time()-t0:.1f}s] -> {qa_p}")
        return

    audio_dir = VID_WORK / "tts_audio"
    if args.reuse_tts and all((audio_dir / f"{s[0]}.wav").is_file() for s in act_scripts):
        print("[1] Reusing cached 8-act TTS wav files...", flush=True)
        act_infos = []
        for seg, pre_p, post_p, txt in act_scripts:
            wav_p = audio_dir / f"{seg}.wav"
            with wave.open(str(wav_p), "rb") as wf:
                sp_sec = wf.getnframes() / float(wf.getframerate())
            nf = int(round((pre_p + sp_sec + post_p) * FPS))
            act_infos.append({"seg": seg, "wav_path": wav_p, "speech_sec": sp_sec, "pre_pad": pre_p,
                              "n_frames": nf, "exact_dur": nf / float(FPS), "text": txt})
    else:
        print("[1] Synthesizing 8-act broadcast Chinese neural narration (edge-tts)...", flush=True)
        act_infos = asyncio.run(synth_tts(act_scripts, audio_dir))

    master_wav = VID_WORK / "master_narration_topjournal.wav"
    build_audio_and_srt(act_infos, master_wav, NARRATED_SRT)

    total_frames_nar = sum(a["n_frames"] for a in act_infos)
    unique_jobs = []
    frame_map = []
    f_cur = 0
    for a in act_infos:
        nf = a["n_frames"]
        anim_frames = min(nf, int(round(4.8 * FPS)))
        last_uid = None
        for k in range(nf):
            gfrac = f_cur / float(max(1, total_frames_nar - 1))
            if k < anim_frames:
                t_loc = k / float(max(1, anim_frames - 1))
                last_uid = len(unique_jobs)
                unique_jobs.append((a["seg"], t_loc, gfrac))
                frame_map.append((last_uid, gfrac, False))
            else:
                frame_map.append((last_uid, gfrac, True))
            f_cur += 1

    print(f"[2] Parallel-rendering {len(unique_jobs)} unique animated frames -> {total_frames_nar} output frames ({total_frames_nar/FPS:.1f}s @ {FPS}fps)...", flush=True)
    raw_nar_video = VID_WORK / "video_only_topjournal.mp4"
    writer_nar = imageio.get_writer(
        str(raw_nar_video), fps=FPS, codec="libx264", pixelformat="yuv420p",
        macro_block_size=None, ffmpeg_params=["-crf", "20", "-preset", "fast", "-movflags", "+faststart"],
    )
    silent_durs = {
        "act1_vision": 8.5, "act2_roc": 9.0, "act3_heatmap_lasso": 9.0, "act4_quadrants_dca": 9.5,
        "act5_ct_quadrants": 9.0, "act6_ct_airway_log": 9.0, "act7_nomograms": 9.0, "act8_construct": 9.5,
    }
    silent_keep_indices = set()
    offset = 0
    for a in act_infos:
        nf = a["n_frames"]
        target_nf = min(nf, int(round(silent_durs[a["seg"]] * FPS)))
        for pk in np.linspace(0, nf - 1, target_nf, dtype=int):
            silent_keep_indices.add(offset + int(pk))
        offset += nf

    writer_sil = imageio.get_writer(
        str(SILENT_MP4), fps=FPS, codec="libx264", pixelformat="yuv420p",
        macro_block_size=None, ffmpeg_params=["-crf", "20", "-preset", "fast", "-movflags", "+faststart"],
    )

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(ctx,)) as ex:
        rendered_iter = ex.map(_render_job, unique_jobs, chunksize=8)
        cached_frame = None
        last_consumed_uid = -1
        for f_idx, (uid, gfrac, reuse_tail) in enumerate(frame_map):
            if uid != last_consumed_uid:
                cached_frame = next(rendered_iter)
                last_consumed_uid = uid
            if reuse_tail:
                fr = cached_frame.copy()
                px_end = int(np.clip(gfrac, 0.0, 1.0) * 1920)
                fr[1035:1042, :px_end] = (56, 189, 248)
                fr[1035:1042, px_end:] = (30, 41, 59)
            else:
                fr = cached_frame
            writer_nar.append_data(fr)
            if f_idx in silent_keep_indices:
                writer_sil.append_data(fr)
            if (f_idx + 1) % 1000 == 0 or (f_idx + 1) == total_frames_nar:
                print(f"    Encoded {f_idx+1}/{total_frames_nar} frames ({100.0*(f_idx+1)/total_frames_nar:.1f}%)", flush=True)
    writer_nar.close()
    writer_sil.close()

    print("[3] Muxing H.264 + loudnorm AAC 192kbps stereo narrated MP4 via ffmpeg...", flush=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([
        ffmpeg, "-y",
        "-i", str(raw_nar_video),
        "-i", str(master_wav),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        str(NARRATED_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    shutil.copy2(Path(__file__).resolve(), PKG_DIR / "02_code" / Path(__file__).name)
    print(f"\n[ALL TOP-JOURNAL VIDEOS COMPLETE IN {time.time()-t0:.1f}s]")
    print(f"  - Silent MP4  : {SILENT_MP4} ({SILENT_MP4.stat().st_size/1e6:.2f} MB)")
    print(f"  - Narrated MP4: {NARRATED_MP4} ({NARRATED_MP4.stat().st_size/1e6:.2f} MB, {total_frames_nar/FPS:.1f}s)")
    print(f"  - Subtitles   : {NARRATED_SRT}")


if __name__ == "__main__":
    main()
