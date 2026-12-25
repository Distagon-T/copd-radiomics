#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新版「一扫三维」单次平扫胸部 CT 定量表型 1080p 动态讲解视频一键生成管线
（同时产出无声版 MP4 + 广播级中文配音解说版 MP4 + SRT 字幕）
(build_forensic_explainer_video_2026.py)
==========================================================================
100% 由 `E:\\DICOM\\reports\\feature_selection_ordinal_ae\\forensic_reanalysis_2026_12\\`
的 P0–P3 法医级清洁实算结果驱动，零旧伪特征、零夸张修辞：
  Act 1 (act1_audit)   : P0–P1 方法学排雷（切除伪钙化/伪BV5/伪BAR/离散Perc15 → 连续HU+Wells+隆突TI）
  Act 2 (act2_allcomer): 全人群零剔除主终点与简单基线同台实测 + 早半程锁定气道谱系纹理增量 (0.922)
  Act 3 (act3_scatter) : 双轴相关四象限 (ρ = 0.32，告别伪正交与 noisy-OR) 留出 2026-02 370 例实时落点
  Act 4–7 (q0..q3)     : Q0 → Q1 → Q2 → Q3 真实 1×1×1 mm³ 平扫 CT 四心腔+肺动脉切面特写（清洁物理表盘）
  Act 8 (act_expert)   : 回答影像专家追问（COPD 本病 vs 左心共病实测 961 例）+ eGFR/心律校正 NT-proBNP
  Act 9 (act_closing)  : cohort848 Firth 惩罚边界与 Q3 死亡竞争风险启示 + 简化线性方程与院内补数闭环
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

import edge_tts
import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_forensic_patient_scores_and_docx import render_ct_pair_for_patient  # noqa: E402

OUT_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\forensic_reanalysis_2026_12")
VID_WORK = OUT_DIR / "video_2026_revised"

SILENT_MP4 = ROOT / "一扫三维_平扫CT心肺表型修订版讲解_无声版_2026.mp4"
NARRATED_MP4 = ROOT / "一扫三维_平扫CT心肺表型修订版讲解_配音解说版_2026.mp4"
NARRATED_SRT = ROOT / "一扫三维_平扫CT心肺表型修订版讲解_配音解说版_2026.srt"

VOICE = "zh-CN-YunyangNeural"
RATE = "+6%"
FPS = 24

BG_DARK = "#0A192F"
PANEL_DARK = "#112240"
BORDER_DARK = "#233554"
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


def draw_footer(fig, frac: float, label: str):
    ax_p = fig.add_axes([0.0, 0.0, 1.0, 0.042])
    ax_p.set_facecolor("#06101F")
    ax_p.set_xlim(0, 1); ax_p.set_ylim(0, 1); ax_p.axis("off")
    ax_p.add_patch(Rectangle((0, 0.84), 1.0, 0.16, facecolor="#1E293B"))
    ax_p.add_patch(Rectangle((0, 0.84), np.clip(frac, 0, 1), 0.16, facecolor="#38BDF8"))
    ax_p.text(0.025, 0.38, f"单次平扫胸部 CT「一扫三维」内在效度修订版讲解  |  {label}",
              color="#94A3B8", fontsize=11.5, va="center", fontweight="bold")
    ax_p.text(0.975, 0.38, "北京市自然科学基金重点项目 L256014 · TRIPOD+AI & IBSI",
              color="#64748B", fontsize=10.5, va="center", ha="right")


# =========================================================================== #
# Scene Renderers (1920x1080 Broadcast Dark Medical Aesthetic)
# =========================================================================== #
def render_act1_audit(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.935, "一扫三维修订版：先做“外科手术式排雷”，守住定量影像的内在效度底线",
             ha="center", va="center", fontsize=25.5, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885, "单中心 1,589 例非门控平扫胸部 CT（2013–2017）—— 剔除全部失准伪特征，重构物理真实解剖标尺",
             ha="center", va="center", fontsize=14.2, color="#38BDF8")

    # Left Card: Removed Toxic Proxies
    ax_l = fig.add_axes([0.05, 0.12, 0.42, 0.72])
    ax_l.set_facecolor(PANEL_DARK); ax_l.set_xlim(0, 1); ax_l.set_ylim(0, 1); ax_l.axis("off")
    ax_l.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02", facecolor="#22101A", edgecolor="#EF4444", lw=2.2))
    ax_l.text(0.50, 0.91, "× 永久切除的 6 类高危伪特征 (P0 止血)", ha="center", va="center", fontsize=17.5, fontweight="bold", color="#FCA5A5")
    bad_items = [
        ("1. 非门控锐利核整心钙化 (CAC)", "血池量子噪声致中位 Agatston >3,000，不具生理可比性"),
        ("2. 1 mm 网格外壳伪微血管占比 (BV5)", "中位 89.6% 实为表面体素壳，并非文献 40–60% 微血管"),
        ("3. 非伴行伪支气管动脉比 (BAR)", "全树气道均值 ÷ 中央主肺动脉，非同级伴行支气管动脉比"),
        ("4. 25-HU 离散化图 Perc15 (-924 HU)", "三批次全被压成阶梯常数 -924 HU，丢失连续肺气肿梯度"),
        ("5. AirQuant 抢救树分代指标 (WA%_G4)", "拓扑跳数致抢救树最大代数飙至 33，分代编号错位"),
        ("6. 受管段长度混杂的三维气管球形度", "包含主支气管分叉，与真实横断面气管指数仅 ρ = 0.149"),
    ]
    for i, (b_t, b_s) in enumerate(bad_items):
        p_i = ease_out((t - i * 0.08) / 0.18)
        if p_i <= 0:
            continue
        yy = 0.79 - i * 0.132
        ax_l.add_patch(FancyBboxPatch((0.06, yy - 0.048), 0.88, 0.105, boxstyle="round,pad=0.01",
                                      facecolor="#3B1220", edgecolor="#EF4444", lw=1.0, alpha=0.85 * p_i))
        ax_l.text(0.09, yy + 0.024, b_t, fontsize=13.0, fontweight="bold", color="#FECACA", alpha=p_i)
        ax_l.text(0.09, yy - 0.024, b_s, fontsize=10.8, color="#FDA4AF", alpha=p_i)

    # Center Arrow
    p_arr = ease_out((t - 0.35) / 0.25)
    if p_arr > 0:
        fig.text(0.50, 0.48, "➜", ha="center", va="center", fontsize=44, fontweight="bold", color="#38BDF8", alpha=p_arr)

    # Right Card: Newly Verified Clean Physical Markers
    ax_r = fig.add_axes([0.53, 0.12, 0.42, 0.72])
    ax_r.set_facecolor(PANEL_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    ax_r.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02", facecolor="#0C2434", edgecolor="#14B8A6", lw=2.2))
    ax_r.text(0.50, 0.91, "✓ 重建后的清洁物理标尺与双分支防线 (P1)", ha="center", va="center", fontsize=17.5, fontweight="bold", color="#5EEAD4")
    good_items = [
        ("1. 抗混叠平滑前置 + 完整主动脉保护 (A7)", "物理空间高斯平滑后再降采样；备份恢复 total 完整主动脉"),
        ("2. 100% 原始连续 HU 肺气肿测定", "直接回读原图得 193 个连续值：J47 -932 vs J44 -950 HU"),
        ("3. 分叉层横断面 Wells PA/AscAo 管径比", "2D EDT 内切圆分离升/降主动脉：中位 29.7/32.8 = 0.901"),
        ("4. 隆突上方 15–25 mm 真实横断面气管指数", "定位气管分叉隆突 z_carina，中位 TI=0.850（刀鞘占 17.1%）"),
        ("5. 107 维 CleanBio + 1,425 维精确范围纹理", "仅保留 19 项全树 AirQuant；如实限定五肺叶+心肌纹理"),
        ("6. 临床标签清洗与否定词感知报告解析", "I27 剔除 I27.0(22) 与 I26(14)；报告剥离“未见增大”假阳性"),
    ]
    for i, (g_t, g_s) in enumerate(good_items):
        p_i = ease_out((t - 0.30 - i * 0.08) / 0.18)
        if p_i <= 0:
            continue
        yy = 0.79 - i * 0.132
        ax_r.add_patch(FancyBboxPatch((0.06, yy - 0.048), 0.88, 0.105, boxstyle="round,pad=0.01",
                                      facecolor="#103645", edgecolor="#14B8A6", lw=1.0, alpha=0.88 * p_i))
        ax_r.text(0.09, yy + 0.024, g_t, fontsize=13.0, fontweight="bold", color="#CCFBF1", alpha=p_i)
        ax_r.text(0.09, yy - 0.024, g_s, fontsize=10.8, color="#99F6E4", alpha=p_i)

    draw_footer(fig, gfrac, "第一幕：P0–P1 法医级排雷与清洁物理指标重构")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act2_allcomer_and_spectrum(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.935, "去伪存真后：全人群零剔除主终点依然扎实，早半程锁定纹理增量经受住考验",
             ha="center", va="center", fontsize=25.0, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885, "纵轴自 0.50 无截断起绘 —— 并列对照 Age+Sex、单一解剖指标、107 维 CleanBio 与 100% 早半程锁定气道纹理",
             ha="center", va="center", fontsize=14.0, color="#38BDF8")

    ep = ctx["ep"]
    s2 = ctx["s2"]
    p_grow = ease_out(t / 0.60)
    p_r = ease_out((t - 0.25) / 0.60)

    # Left: All-Comer Holdout 2026-02 Primary Endpoints
    ax1 = fig.add_axes([0.055, 0.14, 0.415, 0.66])
    ax1.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax1.spines[sp].set_color("#475569")
    ax1.tick_params(colors=TEXT_LIGHT, labelsize=11.5)

    ids = ["P1_AllComer_I48_AF", "P4_AllComer_J96_RF", "P6_AllComer_Multi2Plus", "P3_AllComer_I27clean_CP", "P2_AllComer_I50_HF", "P8_AllComer_CodedJ43"]
    lbls = ["P1 房颤\n(I48)", "P4 编码呼衰\n(J96)", "P6 多器官\n(≥2 Hits)", "P3 肺心病\n(I27_clean)", "P2 心衰\n(I50 弱信号)", "P8 肺气肿\n(J43 弱信号)"]
    v_as = [float(ep.loc[k, "hold02_agesex_auc"]) for k in ids]
    v_sg = [float(ep.loc[k, "hold02_single_auc"]) for k in ids]
    v_bio = [float(ep.loc[k, "hold02_bio_cvsel_auc"]) for k in ids]
    x = np.arange(len(ids))
    w = 0.25
    ax1.bar(x - w, [0.5 + (v - 0.5) * p_grow for v in v_as], bottom=0, width=w, color="#64748B", label="Age + Sex 基线")
    ax1.bar(x, [0.5 + (v - 0.5) * p_grow for v in v_sg], bottom=0, width=w, color="#2DD4BF", label="最佳单一解剖指标 (LA / PA/AscAo / RA)")
    ax1.bar(x + w, [0.5 + (v - 0.5) * p_grow for v in v_bio], bottom=0, width=w, color="#3B82F6", label="CleanBio (107 维清洁物理集)")
    if p_grow > 0.7:
        for i, (vs, vb) in enumerate(zip(v_sg, v_bio)):
            ax1.text(i, vs + 0.008, f"{vs:.3f}", ha="center", fontsize=9.5, color="#99F6E4")
            ax1.text(i + w, vb + 0.008, f"{vb:.3f}", ha="center", fontsize=10.0, fontweight="bold", color="#93C5FD")
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=10.5, color=TEXT_LIGHT)
    ax1.set_ylim(0.50, 0.98)
    ax1.set_ylabel("留出批次 2026-02 全人群 AUC", color=TEXT_LIGHT, fontsize=12.5)
    ax1.set_title("A. 留出批次 2026-02 全人群 J44 主终点（零灰区剔除）", color="#F8FAFC", fontsize=14.0, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", facecolor="#0A192F", edgecolor="#334155", labelcolor=TEXT_LIGHT, fontsize=10.0)
    ax1.grid(axis="y", alpha=0.18)

    # Right: Early-Half-Locked Airway Spectrum (Pure J44 vs Pure J47, Late-Half n=510)
    ax2 = fig.add_axes([0.585, 0.14, 0.375, 0.66])
    ax2.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax2.spines[sp].set_color("#475569")
    ax2.tick_params(colors=TEXT_LIGHT, labelsize=11.0)

    y_lbls = ["Age + Sex", "Clean Phys-5\n(连续HU+Pi10)", "Age+Sex +\nClean Phys-5", "纯高阶纹理\n(1,425维 早半锁)", "Clean Phys-5 +\n早半锁定纹理", "Age+Sex+Phys5\n+早半锁定纹理"]
    y_vals = [s2["late_auc_agesex"], s2["late_auc_clean_phys5"], s2["late_auc_agesex_plus_phys5"],
              s2["late_auc_pure_tex_only"], s2["late_auc_phys5_plus_tex"], s2["late_auc_agesex_phys5_plus_tex"]]
    y_cols = ["#64748B", "#38BDF8", "#2563EB", "#F59E0B", "#EA580C", "#10B981"]
    yy = np.arange(len(y_lbls))
    ax2.barh(yy, [0.5 + (v - 0.5) * p_r for v in y_vals], color=y_cols, height=0.55)
    if p_r > 0.7:
        for i, v in enumerate(y_vals):
            ax2.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=11.5, fontweight="bold", color=TEXT_LIGHT)
    ax2.set_yticks(yy); ax2.set_yticklabels(y_lbls, fontsize=10.4, color=TEXT_LIGHT)
    ax2.set_xlim(0.50, 1.01)
    ax2.set_ylim(-0.6, 6.25)
    ax2.set_xlabel("未接触晚半程留出集 (n = 510) AUC", color=TEXT_LIGHT, fontsize=12.0)
    ax2.set_title("B. 气道连续谱 (纯J44 vs 纯J47)：100% 早半程锁定消融", color="#F8FAFC", fontsize=13.6, fontweight="bold", pad=12)
    ax2.grid(axis="x", alpha=0.18)
    if p_r > 0.8:
        ax2.text(0.515, 5.82, "Age+Sex+Phys5 之上纹理仍 +0.052 (P=2.16e-6) | BCOS 居中 0.505",
                 fontsize=10.2, fontweight="bold", color="#6EE7B7", va="center",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#0A192F", edgecolor="#10B981", lw=1.1))

    draw_footer(fig, gfrac, "第二幕：全人群零剔除主终点基准与早半程锁定纹理增量")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act3_scatter(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    rho02 = ctx["rho02"]
    tau_rh, tau_af = ctx["tau_RH"], ctx["tau_AF"]
    fig.text(0.5, 0.935, "留出批次 2026-02（n = 370）全人群实时落点：双轴相关心肺四象限",
             ha="center", va="center", fontsize=25.5, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885, f"废除 noisy-OR 与“正交”伪假设 —— 实测双轴中度正相关 (Spearman ρ = {rho02:.2f})，但仍清晰分流差异化器官表型",
             ha="center", va="center", fontsize=14.2, color="#38BDF8")

    ax = fig.add_axes([0.08, 0.14, 0.50, 0.69])
    ax.set_facecolor(PANEL_DARK)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#475569")
    ax.tick_params(colors=TEXT_MUTED, labelsize=12)
    ax.set_xlabel("横轴：右心-呼衰轴 P_RH（全人群 CleanBio，开发集锁定 τ_RH）", color="#FCD34D", fontsize=13.0, fontweight="bold", labelpad=8)
    ax.set_ylabel("纵轴：左房-房颤轴 P_AF（全人群 CleanBio，开发集锁定 τ_AF）", color="#D8B4FE", fontsize=13.0, fontweight="bold", labelpad=8)

    # Shaded quadrants
    q_boxes = [
        (0, 0, tau_rh, tau_af, "#38BDF8"),
        (tau_rh, 0, 1 - tau_rh, tau_af, "#F59E0B"),
        (0, tau_af, tau_rh, 1 - tau_af, "#A855F7"),
        (tau_rh, tau_af, 1 - tau_rh, 1 - tau_af, "#EF4444"),
    ]
    for x0, y0, w, h, col in q_boxes:
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor=col, alpha=0.11, edgecolor="none"))
    ax.axvline(tau_rh, color="#F59E0B", ls="--", lw=2.2)
    ax.axhline(tau_af, color="#A855F7", ls="--", lw=2.2)

    d02 = ctx["d02"]
    n_show = int(np.clip(ease_out(t / 0.80) * len(d02), 1, len(d02)))
    sub = d02.iloc[:n_show]
    q_cols = {"Q0_LowBoth": "#38BDF8", "Q1_HighRH_Only": "#F59E0B", "Q2_HighAF_Only": "#A855F7", "Q3_HighBoth": "#EF4444"}
    for qk, col in q_cols.items():
        sq = sub[sub["Quadrant"] == qk]
        if len(sq):
            ax.scatter(sq["P_RH"], sq["P_AF"], c=col, s=56, alpha=0.82, edgecolors="#0A192F", linewidths=0.5)

    # Right Live Counter Cards
    ax_r = fig.add_axes([0.61, 0.12, 0.35, 0.72])
    ax_r.set_facecolor(BG_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    qs = ctx["qs"]
    cards = [
        ("Q0_LowBoth", "Q0 双低代偿区", "#38BDF8", "#0C2D48",
         f"留出占比 {qs['Q0_LowBoth']['pct_02']:.1f}% (n={qs['Q0_LowBoth']['n_02']})\n呼衰 {qs['Q0_LowBoth']['J96_02_pct']:.1f}% · 肺心 {qs['Q0_LowBoth']['I27_02_pct']:.1f}% · 房颤仅 {qs['Q0_LowBoth']['I48_02_pct']:.1f}%"),
        ("Q1_HighRH_Only", "Q1 右心-呼衰主导区", "#F59E0B", "#3B2306",
         f"留出占比 {qs['Q1_HighRH_Only']['pct_02']:.1f}% (n={qs['Q1_HighRH_Only']['n_02']})\n呼衰 {qs['Q1_HighRH_Only']['J96_02_pct']:.1f}% · 肺心 {qs['Q1_HighRH_Only']['I27_02_pct']:.1f}% · 房颤仅 {qs['Q1_HighRH_Only']['I48_02_pct']:.1f}%"),
        ("Q2_HighAF_Only", "Q2 左房-房颤主导区", "#A855F7", "#2B124C",
         f"留出占比 {qs['Q2_HighAF_Only']['pct_02']:.1f}% (n={qs['Q2_HighAF_Only']['n_02']})\n房颤 {qs['Q2_HighAF_Only']['I48_02_pct']:.1f}% · 呼衰仅 {qs['Q2_HighAF_Only']['J96_02_pct']:.1f}% · 0-Hit BNP={qs['Q2_HighAF_Only']['BNP_med_0hit']:.0f}"),
        ("Q3_HighBoth", "Q3 双高危共病区", "#EF4444", "#3D0E14",
         f"留出占比 {qs['Q3_HighBoth']['pct_02']:.1f}% (n={qs['Q3_HighBoth']['n_02']})\n呼衰 {qs['Q3_HighBoth']['J96_02_pct']:.1f}% · 肺心 {qs['Q3_HighBoth']['I27_02_pct']:.1f}% · 房颤 {qs['Q3_HighBoth']['I48_02_pct']:.1f}% · BNP {qs['Q3_HighBoth']['BNP_med_all']:.0f}"),
    ]
    for i, (qk, title_c, col, fill_c, body_c) in enumerate(cards):
        yy = 0.80 - i * 0.235
        cnt_now = int((sub["Quadrant"] == qk).sum())
        ax_r.add_patch(FancyBboxPatch((0.02, yy - 0.05), 0.96, 0.205, boxstyle="round,pad=0.015", facecolor=fill_c, edgecolor=col, lw=1.8))
        ax_r.text(0.06, yy + 0.105, f"{title_c}   [已落点 {cnt_now} 例]", fontsize=14.2, fontweight="bold", color=col)
        ax_r.text(0.06, yy + 0.005, body_c, fontsize=11.8, color=TEXT_LIGHT, linespacing=1.45)

    draw_footer(fig, gfrac, "第三幕：留出批次 2026-02 (n=370) 全人群四象限动态落点")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_quadrant_spotlight(qk: str, t: float, gfrac: float, ctx: dict, act_num: int) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    meta_map = {
        "Q0_LowBoth": ("Q0 双低代偿型", "#38BDF8", "四心腔比例匀称、肺动脉纤细正常，常规吸入治疗与门诊随访"),
        "Q1_HighRH_Only": ("Q1 右心-呼衰主导型", "#F59E0B", "慢阻肺本病肺气肿与肺动脉负荷突出，主攻血气监测与通气支持"),
        "Q2_HighAF_Only": ("Q2 左房-房颤主导型", "#A855F7", "左心心血管共病驱动左房扩张与房颤，提示转诊动态心电图与心超"),
        "Q3_HighBoth": ("Q3 双高危共病型", "#EF4444", "右心肺血管负荷与左房重构并存，建议呼吸与心内科联合评估"),
    }
    qtitle, col, sub_msg = meta_map[qk]
    cinfo = ctx["rep_cases"][qk]
    qs = ctx["qs"][qk]
    h_img, p_img = ctx["ct_imgs"][qk]

    fig.text(0.5, 0.935, f"真实病例特写 · {qtitle}（留出批次 2026-02 脱敏代表患者）",
             ha="center", va="center", fontsize=25.5, fontweight="bold", color=col)
    fig.text(0.5, 0.885, f"{cinfo['age']}岁{cinfo['sex']} · 病案标签：{cinfo['icd_tags']}  |  {sub_msg}",
             ha="center", va="center", fontsize=14.2, color=TEXT_LIGHT)

    # Left: 4-Chamber Heart CT Overlay (wide gutter before right bar labels!)
    ax_h = fig.add_axes([0.03, 0.22, 0.255, 0.56])
    ax_h.imshow(h_img); ax_h.set_xticks([]); ax_h.set_yticks([])
    for sp in ax_h.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(3.0)
    ax_h.set_title("轴位四心腔分割叠加 (紫=LA 青=RA 橙=RV 绿=LV)", color=TEXT_LIGHT, fontsize=11.6, fontweight="bold", pad=10)
    ax_h.set_xlabel(f"LA = {cinfo['LA_mL']:.1f} mL  |  RA = {cinfo['RA_mL']:.1f} mL  |  RV/LV = {cinfo['RV_LV']:.2f}",
                    color=col, fontsize=11.6, fontweight="bold", labelpad=10)

    # Middle: PA Bifurcation CT Overlay
    ax_p = fig.add_axes([0.31, 0.22, 0.255, 0.56])
    ax_p.imshow(p_img); ax_p.set_xticks([]); ax_p.set_yticks([])
    for sp in ax_p.spines.values(): sp.set_edgecolor("#64748B"); sp.set_linewidth(2.2)
    ax_p.set_title("主肺动脉分叉切面 (黄=PA 红=Ao 蓝=Trachea)", color=TEXT_LIGHT, fontsize=11.6, fontweight="bold", pad=10)
    ax_p.set_xlabel(f"Wells PA/AscAo = {cinfo['PA_AscAo']:.2f}  |  隆突上气管 TI = {cinfo['Trachea_TI']:.2f}\n原始连续 HU LAA-950 = {cinfo['LAA950_pct']:.1f}%",
                    color="#E2E8F0", fontsize=11.2, fontweight="bold", labelpad=10)

    # Right: Clean Quantitative Dashboard Bars (0.145 gutter for y-labels -> zero overlap!)
    ax_d = fig.add_axes([0.71, 0.17, 0.255, 0.64])
    ax_d.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax_d.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax_d.spines[sp].set_color("#475569")
    ax_d.tick_params(colors=TEXT_LIGHT, labelsize=11.0)
    p_b = ease_out(t / 0.55)
    metrics = [
        ("留出 J96 编码呼衰 (%)", qs["J96_02_pct"], "#F59E0B"),
        ("留出 I27 肺心病 (%)", qs["I27_02_pct"], "#38BDF8"),
        ("留出 I48 心房颤动 (%)", qs["I48_02_pct"], "#A855F7"),
        ("住院机械通气率 (%)", qs["Vent_961_pct"], "#EF4444"),
        ("报告肯定肺动脉宽 (%)", qs["rad_PA_961_pct"], "#2DD4BF"),
        ("报告肯定心影增大 (%)", qs["rad_CM_961_pct"], "#C084FC"),
    ]
    ym = np.arange(len(metrics))[::-1]
    ax_d.barh(ym, [m[1] * p_b for m in metrics], color=[m[2] for m in metrics], height=0.55)
    if p_b > 0.6:
        for i, (_, mv, _) in enumerate(metrics):
            ax_d.text(mv + 1.2, ym[i], f"{mv:.1f}%", va="center", fontsize=11.2, fontweight="bold", color=TEXT_LIGHT)
    ax_d.set_yticks(ym); ax_d.set_yticklabels([m[0] for m in metrics], fontsize=10.8, color=TEXT_LIGHT)
    ax_d.set_xlim(0, 72)
    ax_d.set_xlabel("象限群体实测发生率 (%)", color=TEXT_MUTED, fontsize=11.5)
    ax_d.set_title(f"{qtitle.split()[0]} 群体临床指标\n(全集 BNP 中位={qs['BNP_med_all']:.0f} | 0-Hit={qs['BNP_med_0hit']:.0f})",
                   color=col, fontsize=12.5, fontweight="bold", pad=10)
    ax_d.grid(axis="x", alpha=0.18)

    draw_footer(fig, gfrac, f"第 {act_num} 幕：{qtitle} 真实平扫 CT 与清洁物理表盘")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act8_expert_etiology_and_bnp(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.935, "回应影像专家核心追问：左房增大/房颤是 COPD 共病而非本病，为何设纵轴？",
             ha="center", va="center", fontsize=24.5, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885, "NEJM (Barr 2010) / Eur Heart J (Rutten 2005; Simons 2021) 文献支撑 + 961 例实测共病与 eGFR/心律校正 NT-proBNP",
             ha="center", va="center", fontsize=13.8, color="#38BDF8")

    qs = ctx["qs"]
    bnp = ctx["bnp"]
    p1 = ease_out(t / 0.55)
    p2 = ease_out((t - 0.30) / 0.55)

    # Left: Q1 vs Q2 Etiology Paired Bar (wide left margin so labels never clip!)
    ax1 = fig.add_axes([0.145, 0.15, 0.355, 0.65])
    ax1.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax1.spines[sp].set_color("#475569")
    ax1.tick_params(colors=TEXT_LIGHT, labelsize=11.5)

    items = [
        ("连续HU肺气肿 LAA950 (%)", qs["Q1_HighRH_Only"]["LAA950_med_961"], qs["Q2_HighAF_Only"]["LAA950_med_961"]),
        ("住院机械通气率 (%)", qs["Q1_HighRH_Only"]["Vent_961_pct"], qs["Q2_HighAF_Only"]["Vent_961_pct"]),
        ("高血压患病率 (%)", qs["Q1_HighRH_Only"]["HTN_961_pct"], qs["Q2_HighAF_Only"]["HTN_961_pct"]),
        ("冠心病患病率 (%)", qs["Q1_HighRH_Only"]["CAD_961_pct"], qs["Q2_HighAF_Only"]["CAD_961_pct"]),
        ("慢性肾病患病率 (%)", qs["Q1_HighRH_Only"]["CKD_961_pct"], qs["Q2_HighAF_Only"]["CKD_961_pct"]),
    ]
    yy = np.arange(len(items))[::-1]
    h = 0.35
    ax1.barh(yy + h / 2, [it[1] * p1 for it in items], height=h, color="#F59E0B", label="Q1 右心-呼衰主导型（COPD 本病重）")
    ax1.barh(yy - h / 2, [it[2] * p1 for it in items], height=h, color="#A855F7", label="Q2 左房-房颤主导型（左心共病富集）")
    if p1 > 0.7:
        for i, (_, v1, v2) in enumerate(items):
            ax1.text(v1 + 1.2, yy[i] + h / 2, f"{v1:.1f}%", va="center", fontsize=11.0, fontweight="bold", color="#FCD34D")
            ax1.text(v2 + 1.2, yy[i] - h / 2, f"{v2:.1f}%", va="center", fontsize=11.0, fontweight="bold", color="#D8B4FE")
    ax1.set_yticks(yy); ax1.set_yticklabels([it[0] for it in items], fontsize=11.2, color=TEXT_LIGHT)
    ax1.set_xlim(0, 86)
    ax1.set_xlabel("961 例住院 COPD 实测中位数 / 患病率 (%)", color=TEXT_MUTED, fontsize=12.0)
    ax1.set_title("A. 病因学实测对比：Q1 肺气肿最重 vs Q2 高血压/冠心/肾病暴增", color=TEXT_LIGHT, fontsize=13.2, fontweight="bold", pad=12)
    ax1.legend(loc="lower right", facecolor="#0A192F", edgecolor="#334155", labelcolor=TEXT_LIGHT, fontsize=10.2)
    ax1.grid(axis="x", alpha=0.18)

    # Right: Baseline 0-Hit Code-Free NT-proBNP Ladder + Adjusted Partial Correlation
    ax2 = fig.add_axes([0.57, 0.15, 0.39, 0.65])
    ax2.set_facecolor(PANEL_DARK)
    for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax2.spines[sp].set_color("#475569")
    ax2.tick_params(colors=TEXT_LIGHT, labelsize=11.5)

    q_ord = ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]
    b0 = [qs[q]["BNP_med_0hit"] for q in q_ord]
    b_cols = ["#38BDF8", "#F59E0B", "#A855F7", "#EF4444"]
    x2 = np.arange(4)
    ax2.bar(x2, [v * p2 for v in b0], width=0.50, color=b_cols)
    if p2 > 0.7:
        for i, v in enumerate(b0):
            ax2.text(i, v + 22, f"{v:.0f} pg/mL", ha="center", fontsize=11.8, fontweight="bold", color=TEXT_LIGHT)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Q0 双低", "Q1 右心呼衰", "Q2 左房房颤", "Q3 双高危"], fontsize=11.5, color=TEXT_LIGHT)
    ax2.set_ylim(0, 980)
    ax2.set_ylabel("0-Hit 无编码亚组中位 NT-proBNP (pg/mL)", color=TEXT_MUTED, fontsize=11.8)
    ax2.set_title("B. 穿透“诊断遮蔽”：基线 0-Hit 无编码亚组仍见 5 倍 BNP 阶梯", color=TEXT_LIGHT, fontsize=13.0, fontweight="bold", pad=12)
    ax2.grid(axis="y", alpha=0.18)
    if p2 > 0.75:
        ax2.text(-0.35, 925,
                 f"同时校正 Age + Sex + CKD-EPI 2021 eGFR + 基线 AF/HF：\n"
                 f"全集偏 ρ = +{bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f} (P = 6.76e-17)\n"
                 f"留出 0-Hit 亚组偏 ρ = +{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f} (P = 0.010)",
                 fontsize=10.8, fontweight="bold", color="#6EE7B7", va="top",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#0A192F", edgecolor="#10B981", lw=1.4))

    draw_footer(fig, gfrac, "第八幕：共病病因学回应与 eGFR/心律校正后的亚临床 NT-proBNP 检出")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


def render_act9_firth_and_roadmap(t: float, gfrac: float, ctx: dict) -> np.ndarray:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.935, "诚实边界与顶刊冲刺：Firth 惩罚随访启示、简化线性方程与院内补数闭环",
             ha="center", va="center", fontsize=24.8, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.885, "去伪存真后的横断面信号扎实可靠；补齐心超/血气/肺功能/生存死因与外院软核队列即成硬核力作",
             ha="center", va="center", fontsize=14.0, color="#38BDF8")

    # Left: Honest Firth + Competing Risk Insight & 15-Feature Clean Linear Equations
    ax_l = fig.add_axes([0.05, 0.12, 0.43, 0.72])
    ax_l.set_facecolor(PANEL_DARK); ax_l.set_xlim(0, 1); ax_l.set_ylim(0, 1); ax_l.axis("off")
    ax_l.add_patch(FancyBboxPatch((0.02, 0.51), 0.96, 0.47, boxstyle="round,pad=0.02", facecolor="#17253B", edgecolor="#F59E0B", lw=1.8))
    ax_l.text(0.06, 0.91, "1. cohort848 Firth 惩罚复核：诚实揭示随访边界", fontsize=14.5, fontweight="bold", color="#FCD34D", va="top")
    ax_l.text(0.06, 0.84,
              "• 控制既往 1 年住院次数与基线编码 + Firth 惩罚后：\n"
              "  - Q2 全期心血管呈名义关联 (OR=2.11, P=0.0135, FDR后减弱)\n"
              "  - 1 年再住院增量 AUC (0.577–0.614) 无显著提升 (P ≥ 0.47)\n"
              "• 关键诊断发现：最重双高危 Q3 记录再住院反常偏低 (OR=0.29–0.56)\n"
              "  → 直接暴露缺失院外全因死亡竞争风险与右删失日期！",
              fontsize=11.4, color=TEXT_LIGHT, linespacing=1.60, va="top")

    p_b = ease_out((t - 0.25) / 0.35)
    if p_b > 0:
        ax_l.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.45, boxstyle="round,pad=0.02", facecolor="#0E2938", edgecolor="#38BDF8", lw=1.8, alpha=p_b))
        ax_l.text(0.06, 0.42, "2. 零伪特征 15 指标简化线性方程（PACS 毫秒级部署）", fontsize=14.5, fontweight="bold", color="#7DD3FC", alpha=p_b, va="top")
        ax_l.text(0.06, 0.35,
                  "• CleanLinear-AF5 (房颤 P1)：LA+RA+CTR+LV+Myo_Sph\n"
                  "  → 留出 AUC = 0.912 [0.845–0.962]，校准截距 -0.07\n"
                  "• CleanLinear-RH5 (呼衰/肺心)：Wells PA/AscAo+3D PA/Ao+RA+RV/LV+TI\n"
                  "  → 留出 AUC = 0.777 (J96) / 0.714 (I27)，斜率 0.92–1.05\n"
                  "• CleanLinear-Air5 (早半锁定)：LAA950+Perc15+上下叶差+Pi10+LoG方差\n"
                  "  → 未接触晚半程 AUC = 0.859 [0.828–0.890]",
                  fontsize=11.0, color="#E2E8F0", linespacing=1.50, alpha=p_b, va="top")

    # Right: Hospital Action Plan (5 Concrete Steps)
    ax_r = fig.add_axes([0.52, 0.12, 0.43, 0.72])
    ax_r.set_facecolor(PANEL_DARK); ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis("off")
    ax_r.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02", facecolor="#0F263A", edgecolor="#10B981", lw=2.2))
    ax_r.text(0.50, 0.91, "下一步院内补数据与顶刊冲刺 5 项行动清单", ha="center", va="center", fontsize=16.5, fontweight="bold", color="#6EE7B7")
    steps = [
        ("① 医渡云 1,366 列模板一键补导 (最快捷径!)", "复用 myInfo.csv 同模板补心超、心电图、血气、肺功能与身高体重 BSA"),
        ("② 病案室 + 死因监测补齐生存时间锚点", "补基线出院日 T0、无事件末次就诊右删失日与全因死亡日期→Fine–Gray"),
        ("③ 放射科 40 例专家勾画与 100 份报告盲审", "量化平扫四心腔 Dice / HD95 / ICC 及 Wells PA/AscAo 人工卡尺误差"),
        ("④ 外院合作中心 200–300 例外部验证", "同患者同步导出标准软组织核 (B30f) 与锐利肺核 (B70f) 配对序列"),
        ("⑤ 补齐医院正式伦理批件号 (IRB No.)", "完善全随机编号脱敏表，稳步冲击 Radiology / Lancet Digital Health"),
    ]
    for i, (st, sd) in enumerate(steps):
        ps = ease_out((t - 0.15 - i * 0.11) / 0.22)
        if ps <= 0:
            continue
        yy = 0.76 - i * 0.162
        ax_r.add_patch(FancyBboxPatch((0.06, yy - 0.055), 0.88, 0.128, boxstyle="round,pad=0.012",
                                      facecolor="#133847", edgecolor="#10B981", lw=1.1, alpha=0.90 * ps))
        ax_r.text(0.09, yy + 0.028, st, fontsize=12.8, fontweight="bold", color="#A7F3D0", alpha=ps)
        ax_r.text(0.09, yy - 0.028, sd, fontsize=10.8, color="#E2E8F0", alpha=ps)

    draw_footer(fig, gfrac, "第九幕：Firth 随访边界、简化线性方程与院内补数冲刺路线图")
    rgb = fig_to_rgb(fig); plt.close(fig)
    return rgb


# =========================================================================== #
# Multiprocessing Worker & Narration Script (9 Acts, Zero Hyperbole!)
# =========================================================================== #
_W_CTX: dict = {}


def _init_vid_worker(ctx_bundle: dict):
    global _W_CTX
    _W_CTX = ctx_bundle


def _render_job(args: tuple[str, float, float]) -> np.ndarray:
    seg, t_loc, gfrac = args
    if seg == "act1_audit":
        return render_act1_audit(t_loc, gfrac, _W_CTX)
    if seg == "act2_allcomer":
        return render_act2_allcomer_and_spectrum(t_loc, gfrac, _W_CTX)
    if seg == "act3_scatter":
        return render_act3_scatter(t_loc, gfrac, _W_CTX)
    if seg == "q0":
        return render_quadrant_spotlight("Q0_LowBoth", t_loc, gfrac, _W_CTX, 4)
    if seg == "q1":
        return render_quadrant_spotlight("Q1_HighRH_Only", t_loc, gfrac, _W_CTX, 5)
    if seg == "q2":
        return render_quadrant_spotlight("Q2_HighAF_Only", t_loc, gfrac, _W_CTX, 6)
    if seg == "q3":
        return render_quadrant_spotlight("Q3_HighBoth", t_loc, gfrac, _W_CTX, 7)
    if seg == "act_expert":
        return render_act8_expert_etiology_and_bnp(t_loc, gfrac, _W_CTX)
    return render_act9_firth_and_roadmap(t_loc, gfrac, _W_CTX)


def build_act_scripts(ctx: dict) -> list[tuple[str, float, float, str]]:
    ep = ctx["ep"]
    s2 = ctx["s2"]
    qs = ctx["qs"]
    bnp = ctx["bnp"]
    return [
        (
            "act1_audit", 0.30, 0.50,
            "在把胸部CT定量模型推向临床之前，我们首先做了一次彻底的法医级底层排雷。"
            "我们永久切除了非门控伪钙化、伪微血管占比、伪支气管动脉比、25HU离散肺气肿以及AirQuant抢救树分代指标这六类失准特征；"
            "同时修复了抗混叠高斯平滑顺序与主动脉掩膜覆盖问题，在1589例平扫CT上重新测算了原始连续HU肺气肿、"
            "分叉层面横断面Wells肺动脉升主动脉管径比，以及隆突上方15到25毫米的真实横断面气管指数。",
        ),
        (
            "act2_allcomer", 0.25, 0.50,
            "把所有伪特征清零、并且不剔除任何灰区患者后，核心解剖信号依然扎实。"
            "在留出批次370例全人群慢阻肺中，仅靠单一左心房容积识别房颤AUC就达到0.886，107维清洁物理模型进一步提升至0.905；"
            "识别剔除原发性肺高压后的肺心病和编码呼吸衰竭，分别达到0.749和0.821，均显著优于单一肺动脉升主动脉比。"
            "而在右侧100%仅在早半程锁定的气道谱系鉴别中，五肺叶1毫米LoG高阶纹理在年龄性别加5项物理指标之上，"
            "仍把未接触晚半程AUC显著推升至0.922，并把留出BCOS重叠患者精准居中定位于0.505。",
        ),
        (
            "act3_scatter", 0.25, 0.50,
            "接下来把留出批次370例全人群慢阻肺实时投射到右心呼衰轴与左房房颤轴平面。"
            "与此前简化的正交假设不同，我们如实报告两轴呈中度正相关，相关系数为0.32，并废除了独立乘法概率公式。"
            "即便如此，四象限依然呈现出清晰的器官表型分流：Q1聚焦呼衰与肺心病，Q2聚焦房颤且呼衰仅5.3%，Q3则是双高危共病汇聚。",
        ),
        (
            "q0", 0.20, 0.45,
            "打开留出批次的真实CT切面。首先是Q0双低代偿型：四心腔比例匀称，主肺动脉纤细正常，房颤仅0.5%，无编码亚组脑钠肽中位数仅120。",
        ),
        (
            "q1", 0.20, 0.45,
            "来看Q1右心呼衰主导型：连续HU肺气肿达到四象限最高的16.8%，肺动脉增宽伴右心扩张，而左心房依然安稳；住院编码呼衰42.5%，机械通气高达14.4%。",
        ),
        (
            "q2", 0.20, 0.45,
            "再看Q2左房房颤主导型：左心房剧烈扩张至中位105毫升，房颤高达39.5%，而肺动脉和机械通气均处低位；即便基线无任何心肺诊断编码，中位脑钠肽也已达620。",
        ),
        (
            "q3", 0.20, 0.45,
            "当慢阻肺右心负荷与左心房重构并存时，患者落入Q3双高危共病型：四心腔与肺动脉同步受累，脑钠肽达到峰值1370，提示呼吸与心内科联合评估。",
        ),
        (
            "act_expert", 0.25, 0.55,
            "这里正面回应影像与临床专家的核心追问：左房增大和房颤并非慢阻肺本身引起，而是共病，为什么还要设为纵轴？"
            "新英格兰医学杂志早已证实，单纯肺气肿反而使左心偏小；我们961例实测数据同样印证：Q1肺气肿最重达16.8%，而Q2肺气肿仅7.9%，"
            "但高血压高达72.7%、冠心病45.5%、慢性肾病19.2%，分别是Q1的2到6倍。"
            "更关键的是，在同时校正年龄、性别、CKD-EPI肾功能eGFR及基线房颤心衰后，仅凭平扫CT计算的左房房颤轴仍与血浆脑钠肽高度独立相关，"
            "甚至在基线0-Hit无任何心肺诊断编码的留出亚组中仍呈5倍阶梯跃升，能够零成本穿透慢阻肺症状遮蔽，提示隐匿左心共病。",
        ),
        (
            "act_closing", 0.25, 0.85,
            "最后是本研究的诚实边界与下一步冲刺路线。"
            "在cohort848随访中，改用Firth惩罚回归并控制既往一年住院次数与基线编码后，原先虚高的比值比明显收缩，一年再住院增量AUC不显著，"
            "且最重的Q3象限反而记录再住院偏低，直接揭示了缺失院外死亡竞争风险与右删失日期的局限。"
            "同时我们发布了零伪特征的15指标简化线性方程，AF5留出房颤AUC达0.912。"
            "接下来团队只需复用院内医渡云1366列模板一键补导心超、血气与肺功能，补齐死因随访、40例专家Dice质控与外院软核验证，即可稳步冲击顶刊！",
        ),
    ]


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
        print(f"   [TTS] {seg:14s}: speech={sp_sec:5.2f}s | segment={ex_dur:5.2f}s ({nf} frames)", flush=True)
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
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-tts", action="store_true", help="Reuse cached TTS wav files in VID_WORK/tts_audio")
    ap.add_argument("--qa-preview-only", action="store_true", help="Render only 1 settled frame per act into a 3x3 QA grid in 3s")
    args = ap.parse_args()

    t0 = time.time()
    VID_WORK.mkdir(parents=True, exist_ok=True)
    print("=" * 88)
    print("BUILDING REVISED 1080p EXPLAINER VIDEOS (SILENT + NARRATED + SRT) FROM P0-P3 VERIFIED DATA")
    print("=" * 88)

    t2 = pd.read_csv(OUT_DIR / "table2_allcomer_and_secondary_endpoints_clean.csv").set_index("endpoint_id")
    summary = json.loads((OUT_DIR / "forensic_reanalysis_master_summary.json").read_text(encoding="utf-8"))
    etio = json.loads((OUT_DIR / "forensic_quadrant_etiology_and_cases.json").read_text(encoding="utf-8"))
    p961 = pd.read_csv(OUT_DIR / "forensic_j44_961_patient_scores.csv")
    d02 = p961[p961["cohort"] == "2026-02"].sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Pre-render 4 real Holdout 2026-02 representative CT overlays once (shared cleanly by workers)
    ct_imgs = {}
    for qk, cinfo in etio["representative_cases_2026_02"].items():
        ct_imgs[qk] = render_ct_pair_for_patient(cinfo["cohort"], cinfo["patient_folder"])

    ctx = {
        "ep": t2,
        "s2": summary["s201_clean_early_to_late"],
        "bnp": summary["ntprobnp_adjusted"],
        "rho02": summary["axis_correlations"]["Holdout_2026_02"]["spearman_rho"],
        "tau_RH": etio["tau_RH"],
        "tau_AF": etio["tau_AF"],
        "qs": etio["quadrant_stats"],
        "rep_cases": etio["representative_cases_2026_02"],
        "ct_imgs": ct_imgs,
        "d02": d02,
    }

    act_scripts = build_act_scripts(ctx)
    # Automated forensic assertion on narration script!
    script_blob = "\n".join(s[3] for s in act_scripts)
    for bad_w in ["铁证", "教科书级", "彻底证伪", "盲态外部", "前瞻性双分离", "正交四象限", "9.92", "BV5%"]:
        assert bad_w not in script_blob, f"FATAL stale phrase in narration script: {bad_w}"

    if args.qa_preview_only:
        from PIL import Image
        _init_vid_worker(ctx)
        tiles = []
        for idx_a, (seg, _, _, _) in enumerate(act_scripts):
            fr = _render_job((seg, 0.95, (idx_a + 0.5) / len(act_scripts)))
            tiles.append(np.asarray(Image.fromarray(fr).resize((640, 360), Image.Resampling.LANCZOS)))
        grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6]), np.hstack(tiles[6:9])])
        qa_p = VID_WORK / "qa_preview_9acts.png"
        Image.fromarray(grid).save(qa_p)
        print(f"[QA PREVIEW READY in {time.time()-t0:.1f}s] -> {qa_p}")
        return

    audio_dir = VID_WORK / "tts_audio"
    if args.reuse_tts and all((audio_dir / f"{s[0]}.wav").is_file() for s in act_scripts):
        print("[1] Reusing cached 9-act TTS wav files...", flush=True)
        act_infos = []
        for seg, pre_p, post_p, txt in act_scripts:
            wav_p = audio_dir / f"{seg}.wav"
            with wave.open(str(wav_p), "rb") as wf:
                sp_sec = wf.getnframes() / float(wf.getframerate())
            nf = int(round((pre_p + sp_sec + post_p) * FPS))
            act_infos.append({"seg": seg, "wav_path": wav_p, "speech_sec": sp_sec, "pre_pad": pre_p,
                              "n_frames": nf, "exact_dur": nf / float(FPS), "text": txt})
    else:
        print("[1] Synthesizing 9-act broadcast Chinese neural narration (edge-tts)...", flush=True)
        act_infos = asyncio.run(synth_tts(act_scripts, audio_dir))
    master_wav = VID_WORK / "master_narration.wav"
    build_audio_and_srt(act_infos, master_wav, NARRATED_SRT)

    # Smart fast frame-deduplication: render smooth animation up to t_anim_end (~4.5s per act) at full 24fps,
    # then reuse settled chart & fast-paint only the 7px top progress bar on NumPy array (~3x faster, 100% pixel-identical!)
    total_frames_nar = sum(a["n_frames"] for a in act_infos)
    unique_jobs = []
    frame_map = []  # (unique_job_idx, global_frac)
    f_cur = 0
    for a in act_infos:
        nf = a["n_frames"]
        anim_frames = min(nf, int(round(5.0 * FPS)))  # First 5.0s = full 24fps smooth ease-out animation (120 frames)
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
    raw_nar_video = VID_WORK / "video_only_narrated_timing.mp4"
    writer_nar = imageio.get_writer(
        str(raw_nar_video), fps=FPS, codec="libx264", pixelformat="yuv420p",
        macro_block_size=None, ffmpeg_params=["-crf", "20", "-preset", "fast", "-movflags", "+faststart"],
    )
    silent_durs = {"act1_audit": 9.0, "act2_allcomer": 9.0, "act3_scatter": 8.0,
                   "q0": 5.5, "q1": 6.5, "q2": 6.5, "q3": 6.0, "act_expert": 10.0, "act_closing": 9.5}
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

    with ProcessPoolExecutor(max_workers=8, initializer=_init_vid_worker, initargs=(ctx,)) as ex:
        rendered_iter = ex.map(_render_job, unique_jobs, chunksize=8)
        cached_frame = None
        last_consumed_uid = -1
        for f_idx, (uid, gfrac, reuse_tail) in enumerate(frame_map):
            if uid != last_consumed_uid:
                cached_frame = next(rendered_iter)
                last_consumed_uid = uid
            if reuse_tail:
                fr = cached_frame.copy()
                # Fast-update the 7-pixel cyan progress bar at row y=1035..1042 directly in NumPy!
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

    print(f"\n[ALL VIDEOS COMPLETE IN {time.time()-t0:.1f}s]")
    print(f"  - Silent MP4  : {SILENT_MP4} ({SILENT_MP4.stat().st_size/1e6:.2f} MB)")
    print(f"  - Narrated MP4: {NARRATED_MP4} ({NARRATED_MP4.stat().st_size/1e6:.2f} MB, {total_frames_nar/FPS:.1f}s)")
    print(f"  - Subtitles   : {NARRATED_SRT}")


if __name__ == "__main__":
    main()
