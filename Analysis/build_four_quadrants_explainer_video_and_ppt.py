#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单次平扫胸部 CT「一扫三维 · 二维正交心肺四象限」（Q0 / Q1 / Q2 / Q3）直观可视化解释器：
一键生成 1080p 高清动态科普/汇报动画视频 (.mp4) + 9 页专题图解 PPT (.pptx)
(build_four_quadrants_explainer_video_and_ppt.py)
==========================================================================
使用真实盲态外部验证队列 2026-02 (N=370) 患者散点、4 例代表患者真实 1×1×1mm³ 胸部 CT
四心腔/肺动脉 16 靶区分割叠加图，以及经原始 DICOM 零错连核验的 NT-proBNP、住院机械通气、
放射科盲态报告、共病病因学与前瞻性纵向双分离数据，直观演示：
  Act 1 (0–8s)  : 为什么需要二维坐标？右心–呼衰轴 (P_RH) × 左房–房颤轴 (P_AF) 切出四个房间
  Act 2 (8–15s) : 盲态外部队列 370 例 COPD 全员零剔除实时落点动画
  Act 3 (15–41s): Q0 → Q1 → Q2 → Q3 逐一特写（真实 CT 四心腔+肺动脉切面 × 临床仪表盘）
  Act 4 (41–50s): Q1 vs Q2 双向双分离镜像蝴蝶对比动画（呼衰/通气 vs 房颤/NT-proBNP/未来心血管）
  Act 5 (50–60s): 影像专家核心追问与共病病因学揭秘（NEJM/EHJ 顶刊证据 + 961 例肺气肿与共病实测对比）
  Act 6 (60–66s): 一张图带走 —— 临床床旁四象限 2×2 精准分诊行动地图
"""

from __future__ import annotations

import glob
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion
import SimpleITK as sitk

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

warnings.filterwarnings("ignore")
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

# Paths
UNIFIED_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study")
ATLAS_META_CSV = UNIFIED_DIR / "atlas_and_bedside_nomogram" / "representative_atlas_cases_metadata.csv"
QUAD_SCORES_CSV = UNIFIED_DIR / "pure_copd_961_2d_cardiopulmonary_risk_scores.csv"
OUT_VIS_DIR = UNIFIED_DIR / "four_quadrants_visual_explainer"
WS_DIR = Path(__file__).resolve().parents[1]
ART_DIR = Path(os.environ["AGY_ARTIFACT_DIR"]) if os.environ.get("AGY_ARTIFACT_DIR") else None

TAU_A = 0.188
TAU_B = 0.178

# Broadcast dark visual palette (video)
BG_DARK = "#0A192F"
PANEL_DARK = "#112240"
BORDER_DARK = "#233554"
TEXT_LIGHT = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

Q_META = {
    "Q0_LowRisk_Compensated": {
        "short": "Q0",
        "name": "Q0 双轴低危代偿型",
        "nick": "双引擎均稳 · 平安代偿区",
        "color": "#38BDF8",
        "dark_fill": "#0C2D48",
        "pct_02": 63.8,
        "n_02": 236,
        "multi_02": 5.9,
        "j96_02": 8.5,
        "i48_02": 1.3,
        "bnp_med": 144.1,
        "vent_961": 1.9,
        "rad_pa": 2.4,
        "rad_cardio": 8.5,
        "rad_eff": 8.6,
        "fut_resp1y": 24.2,
        "fut_cv_all": 13.7,
        "hook": "右心/肺血管正常、左心房正常，心肺处于安全代偿基准。",
        "action": "规范吸入支气管舒张剂治疗 + 门诊年度随访，\n无需过度侵入性心脏或重症检查。",
        "ct_heart_note": "四心腔比例匀称：LA 39 mL · RA 51 mL · RV/LV 1.01",
        "ct_pa_note": "主肺动脉纤细正常：PA/Ao 0.31 · BV5% 91.7% · 气管圆润",
    },
    "Q1_RightHeart_RespFail_Dom": {
        "short": "Q1",
        "name": "Q1 右心-呼衰主导型",
        "nick": "右心肺血管爆表 · 左房却安稳",
        "color": "#F59E0B",
        "dark_fill": "#3B2306",
        "pct_02": 18.1,
        "n_02": 67,
        "multi_02": 34.3,
        "j96_02": 46.3,
        "i48_02": 6.0,
        "bnp_med": 228.7,
        "vent_961": 13.8,
        "rad_pa": 23.9,
        "rad_cardio": 16.5,
        "rad_eff": 16.5,
        "fut_resp1y": 35.5,
        "fut_cv_all": 12.4,
        "hook": "慢阻肺本病内源进展（肺气肿最重 17.5%）：肺动脉高压→右心扩压迫左室 + 刀鞘气管，主攻呼衰！",
        "action": "优先动脉血气分析、无创呼吸机(NIV)评估与心超查肺动脉压，\n重点防范住院通气衰竭与 1 年呼吸急性加重再住院。",
        "ct_heart_note": "右心剧扩压迫左室：RA 164 mL · RV/LV 2.32 (左房仅 52 mL!)",
        "ct_pa_note": "主肺动脉高压扩张：PA/Ao 0.76 · BV5% 85.8% · 刀鞘气管 0.425",
    },
    "Q2_LeftAtrial_AF_Dom": {
        "short": "Q2",
        "name": "Q2 左房-房颤主导型",
        "nick": "左心共病驱动 · 呼衰竟为 0%",
        "color": "#A855F7",
        "dark_fill": "#2B124C",
        "pct_02": 4.3,
        "n_02": 16,
        "multi_02": 31.3,
        "j96_02": 0.0,
        "i48_02": 43.8,
        "bnp_med": 1126.0,
        "vent_961": 2.2,
        "rad_pa": 4.3,
        "rad_cardio": 45.7,
        "rad_eff": 41.3,
        "fut_resp1y": 20.6,
        "fut_cv_all": 47.1,
        "hook": "高血压(65%)/冠心病(48%)/隐匿HFpEF等左心共病驱动（肺气肿仅 4.9%）！外部呼衰 0%，却暴发房颤与心血管事件！",
        "action": "立即查 24h 动态心电图(Holter) + 房颤抗凝卒中预防，\n并转诊心血管/HFpEF 共病门诊（血浆 NT-proBNP 破千）。",
        "ct_heart_note": "左心房剧烈球形扩张：LA 115 mL (正常2.6×) · 右室不压迫",
        "ct_pa_note": "肺动脉与微血管完全正常：PA/Ao 0.36 · BV5% 90.7% · 气管 0.472",
    },
    "Q3_Global_BiHeart_Decomp": {
        "short": "Q3",
        "name": "Q3 双心全局失代偿型",
        "nick": "本病+共病双风暴 · 全维极高危",
        "color": "#EF4444",
        "dark_fill": "#3D0E14",
        "pct_02": 13.8,
        "n_02": 51,
        "multi_02": 45.1,
        "j96_02": 35.3,
        "i48_02": 29.4,
        "bnp_med": 1370.0,
        "vent_961": 10.2,
        "rad_pa": 22.6,
        "rad_cardio": 54.0,
        "rad_eff": 34.3,
        "fut_resp1y": 30.4,
        "fut_cv_all": 15.2,
        "hook": "慢阻肺肺心病 + 左心心血管共病双重打击汇聚：任一器官失代偿达 84.3%、NT-proBNP 峰值 1,370！",
        "action": "立即启动呼吸科 + 心内科联合重症监护，\n强化利尿减负荷 + 通气支持 + 房颤抗凝综合管理。",
        "ct_heart_note": "全心四腔灾难性暴涨：LA 328 mL · RA 446 mL · CTR 显著升高",
        "ct_pa_note": "主肺动脉重度扩张+微血管修剪：PA/Ao 0.72 · BV5% 83.6%",
    },
}
Q_ORDER = list(Q_META.keys())


def ease_out(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 3 * t * t - 2 * t * t * t


def _window_rgb(slice_2d: np.ndarray, wl: float, ww: float) -> np.ndarray:
    lo, hi = wl - ww / 2.0, wl + ww / 2.0
    g = np.clip((slice_2d - lo) / max(1.0, hi - lo), 0.0, 1.0)
    return np.stack([g, g, g], axis=-1)


def _overlay_mask(rgb: np.ndarray, mask_2d: np.ndarray, hex_color: str, alpha_fill: float = 0.40) -> np.ndarray:
    if not np.any(mask_2d):
        return rgb
    h = hex_color.lstrip("#")
    col = np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0
    out = rgb.copy()
    out[mask_2d] = (1.0 - alpha_fill) * out[mask_2d] + alpha_fill * col
    edge = mask_2d & (~binary_erosion(mask_2d, iterations=2))
    out[edge] = 0.08 * out[edge] + 0.92 * col
    return out


def _crop_square(mask_ref: np.ndarray, pad: int = 34) -> tuple[slice, slice]:
    yy, xx = np.nonzero(mask_ref)
    if len(yy) < 10:
        return slice(0, mask_ref.shape[0]), slice(0, mask_ref.shape[1])
    y0, y1 = max(0, int(yy.min()) - pad), min(mask_ref.shape[0], int(yy.max()) + pad)
    x0, x1 = max(0, int(xx.min()) - pad), min(mask_ref.shape[1], int(xx.max()) + pad)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    half = max(y1 - y0, x1 - x0) // 2
    y0, y1 = max(0, cy - half), min(mask_ref.shape[0], cy + half)
    x0, x1 = max(0, cx - half), min(mask_ref.shape[1], cx + half)
    return slice(y0, y1), slice(x0, x1)


def load_4_real_ct_overlays() -> dict[str, dict]:
    """Load the 4 verified blind-external 2026-02 representative patients and pre-render crisp RGB CT overlays."""
    am = pd.read_csv(ATLAS_META_CSV)
    am = am[am["atlas"] == "Atlas1_4Quadrants_BlindExt2026_02"].copy()
    case_to_q = {
        "Case-Q0": "Q0_LowRisk_Compensated",
        "Case-Q1": "Q1_RightHeart_RespFail_Dom",
        "Case-Q2": "Q2_LeftAtrial_AF_Dom",
        "Case-Q3": "Q3_Global_BiHeart_Decomp",
    }
    res = {}
    for _, row in am.iterrows():
        qkey = case_to_q[row["case_label"]]
        folder = str(row["patient_folder"])
        cohort = str(row["cohort"])
        ndir = Path(r"E:\DICOM") / f"{cohort}-nifti" / folder
        sdir = Path(r"E:\DICOM") / f"{cohort}-seg-normalized" / f"{folder}_masks"
        cts = sorted(glob.glob(str(ndir / "*_normalized.nii.gz")))
        ct_arr = sitk.GetArrayFromImage(sitk.ReadImage(cts[0])).astype(np.float32)

        rois = ["heart_atrium_left", "heart_atrium_right", "heart_ventricle_right", "heart_ventricle_left",
                "pulmonary_artery", "aorta", "trachea"]
        masks = {m: sitk.GetArrayFromImage(sitk.ReadImage(str(sdir / f"{m}.nii.gz"))) > 0 for m in rois}

        # Best 4-chamber heart axial slice (maximize simultaneous LA + RA + RV + LV area)
        score_h = (
            masks["heart_atrium_left"].sum(axis=(1, 2)) * 1.4
            + masks["heart_atrium_right"].sum(axis=(1, 2)) * 1.2
            + masks["heart_ventricle_right"].sum(axis=(1, 2))
            + masks["heart_ventricle_left"].sum(axis=(1, 2))
        )
        zh = int(np.argmax(score_h))
        rgb_h = _window_rgb(ct_arr[zh], wl=40, ww=380)
        rgb_h = _overlay_mask(rgb_h, masks["heart_ventricle_left"][zh], "#22C55E", 0.34)
        rgb_h = _overlay_mask(rgb_h, masks["heart_ventricle_right"][zh], "#F59E0B", 0.42)
        rgb_h = _overlay_mask(rgb_h, masks["heart_atrium_right"][zh], "#06B6D4", 0.44)
        rgb_h = _overlay_mask(rgb_h, masks["heart_atrium_left"][zh], "#A855F7", 0.48)
        ref_h = (masks["heart_atrium_left"][zh] | masks["heart_atrium_right"][zh] |
                 masks["heart_ventricle_right"][zh] | masks["heart_ventricle_left"][zh])
        sy, sx = _crop_square(ref_h, pad=36)
        # Flip vertically so anterior is top (standard radiological axial view)
        heart_img = np.flipud(rgb_h[sy, sx])

        # Best pulmonary artery bifurcation axial slice
        score_pa = masks["pulmonary_artery"].sum(axis=(1, 2)) * 1.6 + masks["aorta"].sum(axis=(1, 2)) * 0.6
        zp = int(np.argmax(score_pa))
        rgb_p = _window_rgb(ct_arr[zp], wl=40, ww=380)
        rgb_p = _overlay_mask(rgb_p, masks["aorta"][zp], "#EF4444", 0.42)
        rgb_p = _overlay_mask(rgb_p, masks["pulmonary_artery"][zp], "#FACC15", 0.48)
        rgb_p = _overlay_mask(rgb_p, masks["trachea"][zp], "#38BDF8", 0.45)
        ref_p = masks["pulmonary_artery"][zp] | masks["aorta"][zp] | masks["trachea"][zp]
        sy2, sx2 = _crop_square(ref_p, pad=44)
        pa_img = np.flipud(rgb_p[sy2, sx2])

        res[qkey] = {
            "heart_img": (np.clip(heart_img, 0, 1) * 255).astype(np.uint8),
            "pa_img": (np.clip(pa_img, 0, 1) * 255).astype(np.uint8),
            "P_A": float(row["P_AxisA"]),
            "P_B": float(row["P_AxisB"]),
            "age": int(round(float(row["age"]))),
            "sex": str(row["sex"]),
            "icd": str(row["icd_summary"]),
            "LA_mL": float(row["LA_Vol_mL"]),
            "RA_mL": float(row["RA_Vol_mL"]),
            "RV_LV": float(row["RV_LV_Ratio"]),
            "PA_Ao": float(row["PA_Ao_Vol_Ratio"]),
            "BV5": float(row["Vessel_BV5_pct"]),
            "Trach": float(row["Trachea_Sphericity"]),
        }
    return res


def fig_to_rgb_array(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def draw_progress_bar(fig, frac: float, act_label: str):
    ax_p = fig.add_axes([0.0, 0.0, 1.0, 0.042])
    ax_p.set_facecolor("#06101F")
    ax_p.set_xlim(0, 1)
    ax_p.set_ylim(0, 1)
    ax_p.axis("off")
    ax_p.add_patch(Rectangle((0, 0.84), 1.0, 0.16, facecolor="#1E293B"))
    ax_p.add_patch(Rectangle((0, 0.84), np.clip(frac, 0, 1), 0.16, facecolor="#38BDF8"))
    ax_p.text(0.025, 0.38, f"单次平扫胸部 CT「一扫三维 · 二维正交心肺四象限」动态图解  |  {act_label}",
              color="#94A3B8", fontsize=11.5, va="center", fontweight="bold")
    ax_p.text(0.975, 0.38, "北京市自然科学基金重点项目 L256014",
              color="#64748B", fontsize=10.5, va="center", ha="right")


def render_act1_axes_intro(t: float, total_frac: float) -> np.ndarray:
    """Act 1 (0–8s): Intuitive build-up of the two orthogonal axes (RH & AF) + 4 rooms."""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    # Header
    fig.text(0.5, 0.94, "一分钟看懂：为什么把慢阻肺患者放进「二维正交心肺四象限」？",
             ha="center", va="center", fontsize=26, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.892, "一次常规平扫胸部 CT 同步评估两套正交心肺机制 —— 右心–呼衰轴（本病驱动 P_RH）× 左房–房颤轴（左心共病驱动 P_AF）",
             ha="center", va="center", fontsize=14.2, color="#38BDF8")

    # Left: 2D plane building up
    ax = fig.add_axes([0.09, 0.14, 0.48, 0.69])
    ax.set_facecolor(PANEL_DARK)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#475569")
        ax.spines[sp].set_linewidth(1.8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=12)

    p_x = ease_out(t / 0.25)
    p_y = ease_out((t - 0.20) / 0.25)
    p_cut = ease_out((t - 0.42) / 0.22)
    p_rooms = ease_out((t - 0.60) / 0.30)

    # Animated axes arrows & labels
    if p_x > 0:
        ax.annotate("", xy=(p_x * 0.98, 0.0), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.6,head_length=0.9", color="#F59E0B", lw=3.5))
        ax.set_xlabel("横轴 = 右心–呼衰轴 (P_RH，慢阻肺本病肺血管–右心负荷)   → 越靠右，右心与呼衰越重",
                      color="#FCD34D", fontsize=13.2, fontweight="bold", labelpad=10, alpha=p_x)
    if p_y > 0:
        ax.annotate("", xy=(0.0, p_y * 0.98), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.6,head_length=0.9", color="#A855F7", lw=3.5))
        ax.set_ylabel("纵轴 = 左房–房颤轴 (P_AF，左心心血管共病重构负荷)   ↑ 越靠上，左房与房颤重构越重",
                      color="#D8B4FE", fontsize=13.2, fontweight="bold", labelpad=10, alpha=p_y)

    # Threshold cut lines
    if p_cut > 0:
        ax.plot([TAU_A, TAU_A], [0, p_cut * 1.02], color="#F59E0B", ls="--", lw=2.8, alpha=0.95)
        ax.plot([0, p_cut * 1.02], [TAU_B, TAU_B], color="#A855F7", ls="--", lw=2.8, alpha=0.95)
        if p_cut > 0.6:
            ax.text(TAU_A + 0.015, 0.97, f"发现集锁定阈值 τ_RH = {TAU_A}", color="#FCD34D", fontsize=11.5, fontweight="bold")
            ax.text(0.66, TAU_B + 0.025, f"发现集锁定阈值 τ_AF = {TAU_B}", color="#D8B4FE", fontsize=11.5, fontweight="bold")

    # 4 Rooms fading in
    if p_rooms > 0:
        rooms = [
            (0.0, 0.0, TAU_A, TAU_B, "#38BDF8", "Q0\n平安区", 0.094, 0.089, 13.5),
            (TAU_A, 0.0, 1.0 - TAU_A, TAU_B, "#F59E0B", "Q1 右心-呼衰主导型\n(慢阻肺本病进展 · 左房安稳)", 0.59, 0.089, 14.5),
            (0.0, TAU_B, TAU_A, 1.0 - TAU_B, "#A855F7", "Q2\n左心共病\n房颤区", 0.094, 0.56, 13.0),
            (TAU_A, TAU_B, 1.0 - TAU_A, 1.0 - TAU_B, "#EF4444", "Q3 双心全局失代偿型\n(本病+共病双重打击 · 极高危)", 0.59, 0.58, 15.2),
        ]
        for x0, y0, w, h, col, txt, tx, ty, fsz in rooms:
            ax.add_patch(Rectangle((x0, y0), w, h, facecolor=col, alpha=0.16 * p_rooms, edgecolor=col, lw=1.2))
            ax.text(tx, ty, txt, ha="center", va="center", color=col, fontsize=fsz, fontweight="bold", alpha=p_rooms)

    # Right: Intuitive Engine Explainer Cards
    ax_r = fig.add_axes([0.60, 0.11, 0.37, 0.74])
    ax_r.set_facecolor(BG_DARK)
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)
    ax_r.axis("off")

    cards = [
        (0.69, 0.28, "#F59E0B", p_x,
         "横轴：右心–呼衰轴 (P_RH，慢阻肺本病内源失代偿)",
         "Nomogram-RH5 自动测量 5 项物理指标：\n"
         "• 肺动脉/主动脉容积比 (PA/Ao↑)   • 右心房扩大 (RA↑)\n"
         "• 右室压迫左室 (RV/LV↑)          • 外周微血管修剪 (BV5%↓)\n"
         "• 主气管塌陷成“刀鞘气管” (Trachea Sphericity↓)"),
        (0.36, 0.28, "#A855F7", p_y,
         "纵轴：左房–房颤轴 (P_AF，高血压/冠心病/HFpEF 左心共病)",
         "Nomogram-AF5 自动测量 5 项三维几何指标：\n"
         "• 左心房容积暴涨 (LA_Vol↑)       • 左房高张力球形化 (LA_Sph↑)\n"
         "• 右心房最大跨径 (RA_Diam↑)     • 三维心胸比 (CTR↑)\n"
         "• 左室心肌球形度 (与肺气肿仅 |ρ|=0.13，反映左心共病基质！)"),
        (0.03, 0.28, "#38BDF8", p_rooms,
         "一句话秒懂四个象限的病因与本质",
         "肺源性本病 (P_RH) 与左心心血管共病 (P_AF) 正交解耦：\n"
         "• Q0（双低）：本病代偿且无重度左心共病 → 平安代偿\n"
         "• Q1（仅P_RH高）：慢阻肺本病肺心病 → 呼衰 & 机械通气\n"
         "• Q2（仅P_AF高）：被喘憋掩盖的左心共病 → 房颤 & 心血管事件\n"
         "• Q3（双高）：本病肺心 + 左心共病双重打击 → 全局极高危！"),
    ]
    for y0, h, col, alpha, ttl, body in cards:
        if alpha <= 0.01:
            continue
        ax_r.add_patch(FancyBboxPatch((0.02, y0), 0.96, h, boxstyle="round,pad=0.02",
                                      facecolor=PANEL_DARK, edgecolor=col, lw=2.0, alpha=alpha))
        ax_r.text(0.05, y0 + h - 0.045, ttl, color=col, fontsize=13.5, fontweight="bold", va="top", alpha=alpha)
        ax_r.text(0.05, y0 + h - 0.10, body, color=TEXT_LIGHT, fontsize=11.0, va="top", linespacing=1.42, alpha=alpha)

    draw_progress_bar(fig, total_frac, "第 1 幕：构建二维正交心肺坐标（为什么是四个象限？）")
    arr = fig_to_rgb_array(fig)
    plt.close(fig)
    return arr


def render_act2_scatter_populate(t: float, ext02: pd.DataFrame, total_frac: float) -> np.ndarray:
    """Act 2 (8–15s): All 370 real blind-external COPD patients landing in real time."""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "真实盲态外部验证（2026-02 全员 N = 370，零剔除）实时落点分布",
             ha="center", va="center", fontsize=25, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.892, "锁定发现集阈值直接投射至高龄（中位 78 岁）独立盲态住院 COPD 队列，观察四象限真实器官失代偿阶梯",
             ha="center", va="center", fontsize=14, color="#38BDF8")

    ax = fig.add_axes([0.08, 0.14, 0.50, 0.69])
    ax.set_facecolor(PANEL_DARK)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#475569")
        ax.spines[sp].set_linewidth(1.5)
    ax.tick_params(colors=TEXT_MUTED, labelsize=12)
    ax.set_xlabel("右心–呼衰轴：肺源性右心与呼衰风险概率 (P_RH)", color="#FCD34D", fontsize=13.5, fontweight="bold")
    ax.set_ylabel("左房–房颤轴：共病性左房重构与房颤风险概率 (P_AF)", color="#D8B4FE", fontsize=13.5, fontweight="bold")

    # Background quadrants
    ax.add_patch(Rectangle((0, 0), TAU_A, TAU_B, facecolor="#38BDF8", alpha=0.12))
    ax.add_patch(Rectangle((TAU_A, 0), 1 - TAU_A, TAU_B, facecolor="#F59E0B", alpha=0.12))
    ax.add_patch(Rectangle((0, TAU_B), TAU_A, 1 - TAU_B, facecolor="#A855F7", alpha=0.14))
    ax.add_patch(Rectangle((TAU_A, TAU_B), 1 - TAU_A, 1 - TAU_B, facecolor="#EF4444", alpha=0.14))
    ax.axvline(TAU_A, color="#F59E0B", ls="--", lw=2.2)
    ax.axhline(TAU_B, color="#A855F7", ls="--", lw=2.2)

    # Animate points flying from center (0.5, 0.5) or staggered arrival
    p_fly = ease_out(t / 0.62)
    n_show = int(len(ext02) * min(1.0, t / 0.55 + 0.08))
    sub = ext02.iloc[:n_show]
    for q in Q_ORDER:
        sq = sub[sub["Quadrant"] == q]
        if len(sq) == 0:
            continue
        x_t = sq["P_AxisA_RightHeart_RespFail"].to_numpy(float)
        y_t = sq["P_AxisB_LeftAtrial_AF"].to_numpy(float)
        # Smooth glide into position
        x_cur = 0.02 + p_fly * (x_t - 0.02)
        y_cur = 0.02 + p_fly * (y_t - 0.02)
        ax.scatter(x_cur, y_cur, s=46, color=Q_META[q]["color"], alpha=0.82, edgecolors="#0A192F", linewidths=0.6)

    # Quadrant corner tags
    ax.text(0.02, 0.04, "Q0", color="#38BDF8", fontsize=15, fontweight="bold")
    ax.text(0.95, 0.04, "Q1", color="#F59E0B", fontsize=15, fontweight="bold", ha="right")
    ax.text(0.02, 0.94, "Q2", color="#A855F7", fontsize=15, fontweight="bold")
    ax.text(0.95, 0.94, "Q3", color="#EF4444", fontsize=15, fontweight="bold", ha="right")

    # Right: Live 4 Quadrant Counter & Event Rate Cards
    ax_r = fig.add_axes([0.61, 0.11, 0.36, 0.74])
    ax_r.set_facecolor(BG_DARK)
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)
    ax_r.axis("off")

    p_bar = ease_out((t - 0.45) / 0.40)
    for i, q in enumerate(Q_ORDER):
        qm = Q_META[q]
        y0 = 0.76 - i * 0.245
        h = 0.215
        cur_n = int((sub["Quadrant"] == q).sum())
        ax_r.add_patch(FancyBboxPatch((0.02, y0), 0.96, h, boxstyle="round,pad=0.015",
                                      facecolor=PANEL_DARK, edgecolor=qm["color"], lw=2.0))
        ax_r.add_patch(Rectangle((0.02, y0), 0.022, h, facecolor=qm["color"]))
        ax_r.text(0.065, y0 + h - 0.035, f"{qm['name']}   (n={cur_n}, {qm['pct_02']:.1f}%)",
                  color=qm["color"], fontsize=13.5, fontweight="bold", va="top")
        # Animated bar for multi-organ rate
        bw = (qm["multi_02"] / 55.0) * 0.56 * p_bar
        ax_r.add_patch(Rectangle((0.065, y0 + 0.088), 0.56, 0.042, facecolor="#1E293B"))
        ax_r.add_patch(Rectangle((0.065, y0 + 0.088), bw, 0.042, facecolor=qm["color"]))
        if p_bar > 0.1:
            ax_r.text(0.65, y0 + 0.109, f"多器官衰竭 {qm['multi_02']*p_bar:.1f}%",
                      color=TEXT_LIGHT, fontsize=11.5, fontweight="bold", va="center")
        ax_r.text(0.065, y0 + 0.032,
                  f"J96 呼衰 {qm['j96_02']:.1f}%   |   I48 房颤 {qm['i48_02']:.1f}%   |   中位 NT-proBNP {qm['bnp_med']:.0f} pg/mL",
                  color=TEXT_MUTED, fontsize=10.3, va="center")

    draw_progress_bar(fig, total_frac, "第 2 幕：盲态外部队列 2026-02 (N=370) 全员零剔除实时落点")
    arr = fig_to_rgb_array(fig)
    plt.close(fig)
    return arr


def render_act3_quadrant_spotlight(
    qkey: str,
    q_idx: int,
    t: float,
    ext02: pd.DataFrame,
    ct_data: dict[str, dict],
    total_frac: float,
) -> np.ndarray:
    """Act 3: Deep spotlight on one quadrant with REAL CT heart + PA overlays & animated clinical gauges."""
    qm = Q_META[qkey]
    cd = ct_data[qkey]
    p_in = ease_out(t / 0.25)
    p_bar = ease_out((t - 0.15) / 0.35)
    pulse = 0.5 + 0.5 * np.sin(t * 4.0 * np.pi)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    # Banner
    fig.text(0.03, 0.94, f"象限解剖特写 ({q_idx+1}/4) ：{qm['name']}",
             ha="left", va="center", fontsize=25.5, fontweight="bold", color=qm["color"])
    fig.text(0.03, 0.892, f"一句话记忆：{qm['nick']}  ——  {qm['hook']}",
             ha="left", va="center", fontsize=13.8, color=TEXT_LIGHT)

    # --- Column 1 (Left): 2D Map Spotlight ---
    ax_s = fig.add_axes([0.045, 0.14, 0.285, 0.68])
    ax_s.set_facecolor(PANEL_DARK)
    ax_s.set_xlim(-0.03, 1.03)
    ax_s.set_ylim(-0.03, 1.03)
    for sp in ("top", "right"):
        ax_s.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_s.spines[sp].set_color("#475569")
    ax_s.tick_params(colors=TEXT_MUTED, labelsize=10.5)
    ax_s.set_xlabel("右心–呼衰轴风险 (P_RH)", color="#FCD34D", fontsize=11.5, fontweight="bold")
    ax_s.set_ylabel("左房–房颤轴风险 (P_AF)", color="#D8B4FE", fontsize=11.5, fontweight="bold")
    ax_s.axvline(TAU_A, color="#F59E0B", ls="--", lw=1.6, alpha=0.8)
    ax_s.axhline(TAU_B, color="#A855F7", ls="--", lw=1.6, alpha=0.8)

    # Highlight active region
    region_box = {
        "Q0_LowRisk_Compensated": (0, 0, TAU_A, TAU_B),
        "Q1_RightHeart_RespFail_Dom": (TAU_A, 0, 1 - TAU_A, TAU_B),
        "Q2_LeftAtrial_AF_Dom": (0, TAU_B, TAU_A, 1 - TAU_B),
        "Q3_Global_BiHeart_Decomp": (TAU_A, TAU_B, 1 - TAU_A, 1 - TAU_B),
    }[qkey]
    ax_s.add_patch(Rectangle((region_box[0], region_box[1]), region_box[2], region_box[3],
                             facecolor=qm["color"], alpha=0.22 * p_in, edgecolor=qm["color"], lw=2.5))

    # Plot dimmed other quadrants + glowing active quadrant
    for q in Q_ORDER:
        sq = ext02[ext02["Quadrant"] == q]
        is_act = (q == qkey)
        ax_s.scatter(sq["P_AxisA_RightHeart_RespFail"], sq["P_AxisB_LeftAtrial_AF"],
                     s=46 if is_act else 18,
                     color=Q_META[q]["color"] if is_act else "#475569",
                     alpha=0.92 if is_act else 0.25, edgecolors="#0A192F" if is_act else "none", lw=0.5)

    # Pulsing spotlight reticle on REAL representative patient
    ax_s.scatter([cd["P_A"]], [cd["P_B"]], s=260 + 180 * pulse, facecolors="none",
                 edgecolors="#FFFFFF", linewidths=2.5, alpha=0.85)
    ax_s.scatter([cd["P_A"]], [cd["P_B"]], s=110, color="#FFFFFF", edgecolors=qm["color"], linewidths=2.5, zorder=10)
    ax_s.set_title(f"盲态代表病例坐标: P_RH={cd['P_A']:.2f}, P_AF={cd['P_B']:.2f}\n({cd['sex']} {cd['age']}岁 | 实际诊断: {cd['icd']})",
                   color=TEXT_LIGHT, fontsize=11.0, fontweight="bold", pad=10)

    # --- Column 2 (Center): REAL CT Heart 4-Chamber (Top) & Pulmonary Artery (Bottom) ---
    # Top CT: Heart 4-chamber
    ax_h = fig.add_axes([0.358, 0.505, 0.232, 0.325])
    ax_h.set_facecolor("#000000")
    ax_h.imshow(cd["heart_img"])
    ax_h.set_xticks([]); ax_h.set_yticks([])
    for sp in ax_h.spines.values():
        sp.set_edgecolor(qm["color"]); sp.set_linewidth(2.5)
    ax_h.set_title("真实平扫 CT：心脏四腔切面 (16 靶区分割)", color=qm["color"], fontsize=11.5, fontweight="bold", pad=6)
    fig.text(0.474, 0.484, "■ 紫=左房LA  ■ 青=右房RA  ■ 橙=右室RV  ■ 绿=左室LV",
             ha="center", va="center", fontsize=9.6, color="#CBD5E1", fontweight="bold")
    fig.text(0.474, 0.459, qm["ct_heart_note"],
             ha="center", va="center", fontsize=10.3, color="#FDE68A", fontweight="bold")

    # Bottom CT: PA bifurcation
    ax_pa = fig.add_axes([0.358, 0.095, 0.232, 0.305])
    ax_pa.set_facecolor("#000000")
    ax_pa.imshow(cd["pa_img"])
    ax_pa.set_xticks([]); ax_pa.set_yticks([])
    for sp in ax_pa.spines.values():
        sp.set_edgecolor(qm["color"]); sp.set_linewidth(2.5)
    ax_pa.set_title("真实平扫 CT：肺动脉分叉与主气管切面", color=qm["color"], fontsize=11.5, fontweight="bold", pad=6)
    fig.text(0.474, 0.068, f"■ 金=主肺动脉PA  ■ 红=胸主动脉Ao  ■ 蓝=主气管  |  {qm['ct_pa_note']}",
             ha="center", va="center", fontsize=9.6, color="#BAE6FD", fontweight="bold")

    # --- Column 3 (Right): Live Clinical Fingerprint Gauges + Bedside Action Card ---
    ax_g = fig.add_axes([0.625, 0.09, 0.345, 0.76])
    ax_g.set_facecolor(BG_DARK)
    ax_g.set_xlim(0, 1)
    ax_g.set_ylim(0, 1)
    ax_g.axis("off")

    ax_g.add_patch(FancyBboxPatch((0.01, 0.25), 0.98, 0.73, boxstyle="round,pad=0.015",
                                  facecolor=PANEL_DARK, edgecolor=BORDER_DARK, lw=1.6))
    ax_g.text(0.05, 0.94, f"{qm['short']} 象限真实临床与客观生化指纹（群体统计）",
              color=qm["color"], fontsize=13.5, fontweight="bold", va="top")

    gauges = [
        ("盲态 J96 呼吸衰竭率", qm["j96_02"], 55.0, f"{qm['j96_02']:.1f}%", "#F59E0B"),
        ("住院机械通气使用率", qm["vent_961"], 20.0, f"{qm['vent_961']:.1f}%", "#FB923C"),
        ("放射科报告：肺动脉增宽", qm["rad_pa"], 30.0, f"{qm['rad_pa']:.1f}%", "#FBBF24"),
        ("盲态 I48 心房颤动率", qm["i48_02"], 55.0, f"{qm['i48_02']:.1f}%", "#A855F7"),
        ("放射科报告：心影/心房增大", qm["rad_cardio"], 65.0, f"{qm['rad_cardio']:.1f}%", "#C084FC"),
        ("血浆 NT-proBNP 中位数", min(qm["bnp_med"], 1500.0), 1500.0, f"{qm['bnp_med']:.0f} pg/mL", "#EF4444"),
        ("未来全期心血管事件率", qm["fut_cv_all"], 55.0, f"{qm['fut_cv_all']:.1f}%", "#EC4899"),
        ("未来 1 年呼吸急性加重住院", qm["fut_resp1y"], 45.0, f"{qm['fut_resp1y']:.1f}%", "#38BDF8"),
    ]
    for gi, (lbl, val, vmax, vtxt, bar_col) in enumerate(gauges):
        gy = 0.855 - gi * 0.080
        ax_g.text(0.05, gy, lbl, color=TEXT_LIGHT, fontsize=10.8, va="center", fontweight="bold")
        bx, bw_max = 0.44, 0.37
        ax_g.add_patch(Rectangle((bx, gy - 0.017), bw_max, 0.034, facecolor="#1E293B"))
        bw = bw_max * min(1.0, val / vmax) * p_bar
        ax_g.add_patch(Rectangle((bx, gy - 0.017), bw, 0.034, facecolor=bar_col))
        ax_g.text(bx + bw_max + 0.025, gy, vtxt, color=bar_col, fontsize=11.0, fontweight="bold", va="center")

    # Bedside Doctor Action Card
    ax_g.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.21, boxstyle="round,pad=0.015",
                                  facecolor=qm["dark_fill"], edgecolor=qm["color"], lw=2.2))
    ax_g.text(0.05, 0.185, f"医生拿到 {qm['short']} 报告后的行动建议：",
              color=qm["color"], fontsize=12.5, fontweight="bold", va="top")
    ax_g.text(0.05, 0.125, qm["action"], color=TEXT_LIGHT, fontsize=11.5, va="top", linespacing=1.35)

    draw_progress_bar(fig, total_frac, f"第 3 幕：逐个拆解四象限（当前聚焦：{qm['name']}）")
    arr = fig_to_rgb_array(fig)
    plt.close(fig)
    return arr


def render_act4_butterfly_double_dissociation(t: float, total_frac: float) -> np.ndarray:
    """Act 4 (41–50s): Dramatic Q1 vs Q2 Butterfly Mirror Animation showing Orthogonal Double Dissociation!"""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "最核心突破：Q1（右心-呼衰）vs Q2（左房-房颤）教科书级「双向双分离」",
             ha="center", va="center", fontsize=25, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.892, "同样都是 COPD 合并心脏异常，Q1 与 Q2 走向截然相反的病理生理与前瞻性预后轨迹！",
             ha="center", va="center", fontsize=14.2, color="#38BDF8")

    ax = fig.add_axes([0.05, 0.16, 0.90, 0.68])
    ax.set_facecolor(PANEL_DARK)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.6, 8.2)
    ax.axis("off")

    # Column headers
    ax.text(-0.56, 7.75, "←  Q1 右心–呼衰主导型（琥珀色）", ha="center", va="center",
            fontsize=17, fontweight="bold", color="#F59E0B")
    ax.text(0.56, 7.75, "Q2 左房–房颤主导型（紫色）  →", ha="center", va="center",
            fontsize=17, fontweight="bold", color="#A855F7")
    ax.plot([0, 0], [-0.2, 7.35], color="#475569", lw=2.0, ls="--")

    # Divider between respiratory-dominant (top 4) and cardiac-dominant (bottom 4)
    ax.plot([-0.98, 0.98], [3.55, 3.55], color="#334155", lw=1.5, ls=":")
    ax.text(-0.96, 7.15, "【呼吸与右心通路指标 —— Q1 全面碾压 Q2】", color="#FCD34D", fontsize=12.5, fontweight="bold")
    ax.text(0.96, 3.25, "【左房电重构与心血管通路 —— Q2 全面碾压 Q1】", color="#D8B4FE", fontsize=12.5, fontweight="bold", ha="right")

    rows = [
        # (y, label, q1_val, q2_val, scale_max, q1_txt, q2_txt)
        (6.45, "盲态 J96 呼吸衰竭率", 46.3, 0.0, 52.0, "46.3%", "0.0% (0/28!)"),
        (5.55, "住院机械通气使用率", 13.8, 2.2, 16.0, "13.8% (7.3×)", "2.2%"),
        (4.65, "放射科报告：肺动脉增宽", 23.9, 4.3, 28.0, "23.9% (10×)", "4.3%"),
        (3.85, "前瞻 1年呼吸住院 aOR", 1.73, 0.84, 2.2, "aOR = 1.73 (盲态 2.60)", "aOR = 0.84 (NS)"),
        # Bottom 4: Q2 dominates
        (2.55, "盲态 I48 心房颤动率", 6.0, 43.8, 52.0, "6.0%", "43.8% (外部01达67%)"),
        (1.65, "血浆 NT-proBNP 中位数", 228.7, 1126.0, 1300.0, "229 pg/mL", "1,126 pg/mL (7.8×)"),
        (0.75, "放射科：心影增大 / 胸水", 16.5, 45.7, 55.0, "16.5%", "45.7% / 胸水41%"),
        (-0.15, "前瞻全期心血管事件 aOR", 0.88, 4.93, 5.6, "12.4% (aOR 0.88)", "47.1% (aOR 4.93; 盲态5.15)"),
    ]
    for idx, (y, lbl, v1, v2, smax, t1, t2) in enumerate(rows):
        p = ease_out((t - idx * 0.06) / 0.32)
        w1 = 0.62 * (v1 / smax) * p
        w2 = 0.62 * (v2 / smax) * p
        # Center label pill
        ax.add_patch(FancyBboxPatch((-0.175, y - 0.24), 0.35, 0.48, boxstyle="round,pad=0.02",
                                    facecolor="#0F172A", edgecolor="#475569", lw=1.0))
        ax.text(0.0, y, lbl, ha="center", va="center", color=TEXT_LIGHT, fontsize=11.2, fontweight="bold")
        # Left bar (Q1)
        ax.add_patch(Rectangle((-0.19 - w1, y - 0.20), w1, 0.40, facecolor="#F59E0B", alpha=0.90))
        if p > 0.2:
            ax.text(-0.205 - w1, y, t1, ha="right", va="center", color="#FDE68A", fontsize=11.0, fontweight="bold")
        # Right bar (Q2)
        ax.add_patch(Rectangle((0.19, y - 0.20), w2, 0.40, facecolor="#A855F7", alpha=0.92))
        if p > 0.2:
            ax.text(0.205 + w2, y, t2, ha="left", va="center", color="#E9D5FF", fontsize=11.0, fontweight="bold")

    # Bottom clinical punchline
    p_bot = ease_out((t - 0.55) / 0.30)
    if p_bot > 0.05:
        fig.text(0.5, 0.095,
                 "结论：慢阻肺心脏共病并非铁板一块 —— Q1 需防「呼吸通气衰竭」，Q2 需防「房颤卒中与心血管事件」，单次平扫 CT 即可一眼精准分流！",
                 ha="center", va="center", fontsize=14.2, fontweight="bold", color="#38BDF8", alpha=p_bot,
                 bbox=dict(boxstyle="round,pad=0.45", facecolor="#0C2D48", edgecolor="#38BDF8", lw=1.8))

    draw_progress_bar(fig, total_frac, "第 4 幕：Q1 vs Q2 双向双分离镜像对比（最容易混淆，一图秒懂！）")
    arr = fig_to_rgb_array(fig)
    plt.close(fig)
    return arr


def render_act_expert_comorbidity_etiology(t: float, total_frac: float) -> np.ndarray:
    """Act 5 (NEW): Direct answer to the Imaging Expert's etiology question (COPD vs Left-Heart Comorbidities)."""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.942, "专家核心追问：左房增大与房颤并非慢阻肺所致，为何单列「左房–房颤轴 (P_AF)」？",
             ha="center", va="center", fontsize=24.2, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.892, "顶刊证据链 + 本队列 961 例实测数据印证：单纯肺气肿反而使左心缩小，左房扩张恰恰源于被喘憋掩盖的「左心心血管共病」！",
             ha="center", va="center", fontsize=13.8, color="#38BDF8")

    # --- Left Column: 3 Authoritative Literature Cards ---
    ax_l = fig.add_axes([0.038, 0.155, 0.442, 0.685])
    ax_l.set_facecolor(BG_DARK)
    ax_l.set_xlim(-0.02, 1.02)
    ax_l.set_ylim(-0.02, 1.02)
    ax_l.axis("off")

    lit_cards = [
        (0.695, 0.275, "#F59E0B", ease_out(t / 0.25),
         "1. 反证铁律：单纯慢阻肺/肺气肿反而让左心“变小”",
         "• NEJM 2010 (Barr 等, N=2,816) & CHEST 2010 (Watz 等)：\n"
         "  肺气肿与过度充气阻碍肺静脉回流并挤压心腔；肺气肿每增 10%，\n"
         "  左室充盈反而减少 4.1 mL，左房面积随过度充气加重而缩小！"),
        (0.360, 0.275, "#A855F7", ease_out((t - 0.18) / 0.25),
         "2. 真正元凶：高血压 / 冠心病 / 隐匿 HFpEF 等左心共病",
         "• Eur Heart J 2021 (Simons; Romiti 420万例) & EHJ 2005 (Rutten)：\n"
         "  老年稳定期 COPD 高达 20.5% 合并未识别心衰(HFpEF)；左室舒张压\n"
         "  升高逆向撑大左房引发房颤，而 COPD 本病主要牵张右心房(RA)。"),
        (0.025, 0.275, "#38BDF8", ease_out((t - 0.36) / 0.25),
         "3. 临床破局：零成本穿透“慢阻肺诊断遮蔽效应”",
         "• 左心共病引起的气促极易被当成“慢阻肺喘憋”而漏做心超与动态心电；\n"
         "• 患者因慢阻肺拍常规肺部平扫 CT 时，顺带算出 P_AF 轴即可零额外\n"
         "  辐射穿透症状遮蔽，精准揪出隐匿左心共病与房颤卒中高危亚群！"),
    ]
    for y0, h, col, alpha, ttl, body in lit_cards:
        if alpha <= 0.01:
            continue
        ax_l.add_patch(FancyBboxPatch((0.01, y0), 0.98, h, boxstyle="round,pad=0.012",
                                      facecolor=PANEL_DARK, edgecolor=col, lw=2.1, alpha=alpha))
        ax_l.add_patch(Rectangle((0.01, y0), 0.015, h, facecolor=col, alpha=alpha))
        ax_l.text(0.045, y0 + h - 0.036, ttl, color=col, fontsize=13.2, fontweight="bold", va="top", alpha=alpha)
        ax_l.text(0.045, y0 + h - 0.095, body, color=TEXT_LIGHT, fontsize=10.8, va="top", linespacing=1.40, alpha=alpha)

    # --- Right Column: Empirical N=961 Cohort Proof (Q1 Intrinsic COPD vs Q2 Left-Heart Comorbidity) ---
    ax_r = fig.add_axes([0.502, 0.155, 0.460, 0.685])
    ax_r.set_facecolor(BG_DARK)
    ax_r.set_xlim(-0.015, 1.015)
    ax_r.set_ylim(-0.015, 1.015)
    ax_r.axis("off")
    ax_r.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99, boxstyle="round,pad=0.012",
                                  facecolor=PANEL_DARK, edgecolor="#334155", lw=1.8))

    ax_r.text(0.04, 0.945, "本队列 N = 961 实测病因学铁证：Q1（本病进展）vs Q2（左心共病富集）",
              color=TEXT_LIGHT, fontsize=13.2, fontweight="bold", va="top")
    ax_r.text(0.04, 0.888, "■ 琥珀色 = Q1 右心–呼衰型 (n=188，纯慢阻肺内源进展)     ■ 紫色 = Q2 左房–房颤型 (n=46，左心共病驱动)",
              color="#CBD5E1", fontsize=10.3, fontweight="bold", va="top")

    emp_items = [
        ("CT 肺气肿\nLAA-950%", 17.45, 4.89, 21.0, "17.5% (四象限最重!)", "4.9% (最轻, <1/3!)", "P < 1e-10"),
        ("CT 左心房\n三维容积", 54.88, 106.77, 125.0, "54.9 mL (完全不扩!)", "106.8 mL (2.2×暴涨)", "P < 1e-40"),
        ("合并高血压\n(I10–I15)", 39.4, 65.2, 78.0, "39.4% (四象限最低)", "65.2% (848集 67.6%)", "P = 2.6e-4"),
        ("合并冠心病\n(I20–I25)", 16.0, 47.8, 58.0, "16.0% (四象限最低)", "47.8% (Q1 的 3.0 倍!)", "P = 1.6e-5"),
        ("合并慢性肾病\n(N17–N19)", 4.3, 15.2, 22.0, "4.3%", "15.2% (Q1 的 3.5 倍)", "P = 5.8e-9"),
    ]
    for idx, (lbl, v1, v2, vmax, t1, t2, ptag) in enumerate(emp_items):
        yc = 0.760 - idx * 0.165
        p_b = ease_out((t - 0.15 - idx * 0.08) / 0.30)
        ax_r.text(0.035, yc, lbl, color=TEXT_LIGHT, fontsize=11.0, fontweight="bold", va="center")
        ax_r.text(0.97, yc, ptag, color="#38BDF8", fontsize=9.8, fontweight="bold", va="center", ha="right")

        bx, bw_max = 0.215, 0.38
        # Q1 bar (top of pair)
        ax_r.add_patch(Rectangle((bx, yc + 0.010), bw_max, 0.034, facecolor="#1E293B"))
        w1 = bw_max * min(1.0, v1 / vmax) * p_b
        ax_r.add_patch(Rectangle((bx, yc + 0.010), w1, 0.034, facecolor="#F59E0B"))
        if p_b > 0.15:
            ax_r.text(bx + w1 + 0.014, yc + 0.027, t1, color="#FDE68A", fontsize=10.0, fontweight="bold", va="center")

        # Q2 bar (bottom of pair)
        ax_r.add_patch(Rectangle((bx, yc - 0.044), bw_max, 0.034, facecolor="#1E293B"))
        w2 = bw_max * min(1.0, v2 / vmax) * p_b
        ax_r.add_patch(Rectangle((bx, yc - 0.044), w2, 0.034, facecolor="#A855F7"))
        if p_b > 0.15:
            ax_r.text(bx + w2 + 0.014, yc - 0.027, t2, color="#E9D5FF", fontsize=10.0, fontweight="bold", va="center")

    p_bot = ease_out((t - 0.55) / 0.30)
    if p_bot > 0.05:
        fig.text(
            0.5,
            0.090,
            "病因学定论：右心–呼衰轴 (P_RH) 抓「慢阻肺本病肺心失代偿」，左房–房颤轴 (P_AF) 抓「慢阻肺掩盖下的左心心血管共病」，Q3 则是「本病 + 共病双重打击」！",
            ha="center",
            va="center",
            fontsize=13.5,
            fontweight="bold",
            color="#38BDF8",
            alpha=p_bot,
            bbox=dict(boxstyle="round,pad=0.42", facecolor="#0C2D48", edgecolor="#38BDF8", lw=1.8),
        )

    draw_progress_bar(fig, total_frac, "第 5 幕：影像专家核心追问与共病病因揭秘（NEJM/EHJ 文献 + 961 例实测）")
    arr = fig_to_rgb_array(fig)
    plt.close(fig)
    return arr


def render_act5_triage_summary(t: float, total_frac: float) -> np.ndarray:
    """Act 5 (50–57s): Clean 2x2 visual clinical triage action map."""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    fig.text(0.5, 0.94, "一张图带走：单次平扫胸部 CT 四象限床旁精准分诊行动地图",
             ha="center", va="center", fontsize=25.5, fontweight="bold", color=TEXT_LIGHT)
    fig.text(0.5, 0.892, "按与二维平面完全一致的空间方位排布（上 = 左房–房颤轴 P_AF 高 · 右 = 右心–呼衰轴 P_RH 高），一眼对号入座",
             ha="center", va="center", fontsize=14.0, color="#38BDF8")

    ax = fig.add_axes([0.05, 0.08, 0.90, 0.77])
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Axis labels framing the 2x2 grid
    ax.text(0.015, 0.52, "↑  左房–房颤轴：左心心血管共病与房颤风险  (P_AF ≥ 0.178)", rotation=90,
            ha="center", va="center", color="#D8B4FE", fontsize=12.8, fontweight="bold")
    ax.text(0.52, 0.025, "右心–呼衰轴：慢阻肺本病右心–肺血管–高碳酸呼衰风险  (P_RH ≥ 0.188)   →",
            ha="center", va="center", color="#FCD34D", fontsize=12.8, fontweight="bold")

    # 2x2 Grid positioned EXACTLY like the Cartesian quadrants with clean inter-card gap!
    grid_specs = [
        (0.055, 0.530, 0.432, 0.422, "Q2_LeftAtrial_AF_Dom", 0.20,
         "特征：P_RH 低 + P_AF 高（左心共病驱动左房暴涨，肺动脉正常）",
         "• 高血压 65%/冠心病 48% · 盲态房颤 43.8% · 外部呼衰 0.0%！\n"
         "• 血浆 NT-proBNP 1,126 · 未来心血管 aOR=4.93 (纯盲态 5.15)\n"
         "→ 行动：24h Holter 动态心电图 + 房颤抗凝卒中预防 + 心血管共病门诊"),
        (0.533, 0.530, 0.442, 0.422, "Q3_Global_BiHeart_Decomp", 0.35,
         "特征：P_RH 高 + P_AF 高（本病肺心 + 左心共病双重打击风暴）",
         "• 盲态任一器官受累 84.3% · 多器官衰竭 45.1% (7.6×)\n"
         "• 血浆 NT-proBNP 峰值 1,370 · 一级重症护理 62.8%\n"
         "→ 行动：呼吸科+心内科多学科联合重症监护、强效利尿与通气支持"),
        (0.055, 0.068, 0.432, 0.418, "Q0_LowRisk_Compensated", 0.0,
         "特征：P_RH 低 + P_AF 低（右心/肺血管稳 + 左心房稳）",
         "• 占住院 COPD 63.8% · 多器官衰竭仅 5.9% · 房颤 1.3%\n"
         "• 血浆 NT-proBNP 144 pg/mL · 住院机械通气仅 1.9%\n"
         "→ 行动：规范吸入支气管舒张剂治疗 + 常规门诊随访即可"),
        (0.533, 0.068, 0.442, 0.418, "Q1_RightHeart_RespFail_Dom", 0.10,
         "特征：P_RH 高 + P_AF 低（慢阻肺本病 PA/Ao↑ + 右心扩 + 刀鞘气管）",
         "• 盲态呼衰 46.3% · 住院机械通气 13.8% (7.3×)\n"
         "• 放射科肺动脉增宽 23.9% · 1年呼吸重入院 aOR=1.73 (盲态 2.60)\n"
         "→ 行动：动脉血气分析 + 无创呼吸机(NIV)评估 + 心超筛查肺动脉压"),
    ]
    for x0, y0, w, h, qkey, delay, sub, bullets in grid_specs:
        qm = Q_META[qkey]
        a = ease_out((t - delay) / 0.30)
        if a <= 0.01:
            continue
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.015",
                                    facecolor=qm["dark_fill"], edgecolor=qm["color"], lw=2.6, alpha=a))
        ax.add_patch(Rectangle((x0, y0 + h - 0.075), w, 0.075, facecolor=qm["color"], alpha=0.25 * a))
        ax.text(x0 + 0.02, y0 + h - 0.038, f"{qm['name']}   （{qm['nick']}）",
                color=qm["color"], fontsize=14.2, fontweight="bold", va="center", alpha=a)
        ax.text(x0 + 0.02, y0 + h - 0.115, sub, color="#E2E8F0", fontsize=11.2, fontweight="bold", va="top", alpha=a)
        ax.text(x0 + 0.02, y0 + h - 0.185, bullets, color=TEXT_LIGHT, fontsize=11.0, va="top", linespacing=1.48, alpha=a)

    draw_progress_bar(fig, total_frac, "第 6 幕：临床床旁 2×2 四象限精准分诊行动地图（一图带走）")
    arr = fig_to_rgb_array(fig)
    plt.close(fig)
    return arr


def render_static_4case_ct_board(ct_data: dict[str, dict], out_png: Path) -> None:
    """High-res light-theme 4-column side-by-side REAL CT comparison board for Slide 3 of the explainer PPTX."""
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), dpi=240, facecolor="#F8FAFC")
    fig.suptitle("四象限真实盲态病例（2026-02）平扫 CT 解剖一眼对比：上排=心脏四腔切面，下排=主肺动脉与气管切面",
                 fontsize=14.5, fontweight="bold", color="#0F294A", y=0.98)

    for j, qkey in enumerate(Q_ORDER):
        qm = Q_META[qkey]
        cd = ct_data[qkey]
        # Top: Heart 4-chamber
        ax0 = axes[0, j]
        ax0.imshow(cd["heart_img"])
        ax0.set_xticks([]); ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor(qm["color"]); sp.set_linewidth(3.0)
        ax0.set_title(
            f"{qm['name']}\n({cd['sex']} {cd['age']}岁 | {cd['icd']})\n"
            f"LA={cd['LA_mL']:.0f} mL · RA={cd['RA_mL']:.0f} mL · RV/LV={cd['RV_LV']:.2f}",
            fontsize=9.5, fontweight="bold", color="#0F294A", pad=8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=qm["color"], lw=1.6),
        )
        # Bottom: PA bifurcation
        ax1 = axes[1, j]
        ax1.imshow(cd["pa_img"])
        ax1.set_xticks([]); ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor(qm["color"]); sp.set_linewidth(3.0)
        ax1.set_xlabel(
            f"PA/Ao={cd['PA_Ao']:.2f} · BV5%={cd['BV5']:.1f}% · 气管球形度={cd['Trach']:.3f}\n"
            f"P_RH={cd['P_A']:.2f}  |  P_AF={cd['P_B']:.2f}",
            fontsize=9.2, fontweight="bold", color="#1E293B", labelpad=6,
        )

    fig.text(0.5, 0.015,
             "色彩图例：上排四心腔（■ 紫=左心房 LA   ■ 青=右心房 RA   ■ 橙=右心室 RV   ■ 绿=左心室 LV）    |    "
             "下排大血管（■ 金=主肺动脉 PA   ■ 红=胸主动脉 Ao   ■ 蓝=主气管 Trachea）",
             ha="center", va="center", fontsize=10.2, fontweight="bold", color="#334155")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.09, wspace=0.10, hspace=0.14)
    fig.savefig(out_png, dpi=240, bbox_inches="tight", facecolor="#F8FAFC")
    plt.close(fig)


def build_companion_ppt(keyframes: dict[str, Path], ct_board_png: Path, out_paths: list[Path]) -> None:
    """Build an ultra-visual 8-slide standalone Four-Quadrant Explainer PPTX."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    C_NAVY_DARK = RGBColor(0x0A, 0x19, 0x2F)
    C_NAVY = RGBColor(0x0F, 0x29, 0x4A)
    C_STEEL = RGBColor(0x1E, 0x5B, 0x94)
    C_BG = RGBColor(0xF6, 0xF8, 0xFB)
    C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
    C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
    C_MUTED = RGBColor(0x47, 0x55, 0x69)
    C_SUB = RGBColor(0x94, 0xA3, 0xB8)
    C_SKY = RGBColor(0x38, 0xBD, 0xF8)
    C_AMBER = RGBColor(0xD9, 0x77, 0x06)
    C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)
    C_RED = RGBColor(0xDC, 0x26, 0x26)
    C_TEAL = RGBColor(0x0D, 0x94, 0x88)
    FONT = "Microsoft YaHei"
    N_TOT = 9

    def bg(sl, col):
        f = sl.background.fill; f.solid(); f.fore_color.rgb = col

    def rect(sl, l, t, w, h, fill, border=None, bpt=0.8, rnd=False):
        s = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rnd else MSO_SHAPE.RECTANGLE, l, t, w, h)
        s.fill.solid(); s.fill.fore_color.rgb = fill
        if border:
            s.line.color.rgb = border; s.line.width = Pt(bpt)
        else:
            s.line.fill.background()
        if rnd:
            try: s.adjustments[0] = 0.04
            except Exception: pass
        return s

    def txt(sl, l, t, w, h, text, fsz=12, bold=False, col=C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, ls=1.20):
        tb = sl.shapes.add_textbox(l, t, w, h)
        tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = valign
        tf.margin_left = Inches(0.05); tf.margin_right = Inches(0.05)
        tf.margin_top = Inches(0.02); tf.margin_bottom = Inches(0.02)
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align; p.line_spacing = ls
            r = p.add_run(); r.text = line; r.font.name = FONT; r.font.size = Pt(fsz); r.font.bold = bold; r.font.color.rgb = col
        return tb

    def fit_img(sl, path: Path, l, t, mw, mh, frame_col=C_WHITE, border_col=C_BORDER):
        rect(sl, l, t, mw, mh, frame_col, border=border_col, bpt=0.9, rnd=True)
        pad = Inches(0.06)
        aw, ah = mw - 2 * pad, mh - 2 * pad
        with Image.open(path) as im:
            iw, ih = im.size
        ir, br = iw / ih, aw / ah
        if ir > br:
            dw, dh = aw, aw / ir
        else:
            dh, dw = ah, ah * ir
        sl.shapes.add_picture(str(path), l + (mw - dw) / 2, t + (mh - dh) / 2, width=dw, height=dh)

    def header(sl, tag, title, sub, pno):
        bg(sl, C_BG)
        rect(sl, Inches(0), Inches(0), Inches(13.333), Inches(0.07), C_NAVY)
        pill = rect(sl, Inches(0.42), Inches(0.18), Inches(1.95), Inches(0.30), C_STEEL, rnd=True)
        pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = pill.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = tag; r.font.name = FONT; r.font.size = Pt(10); r.font.bold = True; r.font.color.rgb = C_WHITE
        txt(sl, Inches(2.50), Inches(0.14), Inches(10.45), Inches(0.40), title, fsz=18.5, bold=True, col=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        txt(sl, Inches(0.42), Inches(0.55), Inches(12.50), Inches(0.28), sub, fsz=10.3, col=C_MUTED)
        rect(sl, Inches(0.42), Inches(0.87), Inches(12.50), Inches(0.015), C_BORDER)
        rect(sl, Inches(0.42), Inches(7.12), Inches(12.50), Inches(0.01), C_BORDER)
        txt(sl, Inches(0.42), Inches(7.15), Inches(10.5), Inches(0.26),
            "四象限心肺表型直观图解专刊  |  配套 1080p 动态解说视频：四象限心肺表型动态可视化图解_2026.mp4", fsz=8.8, col=C_SUB)
        txt(sl, Inches(11.6), Inches(7.15), Inches(1.32), Inches(0.26), f"{pno:02d} / {N_TOT:02d}", fsz=9.5, bold=True, col=C_STEEL, align=PP_ALIGN.RIGHT)

    # Slide 1: Cover Hero with "Two Engines" Metaphor
    s1 = prs.slides.add_slide(blank)
    bg(s1, C_NAVY_DARK)
    rect(s1, Inches(0), Inches(0), Inches(0.22), Inches(7.5), C_SKY)
    txt(s1, Inches(0.8), Inches(0.75), Inches(11.8), Inches(0.50),
        "一图看懂核心临床发现 · 专题可视化图解", fsz=14, bold=True, col=C_SKY)
    txt(s1, Inches(0.8), Inches(1.30), Inches(11.8), Inches(1.25),
        "单次平扫胸部 CT「二维正交心肺四象限」\n怎么切？长什么样？为什么临床价值巨大？",
        fsz=30, bold=True, col=C_WHITE, ls=1.28)
    txt(s1, Inches(0.8), Inches(2.85), Inches(11.5), Inches(0.55),
        "最直观的理解方式：把慢阻肺患者胸腔内的心肺系统想象成两台相互独立的引擎——",
        fsz=14.5, col=RGBColor(0xCB, 0xD5, 0xE1))

    # 4 intuitive metaphor boxes
    mboxes = [
        ("Q0 双轴低危", C_SKY, "两台引擎都稳", "右心正常 + 左房正常\n占 63.8%，多器官衰竭仅 5.9%"),
        ("Q1 右心-呼衰", C_AMBER, "只坏“呼吸-右心引擎”", "肺动脉高压+右心扩+刀鞘气管\n呼衰 46% · 机械通气 14%"),
        ("Q2 左房-房颤", C_PURPLE, "只坏“左房电路引擎”", "左房球形暴涨 · 呼衰竟为 0%!\n房颤 44% · 未来心血管 47%"),
        ("Q3 双心极高危", C_RED, "两台引擎一起崩溃", "四心腔全扩 + 肺动脉高压\n任一受累 84% · BNP 1,370"),
    ]
    for i, (t0, col, nick, desc) in enumerate(mboxes):
        lx = Inches(0.80 + i * 3.00)
        rect(s1, lx, Inches(3.65), Inches(2.80), Inches(2.45), RGBColor(0x11, 0x22, 0x40), border=col, bpt=1.8, rnd=True)
        rect(s1, lx, Inches(3.65), Inches(2.80), Inches(0.08), col)
        txt(s1, lx + Inches(0.14), Inches(3.84), Inches(2.52), Inches(0.42), t0, fsz=16, bold=True, col=col)
        txt(s1, lx + Inches(0.14), Inches(4.30), Inches(2.52), Inches(0.38), nick, fsz=12.5, bold=True, col=C_WHITE)
        txt(s1, lx + Inches(0.14), Inches(4.78), Inches(2.52), Inches(1.15), desc, fsz=10.5, col=RGBColor(0xCB, 0xD5, 0xE1), ls=1.35)
    txt(s1, Inches(0.8), Inches(6.55), Inches(11.8), Inches(0.45),
        "提示：配套 56 秒 1080p 动态解说视频已同步生成（四象限心肺表型动态可视化图解_2026.mp4），可直接插入任意汇报 PPT 播放。",
        fsz=11.0, col=C_SUB)

    # Slide 2: Act 1 Keyframe (How the 2 axes cut the 4 rooms)
    s2 = prs.slides.add_slide(blank)
    header(s2, "图解 1 / 坐标构建", "两根正交坐标轴如何切出四个临床房间？",
           "横轴为右心–呼衰轴 (P_RH，慢阻肺本病失代偿)，纵轴为左房–房颤轴 (P_AF，左心共病重构)，锁定阈值（0.188 / 0.178）划出 Q0–Q3", 2)
    fit_img(s2, keyframes["act1"], Inches(0.42), Inches(0.98), Inches(12.50), Inches(6.02), frame_col=C_NAVY_DARK, border_col=C_NAVY)

    # Slide 3: Real CT 4-Case Side-by-Side Comparison Board!
    s3 = prs.slides.add_slide(blank)
    header(s3, "图解 2 / 真 CT 对比", "一眼看穿四个象限：4 位真实盲态患者的胸部 CT 四腔与肺动脉并排对比",
           "来自盲态外部队列 2026-02 的 4 位真实患者——无需公式，仅凭肉眼对比心房/右室/主肺动脉大小即可区分 Q0–Q3", 3)
    fit_img(s3, ct_board_png, Inches(0.42), Inches(0.98), Inches(12.50), Inches(6.02))

    # Slide 4: Q0 & Q1 Deep Dive
    s4 = prs.slides.add_slide(blank)
    header(s4, "图解 3 / Q0 vs Q1", "Q0（双轴平安）→ Q1（右心-呼衰主导）：缺氧性肺心病如何压迫左室？",
           "对比左图平安基准与右图 Q1 特写：Q1 患者左房仍正常（52 mL），但右房暴涨至 164 mL、RV/LV=2.32、PA/Ao=0.76", 4)
    fit_img(s4, keyframes["q0"], Inches(0.42), Inches(1.02), Inches(6.14), Inches(5.15), frame_col=C_NAVY_DARK, border_col=C_SKY)
    fit_img(s4, keyframes["q1"], Inches(6.78), Inches(1.02), Inches(6.14), Inches(5.15), frame_col=C_NAVY_DARK, border_col=C_AMBER)
    rect(s4, Inches(0.42), Inches(6.28), Inches(12.50), Inches(0.74), C_WHITE, border=C_AMBER, bpt=1.0, rnd=True)
    txt(s4, Inches(0.56), Inches(6.34), Inches(12.22), Inches(0.62),
        "核心对照记忆：从 Q0 滑向 Q1 是沿横轴向右移动（仅右心–呼衰轴 P_RH 升高）——肺气肿与微血管修剪 (BV5%↓) 引发主肺动脉扩张与右心高压，"
        "住院呼衰率从 8.5% 飙升至 46.3%、机械通气从 1.9% 飙升至 13.8% (7.3×)，但左心房不扩大 (54.9 mL)、未来心血管风险未升高！",
        fsz=10.3, bold=True, col=C_NAVY, ls=1.24)

    # Slide 5: Q2 & Q3 Deep Dive
    s5 = prs.slides.add_slide(blank)
    header(s5, "图解 4 / Q2 vs Q3", "Q2（左房-房颤主导）→ Q3（双心全局风暴）：左心共病重构与双重打击",
           "Q2 由高血压/冠心病/隐匿 HFpEF 等左心共病驱动（两大外部队列呼衰均 0%），却爆发房颤与 47% 远期心血管事件；Q3 为本病+共病双风暴", 5)
    fit_img(s5, keyframes["q2"], Inches(0.42), Inches(1.02), Inches(6.14), Inches(5.15), frame_col=C_NAVY_DARK, border_col=C_PURPLE)
    fit_img(s5, keyframes["q3"], Inches(6.78), Inches(1.02), Inches(6.14), Inches(5.15), frame_col=C_NAVY_DARK, border_col=C_RED)
    rect(s5, Inches(0.42), Inches(6.28), Inches(12.50), Inches(0.74), C_WHITE, border=C_PURPLE, bpt=1.0, rnd=True)
    txt(s5, Inches(0.56), Inches(6.34), Inches(12.22), Inches(0.62),
        "核心对照记忆：Q2 是沿纵轴向上移动（仅左房–房颤轴 P_AF 升高）——左心共病推高 NT-proBNP 至 1,126 pg/mL 并引爆房颤与心血管事件 (aOR=4.93, 盲态5.15)，"
        "但呼吸系统安稳；Q3 则是慢阻肺肺心病与左心心血管共病双重叠加，任一器官受累高达 84.3%、NT-proBNP 达 1,370 pg/mL！",
        fsz=10.3, bold=True, col=C_NAVY, ls=1.24)

    # Slide 6: Act 4 Keyframe (Q1 vs Q2 Butterfly Double Dissociation!)
    s6 = prs.slides.add_slide(blank)
    header(s6, "图解 5 / 双向双分离", "最容易混淆的 Q1 vs Q2：一张镜像蝴蝶图彻底看清两者的本质区别",
           "横断面临床诊断、客观血浆 NT-proBNP、住院机械通气、放射科盲态报告与前瞻性未来事件全部呈镜像双分离！", 6)
    fit_img(s6, keyframes["act4"], Inches(0.42), Inches(0.98), Inches(12.50), Inches(6.02), frame_col=C_NAVY_DARK, border_col=C_NAVY)

    # Slide 7 (NEW): Act Expert Keyframe (Comorbidity Etiology Proof)
    s6b = prs.slides.add_slide(blank)
    header(s6b, "图解 6 / 专家病因追问", "为什么左房增大不是慢阻肺本身所致，却必须在肺 CT 上单列「左房–房颤轴」？",
           "NEJM / CHEST / EHJ 顶刊证据 + 本队列 961 例实测数据：单纯肺气肿让左心缩小，P_AF 零成本揪出被喘憋遮蔽的高血压/冠心病/HFpEF 左心共病", 7)
    fit_img(s6b, keyframes["act_expert"], Inches(0.42), Inches(0.98), Inches(12.50), Inches(6.02), frame_col=C_NAVY_DARK, border_col=C_NAVY)

    # Slide 8: Act 5 Keyframe (2x2 Clinical Bedside Action Map)
    s7 = prs.slides.add_slide(blank)
    header(s7, "图解 7 / 床旁分诊", "临床实用总结：拿到 CT 四象限坐标后，医生下一步该怎么做？",
           "严格按照二维坐标系方位排布（上 = 左房–房颤轴 P_AF 高 · 右 = 右心–呼衰轴 P_RH 高），精准指导差异化检查与多学科干预", 8)
    fit_img(s7, keyframes["act5"], Inches(0.42), Inches(0.98), Inches(12.50), Inches(6.02), frame_col=C_NAVY_DARK, border_col=C_NAVY)

    # Slide 9: How to compute in 1 second (Equations + Video Guide)
    s8 = prs.slides.add_slide(blank)
    header(s8, "图解 8 / 一秒计算", "如何从一张平扫胸部 CT 一秒算出患者属于哪个象限？",
           "无需黑箱模型：仅需 Nomogram-RH5 与 Nomogram-AF5 两条 5 特征闭式线性公式即可实时计算 (P_RH, P_AF) 坐标", 9)

    rect(s8, Inches(0.42), Inches(1.10), Inches(6.05), Inches(2.70), C_WHITE, border=C_AMBER, bpt=1.5, rnd=True)
    rect(s8, Inches(0.42), Inches(1.10), Inches(6.05), Inches(0.08), C_AMBER)
    txt(s8, Inches(0.58), Inches(1.26), Inches(5.75), Inches(0.35), "第 1 步：右心–呼衰轴 Nomogram-RH5（盲态 AUC = 0.941）", fsz=12.8, bold=True, col=C_AMBER)
    txt(s8, Inches(0.58), Inches(1.68), Inches(5.75), Inches(1.95),
        "Logit(P_RH) = 25.805 + 8.273·(PA/Ao) + 0.0224·RA_mL\n"
        "            + 2.006·(RV/LV) − 0.267·BV5% − 26.367·Trachea_Sph\n\n"
        "P_RH = 1 / (1 + exp(−Logit(P_RH)))\n"
        "▶ 判定警戒线：P_RH ≥ 0.188  →  进入右侧（Q1 或 Q3，本病肺心呼衰高危）",
        fsz=10.5, col=C_TEXT, ls=1.32)

    rect(s8, Inches(6.86), Inches(1.10), Inches(6.05), Inches(2.70), C_WHITE, border=C_PURPLE, bpt=1.5, rnd=True)
    rect(s8, Inches(6.86), Inches(1.10), Inches(6.05), Inches(0.08), C_PURPLE)
    txt(s8, Inches(7.02), Inches(1.26), Inches(5.75), Inches(0.35), "第 2 步：左房–房颤轴 Nomogram-AF5（盲态 AUC = 0.944）", fsz=12.8, bold=True, col=C_PURPLE)
    txt(s8, Inches(7.02), Inches(1.68), Inches(5.75), Inches(1.95),
        "Logit(P_AF) = −51.156 + 0.0484·LA_mL + 19.464·LA_Sph\n"
        "            + 0.0994·RA_Diam + 6.304·CTR + 44.551·Myo_Sph\n\n"
        "P_AF = 1 / (1 + exp(−Logit(P_AF)))\n"
        "▶ 判定警戒线：P_AF ≥ 0.178  →  进入上方（Q2 或 Q3，左心共病房颤高危）",
        fsz=10.5, col=C_TEXT, ls=1.32)

    rect(s8, Inches(0.42), Inches(4.06), Inches(12.50), Inches(2.85), RGBColor(0x0A, 0x19, 0x2F), border=C_TEAL, bpt=1.8, rnd=True)
    txt(s8, Inches(0.65), Inches(4.24), Inches(12.0), Inches(0.42),
        "第 3 步：直接对照判定规则 & 配套无声/配音双版 1080p 动态视频", fsz=14.0, bold=True, col=C_SKY)
    txt(s8, Inches(0.65), Inches(4.74), Inches(12.0), Inches(2.00),
        "• 若 P_RH < 0.188 且 P_AF < 0.178  →  Q0 双轴低危（常规门诊随访）\n"
        "• 若 P_RH ≥ 0.188 且 P_AF < 0.178  →  Q1 右心–呼衰主导型（慢阻肺本病失代偿：防呼衰、机械通气与 1 年呼吸重入院）\n"
        "• 若 P_RH < 0.188 且 P_AF ≥ 0.178  →  Q2 左房–房颤主导型（左心心血管共病驱动：防房颤卒中、HFpEF 淤血与远期心血管事件）\n"
        "• 若 P_RH ≥ 0.188 且 P_AF ≥ 0.178  →  Q3 双心全局失代偿型（本病 + 共病双重打击：呼吸+心内科重症联合强化管理）\n\n"
        "▶ 同步交付：1080p 无声版（四象限心肺表型动态可视化图解_2026.mp4） + 配音解说版（四象限心肺表型动态可视化图解_配音解说版_2026.mp4）",
        fsz=11.3, col=C_WHITE, ls=1.38)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(p))
        print(f"Saved {len(prs.slides)}-slide Four-Quadrant Explainer PPTX -> {p}")


def _render_frame_job(args):
    seg_name, t_local, total_frac, ext02_dict, ct_data = args
    ext02 = pd.DataFrame(ext02_dict)
    if seg_name == "act1":
        return render_act1_axes_intro(t_local, total_frac)
    if seg_name == "act2":
        return render_act2_scatter_populate(t_local, ext02, total_frac)
    if seg_name in ("q0", "q1", "q2", "q3"):
        qi = {"q0": 0, "q1": 1, "q2": 2, "q3": 3}[seg_name]
        return render_act3_quadrant_spotlight(Q_ORDER[qi], qi, t_local, ext02, ct_data, total_frac)
    if seg_name == "act4":
        return render_act4_butterfly_double_dissociation(t_local, total_frac)
    if seg_name == "act_expert":
        return render_act_expert_comorbidity_etiology(t_local, total_frac)
    return render_act5_triage_summary(t_local, total_frac)


def main() -> None:
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    preview_only = "--preview-only" in sys.argv
    OUT_VIS_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Loading blind-external 2026-02 quadrant scores & 4 real 3D CT 16-ROI slices...", flush=True)
    qdf = pd.read_csv(QUAD_SCORES_CSV)
    ext02 = qdf[qdf["cohort"] == "2026-02"].copy().reset_index(drop=True)
    ct_data = load_4_real_ct_overlays()

    # Render static 4-case CT comparison board for PPT Slide 3
    ct_board_png = OUT_VIS_DIR / "four_quadrants_4case_real_ct_comparison_board.png"
    render_static_4case_ct_board(ct_data, ct_board_png)
    print(f"   Saved 4-case real CT comparison board -> {ct_board_png}", flush=True)

    segs = [
        ("act1", 8.0),
        ("act2", 7.0),
        ("q0", 6.5),
        ("q1", 6.5),
        ("q2", 6.5),
        ("q3", 6.5),
        ("act4", 8.5),
        ("act_expert", 9.5),
        ("act5", 6.5),
    ]
    ext02_dict = ext02[["Quadrant", "P_AxisA_RightHeart_RespFail", "P_AxisB_LeftAtrial_AF"]].to_dict(orient="list")
    keyframes: dict[str, Path] = {}

    if preview_only:
        print("2. [--preview-only] Rendering 9 settled HD keyframes...", flush=True)
        for idx, (seg_name, _) in enumerate(segs):
            rgb = _render_frame_job((seg_name, 0.92, (idx + 0.9) / len(segs), ext02_dict, ct_data))
            kf_path = OUT_VIS_DIR / f"keyframe_{seg_name}.png"
            Image.fromarray(rgb).save(kf_path)
            keyframes[seg_name] = kf_path
        print("3. Building 9-slide standalone Four-Quadrant Visual Explainer PPTX...", flush=True)
        ppt_paths = [
            WS_DIR / "四象限心肺表型直观图解专刊_2026.pptx",
            OUT_VIS_DIR / "四象限心肺表型直观图解专刊_2026.pptx",
        ]
        if ART_DIR and ART_DIR.exists():
            ppt_paths.append(ART_DIR / "四象限心肺表型直观图解专刊_2026.pptx")
        build_companion_ppt(keyframes, ct_board_png, ppt_paths)
        print("PREVIEW KEYFRAMES & PPTX READY FOR VISUAL INSPECTION!")
        return

    # Full 1080p MP4 video (24 FPS, 65.5 seconds) with 8-worker multiprocessing!
    fps = 24
    total_frames = sum(int(round(d * fps)) for _, d in segs)
    mp4_ws = WS_DIR / "四象限心肺表型动态可视化图解_2026.mp4"
    mp4_rep = OUT_VIS_DIR / "四象限心肺表型动态可视化图解_2026.mp4"

    print(f"2. Rendering 1080p HD Animated Explainer Video ({total_frames} frames @ {fps} FPS = {total_frames/fps:.1f}s) using 8 workers...", flush=True)
    writer = imageio.get_writer(
        str(mp4_ws),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=8,
    )

    frame_idx = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for seg_name, dur in segs:
            n_f = int(round(dur * fps))
            jobs = []
            for k in range(n_f):
                t_local = k / max(1, n_f - 1)
                total_frac = (frame_idx + k) / max(1, total_frames - 1)
                jobs.append((seg_name, t_local, total_frac, ext02_dict, ct_data))
            print(f"   Rendering segment [{seg_name}] ({n_f} frames)...", flush=True)
            kf_target = int(n_f * 0.90)
            for k, rgb in enumerate(pool.map(_render_frame_job, jobs, chunksize=4)):
                writer.append_data(rgb)
                if k == kf_target:
                    kf_path = OUT_VIS_DIR / f"keyframe_{seg_name}.png"
                    Image.fromarray(rgb).save(kf_path)
                    keyframes[seg_name] = kf_path
            frame_idx += n_f

    writer.close()
    shutil.copy2(mp4_ws, mp4_rep)
    if ART_DIR and ART_DIR.exists():
        shutil.copy2(mp4_ws, ART_DIR / "四象限心肺表型动态可视化图解_2026.mp4")
    print(f"   Saved 1080p MP4 ({mp4_ws.stat().st_size / 1e6:.2f} MB) -> {mp4_ws}", flush=True)

    print("3. Building 8-slide standalone Four-Quadrant Visual Explainer PPTX...", flush=True)
    ppt_paths = [
        WS_DIR / "四象限心肺表型直观图解专刊_2026.pptx",
        OUT_VIS_DIR / "四象限心肺表型直观图解专刊_2026.pptx",
    ]
    if ART_DIR and ART_DIR.exists():
        ppt_paths.append(ART_DIR / "四象限心肺表型直观图解专刊_2026.pptx")
    build_companion_ppt(keyframes, ct_board_png, ppt_paths)
    print("\nALL FOUR-QUADRANT VISUALIZATION ASSETS (1080p MP4 + 8-SLIDE PPTX) COMPLETED!")


if __name__ == "__main__":
    main()
