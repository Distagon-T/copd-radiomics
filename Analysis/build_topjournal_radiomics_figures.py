#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
顶刊投稿版全套 8 幅 300-DPI 影像组学核心出版图件一键生成器
(build_topjournal_radiomics_figures.py)
=========================================================================================
100% 源自已通过严格物理校准的 V2 清洁特征空间（CleanBio_129 129D / CleanFull_V2 2,184D）与
全人群零剔除留出批次验证数据，生成 8 幅 *Radiology* / *Lancet Digital Health* 级 300-DPI 图件：
  - Fig 1 : 多模型留出集 ROC 曲线与 95% Bootstrap 置信带（P1房颤 / P4呼衰 / P3肺心+J47跨病种 / S1早→晚半程气道谱系）
  - Fig 2 : 留出批次二维心肺四象限散点、实测患病率阶梯、BCOS 气道连续谱密度与临床决策曲线 (DCA Net Benefit)
  - Fig 3 : 三维度 15 特征床旁列线图 (Nomogram-RH5 / AF5 / Air5 精确 0–100 分标尺) + 留出校准曲线 (Calibration)
  - Fig 4 : 全队列 (N=1,589) 22 项核心 V2 物理与纹理特征 Spearman 聚类热图 + 六大解剖模块间相关矩阵 + 跨模态耦合 Top 12
  - Fig 5 : 四大核心终点最终 L1-LASSO 标准化回归系数棒棒糖森林图（含 5 折稳定入选频次与解剖域配色）
  - Fig 6 : 内部留出批次 2026-02 四象限代表患者真实三维平扫 CT 四心腔与主肺动脉分叉切面图谱
  - Fig 7 : 慢性气道疾病连续谱 (Pure J47 → BCOS → Pure J44) 真实平扫 CT + 1.0 mm LoG 管周滤波响应热图 + 六维雷达图谱
  - Fig 8 : 六大类 V2 物理算子留出单变量验证、961 例共病病因对比、协变量校正 0-Hit NT-proBNP 与 Firth 惩罚纵向森林图

输出目录：
  D:\\copd-radiomics\\SingleScan_TriDim_CT_Submission_2026\\03_figures\\
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.ndimage import binary_erosion, gaussian_laplace
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr
import SimpleITK as sitk
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_curve
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r"D:\copd-radiomics")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Analysis"))

from export_forensic_patient_scores_and_docx import render_ct_pair_for_patient  # noqa: E402
from run_forensic_reanalysis_p0_to_p3 import (  # noqa: E402
    OUT_DIR as VERIF_REPORT_DIR,
    SEED,
    build_clean_1589_dataset,
    build_clean_endpoints,
    calibration_intercept_slope,
    delong_delta_ci,
    fit_eval_simple_logistic,
)
from run_icd_high_auc_phenotyping import (  # noqa: E402
    fit_calibrated_phenotyper,
    predict_calibrated_phenotyper,
    safe_auc,
)
from run_unified_three_direction_study import bootstrap_auc_ci  # noqa: E402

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

PKG_DIR = ROOT / "SingleScan_TriDim_CT_Submission_2026"
FIG_DIR = PKG_DIR / "03_figures"
DATA_DIR = PKG_DIR / "01_data"


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def bootstrap_roc_band(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 300, seed: int = SEED):
    """Compute ROC curve + pointwise 95% CI TPR band on a 201-point FPR grid."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    fpr_grid = np.linspace(0.0, 1.0, 201)
    fpr, tpr, _ = roc_curve(y, s)
    tpr_main = np.interp(fpr_grid, fpr, tpr)
    tpr_main[0], tpr_main[-1] = 0.0, 1.0

    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    tprs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        fp, tp, _ = roc_curve(y[idx], s[idx])
        ti = np.interp(fpr_grid, fp, tp)
        ti[0], ti[-1] = 0.0, 1.0
        tprs.append(ti)
    arr = np.vstack(tprs)
    return fpr_grid, tpr_main, np.percentile(arr, 2.5, axis=0), np.percentile(arr, 97.5, axis=0)


def compute_dca_net_benefit(y_true: np.ndarray, prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    n = float(len(y))
    nbs = []
    for pt in thresholds:
        pred = p >= pt
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        nbs.append(tp / n - fp / n * (pt / max(1e-6, 1.0 - pt)))
    return np.asarray(nbs, dtype=float)


def build_nomogram_bundle_from_json(X_tr_phys: np.ndarray, eq_entry: dict) -> dict:
    """Build exact 0-100 Point Bedside Nomogram bundle directly from locked table6 closed-form weights."""
    med = np.nanmedian(X_tr_phys, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X_tr_phys), X_tr_phys, med)
    lo = np.percentile(X_imp, 1.0, axis=0)
    hi = np.percentile(X_imp, 99.0, axis=0)

    feat_order = eq_entry["features"]
    beta_phys = np.array([float(eq_entry["weights_raw"][k]) for k in feat_order], dtype=float)
    beta0_phys = float(eq_entry["intercept_raw"])

    spans = np.abs(beta_phys * (hi - lo))
    max_span = float(np.max(spans)) if np.max(spans) > 1e-12 else 1.0
    x_zero_pts = np.where(beta_phys >= 0, lo, hi)
    pts_per_unit = (100.0 / max_span) * beta_phys
    logit_at_zero_total_pts = beta0_phys + float(np.sum(beta_phys * x_zero_pts))
    logit_per_point = max_span / 100.0

    return {
        "med": med, "lo": lo, "hi": hi,
        "beta_phys": beta_phys, "beta0_phys": beta0_phys,
        "x_zero_pts": x_zero_pts, "pts_per_unit": pts_per_unit,
        "max_var_pts": 100.0 * spans / max_span,
        "logit_at_zero_total_pts": logit_at_zero_total_pts,
        "logit_per_point": logit_per_point,
    }


def predict_bedside_nomogram(bundle: dict, X_te_phys: np.ndarray) -> np.ndarray:
    X_imp = np.where(np.isfinite(X_te_phys), X_te_phys, bundle["med"])
    logits = bundle["beta0_phys"] + X_imp @ bundle["beta_phys"]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def draw_single_nomogram_panel(ax, title: str, specs: list[tuple], bundle: dict, accent: str, prob_ticks: list[float], lang: str = "zh"):
    """Render classic Radiology / Lancet 0-100 Point Bedside Nomogram ruler panel (supports 'zh' and pure 'en')."""
    is_en = (lang == "en")
    ax.set_facecolor("white")
    ax.set_xlim(-40, 108)
    n_v = len(specs)
    y_pts = n_v + 2.4
    y_tot = 1.25
    y_prob = 0.25
    ax.set_ylim(-0.35, y_pts + 0.85)
    ax.axis("off")
    ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F294A", loc="left", pad=8)

    # Top 0-100 Points Ruler
    ax.plot([0, 100], [y_pts, y_pts], color="#0F294A", lw=1.8)
    ax.text(-3.5, y_pts, "Points" if is_en else "单项积分 (Points)", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#0F294A")
    for pt in range(0, 101, 20):
        ax.plot([pt, pt], [y_pts, y_pts + 0.16], color="#0F294A", lw=1.2)
        ax.text(pt, y_pts + 0.22, str(pt), ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F294A")

    # Variable Rulers (clean endpoint fallback for very short bars to prevent tick collisions)
    for idx_v, (_col, lbl_cn, _sc, ticks) in enumerate(specs):
        yv = y_pts - 1.0 - idx_v * 0.96
        max_p = float(bundle["max_var_pts"][idx_v])
        x0_val = float(bundle["x_zero_pts"][idx_v])
        ppu = float(bundle["pts_per_unit"][idx_v])
        draw_p = max(max_p, 1.2)
        ax.plot([0, draw_p], [yv, yv], color=accent, lw=2.0)
        ax.text(-3.5, yv, lbl_cn, ha="right", va="center", fontsize=8.4, color="#1E293B", fontweight="bold")
        if max_p < 13.0:
            v_lo = float(bundle["lo"][idx_v])
            v_hi = float(bundle["hi"][idx_v])
            v_left = x0_val
            v_right = v_hi if abs(v_left - v_lo) < 1e-9 else v_lo
            fmt_v = lambda vv: f"{vv:.2f}" if abs(vv) < 2.5 else (f"{vv:.1f}" if abs(vv) < 20 else f"{int(round(vv))}")
            ax.plot([0.0, 0.0], [yv - 0.13, yv + 0.13], color=accent, lw=1.15)
            ax.plot([draw_p, draw_p], [yv - 0.13, yv + 0.13], color=accent, lw=1.15)
            if draw_p < 6.0:
                u_s = "pts" if is_en else "分"
                ax.text(draw_p + 1.8, yv, f"{fmt_v(v_left)} → {fmt_v(v_right)} (0–{max_p:.1f} {u_s})",
                        ha="left", va="center", fontsize=7.3, color="#475569")
            else:
                ax.text(0.0, yv - 0.20, fmt_v(v_left), ha="center", va="top", fontsize=7.3, color="#334155")
                ax.text(draw_p, yv - 0.20, fmt_v(v_right), ha="center", va="top", fontsize=7.3, color="#334155")
        else:
            last_tx = -999.0
            for tk in ticks:
                pt_tk = float(ppu * (tk - x0_val))
                if pt_tk < -1.5 or pt_tk > max_p + 1.5:
                    continue
                pt_cl = float(np.clip(pt_tk, 0.0, max_p))
                ax.plot([pt_cl, pt_cl], [yv - 0.13, yv + 0.13], color=accent, lw=1.15)
                if abs(pt_cl - last_tx) >= 8.0:
                    tk_s = f"{tk:.2f}" if (abs(tk) < 3 and tk != int(tk)) else (f"{tk:.1f}" if tk != int(tk) else f"{int(tk)}")
                    ax.text(pt_cl, yv - 0.20, tk_s, ha="center", va="top", fontsize=7.5, color="#334155")
                    last_tx = pt_cl

    # Total Points Axis
    tot_max = float(np.ceil(np.sum(bundle["max_var_pts"]) / 20.0) * 20.0)
    tot_max = max(tot_max, 100.0)
    ax.plot([0, 100], [y_tot, y_tot], color="#1E293B", lw=1.8)
    ax.text(-3.5, y_tot, "Total Points" if is_en else "总积分 (Total Points)", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#0F294A")
    step_t = max(20, int(round(tot_max / 5.0 / 10.0) * 10))
    for tp in range(0, int(tot_max) + 1, step_t):
        xp = 100.0 * tp / tot_max
        ax.plot([xp, xp], [y_tot - 0.14, y_tot + 0.14], color="#1E293B", lw=1.1)
        ax.text(xp, y_tot - 0.20, str(tp), ha="center", va="top", fontsize=7.8, color="#1E293B")

    # Calibrated Risk Probability Axis mapped onto Total Points coordinate
    l0 = float(bundle["logit_at_zero_total_pts"])
    lpp = float(bundle["logit_per_point"])
    prob_pts = []
    for pr in prob_ticks:
        logit_pr = float(np.log(pr / (1.0 - pr)))
        tp_req = (logit_pr - l0) / max(1e-8, lpp)
        xp = 100.0 * tp_req / tot_max
        if 0.0 <= xp <= 100.0:
            prob_pts.append((xp, pr))
    if len(prob_pts) >= 2:
        ax.plot([prob_pts[0][0], prob_pts[-1][0]], [y_prob, y_prob], color="#DC2626", lw=2.2)
        ax.text(-3.5, y_prob, "Calibrated Risk P" if is_en else "预测校准概率 (Risk P)", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#DC2626")
        last_px = -999.0
        for xp, pr in prob_pts:
            ax.plot([xp, xp], [y_prob - 0.15, y_prob + 0.15], color="#DC2626", lw=1.2)
            if abs(xp - last_px) >= 6.0:
                ax.text(xp, y_prob - 0.22, f"{int(round(pr*100))}%", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#DC2626")
                last_px = xp


def render_consort_qc_flowchart(cqc: dict, out_path: Path):
    """Render publication-grade 300-DPI CONSORT Cohort & Automated 4-Stage Image/Segmentation QC Flowchart (Fig 0)."""
    fig = plt.figure(figsize=(14.6, 9.2), facecolor="white")
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.90])
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    fig.suptitle(
        "图 0. 研究人群纳入、四级自动化影像/分割质量控制（QC）门禁与多批次验证 CONSORT 流程图\n"
        "（建模前自动剔除疑似造影剂增强 CT、连续 HU 空气截断/剂量报告伪序列及肺叶/心腔分割失真病例，全程零人工主观挑选）",
        fontsize=12.2, fontweight="bold", color="#0F294A", y=0.975,
    )

    def _box(xc, yc, w, h, title, body, edge="#1E3A8A", fill="#F8FAFC", tcol="#0F294A"):
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.6",
                                    facecolor=fill, edgecolor=edge, lw=1.8))
        ax.text(xc, yc + h * 0.22, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tcol)
        ax.text(xc, yc - h * 0.14, body, ha="center", va="center", fontsize=8.4, color="#334155", linespacing=1.35)

    def _arrow(x0, y0, x1, y1, col="#334155"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.6, color=col))

    b05, b02, b01 = cqc["by_batch"]["2026-05"], cqc["by_batch"]["2026-02"], cqc["by_batch"]["2026-01"]
    _box(33, 89, 54, 13,
         f"单中心 2013–2017 年三批次住院归档三维胸部 CT 总池 (N = {cqc['n_initial_total']:,})",
         f"开发批次 2026-05 (n = {b05['raw_total']:,})  |  内部留出批次 1 · 2026-02 (n = {b02['raw_total']})  |  内部留出批次 2 · 2026-01 (n = {b01['raw_total']})",
         edge="#0F294A", fill="#EFF6FF", tcol="#0F294A")

    _box(77, 67, 40, 26,
         f"建模前四级自动化影像与分割 QC 门禁剔除 (共剔除 n = {cqc['n_excluded_total']})",
         f"① 疑似造影剂增强 CT（主动脉/肺动脉/心肌均值 > 100 HU）：n = {cqc['excluded_step1_contrast_ct_gt100HU']}\n"
         f"② 连续 HU 缺失/剂量报告序列或空气截断 (Perc15 ≤ -1000 HU)：n = {cqc['excluded_step2_corrupt_or_missing_continuous_HU']}\n"
         f"③ 肺叶分割零体积或严重塌陷（任一肺叶 ≤ 1 mL 或全肺 < 1 L）：n = {cqc['excluded_step3_zero_or_collapsed_pulmonary_lobe']}\n"
         f"④ 心腔分割坍缩 (≤ 5 mL) 或大量心包积液溢出 (≥ 400 mL)：n = {cqc['excluded_step4_cardiac_chamber_collapse_or_spillover']}\n"
         f"（分批次剔除：2026-05 剔除 {b05['excluded_total']} 例；2026-02 剔除 {b02['excluded_total']} 例；2026-01 剔除 {b01['excluded_total']} 例）",
         edge="#DC2626", fill="#FEF2F2", tcol="#991B1B")

    _arrow(33, 82.2, 33, 53.8, "#0F294A")
    _arrow(33, 67.0, 56.5, 67.0, "#DC2626")

    _box(33, 46, 54, 14,
         f"通过自动化 QC 的清洁非增强平扫胸部 CT 主分析队列 (N = {cqc['n_final_clean_total']:,})",
         f"三批次主诊断 J44 慢阻肺合计 n = {cqc['clean_J44_all3batches']} 例  |  主诊断 J47 支气管扩张 n = {cqc['clean_J47_dev2026_05']} 例  |  未归档主编码 n = {cqc['n_final_clean_total'] - cqc['clean_J44_all3batches'] - cqc['clean_J47_dev2026_05']} 例",
         edge="#0D9488", fill="#F0FDFA", tcol="#0F766E")

    cols_x = [16.0, 49.0, 82.0]
    for cx in cols_x:
        _arrow(33 if cx == 16.0 else (33 if cx == 49.0 else 48), 38.6, cx, 26.5, "#334155")

    _box(16.0, 14.5, 29.5, 22.5,
         f"开发批次 2026-05 (n = {b05['clean_total']:,})",
         f"• 全人群 J44 慢阻肺开发集：n = {b05['clean_J44']}\n"
         f"  （5 折 CV 锁定 L1-LASSO / 集成 / 列线图）\n"
         f"• 全人群 J47 支扩跨病种验证集：n = {b05['clean_J47']}\n"
         f"• 早→晚半程气道连续谱严格对半拆分 + BCOS",
         edge="#1D4ED8", fill="#EFF6FF", tcol="#1E3A8A")

    _box(49.0, 14.5, 29.5, 22.5,
         f"内部留出批次 1 · 2026-02 (n = {b02['clean_total']})",
         f"• 全人群零剔除 J44 主验证集：n = {b02['clean_J44']}\n"
         f"  （训练全程零接触：主终点 P1–P9 ROC、\n"
         f"   DCA 净获益、列线图校准与 0-Hit 偏相关）\n"
         f"• 关联 cohort848 回顾性生化与 Firth 随访",
         edge="#0D9488", fill="#F0FDFA", tcol="#0F766E")

    _box(82.0, 14.5, 29.5, 22.5,
         f"内部留出批次 2 · 2026-01 (n = {b01['clean_total']})",
         f"• 全人群零剔除 J44 第二留出集：n = {b01['clean_J44']}\n"
         f"  （全量透明公开 P1–P9 单指标、L1-LASSO、\n"
         f"   软秩集成、床旁列线图 AUC [95% CI]\n"
         f"   及小样本事件校准斜率与置信区间边界）",
         edge="#7C3AED", fill="#F5F3FF", tcol="#5B21B6")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_all_topjournal_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 94)
    print("GENERATING 8 PUBLICATION-GRADE TOP-JOURNAL RADIOMICS FIGURES (300 DPI, 100% V2 CLEAN DATA)")
    print("=" * 94)

    ds = build_clean_1589_dataset()
    meta = ds["meta"]
    Xc = ds["X_clean"]
    coh = meta["cohort"].to_numpy(str)
    m3 = meta["main_icd3"].to_numpy(str)
    endpoints = build_clean_endpoints(meta)
    ep_map = {e["id"]: e for e in endpoints}

    t2 = pd.read_csv(DATA_DIR / "table2b_allcomer_primary_and_secondary_endpoints.csv").set_index("endpoint_id")
    v2_aud = pd.read_csv(DATA_DIR / "table2a_v2_six_domain_physical_biomarkers_validation.csv")
    t4 = pd.read_csv(DATA_DIR / "table4_firth_longitudinal_outcomes_cohort848.csv")
    summary = json.loads((DATA_DIR / "master_statistical_summary.json").read_text(encoding="utf-8"))
    etio = json.loads((DATA_DIR / "quadrant_etiology_and_representative_cases.json").read_text(encoding="utf-8"))
    p961 = pd.read_csv(VERIF_REPORT_DIR / "forensic_j44_961_patient_scores.csv")

    if "consort_qc_flow" in summary:
        print("[0/8] Rendering Fig 0 (CONSORT Cohort & 4-Stage Automated Image/Segmentation QC Flowchart)...", flush=True)
        render_consort_qc_flowchart(summary["consort_qc_flow"], FIG_DIR / "Fig0_CONSORT_Cohort_and_QC_Flowchart.png")

    age_sex = np.column_stack([
        pd.to_numeric(meta["Age"], errors="coerce").to_numpy(float),
        pd.to_numeric(meta["Sex_Male"], errors="coerce").to_numpy(float),
    ])
    X_bio_v2 = Xc[ds["clean_bio_cols"]].to_numpy(float)
    X_bio_p0 = Xc[ds["p0_bio_cols"]].to_numpy(float)
    X_full_v2 = Xc[ds["clean_full_cols"]].to_numpy(float)
    X_tex = Xc[ds["pure_tex_cols"]].to_numpy(float)

    # Fit development-locked models for ROC / DCA / Nomogram / L1-LASSO Forest
    def _fit_hold02_preds(eid: str):
        ep = ep_map[eid]
        y_all = ep["y"]
        tr = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
        te = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
        y_tr, y_te = y_all[tr], y_all[te]
        p_as = fit_eval_simple_logistic(age_sex[tr], y_tr, age_sex[te])
        p_sg = fit_eval_simple_logistic(Xc[ep["single_col"]].to_numpy(float)[tr], y_tr, Xc[ep["single_col"]].to_numpy(float)[te])
        fb_v2 = fit_calibrated_phenotyper(X_bio_v2[tr], y_tr, screen_top80=False, seed=SEED)
        cv_sel = str(t2.loc[eid, "bio_cv_selected_model"])
        p_v2 = predict_calibrated_phenotyper(fb_v2, X_bio_v2[te])[cv_sel]
        return tr, te, y_tr, y_te, p_as, p_sg, p_v2, fb_v2, cv_sel

    print("[1/8] Fitting locked development models for ROC, DCA, Nomograms & LASSO coefficients...", flush=True)
    tr_p1, te_p1, ytr_p1, yte_p1, pas_p1, psg_p1, pv2_p1, fb_p1, sel_p1 = _fit_hold02_preds("P1_AllComer_I48_AF")
    tr_p3, te_p3, ytr_p3, yte_p3, pas_p3, psg_p3, pv2_p3, fb_p3, sel_p3 = _fit_hold02_preds("P3_AllComer_I27clean_CP")
    tr_p4, te_p4, ytr_p4, yte_p4, pas_p4, psg_p4, pv2_p4, fb_p4, sel_p4 = _fit_hold02_preds("P4_AllComer_J96_RF")
    tr_p5, te_p5, ytr_p5, yte_p5, pas_p5, psg_p5, pv2_p5, fb_p5, sel_p5 = _fit_hold02_preds("P5_AllComer_AnyDecomp")

    # V2 BV5 univariate predictions on P4 & P3
    p_bv5_p4 = fit_eval_simple_logistic(Xc["v2::BV5_TBV_pct"].to_numpy(float)[tr_p4], ytr_p4, Xc["v2::BV5_TBV_pct"].to_numpy(float)[te_p4])
    p_bv5_p3 = fit_eval_simple_logistic(Xc["v2::BV5_TBV_pct"].to_numpy(float)[tr_p3], ytr_p3, Xc["v2::BV5_TBV_pct"].to_numpy(float)[te_p3])

    # Cross-disease J47 (n=604) predictions from J44-trained P3 CleanBio_129
    is_j47 = (coh == "2026-05") & (m3 == "J47")
    all_icds = meta["all_icds"].tolist()
    has_p = lambda prefs: np.array([any(any(c.startswith(p) for p in prefs) for c in xs) for xs in all_icds], dtype=bool)
    y_j47_cp = (has_p(("I27",)) & (~has_p(("I27.0", "I26"))))[is_j47].astype(int)
    p_j47_cp_v2 = predict_calibrated_phenotyper(fb_p3, X_bio_v2[is_j47])[sel_p3]
    p_j47_cp_wells = Xc.loc[is_j47, "clean::PA_AscAo_Diam_Ratio"].to_numpy(float)

    # S1 Early-Half -> Untouched Late-Half (n=510 -> n=510) + BCOS (n=77)
    ep_s1 = ep_map["S1_AirwaySpectrum_J44_vs_J47"]
    idx05_s1 = np.flatnonzero((coh == "2026-05") & np.isin(ep_s1["y"], [0, 1]))
    s_ord = idx05_s1[np.argsort(meta.iloc[idx05_s1]["patient_folder"].astype(str).to_numpy())]
    half = len(s_ord) // 2
    tr_s1, te_s1 = s_ord[:half], s_ord[half:]
    ytr_s1, yte_s1 = ep_s1["y"][tr_s1], ep_s1["y"][te_s1]
    bcos_idx = np.flatnonzero((coh == "2026-05") & (meta["bcos_any"].to_numpy(int) == 1))

    phys5_cols = ["orig_hu::Lung_LAA950_pct", "orig_hu::Lung_Perc15_HU", "orig_hu::Upper_minus_Lower_LAA950_pct", "aq::Pi10", "aq::WA_pct_all"]
    v2_phys10_cols = phys5_cols + [
        "v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "v2::Lobar_Airway_to_Lobe_Vol_permille_RLL",
        "v2::Dysanapsis_Airway_to_LungCubeRoot", "v2::Local_Companion_BAR_gt1_pct", "v2::BV5_TBV_pct",
    ]
    X_p5_s1 = Xc[phys5_cols].to_numpy(float)
    X_v2p10_s1 = Xc[v2_phys10_cols].to_numpy(float)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_tex = np.zeros(len(tr_s1))
    for itr, iva in skf.split(X_tex[tr_s1], ytr_s1):
        med = np.nanmedian(X_tex[tr_s1][itr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(X_tex[tr_s1][itr]), X_tex[tr_s1][itr], med)
        Xv = np.where(np.isfinite(X_tex[tr_s1][iva]), X_tex[tr_s1][iva], med)
        mu = Xi.mean(axis=0); sd = np.where(Xi.std(axis=0) < 1e-8, 1.0, Xi.std(axis=0))
        l1 = LogisticRegressionCV(Cs=[0.02, 0.05, 0.1, 0.25, 0.5], cv=3, penalty="l1", solver="liblinear",
                                  scoring="roc_auc", class_weight="balanced", max_iter=1000, random_state=SEED).fit((Xi - mu) / sd, ytr_s1[itr])
        oof_tex[iva] = l1.decision_function((Xv - mu) / sd)

    med_t = np.nanmedian(X_tex[tr_s1], axis=0); med_t = np.where(np.isfinite(med_t), med_t, 0.0)
    Xtr_ti = np.where(np.isfinite(X_tex[tr_s1]), X_tex[tr_s1], med_t)
    Xte_ti = np.where(np.isfinite(X_tex[te_s1]), X_tex[te_s1], med_t)
    Xbcos_ti = np.where(np.isfinite(X_tex[bcos_idx]), X_tex[bcos_idx], med_t)
    mu_t = Xtr_ti.mean(axis=0); sd_t = np.where(Xtr_ti.std(axis=0) < 1e-8, 1.0, Xtr_ti.std(axis=0))
    l1_tex = LogisticRegressionCV(Cs=[0.02, 0.05, 0.1, 0.25, 0.5], cv=3, penalty="l1", solver="liblinear",
                                  scoring="roc_auc", class_weight="balanced", max_iter=1000, random_state=SEED).fit((Xtr_ti - mu_t) / sd_t, ytr_s1)
    rad_te = l1_tex.decision_function((Xte_ti - mu_t) / sd_t)
    rad_bcos = l1_tex.decision_function((Xbcos_ti - mu_t) / sd_t)

    p_s1_as = fit_eval_simple_logistic(age_sex[tr_s1], ytr_s1, age_sex[te_s1])
    p_s1_p5 = fit_eval_simple_logistic(X_p5_s1[tr_s1], ytr_s1, X_p5_s1[te_s1])
    p_s1_v2p10 = fit_eval_simple_logistic(X_v2p10_s1[tr_s1], ytr_s1, X_v2p10_s1[te_s1])
    p_s1_v2_tex = fit_eval_simple_logistic(np.column_stack([X_v2p10_s1[tr_s1], oof_tex]), ytr_s1, np.column_stack([X_v2p10_s1[te_s1], rad_te]))
    p_s1_full = fit_eval_simple_logistic(np.column_stack([age_sex[tr_s1], X_v2p10_s1[tr_s1], oof_tex]), ytr_s1, np.column_stack([age_sex[te_s1], X_v2p10_s1[te_s1], rad_te]))
    p_bcos_v2_tex = fit_eval_simple_logistic(np.column_stack([X_v2p10_s1[tr_s1], oof_tex]), ytr_s1, np.column_stack([X_v2p10_s1[bcos_idx], rad_bcos]))

    # 3 Parsimonious 5-Feature Bedside Nomogram Bundles
    SPEC_RH5 = [
        ("clean::PA_AscAo_Diam_Ratio", "横断面 Wells PA/AscAo 管径比", 1.0, [0.70, 0.85, 1.00, 1.15, 1.30]),
        ("v2::BV5_TBV_pct", "外周微血管血容量占比 BV5/TBV (%)", 1.0, [76, 72, 68, 64, 58, 52]),
        ("norm_rad::heart_atrium_right::original_shape_MeshVolume", "右心房三维容积 (RA Vol, mL)", 1e-3, [40, 70, 100, 140, 190]),
        ("norm::RV_LV_Volume_Ratio", "右室/左室三维容积比 (RV/LV)", 1.0, [0.9, 1.2, 1.5, 1.8, 2.2]),
        ("clean::Trachea_CrossSec_Index", "隆突上横断面气管指数 (TI)", 1.0, [1.10, 0.90, 0.75, 0.60, 0.45]),
    ]
    SPEC_AF5 = [
        ("norm_rad::heart_atrium_left::original_shape_MeshVolume", "左心房三维容积 (LA Vol, mL)", 1e-3, [30, 60, 90, 130, 180, 230]),
        ("norm_rad::heart_atrium_right::original_shape_MeshVolume", "右心房三维容积 (RA Vol, mL)", 1e-3, [40, 80, 120, 160, 220]),
        ("norm::CardioThoracic_Ratio", "三维 CT 心胸横径比 (CTR)", 1.0, [0.40, 0.50, 0.60, 0.70, 0.80]),
        ("norm_rad::heart_ventricle_left::original_shape_MeshVolume", "左心室三维容积 (LV Vol, mL)", 1e-3, [220, 170, 130, 90, 55]),
        ("norm_rad::heart_myocardium::original_shape_Sphericity", "左室心肌三维球形度 (Myo Sph)", 1.0, [0.42, 0.39, 0.36, 0.33, 0.30]),
    ]
    SPEC_AIR5 = [
        ("orig_hu::Lung_LAA950_pct", "原始连续 HU 肺气肿占比 LAA-950 (%)", 1.0, [0, 10, 20, 35, 50]),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "右上叶实质内气道/肺叶容积比 (‰)", 1.0, [2.0, 1.5, 1.0, 0.5, 0.1]),
        ("v2::Local_Companion_BAR_gt1_pct", "肺实质内同束伴行内腔 BAR>1.0 (%)", 1.0, [0, 1, 2, 4, 8]),
        ("aq::Pi10", "全树标准气道壁厚 Pi10 (mm)", 1.0, [4.5, 5.5, 6.5, 7.5, 9.0]),
        ("norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", "左下叶 LoG(1mm) 管周纹理方差", 1.0, [16, 13, 10, 7, 4]),
    ]

    def _mat(specs):
        return np.column_stack([pd.to_numeric(Xc[c], errors="coerce").to_numpy(float) * sc for c, _, sc, _ in specs])

    X_rh5, X_af5, X_air5 = _mat(SPEC_RH5), _mat(SPEC_AF5), _mat(SPEC_AIR5)
    t6_json = json.loads((DATA_DIR / "table6_15feature_bedside_nomogram_equations.json").read_text(encoding="utf-8"))
    bun_rh5 = build_nomogram_bundle_from_json(X_rh5[tr_p4], t6_json["CleanLinear-RH5__P4_AllComer_J96_RF"])
    bun_af5 = build_nomogram_bundle_from_json(X_af5[tr_p1], t6_json["CleanLinear-AF5__P1_AllComer_I48_AF"])
    bun_air5 = build_nomogram_bundle_from_json(X_air5[tr_s1], t6_json["CleanLinear-Air5__S1_AirwaySpectrum_J44_vs_J47"])

    p_nom_rh5 = predict_bedside_nomogram(bun_rh5, X_rh5[te_p4])
    p_nom_af5 = predict_bedside_nomogram(bun_af5, X_af5[te_p1])
    p_nom_air5 = predict_bedside_nomogram(bun_air5, X_air5[te_s1])

    # ========================================================================= #
    # FIGURE 1: Multi-Model Publication ROC Curves with 95% Shaded CI Bands
    # ========================================================================= #
    print("[2/8] Rendering Fig 1 (Multi-Model ROC Curves + 95% CI Shaded Bands)...", flush=True)
    fig1 = plt.figure(figsize=(15.8, 11.4), facecolor="white")
    gs1 = GridSpec(2, 2, figure=fig1, hspace=0.30, wspace=0.22)
    fig1.suptitle(
        "图 1. 单次平扫胸部 CT「一扫三维」多模型留出验证 ROC 曲线与 95% Bootstrap 置信带\n"
        "（所有分类器与特征筛选均严格锁定于开发队列；并列对照人口学基线、单一解剖标尺、物理校准集与 5 特征床旁列线图）",
        fontsize=12.6, fontweight="bold", color="#0F294A", y=0.97,
    )

    def _plot_roc_panel(ax, title, curves, ci_target_idx, note_txt=""):
        ax.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.1)
        for ci_i, (y_t, y_s, lbl, col, ls, lw) in enumerate(curves):
            auc_v, lo_v, hi_v = bootstrap_auc_ci(y_t, y_s)
            fg, tm, tlo, thi = bootstrap_roc_band(y_t, y_s, n_boot=250)
            ax.plot(fg, tm, color=col, ls=ls, lw=lw, label=f"{lbl} (AUC={auc_v:.3f} [{lo_v:.3f}–{hi_v:.3f}])")
            if ci_i == ci_target_idx:
                ax.fill_between(fg, tlo, thi, color=col, alpha=0.14)
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.02)
        ax.set_xlabel("假阳性率 (1 − 特异度)", fontsize=9.8, color="#1E293B")
        ax.set_ylabel("真阳性率 (灵敏度)", fontsize=9.8, color="#1E293B")
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#0F294A", pad=8)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        ax.grid(alpha=0.22)
        if note_txt:
            ax.text(0.03, 0.94, note_txt, transform=ax.transAxes, fontsize=8.3, fontweight="bold",
                    color="#0F294A", va="top", bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9))

    sel_cn_p1 = "软秩集成" if sel_p1 == "SoftRank_Ensemble" else "L1-LASSO"
    sel_cn_p3 = "软秩集成" if sel_p3 == "SoftRank_Ensemble" else "L1-LASSO"
    sel_cn_p4 = "软秩集成" if sel_p4 == "SoftRank_Ensemble" else "L1-LASSO"
    d_p4_sg = float(t2.loc["P4_AllComer_J96_RF", "delta_bio_vs_single"])
    p_p4_sg = fmt_p(float(t2.loc["P4_AllComer_J96_RF", "p_bio_vs_single"]))
    n_h02_p3 = str(t2.loc["P3_AllComer_I27clean_CP", "n_holdout02"])
    d_p3_sg = float(t2.loc["P3_AllComer_I27clean_CP", "delta_bio_vs_single"])
    p_p3_sg = fmt_p(float(t2.loc["P3_AllComer_I27clean_CP", "p_bio_vs_single"]))
    s2_d = summary["s201_clean_early_to_late"]

    t6_df_fig = pd.read_csv(DATA_DIR / "table6_15feature_bedside_nomogram_equations.csv")
    af5_citl = float(t6_df_fig.iloc[2]["cal_intercept"])
    af5_br = float(t6_df_fig.iloc[2]["holdout_brier"])
    _plot_roc_panel(
        fig1.add_subplot(gs1[0, 0]),
        f"A. 留出批次 2026-02 全人群 J44：心房颤动 (I48, n = {t2.loc['P1_AllComer_I48_AF', 'n_holdout02']})",
        [
            (yte_p1, p_nom_af5, "床旁 Nomogram-AF5 (5特征)", "#5B21B6", "-", 2.4),
            (yte_p1, pv2_p1, f"CleanBio_129 (CV选定{sel_cn_p1})", "#8B5CF6", "-", 2.1),
            (yte_p1, psg_p1, "单一左心房三维容积", "#0D9488", "-.", 1.9),
            (yte_p1, pas_p1, "Age + Sex 基线", "#64748B", "--", 1.5),
        ],
        ci_target_idx=0,
        note_txt=f"全人群零剔除评估\nNomogram-AF5 截距 {af5_citl:+.2f} | Brier = {af5_br:.3f}",
    )

    _plot_roc_panel(
        fig1.add_subplot(gs1[0, 1]),
        f"B. 留出批次 2026-02 全人群 J44：编码呼吸衰竭 (J96, n = {t2.loc['P4_AllComer_J96_RF', 'n_holdout02']})",
        [
            (yte_p4, pv2_p4, f"CleanBio_129 (CV选定{sel_cn_p4})", "#DC2626", "-", 2.4),
            (yte_p4, p_nom_rh5, "床旁 Nomogram-RH5 (含BV5)", "#EA580C", "-", 2.0),
            (yte_p4, p_bv5_p4, "单一球开运算 BV5/TBV%", "#0284C7", "-.", 1.8),
            (yte_p4, psg_p4, "单一横断面 Wells PA/AscAo", "#0D9488", ":", 1.8),
            (yte_p4, pas_p4, "Age + Sex 基线", "#64748B", "--", 1.4),
        ],
        ci_target_idx=0,
        note_txt=f"CleanBio_129 ({sel_cn_p4}) vs Wells:\nΔAUC = {d_p4_sg:+.3f}, DeLong P = {p_p4_sg}",
    )

    _plot_roc_panel(
        fig1.add_subplot(gs1[1, 0]),
        f"C. 继发肺心病 (I27_clean)：留出 J44 (n={n_h02_p3}) 与跨病种 J47 (n={int(y_j47_cp.sum())}/{len(y_j47_cp)})",
        [
            (y_j47_cp, p_j47_cp_v2, "跨病种 J47 支扩 (J44-CleanBio_129)", "#0F766E", "-", 2.2),
            (y_j47_cp, p_j47_cp_wells, "跨病种 J47 支扩 (单一 Wells PA/AscAo)", "#5EEAD4", "-.", 1.7),
            (yte_p3, pv2_p3, f"留出 J44 慢阻肺 (CleanBio_129·{sel_cn_p3})", "#1D4ED8", "-", 2.4),
            (yte_p3, p_bv5_p3, "留出 J44 慢阻肺 (单一球开运算 BV5/TBV)", "#60A5FA", "-.", 1.7),
            (yte_p3, psg_p3, "留出 J44 慢阻肺 (单一 Wells PA/AscAo)", "#64748B", "--", 1.5),
        ],
        ci_target_idx=2,
        note_txt=f"剔除原发肺高压 I27.0 与肺栓塞 I26\n留出 J44 ΔAUC vs Wells = {d_p3_sg:+.3f} (P={p_p3_sg})",
    )

    _plot_roc_panel(
        fig1.add_subplot(gs1[1, 1]),
        f"D. 早半程锁定气道连续谱 (纯 J44 vs 纯 J47，未接触晚半程 n = {s2_d['n_late_holdout']})",
        [
            (yte_s1, p_s1_full, "Age+Sex + 物理10指标 + 1mm LoG纹理", "#047857", "-", 2.5),
            (yte_s1, p_s1_v2_tex, "物理10指标 + 早半锁定 LoG纹理", "#EA580C", "-", 2.0),
            (yte_s1, p_s1_v2p10, "物理10指标 (+分叶气道/伴行BAR/BV5)", "#2563EB", "-.", 1.9),
            (yte_s1, p_s1_p5, "基础物理5指标 (连续HU + Pi10/WA%)", "#93C5FD", ":", 1.8),
            (yte_s1, p_s1_as, "Age + Sex 基线", "#64748B", "--", 1.4),
        ],
        ci_target_idx=0,
        note_txt=(
            f"两级显著跃升 (DeLong 检验):\n"
            f"物理 5→10: {s2_d['delta_v2_phys10_over_phys5']:+.3f} (P={fmt_p(s2_d['p_v2_phys10_over_phys5'])})\n"
            f"叠加 LoG纹理: {s2_d['late_auc_agesex_plus_v2_phys10']:.3f}→{s2_d['late_auc_agesex_v2_phys10_plus_tex']:.3f} (P={fmt_p(s2_d['p_tex_over_agesex_v2_phys10'])})"
        ),
    )

    p_fig1 = FIG_DIR / "Fig1_ROC_Curves_AllComer_and_AirwaySpectrum.png"
    fig1.savefig(p_fig1, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # ========================================================================= #
    # FIGURE 2: 2D Cardiopulmonary Risk Quadrants, BCOS Continuum & DCA Curves
    # ========================================================================= #
    print("[3/8] Rendering Fig 2 (2D Risk Quadrants, BCOS Continuum Density & DCA Net Benefit)...", flush=True)
    fig2 = plt.figure(figsize=(16.2, 11.4), facecolor="white")
    gs2 = GridSpec(2, 2, figure=fig2, hspace=0.33, wspace=0.25)
    rho02 = summary["axis_correlations"]["Holdout_2026_02"]["spearman_rho"]
    d02 = p961[p961["cohort"] == "2026-02"].copy()
    fig2.suptitle(
        "图 2. 单次平扫胸部 CT 二维心肺表型四象限、慢性气道连续谱定位与临床决策曲线分析 (DCA)\n"
        f"（所有阈值与模型参数均于开发批次锁定；全人群零剔除留出批次 2026-02 [n = {len(d02)}] 与留出 BCOS [n = {len(p_bcos_v2_tex)}] 独立验证）",
        fontsize=12.4, fontweight="bold", color="#0F294A", y=0.97,
    )

    # Panel A: 2D Quadrant Scatter
    ax2a = fig2.add_subplot(gs2[0, 0])
    tau_rh, tau_af = float(etio["tau_RH"]), float(etio["tau_AF"])
    ax2a.axvspan(0, tau_rh, ymin=0, ymax=tau_af, color="#E0F2FE", alpha=0.45)
    ax2a.axvspan(tau_rh, 1, ymin=0, ymax=tau_af, color="#FEF3C7", alpha=0.45)
    ax2a.axvspan(0, tau_rh, ymin=tau_af, ymax=1, color="#EDE9FE", alpha=0.45)
    ax2a.axvspan(tau_rh, 1, ymin=tau_af, ymax=1, color="#FEE2E2", alpha=0.45)
    ax2a.axvline(tau_rh, color="#D97706", ls="--", lw=1.6)
    ax2a.axhline(tau_af, color="#7C3AED", ls="--", lw=1.6)

    m_af = d02["has_I48"] == 1
    m_m2 = (~m_af) & (d02["hit_count"] >= 2)
    m_h1 = (~m_af) & (d02["hit_count"] == 1)
    m_h0 = (~m_af) & (d02["hit_count"] == 0)
    ax2a.scatter(d02.loc[m_h0, "P_RH"], d02.loc[m_h0, "P_AF"], c="#3B82F6", marker="o", s=34, alpha=0.70, edgecolors="white", lw=0.4, label=f"0-Hit 无心肺并发症编码 (n={m_h0.sum()})")
    ax2a.scatter(d02.loc[m_h1, "P_RH"], d02.loc[m_h1, "P_AF"], c="#F59E0B", marker="^", s=44, alpha=0.80, edgecolors="#78350F", lw=0.4, label=f"1-Hit 单器官受累编码 (n={m_h1.sum()})")
    ax2a.scatter(d02.loc[m_m2, "P_RH"], d02.loc[m_m2, "P_AF"], c="#EF4444", marker="s", s=46, alpha=0.85, edgecolors="#7F1D1D", lw=0.4, label=f"≥2 Hits 多器官受累 (n={m_m2.sum()})")
    ax2a.scatter(d02.loc[m_af, "P_RH"], d02.loc[m_af, "P_AF"], c="#7C3AED", marker="D", s=54, alpha=0.92, edgecolors="white", lw=0.5, label=f"合并 I48 心房颤动 (n={m_af.sum()})")

    ax2a.text(0.03, 0.04, "Q0 双低代偿型", fontsize=8.8, fontweight="bold", color="#0369A1", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.85, edgecolor="#38BDF8"))
    ax2a.text(0.62, 0.04, "Q1 右心-呼衰主导", fontsize=8.8, fontweight="bold", color="#B45309", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.85, edgecolor="#F59E0B"))
    ax2a.text(0.03, 0.92, "Q2 左房-房颤主导", fontsize=8.8, fontweight="bold", color="#6D28D9", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.85, edgecolor="#8B5CF6"))
    ax2a.text(0.62, 0.92, "Q3 双高危共病型", fontsize=8.8, fontweight="bold", color="#B91C1C", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.85, edgecolor="#EF4444"))
    ax2a.set_xlim(-0.02, 1.02); ax2a.set_ylim(-0.02, 1.02)
    ax2a.set_xlabel("右心-呼衰轴校准概率 P_RH（CleanBio_129）", fontsize=9.6)
    ax2a.set_ylabel("左房-房颤轴校准概率 P_AF（CleanBio_129）", fontsize=9.6)
    ax2a.set_title(f"A. 留出批次 2026-02 全员 (n = {len(d02)}) 二维心肺表型四象限 (实测 Spearman ρ = {rho02:.2f})", fontsize=10.4, fontweight="bold", color="#0F294A")
    ax2a.legend(loc="center right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)
    ax2a.grid(alpha=0.20)

    # Panel B: Holdout 2026-02 Quadrant Real Prevalence Bars
    ax2b = fig2.add_subplot(gs2[0, 1])
    q_ord = ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]
    qs = etio["quadrant_stats"]
    qlbl = [f"Q0 双低\n(n={qs['Q0_LowBoth']['n_02']})", f"Q1 右心呼衰\n(n={qs['Q1_HighRH_Only']['n_02']})",
            f"Q2 左房房颤\n(n={qs['Q2_HighAF_Only']['n_02']})", f"Q3 双高危\n(n={qs['Q3_HighBoth']['n_02']})"]
    xq = np.arange(4); bw = 0.20
    v_any = [qs[q]["AnyHit_02_pct"] for q in q_ord]
    v_j96 = [qs[q]["J96_02_pct"] for q in q_ord]
    v_i27 = [qs[q]["I27_02_pct"] for q in q_ord]
    v_i48 = [qs[q]["I48_02_pct"] for q in q_ord]
    ax2b.bar(xq - 1.5 * bw, v_any, width=bw, color="#3B82F6", label="任一心肺受累 (≥1 Hit %)")
    ax2b.bar(xq - 0.5 * bw, v_j96, width=bw, color="#F59E0B", label="编码呼衰 (J96 %)")
    ax2b.bar(xq + 0.5 * bw, v_i27, width=bw, color="#0D9488", label="继发肺心病 (I27_clean %)")
    ax2b.bar(xq + 1.5 * bw, v_i48, width=bw, color="#7C3AED", label="心房颤动 (I48 %)")
    for i in range(4):
        ax2b.text(i - 1.5 * bw, v_any[i] + 1.5, f"{v_any[i]:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#1D4ED8")
        ax2b.text(i + 1.65 * bw, v_i48[i] + 1.6, f"{v_i48[i]:.1f}%", ha="center", fontsize=7.2, fontweight="bold", color="#6D28D9")
    ax2b.set_xticks(xq); ax2b.set_xticklabels(qlbl, fontsize=9.0)
    ax2b.set_ylim(0, 102)
    ax2b.set_ylabel("留出批次 2026-02 实际临床编码率 (%)", fontsize=9.6)
    ax2b.set_title(f"B. 留出批次 2026-02 (n = {len(d02)}) 四象限实际心肺并发症分化阶梯", fontsize=10.4, fontweight="bold", color="#0F294A")
    ax2b.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True)
    ax2b.grid(axis="y", alpha=0.22)

    # Panel C: Chronic Airway Continuum Density (Pure J47 -> Held-out BCOS -> Pure J44)
    ax2c = fig2.add_subplot(gs2[1, 0])
    p_j47_late = p_s1_v2_tex[yte_s1 == 0]
    p_j44_late = p_s1_v2_tex[yte_s1 == 1]
    bins = np.linspace(0, 1, 22)
    ax2c.axvspan(0.40, 0.60, color="#FEF3C7", alpha=0.60, label="0.40–0.60 重叠谱系过渡带")
    ax2c.hist(p_j47_late, bins=bins, density=True, alpha=0.58, color="#10B981", edgecolor="white", label=f"晚半程纯 J47 支扩 (n={len(p_j47_late)}, 均值={p_j47_late.mean():.3f})")
    ax2c.hist(p_bcos_v2_tex, bins=bins, density=True, alpha=0.68, color="#F59E0B", edgecolor="#B45309", lw=0.7, label=f"独立留出 BCOS 重叠 (n={len(p_bcos_v2_tex)}, 均值={p_bcos_v2_tex.mean():.3f})")
    ax2c.hist(p_j44_late, bins=bins, density=True, alpha=0.55, color="#2563EB", edgecolor="white", label=f"晚半程纯 J44 慢阻肺 (n={len(p_j44_late)}, 均值={p_j44_late.mean():.3f})")
    ax2c.axvline(float(p_bcos_v2_tex.mean()), color="#B45309", ls="--", lw=1.8)
    ax2c.set_xlim(0, 1)
    ax2c.set_xlabel("气道连续谱概率 P_Air（早半程锁定 V2 物理10 + 1.0 mm LoG 纹理）", fontsize=9.6)
    ax2c.set_ylabel("概率密度 (Density)", fontsize=9.6)
    ax2c.set_title("C. 慢性气道疾病连续谱验证：留出 BCOS 重叠综合征自然居中定位", fontsize=10.4, fontweight="bold", color="#0F294A")
    ax2c.legend(loc="upper center", fontsize=8.0, frameon=True)
    ax2c.grid(alpha=0.20)

    # Panel D: Clinical Decision Curve Analysis (DCA Net Benefit) on Holdout 2026-02
    ax2d = fig2.add_subplot(gs2[1, 1])
    pts = np.linspace(0.05, 0.72, 135)
    nb_v2 = compute_dca_net_benefit(yte_p5, pv2_p5, pts)
    nb_sg = compute_dca_net_benefit(yte_p5, psg_p5, pts)
    nb_as = compute_dca_net_benefit(yte_p5, pas_p5, pts)
    prev_p5 = float(np.mean(yte_p5))
    nb_all = prev_p5 - (1.0 - prev_p5) * (pts / (1.0 - pts))

    ax2d.plot(pts, nb_v2, color="#DC2626", lw=2.5, label="CleanBio_129 (129维) — 任一心肺失代偿 (≥1 Hit)")
    ax2d.plot(pts, nb_sg, color="#0D9488", lw=1.9, ls="-.", label="单一右心房容积基线 (RA Volume)")
    ax2d.plot(pts, nb_as, color="#2563EB", lw=1.6, ls="--", label="Age + Sex 人口学基线")
    ax2d.plot(pts, nb_all, color="#64748B", lw=1.3, ls=":", label="全员干预策略 (Treat All)")
    ax2d.axhline(0.0, color="#0F172A", lw=1.1, label="全员不干预 (Treat None)")
    ax2d.fill_between(pts, np.maximum(0.0, nb_as), nb_v2, where=(nb_v2 > np.maximum(0.0, nb_as)), color="#FCA5A5", alpha=0.25)
    ax2d.set_xlim(0.05, 0.72); ax2d.set_ylim(-0.04, prev_p5 + 0.05)
    ax2d.set_xlabel("临床干预风险阈值概率 (Threshold Probability)", fontsize=9.6)
    ax2d.set_ylabel("净获益 (Net Benefit)", fontsize=9.6)
    ax2d.set_title(f"D. 留出批次 2026-02 (n = {len(d02)}) 临床决策曲线分析 (DCA Net Benefit)", fontsize=10.4, fontweight="bold", color="#0F294A")
    ax2d.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), fontsize=7.3, frameon=True, facecolor="white", framealpha=0.94)
    ax2d.grid(alpha=0.22)

    # Inset DCA for Atrial Fibrillation (I48) placed cleanly in empty upper-right quadrant (zero curve overlap)
    ax_in = ax2d.inset_axes([0.50, 0.50, 0.47, 0.44])
    pts_af = np.linspace(0.02, 0.50, 97)
    nb_af_nom = compute_dca_net_benefit(yte_p1, p_nom_af5, pts_af)
    nb_af_as = compute_dca_net_benefit(yte_p1, pas_p1, pts_af)
    prev_af = float(np.mean(yte_p1))
    nb_af_all = prev_af - (1.0 - prev_af) * (pts_af / (1.0 - pts_af))
    ax_in.plot(pts_af, nb_af_nom, color="#7C3AED", lw=2.0, label="Nomogram-AF5")
    ax_in.plot(pts_af, nb_af_as, color="#64748B", lw=1.2, ls="--", label="Age+Sex")
    ax_in.plot(pts_af, nb_af_all, color="#94A3B8", lw=1.0, ls=":")
    ax_in.axhline(0.0, color="black", lw=0.8)
    ax_in.set_xlim(0.02, 0.50); ax_in.set_ylim(-0.015, prev_af + 0.01)
    ax_in.set_title("嵌入图：房颤 (I48) DCA 净获益", fontsize=7.8, fontweight="bold", color="#5B21B6", pad=3)
    ax_in.tick_params(labelsize=6.8)
    ax_in.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.9)
    ax_in.grid(alpha=0.20)

    p_fig2 = FIG_DIR / "Fig2_2D_Risk_Quadrants_BCOS_Continuum_and_DCA.png"
    fig2.savefig(p_fig2, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # ========================================================================= #
    # FIGURE 3: Three-Axis 15-Feature Bedside Nomograms & Holdout Calibration
    # ========================================================================= #
    print("[4/8] Rendering Fig 3 (Three-Axis 15-Feature Bedside Nomograms + Holdout Calibration)...", flush=True)
    fig3 = plt.figure(figsize=(18.2, 12.2), facecolor="white")
    gs3 = GridSpec(2, 12, figure=fig3, hspace=0.26, wspace=0.55)
    fig3.suptitle(
        "图 3.「一扫三维」15 特征临床床旁列线图（每维度 5 项物理精确指标）与留出队列校准曲线\n"
        "（所有列线图权重严格锁定于开发队列，零重复冗余，提供透明可追溯的闭式线性风险评估）",
        fontsize=13.0, fontweight="bold", color="#0F294A", y=0.97,
    )

    auc_rh5, _, _ = bootstrap_auc_ci(yte_p4, p_nom_rh5)
    auc_af5, _, _ = bootstrap_auc_ci(yte_p1, p_nom_af5)
    auc_air5, _, _ = bootstrap_auc_ci(yte_s1, p_nom_air5)

    draw_single_nomogram_panel(fig3.add_subplot(gs3[0, 0:6]), f"A. 右心-呼衰轴床旁列线图 (Nomogram-RH5，留出 2026-02 AUC = {auc_rh5:.3f})", SPEC_RH5, bun_rh5, "#DC2626", [0.05, 0.15, 0.35, 0.60, 0.85])
    draw_single_nomogram_panel(fig3.add_subplot(gs3[0, 6:12]), f"B. 左房-房颤轴床旁列线图 (Nomogram-AF5，留出 2026-02 AUC = {auc_af5:.3f})", SPEC_AF5, bun_af5, "#7C3AED", [0.01, 0.05, 0.20, 0.50, 0.80])
    draw_single_nomogram_panel(fig3.add_subplot(gs3[1, 0:6]), f"C. 气道连续谱床旁列线图 (Nomogram-Air5，晚半程留出 AUC = {auc_air5:.3f})", SPEC_AIR5, bun_air5, "#0D9488", [0.05, 0.20, 0.50, 0.80, 0.95])

    # Panel D1: Parsimonious 5-Feature Nomogram vs CleanBio_129 (129D) vs CleanFull_V2 (2,184D)
    ax3d1 = fig3.add_subplot(gs3[1, 6:9])
    d1_lbls = ["编码呼衰\n(J96)", "心房颤动\n(I48)", "气道谱系\n(J44/J47)"]
    d1_nom = [auc_rh5, auc_af5, auc_air5]
    d1_v2 = [float(t2.loc["P4_AllComer_J96_RF", "hold02_bio_cvsel_auc"]),
             float(t2.loc["P1_AllComer_I48_AF", "hold02_bio_cvsel_auc"]),
             float(t2.loc["S1_AirwaySpectrum_J44_vs_J47", "hold02_bio_cvsel_auc"])]
    d1_full = [float(t2.loc["P4_AllComer_J96_RF", "hold02_full_ens_auc"]),
               float(t2.loc["P1_AllComer_I48_AF", "hold02_full_ens_auc"]),
               float(t2.loc["S1_AirwaySpectrum_J44_vs_J47", "hold02_full_ens_auc"])]
    xd = np.arange(3); bw3 = 0.27
    ax3d1.bar(xd - bw3, d1_nom, width=bw3 * 0.92, color="#10B981", label="5特征床旁列线图")
    ax3d1.bar(xd, d1_v2, width=bw3 * 0.92, color="#2563EB", label="CleanBio_129 (129维)")
    ax3d1.bar(xd + bw3, d1_full, width=bw3 * 0.92, color="#EA580C", label="CleanFull_2184 (2,184维)")
    for i in range(3):
        ax3d1.text(i - bw3 - 0.03, d1_nom[i] + 0.010, f"{d1_nom[i]:.3f}", ha="center", fontsize=6.9, fontweight="bold", color="#047857")
        ax3d1.text(i, d1_v2[i] + 0.026 if i == 1 else d1_v2[i] + 0.010, f"{d1_v2[i]:.3f}", ha="center", fontsize=6.9, fontweight="bold", color="#1D4ED8")
        ax3d1.text(i + bw3 + 0.03, d1_full[i] + 0.010, f"{d1_full[i]:.3f}", ha="center", fontsize=6.9, color="#C2410C")
    ax3d1.axhline(0.50, color="#94A3B8", ls=":", lw=1.0)
    ax3d1.set_xticks(xd); ax3d1.set_xticklabels(d1_lbls, fontsize=8.8)
    ax3d1.set_xlim(-0.56, 2.56); ax3d1.set_ylim(0.0, 1.06)
    ax3d1.set_ylabel("留出集 AUC (0.0–1.0 全量程)", fontsize=9.0)
    ax3d1.set_title("D1. 5 特征列线图 vs 全维模型", fontsize=10.2, fontweight="bold", color="#0F294A")
    ax3d1.legend(loc="lower right", fontsize=7.4, frameon=True)
    ax3d1.grid(axis="y", alpha=0.22)

    # Panel D2: Holdout Calibration Curves
    ax3d2 = fig3.add_subplot(gs3[1, 9:12])
    ax3d2.plot([0, 1], [0, 1], "k--", lw=1.2, label="理想校准线 (Slope=1.0)")
    for y_t, p_t, cname, col_c in [
        (yte_p4, p_nom_rh5, "Nomogram-RH5", "#DC2626"),
        (yte_p1, p_nom_af5, "Nomogram-AF5", "#7C3AED"),
        (yte_s1, p_nom_air5, "Nomogram-Air5", "#0D9488"),
    ]:
        prob_true, prob_pred = calibration_curve(y_t, p_t, n_bins=6, strategy="quantile")
        brier = brier_score_loss(y_t, p_t)
        _, slope = calibration_intercept_slope(y_t, p_t)
        ax3d2.plot(prob_pred, prob_true, marker="o", lw=2.0, markersize=5.5, color=col_c,
                   label=f"{cname} (Brier={brier:.3f}, Slope={slope:.2f})")
    ax3d2.set_xlim(-0.02, 1.02); ax3d2.set_ylim(-0.02, 1.02)
    ax3d2.set_xlabel("列线图预测校准概率", fontsize=9.0)
    ax3d2.set_ylabel("留出集实际事件发生率", fontsize=9.0)
    ax3d2.set_title("D2. 留出队列概率校准曲线", fontsize=10.2, fontweight="bold", color="#0F294A")
    ax3d2.legend(loc="upper left", fontsize=7.2, frameon=True)
    ax3d2.grid(alpha=0.22)

    p_fig3 = FIG_DIR / "Fig3_ThreeAxis_Bedside_Nomograms_and_Calibration.png"
    fig3.savefig(p_fig3, dpi=300, bbox_inches="tight")
    plt.close(fig3)

    # Pure-English Fig 3 for International Journal English Video Abstract (ZERO Chinese characters!)
    SPEC_RH5_EN = [
        ("clean::PA_AscAo_Diam_Ratio", "Wells PA/AscAo Ratio", 1.0, [0.70, 0.85, 1.00, 1.15, 1.30]),
        ("v2::BV5_TBV_pct", "Microvascular BV5/TBV (%)", 1.0, [76, 72, 68, 64, 58]),
        ("norm_rad::heart_atrium_right::original_shape_MeshVolume", "Right Atrial Vol (mL)", 1e-3, [40, 70, 100, 140, 190]),
        ("norm::RV_LV_Volume_Ratio", "RV/LV Volume Ratio", 1.0, [0.9, 1.2, 1.5, 1.8, 2.2]),
        ("clean::Trachea_CrossSec_Index", "Carina Tracheal Index (TI)", 1.0, [1.10, 0.90, 0.75, 0.60, 0.45]),
    ]
    SPEC_AF5_EN = [
        ("norm_rad::heart_atrium_left::original_shape_MeshVolume", "Left Atrial Vol (mL)", 1e-3, [30, 60, 90, 130, 180, 230]),
        ("norm_rad::heart_atrium_right::original_shape_MeshVolume", "Right Atrial Vol (mL)", 1e-3, [40, 80, 120, 160, 220]),
        ("norm::CardioThoracic_Ratio", "3D Cardio-Thoracic Ratio", 1.0, [0.40, 0.50, 0.60, 0.70, 0.80]),
        ("norm_rad::heart_ventricle_left::original_shape_MeshVolume", "Left Ventricular Vol (mL)", 1e-3, [220, 170, 130, 90, 55]),
        ("norm_rad::heart_myocardium::original_shape_Sphericity", "LV Myocardial Sphericity", 1.0, [0.42, 0.39, 0.36, 0.33, 0.30]),
    ]
    SPEC_AIR5_EN = [
        ("orig_hu::Lung_LAA950_pct", "Continuous-HU LAA-950 (%)", 1.0, [0, 10, 20, 35, 50]),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "RUL Airway/Lobe Ratio (‰)", 1.0, [2.0, 1.5, 1.0, 0.5, 0.1]),
        ("v2::Local_Companion_BAR_gt1_pct", "Homologous Inner BAR>1.0 (%)", 1.0, [0, 1, 2, 4, 8]),
        ("aq::Pi10", "AirQuant Pi10 (mm)", 1.0, [4.5, 5.5, 6.5, 7.5, 9.0]),
        ("norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", "LLL 1.0 mm LoG Variance", 1.0, [16, 13, 10, 7, 4]),
    ]
    fig3_en = plt.figure(figsize=(18.2, 12.2), facecolor="white")
    gs3_en = GridSpec(2, 12, figure=fig3_en, hspace=0.26, wspace=0.55)
    fig3_en.suptitle(
        "Figure 3. Three-Axis 15-Feature Bedside Nomograms (5 Non-Redundant Biophysical Markers/Axis) & Holdout Calibration\n"
        "(All Coefficients Strictly Locked on Development Split · Closed-Form Linear Risk Equations)",
        fontsize=12.8, fontweight="bold", color="#0F294A", y=0.97,
    )
    draw_single_nomogram_panel(fig3_en.add_subplot(gs3_en[0, 0:6]), f"A. Right-Heart / RF Nomogram (Nomogram-RH5, Holdout AUC = {auc_rh5:.3f})", SPEC_RH5_EN, bun_rh5, "#DC2626", [0.05, 0.15, 0.35, 0.60, 0.85], lang="en")
    draw_single_nomogram_panel(fig3_en.add_subplot(gs3_en[0, 6:12]), f"B. Left-Atrial / AF Nomogram (Nomogram-AF5, Holdout AUC = {auc_af5:.3f})", SPEC_AF5_EN, bun_af5, "#7C3AED", [0.01, 0.05, 0.20, 0.50, 0.80], lang="en")
    draw_single_nomogram_panel(fig3_en.add_subplot(gs3_en[1, 0:6]), f"C. Airway Continuum Nomogram (Nomogram-Air5, Late-Half AUC = {auc_air5:.3f})", SPEC_AIR5_EN, bun_air5, "#0D9488", [0.05, 0.20, 0.50, 0.80, 0.95], lang="en")

    ax3e1 = fig3_en.add_subplot(gs3_en[1, 6:9])
    ax3e1.bar(xd - bw3, d1_nom, width=bw3 * 0.92, color="#10B981", label="5-Feature Nomogram")
    ax3e1.bar(xd, d1_v2, width=bw3 * 0.92, color="#2563EB", label="CleanBio_129 (129D)")
    ax3e1.bar(xd + bw3, d1_full, width=bw3 * 0.92, color="#EA580C", label="CleanFull_2184 (2,184D)")
    ax3e1.axhline(0.50, color="#64748B", ls=":", lw=1.0)
    for i in range(3):
        ax3e1.text(i - bw3 - 0.03, d1_nom[i] + 0.018, f"{d1_nom[i]:.3f}", ha="center", fontsize=6.9, fontweight="bold", color="#047857")
        ax3e1.text(i, d1_v2[i] + 0.044 if i == 1 else d1_v2[i] + 0.018, f"{d1_v2[i]:.3f}", ha="center", fontsize=6.9, fontweight="bold", color="#1D4ED8")
        ax3e1.text(i + bw3 + 0.03, d1_full[i] + 0.018, f"{d1_full[i]:.3f}", ha="center", fontsize=6.9, color="#C2410C")
    ax3e1.set_xticks(xd); ax3e1.set_xticklabels(["Coded RF\n(J96)", "Atrial Fib.\n(I48)", "Airway\nSpectrum"], fontsize=8.8)
    ax3e1.set_xlim(-0.56, 2.56); ax3e1.set_ylim(0.0, 1.06)
    ax3e1.set_ylabel("Untouched Holdout AUC (0.0–1.0 Scale)", fontsize=8.8)
    ax3e1.set_title("D1. 5-Feature Nomograms vs Full Models", fontsize=10.0, fontweight="bold", color="#0F294A")
    ax3e1.legend(loc="lower right", fontsize=7.3, frameon=True)
    ax3e1.grid(axis="y", alpha=0.22)

    ax3e2 = fig3_en.add_subplot(gs3_en[1, 9:12])
    ax3e2.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal Calibration (Slope=1.0)")
    for y_t, p_t, cname, col_c in [
        (yte_p4, p_nom_rh5, "Nomogram-RH5", "#DC2626"),
        (yte_p1, p_nom_af5, "Nomogram-AF5", "#7C3AED"),
        (yte_s1, p_nom_air5, "Nomogram-Air5", "#0D9488"),
    ]:
        prob_true, prob_pred = calibration_curve(y_t, p_t, n_bins=6, strategy="quantile")
        brier = brier_score_loss(y_t, p_t)
        _, slope = calibration_intercept_slope(y_t, p_t)
        ax3e2.plot(prob_pred, prob_true, marker="o", lw=2.0, markersize=5.5, color=col_c,
                   label=f"{cname} (Brier={brier:.3f}, Slope={slope:.2f})")
    ax3e2.set_xlim(-0.02, 1.02); ax3e2.set_ylim(-0.02, 1.02)
    ax3e2.set_xlabel("Nomogram Predicted Probability", fontsize=8.8)
    ax3e2.set_ylabel("Observed Event Proportion", fontsize=8.8)
    ax3e2.set_title("D2. Holdout Calibration Curves", fontsize=10.0, fontweight="bold", color="#0F294A")
    ax3e2.legend(loc="upper left", fontsize=7.1, frameon=True)
    ax3e2.grid(alpha=0.22)
    fig3_en.savefig(FIG_DIR / "Fig3_EN_ThreeAxis_Bedside_Nomograms_and_Calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig3_en)

    # ========================================================================= #
    # FIGURE 4: Feature Correlation Heatmap, 6-Domain Matrix & Top-12 Cross-Domain Couplings
    # ========================================================================= #
    print("[5/8] Rendering Fig 4 (22-Feature Spearman Clustered Heatmap + 6-Domain Matrix + Top 12 Couplings)...", flush=True)
    HEAT_FEATURES = [
        ("clean::PA_AscAo_Diam_Ratio", "肺血管/V2微血管", "横断面 Wells PA/AscAo"),
        ("norm::PA_Ao_Volume_Ratio", "肺血管/V2微血管", "三维 PA/Ao 容积比"),
        ("v2::BV5_TBV_pct", "肺血管/V2微血管", "V2 球开运算 BV5/TBV%"),
        ("v2::BV10_TBV_pct", "肺血管/V2微血管", "V2 球开运算 BV10/TBV%"),
        ("norm_rad::heart_atrium_left::original_shape_MeshVolume", "心腔/V2去噪钙化", "左心房三维容积 (LA Vol)"),
        ("norm_rad::heart_atrium_right::original_shape_MeshVolume", "心腔/V2去噪钙化", "右心房三维容积 (RA Vol)"),
        ("norm::RV_LV_Volume_Ratio", "心腔/V2去噪钙化", "右室/左室容积比 (RV/LV)"),
        ("norm::CardioThoracic_Ratio", "心腔/V2去噪钙化", "三维 CT 心胸比 (CTR)"),
        ("v2::Log1p_Denoised_CAC_Agatston", "心腔/V2去噪钙化", "V2 核平滑非门控 CAC"),
        ("v2::Denoised_ThoracicAorta_Calc_Volume_mm3", "心腔/V2去噪钙化", "V2 去噪胸主动脉壁钙化"),
        ("orig_hu::Lung_LAA950_pct", "连续HU肺气肿/3D膈肌", "原始连续 HU LAA-950%"),
        ("orig_hu::Lung_Perc15_HU", "连续HU肺气肿/3D膈肌", "原始连续 HU Perc15"),
        ("orig_hu::Upper_minus_Lower_LAA950_pct", "连续HU肺气肿/3D膈肌", "上下肺叶肺气肿梯度"),
        ("v2::Diaphragm_3D_DomeHeight_Mean_mm", "连续HU肺气肿/3D膈肌", "V2 3D 膈穹窿高度 (mm)"),
        ("clean::Trachea_CrossSec_Index", "连续HU肺气肿/3D膈肌", "隆突上横断面气管指数 TI"),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "V2分叶气道/伴行BAR", "V2 右上叶气道/肺叶比‰"),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RLL", "V2分叶气道/伴行BAR", "V2 右下叶气道/肺叶比‰"),
        ("v2::Dysanapsis_Airway_to_LungCubeRoot", "V2分叶气道/伴行BAR", "V2 气道发育不匹配比"),
        ("v2::Local_Companion_BAR_gt1_pct", "V2分叶气道/伴行BAR", "同束伴行内腔 BAR>1.0%"),
        ("aq::Pi10", "AirQuant气道树", "AirQuant 全树壁厚 Pi10"),
        ("v2::AQ_NativeTopology_WA_pct_gen3to6", "AirQuant气道树", "V2 原生树段级 WA%_G3-6"),
        ("norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", "五肺叶1mm LoG纹理", "左下叶 LoG(1mm) 灰度方差"),
        ("norm_full::lung_upper_lobe_right::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", "五肺叶1mm LoG纹理", "右上叶 LoG(1mm) 灰度方差"),
    ]
    df_hm = pd.DataFrame({lbl: pd.to_numeric(Xc[col], errors="coerce").to_numpy(float) for col, _, lbl in HEAT_FEATURES})
    corr_mat = df_hm.corr(method="spearman").fillna(0.0).to_numpy(float)
    np.fill_diagonal(corr_mat, 1.0)
    dist_mat = np.clip(1.0 - np.abs(corr_mat), 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)
    ord_idx = leaves_list(linkage(squareform(dist_mat, checks=False), method="average"))
    corr_ord = corr_mat[np.ix_(ord_idx, ord_idx)]
    lbls_ord = [HEAT_FEATURES[i][2] for i in ord_idx]
    doms_ord = [HEAT_FEATURES[i][1] for i in ord_idx]

    fig4 = plt.figure(figsize=(21.8, 11.4), facecolor="white")
    gs4 = GridSpec(2, 4, figure=fig4, width_ratios=[1.12, 0.032, 0.56, 0.88], height_ratios=[1.0, 1.06], hspace=0.44, wspace=0.07)
    fig4.suptitle(
        f"图 4. 全队列 (N = {len(meta):,}) 核心物理与影像组学特征相关性聚类热图、六大解剖模块矩阵及跨模态耦合\n"
        "（所有相关性均基于通过自动化 QC 门禁的清洁物理校准特征空间实算，揭示心肺血管与气道-实质结构的模块化耦合规律）",
        fontsize=13.0, fontweight="bold", color="#0F294A", y=0.975,
    )

    ax4a = fig4.add_subplot(gs4[:, 0])
    im = ax4a.imshow(corr_ord, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax4a.set_xticks(range(len(lbls_ord)))
    ax4a.set_yticks(range(len(lbls_ord)))
    ax4a.set_xticklabels(lbls_ord, rotation=46, ha="right", fontsize=7.8, color="#1E293B")
    ax4a.set_yticklabels(lbls_ord, fontsize=8.0, color="#1E293B")
    for i in range(len(lbls_ord)):
        for j in range(len(lbls_ord)):
            val = corr_ord[i, j]
            if i != j and abs(val) >= 0.35:
                ax4a.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4,
                          color="white" if abs(val) >= 0.58 else "#0F172A", fontweight="bold")
    cax4a = fig4.add_subplot(gs4[:, 1])
    cbar = fig4.colorbar(im, cax=cax4a)
    cbar.set_label("Spearman 秩相关系数 (ρ)", fontsize=9.2)
    ax4a.set_title(f"A. 23 项核心物理与 1.0 mm LoG 纹理特征 Spearman 层次聚类热图 (N = {len(meta):,})", fontsize=10.8, fontweight="bold", color="#0F294A", pad=10)

    # Dedicated empty spacer column (gs4[:, 2]) ensures Panel B/C y-labels NEVER collide with Panel A colorbar!
    ax_sp = fig4.add_subplot(gs4[:, 2]); ax_sp.axis("off")

    # Panel B: 6-Domain Mean |rho| Block Matrix
    ax4b = fig4.add_subplot(gs4[0, 3])
    dom_order = ["AirQuant气道树", "分叶气道/伴行BAR", "肺血管/微血管", "心腔/去噪钙化", "连续HU肺气肿/膈肌", "五肺叶1mm LoG纹理"]
    dom_map_key = {
        "AirQuant气道树": "AirQuant气道树",
        "V2分叶气道/伴行BAR": "分叶气道/伴行BAR",
        "肺血管/V2微血管": "肺血管/微血管",
        "心腔/V2去噪钙化": "心腔/去噪钙化",
        "连续HU肺气肿/3D膈肌": "连续HU肺气肿/膈肌",
        "五肺叶1mm LoG纹理": "五肺叶1mm LoG纹理",
    }
    dom_mat = np.zeros((6, 6))
    for i, d1 in enumerate(dom_order):
        idx1 = [k for k, (_, dm, _) in enumerate(HEAT_FEATURES) if dom_map_key[dm] == d1]
        for j, d2 in enumerate(dom_order):
            idx2 = [k for k, (_, dm, _) in enumerate(HEAT_FEATURES) if dom_map_key[dm] == d2]
            vals = [abs(corr_mat[a, b]) for a in idx1 for b in idx2 if a != b]
            dom_mat[i, j] = float(np.mean(vals)) if vals else 1.0
    im_b = ax4b.imshow(dom_mat, cmap="YlOrRd", vmin=0.0, vmax=0.75, aspect="auto")
    ax4b.set_xticks(range(6)); ax4b.set_yticks(range(6))
    ax4b.set_xticklabels(dom_order, rotation=24, ha="right", fontsize=8.2)
    ax4b.set_yticklabels(dom_order, fontsize=8.4)
    for i in range(6):
        for j in range(6):
            ax4b.text(j, i, f"{dom_mat[i, j]:.2f}", ha="center", va="center", fontsize=8.8,
                      fontweight="bold", color="white" if dom_mat[i, j] >= 0.42 else "#1E293B")
    fig4.colorbar(im_b, ax=ax4b, fraction=0.045, pad=0.025, label="模块间平均 |ρ|")
    ax4b.set_title("B. 六大解剖-组学模块内部共线性与跨模块耦合矩阵", fontsize=10.6, fontweight="bold", color="#0F294A", pad=8)

    # Panel C: Top 12 Cross-Domain Physiological Couplings (concise non-overflowing Chinese names)
    ax4c = fig4.add_subplot(gs4[1, 3])
    SHORT_PAIR_LBL = {
        "横断面 Wells PA/AscAo": "Wells PA/AscAo",
        "三维 PA/Ao 容积比": "PA/Ao容积比",
        "V2 球开运算 BV5/TBV%": "球开运算 BV5/TBV%",
        "V2 球开运算 BV10/TBV%": "球开运算 BV10/TBV%",
        "左心房三维容积 (LA Vol)": "左心房容积",
        "右心房三维容积 (RA Vol)": "右心房容积",
        "右室/左室容积比 (RV/LV)": "RV/LV容积比",
        "三维 CT 心胸比 (CTR)": "三维心胸比 CTR",
        "V2 核平滑非门控 CAC": "核平滑 CAC",
        "V2 去噪胸主动脉壁钙化": "胸主动脉钙化",
        "原始连续 HU LAA-950%": "连续HU LAA-950%",
        "原始连续 HU Perc15": "连续HU Perc15",
        "上下肺叶肺气肿梯度": "上下叶肺气肿梯度",
        "V2 3D 膈穹窿高度 (mm)": "3D膈穹窿高度",
        "隆突上横断面气管指数 TI": "隆突上气管指数",
        "V2 右上叶气道/肺叶比‰": "右上叶气道比‰",
        "V2 右下叶气道/肺叶比‰": "右下叶气道比‰",
        "V2 气道发育不匹配比": "气道发育不匹配比",
        "同束伴行内腔 BAR>1.0%": "同束内腔BAR>1.0%",
        "AirQuant 全树壁厚 Pi10": "全树壁厚 Pi10",
        "V2 原生树段级 WA%_G3-6": "原生段级 WA%_G3-6",
        "左下叶 LoG(1mm) 灰度方差": "左下叶LoG方差",
        "右上叶 LoG(1mm) 灰度方差": "右上叶LoG方差",
    }
    cross_pairs = []
    for i in range(len(HEAT_FEATURES)):
        for j in range(i + 1, len(HEAT_FEATURES)):
            if HEAT_FEATURES[i][1] != HEAT_FEATURES[j][1]:
                r_v = float(corr_mat[i, j])
                s1 = SHORT_PAIR_LBL.get(HEAT_FEATURES[i][2], HEAT_FEATURES[i][2])
                s2 = SHORT_PAIR_LBL.get(HEAT_FEATURES[j][2], HEAT_FEATURES[j][2])
                cross_pairs.append((abs(r_v), r_v, f"{s1} × {s2}"))
    cross_pairs.sort(key=lambda t: t[0], reverse=True)
    top12 = cross_pairs[:12][::-1]
    yp4 = np.arange(len(top12))
    bar_c = ["#DC2626" if x[1] > 0 else "#2563EB" for x in top12]
    ax4c.barh(yp4, [x[1] for x in top12], color=bar_c, height=0.62, alpha=0.88)
    for idx_k, (_, rv, _) in enumerate(top12):
        ax4c.text(rv + (0.025 if rv >= 0 else -0.025), idx_k, f"ρ={rv:+.2f}",
                  ha="left" if rv >= 0 else "right", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax4c.axvline(0.0, color="#0F172A", lw=0.9)
    ax4c.set_yticks(yp4); ax4c.set_yticklabels([x[2] for x in top12], fontsize=8.0, color="#1E293B")
    ax4c.set_xlim(-0.86, 0.86)
    ax4c.set_xlabel("跨模块 Spearman 相关系数 ρ（红=正向协同 / 蓝=负向拮抗）", fontsize=8.8)
    ax4c.set_title("C. 跨解剖模块生理学强耦合特征对 Top 12", fontsize=10.6, fontweight="bold", color="#0F294A", pad=8)
    ax4c.grid(axis="x", alpha=0.20)

    p_fig4 = FIG_DIR / "Fig4_Feature_Correlation_Heatmap_and_DomainMatrix.png"
    fig4.savefig(p_fig4, dpi=300, bbox_inches="tight")
    plt.close(fig4)

    # ========================================================================= #
    # FIGURE 5: 4-Panel L1-LASSO Standardized Coefficient Lollipop Forest
    # ========================================================================= #
    print("[6/8] Rendering Fig 5 (4-Panel L1-LASSO Standardized Nonzero Coefficient Lollipop Forest)...", flush=True)
    FEAT_CN_MAP = {c: (d, l) for c, d, l in HEAT_FEATURES}
    FEAT_CN_EXTRA = {
        "v2::BV5_to_10_TBV_pct": ("肺血管/V2微血管", "中细血管占比 BV5–10/TBV%"),
        "v2::Intraparenchymal_Airway_to_Lung_Vol_permille": ("气道/V2伴行BAR", "全肺实质内气道/肺容积比 (‰)"),
        "norm::Vessel_Volume_mm3": ("肺血管/V2微血管", "全肺血管三维总容积 (mm³)"),
        "norm::Vessel_Branch_Count": ("肺血管/V2微血管", "肺血管树骨架分支总数"),
        "norm::Vessel_Tortuosity_Mean": ("肺血管/V2微血管", "肺血管平均迂曲度"),
        "norm::Aorta_Wall_Fraction": ("肺血管/V2微血管", "胸主动脉壁厚/管腔占比"),
        "norm::EpiFat_Mean_HU": ("连续HU肺气肿/3D膈肌", "心外膜脂肪平均衰减 (HU)"),
        "orig_hu::EpiFat_Mean_HU": ("连续HU肺气肿/3D膈肌", "原始连续HU 心外膜脂肪均值"),
        "norm::Lobe_RML_Vol_pct_of_lung": ("连续HU肺气肿/3D膈肌", "右中叶占全肺容积比 (%)"),
        "norm::Lobe_RUL_Vol_pct_of_lung": ("连续HU肺气肿/3D膈肌", "右上叶占全肺容积比 (%)"),
        "norm::Lobe_RLL_Vol_pct_of_lung": ("连续HU肺气肿/3D膈肌", "右下叶占全肺容积比 (%)"),
        "norm::Lobe_LLU_Vol_pct_of_lung": ("连续HU肺气肿/3D膈肌", "左上叶占全肺容积比 (%)"),
        "norm::Lobe_LLL_Vol_pct_of_lung": ("连续HU肺气肿/3D膈肌", "左下叶占全肺容积比 (%)"),
        "aq::TD_ratio_cv_all": ("气道/V2伴行BAR", "全树气道管壁/内径比变异系数"),
        "aq::std_tortuosity": ("气道/V2伴行BAR", "全树支气管迂曲度标准差"),
        "aq::mean_tortuosity": ("气道/V2伴行BAR", "全树支气管平均迂曲度"),
        "aq::wall_hu_mean": ("气道/V2伴行BAR", "全树气道管壁平均密度 (HU)"),
        "aq::wall_hu_std": ("气道/V2伴行BAR", "全树气道管壁密度标准差"),
    }
    ORGAN_CN = {
        "heart_atrium_left": ("心腔/V2去噪钙化", "左心房"),
        "heart_atrium_right": ("心腔/V2去噪钙化", "右心房"),
        "heart_ventricle_right": ("心腔/V2去噪钙化", "右心室"),
        "heart_ventricle_left": ("心腔/V2去噪钙化", "左心室"),
        "heart_myocardium": ("心腔/V2去噪钙化", "左室心肌"),
        "heart": ("心腔/V2去噪钙化", "全心脏"),
        "pulmonary_artery": ("肺血管/V2微血管", "主肺动脉"),
        "lung_vessels": ("肺血管/V2微血管", "全肺血管"),
        "aorta": ("肺血管/V2微血管", "胸主动脉"),
        "trachea": ("气道/V2伴行BAR", "主气管"),
        "lung_trachea_bronchia": ("气道/V2伴行BAR", "肺内支气管树"),
        "lung_upper_lobe_right": ("连续HU肺气肿/3D膈肌", "右上叶"),
        "lung_middle_lobe_right": ("连续HU肺气肿/3D膈肌", "右中叶"),
        "lung_lower_lobe_right": ("连续HU肺气肿/3D膈肌", "右下叶"),
        "lung_upper_lobe_left": ("连续HU肺气肿/3D膈肌", "左上叶"),
        "lung_lower_lobe_left": ("连续HU肺气肿/3D膈肌", "左下叶"),
    }
    METRIC_CN = {
        "MeshVolume": "三维容积",
        "Sphericity": "三维球形度",
        "Maximum3DDiameter": "三维最大径",
        "Mean": "平均密度 (HU)",
        "InterquartileRange": "密度四分位距",
        "10Percentile": "10分位密度 (HU)",
        "90Percentile": "90分位响应",
        "Skewness": "灰度偏度",
        "GrayLevelVariance": "灰度方差",
        "RunEntropy": "游程熵",
        "InverseVariance": "逆差矩",
        "SmallAreaEmphasis": "小区域强调",
        "SizeZoneNonUniformityNormalized": "区域大小非均匀度",
        "ZoneEntropy": "区域熵",
        "Contrast": "对比度",
        "Busyness": "纹理繁忙度",
        "Coarseness": "纹理粗糙度",
    }

    def _pretty_feat_label(col: str) -> tuple[str, str]:
        if col in FEAT_CN_MAP:
            return FEAT_CN_MAP[col]
        if col in FEAT_CN_EXTRA:
            return FEAT_CN_EXTRA[col]
        parts = col.split("::")
        if len(parts) == 3:
            _, organ, feat = parts
            dom, org_cn = ORGAN_CN.get(organ, ("连续HU肺气肿/3D膈肌", organ))
            f_tail = feat.split("_")[-1]
            m_cn = METRIC_CN.get(f_tail, f_tail)
            if "log-sigma-1-0-mm" in feat:
                return ("五肺叶1mm LoG纹理", f"{org_cn} LoG(1mm) {m_cn}")
            if "wavelet-" in feat:
                band = feat.split("_")[0].replace("wavelet-", "小波")
                return ("五肺叶1mm LoG纹理", f"{org_cn} {band} {m_cn}")
            return (dom, f"{org_cn} {m_cn}")
        return ("连续HU肺气肿/3D膈肌", col.split("::")[-1])

    DOM_COLORS = {
        "肺血管/V2微血管": "#DC2626",
        "心腔/V2去噪钙化": "#7C3AED",
        "气道/V2伴行BAR": "#0D9488",
        "V2分叶气道/伴行BAR": "#0D9488",
        "AirQuant气道树": "#0D9488",
        "连续HU肺气肿/3D膈肌": "#2563EB",
        "五肺叶1mm LoG纹理": "#EA580C",
    }

    def _fit_lasso_forest_data(X_mat: np.ndarray, col_names: list[str], y_tr: np.ndarray, screen80: bool = False):
        med = np.nanmedian(X_mat, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(X_mat), X_mat, med)
        lo = np.percentile(Xi, 1.0, axis=0); hi = np.percentile(Xi, 99.0, axis=0)
        Xc_i = np.clip(Xi, lo, hi)
        if screen80 and Xc_i.shape[1] > 120:
            aucs = np.array([abs(safe_auc(y_tr, Xc_i[:, j]) - 0.5) for j in range(Xc_i.shape[1])])
            top_idx = np.argsort(aucs)[::-1][:80]
            Xc_i = Xc_i[:, top_idx]
            col_names = [col_names[j] for j in top_idx]
        mu = Xc_i.mean(axis=0); sd = np.where(Xc_i.std(axis=0) < 1e-8, 1.0, Xc_i.std(axis=0))
        Xz = (Xc_i - mu) / sd
        l1 = LogisticRegressionCV(Cs=[0.05, 0.1, 0.25, 0.5, 1.0], cv=3, penalty="l1", solver="liblinear",
                                  scoring="roc_auc", class_weight="balanced", max_iter=1500, random_state=SEED).fit(Xz, y_tr)
        coefs = l1.coef_.ravel()

        # 5-fold CV selection stability count
        skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        counts = np.zeros(len(col_names), dtype=int)
        for itr, _ in skf5.split(Xz, y_tr):
            lf = LogisticRegression(C=float(l1.C_[0]), penalty="l1", solver="liblinear",
                                    class_weight="balanced", max_iter=1500, random_state=SEED).fit(Xz[itr], y_tr[itr])
            counts += (np.abs(lf.coef_.ravel()) > 1e-4).astype(int)

        nz = np.flatnonzero(np.abs(coefs) > 1e-3)
        order = nz[np.argsort(np.abs(coefs[nz]))[::-1]][:12]
        items = []
        for j in order:
            dom, cname = _pretty_feat_label(col_names[j])
            items.append((f"{cname} ({counts[j]}/5折)", float(coefs[j]), DOM_COLORS.get(dom, "#334155")))
        return items[::-1], len(nz)

    f_p4, nz_p4 = _fit_lasso_forest_data(X_bio_v2[tr_p4], ds["clean_bio_cols"], ytr_p4, False)
    f_p1, nz_p1 = _fit_lasso_forest_data(X_bio_v2[tr_p1], ds["clean_bio_cols"], ytr_p1, False)
    f_p3, nz_p3 = _fit_lasso_forest_data(X_bio_v2[tr_p3], ds["clean_bio_cols"], ytr_p3, False)
    f_s1, nz_s1 = _fit_lasso_forest_data(X_full_v2[tr_s1], ds["clean_full_cols"], ytr_s1, True)

    lasso_json = {
        "P4_J96": {"n_nonzero": int(nz_p4), "top_desc": [{"label": x[0], "beta": x[1]} for x in f_p4[::-1]]},
        "P1_I48": {"n_nonzero": int(nz_p1), "top_desc": [{"label": x[0], "beta": x[1]} for x in f_p1[::-1]]},
        "P3_I27clean": {"n_nonzero": int(nz_p3), "top_desc": [{"label": x[0], "beta": x[1]} for x in f_p3[::-1]]},
        "S1_Spectrum": {"n_nonzero": int(nz_s1), "top_desc": [{"label": x[0], "beta": x[1]} for x in f_s1[::-1]]},
        "heatmap_top_couplings": [{"pair": x[2], "rho": x[1]} for x in top12[::-1]],
        "airway_atlas_cases": {
            "J47": {"P_Air": pr_j47 if "pr_j47" in locals() else None},
        },
    }
    (DATA_DIR / "lasso_4endpoints_top_signatures.json").write_text(
        json.dumps(lasso_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig5 = plt.figure(figsize=(17.8, 11.4), facecolor="white")
    gs5 = GridSpec(2, 2, figure=fig5, hspace=0.32, wspace=0.55)
    fig5.suptitle(
        "图 5. 四大核心临床终点 L1-LASSO 最终非零特征与标准化回归系数森林图（开发队列拟合锁定）\n"
        "（颜色区分解剖模态：红=肺血管/V2微血管，紫=心腔/V2去噪钙化，青=气道/V2伴行BAR，蓝=连续HU肺气肿/3D膈肌，橙=五肺叶1mm LoG纹理）",
        fontsize=12.4, fontweight="bold", color="#0F294A", y=0.97,
    )

    for ax_pos, title_f, items_f in [
        (gs5[0, 0], f"A. 全人群编码呼吸衰竭 (P4_J96, CleanBio_129 共筛出 {nz_p4} 项非零)", f_p4),
        (gs5[0, 1], f"B. 全人群心房颤动 (P1_I48, CleanBio_129 共筛出 {nz_p1} 项非零)", f_p1),
        (gs5[1, 0], f"C. 全人群继发肺心病 (P3_I27_clean, CleanBio_129 共筛出 {nz_p3} 项非零)", f_p3),
        (gs5[1, 1], f"D. 早半程锁定气道谱系 (S1 纯J44 vs 纯J47, CleanFull_2184 共 {nz_s1} 项非零)", f_s1),
    ]:
        ax = fig5.add_subplot(ax_pos)
        yy = np.arange(len(items_f))
        max_b = max(0.35, max(abs(x[1]) for x in items_f) * 1.40)
        ax.axvline(0.0, color="#0F172A", lw=1.0)
        for i, (lbl_f, beta_v, col_f) in enumerate(items_f):
            ax.plot([0, beta_v], [i, i], color=col_f, lw=2.3)
            ax.scatter([beta_v], [i], color=col_f, s=55, zorder=5)
            ax.text(beta_v + (max_b * 0.032 if beta_v >= 0 else -max_b * 0.032), i, f"β={beta_v:+.3f}",
                    ha="left" if beta_v >= 0 else "right", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")
        ax.set_yticks(yy); ax.set_yticklabels([x[0] for x in items_f], fontsize=8.2, color="#1E293B")
        ax.set_xlim(-max_b, max_b)
        ax.set_xlabel("L1-LASSO 标准化回归系数 β", fontsize=9.0)
        ax.set_title(title_f, fontsize=10.2, fontweight="bold", color="#0F294A", pad=8)
        ax.grid(axis="x", alpha=0.22)

    p_fig5 = FIG_DIR / "Fig5_L1_LASSO_Nonzero_Coefficients_Forest.png"
    fig5.savefig(p_fig5, dpi=300, bbox_inches="tight")
    plt.close(fig5)

    # ========================================================================= #
    # FIGURE 6: Real 3D CT Four-Quadrant Atlas (Clean Top-Journal Title Copy)
    # ========================================================================= #
    print("[7/8] Rendering Fig 6 (Real 3D CT 4-Quadrant Atlas) & Fig 7 (Airway Continuum 1mm LoG + Radar Atlas)...", flush=True)
    rep_cases = etio["representative_cases_2026_02"]
    fig6 = plt.figure(figsize=(16.5, 9.4), facecolor="white")
    gs6 = GridSpec(2, 4, figure=fig6, hspace=0.38, wspace=0.14)
    fig6.suptitle(
        "图 6. 留出批次 2026-02 四象限代表患者真实三维平扫胸部 CT 四心腔与主肺动脉分叉切面图谱\n"
        "（上排：四心腔切面 [紫=LA, 青=RA, 橙=RV, 绿=LV]；下排：主肺动脉分叉切面 [黄=PA, 红=Ao, 蓝=Trachea]）",
        fontsize=12.4, fontweight="bold", color="#0F294A", y=0.97,
    )
    q_titles6 = {
        "Q0_LowBoth": ("Case-Q0 双低代偿型", "#2563EB"),
        "Q1_HighRH_Only": ("Case-Q1 右心-呼衰主导型", "#D97706"),
        "Q2_HighAF_Only": ("Case-Q2 左房-房颤主导型", "#7C3AED"),
        "Q3_HighBoth": ("Case-Q3 双高危共病型", "#DC2626"),
    }
    for col_i, qk in enumerate(q_ord):
        cinfo = rep_cases[qk]
        h_img, p_img = render_ct_pair_for_patient(cinfo["cohort"], cinfo["patient_folder"])
        t_lbl, t_col = q_titles6[qk]
        ax_h = fig6.add_subplot(gs6[0, col_i])
        ax_h.imshow(h_img); ax_h.set_xticks([]); ax_h.set_yticks([])
        for sp in ax_h.spines.values(): sp.set_edgecolor(t_col); sp.set_linewidth(2.0)
        bnp_s = f" | BNP={cinfo['NTproBNP']:.0f}" if cinfo["NTproBNP"] is not None else ""
        ax_h.set_title(f"{t_lbl}\n{cinfo['age']}岁{cinfo['sex']} · {cinfo['icd_tags']}\nP_RH={cinfo['P_RH']:.2f} · P_AF={cinfo['P_AF']:.2f}{bnp_s}",
                       fontsize=9.2, fontweight="bold", color=t_col, pad=6)
        ax_h.set_xlabel(f"LA={cinfo['LA_mL']:.0f} mL | RA={cinfo['RA_mL']:.0f} mL | RV/LV={cinfo['RV_LV']:.2f}",
                        fontsize=8.6, fontweight="bold", color="#1E293B", labelpad=4)
        ax_p = fig6.add_subplot(gs6[1, col_i])
        ax_p.imshow(p_img); ax_p.set_xticks([]); ax_p.set_yticks([])
        for sp in ax_p.spines.values(): sp.set_edgecolor("#64748B"); sp.set_linewidth(1.4)
        ax_p.set_xlabel(f"Wells PA/AscAo={cinfo['PA_AscAo']:.2f} | V2 BV5/TBV={cinfo['V2_BV5_pct']:.1f}%\n"
                        f"隆突上气管TI={cinfo['Trachea_TI']:.2f} | 连续HU LAA950={cinfo['LAA950_pct']:.1f}%",
                        fontsize=8.3, color="#334155", labelpad=5)
    p_fig6 = FIG_DIR / "Fig6_Real_CT_FourQuadrant_Cardiac_PA_Atlas.png"
    fig6.savefig(p_fig6, dpi=300, bbox_inches="tight")
    plt.close(fig6)

    # ========================================================================= #
    # FIGURE 7: Real CT Airway Continuum (Pure J47 -> BCOS -> Pure J44) + 1mm LoG + V2 Radar Atlas
    # ========================================================================= #
    # Select 3 clean representative 2026-05 patients (Pure J47, Held-out BCOS, Pure J44)
    idx_j47_late = te_s1[yte_s1 == 0]
    idx_j44_late = te_s1[yte_s1 == 1]

    def _pick_airway_case(cand_idx: np.ndarray, probs: np.ndarray, target_p: float, laa_bounds: tuple[float, float] | None = None):
        ok = [
            i for i in range(len(cand_idx))
            if np.isfinite(Xc.iloc[cand_idx[i]]["v2::Lobar_Airway_to_Lobe_Vol_permille_RUL"])
            and np.isfinite(Xc.iloc[cand_idx[i]]["orig_hu::Lung_LAA950_pct"])
            and np.isfinite(Xc.iloc[cand_idx[i]]["v2::AQ_NativeTopology_WA_pct_gen3to6"])
        ]
        if laa_bounds is not None:
            ok_laa = [i for i in ok if laa_bounds[0] <= float(Xc.iloc[cand_idx[i]]["orig_hu::Lung_LAA950_pct"]) <= laa_bounds[1]]
            if ok_laa:
                ok = ok_laa
        if not ok:
            ok = list(range(len(cand_idx)))
        best_k = min(ok, key=lambda k: abs(float(probs[k]) - target_p))
        return int(cand_idx[best_k]), float(probs[best_k])

    i_j47, pr_j47 = _pick_airway_case(idx_j47_late, p_s1_v2_tex[yte_s1 == 0], 0.08, laa_bounds=(0.0, 6.0))
    i_bcos, pr_bcos = _pick_airway_case(bcos_idx, p_bcos_v2_tex, 0.50, laa_bounds=(7.0, 19.0))
    i_j44, pr_j44 = _pick_airway_case(idx_j44_late, p_s1_v2_tex[yte_s1 == 1], 0.94, laa_bounds=(24.0, 99.0))

    RADAR_COLS = [
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "右上叶气道/肺叶‰", True),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RLL", "右下叶气道/肺叶‰", True),
        ("norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", "左下叶 LoG(1mm)\n管周纹理方差", True),
        ("v2::AQ_NativeTopology_WA_pct_gen3to6", "原生树段级\nWA%_G3-6", True),
        ("orig_hu::Lung_LAA950_pct", "原始连续HU\nLAA-950%", True),
        ("v2::Diaphragm_3D_DomeHeight_Mean_mm", "3D 膈穹窿低平\n(过度充气)", False),  # lower dome = higher hyperinflation!
    ]
    m05_air = (coh == "2026-05") & np.isin(m3, ["J44", "J47"])
    pct_ref = {}
    for col, _, higher_hi in RADAR_COLS:
        vals = pd.to_numeric(Xc.loc[m05_air, col], errors="coerce").to_numpy(float)
        ok_v = vals[np.isfinite(vals)]
        pct_ref[col] = (np.sort(ok_v), higher_hi)

    def _get_pct(row_idx: int, col: str) -> float:
        v = float(Xc.iloc[row_idx][col])
        arr_s, h_hi = pct_ref[col]
        if not np.isfinite(v) or len(arr_s) == 0:
            return 50.0
        p = 100.0 * float(np.searchsorted(arr_s, v)) / float(len(arr_s))
        return p if h_hi else (100.0 - p)

    def _render_airway_ct_panels(folder: str):
        ndir = Path(r"E:\DICOM\2026-05-nifti") / folder
        sdir = Path(r"E:\DICOM\2026-05-seg-normalized") / f"{folder}_masks"
        cts = sorted(glob.glob(str(ndir / "*_normalized.nii.gz")))
        ct_img = sitk.ReadImage(cts[0])
        dmat = ct_img.GetDirection()
        flip_y_ax = (float(dmat[4]) < 0.0)   # LPS dir_yy > 0 already has row 0 = Anterior (Sternum UP)
        flip_x_ax = (float(dmat[0]) < 0.0)   # LPS dir_xx > 0 already has col 0 = Patient Right
        flip_z_cor = (float(dmat[8]) > 0.0)  # LPS dir_zz > 0 has z=0 Inferior -> flipud puts Apex UP
        ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
        aw = sitk.GetArrayFromImage(sitk.ReadImage(str(sdir / "lung_trachea_bronchia.nii.gz"))) > 0
        ves = sitk.GetArrayFromImage(sitk.ReadImage(str(sdir / "lung_vessels.nii.gz"))) > 0
        lung = np.zeros_like(aw, dtype=bool)
        for lm in ("lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "lung_upper_lobe_left", "lung_lower_lobe_left"):
            p_m = sdir / f"{lm}.nii.gz"
            if p_m.is_file():
                lung |= (sitk.GetArrayFromImage(sitk.ReadImage(str(p_m))) > 0)

        # Coronal slice through main bronchi + lower lobes
        yc = int(np.argmax(aw.sum(axis=(0, 2))))
        cor_ct = np.clip((ct[:, yc, :] - (-1350.0)) / 1500.0, 0.0, 1.0)
        cor_rgb = np.stack([cor_ct, cor_ct, cor_ct], axis=-1)
        cor_emph = lung[:, yc, :] & (ct[:, yc, :] < -950.0)
        cor_rgb[cor_emph] = 0.55 * cor_rgb[cor_emph] + 0.45 * np.array([0.92, 0.78, 0.15])
        cor_rgb[aw[:, yc, :]] = 0.25 * cor_rgb[aw[:, yc, :]] + 0.75 * np.array([0.08, 0.72, 0.90])
        if flip_z_cor:
            cor_rgb = np.flipud(cor_rgb)
        if flip_x_ax:
            cor_rgb = np.fliplr(cor_rgb)
        cor_rgb = (np.clip(cor_rgb, 0, 1) * 255).astype(np.uint8)

        # Axial mid-lower lung slice with highest intraparenchymal airway presence
        aw_in = aw & lung
        za = int(np.argmax(aw_in.sum(axis=(1, 2)))) if aw_in.any() else ct.shape[0] // 2
        ax_ct = np.clip((ct[za] - (-1350.0)) / 1500.0, 0.0, 1.0)
        ax_rgb = np.stack([ax_ct, ax_ct, ax_ct], axis=-1)
        emph_z = lung[za] & (ct[za] < -950.0)
        ax_rgb[emph_z] = 0.55 * ax_rgb[emph_z] + 0.45 * np.array([0.90, 0.76, 0.14])
        ax_rgb[ves[za] & lung[za]] = 0.45 * ax_rgb[ves[za] & lung[za]] + 0.55 * np.array([0.95, 0.30, 0.45])
        ax_rgb[aw_in[za]] = 0.20 * ax_rgb[aw_in[za]] + 0.80 * np.array([0.05, 0.82, 0.95])

        # 1.0 mm 3D LoG filter magnitude inside lungs on slice za (using 7-slice slab around za for true 3D LoG!)
        z0, z1 = max(0, za - 4), min(ct.shape[0], za + 5)
        slab = np.clip(ct[z0:z1], -1024.0, 400.0)
        log_3d = np.abs(gaussian_laplace(slab, sigma=1.0))[za - z0]
        log_masked = np.where(lung[za], log_3d, 0.0)
        vmax = float(np.percentile(log_masked[lung[za]], 98)) if lung[za].any() else 100.0
        log_norm = np.clip(log_masked / max(1.0, vmax), 0.0, 1.0)
        log_cmap = plt.cm.inferno(log_norm)[:, :, :3]
        bg_g = np.stack([ax_ct * 0.35] * 3, axis=-1)
        log_rgb = np.where(lung[za][:, :, None], log_cmap, bg_g)

        yy, xx = np.nonzero(lung[za])
        if len(yy) > 20:
            sy = slice(max(0, yy.min() - 14), min(ct.shape[1], yy.max() + 14))
            sx = slice(max(0, xx.min() - 14), min(ct.shape[2], xx.max() + 14))
            ax_rgb = ax_rgb[sy, sx]
            log_rgb = log_rgb[sy, sx]
        if flip_y_ax:
            ax_rgb = np.flipud(ax_rgb); log_rgb = np.flipud(log_rgb)
        if flip_x_ax:
            ax_rgb = np.fliplr(ax_rgb); log_rgb = np.fliplr(log_rgb)
        return cor_rgb, (np.clip(ax_rgb, 0, 1) * 255).astype(np.uint8), (np.clip(log_rgb, 0, 1) * 255).astype(np.uint8)

    fig7 = plt.figure(figsize=(18.0, 13.0), facecolor="white")
    gs7 = GridSpec(3, 4, figure=fig7, hspace=0.42, wspace=0.28)
    fig7.suptitle(
        "图 7. 慢性结构性气道疾病连续谱（纯 J47 支扩 — 留出 BCOS 重叠 — 纯 J44 慢阻肺）真实平扫 CT、1.0 mm LoG 滤波响应与 V2 雷达图谱\n"
        "（左至右：冠状位气道与肺气肿叠加、轴位高分辨肺窗 [青=气道/红=伴行血管/黄=<-950HU]、1.0 mm 归一化 LoG 管周滤波响应图与六维百分位雷达图）",
        fontsize=12.0, fontweight="bold", color="#0F294A", y=0.97,
    )

    air_specs = [
        (i_j47, pr_j47, "Case-J47 · 纯支气管扩张极", "Case-J47 · Pure Bronchiectasis Pole", "#0D9488"),
        (i_bcos, pr_bcos, "Case-BCOS · 慢阻肺合并支扩重叠态", "Case-BCOS · Held-Out Overlap State", "#D97706"),
        (i_j44, pr_j44, "Case-J44 · 肺气肿型慢阻肺极", "Case-J44 · Emphysematous COPD Pole", "#2563EB"),
    ]
    RADAR_COLS_EN = [
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "RUL Airway/Lobe ‰"),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RLL", "RLL Airway/Lobe ‰"),
        ("norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", "LLL 1mm LoG\nGL Variance"),
        ("v2::AQ_NativeTopology_WA_pct_gen3to6", "Native\nWA%_G3-6"),
        ("orig_hu::Lung_LAA950_pct", "Cont-HU\nLAA-950%"),
        ("v2::Diaphragm_3D_DomeHeight_Mean_mm", "3D Diaphragm\nFlattening"),
    ]
    angles = np.linspace(0, 2 * np.pi, len(RADAR_COLS), endpoint=False).tolist()
    angles_closed = angles + angles[:1]
    cached_air_panels = []

    for row_i, (ridx, pr_v, rtitle, rtitle_en, rcol) in enumerate(air_specs):
        fld = str(meta.iloc[ridx]["patient_folder"])
        age_v = int(round(float(meta.iloc[ridx]["Age"])))
        sex_v = "男" if float(meta.iloc[ridx]["Sex_Male"]) == 1.0 else "女"
        sex_en = "M" if sex_v == "男" else "F"
        cor_im, ax_im, log_im = _render_airway_ct_panels(fld)
        laa_v = float(Xc.iloc[ridx]["orig_hu::Lung_LAA950_pct"])
        rul_v = float(Xc.iloc[ridx]["v2::Lobar_Airway_to_Lobe_Vol_permille_RUL"])
        wa_v = float(Xc.iloc[ridx]["v2::AQ_NativeTopology_WA_pct_gen3to6"])
        log_v = float(Xc.iloc[ridx]["norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance"])
        rvals = [_get_pct(ridx, c) for c, _, _ in RADAR_COLS]
        rvals_c = rvals + rvals[:1]
        cached_air_panels.append((ridx, pr_v, rtitle_en, rcol, age_v, sex_en, cor_im, ax_im, log_im, laa_v, rul_v, wa_v, log_v, rvals_c))

        a1 = fig7.add_subplot(gs7[row_i, 0])
        a1.imshow(cor_im); a1.set_xticks([]); a1.set_yticks([])
        a1.set_title(f"{rtitle}\n({age_v}岁{sex_v} | 连续谱得分 P_Air = {pr_v:.2f})", fontsize=9.4, fontweight="bold", color=rcol, pad=5)
        a1.set_xlabel(f"V2 右上叶气道比={rul_v:.2f}‰ | 连续HU LAA950={laa_v:.1f}%", fontsize=8.0, color="#1E293B")

        a2 = fig7.add_subplot(gs7[row_i, 1])
        a2.imshow(ax_im); a2.set_xticks([]); a2.set_yticks([])
        a2.set_title("中下肺叶轴位高分辨肺窗 (支气管+伴行血管+肺气肿)", fontsize=8.8, fontweight="bold", color="#0F294A", pad=5)
        a2.set_xlabel(f"原生树段级 WA%_G3-6 = {wa_v:.1f}%", fontsize=8.0, color="#1E293B")

        a3 = fig7.add_subplot(gs7[row_i, 2])
        a3.imshow(log_im); a3.set_xticks([]); a3.set_yticks([])
        a3.set_title("1.0 mm 归一化 LoG (σ=1.0mm) 管周微结构响应热图", fontsize=8.8, fontweight="bold", color="#0F294A", pad=5)
        a3.set_xlabel(f"左下叶 LoG(1mm) 纹理方差 = {log_v:.2f}", fontsize=8.0, color="#1E293B")

        a4 = fig7.add_subplot(gs7[row_i, 3], polar=True)
        a4.plot(angles_closed, rvals_c, color=rcol, lw=2.0)
        a4.fill(angles_closed, rvals_c, color=rcol, alpha=0.25)
        a4.set_xticks(angles)
        a4.set_xticklabels([])
        for ang, (_, rlbl, _) in zip(angles, RADAR_COLS):
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            ha = "left" if ca > 0.25 else ("right" if ca < -0.25 else "center")
            va = "bottom" if sa > 0.25 else ("top" if sa < -0.25 else "center")
            r_pos = 114.0 if abs(sa) < 0.35 else 117.0
            a4.text(ang, r_pos, rlbl, ha=ha, va=va, fontsize=7.0, fontweight="bold", color="#1E293B", clip_on=False)
        a4.set_ylim(0, 100); a4.set_yticks([25, 50, 75]); a4.set_yticklabels(["25", "50", "75"], fontsize=6.5, color="#64748B")
        a4.set_title(f"六维百分位雷达 (P_Air={pr_v:.2f})", fontsize=9.0, fontweight="bold", color=rcol, pad=22)

    p_fig7 = FIG_DIR / "Fig7_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png"
    fig7.savefig(p_fig7, dpi=300, bbox_inches="tight")
    plt.close(fig7)

    # Pure-English Fig 7 for International Journal English Video Abstract (ZERO Chinese characters!)
    fig7_en = plt.figure(figsize=(18.0, 13.0), facecolor="white")
    gs7_en = GridSpec(3, 4, figure=fig7_en, hspace=0.42, wspace=0.28)
    fig7_en.suptitle(
        "Figure 7. Chronic Structural Airway Continuum (Pure J47 — Held-Out BCOS — Pure J44) Non-Contrast CT, 1.0 mm LoG & Radar Atlas\n"
        "(Left to Right: Coronal Airway/Emphysema, Upright Axial Lung Window [Cyan=Airway, Red=Vessel, Gold=<-950HU], 1.0 mm LoG Map & 6D Percentile Radar)",
        fontsize=11.8, fontweight="bold", color="#0F294A", y=0.97,
    )
    for row_i, (_ri, pr_v, rtitle_en, rcol, age_v, sex_en, cor_im, ax_im, log_im, laa_v, rul_v, wa_v, log_v, rvals_c) in enumerate(cached_air_panels):
        e1 = fig7_en.add_subplot(gs7_en[row_i, 0])
        e1.imshow(cor_im); e1.set_xticks([]); e1.set_yticks([])
        e1.set_title(f"{rtitle_en}\n({age_v}y {sex_en} | Continuum P_Air = {pr_v:.2f})", fontsize=9.4, fontweight="bold", color=rcol, pad=5)
        e1.set_xlabel(f"RUL Airway={rul_v:.2f}‰ | Cont-HU LAA950={laa_v:.1f}%", fontsize=8.0, color="#1E293B")

        e2 = fig7_en.add_subplot(gs7_en[row_i, 1])
        e2.imshow(ax_im); e2.set_xticks([]); e2.set_yticks([])
        e2.set_title("Upright Axial Lung Window (Airway + Vessel + Emphysema)", fontsize=8.6, fontweight="bold", color="#0F294A", pad=5)
        e2.set_xlabel(f"Native Segmental WA%_G3-6 = {wa_v:.1f}%", fontsize=8.0, color="#1E293B")

        e3 = fig7_en.add_subplot(gs7_en[row_i, 2])
        e3.imshow(log_im); e3.set_xticks([]); e3.set_yticks([])
        e3.set_title("1.0 mm Normalized LoG (σ=1.0 mm) Peribronchial Response", fontsize=8.6, fontweight="bold", color="#0F294A", pad=5)
        e3.set_xlabel(f"LLL 1.0 mm LoG GL Variance = {log_v:.2f}", fontsize=8.0, color="#1E293B")

        e4 = fig7_en.add_subplot(gs7_en[row_i, 3], polar=True)
        e4.plot(angles_closed, rvals_c, color=rcol, lw=2.0)
        e4.fill(angles_closed, rvals_c, color=rcol, alpha=0.25)
        e4.set_xticks(angles); e4.set_xticklabels([])
        for ang, (_, rlbl_en) in zip(angles, RADAR_COLS_EN):
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            ha = "left" if ca > 0.25 else ("right" if ca < -0.25 else "center")
            va = "bottom" if sa > 0.25 else ("top" if sa < -0.25 else "center")
            r_pos = 114.0 if abs(sa) < 0.35 else 117.0
            e4.text(ang, r_pos, rlbl_en, ha=ha, va=va, fontsize=6.9, fontweight="bold", color="#1E293B", clip_on=False)
        e4.set_ylim(0, 100); e4.set_yticks([25, 50, 75]); e4.set_yticklabels(["25", "50", "75"], fontsize=6.5, color="#64748B")
        e4.set_title(f"6D Percentile Radar (P_Air={pr_v:.2f})", fontsize=9.0, fontweight="bold", color=rcol, pad=22)

    fig7_en.savefig(FIG_DIR / "Fig7_EN_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png", dpi=300, bbox_inches="tight")
    plt.close(fig7_en)

    # ========================================================================= #
    # FIGURE 8: Six-Domain V2 Validation, Comorbidity Profile, Adjusted NT-proBNP & Firth Longitudinal
    # ========================================================================= #
    print("[8/8] Rendering Fig 8 (6-Domain V2 Biomarkers, Comorbidity Etiology, 0-Hit NT-proBNP & Firth Longitudinal)...", flush=True)
    fig8 = plt.figure(figsize=(17.0, 10.2), facecolor="white")
    gs8 = GridSpec(2, 2, figure=fig8, hspace=0.38, wspace=0.34)
    fig8.suptitle(
        f"图 8. 六大物理校准标志物留出验证、{len(p961)} 例心肺共病机制分化、cohort848 0-Hit NT-proBNP 与 Firth 惩罚纵向回归\n"
        "（所有检验均严格校正年龄、性别、2021 CKD-EPI eGFR 及基线对应诊断编码，明确标注亚组样本量并呈现横断面与纵向边界）",
        fontsize=12.4, fontweight="bold", color="#0F294A", y=0.97,
    )

    # Panel A: 6-Domain V2 Biomarker Holdout Univariate AUCs
    ax8a = fig8.add_subplot(gs8[0, 0])
    pick_v2 = [
        ("v2::BV5_TBV_pct", "J96", "1. 球开运算 BV5/TBV (呼衰 J96)", "#2563EB"),
        ("v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "J44", "2a. 右上叶气道/肺叶‰ (J44/J47)", "#0D9488"),
        ("v2::Local_Companion_BAR_gt1_pct", "J44", "2b. 同束伴行内腔 BAR>1.0% (J44/J47)", "#14B8A6"),
        ("v2::Denoised_ThoracicAorta_Calc_Volume_mm3", "I20", "3. 核平滑胸主动脉钙化 (冠心病)", "#7C3AED"),
        ("orig_hu::Lung_Perc15_HU", "J44", "4. 原始连续HU Perc15 (J44/J47)", "#3B82F6"),
        ("v2::AQ_NativeTopology_WA_pct_gen3to6", "J44", "5. 原生树段级 WA%_G3-6 (J44/J47)", "#EA580C"),
        ("v2::Diaphragm_3D_DomeHeight_Mean_mm", "J96", "6. 3D 膈穹窿高度 mm (呼衰 J96)", "#D97706"),
    ]
    v2_lbls, v2_vals, v2_cols, v2_qs = [], [], [], []
    for f_col, ep_sub, s_lbl, c_hex in pick_v2:
        sr = v2_aud[(v2_aud["v2_feature"] == f_col) & (v2_aud["holdout_endpoint"].str.contains(ep_sub))]
        if len(sr):
            v2_lbls.append(s_lbl)
            v2_vals.append(float(sr.iloc[0]["v2_holdout_auc"]))
            v2_qs.append(float(sr.iloc[0]["v2_bh_fdr_q"]))
            v2_cols.append(c_hex)
    yv8 = np.arange(len(v2_lbls))[::-1]
    ax8a.barh(yv8, v2_vals, color=v2_cols, height=0.58)
    for i, (val, qv) in enumerate(zip(v2_vals, v2_qs)):
        ax8a.text(val + 0.006, yv8[i], f"{val:.3f} (q={fmt_p(qv)})", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax8a.set_yticks(yv8); ax8a.set_yticklabels(v2_lbls, fontsize=8.4)
    ax8a.set_xlim(0.50, 0.96)
    ax8a.set_xlabel("未接触留出集单变量判别 AUC (无截断自 0.50 起绘)", fontsize=9.2)
    ax8a.set_title("A. 六大类物理精确算子留出单变量判别与 BH-FDR 显著性", fontsize=10.4, fontweight="bold", color="#0F294A")
    ax8a.grid(axis="x", alpha=0.22)

    # Panel B: 961-Patient Comorbidity vs Emphysema Differentiation
    ax8b = fig8.add_subplot(gs8[0, 1])
    x8 = np.arange(4); bw8 = 0.20
    ax8b.bar(x8 - 1.5 * bw8, [qs[q]["LAA950_med_961"] for q in q_ord], width=bw8, color="#F59E0B", label="连续HU肺气肿 LAA-950 (%)")
    ax8b.bar(x8 - 0.5 * bw8, [qs[q]["Vent_961_pct"] for q in q_ord], width=bw8, color="#DC2626", label="住院机械通气率 (%)")
    ax8b.bar(x8 + 0.5 * bw8, [qs[q]["HTN_961_pct"] for q in q_ord], width=bw8, color="#7C3AED", label="合并高血压 (%)")
    ax8b.bar(x8 + 1.5 * bw8, [qs[q]["CAD_961_pct"] for q in q_ord], width=bw8, color="#2563EB", label="合并冠心病 (%)")
    ax8b.set_xticks(x8)
    ax8b.set_xticklabels([f"Q0\n(n={qs['Q0_LowBoth']['n_961']})", f"Q1\n(n={qs['Q1_HighRH_Only']['n_961']})",
                          f"Q2\n(n={qs['Q2_HighAF_Only']['n_961']})", f"Q3\n(n={qs['Q3_HighBoth']['n_961']})"], fontsize=9.0)
    ax8b.set_ylim(0, 82)
    ax8b.set_ylabel(f"{len(p961)} 例住院 COPD 实测中位数 / 患病率 (%)", fontsize=9.2)
    ax8b.set_title("B. 本病肺气肿通气负荷 (Q1) vs 左心心血管共病富集 (Q2/Q3)", fontsize=10.4, fontweight="bold", color="#0F294A")
    ax8b.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True)
    ax8b.grid(axis="y", alpha=0.22)

    # Panel C: cohort848 Pooled Baseline 0-Hit Code-Free NT-proBNP Ladder (with explicit per-bar sample size n!) + Adjusted Partial Correlation
    ax8c = fig8.add_subplot(gs8[1, 0])
    bnp = summary["ntprobnp_adjusted"]
    b0_vals = [qs[q]["BNP_med_0hit"] for q in q_ord]
    b0_ns = [qs[q]["n_0hit_bnp"] for q in q_ord]
    ax8c.bar(x8, b0_vals, width=0.48, color=["#38BDF8", "#F59E0B", "#8B5CF6", "#EF4444"])
    for i, (v, nk) in enumerate(zip(b0_vals, b0_ns)):
        ax8c.text(i, v + 22, f"{v:.0f} pg/mL\n(n={nk})", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax8c.set_xticks(x8); ax8c.set_xticklabels([f"Q0 双低\n(n={b0_ns[0]})", f"Q1 右心呼衰\n(n={b0_ns[1]})",
                                               f"Q2 左房房颤\n(n={b0_ns[2]})", f"Q3 双高危\n(n={b0_ns[3]})"], fontsize=8.6)
    ax8c.set_ylim(0, max(b0_vals) * 1.44 + 110)
    ax8c.set_ylabel("cohort848 合并 0-Hit 亚组中位 NT-proBNP (pg/mL)", fontsize=9.0)
    ax8c.set_title("C. cohort848 合并 0-Hit 无编码亚组 NT-proBNP 分布（明确标注各组例数）", fontsize=10.1, fontweight="bold", color="#0F294A")
    ax8c.text(0.03, 0.94,
              f"连续偏相关（校正 Age + Sex + CKD-EPI 2021 eGFR + 基线 AF/HF）：\n"
              f"• cohort848 全集 (n={bnp['n_with_bnp_and_egfr_all']}): 偏 ρ = +{bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f} (P={fmt_p(bnp['partial_p_PAF_all'])})\n"
              f"• 留出 2026-02 0-Hit (n={bnp['n_holdout02_zero_hit']}): 偏 ρ = +{bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f} (P={fmt_p(bnp['partial_p_PAF_hold02_0Hit'])})",
              transform=ax8c.transAxes, fontsize=7.8, fontweight="bold", color="#065F46", va="top",
              bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor="#10B981", lw=1.0))
    ax8c.grid(axis="y", alpha=0.22)

    # Panel D: cohort848 Firth Penalized Longitudinal Forest Plot
    ax8d = fig8.add_subplot(gs8[1, 1])
    f_all = t4[t4["subset"] == "All_cohort848"].copy()
    n_c848_clean = int(f_all["n_total"].iloc[0])
    plot_f = [
        ("cardio_event", "Q2_vs_Q0", "全随访期心血管再住院: Q2 vs Q0", "#7C3AED"),
        ("y_cardio", "Q2_vs_Q0", "1年心血管再住院: Q2 vs Q0", "#8B5CF6"),
        ("y_cardio", "Q1_vs_Q0", "1年心血管再住院: Q1 vs Q0", "#2563EB"),
        ("y_resp", "Q1_vs_Q0", "1年呼吸再住院: Q1 vs Q0", "#2563EB"),
        ("y_cp", "Q1_vs_Q0", "1年复合心肺再住院: Q1 vs Q0", "#0D9488"),
        ("resp_event", "Q1_vs_Q0", "全随访期呼吸再住院: Q1 vs Q0", "#64748B"),
        ("y_resp", "Q3_vs_Q0", "1年呼吸再住院 (Q3 竞争风险信号)", "#DC2626"),
    ]
    yp8 = np.arange(len(plot_f))[::-1]
    for i, (oc, tm, lbl_p, col_p) in enumerate(plot_f):
        rr = f_all[(f_all["outcome"] == oc) & (f_all["term"] == tm)].iloc[0]
        or_v, lo_v, hi_v = float(rr["firth_OR"]), float(rr["CI_lo"]), float(rr["CI_hi"])
        ax8d.errorbar(or_v, yp8[i], xerr=[[or_v - lo_v], [hi_v - or_v]], fmt="o", color=col_p, capsize=3.5, lw=1.9)
        ax8d.text(min(hi_v * 1.08, 9.5), yp8[i], f"{or_v:.2f} [{lo_v:.2f}–{hi_v:.2f}] (P={fmt_p(rr['p_raw'])})", va="center", fontsize=7.8, color="#0F172A")
    ax8d.axvline(1.0, color="#0F172A", ls="--", lw=1.0)
    ax8d.set_xscale("log"); ax8d.set_xlim(0.25, 28.0)
    ax8d.set_yticks(yp8); ax8d.set_yticklabels([x[2] for x in plot_f], fontsize=8.2)
    ax8d.set_xlabel("Firth 惩罚多因素 OR（校正年龄/性别/CCI/既往住院/基线编码）", fontsize=9.0)
    ax8d.set_title(f"D. cohort848 (n = {n_c848_clean}) 全部随访结局 Firth 惩罚回归效应边界", fontsize=10.4, fontweight="bold", color="#0F294A")
    ax8d.grid(axis="x", alpha=0.22)

    p_fig8 = FIG_DIR / "Fig8_Construct_Validity_NTproBNP_and_Firth_Longitudinal.png"
    fig8.savefig(p_fig8, dpi=300, bbox_inches="tight")
    plt.close(fig8)

    # Copy script into standalone 02_code/
    lasso_json["airway_atlas_cases"] = {
        "J47": {"P_Air": float(pr_j47), "RUL_permille": float(Xc.iloc[i_j47]["v2::Lobar_Airway_to_Lobe_Vol_permille_RUL"]),
                "LAA950_pct": float(Xc.iloc[i_j47]["orig_hu::Lung_LAA950_pct"]),
                "WA_G3_6": float(Xc.iloc[i_j47]["v2::AQ_NativeTopology_WA_pct_gen3to6"]),
                "LLL_LoG_var": float(Xc.iloc[i_j47]["norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance"])},
        "BCOS": {"P_Air": float(pr_bcos), "RUL_permille": float(Xc.iloc[i_bcos]["v2::Lobar_Airway_to_Lobe_Vol_permille_RUL"]),
                 "LAA950_pct": float(Xc.iloc[i_bcos]["orig_hu::Lung_LAA950_pct"]),
                 "WA_G3_6": float(Xc.iloc[i_bcos]["v2::AQ_NativeTopology_WA_pct_gen3to6"]),
                 "LLL_LoG_var": float(Xc.iloc[i_bcos]["norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance"])},
        "J44": {"P_Air": float(pr_j44), "RUL_permille": float(Xc.iloc[i_j44]["v2::Lobar_Airway_to_Lobe_Vol_permille_RUL"]),
                "LAA950_pct": float(Xc.iloc[i_j44]["orig_hu::Lung_LAA950_pct"]),
                "WA_G3_6": float(Xc.iloc[i_j44]["v2::AQ_NativeTopology_WA_pct_gen3to6"]),
                "LLL_LoG_var": float(Xc.iloc[i_j44]["norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance"])},
    }
    (DATA_DIR / "lasso_4endpoints_top_signatures.json").write_text(
        json.dumps(lasso_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    shutil.copy2(Path(__file__).resolve(), PKG_DIR / "02_code" / Path(__file__).name)
    print(f"\n[DONE] Saved all 9 300-DPI publication figures -> {FIG_DIR}")
    for fp in sorted(FIG_DIR.glob("Fig*.png")):
        print(f"  - {fp.name} ({fp.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    build_all_topjournal_figures()
