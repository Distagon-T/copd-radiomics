#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
「一扫三轴」代表性患者真实 3D CT + 16 靶区分割雷达图谱 & 15 特征极简临床床旁列线图 (Nomogram) 验证管线
========================================================================================================
完成论文级临床转化与可视化闭环：
  1. 代表性病例真实平扫 CT + 16 靶区三维分割叠加 + 六维病理生理百分位雷达图谱（全自动脱敏展示）：
     • 图谱 1 (`fig_atlas1_four_quadrant_ct_radar.png`)：盲态外部队列 2026-02 四象限典型患者对照
       (Q0 双轴低危代偿 / Q1 右心-呼衰主导 / Q2 左房-房颤主导 / Q3 双心全局失代偿)；
     • 图谱 2 (`fig_atlas2_airway_continuum_ct_radar.png`)：2026-05 慢性结构性气道连续谱典型患者对照
       (Pure J47 支气管扩张 / BCOS 慢阻肺合并支扩重叠 / Pure J44 肺气肿型慢阻肺)，含 1mm LoG 边缘滤波热图。
  2. 每轴 Top 5 极简可解释物理指标（三轴共 15 个零重叠特征，严格 0 Energy）临床床旁列线图 (Bedside Nomogram)：
     • 轴 A 极简 5 指标 (`Nomogram-A5`)：PA/Ao三维容积比 + 右心房容积(mL) + RV/LV容积比 + 微血管占比BV5%(%) + 主气管球形度；
     • 轴 B 极简 5 指标 (`Nomogram-B5`)：左心房容积(mL) + 左心房球形度 + 右心房三维最大跨径(mm) + 三维心胸比CTR + 左室心肌球形度；
     • 轴 C 极简 5 指标 (`Nomogram-C5`)：右上叶气道容积占比(%) + 右下叶气道容积占比(%) + AirQuant第4代管壁比WA%(%) + 左上叶肺气肿LAA-950%(%) + 左下叶LoG(1mm)管周纹理方差（同步对比纯物理5指标 `Lite-C5-Phys`）；
     • 输出标准 0–100 分床旁积分标尺列线图 (`fig_nomogram_three_axis_bedside_scorecard.png`)、跨队列盲态外部校准曲线、
       对比 156 维 Set_Bio 与 2,212 维 100%Norm 集成模型的头对头配对 DeLong 检验，以及跨病种零样本迁移验证。

输出目录：
  E:\\DICOM\\reports\\feature_selection_ordinal_ae\\unified_three_direction_study\\atlas_and_bedside_nomogram\\
"""

from __future__ import annotations

import glob
import json
import os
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
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, gaussian_laplace
import SimpleITK as sitk
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_curve
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_icd_high_auc_phenotyping import (  # noqa: E402
    SEED,
    delong_paired,
    fit_calibrated_phenotyper,
    load_or_build_dataset,
    predict_calibrated_phenotyper,
    safe_auc,
)
from run_unified_three_direction_study import (  # noqa: E402
    bootstrap_auc_ci,
    load_100pct_normalized_full_matrix,
    op_metrics,
)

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

OUT_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\atlas_and_bedside_nomogram")
QUAD_SCORES_CSV = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\pure_copd_961_2d_cardiopulmonary_risk_scores.csv")


# --------------------------------------------------------------------------- #
# 1. 三轴 15 特征极简临床床旁列线图 (Bedside Parsimonious Nomogram) 定义与建模
# --------------------------------------------------------------------------- #
# (raw_col, short_cn, unit_scale, display_ticks, tick_fmt)
# unit_scale converts mm3 -> mL (1e-3) where appropriate so clinical rulers read in mL/mm/%!
NOMOGRAM_A5_SPECS = [
    ("norm::PA_Ao_Volume_Ratio", "全肺动脉/主动脉容积比 (PA/Ao_Vol)", 1.0, [0.25, 0.35, 0.45, 0.55, 0.65, 0.80]),
    ("norm_rad::heart_atrium_right::original_shape_MeshVolume", "右心房三维容积 (RA_Vol, mL)", 1e-3, [35, 60, 90, 120, 160, 210]),
    ("norm::RV_LV_Volume_Ratio", "右心室/左心室容积比 (RV/LV)", 1.0, [0.6, 0.8, 1.0, 1.2, 1.5, 1.8]),
    ("norm::Vessel_BV5_pct", "肺微血管血容量占比 (BV5%, %)", 1.0, [94, 92, 90, 88, 86, 83]),
    ("norm_rad::trachea::original_shape_Sphericity", "主气管三维球形度 (刀鞘气管指数)", 1.0, [0.49, 0.47, 0.45, 0.43, 0.41, 0.39]),
]

NOMOGRAM_B5_SPECS = [
    ("norm_rad::heart_atrium_left::original_shape_MeshVolume", "左心房三维容积 (LA_Vol, mL)", 1e-3, [25, 50, 80, 110, 150, 200]),
    ("norm_rad::heart_atrium_left::original_shape_Sphericity", "左心房三维球形度 (LA_Sphericity)", 1.0, [0.52, 0.57, 0.62, 0.67, 0.72]),
    ("norm_rad::heart_atrium_right::original_shape_Maximum3DDiameter", "右心房三维最大跨径 (RA_Diam, mm)", 1.0, [50, 65, 80, 95, 115]),
    ("norm::CardioThoracic_Ratio", "三维CT心胸横径比 (CTR)", 1.0, [0.40, 0.46, 0.52, 0.58, 0.65]),
    ("norm_rad::heart_myocardium::original_shape_Sphericity", "左室心肌三维球形度 (Myo_Sphericity)", 1.0, [0.30, 0.35, 0.40, 0.45, 0.52]),
]

NOMOGRAM_C5_SPECS = [
    ("norm::Airway_Lobe_RUL_Volume_pct", "右上叶气道容积占比 (RUL_Airway%)", 1.0, [0.0, 0.8, 1.6, 2.5, 3.5, 4.5]),
    ("norm::Airway_Lobe_RLL_Volume_pct", "右下叶气道容积占比 (RLL_Airway%)", 1.0, [0.0, 1.0, 2.5, 4.0, 6.0]),
    ("aq::WA_pct_gen4", "AirQuant第4代亚段气道管壁比 (WA%_G4)", 1.0, [50, 58, 65, 72, 80]),
    ("norm::Lobe_LLU_LAA950_pct", "左上叶肺气肿指数 (LUL_LAA950%, %)", 1.0, [0, 5, 15, 25, 40]),
    ("norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", "左下叶 LoG(1mm) 管周炎性纹理方差", 1.0, [7, 9, 11, 14, 18]),
]

NOMOGRAM_C5_PURE_PHYS_SPECS = [
    ("norm::Airway_Lobe_RUL_Volume_pct", "右上叶气道容积占比 (RUL_Airway%)", 1.0, [0.0, 1.0, 2.0, 3.0, 4.5]),
    ("norm::Airway_Lobe_RLL_Volume_pct", "右下叶气道容积占比 (RLL_Airway%)", 1.0, [0.0, 1.0, 2.5, 4.0, 6.0]),
    ("aq::WA_pct_gen4", "AirQuant第4代亚段气道管壁比 (WA%_G4)", 1.0, [50, 58, 65, 72, 80]),
    ("norm::Lobe_LLU_LAA950_pct", "左上叶肺气肿指数 (LUL_LAA950%, %)", 1.0, [0, 5, 15, 25, 40]),
    ("norm::Lung_Perc15_HU", "全肺第15百分位密度 (Perc15, HU)", 1.0, [-990, -960, -930, -900, -860]),
]


def fit_bedside_5feat_nomogram(X_tr_phys: np.ndarray, y_tr: np.ndarray, seed: int = SEED) -> dict:
    """严格训练折内拟合 5 特征线性 Logistic 列线图 + Platt 概率校准（输出精确物理单位回归系数与 0–100 分积分标尺）。"""
    med = np.nanmedian(X_tr_phys, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X_tr_phys), X_tr_phys, med)
    lo = np.percentile(X_imp, 1.0, axis=0)
    hi = np.percentile(X_imp, 99.0, axis=0)
    Xc = np.clip(X_imp, lo, hi)
    mu = np.mean(Xc, axis=0)
    sd = np.std(Xc, axis=0)
    sd = np.where((~np.isfinite(sd)) | (sd < 1e-8), 1.0, sd)
    Xz = (Xc - mu) / sd

    n_min = min(int((y_tr == 1).sum()), int((y_tr == 0).sum()))
    splits = list(StratifiedKFold(n_splits=min(5, max(2, n_min)), shuffle=True, random_state=seed).split(Xz, y_tr))
    clf = LogisticRegressionCV(
        Cs=[0.02, 0.05, 0.1, 0.3, 1.0, 3.0], cv=splits, penalty="l2", solver="lbfgs",
        scoring="roc_auc", class_weight="balanced", max_iter=1000, random_state=seed,
    ).fit(Xz, y_tr)
    c_best = float(clf.C_[0])

    oof_raw = np.zeros(len(y_tr), dtype=float)
    for itr, iva in splits:
        oof_raw[iva] = LogisticRegression(
            C=c_best, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=seed
        ).fit(Xz[itr], y_tr[itr]).decision_function(Xz[iva])
    platt = LogisticRegression(C=1.0, solver="lbfgs").fit(oof_raw.reshape(-1, 1), y_tr)

    # Exact physical-scale linear coefficients:
    # raw_eta = b0_z + sum(bz_k * (x_k - mu_k)/sd_k)
    # cal_logit = a_p * raw_eta + b_p = beta0_phys + sum(beta_phys_k * x_k)
    bz = np.ravel(clf.coef_)
    b0_z = float(clf.intercept_[0])
    a_p = float(platt.coef_[0, 0])
    b_p = float(platt.intercept_[0])

    beta_phys = a_p * (bz / sd)
    beta0_phys = b_p + a_p * (b0_z - float(np.sum(bz * mu / sd)))

    # 0-100 Point Nomogram scaling over clinical [lo, hi] span
    spans = np.abs(beta_phys * (hi - lo))
    max_span = float(np.max(spans)) if np.max(spans) > 1e-12 else 1.0
    # Reference baseline x_ref_k (0 points end of each variable)
    x_zero_pts = np.where(beta_phys >= 0, lo, hi)
    pts_per_unit = (100.0 / max_span) * beta_phys  # points = pts_per_unit * (x - x_zero_pts) >= 0
    logit_at_zero_total_pts = beta0_phys + float(np.sum(beta_phys * x_zero_pts))
    logit_per_point = max_span / 100.0

    return {
        "med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd,
        "clf": clf, "platt": platt, "c_best": c_best,
        "beta_z": bz,
        "beta_phys": beta_phys,
        "beta0_phys": beta0_phys,
        "x_zero_pts": x_zero_pts,
        "pts_per_unit": pts_per_unit,
        "max_var_pts": 100.0 * spans / max_span,
        "logit_at_zero_total_pts": logit_at_zero_total_pts,
        "logit_per_point": logit_per_point,
    }


def predict_bedside_5feat_nomogram(bundle: dict, X_te_phys: np.ndarray) -> np.ndarray:
    X_imp = np.where(np.isfinite(X_te_phys), X_te_phys, bundle["med"])
    Xc = np.clip(X_imp, bundle["lo"], bundle["hi"])
    Xz = (Xc - bundle["mu"]) / bundle["sd"]
    eta = bundle["clf"].decision_function(Xz).reshape(-1, 1)
    return bundle["platt"].predict_proba(eta)[:, 1]


def extract_scaled_matrix(X_df: pd.DataFrame, specs: list[tuple]) -> np.ndarray:
    cols = []
    for col, _cn, scale, _ticks in specs:
        cols.append(pd.to_numeric(X_df[col], errors="coerce").to_numpy(float) * float(scale))
    return np.column_stack(cols)


def evaluate_bedside_vs_full_models(
    meta: pd.DataFrame,
    X_full_df: pd.DataFrame,
    set_bio_cols: list[str],
    full_norm_cols: list[str],
    tasks_by_id: dict[str, dict],
) -> tuple[pd.DataFrame, dict]:
    """在全部核心终点上严格对比：5特征床旁列线图 vs 156维 Set_Bio vs 2,212维 100%Norm 全模型 + 跨病种零样本验证。"""
    coh = meta["cohort"].to_numpy(str)
    X_bio = X_full_df[set_bio_cols].to_numpy(float)
    X_full = X_full_df[full_norm_cols].to_numpy(float)

    eval_configs = [
        ("AxisA_S1_19", "轴A: 呼衰合并肺心病 (S1_19 J96&I27)", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", NOMOGRAM_A5_SPECS, "L1_LASSO"),
        ("AxisA_S1_20", "轴A: 多器官心肺失代偿 (S1_20 >=2 Hits)", "S1_20_COPD_MultiHit_2plus_CP_vs_Clean", NOMOGRAM_A5_SPECS, "SoftRank_Ensemble"),
        ("AxisB_S1_08", "轴B: 慢阻肺合并心房颤动 (S1_08 I48)", "S1_08_COPD_I48_vs_CleanCardio", NOMOGRAM_B5_SPECS, "SoftRank_Ensemble"),
        ("AxisB_S1_09", "轴B: 房颤合并心衰双重重构 (S1_09 I48&I50)", "S1_09_COPD_I48_and_I50_AF_HF_vs_CleanCardio", NOMOGRAM_B5_SPECS, "SoftRank_Ensemble"),
        ("AxisC_S2_01_Hybrid5", "轴C: 纯J44 vs 纯J47 (5特征含1项LoG1mm)", "S2_01_PureCOPD_vs_PureBronchiectasis_05", NOMOGRAM_C5_SPECS, "SoftRank_Ensemble"),
        ("AxisC_S2_01_PurePhys5", "轴C: 纯J44 vs 纯J47 (纯物理5特征无纹理)", "S2_01_PureCOPD_vs_PureBronchiectasis_05", NOMOGRAM_C5_PURE_PHYS_SPECS, "SoftRank_Ensemble"),
    ]

    rows = []
    fitted_nomograms: dict[str, dict] = {}

    for tag, title_cn, tid, specs, ref_mkey in eval_configs:
        task = tasks_by_id[tid]
        y_all = task["y"]
        X5 = extract_scaled_matrix(X_full_df, specs)

        if task["scope"] == "Scope1_COPD":
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            idx02 = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
            idx01 = np.flatnonzero((coh == "2026-01") & np.isin(y_all, [0, 1]))
            y05, y02, y01 = y_all[idx05], y_all[idx02], y_all[idx01]

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            oof5, oof_bio, oof_full = np.zeros(len(y05)), np.zeros(len(y05)), np.zeros(len(y05))
            for tr, va in skf.split(X5[idx05], y05):
                b5 = fit_bedside_5feat_nomogram(X5[idx05][tr], y05[tr], seed=SEED)
                oof5[va] = predict_bedside_5feat_nomogram(b5, X5[idx05][va])
                bb = fit_calibrated_phenotyper(X_bio[idx05][tr], y05[tr], screen_top80=False, seed=SEED)
                oof_bio[va] = predict_calibrated_phenotyper(bb, X_bio[idx05][va])[ref_mkey]
                bf = fit_calibrated_phenotyper(X_full[idx05][tr], y05[tr], screen_top80=True, seed=SEED)
                oof_full[va] = predict_calibrated_phenotyper(bf, X_full[idx05][va])["SoftRank_Ensemble"]

            fpr, tpr, thr = roc_curve(y05, oof5)
            tau5 = float(thr[int(np.nanargmax(tpr - fpr))])

            fb5 = fit_bedside_5feat_nomogram(X5[idx05], y05, seed=SEED)
            p02_5 = predict_bedside_5feat_nomogram(fb5, X5[idx02])
            p01_5 = predict_bedside_5feat_nomogram(fb5, X5[idx01])

            fbb = fit_calibrated_phenotyper(X_bio[idx05], y05, screen_top80=False, seed=SEED)
            p02_bio = predict_calibrated_phenotyper(fbb, X_bio[idx02])[ref_mkey]
            p01_bio = predict_calibrated_phenotyper(fbb, X_bio[idx01])[ref_mkey]

            fbf = fit_calibrated_phenotyper(X_full[idx05], y05, screen_top80=True, seed=SEED)
            p02_full = predict_calibrated_phenotyper(fbf, X_full[idx02])["SoftRank_Ensemble"]

            m05 = op_metrics(y05, oof5, tau5)
            m02 = op_metrics(y02, p02_5, tau5)
            m01 = op_metrics(y01, p01_5, tau5)
            delta_vs_bio, p_delong_bio = delong_paired(y02, p02_bio, p02_5)
            delta_vs_full, p_delong_full = delong_paired(y02, p02_full, p02_5)

            rows.append({
                "tag": tag,
                "endpoint": title_cn,
                "n_features": 5,
                "features_cn": " + ".join(s[1].split(" (")[0] for s in specs),
                "cv05_auc_nomo5": m05["auc"],
                "cv05_ci95_nomo5": f"[{m05['ci_lo']:.3f},{m05['ci_hi']:.3f}]",
                "cv05_auc_bio156": safe_auc(y05, oof_bio),
                "cv05_auc_full2212": safe_auc(y05, oof_full),
                "ext02_auc_nomo5": m02["auc"],
                "ext02_ci95_nomo5": f"[{m02['ci_lo']:.3f},{m02['ci_hi']:.3f}]",
                "ext02_sens_nomo5": m02["sens"],
                "ext02_spec_nomo5": m02["spec"],
                "ext02_npv_nomo5": m02["npv"],
                "ext02_brier_nomo5": m02["brier"],
                "ext02_auc_bio156": safe_auc(y02, p02_bio),
                "ext02_auc_full2212": safe_auc(y02, p02_full),
                "ext01_auc_nomo5": m01["auc"],
                "ext01_auc_bio156": safe_auc(y01, p01_bio),
                "retention_pct_vs_bio156_ext02": 100.0 * m02["auc"] / safe_auc(y02, p02_bio),
                "delta_nomo5_minus_bio156_ext02": delta_vs_bio,
                "delong_p_nomo5_vs_bio156_ext02": p_delong_bio,
                "delta_nomo5_minus_full2212_ext02": delta_vs_full,
                "delong_p_nomo5_vs_full2212_ext02": p_delong_full,
            })
            fitted_nomograms[tag] = {
                "bundle": fb5, "specs": specs, "tau": tau5,
                "y05": y05, "oof5": oof5, "y02": y02, "p02_5": p02_5, "p02_bio": p02_bio,
            }
        else:
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            idx05_g = np.flatnonzero((coh == "2026-05") & (y_all == -2))
            y05 = y_all[idx05]
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            oof5, oof_bio, oof_full = np.zeros(len(y05)), np.zeros(len(y05)), np.zeros(len(y05))
            for tr, va in skf.split(X5[idx05], y05):
                b5 = fit_bedside_5feat_nomogram(X5[idx05][tr], y05[tr], seed=SEED)
                oof5[va] = predict_bedside_5feat_nomogram(b5, X5[idx05][va])
                bb = fit_calibrated_phenotyper(X_bio[idx05][tr], y05[tr], screen_top80=False, seed=SEED)
                oof_bio[va] = predict_calibrated_phenotyper(bb, X_bio[idx05][va])[ref_mkey]
                bf = fit_calibrated_phenotyper(X_full[idx05][tr], y05[tr], screen_top80=True, seed=SEED)
                oof_full[va] = predict_calibrated_phenotyper(bf, X_full[idx05][va])["SoftRank_Ensemble"]

            fpr, tpr, thr = roc_curve(y05, oof5)
            tau5 = float(thr[int(np.nanargmax(tpr - fpr))])

            order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
            half = len(order) // 2
            tr_t, te_t = idx05[order[:half]], idx05[order[half:]]
            bt5 = fit_bedside_5feat_nomogram(X5[tr_t], y_all[tr_t], seed=SEED)
            pt5 = predict_bedside_5feat_nomogram(bt5, X5[te_t])
            btb = fit_calibrated_phenotyper(X_bio[tr_t], y_all[tr_t], screen_top80=False, seed=SEED)
            pt_bio = predict_calibrated_phenotyper(btb, X_bio[te_t])[ref_mkey]
            btf = fit_calibrated_phenotyper(X_full[tr_t], y_all[tr_t], screen_top80=True, seed=SEED)
            pt_full = predict_calibrated_phenotyper(btf, X_full[te_t])["SoftRank_Ensemble"]

            fb5 = fit_bedside_5feat_nomogram(X5[idx05], y05, seed=SEED)
            pg5 = predict_bedside_5feat_nomogram(fb5, X5[idx05_g]) if len(idx05_g) else np.array([])

            m05 = op_metrics(y05, oof5, tau5)
            mt = op_metrics(y_all[te_t], pt5, tau5)
            delta_vs_bio, p_delong_bio = delong_paired(y_all[te_t], pt_bio, pt5)
            delta_vs_full, p_delong_full = delong_paired(y_all[te_t], pt_full, pt5)

            rows.append({
                "tag": tag,
                "endpoint": title_cn,
                "n_features": 5,
                "features_cn": " + ".join(s[1].split(" (")[0] for s in specs),
                "cv05_auc_nomo5": m05["auc"],
                "cv05_ci95_nomo5": f"[{m05['ci_lo']:.3f},{m05['ci_hi']:.3f}]",
                "cv05_auc_bio156": safe_auc(y05, oof_bio),
                "cv05_auc_full2212": safe_auc(y05, oof_full),
                "ext02_auc_nomo5": mt["auc"],
                "ext02_ci95_nomo5": f"[{mt['ci_lo']:.3f},{mt['ci_hi']:.3f}]",
                "ext02_sens_nomo5": mt["sens"],
                "ext02_spec_nomo5": mt["spec"],
                "ext02_npv_nomo5": mt["npv"],
                "ext02_brier_nomo5": mt["brier"],
                "ext02_auc_bio156": safe_auc(y_all[te_t], pt_bio),
                "ext02_auc_full2212": safe_auc(y_all[te_t], pt_full),
                "ext01_auc_nomo5": float(np.mean(pg5)) if len(pg5) else np.nan,  # BCOS mean center
                "ext01_auc_bio156": np.nan,
                "retention_pct_vs_bio156_ext02": 100.0 * mt["auc"] / safe_auc(y_all[te_t], pt_bio),
                "delta_nomo5_minus_bio156_ext02": delta_vs_bio,
                "delong_p_nomo5_vs_bio156_ext02": p_delong_bio,
                "delta_nomo5_minus_full2212_ext02": delta_vs_full,
                "delong_p_nomo5_vs_full2212_ext02": p_delong_full,
            })
            fitted_nomograms[tag] = {
                "bundle": fb5, "specs": specs, "tau": tau5,
                "y05": y05, "oof5": oof5, "y02": y_all[te_t], "p02_5": pt5, "pg5": pg5,
            }

    # Bonus: Zero-shot cross-disease check of 5-feature Nomogram-A5 (trained on Pure J44 COPD S1_19) -> Pure J47 Bronchiectasis S2_06!
    t_j47_dual = tasks_by_id["S2_06_J47_DualHit_I27_and_J96_vs_CleanJ47"]
    ix_j47 = np.flatnonzero((coh == "2026-05") & np.isin(t_j47_dual["y"], [0, 1]))
    X5_j47 = extract_scaled_matrix(X_full_df.iloc[ix_j47], NOMOGRAM_A5_SPECS)
    p_zs_5 = predict_bedside_5feat_nomogram(fitted_nomograms["AxisA_S1_19"]["bundle"], X5_j47)
    zs_auc, zs_lo, zs_hi = bootstrap_auc_ci(t_j47_dual["y"][ix_j47], p_zs_5)
    fitted_nomograms["zeroshot_A5_to_J47_S2_06"] = {
        "auc": zs_auc, "ci_lo": zs_lo, "ci_hi": zs_hi,
        "brier": float(brier_score_loss(t_j47_dual["y"][ix_j47], p_zs_5)),
        "n_pos": int((t_j47_dual["y"][ix_j47] == 1).sum()),
        "n": int(len(ix_j47)),
    }

    return pd.DataFrame(rows), fitted_nomograms


def plot_fig_nomogram_scorecard(nomo_df: pd.DataFrame, fitted: dict, out_path: Path):
    """绘制三轴极简 15 特征临床床旁列线图 (0-100 积分标尺) + 盲态外部 ROC/消融保留率 + 校准曲线总图。"""
    fig = plt.figure(figsize=(21.5, 13.8), dpi=240)
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.28, width_ratios=[1.18, 1.18])

    def _draw_nomogram_panel(ax, nomo_info: dict, panel_title: str, accent_col: str, prob_ticks: list[float]):
        b = nomo_info["bundle"]
        specs = nomo_info["specs"]
        k = len(specs)
        # Rows from top to bottom:
        # y = k + 2 : Points ruler (0..100)
        # y = k + 1 .. 2 : 5 physical predictors
        # y = 1 : Total Points ruler
        # y = 0 : Predicted Risk Probability P
        ax.set_xlim(-46, 108)
        ax.set_ylim(-0.7, k + 2.7)
        ax.axis("off")
        ax.set_title(panel_title, fontsize=11.0, fontweight="bold", loc="left", pad=8, color="#0f172a")

        # Top 0-100 single-variable Points ruler
        y_top = k + 2.0
        ax.plot([0, 100], [y_top, y_top], color="#0f172a", lw=1.6)
        ax.text(-2.5, y_top, "单项积分 (Points)", ha="right", va="center", fontsize=9.2, fontweight="bold", color="#0f172a")
        for pt in range(0, 101, 10):
            ax.plot([pt, pt], [y_top - 0.10, y_top + 0.10], color="#0f172a", lw=1.1)
            if pt % 20 == 0:
                ax.text(pt, y_top + 0.18, f"{pt}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

        # Predictor rulers
        for idx, (_col, cn_name, _sc, ticks) in enumerate(specs):
            yp = k + 1.0 - idx
            max_pt = float(b["max_var_pts"][idx])
            x0 = float(b["x_zero_pts"][idx])
            ppu = float(b["pts_per_unit"][idx])
            lo_v, hi_v = float(b["lo"][idx]), float(b["hi"][idx])

            # Subtle horizontal guide
            ax.plot([0, 100], [yp, yp], color="#e2e8f0", lw=0.8, ls=":")
            ax.plot([0, max_pt], [yp, yp], color=accent_col, lw=2.2)
            ax.text(-2.5, yp, cn_name, ha="right", va="center", fontsize=8.8, fontweight="bold", color="#1e293b")

            # Filter ticks inside [lo_v*0.92, hi_v*1.08] or auto-generate 5 clean ticks
            valid_ticks = [t for t in ticks if min(lo_v, hi_v) - 0.15 * abs(hi_v - lo_v) <= t <= max(lo_v, hi_v) + 0.15 * abs(hi_v - lo_v)]
            if len(valid_ticks) < 3:
                valid_ticks = list(np.linspace(lo_v, hi_v, 5))
            last_x_drawn = -999.0
            pts_ticks = sorted([(float(np.clip(ppu * (tv - x0), 0.0, max_pt)), tv) for tv in valid_ticks], key=lambda z: z[0])
            for pt_x, tv in pts_ticks:
                ax.plot([pt_x, pt_x], [yp - 0.10, yp + 0.10], color=accent_col, lw=1.2)
                if abs(pt_x - last_x_drawn) >= 6.8:
                    lbl = f"{tv:.2f}" if abs(hi_v - lo_v) < 2.5 else (f"{tv:.1f}" if abs(hi_v - lo_v) < 15 else f"{tv:.0f}")
                    ax.text(pt_x, yp - 0.16, lbl, ha="center", va="top", fontsize=7.9, color="#334155")
                    last_x_drawn = pt_x
                # Vertical projection tick to Points
                ax.plot([pt_x, pt_x], [yp + 0.10, yp + 0.22], color="#94a3b8", lw=0.6, alpha=0.6)

        # Total Points ruler
        tot_max = float(np.sum(b["max_var_pts"]))
        tot_ceil = max(120.0, np.ceil(tot_max / 20.0) * 20.0)
        y_tot = 1.0
        ax.plot([0, 100], [y_tot, y_tot], color="#0f172a", lw=1.6)
        ax.text(-2.5, y_tot, "总积分 (Total Points)", ha="right", va="center", fontsize=9.2, fontweight="bold", color="#0f172a")
        for tpt in np.linspace(0, tot_ceil, 7):
            xp = 100.0 * tpt / tot_ceil
            ax.plot([xp, xp], [y_tot - 0.10, y_tot + 0.10], color="#0f172a", lw=1.1)
            ax.text(xp, y_tot - 0.16, f"{tpt:.0f}", ha="center", va="top", fontsize=8.2, fontweight="bold")

        # Predicted Probability ruler mapped onto the same Total Points scale
        y_pr = 0.0
        l0 = float(b["logit_at_zero_total_pts"])
        lpp = float(b["logit_per_point"])
        ax.text(-2.5, y_pr, "预测校准概率 (Risk P)", ha="right", va="center", fontsize=9.2, fontweight="bold", color=accent_col)
        valid_px = []
        for pv in prob_ticks:
            logit_p = np.log(pv / (1.0 - pv))
            tpt_req = (logit_p - l0) / max(1e-8, lpp)
            xp = 100.0 * tpt_req / tot_ceil
            if 0.0 <= xp <= 102.0:
                valid_px.append((xp, pv))
        if len(valid_px) >= 2:
            ax.plot([valid_px[0][0], valid_px[-1][0]], [y_pr, y_pr], color=accent_col, lw=2.5)
            prev_x = -999.0
            for xp, pv in valid_px:
                ax.plot([xp, xp], [y_pr - 0.11, y_pr + 0.11], color=accent_col, lw=1.3)
                if abs(xp - prev_x) >= 6.5:
                    ax.text(xp, y_pr - 0.17, f"{pv*100:.0f}%", ha="center", va="top", fontsize=8.1, fontweight="bold", color=accent_col)
                    prev_x = xp

    auc_a = float(nomo_df.set_index("tag").loc["AxisA_S1_19", "ext02_auc_nomo5"])
    auc_b = float(nomo_df.set_index("tag").loc["AxisB_S1_08", "ext02_auc_nomo5"])
    auc_c = float(nomo_df.set_index("tag").loc["AxisC_S2_01_Hybrid5", "ext02_auc_nomo5"])

    _draw_nomogram_panel(
        fig.add_subplot(gs[0, 0]),
        fitted["AxisA_S1_19"],
        f"A. 轴A 床旁极简 5 特征列线图：慢阻肺呼衰合并肺心病预警 (Nomogram-A5, 盲态02 AUC={auc_a:.3f})",
        "#dc2626",
        [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85],
    )
    _draw_nomogram_panel(
        fig.add_subplot(gs[0, 1]),
        fitted["AxisB_S1_08"],
        f"B. 轴B 床旁极简 5 特征列线图：慢阻肺合并房颤解剖基质筛查 (Nomogram-B5, 盲态02 AUC={auc_b:.3f})",
        "#7c3aed",
        [0.01, 0.03, 0.08, 0.15, 0.30, 0.50, 0.70, 0.85],
    )
    _draw_nomogram_panel(
        fig.add_subplot(gs[1, 0]),
        fitted["AxisC_S2_01_Hybrid5"],
        f"C. 轴C 床旁极简 5 特征列线图：慢性气道连续谱 J47支扩→J44慢阻肺鉴别 (Nomogram-C5, 外推AUC={auc_c:.3f})",
        "#0d9488",
        [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95],
    )

    # Panel D: Head-to-head AUC retention bar chart + External 2026-02 Calibration inset
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.32, width_ratios=[1.26, 0.94])
    axd1 = fig.add_subplot(gs_d[0, 0])
    focus_tags = ["AxisA_S1_19", "AxisA_S1_20", "AxisB_S1_08", "AxisB_S1_09", "AxisC_S2_01_Hybrid5"]
    sub_n = nomo_df.set_index("tag").loc[focus_tags].reset_index()
    short_names = [
        "轴A 呼衰肺心\n(S1_19)",
        "轴A 多器官\n(S1_20)",
        "轴B 合并房颤\n(S1_08)",
        "轴B 房颤心衰\n(S1_09)",
        "轴C 气道谱系\n(S2_01)",
    ]
    x = np.arange(len(sub_n))
    w = 0.27
    b1 = axd1.bar(x - w, sub_n["ext02_auc_nomo5"], width=w, color="#10b981", edgecolor="#065f46", lw=0.6, label="5特征床旁列线图")
    b2 = axd1.bar(x, sub_n["ext02_auc_bio156"], width=w, color="#3b82f6", edgecolor="#1e3a8a", lw=0.6, label="156维 Set_Bio全集")
    b3 = axd1.bar(x + w, sub_n["ext02_auc_full2212"], width=w, color="#f97316", edgecolor="#9a3412", lw=0.6, label="2,212维 100%Norm")
    for idx_b, bars in enumerate((b1, b2, b3)):
        y_off = 0.006 if idx_b != 1 else 0.015
        for rect in bars:
            h = rect.get_height()
            axd1.text(rect.get_x() + rect.get_width() / 2.0, h + y_off, f"{h:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    axd1.set_xticks(x)
    axd1.set_xticklabels(short_names, fontsize=7.9, fontweight="bold")
    axd1.set_ylim(0.72, 1.03)
    axd1.set_ylabel("盲态外部队列 2026-02 / 时间外推集 AUC", fontsize=9.0, fontweight="bold")
    axd1.set_title("D1. 5特征列线图 vs 全维模型外部盲态对比", fontsize=10.2, fontweight="bold", loc="left")
    axd1.legend(loc="lower right", fontsize=7.8, frameon=True)
    axd1.grid(axis="y", ls="--", alpha=0.28)
    axd1.spines["top"].set_visible(False)
    axd1.spines["right"].set_visible(False)

    axd2 = fig.add_subplot(gs_d[0, 1])
    axd2.plot([0, 1], [0, 1], "k--", lw=1.0, label="理想校准线")
    for ktag, col, lab in [
        ("AxisA_S1_19", "#dc2626", f"Nomogram-A5 (Brier={nomo_df.set_index('tag').loc['AxisA_S1_19','ext02_brier_nomo5']:.3f})"),
        ("AxisB_S1_08", "#7c3aed", f"Nomogram-B5 (Brier={nomo_df.set_index('tag').loc['AxisB_S1_08','ext02_brier_nomo5']:.3f})"),
        ("AxisC_S2_01_Hybrid5", "#0d9488", f"Nomogram-C5 (Brier={nomo_df.set_index('tag').loc['AxisC_S2_01_Hybrid5','ext02_brier_nomo5']:.3f})"),
    ]:
        yt, yp = fitted[ktag]["y02"], fitted[ktag]["p02_5"]
        prob_true, prob_pred = calibration_curve(yt, yp, n_bins=5, strategy="quantile")
        axd2.plot(prob_pred, prob_true, "o-", color=col, lw=2.0, markersize=5.5, label=lab)
    zs = fitted["zeroshot_A5_to_J47_S2_06"]
    axd2.text(
        0.04, 0.88,
        f"跨病种零样本验证:\nNomogram-A5 (仅COPD训练)\n→ 预测支扩肺心+呼衰:\nAUC = {zs['auc']:.3f} [{zs['ci_lo']:.3f},{zs['ci_hi']:.3f}]",
        transform=axd2.transAxes, fontsize=7.9, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#dc2626", lw=0.8),
    )
    axd2.set_xlim(0, 1.0)
    axd2.set_ylim(0, 1.02)
    axd2.set_xlabel("列线图预测概率", fontsize=9.0, fontweight="bold")
    axd2.set_ylabel("盲态外部实际发生率", fontsize=9.0, fontweight="bold")
    axd2.set_title("D2. 盲态外部校准曲线与跨病种迁移", fontsize=10.2, fontweight="bold", loc="left")
    axd2.legend(loc="lower right", fontsize=7.5, frameon=True)
    axd2.grid(ls="--", alpha=0.28)
    axd2.spines["top"].set_visible(False)
    axd2.spines["right"].set_visible(False)

    fig.suptitle("「一扫三轴」15 特征极简临床床旁列线图 (每轴 5 项零重叠物理/归一化指标) 及盲态外部性能保留验证", fontsize=14.2, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2. 真实 3D CT + 16 靶区分割叠加 + 六维特征百分位雷达对照图谱
# --------------------------------------------------------------------------- #
def _load_patient_ct_and_masks(cohort: str, patient_folder: str) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    ndir = Path(rf"E:\DICOM\{cohort}-nifti") / patient_folder
    sdir = Path(rf"E:\DICOM\{cohort}-seg-normalized") / f"{patient_folder}_masks"
    if not sdir.is_dir():
        return None
    cts = sorted(glob.glob(str(ndir / "*_normalized.nii.gz")))
    if not cts and cohort == "2026-05":
        cts = sorted(glob.glob(str(Path(r"E:\DICOM\2026-05-nifti-normailized") / patient_folder / "*.nii.gz")))
    if not cts:
        return None
    needed = [
        "heart_atrium_left", "heart_atrium_right", "heart_ventricle_right", "heart_ventricle_left",
        "heart_myocardium", "pulmonary_artery", "aorta", "trachea", "lung_trachea_bronchia",
        "lung_vessels", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
        "lung_upper_lobe_left", "lung_lower_lobe_left",
    ]
    for m in needed:
        if not (sdir / f"{m}.nii.gz").exists():
            return None

    ct_arr = sitk.GetArrayFromImage(sitk.ReadImage(cts[0])).astype(np.float32)
    masks = {}
    for m in needed:
        ma = sitk.GetArrayFromImage(sitk.ReadImage(str(sdir / f"{m}.nii.gz"))) > 0
        if ma.shape != ct_arr.shape:
            return None
        masks[m] = ma
    return ct_arr, masks


def _window_rgb(slice_2d: np.ndarray, wl: float, ww: float) -> np.ndarray:
    lo, hi = wl - ww / 2.0, wl + ww / 2.0
    g = np.clip((slice_2d - lo) / max(1.0, hi - lo), 0.0, 1.0)
    return np.stack([g, g, g], axis=-1)


def _overlay_mask(rgb: np.ndarray, mask_2d: np.ndarray, hex_color: str, alpha_fill: float = 0.36, contour: bool = True):
    if not np.any(mask_2d):
        return rgb
    h = hex_color.lstrip("#")
    col = np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0
    out = rgb.copy()
    out[mask_2d] = (1.0 - alpha_fill) * out[mask_2d] + alpha_fill * col
    if contour:
        edge = mask_2d & (~binary_erosion(mask_2d, iterations=2))
        out[edge] = 0.12 * out[edge] + 0.88 * col
    return out


def _crop_bbox_2d(mask_ref: np.ndarray, pad: int = 24, square: bool = True) -> tuple[slice, slice]:
    yy, xx = np.nonzero(mask_ref)
    if len(yy) < 10:
        return slice(0, mask_ref.shape[0]), slice(0, mask_ref.shape[1])
    y0, y1 = max(0, int(yy.min()) - pad), min(mask_ref.shape[0], int(yy.max()) + pad)
    x0, x1 = max(0, int(xx.min()) - pad), min(mask_ref.shape[1], int(xx.max()) + pad)
    if square:
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        half = max(y1 - y0, x1 - x0) // 2
        y0, y1 = max(0, cy - half), min(mask_ref.shape[0], cy + half)
        x0, x1 = max(0, cx - half), min(mask_ref.shape[1], cx + half)
    return slice(y0, y1), slice(x0, x1)


def _draw_radar(ax, values_pct: list[float], ref_pct: list[float], labels: list[str], color_hex: str, title_txt: str):
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    vals = list(values_pct) + [values_pct[0]]
    refs = list(ref_pct) + [ref_pct[0]]
    angs = angles + [angles[0]]

    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)
    ax.plot(angs, refs, color="#64748b", lw=1.1, ls="--", label="代偿基准中位(50%)")
    ax.fill(angs, refs, color="#94a3b8", alpha=0.10)
    ax.plot(angs, vals, color=color_hex, lw=2.2, marker="o", markersize=4.5)
    ax.fill(angs, vals, color=color_hex, alpha=0.26)

    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 95])
    ax.set_yticklabels(["25", "50", "75", "95%"], fontsize=6.8, color="#64748b")
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=7.9, fontweight="bold", color="#0f172a")
    ax.tick_params(pad=5)
    ax.set_title(title_txt, fontsize=8.6, fontweight="bold", pad=10, color=color_hex)


def select_and_plot_atlas1_quadrants(
    meta: pd.DataFrame,
    X_full_df: pd.DataFrame,
    quad_df: pd.DataFrame,
    out_path: Path,
) -> list[dict]:
    """从盲态外部队列 2026-02 中自动遴选 Q0 / Q1 / Q2 / Q3 四个象限代表病例，绘制四心腔、肺动脉/气管、冠状肺窗与六维雷达图谱。"""
    merged = quad_df.merge(
        X_full_df[[
            "norm::PA_Ao_Volume_Ratio", "norm::Vessel_BV5_pct", "norm::RV_LV_Volume_Ratio",
            "norm_rad::heart_atrium_right::original_shape_MeshVolume",
            "norm_rad::heart_atrium_left::original_shape_MeshVolume",
            "norm_rad::trachea::original_shape_Sphericity",
            "norm::Lung_LAA950_pct",
        ]].assign(patient_folder=meta["patient_folder"].values),
        on="patient_folder",
        how="left",
    )
    ext02 = merged[merged["cohort"] == "2026-02"].copy().reset_index(drop=True)

    # Empirical percentile calculators across all 961 pure COPD patients
    radar_specs = [
        ("norm::PA_Ao_Volume_Ratio", False, "PA/Ao\n容积比"),
        ("norm::Vessel_BV5_pct", True, "微血管修剪\n(低BV5%)"),
        ("norm::RV_LV_Volume_Ratio", False, "右室负荷\n(RV/LV)"),
        ("norm_rad::heart_atrium_left::original_shape_MeshVolume", False, "左心房扩张\n(LA Vol)"),
        ("norm_rad::trachea::original_shape_Sphericity", True, "刀鞘气管\n(低球形度)"),
        ("norm::Lung_LAA950_pct", False, "肺气肿\n(LAA950%)"),
    ]
    ref_arrays = {}
    for col, inv, _lb in radar_specs:
        v = merged[col].dropna().to_numpy(float)
        ref_arrays[col] = (-v if inv else v)

    def _pct_vec(row_s: pd.Series) -> list[float]:
        out = []
        for col, inv, _lb in radar_specs:
            val = float(row_s[col])
            qval = -val if inv else val
            arr = ref_arrays[col]
            out.append(float(100.0 * np.mean(arr <= qval)))
        return out

    # Candidate sorting criteria per quadrant in blind external 2026-02
    q_criteria = [
        (
            "Case-Q0", "Q0 双轴低危代偿型", "#2563eb",
            ext02[(ext02["Quadrant"] == "Q0_LowRisk_Compensated") & (ext02["organ_hit_count"] == 0)]
            .sort_values("P_Joint_Cardiopulm", ascending=True),
        ),
        (
            "Case-Q1", "Q1 右心-呼衰主导型", "#dc2626",
            ext02[(ext02["Quadrant"] == "Q1_RightHeart_RespFail_Dom") & (ext02["has_J96"] == 1) & (ext02["has_I27"] == 1) & (ext02["has_I48"] == 0)]
            .sort_values("P_AxisA_RightHeart_RespFail", ascending=False),
        ),
        (
            "Case-Q2", "Q2 左房-房颤主导型", "#7c3aed",
            ext02[(ext02["Quadrant"] == "Q2_LeftAtrial_AF_Dom") & (ext02["has_I48"] == 1) & (ext02["has_J96"] == 0)]
            .sort_values("P_AxisB_LeftAtrial_AF", ascending=False),
        ),
        (
            "Case-Q3", "Q3 双心全局失代偿型", "#b91c1c",
            ext02[(ext02["Quadrant"] == "Q3_Global_BiHeart_Decomp") & (ext02["organ_hit_count"] >= 3)]
            .sort_values("P_Joint_Cardiopulm", ascending=False),
        ),
    ]

    picked = []
    for case_id, q_title, q_col, cand_df in q_criteria:
        loaded = None
        chosen_row = None
        for _, r in cand_df.head(15).iterrows():
            res = _load_patient_ct_and_masks(str(r["cohort"]), str(r["patient_folder"]))
            if res is not None:
                loaded = res
                chosen_row = r
                break
        if loaded is None:
            raise RuntimeError(f"Could not find NIfTI CT+16 masks for {case_id}")
        picked.append((case_id, q_title, q_col, chosen_row, loaded[0], loaded[1]))

    fig = plt.figure(figsize=(20.5, 18.8), dpi=240)
    gs = GridSpec(4, 4, figure=fig, hspace=0.44, wspace=0.20, width_ratios=[1.0, 1.0, 1.0, 1.05])

    case_records = []
    radar_labels = [s[2] for s in radar_specs]

    for row_i, (case_id, q_title, q_col, r, ct, masks) in enumerate(picked):
        lung_all = (
            masks["lung_upper_lobe_right"] | masks["lung_middle_lobe_right"] | masks["lung_lower_lobe_right"]
            | masks["lung_upper_lobe_left"] | masks["lung_lower_lobe_left"]
        )
        heart_all = (
            masks["heart_atrium_left"] | masks["heart_atrium_right"]
            | masks["heart_ventricle_right"] | masks["heart_ventricle_left"] | masks["heart_myocardium"]
        )

        # 1) Col 0: Four-Chamber Axial Mediastinal Slice (max LA+RA+RV area)
        ch_counts = (masks["heart_atrium_left"].sum(axis=(1, 2))
                     + masks["heart_atrium_right"].sum(axis=(1, 2))
                     + 0.7 * masks["heart_ventricle_right"].sum(axis=(1, 2)))
        z_ch = int(np.argmax(ch_counts))
        thorax_2d = lung_all[z_ch] | heart_all[z_ch] | masks["aorta"][z_ch]
        sy, sx = _crop_bbox_2d(thorax_2d if thorax_2d.sum() > 200 else (ct[z_ch] > -500), pad=22, square=True)
        rgb1 = _window_rgb(ct[z_ch], wl=40, ww=400)
        rgb1 = _overlay_mask(rgb1, masks["heart_ventricle_left"][z_ch] | masks["heart_myocardium"][z_ch], "#3b82f6", 0.34)
        rgb1 = _overlay_mask(rgb1, masks["heart_ventricle_right"][z_ch], "#ef4444", 0.38)
        rgb1 = _overlay_mask(rgb1, masks["heart_atrium_right"][z_ch], "#f59e0b", 0.40)
        rgb1 = _overlay_mask(rgb1, masks["heart_atrium_left"][z_ch], "#a855f7", 0.44)
        rgb1 = _overlay_mask(rgb1, masks["aorta"][z_ch], "#eab308", 0.32)

        ax0 = fig.add_subplot(gs[row_i, 0])
        ax0.imshow(rgb1[sy, sx], origin="upper")
        ax0.axis("off")
        sex_cn = "男" if float(r["Sex_Male"]) == 1.0 else "女"
        age_s = f"{int(r['Age'])}岁" if pd.notna(r["Age"]) else ""
        icds = [c for c, f in [("J96呼衰", r["has_J96"]), ("I27肺心", r["has_I27"]), ("I50心衰", r["has_I50"]), ("I48房颤", r["has_I48"])] if int(f) == 1]
        icd_str = "+".join(icds) if icds else "无心肺器官衰竭(纯代偿J44)"
        la_ml = float(r["norm_rad::heart_atrium_left::original_shape_MeshVolume"]) / 1000.0
        ra_ml = float(r["norm_rad::heart_atrium_right::original_shape_MeshVolume"]) / 1000.0
        rv_lv = float(r["norm::RV_LV_Volume_Ratio"])
        ax0.set_title(f"{case_id} · {q_title}\n({sex_cn} {age_s} | {icd_str})", fontsize=9.2, fontweight="bold", color=q_col, loc="left")
        ax0.text(0.03, 0.04, f"LA={la_ml:.0f}mL | RA={ra_ml:.0f}mL | RV/LV={rv_lv:.2f}",
                 transform=ax0.transAxes, fontsize=7.8, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172acc", edgecolor="none"))
        ax0.text(0.03, 0.92, "R", transform=ax0.transAxes, fontsize=8.5, color="#fde047", fontweight="bold")
        ax0.text(0.93, 0.92, "L", transform=ax0.transAxes, fontsize=8.5, color="#fde047", fontweight="bold")

        # 2) Col 1: Main Pulmonary Artery Bifurcation + Aorta + Trachea Axial Slice
        pa_counts = masks["pulmonary_artery"].sum(axis=(1, 2))
        z_pa = int(np.argmax(pa_counts))
        th_pa = lung_all[z_pa] | masks["pulmonary_artery"][z_pa] | masks["aorta"][z_pa]
        sy2, sx2 = _crop_bbox_2d(th_pa if th_pa.sum() > 200 else thorax_2d, pad=20, square=True)
        rgb2 = _window_rgb(ct[z_pa], wl=45, ww=420)
        rgb2 = _overlay_mask(rgb2, masks["pulmonary_artery"][z_pa], "#dc2626", 0.44)
        rgb2 = _overlay_mask(rgb2, masks["aorta"][z_pa], "#eab308", 0.40)
        rgb2 = _overlay_mask(rgb2, masks["trachea"][z_pa] | masks["lung_trachea_bronchia"][z_pa], "#14b8a6", 0.45)

        ax1 = fig.add_subplot(gs[row_i, 1])
        ax1.imshow(rgb2[sy2, sx2], origin="upper")
        ax1.axis("off")
        pa_ao = float(r["norm::PA_Ao_Volume_Ratio"])
        tr_sph = float(r["norm_rad::trachea::original_shape_Sphericity"])
        ax1.set_title("主肺动脉分叉 + 主动脉 + 主气管截面", fontsize=9.0, fontweight="bold", color="#1e293b")
        ax1.text(0.03, 0.04, f"PA/Ao容积比={pa_ao:.2f} | 气管球形度={tr_sph:.3f}",
                 transform=ax1.transAxes, fontsize=7.8, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172acc", edgecolor="none"))

        # 3) Col 2: Coronal Lung Window + Airway Tree MIP + Microvascular Bed + LAA<-950 Emphysema
        # Remember higher Z = Superior -> flip Z ([::-1]) so Head/Trachea is at TOP!
        tr_yy = np.nonzero(masks["trachea"] | masks["lung_trachea_bronchia"])[1]
        y_cor = int(np.median(tr_yy)) if len(tr_yy) else ct.shape[1] // 2
        slab_lo, slab_hi = max(0, y_cor - 14), min(ct.shape[1], y_cor + 15)
        cor_ct = ct[:, y_cor, :][::-1, :]
        cor_lung = lung_all[:, y_cor, :][::-1, :]
        cor_air_mip = np.any((masks["trachea"] | masks["lung_trachea_bronchia"])[:, slab_lo:slab_hi, :], axis=1)[::-1, :]
        cor_ves_mip = np.any(masks["lung_vessels"][:, max(0, y_cor - 6):min(ct.shape[1], y_cor + 7), :], axis=1)[::-1, :]
        cor_emph = cor_lung & (cor_ct < -950.0)

        lung_proj = np.any(lung_all, axis=1)[::-1, :]
        sz3, sx3 = _crop_bbox_2d(lung_proj, pad=14, square=False)
        rgb3 = _window_rgb(cor_ct, wl=-600, ww=1500)
        rgb3 = _overlay_mask(rgb3, cor_emph, "#fde047", 0.30, contour=False)
        rgb3 = _overlay_mask(rgb3, cor_ves_mip, "#f43f5e", 0.34, contour=False)
        rgb3 = _overlay_mask(rgb3, cor_air_mip, "#06b6d4", 0.55, contour=True)

        ax2 = fig.add_subplot(gs[row_i, 2])
        ax2.imshow(rgb3[sz3, sx3], origin="upper", aspect="equal")
        ax2.axis("off")
        bv5 = float(r["norm::Vessel_BV5_pct"])
        laa = float(r["norm::Lung_LAA950_pct"])
        ax2.set_title("冠状位双肺窗 + 气道树/血管MIP/肺气肿", fontsize=9.0, fontweight="bold", color="#1e293b")
        ax2.text(0.03, 0.04, f"微血管BV5%={bv5:.1f}% | LAA-950={laa:.1f}%",
                 transform=ax2.transAxes, fontsize=7.8, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172acc", edgecolor="none"))

        # 4) Col 3: 6-Domain Percentile Radar Chart
        ax3 = fig.add_subplot(gs[row_i, 3], polar=True)
        p_vals = _pct_vec(r)
        _draw_radar(
            ax3, p_vals, [50.0] * 6, radar_labels, q_col,
            f"双轴校准风险: P_A={float(r['P_AxisA_RightHeart_RespFail']):.2f}, P_B={float(r['P_AxisB_LeftAtrial_AF']):.2f}"
        )

        case_records.append({
            "atlas": "Atlas1_4Quadrants_BlindExt2026_02",
            "case_label": case_id,
            "quadrant_cn": q_title,
            "cohort": str(r["cohort"]),
            "patient_folder": str(r["patient_folder"]),
            "sex": sex_cn,
            "age": float(r["Age"]) if pd.notna(r["Age"]) else np.nan,
            "icd_summary": icd_str,
            "P_AxisA": float(r["P_AxisA_RightHeart_RespFail"]),
            "P_AxisB": float(r["P_AxisB_LeftAtrial_AF"]),
            "LA_Vol_mL": la_ml,
            "RA_Vol_mL": ra_ml,
            "RV_LV_Ratio": rv_lv,
            "PA_Ao_Vol_Ratio": pa_ao,
            "Vessel_BV5_pct": bv5,
            "Trachea_Sphericity": tr_sph,
            "Lung_LAA950_pct": laa,
        })

    legend_handles = [
        Patch(facecolor="#a855f7", edgecolor="none", label="左心房 (LA)"),
        Patch(facecolor="#f59e0b", edgecolor="none", label="右心房 (RA)"),
        Patch(facecolor="#ef4444", edgecolor="none", label="右心室 (RV)"),
        Patch(facecolor="#3b82f6", edgecolor="none", label="左心室+心肌 (LV)"),
        Patch(facecolor="#dc2626", edgecolor="none", label="主肺动脉 (PA)"),
        Patch(facecolor="#eab308", edgecolor="none", label="胸主动脉 (Ao)"),
        Patch(facecolor="#06b6d4", edgecolor="none", label="三维气管-支气管树"),
        Patch(facecolor="#f43f5e", edgecolor="none", label="肺内血管床"),
        Patch(facecolor="#fde047", edgecolor="none", label="肺气肿低衰减区 (<-950HU)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=9, fontsize=8.6, frameon=True)
    fig.suptitle("盲态外部验证队列 (2026-02) 慢阻肺心肺四象限代表病例：真实平扫 CT 16靶区三维分割叠加与六维表型雷达图谱", fontsize=14.0, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return case_records


def select_and_plot_atlas2_airway_continuum(
    meta: pd.DataFrame,
    X_full_df: pd.DataFrame,
    tasks_by_id: dict[str, dict],
    fitted_c5: dict,
    out_path: Path,
) -> list[dict]:
    """绘制 2026-05 慢性结构性气道疾病连续谱 (Pure J47 支扩 -> BCOS 重叠 -> Pure J44 慢阻肺) 代表病例 CT 分割 + 1mm LoG 滤波 + 雷达图谱。"""
    coh = meta["cohort"].to_numpy(str)
    t_s201 = tasks_by_id["S2_01_PureCOPD_vs_PureBronchiectasis_05"]
    y = t_s201["y"]
    ix_05_all = np.flatnonzero((coh == "2026-05") & np.isin(y, [0, 1, -2]))

    X5_all = extract_scaled_matrix(X_full_df.iloc[ix_05_all], NOMOGRAM_C5_SPECS)
    p_j44_nomo = predict_bedside_5feat_nomogram(fitted_c5["bundle"], X5_all)

    sub = meta.iloc[ix_05_all][["cohort", "patient_folder", "Age", "Sex_Male"]].copy().reset_index(drop=True)
    sub["y_s201"] = y[ix_05_all]
    sub["P_J44_Continuum"] = p_j44_nomo

    c_cols = [
        "norm::Airway_Lobe_RLL_Volume_pct",
        "norm::Airway_Lobe_RUL_Volume_pct",
        "norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance",
        "aq::wall_hu_mean_gen3",
        "aq::WA_pct_gen4",
        "norm::Lobe_LLU_LAA950_pct",
        "norm::Lung_Total_Volume_mm3",
    ]
    for c in c_cols:
        sub[c] = X_full_df.iloc[ix_05_all][c].to_numpy(float)

    radar_specs_c = [
        ("norm::Airway_Lobe_RLL_Volume_pct", False, "右下叶扩张\n气道容积%"),
        ("norm::Airway_Lobe_RUL_Volume_pct", False, "右上叶扩张\n气道容积%"),
        ("norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance", False, "下叶LoG(1mm)\n管周纹理异质性"),
        ("aq::wall_hu_mean_gen3", False, "段支气管壁\n致密化(Wall HU)"),
        ("norm::Lobe_LLU_LAA950_pct", False, "上叶肺气肿\n(LUL LAA950%)"),
        ("norm::Lung_Total_Volume_mm3", False, "全肺过度充气\n总容积(TLC)"),
    ]
    ref_c = {c: sub[c].dropna().to_numpy(float) for c, _, _ in radar_specs_c}

    def _pct_c(r: pd.Series) -> list[float]:
        return [float(100.0 * np.mean(ref_c[c] <= float(r[c]))) if np.isfinite(r[c]) else 50.0 for c, _, _ in radar_specs_c]

    # Pick typical Pure J47 (low P_J44, high lower-lobe airway% & LoG1mm), typical BCOS (P_J44 ~ 0.48, both bronchiectasis & emphysema), typical Pure J44 (high P_J44, high emphysema)
    j47_cands = sub[(sub["y_s201"] == 0) & (sub["norm::Airway_Lobe_RLL_Volume_pct"] > 3.5) & sub["aq::WA_pct_gen4"].notna()].sort_values("P_J44_Continuum", ascending=True)
    bcos_cands = sub[(sub["y_s201"] == -2) & (sub["norm::Lobe_LLU_LAA950_pct"] > 4.0) & (sub["norm::Airway_Lobe_RLL_Volume_pct"] > 1.5) & sub["aq::WA_pct_gen4"].notna()].assign(
        dist_mid=lambda d: np.abs(d["P_J44_Continuum"] - 0.484)
    ).sort_values("dist_mid", ascending=True)
    j44_cands = sub[(sub["y_s201"] == 1) & (sub["norm::Lobe_LLU_LAA950_pct"] > 18.0) & sub["aq::WA_pct_gen4"].notna()].sort_values("P_J44_Continuum", ascending=False)

    groups = [
        ("Case-J47", "纯 J47 支气管扩张极", "#0d9488", j47_cands),
        ("Case-BCOS", "BCOS 慢阻肺合并支扩重叠态", "#d97706", bcos_cands),
        ("Case-J44", "纯 J44 肺气肿型慢阻肺极", "#2563eb", j44_cands),
    ]

    picked = []
    for cid, gtitle, gcol, cdf in groups:
        loaded, crow = None, None
        for _, r in cdf.head(15).iterrows():
            res = _load_patient_ct_and_masks("2026-05", str(r["patient_folder"]))
            if res is not None:
                loaded, crow = res, r
                break
        if loaded is None:
            raise RuntimeError(f"Could not load NIfTI for {cid}")
        picked.append((cid, gtitle, gcol, crow, loaded[0], loaded[1]))

    fig = plt.figure(figsize=(20.5, 14.6), dpi=240)
    gs = GridSpec(3, 4, figure=fig, hspace=0.44, wspace=0.20, width_ratios=[1.0, 1.0, 1.0, 1.06])
    records = []

    for row_i, (cid, gtitle, gcol, r, ct, masks) in enumerate(picked):
        lung_all = (
            masks["lung_upper_lobe_right"] | masks["lung_middle_lobe_right"] | masks["lung_lower_lobe_right"]
            | masks["lung_upper_lobe_left"] | masks["lung_lower_lobe_left"]
        )
        air_all = masks["trachea"] | masks["lung_trachea_bronchia"]

        # Col 0: Coronal Full-Lung + Thick-Slab 3D Airway Tree MIP + Five-Lobe Contours
        tr_yy = np.nonzero(air_all)[1]
        y_cor = int(np.median(tr_yy)) if len(tr_yy) else ct.shape[1] // 2
        cor_ct = ct[:, y_cor, :][::-1, :]
        cor_air_full = np.any(air_all[:, max(0, y_cor - 28):min(ct.shape[1], y_cor + 29), :], axis=1)[::-1, :]
        lung_proj = np.any(lung_all, axis=1)[::-1, :]
        sz, sx = _crop_bbox_2d(lung_proj, pad=14, square=False)

        rgb0 = _window_rgb(cor_ct, wl=-600, ww=1500)
        for lb_name, lb_col in [
            ("lung_upper_lobe_right", "#38bdf8"), ("lung_middle_lobe_right", "#fbbf24"),
            ("lung_lower_lobe_right", "#f87171"), ("lung_upper_lobe_left", "#60a5fa"),
            ("lung_lower_lobe_left", "#fb7185"),
        ]:
            m_lb = masks[lb_name][:, y_cor, :][::-1, :]
            rgb0 = _overlay_mask(rgb0, m_lb, lb_col, alpha_fill=0.10, contour=True)
        rgb0 = _overlay_mask(rgb0, cor_air_full, "#06b6d4", alpha_fill=0.65, contour=True)

        ax0 = fig.add_subplot(gs[row_i, 0])
        ax0.imshow(rgb0[sz, sx], origin="upper")
        ax0.axis("off")
        sex_cn = "男" if float(r["Sex_Male"]) == 1.0 else "女"
        age_s = f"{int(r['Age'])}岁" if pd.notna(r["Age"]) else ""
        tlc_l = float(r["norm::Lung_Total_Volume_mm3"]) / 1e6
        ax0.set_title(f"{cid} · {gtitle}\n({sex_cn} {age_s} | 连续谱得分 P_J44={float(r['P_J44_Continuum']):.2f})",
                      fontsize=9.1, fontweight="bold", color=gcol, loc="left")
        ax0.text(0.03, 0.04, f"全肺容积={tlc_l:.2f}L | 右下叶气道={float(r['norm::Airway_Lobe_RLL_Volume_pct']):.2f}%",
                 transform=ax0.transAxes, fontsize=7.8, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172acc", edgecolor="none"))

        # Col 1: Lower-Lobe High-Res Axial Lung Window + Broncho-Arterial Overlay & Emphysema
        ll_air = air_all & (masks["lung_lower_lobe_left"] | masks["lung_lower_lobe_right"] | masks["lung_middle_lobe_right"])
        ll_cnt = ( masks["lung_lower_lobe_left"].sum(axis=(1, 2)) + masks["lung_lower_lobe_right"].sum(axis=(1, 2)) )
        if ll_air.sum() > 50:
            z_ll = int(np.argmax(ll_air.sum(axis=(1, 2)) + 0.002 * ll_cnt))
        else:
            z_ll = int(np.argmax(ll_cnt))
        sy1, sx1 = _crop_bbox_2d(lung_all[z_ll], pad=16, square=False)
        rgb1 = _window_rgb(ct[z_ll], wl=-600, ww=1450)
        rgb1 = _overlay_mask(rgb1, lung_all[z_ll] & (ct[z_ll] < -950.0), "#fde047", 0.34, contour=False)
        rgb1 = _overlay_mask(rgb1, masks["lung_vessels"][z_ll], "#f43f5e", 0.38, contour=False)
        rgb1 = _overlay_mask(rgb1, air_all[z_ll], "#06b6d4", 0.62, contour=True)

        ax1 = fig.add_subplot(gs[row_i, 1])
        ax1.imshow(rgb1[sy1, sx1], origin="upper")
        ax1.axis("off")
        ax1.set_title("中下肺叶轴位高分辨肺窗 (支气管+伴行血管+气肿)", fontsize=9.0, fontweight="bold", color="#1e293b")
        ax1.text(0.03, 0.04, f"LUL肺气肿={float(r['norm::Lobe_LLU_LAA950_pct']):.1f}% | WA%_G4={float(r['aq::WA_pct_gen4']):.1f}%",
                 transform=ax1.transAxes, fontsize=7.8, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172acc", edgecolor="none"))

        # Col 2: 1x1x1mm LoG(sigma=1.0mm) Edge-Enhanced Texture Variance Response Map on the exact same lower-lobe slice!
        z_lo, z_hi = max(0, z_ll - 4), min(ct.shape[0], z_ll + 5)
        sub_vol = np.clip(ct[z_lo:z_hi], -1024.0, 200.0)
        log_resp = np.abs(gaussian_laplace(sub_vol, sigma=1.0))[z_ll - z_lo]
        base_gray = _window_rgb(ct[z_ll], wl=-600, ww=1500)
        lung_m2d = lung_all[z_ll]
        norm_resp = np.clip(log_resp / 165.0, 0.0, 1.0)
        cmap_hot = plt.cm.inferno(norm_resp)[..., :3]
        blend = base_gray.copy()
        active = lung_m2d & (norm_resp > 0.16)
        blend[lung_m2d] = 0.55 * base_gray[lung_m2d] + 0.45 * cmap_hot[lung_m2d]
        blend[active] = 0.22 * base_gray[active] + 0.78 * cmap_hot[active]

        ax2 = fig.add_subplot(gs[row_i, 2])
        ax2.imshow(blend[sy1, sx1], origin="upper")
        ax2.axis("off")
        log_var = float(r["norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance"])
        ax2.set_title("1mm归一化 LoG(σ=1.0mm) 管周微结构滤波响应图", fontsize=9.0, fontweight="bold", color="#ea580c")
        ax2.text(0.03, 0.04, f"左下叶 LoG(1mm) 纹理方差 = {log_var:.2f}",
                 transform=ax2.transAxes, fontsize=7.8, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172acc", edgecolor="none"))

        # Col 3: 6-Domain Continuum Radar Chart
        ax3 = fig.add_subplot(gs[row_i, 3], polar=True)
        _draw_radar(
            ax3, _pct_c(r), [50.0] * 6, [s[2] for s in radar_specs_c], gcol,
            f"连续谱定位: P(J44) = {float(r['P_J44_Continuum']):.3f}"
        )

        records.append({
            "atlas": "Atlas2_AirwayContinuum_2026_05",
            "case_label": cid,
            "quadrant_cn": gtitle,
            "cohort": "2026-05",
            "patient_folder": str(r["patient_folder"]),
            "sex": sex_cn,
            "age": float(r["Age"]) if pd.notna(r["Age"]) else np.nan,
            "P_J44_Continuum": float(r["P_J44_Continuum"]),
            "TLC_L": tlc_l,
            "RLL_Airway_pct": float(r["norm::Airway_Lobe_RLL_Volume_pct"]),
            "RUL_Airway_pct": float(r["norm::Airway_Lobe_RUL_Volume_pct"]),
            "LLL_LoG1mm_GrayLevelVariance": log_var,
            "LUL_LAA950_pct": float(r["norm::Lobe_LLU_LAA950_pct"]),
            "WA_pct_gen4": float(r["aq::WA_pct_gen4"]),
        })

    fig.suptitle("慢性结构性气道疾病连续谱 (Pure J47 支扩 — BCOS 重叠综合征 — Pure J44 慢阻肺)：真实 CT 气道树分割、1mm LoG 滤波响应与表型雷达图谱",
                 fontsize=13.8, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return records


def _fast_refit_nomograms_only(meta: pd.DataFrame, X_full_df: pd.DataFrame, tasks_by_id: dict[str, dict]) -> dict:
    coh = meta["cohort"].to_numpy(str)
    fitted = {}
    for tag, tid, specs in [
        ("AxisA_S1_19", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", NOMOGRAM_A5_SPECS),
        ("AxisB_S1_08", "S1_08_COPD_I48_vs_CleanCardio", NOMOGRAM_B5_SPECS),
        ("AxisC_S2_01_Hybrid5", "S2_01_PureCOPD_vs_PureBronchiectasis_05", NOMOGRAM_C5_SPECS),
    ]:
        t = tasks_by_id[tid]
        y_all = t["y"]
        X5 = extract_scaled_matrix(X_full_df, specs)
        idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
        fb5 = fit_bedside_5feat_nomogram(X5[idx05], y_all[idx05], seed=SEED)
        if t["scope"] == "Scope1_COPD":
            idx02 = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
            y02, p02_5 = y_all[idx02], predict_bedside_5feat_nomogram(fb5, X5[idx02])
        else:
            order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
            te_t = idx05[order[len(order) // 2 :]]
            bt5 = fit_bedside_5feat_nomogram(X5[idx05[order[: len(order) // 2]]], y_all[idx05[order[: len(order) // 2]]], seed=SEED)
            y02, p02_5 = y_all[te_t], predict_bedside_5feat_nomogram(bt5, X5[te_t])
        fitted[tag] = {"bundle": fb5, "specs": specs, "tau": 0.5, "y02": y02, "p02_5": p02_5}
    t_j47_dual = tasks_by_id["S2_06_J47_DualHit_I27_and_J96_vs_CleanJ47"]
    ix_j47 = np.flatnonzero((coh == "2026-05") & np.isin(t_j47_dual["y"], [0, 1]))
    p_zs_5 = predict_bedside_5feat_nomogram(fitted["AxisA_S1_19"]["bundle"], extract_scaled_matrix(X_full_df.iloc[ix_j47], NOMOGRAM_A5_SPECS))
    zs_auc, zs_lo, zs_hi = bootstrap_auc_ci(t_j47_dual["y"][ix_j47], p_zs_5)
    fitted["zeroshot_A5_to_J47_S2_06"] = {"auc": zs_auc, "ci_lo": zs_lo, "ci_hi": zs_hi, "brier": float(brier_score_loss(t_j47_dual["y"][ix_j47], p_zs_5))}
    return fitted


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="Fast re-render using saved ablation CSV + 5-feat logistic refit")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading 1,589 closed-loop normalized CT dataset...", flush=True)
    raw = load_or_build_dataset(rebuild=False)
    meta_all = raw["meta"]
    X_df_all = raw["X_df"]
    set_bio_cols = raw["set_bio_cols"]

    keep_mask = meta_all["cohort"].isin(["2026-05", "2026-02", "2026-01"]).to_numpy()
    meta = meta_all.loc[keep_mask].reset_index(drop=True)
    X_sub = X_df_all.loc[keep_mask].reset_index(drop=True)
    tasks_by_id = {}
    for t in raw["tasks"]:
        tc = dict(t)
        tc["y"] = t["y"][keep_mask]
        tasks_by_id[tc["task_id"]] = tc

    X_full_df, full_norm_cols = load_100pct_normalized_full_matrix(meta, X_sub, set_bio_cols)
    quad_df = pd.read_csv(QUAD_SCORES_CSV)

    f15 = [s[0] for s in NOMOGRAM_A5_SPECS] + [s[0] for s in NOMOGRAM_B5_SPECS] + [s[0] for s in NOMOGRAM_C5_SPECS]
    assert len(set(f15)) == 15, f"Expected 15 non-overlapping bedside features, got {len(set(f15))}"
    print("      Verified 15 distinct zero-overlap bedside features (5 per axis, 0 Energy).", flush=True)

    if args.plot_only and (OUT_DIR / "bedside_15feat_nomogram_ablation_metrics.csv").exists():
        print("[2/4] --plot-only: Reloading ablation CSV & fast-fitting 5-feature nomograms...", flush=True)
        nomo_df = pd.read_csv(OUT_DIR / "bedside_15feat_nomogram_ablation_metrics.csv")
        fitted = _fast_refit_nomograms_only(meta, X_full_df, tasks_by_id)
    else:
        print("[2/4] Building & validating 15-feature Bedside Clinical Nomograms vs 156-dim Set_Bio & 2,212-dim 100%Norm...", flush=True)
        nomo_df, fitted = evaluate_bedside_vs_full_models(meta, X_full_df, set_bio_cols, full_norm_cols, tasks_by_id)
        nomo_df.to_csv(OUT_DIR / "bedside_15feat_nomogram_ablation_metrics.csv", index=False, encoding="utf-8-sig")
        for _, r in nomo_df.iterrows():
            print(
                f"      [{r['tag']}] CV05={r['cv05_auc_nomo5']:.4f} | Ext02/Holdout: Nomo5={r['ext02_auc_nomo5']:.4f} {r['ext02_ci95_nomo5']} "
                f"vs Bio156={r['ext02_auc_bio156']:.4f} (Retention={r['retention_pct_vs_bio156_ext02']:.1f}%, DeLong p={r['delong_p_nomo5_vs_bio156_ext02']:.3f})",
                flush=True,
            )
        zs = fitted["zeroshot_A5_to_J47_S2_06"]
        print(f"      [ZeroShot Nomogram-A5 (COPD) -> J47 Bronch I27&J96] AUC={zs['auc']:.4f} [{zs['ci_lo']:.3f},{zs['ci_hi']:.3f}], Brier={zs['brier']:.4f}", flush=True)

        formulas = {}
        for ktag in ["AxisA_S1_19", "AxisB_S1_08", "AxisC_S2_01_Hybrid5"]:
            b = fitted[ktag]["bundle"]
            sp = fitted[ktag]["specs"]
            formulas[ktag] = {
                "locked_prob_threshold": float(fitted[ktag]["tau"]),
                "beta0_logit_intercept": float(b["beta0_phys"]),
                "logit_at_zero_total_points": float(b["logit_at_zero_total_pts"]),
                "logit_per_point": float(b["logit_per_point"]),
                "variables": [
                    {
                        "feature": sp[i][0],
                        "display_cn": sp[i][1],
                        "unit_multiplier": sp[i][2],
                        "beta_per_physical_unit": float(b["beta_phys"][i]),
                        "zero_point_reference_value": float(b["x_zero_pts"][i]),
                        "points_per_unit": float(b["pts_per_unit"][i]),
                        "max_points_on_ruler": float(b["max_var_pts"][i]),
                        "clip_range_1_99pct": [float(b["lo"][i]), float(b["hi"][i])],
                    }
                    for i in range(len(sp))
                ],
            }
        (OUT_DIR / "bedside_nomogram_scoring_formulas.json").write_text(
            json.dumps({"formulas": formulas, "zeroshot_A5_to_J47": zs}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    fig_nomo = OUT_DIR / "fig_nomogram_three_axis_bedside_scorecard.png"
    plot_fig_nomogram_scorecard(nomo_df, fitted, fig_nomo)

    print("[3/4] Rendering Atlas 1: Blind External 2026-02 Four-Quadrant Real CT + 16-ROI Segmentation + Radar Atlas...", flush=True)
    fig_atlas1 = OUT_DIR / "fig_atlas1_four_quadrant_ct_radar.png"
    rec1 = select_and_plot_atlas1_quadrants(meta, X_full_df, quad_df, fig_atlas1)

    print("[4/4] Rendering Atlas 2: Airway Continuum (J47 -> BCOS -> J44) Real CT + Airway MIP + 1mm LoG + Radar Atlas...", flush=True)
    fig_atlas2 = OUT_DIR / "fig_atlas2_airway_continuum_ct_radar.png"
    rec2 = select_and_plot_atlas2_airway_continuum(meta, X_full_df, tasks_by_id, fitted["AxisC_S2_01_Hybrid5"], fig_atlas2)

    pd.DataFrame(rec1 + rec2).to_csv(OUT_DIR / "representative_atlas_cases_metadata.csv", index=False, encoding="utf-8-sig")
    print(f"\nALL DONE! Outputs saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
