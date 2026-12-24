#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
「一扫三轴」高阶纹理组学 (GLCM/GLRLM/GLSZM/GLDM/NGTDM/LoG/Wavelet) 三模态消融、Texture Rad-Score 融合
与最终 L1-LASSO 模型非零入选特征完整目录提取管线 (run_texture_radscore_and_lasso_catalog.py)
====================================================================================================
直接回答两大核心方法学问题：
  1. 影像组学高阶纹理到底贡献了多少？
     • 严格剥离一切三维体积、几何形态、管径比与 AirQuant 特征，仅用 `1,425` 维纯二阶/高阶空间纹理矩阵
       (`GLCM` 456 + `GLRLM` 304 + `GLSZM` 304 + `GLDM` 266 + `NGTDM` 95) 独立构建 L1-LASSO `Texture Rad-Score`
       与集成模型，与 `156` 维纯物理集 (`Set_Bio`)、`2,212` 维全融合集 (`Set_Full_100pctNorm`)，以及
       `5项物理床旁指标 + 1项 LASSO 纹理 Rad-Score` 进行严格四方头对头盲态外部对比与配对 DeLong 检验。
  2. 最终 L1-LASSO 模型具体筛出了哪些非零特征？
     • 精确导出三轴代表终点在全归一化特征池 (`2,212` 维)、物理特征池 (`156` 维) 以及纯纹理池 (`1,425` 维)
       中最终拟合的 `L1-LASSO` 全部非零特征 (`|β_LASSO| > 0`)、精确标准化回归系数 `β_LASSO`、优势比 `OR_per_SD`、
       5 折外层交叉验证入选频次、所属组学矩阵大类 (`GLCM`/`GLRLM`/`GLSZM`/`GLDM`/`NGTDM`/`LoG`/`Wavelet`/`Shape`/`AirQuant`/`Vascular`)、
       单变量发现集与外部集 AUC 及中文病理生理释义。

输出目录：
  E:\\DICOM\\reports\\feature_selection_ordinal_ae\\unified_three_direction_study\\texture_and_lasso_catalog\\
"""

from __future__ import annotations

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
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_case_atlas_and_bedside_nomogram import (  # noqa: E402
    NOMOGRAM_A5_SPECS,
    NOMOGRAM_B5_SPECS,
    NOMOGRAM_C5_PURE_PHYS_SPECS,
    extract_scaled_matrix,
    fit_bedside_5feat_nomogram,
    predict_bedside_5feat_nomogram,
)
from run_icd_high_auc_phenotyping import (  # noqa: E402
    SEED,
    _prep_apply,
    _prep_fit,
    _screen_infold,
    delong_paired,
    fit_calibrated_phenotyper,
    load_or_build_dataset,
    predict_calibrated_phenotyper,
    safe_auc,
)
from run_three_axis_feature_clinical_report import (  # noqa: E402
    _clean_short_label,
    parse_feature_clinical_info,
)
from run_unified_three_direction_study import (  # noqa: E402
    bootstrap_auc_ci,
    load_100pct_normalized_full_matrix,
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

OUT_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\texture_and_lasso_catalog")


def classify_radiomics_subfamily(col: str) -> tuple[str, bool]:
    """精确区分组学矩阵子类：(子类中文标签, 是否属于纹理/多尺度滤波组学)。"""
    cl = col.lower()
    filt = "Orig"
    if "log-sigma-" in cl:
        filt = "LoG"
    elif "wavelet-" in cl:
        filt = "Wavelet"

    for mat in ("glcm", "glrlm", "glszm", "gldm", "ngtdm"):
        if f"_{mat}_" in cl:
            return f"{filt}-{mat.upper()} 纹理", True
    if filt in ("LoG", "Wavelet") and "_firstorder_" in cl:
        return f"{filt}-FirstOrder 滤波", True
    if col.startswith("aq::"):
        return "AirQuant 三维气道树", False
    if "trachea" in cl or "airway" in cl:
        if "_shape_" in cl:
            return "中央/分叶气道几何", False
        return "中央/分叶气道密度", False
    if "_shape_" in cl:
        if "heart" in cl:
            return "心腔 3D Shape 几何", False
        if "pulmonary_artery" in cl or "aorta" in cl:
            return "大血管 3D Shape 几何", False
        return "肺叶 3D Shape 几何", False
    if any(k in col for k in ("PA_", "Vessel_", "Aorta_", "pulmonary_artery", "lung_vessels", "aorta")):
        return "肺血管与微血管表型", False
    if any(k in col for k in ("RV_", "LV_", "CardioThoracic", "CAC_", "EpiFat_", "FAI_", "heart")):
        return "心腔与冠脉/心包表型", False
    return "肺气肿与一阶衰减密度", False


def fit_pure_lasso_radscore(X_tr: np.ndarray, y_tr: np.ndarray, screen_k: int = 80, seed: int = SEED) -> dict:
    """严格训练折内拟合稀疏 L1-LASSO 线性组合（生成单一连续组学评分 Rad-Score = X_z @ beta + b0）。"""
    prep, X_tr_z = _prep_fit(X_tr)
    sel = _screen_infold(X_tr_z, y_tr, top_k=min(screen_k, X_tr_z.shape[1]), max_corr=0.90, pool_cap=250)
    Xs = X_tr_z[:, sel]
    n_min = min(int((y_tr == 1).sum()), int((y_tr == 0).sum()))
    splits = list(StratifiedKFold(n_splits=min(3, max(2, n_min)), shuffle=True, random_state=seed).split(Xs, y_tr))
    m_l1 = LogisticRegressionCV(
        Cs=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0], cv=splits, penalty="l1", solver="liblinear",
        scoring="roc_auc", class_weight="balanced", max_iter=1200, random_state=seed,
    ).fit(Xs, y_tr)
    c_l1 = float(m_l1.C_[0])
    # If C is too small and yields 0 features, step up to smallest C with >=3 features
    if np.sum(np.abs(m_l1.coef_) > 1e-6) < 2:
        for c_try in [0.1, 0.2, 0.5, 1.0]:
            m_try = LogisticRegression(
                C=c_try, penalty="l1", solver="liblinear", class_weight="balanced", max_iter=1200, random_state=seed
            ).fit(Xs, y_tr)
            if np.sum(np.abs(m_try.coef_) > 1e-6) >= 3:
                m_l1, c_l1 = m_try, c_try
                break
    oof_raw = np.zeros(len(y_tr), dtype=float)
    for itr, iva in splits:
        oof_raw[iva] = LogisticRegression(
            C=c_l1, penalty="l1", solver="liblinear", class_weight="balanced", max_iter=1200, random_state=seed
        ).fit(Xs[itr], y_tr[itr]).decision_function(Xs[iva])
    platt = LogisticRegression(C=1.0, solver="lbfgs").fit(oof_raw.reshape(-1, 1), y_tr)
    return {"prep": prep, "sel": sel, "m_l1": m_l1, "c_l1": c_l1, "platt": platt, "oof_raw": oof_raw}


def predict_pure_lasso_radscore(bundle: dict, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 (线性 Rad-Score log-odds, Platt 校准概率)。"""
    Xs = _prep_apply(bundle["prep"], X_te)[:, bundle["sel"]]
    rad_score = bundle["m_l1"].decision_function(Xs)
    prob = bundle["platt"].predict_proba(rad_score.reshape(-1, 1))[:, 1]
    return rad_score, prob


def extract_final_lasso_catalog_for_task(
    model_tag: str,
    model_title: str,
    X_disc: np.ndarray,
    y_disc: np.ndarray,
    X_ext: np.ndarray,
    y_ext: np.ndarray,
    feat_cols: list[str],
    do_screen: bool,
) -> tuple[dict, pd.DataFrame]:
    """
    对给定任务与特征集：
      1) 运行 5 折 CV 记录每个特征在 L1-LASSO 中的折内非零入选频次 (0..5) 以及 L1-LASSO 的 OOF AUC；
      2) 在全发现集 2026-05 上拟合最终模型 fb = fit_calibrated_phenotyper(...)，提取 fb['m_l1'] 的精确非零特征与系数；
      3) 计算单特征在发现集与盲态外部集上的单变量 AUC。
    """
    n_feat = len(feat_cols)
    fold_cnt = np.zeros(n_feat, dtype=int)
    oof_l1 = np.zeros(len(y_disc), dtype=float)
    oof_ens = np.zeros(len(y_disc), dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in skf.split(X_disc, y_disc):
        b = fit_calibrated_phenotyper(X_disc[tr], y_disc[tr], screen_top80=do_screen, seed=SEED)
        pr = predict_calibrated_phenotyper(b, X_disc[va])
        oof_l1[va] = pr["L1_LASSO"]
        oof_ens[va] = pr["SoftRank_Ensemble"]
        c1 = np.ravel(b["m_l1"].coef_)
        fold_cnt[b["sel"][np.abs(c1) > 1e-6]] += 1

    fb = fit_calibrated_phenotyper(X_disc, y_disc, screen_top80=do_screen, seed=SEED)
    pr_ext = predict_calibrated_phenotyper(fb, X_ext)
    c_opt = float(fb["m_l1"].C_[0]) if hasattr(fb["m_l1"], "C_") else float(fb["m_l1"].C)
    b0 = float(np.ravel(fb["m_l1"].intercept_)[0])
    coefs = np.ravel(fb["m_l1"].coef_)
    coefs_en = np.ravel(fb["m_en"].coef_)
    nz_local = np.flatnonzero(np.abs(coefs) > 1e-6)

    # Fallback: if L1 C_opt happened to shrink all to 0 on one ultra-regularized split, also record top ElasticNet non-zeros
    used_penalty = "L1_LASSO"
    if len(nz_local) == 0:
        nz_local = np.flatnonzero(np.abs(coefs_en) > 1e-6)
        coefs = coefs_en
        used_penalty = "ElasticNet_L1L2"

    rows = []
    for loc_i in nz_local:
        g_idx = int(fb["sel"][loc_i])
        fname = feat_cols[g_idx]
        beta = float(coefs[loc_i])
        info = parse_feature_clinical_info(fname)
        subfam, is_tex = classify_radiomics_subfamily(fname)

        # Univariate AUCs
        xd = X_disc[:, g_idx]
        okd = np.isfinite(xd) & np.isin(y_disc, [0, 1])
        auc_d_raw = float(roc_auc_score(y_disc[okd], xd[okd])) if okd.sum() > 5 else np.nan
        auc_d = max(auc_d_raw, 1.0 - auc_d_raw) if np.isfinite(auc_d_raw) else np.nan

        xe = X_ext[:, g_idx]
        oke = np.isfinite(xe) & np.isin(y_ext, [0, 1])
        auc_e = np.nan
        if oke.sum() > 5 and np.isfinite(auc_d_raw):
            ae_raw = float(roc_auc_score(y_ext[oke], xe[oke]))
            auc_e = ae_raw if auc_d_raw >= 0.5 else (1.0 - ae_raw)

        rows.append({
            "model_tag": model_tag,
            "model_title": model_title,
            "penalty_type": used_penalty,
            "optimal_C": c_opt,
            "feature": fname,
            "cn_short": info["cn_short"],
            "radiomics_subfamily": subfam,
            "is_texture_or_filtered": int(is_tex),
            "is_airway": int(info["is_airway"]),
            "beta_LASSO": beta,
            "abs_beta": abs(beta),
            "OR_per_1SD": float(np.exp(np.clip(beta, -5.0, 5.0))),
            "direction_cn": "↑ 正向风险因子 (β>0)" if beta > 0 else "↓ 负向保护/对侧因子 (β<0)",
            "cv_5fold_freq": int(fold_cnt[g_idx]),
            "univariate_disc_auc_05": auc_d,
            "univariate_aligned_auc_ext": auc_e,
            "clinical_meaning": info["clinical_meaning"],
        })

    df_nz = pd.DataFrame(rows).sort_values("abs_beta", ascending=False).reset_index(drop=True)
    df_nz.insert(0, "rank_in_model", np.arange(1, len(df_nz) + 1))

    n_tex_nz = int(df_nz["is_texture_or_filtered"].sum()) if not df_nz.empty else 0
    n_air_nz = int(df_nz["is_airway"].sum()) if not df_nz.empty else 0
    tex_weight_pct = (
        100.0 * float(df_nz.loc[df_nz["is_texture_or_filtered"] == 1, "abs_beta"].sum() / max(1e-12, df_nz["abs_beta"].sum()))
        if not df_nz.empty else 0.0
    )

    summary = {
        "model_tag": model_tag,
        "model_title": model_title,
        "optimal_C": c_opt,
        "intercept_b0": b0,
        "n_nonzero_lasso": int(len(df_nz)),
        "n_texture_nonzero": n_tex_nz,
        "n_airway_nonzero": n_air_nz,
        "n_shape_macro_nonzero": int(len(df_nz) - n_tex_nz - n_air_nz),
        "texture_abs_beta_share_pct": tex_weight_pct,
        "lasso_cv05_auc": safe_auc(y_disc, oof_l1),
        "lasso_ext_auc": safe_auc(y_ext, pr_ext["L1_LASSO"]),
        "ensemble_cv05_auc": safe_auc(y_disc, oof_ens),
        "ensemble_ext_auc": safe_auc(y_ext, pr_ext["SoftRank_Ensemble"]),
    }
    return summary, df_nz


def run_four_tier_texture_ablation_and_radscore_fusion(
    meta: pd.DataFrame,
    X_full_df: pd.DataFrame,
    bio_cols: list[str],
    full_cols: list[str],
    pure_tex_cols: list[str],
    tasks_by_id: dict[str, dict],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    四层级严格对比：
      1) Pure_Texture_1425 (100% 纯 GLCM/GLRLM/GLSZM/GLDM/NGTDM 二阶/高阶纹理，0 形态/0 体积/0 气道)
      2) Macro_Bio_156 (156 维三维几何+血管+AirQuant，0 高阶纹理)
      3) Full_Fusion_2212 (2,212 维全模态融合)
      4) Phys5_plus_RadScore (5 项纯物理床旁特征 + 1 项折内无泄露 L1-LASSO 纯纹理 Rad-Score！对比纯物理 Phys5)
    """
    coh = meta["cohort"].to_numpy(str)
    X_tex = X_full_df[pure_tex_cols].to_numpy(float)
    X_bio = X_full_df[bio_cols].to_numpy(float)
    X_full = X_full_df[full_cols].to_numpy(float)

    ablation_specs = [
        ("AxisA_S1_19", "轴A: 呼衰+肺心病 (S1_19)", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", NOMOGRAM_A5_SPECS, "L1_LASSO"),
        ("AxisA_S1_20", "轴A: 多器官失代偿 (S1_20)", "S1_20_COPD_MultiHit_2plus_CP_vs_Clean", NOMOGRAM_A5_SPECS, "SoftRank_Ensemble"),
        ("AxisA_S1_14", "轴A: 慢性II型呼衰 (S1_14 J96.1)", "S1_14_COPD_J96_1_ChronicRespFail_vs_Clean", NOMOGRAM_A5_SPECS, "SoftRank_Ensemble"),
        ("AxisB_S1_08", "轴B: 慢阻肺+房颤 (S1_08 I48)", "S1_08_COPD_I48_vs_CleanCardio", NOMOGRAM_B5_SPECS, "SoftRank_Ensemble"),
        ("AxisC_S2_01", "轴C: 纯J44 vs 纯J47 (S2_01)", "S2_01_PureCOPD_vs_PureBronchiectasis_05", NOMOGRAM_C5_PURE_PHYS_SPECS, "SoftRank_Ensemble"),
        ("AxisC_S2_04", "轴C: 支扩合并呼衰 (S2_04)", "S2_04_J47_with_J96_RespFailure_vs_CleanJ47", NOMOGRAM_A5_SPECS, "SoftRank_Ensemble"),
    ]

    rows = []
    radscore_formulas = []
    roc_store = {}

    for tag, label_cn, tid, phys5_specs, bio_mkey in ablation_specs:
        t = tasks_by_id[tid]
        y_all = t["y"]
        X_p5 = extract_scaled_matrix(X_full_df, phys5_specs)

        if t["scope"] == "Scope1_COPD":
            idx_tr = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            idx_te = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
            idx_01 = np.flatnonzero((coh == "2026-01") & np.isin(y_all, [0, 1]))
        else:
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
            half = len(order) // 2
            idx_tr, idx_te = idx05[order[:half]], idx05[order[half:]]
            idx_01 = np.array([], dtype=int)

        y_tr, y_te = y_all[idx_tr], y_all[idx_te]

        # Out-of-fold on idx_tr to prevent nested Rad-Score leakage when combining Phys5 + RadScore!
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_rad_raw = np.zeros(len(y_tr), dtype=float)
        oof_tex_ens = np.zeros(len(y_tr), dtype=float)
        oof_p5 = np.zeros(len(y_tr), dtype=float)
        for tr, va in skf.split(X_tex[idx_tr], y_tr):
            brad = fit_pure_lasso_radscore(X_tex[idx_tr][tr], y_tr[tr], screen_k=80, seed=SEED)
            rs_va, _ = predict_pure_lasso_radscore(brad, X_tex[idx_tr][va])
            oof_rad_raw[va] = rs_va

            btx = fit_calibrated_phenotyper(X_tex[idx_tr][tr], y_tr[tr], screen_top80=True, seed=SEED)
            oof_tex_ens[va] = predict_calibrated_phenotyper(btx, X_tex[idx_tr][va])["SoftRank_Ensemble"]

            bp5 = fit_bedside_5feat_nomogram(X_p5[idx_tr][tr], y_tr[tr], seed=SEED)
            oof_p5[va] = predict_bedside_5feat_nomogram(bp5, X_p5[idx_tr][va])

        # Fit full training models on idx_tr -> predict blind test idx_te
        fb_rad = fit_pure_lasso_radscore(X_tex[idx_tr], y_tr, screen_k=80, seed=SEED)
        rs_te, p_rad_te = predict_pure_lasso_radscore(fb_rad, X_tex[idx_te])

        fb_tx = fit_calibrated_phenotyper(X_tex[idx_tr], y_tr, screen_top80=True, seed=SEED)
        p_tex_ens_te = predict_calibrated_phenotyper(fb_tx, X_tex[idx_te])["SoftRank_Ensemble"]

        fb_bio = fit_calibrated_phenotyper(X_bio[idx_tr], y_tr, screen_top80=False, seed=SEED)
        p_bio_te = predict_calibrated_phenotyper(fb_bio, X_bio[idx_te])[bio_mkey]

        fb_full = fit_calibrated_phenotyper(X_full[idx_tr], y_tr, screen_top80=True, seed=SEED)
        p_full_te = predict_calibrated_phenotyper(fb_full, X_full[idx_te])["SoftRank_Ensemble"]

        fb_p5 = fit_bedside_5feat_nomogram(X_p5[idx_tr], y_tr, seed=SEED)
        p_p5_te = predict_bedside_5feat_nomogram(fb_p5, X_p5[idx_te])

        # Fit 6-variable Bedside Hybrid (5 Pure Physical + OOF Texture Rad-Score -> evaluated on blind test!)
        X6_tr = np.column_stack([X_p5[idx_tr], oof_rad_raw])
        X6_te = np.column_stack([X_p5[idx_te], rs_te])
        fb_p5_rad = fit_bedside_5feat_nomogram(X6_tr, y_tr, seed=SEED)
        p_p5_rad_te = predict_bedside_5feat_nomogram(fb_p5_rad, X6_te)

        ext01_tex, ext01_full = np.nan, np.nan
        if len(idx_01) > 5:
            ext01_tex = safe_auc(y_all[idx_01], predict_calibrated_phenotyper(fb_tx, X_tex[idx_01])["SoftRank_Ensemble"])
            ext01_full = safe_auc(y_all[idx_01], predict_calibrated_phenotyper(fb_full, X_full[idx_01])["SoftRank_Ensemble"])

        delta_rad_over_p5, p_dl_rad_over_p5 = delong_paired(y_te, p_p5_te, p_p5_rad_te)

        # Record exact non-zero texture features inside the Pure-Texture L1-LASSO Rad-Score
        rcoefs = np.ravel(fb_rad["m_l1"].coef_)
        rnz = np.flatnonzero(np.abs(rcoefs) > 1e-6)
        for loc_i in sorted(rnz, key=lambda ii: -abs(rcoefs[ii])):
            g_i = int(fb_rad["sel"][loc_i])
            fn = pure_tex_cols[g_i]
            inf = parse_feature_clinical_info(fn)
            sf, _ = classify_radiomics_subfamily(fn)
            radscore_formulas.append({
                "task_tag": tag,
                "endpoint": label_cn,
                "optimal_C": fb_rad["c_l1"],
                "feature": fn,
                "cn_short": inf["cn_short"],
                "texture_matrix": sf,
                "beta_RadScore": float(rcoefs[loc_i]),
            })

        rows.append({
            "tag": tag,
            "endpoint": label_cn,
            "eval_split": "2026-02 盲态外部" if t["scope"] == "Scope1_COPD" else "时间后半程盲态验证",
            "pure_texture_1425_lasso_radscore_auc": safe_auc(y_te, p_rad_te),
            "pure_texture_1425_ensemble_auc": safe_auc(y_te, p_tex_ens_te),
            "pure_texture_cv05_auc": safe_auc(y_tr, oof_tex_ens),
            "pure_texture_ext01_auc": ext01_tex,
            "macro_bio_156_auc": safe_auc(y_te, p_bio_te),
            "full_fusion_2212_auc": safe_auc(y_te, p_full_te),
            "full_fusion_ext01_auc": ext01_full,
            "phys5_only_auc": safe_auc(y_te, p_p5_te),
            "phys5_plus_texture_radscore_auc": safe_auc(y_te, p_p5_rad_te),
            "delta_radscore_gain_over_phys5": delta_rad_over_p5,
            "delong_p_radscore_over_phys5": p_dl_rad_over_p5,
            "n_nonzero_in_texture_radscore": int(len(rnz)),
        })
        roc_store[tag] = {
            "y_te": y_te,
            "p_tex": p_tex_ens_te,
            "p_p5": p_p5_te,
            "p_p5_rad": p_p5_rad_te,
            "p_full": p_full_te,
        }

    return pd.DataFrame(rows), pd.DataFrame(radscore_formulas), roc_store


# --------------------------------------------------------------------------- #
# 可视化总图 1：三模态头对头消融 + 高阶纹理聚类热图 + Rad-Score 增益 ROC + LASSO 矩阵家族构成
# --------------------------------------------------------------------------- #
def plot_fig1_texture_ablation_and_radscore(
    ablation_df: pd.DataFrame,
    X_full_df: pd.DataFrame,
    meta: pd.DataFrame,
    tasks_by_id: dict[str, dict],
    lasso_all_df: pd.DataFrame,
    roc_store: dict,
    out_path: Path,
):
    fig = plt.figure(figsize=(21.5, 13.6), dpi=240)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.46, width_ratios=[1.12, 1.12])

    # Panel A: 4-Tier Modality Head-to-Head Comparison across all 6 flagship endpoints
    axa = fig.add_subplot(gs[0, 0])
    x = np.arange(len(ablation_df))
    w = 0.20
    b_tx = axa.bar(x - 1.5 * w, ablation_df["pure_texture_1425_ensemble_auc"], width=w, color="#f97316", edgecolor="#9a3412", lw=0.6,
                   label="100%纯高阶纹理 (1,425维 GLCM/GLRLM/GLSZM/GLDM/NGTDM)")
    b_bi = axa.bar(x - 0.5 * w, ablation_df["macro_bio_156_auc"], width=w, color="#3b82f6", edgecolor="#1e3a8a", lw=0.6,
                   label="纯宏观三维几何+血管+AirQuant (156维 Set_Bio)")
    b_hy = axa.bar(x + 0.5 * w, ablation_df["phys5_plus_texture_radscore_auc"], width=w, color="#10b981", edgecolor="#065f46", lw=0.6,
                   label="极简融合：5项物理指标 + 1项 LASSO纹理Rad-Score")
    b_fu = axa.bar(x + 1.5 * w, ablation_df["full_fusion_2212_auc"], width=w, color="#7c3aed", edgecolor="#4c1d95", lw=0.6,
                   label="全量多模态组学融合 (2,212维 100%Norm)")

    for idx_b, bars in enumerate((b_tx, b_bi, b_hy, b_fu)):
        y_off = 0.006 if idx_b % 2 == 0 else 0.017
        for rect in bars:
            h = rect.get_height()
            axa.text(rect.get_x() + rect.get_width() / 2.0, h + y_off, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    short_x = [
        "轴A 呼衰+肺心\n(S1_19 外部02)",
        "轴A 多器官衰竭\n(S1_20 外部02)",
        "轴A II型呼衰\n(J96.1 外部02)",
        "轴B 合并房颤\n(I48 外部02)",
        "轴C J44 vs J47\n(气道谱系外推)",
        "轴C 支扩+呼衰\n(S2_04 外推)",
    ]
    axa.set_xticks(x)
    axa.set_xticklabels(short_x, fontsize=8.4, fontweight="bold")
    axa.set_ylim(0.58, 1.03)
    axa.set_ylabel("盲态外部队列 / 时间后半程验证集 AUC", fontsize=9.3, fontweight="bold")
    axa.set_title("A. 纯高阶纹理组学 vs 纯三维几何/气道 vs 物理+纹理Rad-Score vs 全量融合头对头对比", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    axa.legend(loc="lower right", fontsize=8.0, frameon=True)
    axa.grid(axis="y", ls="--", alpha=0.28)
    axa.spines["top"].set_visible(False)
    axa.spines["right"].set_visible(False)

    # Panel B: Patient-by-Texture Z-Score Heatmap across 4 Clinical Phenotype Groups (2026-05 + 2026-02)
    axb = fig.add_subplot(gs[0, 1])
    seen_cn = set()
    top_tex_feats = []
    for _, rr in lasso_all_df[lasso_all_df["is_texture_or_filtered"] == 1].sort_values("abs_beta", ascending=False).iterrows():
        key_cn = f"{rr['radiomics_subfamily']}::{rr['cn_short']}"
        if rr["feature"] not in top_tex_feats and rr["cn_short"] not in seen_cn:
            seen_cn.add(rr["cn_short"])
            top_tex_feats.append(rr["feature"])
        if len(top_tex_feats) >= 12:
            break

    coh = meta["cohort"].to_numpy(str)
    y_s201 = tasks_by_id["S2_01_PureCOPD_vs_PureBronchiectasis_05"]["y"]
    y_s119 = tasks_by_id["S1_19_COPD_DualHit_J96_and_I27_vs_Clean"]["y"]

    grp_defs = [
        ("纯J47支扩\n(无呼衰)", np.flatnonzero((coh == "2026-05") & (y_s201 == 0)), 45),
        ("BCOS\n重叠综合征", np.flatnonzero((coh == "2026-05") & (y_s201 == -2)), 35),
        ("代偿期\n纯J44慢阻肺", np.flatnonzero((coh == "2026-02") & (y_s119 == 0)), 45),
        ("失代偿J44\n(呼衰+肺心)", np.flatnonzero((coh == "2026-02") & (y_s119 == 1)), 37),
    ]
    rng = np.random.default_rng(SEED)
    sampled_ix = []
    boundaries = []
    grp_centers = []
    cur = 0
    for gname, gix, cap in grp_defs:
        pick = rng.choice(gix, min(cap, len(gix)), replace=False) if len(gix) > cap else gix
        sampled_ix.extend(pick.tolist())
        grp_centers.append((cur + len(pick) / 2.0, gname))
        cur += len(pick)
        boundaries.append(cur)

    tex_sub = X_full_df.iloc[sampled_ix][top_tex_feats].to_numpy(float)
    med_t = np.nanmedian(tex_sub, axis=0)
    tex_sub = np.where(np.isfinite(tex_sub), tex_sub, med_t)
    mu_t, sd_t = np.mean(tex_sub, axis=0), np.std(tex_sub, axis=0)
    sd_t = np.where(sd_t < 1e-8, 1.0, sd_t)
    z_mat = np.clip((tex_sub - mu_t) / sd_t, -2.2, 2.2).T  # (12 features, N patients)

    im = axb.imshow(z_mat, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
    for bnd in boundaries[:-1]:
        axb.axvline(bnd - 0.5, color="#0f172a", lw=1.6)
    axb.set_yticks(np.arange(len(top_tex_feats)))
    axb.set_yticklabels([
        f"[{classify_radiomics_subfamily(f)[0].split(' ')[0]}] {_clean_short_label(parse_feature_clinical_info(f)['cn_short'], 22)}"
        for f in top_tex_feats
    ], fontsize=8.2, fontweight="bold")
    axb.set_xticks([c for c, _ in grp_centers])
    axb.set_xticklabels([nm for _, nm in grp_centers], fontsize=8.6, fontweight="bold")
    cbar = fig.colorbar(im, ax=axb, fraction=0.035, pad=0.02)
    cbar.set_label("标准化纹理强度 Z-score", fontsize=8.5)
    axb.set_title("B. LASSO核心入选高阶纹理特征跨疾病谱系与失代偿亚型表达热图 (N=162代表样本)", fontsize=10.8, fontweight="bold", loc="left", pad=8)

    # Panel C: ROC curves demonstrating significant Texture Rad-Score incremental boost over Pure Physical 5-Feature Panel on Axis C (S2_01) & S2_04
    axc = fig.add_subplot(gs[1, 0])
    rc = roc_store["AxisC_S2_01"]
    row_c = ablation_df.set_index("tag").loc["AxisC_S2_01"]
    for sc, col, ls, lab in [
        (rc["p_p5"], "#64748b", "--", f"轴C 纯物理5特征 (无纹理): AUC = {row_c['phys5_only_auc']:.3f}"),
        (rc["p_tex"], "#f97316", "-.", f"轴C 100%纯高阶纹理 (1,425维): AUC = {row_c['pure_texture_1425_ensemble_auc']:.3f}"),
        (rc["p_p5_rad"], "#10b981", "-", f"轴C 物理5特征 + LASSO纹理Rad-Score: AUC = {row_c['phys5_plus_texture_radscore_auc']:.3f} (DeLong P={row_c['delong_p_radscore_over_phys5']:.1e})"),
        (rc["p_full"], "#7c3aed", ":", f"轴C 2,212维全模态融合: AUC = {row_c['full_fusion_2212_auc']:.3f}"),
    ]:
        fpr, tpr, _ = roc_curve(rc["y_te"], sc)
        axc.plot(fpr, tpr, color=col, ls=ls, lw=2.2, label=lab)
    axc.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    axc.set_xlabel("1 - 特异度 (False Positive Rate)", fontsize=9.3, fontweight="bold")
    axc.set_ylabel("敏感度 (True Positive Rate)", fontsize=9.3, fontweight="bold")
    axc.set_title("C. LASSO纹理 Rad-Score 对纯物理床旁模型的显著增量贡献 (轴C 盲态时间外推 ROC)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    axc.legend(loc="lower right", fontsize=8.1, frameon=True)
    axc.grid(ls="--", alpha=0.28)
    axc.spines["top"].set_visible(False)
    axc.spines["right"].set_visible(False)

    # Panel D: Exact Radiomics Matrix Family Composition of Final L1-LASSO Non-Zero Features (2,212-dim Full Models)
    axd = fig.add_subplot(gs[1, 1])
    full_tags = [
        ("AxisA_S1_19_Full", "轴A: 呼衰+肺心 (S1_19 Full)"),
        ("AxisA_S1_20_Full", "轴A: 多器官失代偿 (S1_20 Full)"),
        ("AxisA_S1_14_Full", "轴A: 慢性II型呼衰 (J96.1 Full)"),
        ("AxisB_S1_08_Full", "轴B: 慢阻肺+房颤 (I48 Full)"),
        ("AxisC_S2_01_Full", "轴C: 纯J44 vs 纯J47 (S2_01 Full)"),
        ("AxisC_S2_04_Full", "轴C: 支扩+呼衰 (S2_04 Full)"),
    ]
    bucket_order = [
        ("LoG / 小波高阶纹理 (GLCM/GLRLM/GLSZM/GLDM)", "#ea580c"),
        ("原始归一化二阶纹理 (Orig-GLCM/GLRLM/GLSZM/GLDM/NGTDM)", "#f59e0b"),
        ("LoG / 小波一阶滤波密度", "#fb923c"),
        ("气道几何与AirQuant (Airway/Trachea)", "#0d9488"),
        ("肺血管与大血管几何 (PA/Ao/BV5)", "#dc2626"),
        ("四心腔3D形态组学 (Cardiac 3D Shape)", "#7c3aed"),
        ("肺气肿与原始一阶衰减密度", "#2563eb"),
    ]

    def _map_bucket(subfam: str) -> str:
        if subfam.startswith(("LoG-G", "LoG-N", "Wavelet-G", "Wavelet-N")):
            return bucket_order[0][0]
        if subfam.startswith("Orig-") and "纹理" in subfam:
            return bucket_order[1][0]
        if "FirstOrder 滤波" in subfam:
            return bucket_order[2][0]
        if "气道" in subfam or "AirQuant" in subfam:
            return bucket_order[3][0]
        if "血管" in subfam:
            return bucket_order[4][0]
        if "心腔" in subfam:
            return bucket_order[5][0]
        return bucket_order[6][0]

    yi = np.arange(len(full_tags))
    left = np.zeros(len(full_tags), dtype=float)
    counts_tot = []
    bucket_mats = {b[0]: np.zeros(len(full_tags), dtype=float) for b in bucket_order}
    for idx_t, (mtag, _mlab) in enumerate(full_tags):
        sub_l = lasso_all_df[lasso_all_df["model_tag"] == mtag]
        counts_tot.append(len(sub_l))
        denom = float(sub_l["abs_beta"].sum()) or 1.0
        b_series = sub_l["radiomics_subfamily"].map(_map_bucket)
        for bname, _bcol in bucket_order:
            bucket_mats[bname][idx_t] = 100.0 * float(sub_l.loc[b_series == bname, "abs_beta"].sum()) / denom

    for bname, bcol in bucket_order:
        vals = bucket_mats[bname]
        axd.barh(yi, vals, left=left, color=bcol, height=0.60, edgecolor="white", lw=0.8, label=bname)
        for i_r, v in enumerate(vals):
            if v >= 9.0:
                axd.text(left[i_r] + v / 2.0, yi[i_r], f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        left += vals

    axd.set_yticks(yi)
    axd.set_yticklabels([f"{mlab}\n(LASSO非零={cnt}项)" for (_, mlab), cnt in zip(full_tags, counts_tot)], fontsize=8.5, fontweight="bold")
    axd.set_xlim(0, 100)
    axd.set_xlabel("最终 L1-LASSO 模型非零特征 |β_LASSO| 权重占比 (%)", fontsize=9.2, fontweight="bold")
    axd.set_title("D. 最终 L1-LASSO 模型 (2,212维池) 非零特征中各纹理矩阵与解剖形态权重构成", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    axd.legend(loc="lower center", bbox_to_anchor=(0.48, -0.34), ncol=2, fontsize=7.9, frameon=True)
    axd.grid(axis="x", ls="--", alpha=0.25)
    axd.spines["top"].set_visible(False)
    axd.spines["right"].set_visible(False)

    fig.suptitle("高阶纹理组学 (GLCM/GLRLM/GLSZM/GLDM/NGTDM/LoG/Wavelet) 专项消融、Texture Rad-Score 增量与最终 LASSO 构成解析",
                 fontsize=14.0, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 可视化总图 2：最终 L1-LASSO 模型筛出的具体非零特征与精确回归系数 β 森林棒棒糖图
# --------------------------------------------------------------------------- #
def plot_fig2_final_lasso_exact_features(lasso_all_df: pd.DataFrame, out_path: Path):
    fig = plt.figure(figsize=(21.5, 14.0), dpi=240)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.58)

    panels = [
        (gs[0, 0], "AxisA_S1_19_Full", "A. 轴A 呼衰+肺心病 (S1_19, 2,212维池) 最终 L1-LASSO 非零特征 Top 15"),
        (gs[0, 1], "AxisB_S1_08_Full", "B. 轴B 慢阻肺+房颤 (S1_08, 2,212维池) 最终 L1-LASSO 全部非零特征"),
        (gs[1, 0], "AxisC_S2_01_Full", "C. 轴C 纯J44 vs 纯J47 (S2_01, 2,212维池) 最终 L1-LASSO 非零特征 Top 15"),
        (gs[1, 1], "AxisC_S2_04_Full", "D. 轴C 支扩合并呼吸衰竭 (S2_04, 2,212维池) 最终 L1-LASSO 非零特征 Top 15"),
    ]

    for spec, mtag, title in panels:
        ax = fig.add_subplot(spec)
        sub_all = lasso_all_df[lasso_all_df["model_tag"] == mtag].copy()
        n_tot = len(sub_all)
        sub = sub_all.head(15).iloc[::-1].copy()
        y_pos = np.arange(len(sub))
        betas = sub["beta_LASSO"].to_numpy(float)

        cols = []
        ylabs = []
        for _, r in sub.iterrows():
            if int(r["is_texture_or_filtered"]) == 1:
                cols.append("#ea580c")
                tag_p = f"[{r['radiomics_subfamily'].split(' ')[0]}]"
            elif int(r["is_airway"]) == 1:
                cols.append("#0d9488")
                tag_p = "[气道]"
            elif "心腔" in r["radiomics_subfamily"]:
                cols.append("#7c3aed")
                tag_p = "[心腔3D]"
            elif "血管" in r["radiomics_subfamily"]:
                cols.append("#dc2626")
                tag_p = "[肺血管]"
            else:
                cols.append("#2563eb")
                tag_p = "[实质密度]"
            ylabs.append(f"{tag_p} {_clean_short_label(r['cn_short'], 24)} ({int(r['cv_5fold_freq'])}/5折)")

        ax.hlines(y_pos, 0, betas, color=cols, lw=3.0, alpha=0.88)
        ax.scatter(betas, y_pos, color=cols, s=68, zorder=4, edgecolors="#0f172a", linewidths=0.6)
        ax.axvline(0, color="#0f172a", lw=1.1)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ylabs, fontsize=8.7, fontweight="bold")
        for tick, c in zip(ax.get_yticklabels(), cols):
            tick.set_color(c)

        lim = max(0.45, float(np.max(np.abs(betas))) * 1.28) if len(betas) else 1.0
        ax.set_xlim(-lim, lim)
        for yi, bval in zip(y_pos, betas):
            off = 0.025 * lim if bval >= 0 else -0.025 * lim
            ax.text(bval + off, yi, f"β={bval:+.3f}", va="center", ha="left" if bval >= 0 else "right",
                    fontsize=8.1, fontweight="bold", color="#0f172a")

        ax.set_xlabel("最终 L1-LASSO 标准化回归系数 β_LASSO (橙:高阶纹理 / 青:气道 / 红:血管 / 紫:心腔 / 蓝:肺气肿密度)",
                      fontsize=8.7, fontweight="bold")
        ax.set_title(f"{title} (共筛出 {n_tot} 项)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
        ax.grid(axis="x", ls="--", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("最终 L1-LASSO 模型从 2,212 维 100%归一化组学池中具体筛出的非零特征与精确回归系数清单",
                 fontsize=14.0, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="Fast re-plot from saved CSVs")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading 1,589 closed-loop 100%-normalized dataset...", flush=True)
    raw = load_or_build_dataset(rebuild=False)
    meta_all = raw["meta"]
    keep = meta_all["cohort"].isin(["2026-05", "2026-02", "2026-01"]).to_numpy()
    meta = meta_all.loc[keep].reset_index(drop=True)
    bio_cols = raw["set_bio_cols"]
    X_full_df, full_cols = load_100pct_normalized_full_matrix(meta, raw["X_df"].loc[keep].reset_index(drop=True), bio_cols)
    tasks_by_id = {t["task_id"]: {**t, "y": t["y"][keep]} for t in raw["tasks"]}
    coh = meta["cohort"].to_numpy(str)

    pure_tex_cols = [
        c for c in full_cols
        if any(k in c.lower() for k in ("_glcm_", "_glrlm_", "_glszm_", "_gldm_", "_ngtdm_"))
    ]
    X_bio = X_full_df[bio_cols].to_numpy(float)
    X_full = X_full_df[full_cols].to_numpy(float)

    print(f"      Feature pools ready: Set_Full={len(full_cols)} | Pure_2ndOrder_Texture={len(pure_tex_cols)} | Set_Bio={len(bio_cols)}", flush=True)

    if args.plot_only and (OUT_DIR / "final_lasso_nonzero_features_all_models.csv").exists():
        print("[2-3/4] --plot-only: Reloading saved LASSO & ablation CSVs and computing Axis C ROC curve...", flush=True)
        lasso_sum_df = pd.read_csv(OUT_DIR / "final_lasso_models_summary.csv")
        lasso_all_df = pd.read_csv(OUT_DIR / "final_lasso_nonzero_features_all_models.csv")
        ablation_df = pd.read_csv(OUT_DIR / "four_tier_texture_radscore_ablation.csv")
        # Quick single-split ROC for AxisC_S2_01 Panel C
        t_c = tasks_by_id["S2_01_PureCOPD_vs_PureBronchiectasis_05"]
        y_c = t_c["y"]
        ix05 = np.flatnonzero((coh == "2026-05") & np.isin(y_c, [0, 1]))
        order = np.argsort(meta.iloc[ix05]["patient_folder"].astype(str).to_numpy())
        half = len(order) // 2
        itr, ite = ix05[order[:half]], ix05[order[half:]]
        X_tx = X_full_df[pure_tex_cols].to_numpy(float)
        X_p5 = extract_scaled_matrix(X_full_df, NOMOGRAM_C5_PURE_PHYS_SPECS)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_rs = np.zeros(len(itr))
        for tr, va in skf.split(X_tx[itr], y_c[itr]):
            oof_rs[va], _ = predict_pure_lasso_radscore(fit_pure_lasso_radscore(X_tx[itr][tr], y_c[itr][tr], seed=SEED), X_tx[itr][va])
        fb_rad = fit_pure_lasso_radscore(X_tx[itr], y_c[itr], seed=SEED)
        rs_te, _ = predict_pure_lasso_radscore(fb_rad, X_tx[ite])
        p_tex = predict_calibrated_phenotyper(fit_calibrated_phenotyper(X_tx[itr], y_c[itr], screen_top80=True, seed=SEED), X_tx[ite])["SoftRank_Ensemble"]
        p_p5 = predict_bedside_5feat_nomogram(fit_bedside_5feat_nomogram(X_p5[itr], y_c[itr], seed=SEED), X_p5[ite])
        p_p5_rad = predict_bedside_5feat_nomogram(fit_bedside_5feat_nomogram(np.column_stack([X_p5[itr], oof_rs]), y_c[itr], seed=SEED), np.column_stack([X_p5[ite], rs_te]))
        p_full = predict_calibrated_phenotyper(fit_calibrated_phenotyper(X_full[itr], y_c[itr], screen_top80=True, seed=SEED), X_full[ite])["SoftRank_Ensemble"]
        roc_store = {"AxisC_S2_01": {"y_te": y_c[ite], "p_tex": p_tex, "p_p5": p_p5, "p_p5_rad": p_p5_rad, "p_full": p_full}}
    else:
        print("[2/4] Extracting EXACT final L1-LASSO non-zero features & coefficients across all flagship models...", flush=True)
        catalog_specs = [
            ("AxisA_S1_19_Full", "轴A: 呼衰+肺心病 (S1_19, 2,212维全池)", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", "Full"),
            ("AxisA_S1_19_Bio", "轴A: 呼衰+肺心病 (S1_19, 156维物理池)", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", "Bio"),
            ("AxisA_S1_20_Full", "轴A: 多器官失代偿 (S1_20, 2,212维全池)", "S1_20_COPD_MultiHit_2plus_CP_vs_Clean", "Full"),
            ("AxisA_S1_20_Bio", "轴A: 多器官失代偿 (S1_20, 156维物理池)", "S1_20_COPD_MultiHit_2plus_CP_vs_Clean", "Bio"),
            ("AxisA_S1_14_Full", "轴A: 慢性II型呼衰 (S1_14 J96.1, 2,212维全池)", "S1_14_COPD_J96_1_ChronicRespFail_vs_Clean", "Full"),
            ("AxisB_S1_08_Full", "轴B: 慢阻肺+房颤 (S1_08 I48, 2,212维全池)", "S1_08_COPD_I48_vs_CleanCardio", "Full"),
            ("AxisB_S1_08_Bio", "轴B: 慢阻肺+房颤 (S1_08 I48, 156维物理池)", "S1_08_COPD_I48_vs_CleanCardio", "Bio"),
            ("AxisC_S2_01_Full", "轴C: 纯J44 vs 纯J47 (S2_01, 2,212维全池)", "S2_01_PureCOPD_vs_PureBronchiectasis_05", "Full"),
            ("AxisC_S2_01_Bio", "轴C: 纯J44 vs 纯J47 (S2_01, 156维物理池)", "S2_01_PureCOPD_vs_PureBronchiectasis_05", "Bio"),
            ("AxisC_S2_04_Full", "轴C: 支扩合并呼吸衰竭 (S2_04, 2,212维全池)", "S2_04_J47_with_J96_RespFailure_vs_CleanJ47", "Full"),
        ]

        summaries = []
        nz_dfs = []
        for mtag, mtitle, tid, fset in catalog_specs:
            t = tasks_by_id[tid]
            y_all = t["y"]
            Xm = X_full if fset == "Full" else X_bio
            cols = full_cols if fset == "Full" else bio_cols
            if t["scope"] == "Scope1_COPD":
                ix_d = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
                ix_e = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
                s_dict, df_nz = extract_final_lasso_catalog_for_task(
                    mtag, mtitle, Xm[ix_d], y_all[ix_d], Xm[ix_e], y_all[ix_e], cols, do_screen=(fset == "Full")
                )
            else:
                ix05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
                order = np.argsort(meta.iloc[ix05]["patient_folder"].astype(str).to_numpy())
                half = len(order) // 2
                ix_early, ix_late = ix05[order[:half]], ix05[order[half:]]
                s_dict, df_nz = extract_final_lasso_catalog_for_task(
                    mtag, mtitle, Xm[ix05], y_all[ix05], Xm[ix_late], y_all[ix_late], cols, do_screen=(fset == "Full")
                )
                bt_t = fit_calibrated_phenotyper(Xm[ix_early], y_all[ix_early], screen_top80=(fset == "Full"), seed=SEED)
                pr_t = predict_calibrated_phenotyper(bt_t, Xm[ix_late])
                s_dict["lasso_ext_auc"] = safe_auc(y_all[ix_late], pr_t["L1_LASSO"])
                s_dict["ensemble_ext_auc"] = safe_auc(y_all[ix_late], pr_t["SoftRank_Ensemble"])
            summaries.append(s_dict)
            nz_dfs.append(df_nz)
            print(
                f"      [{mtag:17s}] C={s_dict['optimal_C']:<5} | Non-Zero={s_dict['n_nonzero_lasso']:2d} "
                f"(Tex/Filt={s_dict['n_texture_nonzero']:2d} [{s_dict['texture_abs_beta_share_pct']:.1f}% |β|], Airway={s_dict['n_airway_nonzero']:2d}) | "
                f"LASSO CV={s_dict['lasso_cv05_auc']:.4f}, Ext={s_dict['lasso_ext_auc']:.4f}",
                flush=True,
            )

        lasso_sum_df = pd.DataFrame(summaries)
        lasso_all_df = pd.concat(nz_dfs, ignore_index=True)
        lasso_sum_df.to_csv(OUT_DIR / "final_lasso_models_summary.csv", index=False, encoding="utf-8-sig")
        lasso_all_df.to_csv(OUT_DIR / "final_lasso_nonzero_features_all_models.csv", index=False, encoding="utf-8-sig")

        print("[3/4] Running 4-tier Texture Ablation & out-of-fold L1-LASSO Texture Rad-Score fusion...", flush=True)
        ablation_df, radscore_df, roc_store = run_four_tier_texture_ablation_and_radscore_fusion(
            meta, X_full_df, bio_cols, full_cols, pure_tex_cols, tasks_by_id
        )
        ablation_df.to_csv(OUT_DIR / "four_tier_texture_radscore_ablation.csv", index=False, encoding="utf-8-sig")
        radscore_df.to_csv(OUT_DIR / "pure_texture_lasso_radscore_formulas.csv", index=False, encoding="utf-8-sig")

        for _, r in ablation_df.iterrows():
            print(
                f"      [{r['tag']:11s}] PureTex(1425)={r['pure_texture_1425_ensemble_auc']:.4f} | Bio(156)={r['macro_bio_156_auc']:.4f} | "
                f"Phys5={r['phys5_only_auc']:.4f} -> Phys5+RadScore={r['phys5_plus_texture_radscore_auc']:.4f} "
                f"(Δ={r['delta_radscore_gain_over_phys5']:+.4f}, DeLong p={r['delong_p_radscore_over_phys5']:.2e}) | Full(2212)={r['full_fusion_2212_auc']:.4f}",
                flush=True,
            )

    print("[4/4] Rendering 2 master figures (Texture Ablation + Rad-Score ROC & Exact LASSO Coefficient Forest)...", flush=True)
    fig1 = OUT_DIR / "fig_texture_ablation_and_radscore_fusion.png"
    fig2 = OUT_DIR / "fig_final_lasso_nonzero_coefficients_forest.png"
    plot_fig1_texture_ablation_and_radscore(ablation_df, X_full_df, meta, tasks_by_id, lasso_all_df, roc_store, fig1)
    plot_fig2_final_lasso_exact_features(lasso_all_df, fig2)

    (OUT_DIR / "lasso_and_texture_summary.json").write_text(
        json.dumps({
            "lasso_models_summary": lasso_sum_df.to_dict(orient="records"),
            "four_tier_texture_ablation": ablation_df.to_dict(orient="records"),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nALL DONE! Outputs saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
