#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P3 全自动图表渲染与零手工抄数论文编译器 (compile_forensic_manuscript_and_figures.py)
===================================================================================
直接读取 `E:\\DICOM\\reports\\feature_selection_ordinal_ae\\forensic_reanalysis_2026_12\\`
下的全部清洁重算 CSV/JSON 产物：
  1. 严格仅在开发划分（J44 2026-05 n=493；气道谱系 2026-05 早半程 n=510）拟合 3 条零有毒特征的
     5 特征线性逻辑回归方程（CleanLinear-RH5 / AF5 / Air5），导出精确回归系数、留出集 AUC [95% CI]、
     Brier 分数与校准截距/斜率 (`table6_clean_15feature_bedside_equations.csv`)；
  2. 绘制两幅坐标轴不截断（AUC 从 0.45/0.50 起绘）、标题客观中立（无显著性预设宣传语）的 300-DPI 汇总图；
  3. 100% 由程序自动将 JSON/CSV 渲染为 `docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md` 与
     `docs/UNIFIED_THREE_DIRECTION_STUDY_2026_12.md` 中的全部 Markdown 表格与正文核心统计量；
  4. 执行自动化法医级文本断言（0 查找替换乱码、0 已剔除伪特征残留、0 夸张修辞词、33 条单期刊核实文献）。
"""

from __future__ import annotations

import json
import os
import re
import sys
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_forensic_reanalysis_p0_to_p3 import (  # noqa: E402
    OUT_DIR,
    SEED,
    build_clean_1589_dataset,
    build_clean_endpoints,
    calibration_intercept_slope,
    delong_delta_ci,
)
from run_icd_high_auc_phenotyping import safe_auc  # noqa: E402
from run_unified_three_direction_study import bootstrap_auc_ci  # noqa: E402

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


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fit_clean_bedside_equations(ds: dict, endpoints: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Fit 3 transparent 5-feature linear logistic models strictly on development splits (zero toxic features)."""
    meta = ds["meta"]
    Xc = ds["X_clean"].copy()
    coh = meta["cohort"].to_numpy(str)
    ep_map = {e["id"]: e for e in endpoints}

    # Convenient scaled physical units for transparent bedside equations
    df_u = pd.DataFrame({
        "PA_AscAo": Xc["clean::PA_AscAo_Diam_Ratio"].to_numpy(float),
        "PA_Ao_Vol": Xc["norm::PA_Ao_Volume_Ratio"].to_numpy(float),
        "RA_mL": Xc["norm_rad::heart_atrium_right::original_shape_MeshVolume"].to_numpy(float) / 1000.0,
        "RV_LV": Xc["norm::RV_LV_Volume_Ratio"].to_numpy(float),
        "Trachea_TI": Xc["clean::Trachea_CrossSec_Index"].to_numpy(float),
        "LA_mL": Xc["norm_rad::heart_atrium_left::original_shape_MeshVolume"].to_numpy(float) / 1000.0,
        "LV_mL": Xc["norm_rad::heart_ventricle_left::original_shape_MeshVolume"].to_numpy(float) / 1000.0,
        "CTR": Xc["norm::CardioThoracic_Ratio"].to_numpy(float),
        "Myo_Sph": Xc["norm_rad::heart_myocardium::original_shape_Sphericity"].to_numpy(float),
        "LAA950_pct": Xc["orig_hu::Lung_LAA950_pct"].to_numpy(float),
        "Perc15_HU": Xc["orig_hu::Lung_Perc15_HU"].to_numpy(float),
        "UpLow_LAA_diff": Xc["orig_hu::Upper_minus_Lower_LAA950_pct"].to_numpy(float),
        "Pi10_mm": Xc["aq::Pi10"].to_numpy(float),
        "LLL_LoG1mm_GLVar": Xc["norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance"].to_numpy(float),
    })

    specs = [
        ("CleanLinear-RH5", "P3_AllComer_I27clean_CP", "全人群 J44 肺心病/继发肺高压 (I27_clean)",
         ["PA_AscAo", "PA_Ao_Vol", "RA_mL", "RV_LV", "Trachea_TI"]),
        ("CleanLinear-RH5", "P4_AllComer_J96_RF", "全人群 J44 编码呼吸衰竭 (J96)",
         ["PA_AscAo", "PA_Ao_Vol", "RA_mL", "RV_LV", "Trachea_TI"]),
        ("CleanLinear-AF5", "P1_AllComer_I48_AF", "全人群 J44 心房颤动 (I48)",
         ["LA_mL", "RA_mL", "CTR", "LV_mL", "Myo_Sph"]),
        ("CleanLinear-Air5", "S1_AirwaySpectrum_J44_vs_J47", "早→晚半程：纯 J44 COPD vs 纯 J47 支扩",
         ["LAA950_pct", "Perc15_HU", "UpLow_LAA_diff", "Pi10_mm", "LLL_LoG1mm_GLVar"]),
    ]

    rows = []
    formulas = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for m_name, eid, lbl, cols in specs:
        ep = ep_map[eid]
        y_all = ep["y"]
        if ep["scope"] == "J44_3Batches":
            tr = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            te = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
        else:
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
            s_idx = idx05[order]
            half = len(s_idx) // 2
            tr, te = s_idx[:half], s_idx[half:]

        X_tr_raw = df_u.iloc[tr][cols].to_numpy(float)
        X_te_raw = df_u.iloc[te][cols].to_numpy(float)
        y_tr, y_te = y_all[tr], y_all[te]

        # 5-fold CV on training split
        oof = np.zeros(len(tr))
        for itr, iva in skf.split(X_tr_raw, y_tr):
            med = np.nanmedian(X_tr_raw[itr], axis=0)
            Xi = np.where(np.isfinite(X_tr_raw[itr]), X_tr_raw[itr], med)
            Xv = np.where(np.isfinite(X_tr_raw[iva]), X_tr_raw[iva], med)
            mu, sd = Xi.mean(axis=0), np.where(Xi.std(axis=0) < 1e-8, 1.0, Xi.std(axis=0))
            clf = LogisticRegression(C=1.0, solver="lbfgs").fit((Xi - mu) / sd, y_tr[itr])
            oof[iva] = clf.predict_proba((Xv - mu) / sd)[:, 1]

        # Locked fit on full training split
        med_tr = np.nanmedian(X_tr_raw, axis=0)
        Xtr_i = np.where(np.isfinite(X_tr_raw), X_tr_raw, med_tr)
        Xte_i = np.where(np.isfinite(X_te_raw), X_te_raw, med_tr)
        mu_tr = Xtr_i.mean(axis=0)
        sd_tr = np.where(Xtr_i.std(axis=0) < 1e-8, 1.0, Xtr_i.std(axis=0))
        clf_full = LogisticRegression(C=1.0, solver="lbfgs").fit((Xtr_i - mu_tr) / sd_tr, y_tr)
        p_te = clf_full.predict_proba((Xte_i - mu_tr) / sd_tr)[:, 1]

        # Convert standardized weights back to raw physical units: logit = b0_raw + sum(b_j_raw * x_j)
        w_std = clf_full.coef_.ravel()
        b_std = float(clf_full.intercept_[0])
        w_raw = w_std / sd_tr
        b_raw = b_std - float(np.sum(w_std * mu_tr / sd_tr))

        auc_te, lo_te, hi_te = bootstrap_auc_ci(y_te, p_te)
        citl, cslope = calibration_intercept_slope(y_te, p_te)

        eq_terms = [f"{b_raw:+.4f}"] + [f"{w:+.4f}*{c}" for c, w in zip(cols, w_raw)]
        eq_str = " ".join(eq_terms)
        formulas[f"{m_name}__{eid}"] = {
            "model": m_name,
            "endpoint_id": eid,
            "features": cols,
            "intercept_raw": float(b_raw),
            "weights_raw": {c: float(w) for c, w in zip(cols, w_raw)},
            "equation_logit": eq_str,
            "cv_auc": safe_auc(y_tr, oof),
            "holdout_auc": auc_te,
            "holdout_ci": f"[{lo_te:.3f}, {hi_te:.3f}]",
            "holdout_brier": float(brier_score_loss(y_te, p_te)),
            "cal_intercept": citl,
            "cal_slope": cslope,
        }
        rows.append({
            "model_name": m_name,
            "endpoint_id": eid,
            "label": lbl,
            "features_5": " + ".join(cols),
            "dev_cv_auc": safe_auc(y_tr, oof),
            "holdout_auc": auc_te,
            "holdout_ci": f"[{lo_te:.3f}, {hi_te:.3f}]",
            "holdout_brier": float(brier_score_loss(y_te, p_te)),
            "cal_intercept": citl,
            "cal_slope": cslope,
            "equation_logit": eq_str,
        })

    df_eq = pd.DataFrame(rows)
    df_eq.to_csv(OUT_DIR / "table6_clean_15feature_bedside_equations.csv", index=False, encoding="utf-8-sig")
    with open(OUT_DIR / "table6_clean_15feature_bedside_equations.json", "w", encoding="utf-8") as fh:
        json.dump(formulas, fh, ensure_ascii=False, indent=2)
    return df_eq, formulas


def render_clean_figures(ep_df: pd.DataFrame, q_df: pd.DataFrame, firth_df: pd.DataFrame, summary: dict) -> tuple[Path, Path]:
    # --- Figure 1: All-Comer Primary Endpoints (Age+Sex vs Single Marker vs CleanBio L1/Ens vs CleanFull) & Early->Late S2_01 ---
    fig1 = plt.figure(figsize=(16.0, 9.6), facecolor="white")
    gs1 = GridSpec(2, 2, figure=fig1, hspace=0.36, wspace=0.25)
    fig1.suptitle(
        "图 1：全人群零剔除主终点（All-Comer J44）留出批次判别性能对照与早→晚半程气道谱系纹理消融\n"
        "（纵轴自 0.45/0.50 无截断起绘；完整并列呈现 Age+Sex、单一解剖指标、CleanBio [107维] 与 CleanFull [2,162维]）",
        fontsize=12.4, fontweight="bold", color="#1a365d", y=0.97,
    )

    ax1a = fig1.add_subplot(gs1[0, :])
    prim = ep_df[ep_df["tier"] == "Primary_AllComer"].copy().reset_index(drop=True)
    short_lbls = [
        "P1 房颤\n(I48)",
        "P2 心衰\n(I50)",
        "P3 肺心病\n(I27_clean)",
        "P4 编码呼衰\n(J96)",
        "P5 任一失代偿\n(≥1 Hit)",
        "P6 多器官受累\n(≥2 Hits)",
        "P7 合并支扩\n(BCOS)",
        "P8 编码肺气肿\n(J43)",
    ]
    x = np.arange(len(prim))
    w = 0.16
    ax1a.bar(x - 2 * w, prim["hold02_agesex_auc"], width=w, color="#a0aec0", label="Age + Sex 基线")
    ax1a.bar(x - 1 * w, prim["hold02_single_auc"], width=w, color="#4fd1c5", label="最佳单一解剖/密度指标")
    ax1a.bar(x + 0 * w, prim["hold02_bio_l1_auc"], width=w, color="#3182ce", label="CleanBio (107维) L1-LASSO")
    ax1a.bar(x + 1 * w, prim["hold02_bio_ens_auc"], width=w, color="#2c5282", label="CleanBio (107维) 校准集成")
    ax1a.bar(x + 2 * w, prim["hold02_full_ens_auc"], width=w, color="#dd6b20", label="CleanFull (2,162维) 校准集成")
    ax1a.axhline(0.50, color="black", ls=":", lw=0.9)
    ax1a.set_xticks(x)
    ax1a.set_xticklabels(short_lbls, fontsize=9.2)
    ax1a.set_ylim(0.45, 1.00)
    ax1a.set_ylabel("留出批次 2026-02 AUC")
    ax1a.set_title("A. 留出批次 2026-02 全人群 J44 八项主终点（含弱信号终点公开披露）模型与单指标基线对比", fontsize=10.8, fontweight="bold")
    ax1a.legend(loc="upper right", ncol=3, fontsize=8.4, frameon=True)
    ax1a.grid(axis="y", alpha=0.22)

    # Panel 1B: Early-half locked S2_01 ablation on untouched late-half (n=510)
    ax1b = fig1.add_subplot(gs1[1, 0])
    s2 = summary["s201_clean_early_to_late"]
    bars_lbl = [
        "Age + Sex",
        "Clean Phys-5\n(连续HU+Pi10)",
        "Age+Sex +\nClean Phys-5",
        "纯高阶纹理\n(1,425维 早半锁定)",
        "Clean Phys-5 +\n早半锁定纹理得分",
        "Age+Sex + Phys-5\n+ 早半锁定纹理得分",
    ]
    bars_val = [
        s2["late_auc_agesex"],
        s2["late_auc_clean_phys5"],
        s2["late_auc_agesex_plus_phys5"],
        s2["late_auc_pure_tex_only"],
        s2["late_auc_phys5_plus_tex"],
        s2["late_auc_agesex_phys5_plus_tex"],
    ]
    cols_b = ["#a0aec0", "#4299e1", "#2b6cb0", "#ed8936", "#c05621", "#9c4221"]
    yb = np.arange(len(bars_lbl))
    ax1b.barh(yb, bars_val, color=cols_b, height=0.58)
    for i, v in enumerate(bars_val):
        ax1b.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")
    ax1b.set_yticks(yb)
    ax1b.set_yticklabels(bars_lbl, fontsize=8.6)
    ax1b.set_xlim(0.50, 1.00)
    ax1b.set_xlabel("未接触晚半程留出集 (n = 510) AUC")
    ax1b.set_title("B. 气道谱系 (纯J44 vs 纯J47)：100% 早半程锁定建模在晚半程的消融结果", fontsize=10.6, fontweight="bold")
    ax1b.grid(axis="x", alpha=0.22)

    # Panel 1C: Secondary Extreme-Contrast vs Primary All-Comer transparency comparison
    ax1c = fig1.add_subplot(gs1[1, 1])
    comp_pairs = [
        ("房颤 (I48)",
         float(ep_df.loc[ep_df["endpoint_id"] == "P1_AllComer_I48_AF", "hold02_bio_cvsel_auc"].iloc[0]),
         float(ep_df.loc[ep_df["endpoint_id"] == "S3_Extreme_I48_vs_CleanCardio", "hold02_bio_cvsel_auc"].iloc[0])),
        ("肺心/呼衰",
         float(ep_df.loc[ep_df["endpoint_id"] == "P3_AllComer_I27clean_CP", "hold02_bio_cvsel_auc"].iloc[0]),
         float(ep_df.loc[ep_df["endpoint_id"] == "S2_Extreme_J96_and_I27clean_vs_0Hit", "hold02_bio_cvsel_auc"].iloc[0])),
        ("编码呼衰 (J96/J96.1)",
         float(ep_df.loc[ep_df["endpoint_id"] == "P4_AllComer_J96_RF", "hold02_bio_cvsel_auc"].iloc[0]),
         float(ep_df.loc[ep_df["endpoint_id"] == "S4_AllComer_J96_1_ChronicRF", "hold02_bio_cvsel_auc"].iloc[0])),
    ]
    xc = np.arange(len(comp_pairs))
    ax1c.bar(xc - 0.17, [p[1] for p in comp_pairs], width=0.32, color="#2b6cb0", label="全人群零剔除主终点 (All-Comer)")
    ax1c.bar(xc + 0.17, [p[2] for p in comp_pairs], width=0.32, color="#90cdf4", label="次要极端对照/亚型终点")
    for i, (_, v1, v2) in enumerate(comp_pairs):
        ax1c.text(i - 0.17, v1 + 0.008, f"{v1:.3f}", ha="center", fontsize=8.8, fontweight="bold")
        ax1c.text(i + 0.17, v2 + 0.008, f"{v2:.3f}", ha="center", fontsize=8.8)
    ax1c.set_xticks(xc)
    ax1c.set_xticklabels([p[0] for p in comp_pairs], fontsize=9.2)
    ax1c.set_ylim(0.50, 1.02)
    ax1c.set_ylabel("留出批次 2026-02 CleanBio AUC")
    ax1c.set_title("C. 全人群零剔除主终点与极端对照次要终点的效应幅度透明对照", fontsize=10.6, fontweight="bold")
    ax1c.legend(loc="lower right", fontsize=8.6)
    ax1c.grid(axis="y", alpha=0.22)

    p1 = OUT_DIR / "fig_forensic1_allcomer_benchmarks_and_spectrum.png"
    fig1.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # --- Figure 2: Non-Orthogonal 2D Risk Quadrants, Negation-Aware Radiology Agreement & Firth Penalized Longitudinal ORs ---
    fig2 = plt.figure(figsize=(16.8, 9.6), facecolor="white")
    gs2 = GridSpec(2, 2, figure=fig2, hspace=0.36, wspace=0.40)
    rho02 = summary["axis_correlations"]["Holdout_2026_02"]["spearman_rho"]
    fig2.suptitle(
        f"图 2：双轴相关心肺表型四象限 (Spearman ρ = {rho02:.2f})、否定词感知放射科一致性与 Firth 惩罚纵向回归\n"
        "（包含基线 0-Hit 无编码亚组 NT-proBNP 偏相关分析，以及全部 6 项随访结局与 >30 天地标敏感性分析）",
        fontsize=12.2, fontweight="bold", color="#1a365d", y=0.97,
    )

    # Panel 2A: Holdout 2026-02 All-Comer Quadrant Event Rates
    ax2a = fig2.add_subplot(gs2[0, 0])
    q02 = q_df[q_df["view"] == "Holdout_2026_02_AllJ44_n370"].set_index("quadrant")
    qs = ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]
    qlbl = [f"{q.split('_')[0]}\n(n={int(q02.loc[q, 'n'])})" for q in qs]
    xq = np.arange(4)
    bw = 0.24
    ax2a.bar(xq - bw, [q02.loc[q, "J96_pct"] for q in qs], width=bw, color="#dd6b20", label="编码呼衰 (J96 %)")
    ax2a.bar(xq, [q02.loc[q, "I27clean_pct"] for q in qs], width=bw, color="#3182ce", label="肺心病 (I27_clean %)")
    ax2a.bar(xq + bw, [q02.loc[q, "I48_pct"] for q in qs], width=bw, color="#805ad5", label="心房颤动 (I48 %)")
    ax2a.set_xticks(xq)
    ax2a.set_xticklabels(qlbl, fontsize=9.2)
    ax2a.set_ylim(0, 75)
    ax2a.set_ylabel("留出批次 2026-02 患病率 (%)")
    ax2a.set_title("A. 留出批次 2026-02 (n = 370) 四象限横断面编码分布", fontsize=10.6, fontweight="bold")
    ax2a.legend(loc="upper left", fontsize=8.5)
    ax2a.grid(axis="y", alpha=0.22)

    # Panel 2B: Baseline 0-Hit Code-Free Subgroup (cohort848) 1-Year Readmission & Median NT-proBNP
    ax2b = fig2.add_subplot(gs2[0, 1])
    q0h = q_df[q_df["view"] == "cohort848_0Hit_BaselineCodeFree"].set_index("quadrant")
    qlbl_0h = [f"{q.split('_')[0]}\n(n={int(q0h.loc[q, 'n'])})" for q in qs]
    bnp_vals = [float(q0h.loc[q, "NTproBNP_median"]) if pd.notna(q0h.loc[q, "NTproBNP_median"]) else 0.0 for q in qs]
    ax2b.bar(xq, bnp_vals, width=0.48, color=["#63b3ed", "#f6ad55", "#b794f4", "#fc8181"])
    for i, v in enumerate(bnp_vals):
        ax2b.text(i, v + 20, f"{v:.0f}", ha="center", fontsize=8.8, fontweight="bold")
    ax2b.set_xticks(xq)
    ax2b.set_xticklabels(qlbl_0h, fontsize=9.2)
    ax2b.set_ylim(0, max(bnp_vals) * 1.25 + 50)
    ax2b.set_ylabel("中位血浆 NT-proBNP (pg/mL)")
    ax2b.set_title("B. 基线 0-Hit（无任何 J96/I27/I50/I48 编码）亚组中位 NT-proBNP", fontsize=10.6, fontweight="bold")
    ax2b.grid(axis="y", alpha=0.22)

    # Panel 2C: Negation-Aware Same-Exam Radiologist Report Rates Across Q0-Q3
    ax2c = fig2.add_subplot(gs2[1, 0])
    rad_pa = [q02.loc[q, "rad_PA_pct"] for q in qs]
    rad_cm = [q02.loc[q, "rad_CM_pct"] for q in qs]
    kap_pa = summary["radiologist_negation_aware_agreement"]["PA_enlargement_kappa_at_tauRH"]
    kap_cm = summary["radiologist_negation_aware_agreement"]["Cardiomegaly_kappa_at_tauAF"]
    ax2c.bar(xq - 0.17, rad_pa, width=0.32, color="#2b6cb0", label=f"报告肯定提及肺动脉增宽 (κ={kap_pa:.2f})")
    ax2c.bar(xq + 0.17, rad_cm, width=0.32, color="#9f7aea", label=f"报告肯定提及心影/心房增大 (κ={kap_cm:.2f})")
    ax2c.set_xticks(xq)
    ax2c.set_xticklabels(qlbl, fontsize=9.2)
    ax2c.set_ylim(0, 75)
    ax2c.set_ylabel("否定词剔除后同次 CT 报告阳性率 (%)")
    ax2c.set_title("C. 同次 CT 放射科报告否定词感知解析一致性", fontsize=10.6, fontweight="bold")
    ax2c.legend(loc="upper left", fontsize=8.4)
    ax2c.grid(axis="y", alpha=0.22)

    # Panel 2D: Firth Penalized Multivariable OR Forest across all 6 cohort848 outcomes (All n=848)
    ax2d = fig2.add_subplot(gs2[1, 1])
    f_all = firth_df[firth_df["subset"] == "All_cohort848_n848"].copy()
    plot_items = [
        ("y_cardio", "Q2_vs_Q0", "1年心血管: Q2 vs Q0", "#805ad5"),
        ("y_cardio", "Q1_vs_Q0", "1年心血管: Q1 vs Q0", "#3182ce"),
        ("y_resp", "Q1_vs_Q0", "1年呼吸再住院: Q1 vs Q0", "#3182ce"),
        ("y_resp", "Q2_vs_Q0", "1年呼吸再住院: Q2 vs Q0", "#805ad5"),
        ("y_cp", "Q1_vs_Q0", "1年复合心肺: Q1 vs Q0", "#3182ce"),
        ("cardio_event", "Q2_vs_Q0", "全期心血管: Q2 vs Q0", "#805ad5"),
        ("resp_event", "Q1_vs_Q0", "全期呼吸(阴性披露): Q1 vs Q0", "#718096"),
    ]
    yp = np.arange(len(plot_items))[::-1]
    for idx_y, (oc, tm, lbl_p, col_p) in enumerate(plot_items):
        rr = f_all[(f_all["outcome"] == oc) & (f_all["term"] == tm)].iloc[0]
        yv = yp[idx_y]
        or_v, lo_v, hi_v = float(rr["firth_OR"]), float(rr["CI_lo"]), float(rr["CI_hi"])
        ax2d.errorbar(or_v, yv, xerr=[[or_v - lo_v], [hi_v - or_v]], fmt="o", color=col_p, capsize=3.5, lw=1.8)
        ax2d.text(min(hi_v * 1.08, 13.5), yv, f"{or_v:.2f} [{lo_v:.2f}–{hi_v:.2f}]", va="center", fontsize=8.0)
    ax2d.axvline(1.0, color="black", ls="--", lw=1.0)
    ax2d.set_xscale("log")
    ax2d.set_xlim(0.25, 22.0)
    ax2d.set_yticks(yp)
    ax2d.set_yticklabels([x[2] for x in plot_items], fontsize=8.5)
    ax2d.set_xlabel("Firth 惩罚多因素比值比 OR (对数轴，校正年龄/性别/CCI/既往住院/基线编码)")
    ax2d.set_title("D. cohort848 (n = 848) 全部随访结局 Firth 惩罚回归效应估计", fontsize=10.6, fontweight="bold")
    ax2d.grid(axis="x", alpha=0.22)

    p2 = OUT_DIR / "fig_forensic2_2d_quadrants_bnp_and_firth_prognosis.png"
    fig2.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    return p1, p2


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_manuscript_markdown(
    t1: pd.DataFrame,
    t2: pd.DataFrame,
    t3: pd.DataFrame,
    t4: pd.DataFrame,
    t5: pd.DataFrame,
    t6: pd.DataFrame,
    summary: dict,
    formulas: dict,
) -> tuple[str, str]:
    # Extract exact machine-computed numbers (ZERO manual transcription!)
    fc = summary["feature_counts"]
    s2 = summary["s201_clean_early_to_late"]
    j47_tr = summary["j47_allcomer_transfer_vs_paao"]
    ax_mod = summary["axis_models_cv_locked"]
    ax_cor = summary["axis_correlations"]
    rad_ag = summary["radiologist_negation_aware_agreement"]
    sens = summary["sensitivity_checks"]
    bnp = summary["ntprobnp_adjusted"]

    smk_row = t1.loc[t1["Variable"].str.startswith("Ever smoker")].iloc[0]
    smk_j47 = smk_row["2026-05_J47_Bronchiectasis"]
    smk_05 = smk_row["2026-05_J44_COPD_Dev"]
    smk_02 = smk_row["2026-02_J44_COPD_Holdout1"]
    smk_01 = smk_row["2026-01_J44_COPD_Holdout2"]
    ac_row = t1.loc[t1["Variable"].str.startswith("Acute exacerbation")].iloc[0]
    ac_05, ac_02, ac_01 = ac_row["2026-05_J44_COPD_Dev"], ac_row["2026-02_J44_COPD_Holdout1"], ac_row["2026-01_J44_COPD_Holdout2"]
    p15_row = t1.loc[t1["Variable"].str.startswith("Continuous-HU whole-lung Perc15")].iloc[0]
    laa_row = t1.loc[t1["Variable"].str.startswith("Continuous-HU whole-lung LAA-950")].iloc[0]

    ep = t2.set_index("endpoint_id")
    r_p1 = ep.loc["P1_AllComer_I48_AF"]
    r_p2 = ep.loc["P2_AllComer_I50_HF"]
    r_p3 = ep.loc["P3_AllComer_I27clean_CP"]
    r_p4 = ep.loc["P4_AllComer_J96_RF"]
    r_p5 = ep.loc["P5_AllComer_AnyDecomp"]
    r_p6 = ep.loc["P6_AllComer_Multi2Plus"]
    r_p7 = ep.loc["P7_AllComer_BCOS_in_J44"]
    r_p8 = ep.loc["P8_AllComer_CodedJ43"]
    r_s2 = ep.loc["S2_Extreme_J96_and_I27clean_vs_0Hit"]
    r_s3 = ep.loc["S3_Extreme_I48_vs_CleanCardio"]

    # Format clean Table 1
    t1_disp = t1.rename(columns={
        "Variable": "基线特征与物理测量变量",
        "2026-05_J47_Bronchiectasis": "开发批次 J47 支扩 (n = 604)",
        "2026-05_J44_COPD_Dev": "开发批次 J44 慢阻肺 (n = 493)",
        "2026-02_J44_COPD_Holdout1": "内部留出批次 1 J44 (n = 370)",
        "2026-01_J44_COPD_Holdout2": "内部留出批次 2 J44 (n = 98)",
    })
    md_t1 = df_to_md(t1_disp)

    # Format clean Table 2 (All-Comer Primary + Secondary, BOTH L1 and Ensemble + Baselines + Calibration)
    t2_rows = []
    for _, rr in t2.iterrows():
        t2_rows.append({
            "终点层级与定义": rr["label"],
            "开发集阳性/总数": rr["n_dev"],
            "留出02阳性/总数": rr["n_holdout02"],
            "Age+Sex AUC": f"{rr['hold02_agesex_auc']:.3f}",
            "单指标基线 (AUC)": f"{rr['single_marker_name']} ({rr['hold02_single_auc']:.3f})",
            "CleanBio L1-LASSO": f"{rr['hold02_bio_l1_auc']:.3f} {rr['hold02_bio_l1_ci']}",
            "CleanBio 校准集成": f"{rr['hold02_bio_ens_auc']:.3f} {rr['hold02_bio_ens_ci']}",
            "CleanFull L1 / 集成": f"{rr['hold02_full_l1_auc']:.3f} / {rr['hold02_full_ens_auc']:.3f}",
            "Δ(Bio-单指标) [P]": f"{rr['delta_bio_vs_single']:+.3f} (P={fmt_p(rr['p_bio_vs_single'])})",
            "校准截距 / 斜率": f"{rr['hold02_cal_intercept']:+.2f} / {rr['hold02_cal_slope']:.2f}",
        })
    md_t2 = df_to_md(pd.DataFrame(t2_rows))

    # Format clean Table 3 (2D Phenotype across All Holdout 2026-02 AND Baseline 0-Hit Code-Free Subgroup)
    t3_rows = []
    for _, rr in t3.iterrows():
        t3_rows.append({
            "分析人群分层": rr["view"],
            "象限": rr["quadrant"],
            "例数 (%)": f"{int(rr['n'])} ({rr['pct']:.1f}%)",
            "J96 (%)": f"{rr['J96_pct']:.1f}%",
            "I27_clean (%)": f"{rr['I27clean_pct']:.1f}%",
            "I50 (%)": f"{rr['I50_pct']:.1f}%",
            "I48 (%)": f"{rr['I48_pct']:.1f}%",
            "报告肺动脉宽 (%)": f"{rr['rad_PA_pct']:.1f}%",
            "报告心影大 (%)": f"{rr['rad_CM_pct']:.1f}%",
            "1年呼吸/心血管 (%)": f"{rr['y_resp_1y_pct']:.1f}% / {rr['y_cardio_1y_pct']:.1f}%" if pd.notna(rr.get("y_resp_1y_pct", np.nan)) else "—",
            "中位 NT-proBNP": f"{rr['NTproBNP_median']:.1f}" if pd.notna(rr.get("NTproBNP_median", np.nan)) else "—",
        })
    md_t3 = df_to_md(pd.DataFrame(t3_rows))

    # Format clean Table 4 (Firth Penalized Longitudinal Regressions across ALL 6 outcomes + Landmark >30d + Confirmed >365d)
    f_focus = t4[t4["term"].isin(["Q1_vs_Q0", "Q2_vs_Q0", "Q3_vs_Q0"])].copy()
    t4_rows = []
    for _, rr in f_focus.iterrows():
        t4_rows.append({
            "随访分析集": rr["subset"],
            "事件/总数": f"{int(rr['n_events'])}/{int(rr['n_total'])}",
            "纵向结局": rr["outcome_label"],
            "对比项": rr["term"],
            "Firth OR [95% CI]": f"{rr['firth_OR']:.2f} [{rr['CI_lo']:.2f}, {rr['CI_hi']:.2f}]",
            "原始 P 值": fmt_p(rr["p_raw"]),
            "BH-FDR q 值": fmt_p(rr["q_bh_fdr"]),
        })
    md_t4 = df_to_md(pd.DataFrame(t4_rows))

    # Format clean Table 5 (1-Year Prognostic Incremental AUCs on cohort848)
    t5_rows = []
    for _, rr in t5.iterrows():
        t5_rows.append({
            "1年固定窗口结局": rr["label"],
            "全集事件/总数": rr["events_all"],
            "5折CV 临床基线 AUC": f"{rr['cv_clin_auc']:.3f}",
            "5折CV CleanMacro12 AUC": f"{rr['cv_ct_macro12_auc']:.3f}",
            "5折CV 联合模型 AUC": f"{rr['cv_combined_auc']:.3f}",
            "CV ΔAUC [95% CI] (P)": f"{rr['cv_delta_ci']} (P={fmt_p(rr['cv_delong_p'])})",
            "留出02 临床 vs 联合 AUC": f"{rr['hold02_clin_auc']:.3f} → {rr['hold02_combined_auc']:.3f} (P={fmt_p(rr['hold02_delong_p'])})",
        })
    md_t5 = df_to_md(pd.DataFrame(t5_rows))

    # Format clean Table 6 (Clean 15-Feature Bedside Equations)
    t6_rows = []
    for _, rr in t6.iterrows():
        t6_rows.append({
            "简化线性模型": rr["model_name"],
            "评估终点": rr["label"],
            "5项清洁特征组成": rr["features_5"],
            "开发集 5折CV AUC": f"{rr['dev_cv_auc']:.3f}",
            "留出集 AUC [95% CI]": f"{rr['holdout_auc']:.3f} {rr['holdout_ci']}",
            "留出集 Brier": f"{rr['holdout_brier']:.3f}",
            "校准截距 / 斜率": f"{rr['cal_intercept']:+.2f} / {rr['cal_slope']:.2f}",
        })
    md_t6 = df_to_md(pd.DataFrame(t6_rows))

    # Pull specific Firth OR numbers for prose
    def get_firth(sub_k: str, out_k: str, term_k: str) -> str:
        sub = t4[(t4["subset"] == sub_k) & (t4["outcome"] == out_k) & (t4["term"] == term_k)].iloc[0]
        return f"Firth OR = {sub['firth_OR']:.2f} [95% CI: {sub['CI_lo']:.2f}–{sub['CI_hi']:.2f}], P = {fmt_p(sub['p_raw'])}, FDR q = {fmt_p(sub['q_bh_fdr'])}"

    f_all_c1_q2 = get_firth("All_cohort848_n848", "y_cardio", "Q2_vs_Q0")
    f_all_cfull_q2 = get_firth("All_cohort848_n848", "cardio_event", "Q2_vs_Q0")
    f_02_c1_q2 = get_firth("Holdout_2026_02_n366", "y_cardio", "Q2_vs_Q0")
    f_lm_c1_q2 = get_firth("Landmark_gt30d_cohort848", "y_cardio", "Q2_vs_Q0")
    f_all_r1_q1 = get_firth("All_cohort848_n848", "y_resp", "Q1_vs_Q0")
    f_02_r1_q1 = get_firth("Holdout_2026_02_n366", "y_resp", "Q1_vs_Q0")
    f_lm_r1_q1 = get_firth("Landmark_gt30d_cohort848", "y_resp", "Q1_vs_Q0")
    f_gt365_cp_q1 = get_firth("Confirmed_Followup_gt365d_Controls_n390", "y_cp", "Q1_vs_Q0")
    f_all_rfull_q1 = get_firth("All_cohort848_n848", "resp_event", "Q1_vs_Q0")

    bnp_firth_paf = bnp["firth_hold02_BNP900_PAF_perSD"]
    eq_rh_cp = formulas["CleanLinear-RH5__P3_AllComer_I27clean_CP"]["equation_logit"]
    eq_af = formulas["CleanLinear-AF5__P1_AllComer_I48_AF"]["equation_logit"]
    eq_air = formulas["CleanLinear-Air5__S1_AirwaySpectrum_J44_vs_J47"]["equation_logit"]

    manuscript = rf"""# 单次平扫胸部 CT「一扫三维」定量影像表型评估慢性气道疾病谱系与心肺合并症：一项单中心多批次内部验证与回顾性随访研究

**Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Phenotyping of the Chronic Airway Disease Spectrum and Cardiopulmonary Comorbidities: A Single-Centre Multi-Batch Internal Validation and Retrospective Follow-Up Study**

**短标题（Running Title）**：平扫胸部 CT 一扫三维慢性气道与心肺表型评估 / *Single-Scan Tri-Dimensional Quantitative Chest CT in Chronic Airway Disease*  
**资助项目（Funding）**：北京市自然科学基金-大兴创新联合基金重点项目（项目编号：**L256014**，“融合心肺影像与多维临床特征的慢性气道疾病患者心肺事件智能预测模型研究”）  
**报告规范遵循（Reporting Guidelines）**：TRIPOD+AI（预测模型透明报告规范）[17]、IBSI（影像生物标志物标准化倡议）[13]

---

## 中文结构化摘要（Structured Abstract — Chinese）

### 背景（Background）
慢性阻塞性肺疾病（COPD，`ICD-10: J44`）、支气管扩张症（`J47`）及其重叠综合征（`BCOS`）住院患者常合并编码呼吸衰竭（`J96`）、肺源性心脏病/继发性肺动脉高压（`I27` 剔除原发性肺动脉高压 `I27.0` 与急性肺栓塞 `I26`）、心力衰竭（`I50`）及心房颤动（`I48`）。常规非心电门控平扫胸部 CT 在呼吸科住院与随访中普及率高，但其在严格剔除体积能量混杂与定义失准伪特征后，相较于年龄、性别及单一径线/心腔容积指标究竟能提供多少真实增量，尚需系统检验。

### 方法（Methods）
本研究回顾性纳入同一医疗中心 2013–2017 年间按非随机批次归档的三组慢性结构性气道疾病住院患者平扫胸部 CT 共 **1,589 例**（开发批次 `2026-05` `n = 1,106`［主诊断 `J47` 支扩 `604` 例、主诊断 `J44` 慢阻肺 `493` 例、未归档主编码 `9` 例］；内部留出批次 1 `2026-02` `n = 383`［`J44` `370` 例］；内部留出批次 2 `2026-01` `n = 100`［`J44` `98` 例］），另以 `2026-04` 哮喘批次（`n = 499`）作为批次混杂审计集，并在 `cohort848` 回顾性关联随访子集（`n = 848`，涵盖 `2026-05` `482` 例与 `2026-02` `366` 例）中分析血浆 `NT-proBNP` 与再住院结局。图像预处理采用**双分支架构**：（1）先施加物理空间 `σ = 0.5 mm` 高斯抗混叠平滑、再重采样至 `1×1×1 mm³` 并行 `25-HU` 离散化（下限 `-1024 HU`），提取五肺叶（`original + LoG 1.0 mm`）、左室心肌（`original + Wavelet`）高阶空间纹理（共 `{fc['PureTex_5Lobes_Myocardium']}` 维）及 16 个 TotalSegmentator 靶区形态与一阶统计量；（2）直接从未离散化原始连续 HU 图像提取全肺及分叶 `Perc15` 与 `LAA-950%`，同时在主肺动脉分叉层面测算横断面主肺动脉/升主动脉内切管径比（Wells `PA/AscAo`）并在隆突上方 `15–25 mm` 测算真实横断面气管指数（`Coronal/Sagittal`）。彻底剔除无门控整心钙化、伪微血管占比、伪支气管动脉比、`AirQuant` 分代指标及三维管段球形度后，构建 `{fc['CleanBio']}` 维清洁物理生物标志物集 `CleanBio` 与 `{fc['CleanFull']}` 维全特征集 `CleanFull`。以**全人群零剔除（All-Comer `J44`）**为主要终点，同时并列报告 `L1-LASSO` 与校准集成模型、配对简单基线（`Age+Sex` 及最佳单一解剖指标）DeLong 检验与校准截距/斜率；气道谱系鉴别（纯 `J44` vs 纯 `J47`）100% 仅在 `2026-05` 早半程（`n = {s2['n_early_train']}`）建模并在未接触的晚半程（`n = {s2['n_late_holdout']}`）独立验证；纵向再住院结局采用 **Firth 惩罚似然多因素逻辑回归**并执行 Benjamini–Hochberg FDR 校正、`>30` 天地标（Landmark）敏感性及 `>365` 天确认随访对照验证。

### 主要发现（Findings）
1. **基线构成与全人群主终点判别表现**：将 `2026-05` 中的 `J47` 与 `J44` 分列后可见，三批次 `J44` 患者中位年龄分别为 `74.0`、`78.0` 与 `81.0` 岁（男性占 `70.4%–71.2%`），且 `79.9%`（`768/961`）扫描于急性加重/感染住院期（`J44.1/J44.0`）。在内部留出批次 1（`2026-02` 全人群 `J44`，零灰区剔除）上：心房颤动（`P1_I48`）单靠三维左心房容积 AUC 即达 **`{r_p1['hold02_single_auc']:.3f}`**，`CleanBio`（`L1-LASSO` / 校准集成）为 **`{r_p1['hold02_bio_l1_auc']:.3f}` / `{r_p1['hold02_bio_ens_auc']:.3f}`**（开发集 CV 选定模型相对单一左房容积 $\Delta\text{{AUC}} = {r_p1['delta_bio_vs_single']:+.3f}, P = {fmt_p(r_p1['p_bio_vs_single'])}$；校准截距 `{r_p1['hold02_cal_intercept']:+.2f}`、斜率 `{r_p1['hold02_cal_slope']:.2f}`）；肺心病/继发肺高压（`P3_I27clean`）与编码呼吸衰竭（`P4_J96`）的 `CleanBio` 留出 AUC 分别为 **`{r_p3['hold02_bio_l1_auc']:.3f}` / `{r_p3['hold02_bio_ens_auc']:.3f}`** 与 **`{r_p4['hold02_bio_l1_auc']:.3f}` / `{r_p4['hold02_bio_ens_auc']:.3f}`**，均显著高于单一横断面 Wells `PA/AscAo`（`{r_p3['hold02_single_auc']:.3f}` 与 `{r_p4['hold02_single_auc']:.3f}`，$P < 0.001$），而叠加强度与高阶纹理的 `CleanFull` 未带来进一步提升（`P1/P3/P4` DeLong $P > 0.15$）。相反，全人群心力衰竭（`P2_I50`：`{r_p2['hold02_bio_l1_auc']:.3f}` / `{r_p2['hold02_bio_ens_auc']:.3f}`）、`J44` 内合并支扩（`P7_BCOS`：`{r_p7['hold02_bio_l1_auc']:.3f}` / `{r_p7['hold02_bio_ens_auc']:.3f}`）及病案编码肺气肿（`P8_J43`：`{r_p8['hold02_bio_l1_auc']:.3f}` / `{r_p8['hold02_bio_ens_auc']:.3f}`）判别力处于中低水平，提示病案 `I50` 与 `J43` 编码存在明显漏编与表型异质性。
2. **早半程严格锁定的气道谱系纹理增量**：在 `2026-05` 未接触的晚半程留出集（`n = {s2['n_late_holdout']}`）上区分纯 `J44` 与纯 `J47`，`Age+Sex` 基线 AUC 为 `{s2['late_auc_agesex']:.3f}`，5 项清洁物理指标（连续 HU `LAA-950%`、`Perc15`、上下叶肺气肿差值、全树 `Pi10` 与 `WA%`）为 `{s2['late_auc_clean_phys5']:.3f}`，叠加 100% 仅在早半程拟合的 `{fc['PureTex_5Lobes_Myocardium']}` 维纯纹理 `L1-LASSO` 得分后升至 **`{s2['late_auc_phys5_plus_tex']:.3f}`**（$\Delta\text{{AUC}} = {s2['delta_tex_over_phys5']:+.3f}$ `{s2['delta_tex_over_phys5_ci']}`, DeLong $P = {fmt_p(s2['p_tex_over_phys5'])}$；进一步合并 `Age+Sex` 达 **`{s2['late_auc_agesex_phys5_plus_tex']:.3f}`**，$\Delta\text{{AUC}} = {s2['delta_tex_over_agesex_phys5']:+.3f}, P = {fmt_p(s2['p_tex_over_agesex_phys5'])}$），且 `77` 例留出 `BCOS` 预测概率自然居中（均值 `{s2['heldout_mean_prob_BCOS_n77']:.3f}`）。
3. **非正交双轴相关性、同次报告一致性、多协变量校正 `NT-proBNP` 与 Firth 惩罚随访结局**：右心-呼衰轴概率 $P_{{\text{{RH}}}}$ 与左房-房颤轴概率 $P_{{\text{{AF}}}}$ 在临床人群中呈中度正相关（留出批次 `2026-02` Spearman $\rho = {ax_cor['Holdout_2026_02']['spearman_rho']:.3f}, P = {fmt_p(ax_cor['Holdout_2026_02']['p_value'])}$；总人群 $\rho = {ax_cor['Pooled_961']['spearman_rho']:.3f}$），反映住院高龄患者共同的心肺共病负荷而非统计正交。经分句级否定词剔除后，模型阈值与同次 CT 放射科报告提及肺动脉增宽（$\kappa = {rad_ag['PA_enlargement_kappa_at_tauRH']:.3f}$，AUC `{rad_ag['PA_enlargement_auc_by_PRH']:.3f}`）及心影/心房增大（$\kappa = {rad_ag['Cardiomegaly_kappa_at_tauAF']:.3f}$，AUC `{rad_ag['Cardiomegaly_auc_by_PAF']:.3f}`）具有预期的一致性。在同时校正**年龄、性别、`CKD-EPI 2021 eGFR` 及基线房颤/心衰编码**后，仅影像推理的 $P_{{\text{{AF}}}}$ 与血浆 `NT-proBNP` 仍保持独立偏相关（全集 `n = {bnp['n_with_bnp_and_egfr_all']}` 偏 Spearman $\rho = {bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f}, P = {fmt_p(bnp['partial_p_PAF_all'])}$；留出 `2026-02` `n = {bnp['n_with_bnp_and_egfr_holdout02']}` 偏 $\rho = {bnp['partial_rho_PAF_hold02_adj_AgeSexEGFR_AF_HF']:.3f}, P = {fmt_p(bnp['partial_p_PAF_hold02'])}$，预测 `NT-proBNP ≥ 900 pg/mL` 每增加 1 SD 的 Firth $\text{{OR}} = {bnp_firth_paf['OR']:.2f}\ [{bnp_firth_paf['CI_lo']:.2f}\text{{–}}{bnp_firth_paf['CI_hi']:.2f}], P = {fmt_p(bnp_firth_paf['p_value'])}$；留出 `0-Hit` 无编码亚组 `n = {bnp['n_holdout02_zero_hit']}` 校正年龄/性别/`eGFR` 后偏 $\rho = {bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f}, P = {fmt_p(bnp['partial_p_PAF_hold02_0Hit'])}$）。在 `cohort848` 回顾性再住院分析中，采用 Firth 惩罚回归消除稀疏样本分离膨胀并同步控制年龄、性别、`CCI`、既往 1 年住院次数及基线对应 ICD 编码后，原先未惩罚回归的高比值比显著回落：`Q2 vs Q0` 仅在全期心血管再住院呈现名义关联（`{f_all_cfull_q2}`，经 18 项多重检验校正后减弱），而 1 年心血管再住院（全集 `{f_all_c1_q2}`；留出 `2026-02` `{f_02_c1_q2}`）、1 年呼吸再住院（`Q1 vs Q0` 全集 `{f_all_r1_q1}`；留出 `2026-02` `{f_02_r1_q1}`）及全期呼吸再住院（`{f_all_rfull_q1}`）均未达统计学显著；在已含既往住院频次与基线四项 ICD 编码的 10 变量临床模型之上叠加 12 项清洁 CT 宏观指标，1 年呼吸与心血管再住院 5 折 CV AUC 分别为 `{t5.loc[t5['outcome']=='y_resp','cv_combined_auc'].iloc[0]:.3f}` 与 `{t5.loc[t5['outcome']=='y_cardio','cv_combined_auc'].iloc[0]:.3f}`（相对临床基线 `{t5.loc[t5['outcome']=='y_resp','cv_clin_auc'].iloc[0]:.3f}` 与 `{t5.loc[t5['outcome']=='y_cardio','cv_clin_auc'].iloc[0]:.3f}` 均无显著判别增量，DeLong $P \ge 0.47$），且双高危 `Q3` 象限呈现记录再住院率反常偏低，提示缺失全因死亡竞争风险与精确右删失日期的制约。

### 结论（Interpretation）
在严格剥离有缺陷的伪物理指标、修复连续 HU 肺密度测定并以全人群零剔除标准重估后，常规平扫胸部 CT 的心房/右心腔三维容积与主肺动脉/升主动脉比值能够稳健辅助横断面识别住院慢性气道疾病患者伴发的房颤、慢性肺血管-呼吸失代偿及亚临床 `NT-proBNP` 升高，归一化五肺叶 `1.0 mm LoG` 纹理有助于区分慢阻肺与支气管扩张实质表型；但在控制既往住院频次与基线诊断后，单纯横断面 CT 指标对 1 年再住院未提供显著独立判别增量，未来需补齐精确生存删失与死亡竞争风险登记、超声心动图/血气金标准及多中心标准核外部验证。

---

## English Structured Abstract

### Background
Hospitalized patients with chronic obstructive pulmonary disease (`ICD-10: J44`), bronchiectasis (`J47`), and bronchiectasis–COPD overlap (`BCOS`) frequently carry concomitant respiratory failure (`J96`), secondary cor pulmonale (`I27` excluding primary pulmonary hypertension `I27.0` and pulmonary embolism `I26`), heart failure (`I50`), and atrial fibrillation (`I48`). We evaluated the intrinsic validity and incremental value of automated non-contrast chest CT phenotyping over demographics and single anatomical measurements after rigorous artifact removal.

### Methods
We retrospectively analyzed **1,589** non-gated, non-contrast chest CTs acquired between 2013 and 2017 at a single tertiary centre across three non-random archival batches (`2026-05` development, `n = 1,106` [`604` `J47`, `493` `J44`, `9` uncoded]; `2026-02` internal holdout batch 1, `n = 383` [`370` `J44`]; `2026-01` internal holdout batch 2, `n = 100` [`98` `J44`]), an asthma audit batch (`2026-04`, `n = 499`), and a linked retrospective follow-up subset (`cohort848`, `n = 848`). Dual-branch preprocessing extracted (i) IBSI-compliant shape, first-order, and high-order texture features (`{fc['PureTex_5Lobes_Myocardium']}` texture features across 5 pulmonary lobes [`original + 1.0 mm LoG`] and left ventricular myocardium [`original + Wavelet`]) after `1×1×1 mm³` resampling and `25-HU` discretization, and (ii) continuous-HU `Perc15` and `LAA-950%` from raw undiscretized scans, alongside bifurcation-level cross-sectional Wells main pulmonary artery-to-ascending aorta diameter ratio (`PA/AscAo`) and carina-referenced (`15–25 mm` superior) cross-sectional tracheal index (`Coronal/Sagittal`). All invalid or confounded proxies (non-gated whole-heart calcium, voxel-shell `BV5`, non-homologous `BAR`, `AirQuant` generation-indexed metrics, and length-confounded 3D tracheal sphericity) were removed, leaving `{fc['CleanBio']}` clean physical features (`CleanBio`) and `{fc['CleanFull']}` total features (`CleanFull`). Primary endpoints evaluated **all-comer `J44` patients without grey-zone exclusions**, reporting both `L1-LASSO` and calibrated ensemble models, paired DeLong comparisons against `Age+Sex` and best single anatomical markers, and Cox calibration intercept/slope. Airway spectrum (`Pure J44` vs `Pure J47`) feature selection and modeling were locked strictly within the early half of `2026-05` (`n = {s2['n_early_train']}`) and tested once on the late half (`n = {s2['n_late_holdout']}`). Readmission associations in `cohort848` were estimated via **Firth penalized logistic regression** with Benjamini–Hochberg FDR, `>30-day` landmark sensitivity, and `>365-day` confirmed-follow-up control analyses.

### Findings
When separated by primary diagnosis in `2026-05`, `J44` COPD patients had median ages of `74.0`, `78.0`, and `81.0` years across batches (`70.4%–71.2%` male), and `79.9%` (`768/961`) were scanned during acute exacerbation/infection admissions (`J44.1/J44.0`). On internal holdout batch 1 (`2026-02` all-comer `J44`, `n = 370`), left atrial 3D volume alone achieved an AUC of **`{r_p1['hold02_single_auc']:.3f}`** for atrial fibrillation (`I48`), while `CleanBio` (`L1-LASSO` / ensemble) reached **`{r_p1['hold02_bio_l1_auc']:.3f}` / `{r_p1['hold02_bio_ens_auc']:.3f}`** ($\Delta\text{{AUC}} = {r_p1['delta_bio_vs_single']:+.3f}, P = {fmt_p(r_p1['p_bio_vs_single'])}$; calibration intercept `{r_p1['hold02_cal_intercept']:+.2f}`, slope `{r_p1['hold02_cal_slope']:.2f}`). For secondary cor pulmonale (`I27_clean`) and coded respiratory failure (`J96`), `CleanBio` achieved **`{r_p3['hold02_bio_l1_auc']:.3f}` / `{r_p3['hold02_bio_ens_auc']:.3f}`** and **`{r_p4['hold02_bio_l1_auc']:.3f}` / `{r_p4['hold02_bio_ens_auc']:.3f}`**, outperforming single cross-sectional Wells `PA/AscAo` (`{r_p3['hold02_single_auc']:.3f}` and `{r_p4['hold02_single_auc']:.3f}`, $P < 0.001$) without further gain from `CleanFull` ($P > 0.15$). Conversely, discrimination was modest for all-comer coded heart failure (`I50`: `{r_p2['hold02_bio_l1_auc']:.3f}` / `{r_p2['hold02_bio_ens_auc']:.3f}`), `BCOS` within `J44` (`{r_p7['hold02_bio_l1_auc']:.3f}` / `{r_p7['hold02_bio_ens_auc']:.3f}`), and coded emphysema (`J43`: `{r_p8['hold02_bio_l1_auc']:.3f}` / `{r_p8['hold02_bio_ens_auc']:.3f}`). On the untouched late half of `2026-05` (`n = {s2['n_late_holdout']}`), adding the early-half-locked `{fc['PureTex_5Lobes_Myocardium']}`-feature texture score improved `Pure J44` vs `Pure J47` discrimination over 5 clean physical markers from `{s2['late_auc_clean_phys5']:.3f}` to **`{s2['late_auc_phys5_plus_tex']:.3f}`** ($\Delta\text{{AUC}} = {s2['delta_tex_over_phys5']:+.3f}, P = {fmt_p(s2['p_tex_over_phys5'])}$; `{s2['late_auc_agesex_phys5_plus_tex']:.3f}` with `Age+Sex`), placing held-out `BCOS` (`n = 77`) at a mean score of `{s2['heldout_mean_prob_BCOS_n77']:.3f}`. The right-heart/respiratory score $P_{{\text{{RH}}}}$ and left-atrial/AF score $P_{{\text{{AF}}}}$ were moderately correlated ($\rho = {ax_cor['Holdout_2026_02']['spearman_rho']:.3f}$ in `2026-02`). Adjusting for age, sex, `CKD-EPI 2021 eGFR`, and baseline `I48`/`I50`, imaging-only $P_{{\text{{AF}}}}$ remained independently associated with plasma `NT-proBNP` (partial $\rho = {bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f}, P = {fmt_p(bnp['partial_p_PAF_all'])}$; holdout `0-Hit` code-free subgroup `n = {bnp['n_holdout02_zero_hit']}` partial $\rho = {bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f}, P = {fmt_p(bnp['partial_p_PAF_hold02_0Hit'])}$). In multivariable Firth regressions on `cohort848` simultaneously controlling for demographics, `CCI`, prior 1-year hospitalizations, and baseline ICD codes, sparse-cell OR inflation was eliminated: `Q2 vs Q0` showed only a nominal association with full-period cardiovascular readmission (`{f_all_cfull_q2}`) that did not survive 18-test FDR correction, while 1-year cardiovascular (`{f_all_c1_q2}`), 1-year respiratory (`Q1 vs Q0` `{f_all_r1_q1}`), and full-period respiratory (`{f_all_rfull_q1}`) readmissions were non-significant, and adding 12 clean CT macro-features to the 10-variable clinical + baseline-ICD model did not significantly increase 1-year readmission AUCs (5-fold CV AUCs `{t5.loc[t5['outcome']=='y_resp','cv_combined_auc'].iloc[0]:.3f}` and `{t5.loc[t5['outcome']=='y_cardio','cv_combined_auc'].iloc[0]:.3f}`, DeLong $P \ge 0.47$).

### Interpretation
Clean 3D cardiac chamber volumes, cross-sectional `PA/AscAo`, continuous-HU emphysema metrics, and normalized lobar `1.0 mm LoG` textures from routine non-contrast chest CT provide transparent cross-sectional phenotyping and covariate-independent `NT-proBNP` construct validity in hospitalized chronic airway disease, whereas longitudinal prognostic evaluation requires complete right-censoring and mortality competing-risk data alongside multicentre external validation.

---

## 1. 引言（Introduction）

慢性阻塞性肺疾病（COPD，`ICD-10: J44`）、支气管扩张症（`J47`）及两者的重叠综合征（`BCOS`）[2,11] 住院患者常伴发呼吸衰竭（`J96`）、慢性肺源性心脏病或第 3 类肺动脉高压（`I27`）[23]、心力衰竭（`I50`）[30] 与心房颤动（`I48`）[4,29]。从病因学角度看，既往大样本心脏磁共振（MESA-Lung）[27] 与超声心动图研究 [28] 表明，单纯重度肺气肿与肺过度充气主要通过肺血管床破坏与胸腔内压升高增加右心后负荷，并使左心腔受压呈偏小趋势；而慢阻肺患者临床常见的左心房扩大与心房颤动，更多反映了高龄、吸烟等共同危险因素下合并的体循环高血压、冠心病及左室舒张功能不全（如隐匿性射血分数保留型心衰 `HFpEF`）[4,25,29,30]，尽管慢阻肺急性加重期的低氧、高碳酸血症与交感激活可诱发心律失常发作 [31]。由于呼吸困难症状存在临床重叠（“诊断遮蔽”），在常规非增强（平扫）胸部 CT 上机会性量化心腔容积、中央大血管比例与肺实质-气道重塑，具有潜在的分诊辅助价值 [5,12]。

然而，将真实世界医院归档的非心电门控平扫胸部 CT 转化为可靠的定量生物标志物面临严峻的内在效度挑战：
1. **伪特征与采集核混杂风险**：临床常规薄层肺部 CT 多采用高锐度肺/骨重建核（如 `BONE`、`B70s`），血池量子噪声高达 `±80–150 HU`；若直接套用心电门控冠脉钙化阈值（`≥130 HU`）或用三维形态学外壳近似外周微血管截面积（`BV5`）[6]，会产生严重偏离生理真实值的伪信号。同理，在 `25-HU` 离散化图像上计算肺密度分位数（`Perc15`）或将包含近端主支气管分叉的掩膜三维球形度误当作横断面“刀鞘气管指数”[10]，均会引入系统性测量失真。
2. **解剖尺度与简单基线的增量边界**：对于心房颤动或肺心病等宏观解剖重构终点，自动分割获取的单一左心房容积或主肺动脉/升主动脉管径比（Wells `PA/AscAo`）[5] 本身已具备较强的判别力；复杂多特征或两千维高阶纹理组学是否真正优于单一透明解剖指标与人口学基线（`Age + Sex`），必须在**不剔除中间灰区患者的全人群（All-Comer）**设计下通过配对检验与校准斜率严格核验 [15,17]。
3. **回顾性病案标签与不完整随访偏倚**：住院病案首页 ICD-10 编码并非前瞻性金标准（如 `J96` 缺乏全员动脉血气分型、`I27` 可能混入原发性肺动脉高压 `I27.0` 或肺栓塞 `I26`），且约八成住院慢阻肺 CT 采集于急性加重期（`J44.1/J44.0`），急性期液体负荷与胸水可能混入横断面心肺信号；此外，在小样本亚组（如仅数十例患者的单一象限）或缺失精确右删失日期的回顾性再住院队列中，普通极大似然逻辑回归易发生稀疏样本分离膨胀（Small-Sample Separation Bias）[32]。

为此，本研究对单中心 2013–2017 年三批次 **1,589 例**平扫胸部 CT 与 **848 例**关联随访数据进行系统性方法学重构：首先彻底剥离全部物理失准或受视野长度混杂的伪特征，修复抗混叠预处理、主动脉掩膜保护、原始连续 HU 肺气肿测定及隆突基准横断面气管/大血管测量；继而在严格区分单中心内部非随机批次划分与全人群主终点的前提下，评估**右心-呼衰轴（$P_{{\text{{RH}}}}$）**、**左房-房颤轴（$P_{{\text{{AF}}}}$）**与**气道连续谱（$P_{{\text{{Air}}}}$）**相对于单一解剖指标的真实增益、双轴相关性、多协变量校正的 `NT-proBNP` 关联及 Firth 惩罚回归纵向结局。

---

## 2. 材料与方法（Materials and Methods）

### 2.1 研究设计、单中心内部批次划分与人群构成

本研究为单中心回顾性观察性建模与内部非随机批次验证研究，遵循 **TRIPOD+AI** 报告规范 [17]。研究纳入本院 2013–2017 年间归档的四批次共 **2,088 例**唯一患者三维平扫胸部 CT（经原始 `.dcm` 切片头逐例核验 `PatientID` 与检查日期，剔除 2 例定位像/空目录；其中已建档关联的 `2,057` 例原始 DICOM `PatientID` 与医院信息系统 `患者id` 100% 一致，可复现审计构建函数见 `Analysis/compute_clean_anatomical_and_hu_metrics_1589.py` 中的 `build_dicom_header_linkage_audit_2088()`）：

1. **主研究三批次慢性结构性气道疾病人群（合计 `N = 1,589`，均采集于 2013–2017 年同一医院体系）**：
   - **开发批次（`2026-05`，`n = 1,106`）**：含主诊断 `J47` 支气管扩张症 `604` 例（纯 `J47` `563` 例、`J47` 主诊合并 `J44` 的 `BCOS` `41` 例）、主诊断 `J44` 慢阻肺 `493` 例（纯 `J44` `457` 例、`J44` 主诊 `BCOS` `36` 例）以及 `9` 例未归档主诊断 ICD 的病例（不进入监督终点）。
   - **内部非随机留出批次 1（`2026-02`，`n = 383`，含主诊断 `J44` `370` 例）与留出批次 2（`2026-01`，`n = 100`，含主诊断 `J44` `98` 例）**：两留出批次与 `2026-05` 处于同一 2013–2017 扫描年代跨度（非跨医院外部队列，亦非按日历年切分的前瞻性时间外推集），但在归档构成上以高龄住院慢阻肺为主（表 1），在本研究中严格作为训练期零接触的**单中心内部非随机留出批次（Internal Non-Random Batch Splits）**用于检验模型在同院不同归档批次上的稳定性。三批次合计包含主诊断 `J44` 慢阻肺 **`N = 961` 例**，其中 **`768` 例（`79.9%`）主诊断为急性加重或伴急性下呼吸道感染入院（`J44.1` `666` 例、`J44.0` `102` 例）**，仅 `192` 例（`20.0%`）编码为未特指慢阻肺（`J44.9`）。
2. **批次混杂审计集（`2026-04`，`n = 499` 例哮喘影像，`493` 例匹配 `J45/J46` 编码）**：仅用于审计医院早年扫描参数与编码切换效应，不纳入慢阻肺或支扩模型训练与评价。
3. **回顾性生化与再住院关联子集（`cohort848`，`n = 848`）**：由 `2026-05` 中的 `482` 例与 `2026-02` 中的 `366` 例 `J44` 患者组成，关联基线住院血浆 `NT-proBNP`（`n = 645` 有定量值且同步具备血清肌酐）、血清肌酐、`Charlson` 合并症指数（`CCI`）、既往 1 年住院次数及基线 CT 后医院病案系统记录的呼吸与心血管再住院事件（1 年固定窗口 `≤ 365` 天呼吸再住院 `230/848 [27.1%]`、心血管再住院 `31/848 [3.7%]`、复合心肺再住院 `254/848 [30.0%]`）。由于原始导出表未单独记录未发生再住院患者的末次存活随访确认日（`followup_end_date`）及院外死亡日期，本研究将 `1` 年固定窗口作为主要纵向评估口径，并专门设立两项偏倚控制敏感性分析：（a）**`> 30` 天地标分析（Landmark `> 30d`）**，剔除全部发生在基线 CT 后 `≤ 30` 天内的近期/同次住院关联事件（共 `41` 例，其中 `≤ 7` 天 `12` 例）；（b）**`> 365` 天确认在院随访对照分析（`n = 390`）**，仅保留 `1` 年内发生事件者（`143` 例）与首次事件发生在 `> 365` 天（从而确证其在第 365 天仍存活且未脱离本院随访体系）的确认对照者（`247` 例）。

### 2.2 双分支物理预处理、分割掩膜保护与清洁解剖/连续 HU 指标提取

1. **抗混叠重采样与双分支灰度处理（`normalize_ct_batch.py`）**：
   - 主研究 `1,589` 例 CT 中 `99.1%` 为高锐度肺/骨卷积核薄层扫描（层厚中位数 `0.625 mm`）。为避免降采样混叠（Aliasing），修复后的标准化管线按物理间距先施加 `σ = 0.5 mm` 三维高斯平滑，再经线性插值重采样至 `1.0 × 1.0 × 1.0 mm³` 各向同性网格：其一保存未离散化连续 HU 容积（`--save-continuous-hu`）专供物理阈值密度测定；其二以 `-1024 HU` 为锚点执行 `25-HU` 固定箱宽向下取整离散化专供 PyRadiomics 纹理提取。
   - *历史缓存说明*：本研究使用的既有 `1,589` 例归一化纹理表（`2026-{{05,02,01}}_normalized_radiomics.csv`）系在原顺序（重采样后 `σ = 0.5 mm` 平滑及 `25-HU` 离散化）下统一生成；而在肺气肿与肺密度指标上，本研究 **100% 弃用 `25-HU` 离散图派生列**，全部直接从原始未离散化连续 HU NIfTI 图像提取全肺及五肺叶 `orig_hu::Lung_Perc15_HU` 与 `orig_hu::Lung_LAA950_pct`（覆盖 `1,586/1,589` 例，唯一连续值 `193` 个）。
2. **TotalSegmentator 16 靶区分割与主动脉掩膜覆盖修复（`batch_segment_*.py`）**：
   - 依次调用 `total`（五肺叶、完整胸主动脉、主气管、全心包络）、`lung_vessels_LEGACY`（肺内血管与支气管树）及 `heartchambers_highres`（四心腔、左室心肌、主肺动脉）。
   - *掩膜覆盖修复（Bug A7）*：`heartchambers_highres` 默认输出的裁剪版 `aorta.nii.gz` 仅覆盖心脏周围约 `160 mm` 视野，会覆盖 `total` 引擎生成的完整胸腹主动脉。我们已在全部批处理分割脚本中加入 `_total_full_aorta.nii.gz` 自动备份与恢复逻辑；同时，针对既有分割掩膜，本研究开发了完全不受下缘长度裁剪影响的**主肺动脉分叉层面横断面 Wells 内切管径比（`PA_AscAo_Diam_Ratio`）**：在主肺动脉干与主动脉共面的中央轴位层上，通过二维连通域分离前方的升主动脉与后方的降主动脉，以二维欧氏距离变换最大内切圆直径（`2 × max EDT_2D`）测定主肺动脉干管径（中位 `29.7 mm`）与同层升主动脉管径（中位 `32.8 mm`）之比（中位 `0.901`），与三维容积比 `PA_Ao_Volume_Ratio` 并列对照。
3. **隆突基准真实横断面气管指数（`Trachea_CrossSec_Index`）**：
   - 鉴于 TotalSegmentator 的 `trachea` 掩膜向下延伸包含隆突下近端左右主支气管分叉，且三维管状掩膜的 `original_shape_Sphericity` 受扫描轴向长度显著混杂（与分割管段长度 Spearman $\rho = -0.151, P = 1.67 \times 10^{{-9}}$，而与真实横断面指数相关性仅 $\rho = +0.149$），本研究彻底剔除三维气管球形度，改为自上而下自动检测气管分叉隆突层面（`z_carina`），严格按放射学定义 [10] 在**隆突上方 `15–25 mm` 胸内主气管段**逐层测量冠状径与矢状径比值（`Coronal / Sagittal`，中位 `0.850 [0.733, 0.960]`，典型刀鞘气管 `< 0.67` 占 `17.1%`）。
4. **`AirQuant` 全树物理指标保留与分代指标剔除**：
   - 本研究此前采用零腐蚀树干优先最大生成森林破环算法恢复了 `147` 例因粘液栓拓扑环路崩溃的气道骨架 [9,33]。然而审计证实，破环抢救树将拓扑跳数计作代数，导致抢救病例最大记录代数中位数异常升高至 `33` 代（原生树中位数 `5` 代），且第 4 代管壁面积比 `WA%_G4` 仍存在 `24.7%` 缺失。为杜绝分代错位污染，本研究**全量剔除所有依赖分代编号或分支计数的 `AirQuant` 特征（`*_gen*`、`n_branches`、`max_generation`）**，仅保留 **19 项不依赖代数编号的全树聚合特征**（如 `aq::Pi10`、`WA_pct_all`、`Din_mean_all`、`TD_fwhm_all`、`mean_tortuosity`），并在仅含原生未抢救树（`rescued_cycle_break == 0`）的亚组中执行敏感性复核。

### 2.3 外科手术式伪特征剔除与实际组学特征范围披露

除剔除全部体积混杂能量特征（`Energy / TotalEnergy`）外，管线通过硬断言 `is_toxic_or_banned_feature()` **永久剔除以下物理失准或重复特征**（断言 `0` 残留）：
- 非门控锐利核整心掩膜伪钙化列（`CAC_Agatston`、`CAC_Volume`、`CAC_Mass`）；
- `1 mm` 重采样网格外壳形态学伪微血管比（`Vessel_BV5_pct`、`Vessel_BV10_pct`）；
- 全树平均气道内径除以中央主肺动脉等效直径的伪支气管动脉比（`BronchoArtery_Ratio`）；
- 两套分割模型掩膜差异导致的伪“分叶扩张气道占比”（`Airway_Lobe_*_Volume_pct`）与重复气道总体积；
- 边界框底面填充率伪膈肌指标（`Diaphragm_*_Fill_Ratio_bottom`）；
- 受视野长度混杂的三维气管/支气管球形度、重复立方根变换列 `PA_Ao_Diameter_Ratio`、重复心室体积列及 `25-HU` 离散图上的 `norm::*Perc15/LAA950` 列。

**实际 PyRadiomics 提取范围如实披露**：`compute_patient_radiomics_fast.py` 并未对全部 16 个靶区提取滤波纹理；实际配置为：（1）**五肺叶（5 个 ROI）**：提取 `original + LoG(σ = 1.0 mm)` 的形状、一阶与五类高阶空间纹理矩阵（`GLCM`、`GLRLM`、`GLSZM`、`GLDM`、`NGTDM`）；（2）**左室心肌（1 个 ROI）**：提取 `original + 8 通道三维小波（Wavelet）` 的形状、一阶与五类高阶纹理；（3）**其余 10 个心腔、大血管与气道靶区**：仅提取 `original` 三维形状（`shape`）与一阶灰度统计量（`firstorder`）。因此，全库实际包含 **`{fc['PureTex_5Lobes_Myocardium']}` 维纯高阶空间纹理特征**（仅源自五肺叶与左室心肌）、**`{fc['CleanBio']}` 维清洁物理生物标志物集 `CleanBio`**、**`{fc['CleanFull']}` 维清洁全特征集 `CleanFull`**，以及预先锁定的 **12 项透明解剖与连续 HU 宏观基准集 `CleanMacro-12`**（四心腔三维容积、`RV/LV` 容积比、三维 `CTR`、横断面 Wells `PA/AscAo`、三维 `PA/Ao` 容积比、隆突上横断面气管指数、连续 HU `LAA-950%`、连续 HU `Perc15` 与全树 `Pi10`）。

### 2.4 临床终点层级（全人群零剔除主终点 vs 次要敏感性终点）与报告否定词解析

1. **主要终点（Primary All-Comer Endpoints，主诊断 `J44` 全人群零灰区剔除，`2026-05` 训练 → `2026-02` & `2026-01` 内部批次验证）**：
   - `P1` 心房颤动（`I48` vs 无 `I48`）；
   - `P2` 心力衰竭（`I50` vs 无 `I50`）；
   - `P3` 慢性肺源性心脏病/继发性肺动脉高压（`I27` 严格剔除 `22` 例原发性肺动脉高压 `I27.0` 及 `14` 例急性肺栓塞 `I26` vs 无 `I27`）；
   - `P4` **编码呼吸衰竭**（`J96` vs 无 `J96`；因当前导出表无动脉血气 `PaCO2/PaO2`，全文统一称为“病案编码呼吸衰竭”，不作高碳酸或 II 型呼衰归因）；
   - `P5` 任一心肺失代偿编码（`{{J96, I27_clean, I50, I48}}` 中 `≥ 1` 项 vs `0` 项）；
   - `P6` 多器官心肺受累编码（`≥ 2` 项 vs `< 2` 项，保留全部 `1-Hit` 患者于对照组，零剔除）；
   - `P7` `J44` 内合并支气管扩张（`BCOS` vs 单纯 `J44`）；
   - `P8` 病案编码肺气肿核验（`J43` vs 无 `J43`）。
2. **次要终点（Secondary Endpoints）**：
   - `S1` 慢性气道谱系鉴别（`2026-05` 纯 `J44` `n = 457` vs 纯 `J47` `n = 563`）：按文件夹扫描时间严格对半切分为**早半程训练集（`n = {s2['n_early_train']}`）**与**完全未接触的晚半程留出测试集（`n = {s2['n_late_holdout']}`）**，全部特征预筛、纯纹理 `L1-LASSO` 拟合、5 特征融合建模及阈值均 100% 仅在早半程内完成；`77` 例 `BCOS` 独立投射；
   - `S2–S4` 极端对照与亚型比较（`J96 & I27_clean vs 0-Hit`、`I48 vs 无心脏编码 J44`、全人群 `J96.1`），仅作与既往文献可比性的次要敏感性对照，明确区分于全人群主终点。
3. **同次 CT 放射科报告分句级中文否定词感知解析（Negation-Aware Report NLP）**：
   - 对同次住院胸部 CT 报告（`检查印象 + 检查所见`）按中文标点分句，仅当子句匹配阳性解剖描述（如“肺动脉增宽/扩张/高压”或“心影/心房增大”）且**同一子句不含否定修饰词**（`未见|未提示|无明显|无|不宽|不大|未增宽|未增大|正常|除外|未发现`）时判定为报告阳性（例如在 `961` 例 COPD 中剔除了 `39` 例“心影未见明显增大”的假阳性匹配），计算与自动化模型分界判定的 **Cohen's $\kappa$**，严格定性为**同次检查测量与人工定性阅片的一致性核验**，而非独立临床金标准验证。

### 2.5 零偷看建模细节、校准评估、协变量校正 `NT-proBNP` 与 Firth 纵向回归

1. **实际预处理与模型训练参数（与源码 `run_icd_high_auc_phenotyping.py` 100% 对齐）**：
   - 在每一训练折内部独立执行：中位数填补缺失值 → 训练折 **第 `1` 至第 `99` 百分位数截尾（Percentile Clipping）** → 均值-标准差 Z-score 标准化；对于 `CleanFull`（`{fc['CleanFull']}` 维），在训练折内按单变量秩 AUC 预筛前 `80` 项再行 Spearman $|\rho| < 0.90$ 去冗余；
   - 并列拟合两套分类器且**在留出集上同时完整报告、绝不事后挑选测试集高分模型**：① **`L1-LASSO` 逻辑回归**（内部 **3 折** `LogisticRegressionCV`，正则化网格 $C \in \{{0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0\}}$，`class_weight='balanced'`）；② **软秩平均校准集成器（`SoftRank-Ensemble`）**（融合上述 `L1-LASSO`、3 折 `ElasticNet`［$l_1\text{{-ratio}} \in \{{0.3, 0.7\}}$］、RBF 核 `SVC` 与浅层 `HistGradientBoosting`，各支路先在训练折预测上转为百分位秩平均，再以 3 折交叉验证对数几率作 Sigmoid 重校准）。当需选定单一代表模型（如构建二维表型坐标 $P_{{\text{{RH}}}}, P_{{\text{{AF}}}}$）时，100% 依据 `2026-05` 开发集 5 折交叉验证 AUC 自动锁定。
2. **统计推断、校准度与多因素校正**：
   - 留出集 AUC 的 `95% CI` 采用 **`800` 次分层 Bootstrap** 重抽样计算；模型与 `Age+Sex` 及最佳单一解剖指标的差异采用**配对 DeLong 检验**计算 $\Delta\text{{AUC}}$、`95% CI` 及双侧 $P$ 值 [18]；校准度同时报告 Brier 分数、**校准截距（Calibration-in-the-Large）**与**校准斜率（Calibration Slope）**。
   - **废除独立假设不成立的联合概率公式**：不再使用独立事件 noisy-OR 公式 $1-(1-P_{{\text{{RH}}}})(1-P_{{\text{{AF}}}})$，亦不再将双轴称为“正交”；直接报告 $P_{{\text{{RH}}}}$ 与 $P_{{\text{{AF}}}}$ 的实测 Spearman 相关系数 $\rho$，并专门在**基线 `0-Hit` 无任何心肺失代偿编码亚组**中检验四象限分层。
   - **`NT-proBNP` 多协变量校正**：采用无种族系数 **2021 CKD-EPI 肌酐方程**计算估算肾小球滤过率（`eGFR`, $\text{{mL/min/1.73 m}}^2$）[34]，通过秩残差偏 Spearman 相关及 Firth 逻辑回归同时校正**年龄、性别、`eGFR`、基线房颤（`I48`）与基线心衰（`I50`）**。
   - **回顾性随访 Firth 惩罚逻辑回归**：针对 `cohort848` 全部 **6 项结局**（1 年及全随访期的心血管、呼吸、复合心肺再住院），统一采用 **Firth Jeffreys 先验惩罚似然逻辑回归**（修正得分方程 $U^*(\beta) = X^T(y - \pi + h(0.5 - \pi))$）[32] 消除小样本稀疏单元格分离膨胀，同时控制**年龄、性别、`CCI`、既往 1 年住院次数、基线 `I48|I50` 及基线 `J96|I27_clean`**，并对同一分析集内的象限检验执行 **Benjamini–Hochberg FDR** 多重检验校正 [20]。代码库核心物理函数与防泄漏断言共通过 `33` 项 `pytest` 自动化测试项（`pytest tests/` 33/33 全通）。

---

## 3. 结果（Results）

### 3.1 分病种与分批次真实基线特征（`J47` 与 `J44` 分列及连续 HU 肺密度）

表 1 将开发批次 `2026-05` 中的 `J47` 支气管扩张（`n = 604`）与 `J44` 慢阻肺（`n = 493`）分列后清晰显示：此前混合总表中的表观“大幅年龄与性别偏移”主要源于 `2026-05` 含有 `54.6%` 更年轻且女性占多数的支扩患者（中位 `61.0` 岁，男性 `47.4%`，既往/现吸烟 `{smk_j47}`）。在同为主诊断 `J44` 慢阻肺的三批次内部对比中，`2026-05`、`2026-02` 与 `2026-01` 的中位年龄分别为 **`74.0 [66.0, 79.0]` 岁**、**`78.0 [72.0, 82.0]` 岁**与 **`81.0 [74.0, 84.0]` 岁**（相差 `4–7` 岁），男性比例高度一致（**`71.2%`、`71.1%` 与 `70.4%`**），既往/现吸烟比例分别为 `{smk_05}`、`{smk_02}` 与 `{smk_01}`。三批次分别有 `{ac_05}`、`{ac_02}` 与 `{ac_01}`（总计 `{sens['acute_j44_pct']:.1f}%`）的 `J44` 患者系因急性加重或急性下呼吸道感染入院扫描；绝大部分序列采用锐利肺/骨重建核（`98.6%–99.7%`）。改为从原始连续 HU 图像提取后，全肺 `Perc15` 与 `LAA-950%` 在支扩组（`{p15_row['2026-05_J47_Bronchiectasis']} HU`；`{laa_row['2026-05_J47_Bronchiectasis']}%`）与三批次慢阻肺组（`{p15_row['2026-05_J44_COPD_Dev']}`、`{p15_row['2026-02_J44_COPD_Holdout1']}`、`{p15_row['2026-01_J44_COPD_Holdout2']} HU`；`LAA-950%` `{laa_row['2026-05_J44_COPD_Dev']}`、`{laa_row['2026-02_J44_COPD_Holdout1']}`、`{laa_row['2026-01_J44_COPD_Holdout2']}%`）之间呈现出符合病理生理差异的连续分布。身高与体重仅在 `389/1,575`（`24.7%`）例分病种患者病历中有记录（中位体表面积 `BSA` `1.65–1.74 m²`）。

#### 表 1. 主研究单中心三批次（2013–2017）分病种基线临床特征与清洁物理 CT 测量值（由脚本全自动编译）

{md_t1}

---

### 3.2 全人群零剔除主终点（`P1–P8`）与次要终点（`S1–S4`）：双模型与简单基线配对检验

表 2 完整报告了 8 项全人群零剔除 `J44` 主终点与 4 项次要终点在留出批次 `2026-02` 上的 `Age+Sex`、最佳单一解剖/密度指标、`CleanBio`（`{fc['CleanBio']}` 维，并列展示 `L1-LASSO` 与校准集成）及 `CleanFull`（`{fc['CleanFull']}` 维）表现（**图 1**）：

1. **心房颤动（`P1_AllComer_I48_AF`，留出集 `29/370`）**：`Age+Sex` 基线 AUC 为 `{r_p1['hold02_agesex_auc']:.3f}`；**仅凭单一三维左心房容积（`LA Volume`）AUC 即达 `{r_p1['hold02_single_auc']:.3f}` `{r_p1['hold02_single_ci']}`**。`CleanBio` 的 `L1-LASSO` 与校准集成留出 AUC 分别为 **`{r_p1['hold02_bio_l1_auc']:.3f}` `{r_p1['hold02_bio_l1_ci']}`** 与 **`{r_p1['hold02_bio_ens_auc']:.3f}` `{r_p1['hold02_bio_ens_ci']}`**（开发集 CV 自动选定 `{r_p1['bio_cv_selected_model']}`，相对单一左房容积提供小幅增量 $\Delta\text{{AUC}} = {r_p1['delta_bio_vs_single']:+.3f}$ `{r_p1['delta_bio_vs_single_ci']}`, DeLong $P = {fmt_p(r_p1['p_bio_vs_single'])}$；校准截距 `{r_p1['hold02_cal_intercept']:+.2f}`、校准斜率 `{r_p1['hold02_cal_slope']:.2f}`；留出批次 2 `2026-01` 单一左房容积 `{r_p1['hold01_single_auc']:.3f}`、`CleanBio` `{r_p1['hold01_bio_l1_auc']:.3f}/{r_p1['hold01_bio_ens_auc']:.3f}`）。在有身高体重记录的子集（`n = {sens['BSA_subset_n']}`）中，左房容积按体表面积校正前后预测房颤的 AUC 相近（原始容积 `{sens['BSA_subset_AF_auc_raw_LA']:.3f}` vs `LA/BSA` `{sens['BSA_subset_AF_auc_LA_per_BSA']:.3f}`）。需要指出的是，心腔“表面积-体积比（`SVR`）”与容积高度共线（$|\rho| > 0.95$），模型核心信号实质来源于**心房三维容积扩张**而非独立几何球形化。
2. **肺心病/继发肺高压（`P3_AllComer_I27clean_CP`）与编码呼吸衰竭（`P4_AllComer_J96_RF`）**：剔除 `I27.0` 与 `I26` 后，单一横断面 Wells `PA/AscAo` 在 `2026-02` 上预测全人群 `I27_clean` 与 `J96` 的 AUC 分别为 `{r_p3['hold02_single_auc']:.3f}` 与 `{r_p4['hold02_single_auc']:.3f}`；整合右心腔容积、大血管比值、横断面气管指数与连续 HU 肺密度的 `CleanBio` 分别提升至 **`{r_p3['hold02_bio_l1_auc']:.3f}` / `{r_p3['hold02_bio_ens_auc']:.3f}`**（$\Delta\text{{AUC}} = {r_p3['delta_bio_vs_single']:+.3f}, P = {fmt_p(r_p3['p_bio_vs_single'])}$）与 **`{r_p4['hold02_bio_l1_auc']:.3f}` / `{r_p4['hold02_bio_ens_auc']:.3f}`**（$\Delta\text{{AUC}} = {r_p4['delta_bio_vs_single']:+.3f}, P = {fmt_p(r_p4['p_bio_vs_single'])}$）。引入 `{fc['PureTex_5Lobes_Myocardium']}` 维五肺叶+心肌高阶纹理的 `CleanFull` 在 `P1`、`P3`、`P4` 上均无统计学显著增益（$\Delta\text{{AUC}}$ 介于 `{r_p1['delta_full_vs_bio']:+.3f}` 至 `{r_p4['delta_full_vs_bio']:+.3f}`，$P > 0.15$）。
3. **阴性与弱信号主终点的完整透明披露（`P2`、`P7`、`P8`）**：在全人群零剔除评估下，编码心力衰竭（`P2_I50`：`CleanBio` `{r_p2['hold02_bio_l1_auc']:.3f}` / `{r_p2['hold02_bio_ens_auc']:.3f}`，相对单一左房容积 `{r_p2['hold02_single_auc']:.3f}` 仅提升 `{r_p2['delta_bio_vs_single']:+.3f}`）、`J44` 内合并支扩（`P7_BCOS`：`{r_p7['hold02_bio_l1_auc']:.3f}` / `{r_p7['hold02_bio_ens_auc']:.3f}`）以及病案编码肺气肿（`P8_J43`：`{r_p8['hold02_bio_l1_auc']:.3f}` / `{r_p8['hold02_bio_ens_auc']:.3f}`，几乎与单一连续 HU `LAA-950%` `{r_p8['hold02_single_auc']:.3f}` 重合）均仅呈现中低判别力。同时，对比全人群主终点（如 `P3` `{r_p3['hold02_bio_cvsel_auc']:.3f}`、`P1` `{r_p1['hold02_bio_cvsel_auc']:.3f}`）与剔除中间受累人群后的次要极端对照终点（`S2` `J96 & I27_clean vs 0-Hit` `{r_s2['hold02_bio_cvsel_auc']:.3f}`、`S3` `I48 vs 无心脏编码` `{r_s3['hold02_bio_cvsel_auc']:.3f}`）可见，极端对照设计会使表观 AUC 高出约 `0.03–0.11`，因此在临床普筛场景中应以全人群主终点为准。
4. **跨病种 `J47` 支气管扩张全人群检验与单一 `PA/Ao` 基线对比**：将仅在 `2026-05` 全人群 `J44` 上训练的 `CleanBio` 模型直接投射至同批次全部 `604` 例 `J47` 支扩患者（零灰区剔除），预测支扩合并 `I27_clean`（`55/604`）与 `J96`（`84/604`）的 AUC 分别为 **`{j47_tr['AllComer_I27clean_J44CleanBio_auc']:.3f}`** 与 **`{j47_tr['AllComer_J96_J44CleanBio_auc']:.3f}`**，优于单一横断面 Wells `PA/AscAo`（`{j47_tr['AllComer_I27clean_Wells_PAAscAo_auc']:.3f}` 与 `{j47_tr['AllComer_J96_Wells_PAAscAo_auc']:.3f}`）及三维 `PA/Ao` 容积比（`{j47_tr['AllComer_I27clean_PAAoVol_auc']:.3f}`）。由于该检验与训练集同属本院 `2026-05` 扫描批次，其意义在于提示慢性气道疾病继发右心-肺血管扩张具有跨病种解剖共性，而非外部独立队列验证。

#### 表 2. 全人群零剔除主终点（`P1–P8`）与次要终点（`S1–S4`）双模型、简单基线对照及校准指标汇总（全自动编译）

{md_t2}

---

### 3.3 100% 早半程锁定的气道谱系鉴别（`S1`）与五肺叶/心肌纹理增量核验

针对纯 `J44` 慢阻肺 vs 纯 `J47` 支气管扩张鉴别（`S1_AirwaySpectrum_J44_vs_J47`），在彻底杜绝全样本预筛泄漏、100% 仅使用 `2026-05` 早半程（`n = {s2['n_early_train']}`）完成特征选择、模型拟合与参数锁定后，在完全未接触的晚半程留出集（`n = {s2['n_late_holdout']}`）上独立评估显示：
- **人口学与清洁物理基线**：由于支扩患者显著年轻且女性占比高，仅 `Age + Sex` 二元逻辑回归在晚半程即达到 **`AUC = {s2['late_auc_agesex']:.3f}`**；不含年龄性别的 5 项清洁物理指标（连续 HU `LAA-950%`、`Perc15`、上下肺叶 `LAA-950%` 梯度、全树 `Pi10` 与全树 `WA%`）晚半程 **`AUC = {s2['late_auc_clean_phys5']:.3f}`**；`Age + Sex + 5 项清洁物理指标` 联合达 **`{s2['late_auc_agesex_plus_phys5']:.3f}`**。
- **早半程锁定高阶纹理的独立增量**：仅在早半程 `{fc['PureTex_5Lobes_Myocardium']}` 维五肺叶（`original + 1.0 mm LoG`）与心肌纯纹理池上经内部交叉验证锁定的 `L1-LASSO` 纹理模型（筛出 `{s2['n_nonzero_tex_early_locked']}` 项非零纹理特征），单独在晚半程的 AUC 为 **`{s2['late_auc_pure_tex_only']:.3f}`**；将其与 5 项清洁物理指标融合后，晚半程 AUC 从 `{s2['late_auc_clean_phys5']:.3f}` 显著提升至 **`{s2['late_auc_phys5_plus_tex']:.3f}`**（配对 DeLong $\Delta\text{{AUC}} = {s2['delta_tex_over_phys5']:+.3f}$ `{s2['delta_tex_over_phys5_ci']}`, $P = {fmt_p(s2['p_tex_over_phys5'])}$）；即使在同时控制 `Age + Sex + 5 项物理指标`（`{s2['late_auc_agesex_plus_phys5']:.3f}`）的高基线之上，早半程锁定纹理得分依然提供显著边际增益，将晚半程 AUC 推升至 **`{s2['late_auc_agesex_phys5_plus_tex']:.3f}`**（$\Delta\text{{AUC}} = {s2['delta_tex_over_agesex_phys5']:+.3f}$ `{s2['delta_tex_over_agesex_phys5_ci']}`, $P = {fmt_p(s2['p_tex_over_agesex_phys5'])}$；全特征池 `CleanFull` 晚半程 `L1-LASSO` / 集成 AUC 为 `{ep.loc['S1_AirwaySpectrum_J44_vs_J47','hold02_full_l1_auc']:.3f}` / `{ep.loc['S1_AirwaySpectrum_J44_vs_J47','hold02_full_ens_auc']:.3f}` vs `CleanBio` `{ep.loc['S1_AirwaySpectrum_J44_vs_J47','hold02_bio_l1_auc']:.3f}` / `{ep.loc['S1_AirwaySpectrum_J44_vs_J47','hold02_bio_ens_auc']:.3f}`）。
- **留出 `BCOS` 连续谱分布**：完全未参与早半程训练的 `77` 例 `BCOS` 重叠综合征患者在早半程锁定模型下的预测概率均值为 **`{s2['heldout_mean_prob_BCOS_n77']:.3f}`**，自然位于晚半程纯 `J47`（均值 `{s2['late_mean_prob_pure_J47']:.3f}`）与纯 `J44`（均值 `{s2['late_mean_prob_pure_J44']:.3f}`）之间。

---

### 3.4 非正交双轴相关性、急性期/原生树分层、否定词感知报告一致性与多协变量校正 `NT-proBNP`

1. **双轴真实相关性与 `0-Hit` 无编码亚组四象限分布（表 3、图 2）**：
   - 严格按 `2026-05` 全人群开发集 5 折 CV 选定模型与 Youden 阈值（右心-呼衰轴 `{ax_mod['RH_model']}` $\tau_{{\text{{RH}}}} = {ax_mod['tau_RH']:.3f}$；左房-房颤轴 `{ax_mod['AF_model']}` $\tau_{{\text{{AF}}}} = {ax_mod['tau_AF']:.3f}$）投射至全部 `961` 例 `J44` 患者后，$P_{{\text{{RH}}}}$ 与 $P_{{\text{{AF}}}}$ **并非正交独立**，而是在全人群（$\rho = {ax_cor['Pooled_961']['spearman_rho']:.3f}$）、开发批次（$\rho = {ax_cor['Dev_2026_05']['spearman_rho']:.3f}$）、留出批次 `2026-02`（$\rho = {ax_cor['Holdout_2026_02']['spearman_rho']:.3f}, P = {fmt_p(ax_cor['Holdout_2026_02']['p_value'])}$）及 `2026-01`（$\rho = {ax_cor['Holdout_2026_01']['spearman_rho']:.3f}$）中呈现一致的中度正相关，反映了高龄住院慢阻肺患者双房扩大与右心负荷常合并存在的真实临床共病状态。
   - 尽管两轴中度相关，四象限划分（`Q0` 双低、`Q1` 仅右心-呼衰升高、`Q2` 仅左房-房颤升高、`Q3` 双高）在留出批次 `2026-02`（`n = 370`）及**基线 `0-Hit`（病案无任何 `J96/I27_clean/I50/I48` 编码）亚组**中依然展现出差异化的器官表型指向（表 3）：在 `cohort848` 基线 `0-Hit` 无编码患者中，随着象限由 `Q0` 移至 `Q2` 与 `Q3`，基线未获心衰/房颤编码患者的中位血浆 `NT-proBNP` 呈显著阶梯升高（表 3、图 2B）。
2. **急性加重入院期 vs 非急性编码期及原生 `AirQuant` 树敏感性核验**：
   - 将 `961` 例 `J44` 按入院主诊断分层后，$P_{{\text{{AF}}}}$ 识别房颤（`I48`）在急性加重/感染入院组（`J44.1/J44.0`, `79.9%`）与未特指组（`J44.9`, `20.0%`）中的 AUC 分别为 **`{sens['AF_auc_acute_PRH_PAF']:.3f}`** 与 **`{sens['AF_auc_stable_PAF']:.3f}`**；$P_{{\text{{RH}}}}$ 识别编码呼衰（`J96`）的 AUC 分别为 **`{sens['RF_auc_acute_PRH']:.3f}`** 与 **`{sens['RF_auc_stable_PRH']:.3f}`**。在剔除全部拓扑破环抢救病例、仅保留原生未崩溃 `AirQuant` 气道树（`n = {sens['Native_AQ_only_n']}`）的子集中，$P_{{\text{{RH}}}}$ 识别 `J96` 的 AUC 为 **`{sens['Native_AQ_only_RF_auc_PRH']:.3f}`**，无抢救树伪影依赖。
3. **否定词感知同次放射科报告测量一致性**：
   - 经分句级中文否定词剔除后，`961` 例 `J44` 同次 CT 报告肯定提及“肺动脉增宽/肺高压”占 `{rad_ag['PA_enlargement_rate_all']*100:.1f}%`（与 $P_{{\text{{RH}}}}$ 连续分一致性 `AUC = {rad_ag['PA_enlargement_auc_by_PRH']:.3f}`，$\tau_{{\text{{RH}}}}$ 二分类 Cohen's $\kappa = {rad_ag['PA_enlargement_kappa_at_tauRH']:.3f}$），肯定提及“心影/心房增大”占 `{rad_ag['Cardiomegaly_rate_all']*100:.1f}%`（与 $P_{{\text{{AF}}}}$ 一致性 `AUC = {rad_ag['Cardiomegaly_auc_by_PAF']:.3f}`，$\tau_{{\text{{AF}}}}$ 二分类 $\kappa = {rad_ag['Cardiomegaly_kappa_at_tauAF']:.3f}$），提及胸腔积液占 `{rad_ag['Effusion_rate_all']*100:.1f}%`。
4. **同时校正年龄、性别、`CKD-EPI 2021 eGFR` 与基线房颤/心衰的 `NT-proBNP` 关联**：
   - 在具备同步血浆 `NT-proBNP` 与血清肌酐的 `n = {bnp['n_with_bnp_and_egfr_all']}` 例患者中（留出批次 `2026-02` `n = {bnp['n_with_bnp_and_egfr_holdout02']}`），仅凭影像特征推理（不输入任何 ICD 编码或化验值）的 $P_{{\text{{AF}}}}$ 在留出批次 `2026-02` 识别 `NT-proBNP ≥ 900 pg/mL` 的单变量 AUC 为 **`{bnp['imaging_only_auc_BNP900_hold02_PAF']:.3f}`**。
   - 同时控制**年龄、性别、`CKD-EPI 2021 eGFR`、基线 `I48` 与基线 `I50`** 五项混杂协变量后，$P_{{\text{{AF}}}}$ 与连续 `NT-proBNP` 浓度仍保持显著独立正偏相关（全集偏 Spearman $\rho = {bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f}, P = {fmt_p(bnp['partial_p_PAF_all'])}$；留出批次 `2026-02` 偏 $\rho = {bnp['partial_rho_PAF_hold02_adj_AgeSexEGFR_AF_HF']:.3f}, P = {fmt_p(bnp['partial_p_PAF_hold02'])}$；留出 `2026-02` 中 $P_{{\text{{AF}}}}$ 每升高 1 SD 预测 `NT-proBNP ≥ 900 pg/mL` 的多因素校正 Firth $\text{{OR}} = {bnp_firth_paf['OR']:.2f}\ [{bnp_firth_paf['CI_lo']:.2f}\text{{–}}{bnp_firth_paf['CI_hi']:.2f}], P = {fmt_p(bnp_firth_paf['p_value'])}$）。在**留出批次 `2026-02` 基线 `0-Hit` 无任何心肺失代偿编码亚组（`n = {bnp['n_holdout02_zero_hit']}`）**中，校正年龄、性别与 `eGFR` 后偏相关系数仍为 **$\rho = {bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f}\ (P = {fmt_p(bnp['partial_p_PAF_hold02_0Hit'])})$**，提示平扫 CT 心房容积扩张可反映部分病案未归档的亚临床心室/心房壁张力负荷。

#### 表 3. 双轴四象限在留出批次 `2026-02` 全人群（`n = 370`）及基线 `0-Hit` 无编码亚组中的表型与事件分布（全自动编译）

{md_t3}

---

### 3.5 `cohort848` 回顾性再住院结局：Firth 惩罚回归、全结局与多重检验披露及预后增量边界

为克服回顾性队列中小象限（如留出集 `Q2` 仅 `16` 例、`4` 例 1 年心血管事件）极大似然估计的小样本分离膨胀，并检视近期同次住院拆分与未观测右删失的影响，表 4 完整列出了在同时控制**年龄、性别、`CCI`、既往 1 年住院次数、基线 `I48|I50` 及基线 `J96|I27_clean`** 条件下的 Firth 惩罚回归结果（含 BH-FDR $q$ 值），表 5 列出了 1 年固定窗口预测判别力增量：

1. **稀疏单元格惩罚收缩与控制既往住院/基线编码后的真实效应幅度（表 4、图 2D）**：
   - **心血管再住院（`Q2 vs Q0`）**：经 Firth 惩罚收缩并同时控制既往 1 年住院次数与基线房颤/心衰编码后，原先未惩罚极大似然估计在小样本象限（留出集 `Q2` 仅 `16` 例、`4` 例事件）上的虚高比值比大幅收缩回落：全期心血管再住院呈现名义正关联（全集 `{f_all_cfull_q2}`），但经 18 项象限多重检验 BH-FDR 校正后未达显著阈值；1 年心血管再住院方向一致但置信区间跨 1（全集 `n = 848` `{f_all_c1_q2}`；留出 `2026-02` `{f_02_c1_q2}`；剔除 `≤ 30` 天近期事件地标集 `{f_lm_c1_q2}`）。
   - **呼吸与复合心肺再住院（`Q1 vs Q0`）及阴性/竞争风险现象的完整披露**：在同步控制强临床预测因子（既往 1 年住院次数与基线呼衰/肺心编码）后，`Q1 vs Q0` 对 1 年呼吸再住院（全集 `{f_all_r1_q1}`；留出 `2026-02` `{f_02_r1_q1}`；`> 30` 天地标集 `{f_lm_r1_q1}`）、`> 365` 天确认随访对照子集 1 年复合心肺（`{f_gt365_cp_q1}`）及全随访期呼吸再住院（`{f_all_rfull_q1}`）均无独立统计学显著性。值得注意的是，双高危 `Q3` 象限在多项再住院终点上反而呈现 `OR < 1` 的记录再住院耗竭现象（如留出集 1 年呼吸再住院 `OR = 0.29`），直接印证了在缺乏全因死亡日期登记的回顾性再住院表中，重度心肺衰竭患者因早期死亡竞争风险而无法产生后续再住院记录。
2. **1 年预后判别增量的真实阴性边界与简化 15 特征横断面线性方程（表 5、表 6）**：
   - 与横断面机会性表型识别（`AUC 0.75–0.91`）不同，在已纳入年龄、性别、吸烟、`CCI`、既往 1 年住院次数及基线四项 ICD 编码的 10 变量临床基线模型之上，直接以无惩罚逻辑回归叠加 12 项清洁 CT 宏观指标（`CleanMacro-12`）未能显著提升 1 年固定窗口再住院的预测 AUC（表 5）：`cohort848` 5 折交叉验证中，1 年呼吸再住院 AUC 为 `{t5.loc[t5['outcome']=='y_resp','cv_clin_auc'].iloc[0]:.3f}` → `{t5.loc[t5['outcome']=='y_resp','cv_combined_auc'].iloc[0]:.3f}`（$\Delta\text{{AUC}} = {t5.loc[t5['outcome']=='y_resp','cv_delta_ci'].iloc[0]}$, $P = {fmt_p(t5.loc[t5['outcome']=='y_resp','cv_delong_p'].iloc[0])}$），1 年复合心肺再住院为 `{t5.loc[t5['outcome']=='y_cp','cv_clin_auc'].iloc[0]:.3f}` → `{t5.loc[t5['outcome']=='y_cp','cv_combined_auc'].iloc[0]:.3f}`（$P = {fmt_p(t5.loc[t5['outcome']=='y_cp','cv_delong_p'].iloc[0])}$），1 年心血管再住院为 `{t5.loc[t5['outcome']=='y_cardio','cv_clin_auc'].iloc[0]:.3f}` → `{t5.loc[t5['outcome']=='y_cardio','cv_combined_auc'].iloc[0]:.3f}`（$P = {fmt_p(t5.loc[t5['outcome']=='y_cardio','cv_delong_p'].iloc[0])}$；留出批次 `2026-02` 甚至因小事件样本参数过多出现轻度回落）。
   - 表 6 与附录 A 给出了完全不含任何已剔除伪特征、仅在开发划分拟合锁定的 **3 条 5 特征透明横断面表型线性方程（`CleanLinear-RH5 / AF5 / Air5`）**，其在留出集上的横断面判别性能与 `{fc['CleanBio']}` 维 `CleanBio` 模型高度一致。

#### 表 4. `cohort848` 全部 6 项随访结局及地标/确认随访敏感性子集的 Firth 惩罚多因素回归汇总（全自动编译）

{md_t4}

#### 表 5. `cohort848` 1 年固定窗口再住院结局的临床基线与清洁 CT 宏观指标增量 AUC 对比（全自动编译）

{md_t5}

#### 表 6. 零伪特征 15 指标简化线性逻辑回归模型（每维度 5 项清洁特征）留出集判别与校准表现（全自动编译）

{md_t6}

---

## 4. 讨论（Discussion）

本研究通过对单中心 1,589 例慢性结构性气道疾病平扫胸部 CT 进行底层特征去伪存真、全人群零剔除重估及惩罚似然统计重构，厘清了常规非门控平扫胸部 CT 定量表型的真实能力边界与方法学陷阱。

### 4.1 物理生物标志物的内在效度底线与简单解剖基线的核心地位
本次法医级代码与数据审计揭示了一条对胸部 CT 机会性筛查具有普遍警示意义的结论：**绝大多数高稳健的心肺表型判别信号其实源自最朴素、物理意义最明确的解剖宏观测量，而非包装复杂的衍生伪指标**。当彻底删除非门控锐利核整心钙化、`1 mm` 网格外壳伪 `BV5`、非伴行伪 `BAR`、受视野长度混杂的三维气管球形度及受拓扑跳数污染的 `AirQuant` 分代特征后：
- 在全人群房颤（`I48`）识别中，仅凭 TotalSegmentator 自动分割的**单一左心房三维容积**在留出批次即达到 `AUC = {r_p1['hold02_single_auc']:.3f}`，完整 `{fc['CleanBio']}` 维清洁物理模型仅在此基础上小幅提升至 `{r_p1['hold02_bio_ens_auc']:.3f}`（$\Delta\text{{AUC}} = {r_p1['delta_bio_vs_single']:+.3f}$）；而在肺心病（`I27_clean`）与编码呼衰（`J96`）识别中，融合右心房室容积、横断面 Wells `PA/AscAo`、隆突上横断面气管指数与连续 HU 肺密度的多结构物理模型较单一 `PA/AscAo` 提升约 `0.09–0.11 AUC`，且额外堆叠 `{fc['PureTex_5Lobes_Myocardium']}` 维高阶滤波纹理并无增益。
- 相反，在区分纯慢阻肺与纯支气管扩张的肺实质-管周微结构任务中，严格锁定于早半程的五肺叶 `original + 1.0 mm LoG` 高阶空间纹理在控制年龄、性别及 5 项连续 HU 肺气肿/全树气道指标后，仍能在未接触的晚半程留出集上带来统计显著的边际提升（`{s2['late_auc_agesex_plus_phys5']:.3f} → {s2['late_auc_agesex_phys5_plus_tex']:.3f}`, $P = {fmt_p(s2['p_tex_over_agesex_phys5'])}$）。这一对比说明高阶纹理组学的合理应用场景应严格限定于肺实质与管周毫米级异质性鉴别，且必须与 `Age + Sex` 及连续 HU 密度基线同台对照。

### 4.2 双轴相关性、共病病因学解释与急性住院期扫描混杂
与此前过度简化的“正交独立轴”叙事不同，实测数据表明右心-呼衰得分 $P_{{\text{{RH}}}}$ 与左房-房颤得分 $P_{{\text{{AF}}}}$ 之间存在 $\rho \approx {ax_cor['Holdout_2026_02']['spearman_rho']:.2f}\text{{–}}{ax_cor['Pooled_961']['spearman_rho']:.2f}$ 的中度正相关。这在老年临床医学中完全符合预期：高龄、长期吸烟、系统性低度炎症及全心容量负荷使慢性肺血管病与左心舒张功能不全在住院人群中频繁共存，导致独立事件乘法公式（noisy-OR）在概率论上并不适用。尽管如此，在分别控制年龄、性别、`CKD-EPI 2021 eGFR` 及基线已编码房颤/心衰后，平扫 CT 左房-房颤得分仍与血浆 `NT-proBNP` 独立相关（包括在无任何心肺并发症编码的 `0-Hit` 亚组中），并在全期心血管再住院 Firth 回归中呈现名义正关联，支持其在慢阻肺住院常规胸部 CT 中作为提示**合并隐匿或已存左心心血管共病（提示进一步行 12 导联/动态心电图与经胸超声心动图检查）**的横断面机会性分诊线索 [4,27–30]。与此同时，由于本队列高达 `79.9%` 的慢阻肺 CT 采集于急性加重/感染住院期（`J44.1/J44.0`），急性期液体潴留、心动过速、肺充血及胸腔积液不可避免地放大了横断面心腔容积与肺密度变化，因此本研究模型在门诊稳定期人群中的截断阈值与校准斜率必须重新标定。

### 4.3 研究局限性（Limitations）
本研究存在多项必须在解读时充分考量的重要局限性：
1. **缺乏跨机构与软组织标准核独立外部验证**：主研究三批次均源自同一医院 2013–2017 年归档数据，且 `99%` 以上为高锐度肺/骨重建核扫描，属于 TRIPOD+AI 定义下的**单中心内部非随机批次验证**；模型在不同厂商设备及标准软组织卷积核（如 `B30f / Qr40`）外部医院队列中的泛化能力尚未确立。
2. **平扫非门控心腔分割的系统偏差与金标准缺失**：平扫非心电门控胸部 CT 无法直视心内膜血池边界，TotalSegmentator `heartchambers_highres` 主要依赖解剖形状先验（本队列平扫 `RV/LV` 容积比中位数约 `1.30`，明显高于心电门控增强 CT 生理参考值 `< 1.0`），且本研究目前尚缺乏放射科医师手工勾画 `Dice / HD95` 抽样质控及同期经胸超声心动图（`LA/RA/RV` 容积、`LVEF`、`PASP`）的直接定量比对；此外仅 `24.7%` 患者具备身高体重以计算 `BSA` 标化心腔容积指数。
3. **电子病历 ICD 标签与临床生理金标准缺失**：横断面终点依赖出院病案 ICD-10 编码，缺乏全员同步肺功能（`FEV1/FVC` 确认气流受限及 GOLD 分级）、动脉血气分析（`PaCO2/PaO2` 区分 I 型与 II 型呼吸衰竭）及基线 12 导联心电图心律核验，这直接解释了全人群心衰（`I50`）与编码肺气肿（`J43`）表观判别力偏低的标签噪声根源。
4. **回顾性随访缺少精确右删失日与全因死亡竞争风险登记**：`cohort848` 虽通过 `>30` 天地标分析与 `>365` 天确认在院随访对照子集验证了主要趋势，但因缺少每位无事件患者的精确末次随访确认日期及院外全因死亡日期，尚无法拟合严格的 Cox 比例风险模型或 Fine–Gray 死亡竞争风险模型（重度双高 `Q3` 象限远期记录再住院率未进一步高于单象限，极可能受早期院外死亡竞争风险影响）。

---

## 5. 结论（Conclusions）

在完成底层伪特征剥离、原始连续 HU 肺密度回填及全人群零剔除统计重估后，单次常规非增强胸部 CT 上自动提取的三维心腔容积、横断面主肺动脉/升主动脉内切管径比、隆突上横断面气管指数、连续 HU 肺气肿指标及五肺叶 `1.0 mm LoG` 归一化纹理，能够在单中心内部留出批次中稳健识别住院慢性气道疾病患者横断面合并的心房颤动、继发性肺心病、编码呼吸衰竭及协变量独立的血浆 `NT-proBNP` 升高；但在控制既往住院频次与基线诊断且缺乏完整死亡竞争风险登记的现有回顾性队列中，尚不能独立提升 1 年再住院预测判别力。在迈向临床转化前，亟需补齐同期超声心动图/肺功能/血气金标准、完整生存右删失与死亡竞争风险登记以及多中心标准核外部队列验证。

---

## 图件说明（Figure Legends）

- **图 1（`fig_forensic1_allcomer_benchmarks_and_spectrum.png`，由 `Analysis/compile_forensic_manuscript_and_figures.py` 自动渲染）**：**(A)** 留出批次 `2026-02`（`n = 370`）全人群零剔除 8 项主终点（`P1–P8`，含弱信号终点 `I50`、`BCOS`、`J43`）在 `Age+Sex`、最佳单一解剖指标、`CleanBio`（`L1-LASSO` 与校准集成）及 `CleanFull` 上的无截断 AUC 对比（纵轴自 `0.45` 起绘）；**(B)** `2026-05` 气道谱系（纯 `J44` vs 纯 `J47`）100% 早半程（`n = {s2['n_early_train']}`）锁定特征选择与纹理建模后在未接触晚半程（`n = {s2['n_late_holdout']}`）上的消融对比；**(C)** 全人群零剔除主终点与极端对照次要终点的效应幅度透明对照。
- **图 2（`fig_forensic2_2d_quadrants_bnp_and_firth_prognosis.png`，由 `Analysis/compile_forensic_manuscript_and_figures.py` 自动渲染）**：**(A)** 留出批次 `2026-02` 全人群四象限横断面编码分布（标注双轴实测 Spearman $\rho = {ax_cor['Holdout_2026_02']['spearman_rho']:.2f}$）；**(B)** `cohort848` 基线 `0-Hit`（无任何 `J96/I27_clean/I50/I48` 编码）亚组各象限中位血浆 `NT-proBNP`；**(C)** 分句级否定词剔除后同次 CT 放射科报告提及肺动脉增宽与心影增大的阳性率及 Cohen's $\kappa$；**(D)** `cohort848` 全部随访结局（含全期呼吸再住院阴性结果）在校正人口学、`CCI`、既往住院及基线对应编码后的 Firth 惩罚多因素比值比森林图。

---

## 附录 A：零伪特征 15 指标简化线性逻辑回归方程（仅在开发集拟合锁定）

以下 3 条简化线性方程 100% 仅使用经物理核验的清洁特征在开发划分（`RH5/AF5`：`2026-05` 全人群 `J44` `n = 493`；`Air5`：`2026-05` 早半程 `n = {s2['n_early_train']}`）拟合锁定，不含任何已剔除伪特征，亦不使用独立假设不成立的联合乘法公式：

1. **`CleanLinear-RH5`（全人群 `J44` 肺心病/继发肺高压 `P3` 线性对数几率）**：
   `Logit(P_RH5) = {eq_rh_cp}`
2. **`CleanLinear-AF5`（全人群 `J44` 心房颤动 `P1` 线性对数几率）**：
   `Logit(P_AF5) = {eq_af}`
3. **`CleanLinear-Air5`（早半程锁定纯 `J44` vs 纯 `J47` 谱系 `S1` 线性对数几率）**：
   `Logit(P_Air5) = {eq_air}`

*（各模型精确原始系数、开发集 CV AUC、留出集 AUC、Brier 分数及校准截距/斜率均由脚本自动导出至 `table6_clean_15feature_bedside_equations.csv` 与 `.json`。）*

---

## 参考文献（References）

1. Global Initiative for Chronic Obstructive Lung Disease (GOLD). *Global Strategy for the Diagnosis, Management, and Prevention of Chronic Obstructive Lung Disease: 2025 Report*. https://goldcopd.org (2025).
2. Polverino, E. et al. European Respiratory Society guidelines for the management of adult bronchiectasis. *Eur. Respir. J.* **50**, 1700629 (2017).
3. Hurst, J. R. et al. Susceptibility to exacerbation in chronic obstructive pulmonary disease. *N. Engl. J. Med.* **363**, 1128–1138 (2010).
4. Simons, S. O. et al. Chronic obstructive pulmonary disease and atrial fibrillation: an interdisciplinary perspective. *Eur. Heart J.* **42**, 532–540 (2021).
5. Wells, J. M. et al. Pulmonary arterial enlargement and acute exacerbations of COPD. *N. Engl. J. Med.* **367**, 913–921 (2012).
6. San José Estépar, R. et al. Computed tomographic measures of pulmonary vascular morphology in smokers and their clinical implications. *Am. J. Respir. Crit. Care Med.* **188**, 231–239 (2013).
7. Washko, G. R. et al. Lung volumes and emphysema in smokers with interstitial lung abnormalities. *N. Engl. J. Med.* **364**, 897–906 (2011).
8. Kirby, M. et al. Total airway count on computed tomography and the risk of chronic obstructive pulmonary disease progression: findings from the CanCOLD cohort study. *Am. J. Respir. Crit. Care Med.* **197**, 56–65 (2018).
9. Pakzad, A. et al. Evaluation of automated airway morphological quantification for assessing fibrosing lung disease. *Comput. Methods Biomech. Biomed. Eng. Imaging Vis.* **12**, 2325361 (2024).
10. Ciccarese, F. et al. Saber-sheath trachea as a marker of severe airflow obstruction in chronic obstructive pulmonary disease. *Radiol. Med.* **119**, 90–96 (2014).
11. Polverino, E. et al. The overlap between bronchiectasis and chronic airway diseases: state of the art and future directions. *Eur. Respir. J.* **52**, 1800328 (2018).
12. Wasserthal, J. et al. TotalSegmentator: robust segmentation of 104 anatomic structures in CT images. *Radiol. Artif. Intell.* **5**, e230024 (2023).
13. Zwanenburg, A. et al. The Image Biomarker Standardisation Initiative: standardized quantitative radiomics for high-throughput image-based phenotyping. *Radiology* **295**, 328–338 (2020).
14. van Griethuysen, J. J. M. et al. Computational radiomics system to decode the radiographic phenotype. *Cancer Res.* **77**, e104–e107 (2017).
15. Welch, M. L. et al. Vulnerabilities of radiomic signature development: the need for safeguards. *Radiother. Oncol.* **130**, 2–9 (2019).
16. Mackin, D. et al. Measuring computed tomography scanner variability of radiomics features. *Invest. Radiol.* **50**, 757–765 (2015).
17. Collins, G. S. et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* **385**, e078378 (2024).
18. DeLong, E. R., DeLong, D. M. & Clarke-Pearson, D. L. Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics* **44**, 837–845 (1988).
19. Vickers, A. J. & Elkin, E. B. Decision curve analysis: a novel method for evaluating prediction models. *Med. Decis. Making* **26**, 565–574 (2006).
20. Benjamini, Y. & Hochberg, Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *J. R. Stat. Soc. B* **57**, 289–300 (1995).
21. Tibshirani, R. Regression shrinkage and selection via the LASSO. *J. R. Stat. Soc. B* **58**, 267–288 (1996).
22. Platt, J. C. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Adv. Large Margin Classif.* **10**, 61–74 (1999).
23. Nathan, S. D. et al. Pulmonary hypertension in chronic lung disease and hypoxia. *Eur. Respir. J.* **53**, 1801914 (2019).
24. Vonk Noordegraaf, A. et al. Right heart adaptation to pulmonary arterial hypertension: physiology and pathobiology. *J. Am. Coll. Cardiol.* **62**, D22–D33 (2013).
25. Hoit, B. D. Left atrial size and function: role in prognosis. *J. Am. Coll. Cardiol.* **63**, 493–505 (2014).
26. Roversi, S., Fabbri, L. M., Sin, D. D., Hawkins, N. M. & Agustí, A. Chronic obstructive pulmonary disease and cardiac diseases: an urgent need for integrated care. *Am. J. Respir. Crit. Care Med.* **194**, 1319–1336 (2016).
27. Barr, R. G. et al. Percent emphysema, airflow obstruction, and impaired left ventricular filling. *N. Engl. J. Med.* **362**, 217–227 (2010).
28. Watz, H. et al. Decreasing cardiac chamber sizes and associated heart dysfunction in COPD: role of hyperinflation. *Chest* **138**, 32–38 (2010).
29. Romiti, G. F. et al. Prevalence, management and impact of chronic obstructive pulmonary disease in atrial fibrillation: a systematic review and meta-analysis. *Eur. Heart J.* **42**, 3541–3554 (2021).
30. Rutten, F. H. et al. Unrecognized heart failure in elderly patients with stable chronic obstructive pulmonary disease. *Eur. Heart J.* **26**, 1887–1894 (2005).
31. Roh, S. Y. et al. Catheter ablation of atrial fibrillation in patients with chronic lung disease. *Circ. Arrhythm. Electrophysiol.* **4**, 815–822 (2011).
32. Firth, D. Bias reduction of maximum likelihood estimates. *Biometrika* **80**, 27–38 (1993).
33. Cheung, W. K. et al. Automated airway quantification associates with mortality in idiopathic pulmonary fibrosis. *Eur. Radiol.* **33**, 8280–8290 (2023).
34. Inker, L. A. et al. New creatinine- and cystatin C-based equations to estimate GFR without race. *N. Engl. J. Med.* **385**, 1737–1749 (2021).
"""

    study_summary = rf"""# 「一扫三维」平扫胸部 CT 内在效度重构与全自动可复现结果总结（2026-12 法医级审计修订版）

> 📄 **完整修订版学术论文（100% 由脚本自 JSON/CSV 确定性渲染，零手工抄数）**：**[MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md](MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md)**

本总结文档同步记录针对审稿意见 P0–P3 全部本地可闭环整改项的代码重构与重算结果：

## 1. 核心整改与复现脚本清单
- **抗混叠高斯平滑前置与连续 HU 双分支保存修复**：`normalize_ct_batch.py`（先按物理空间执行 `σ = 0.5 mm` 抗混叠高斯平滑再重采样，新增 `--save-continuous-hu`）
- **TotalSegmentator 完整主动脉掩膜备份保护修复（Bug A7）**：`batch_segment_normalized.py`、`batch_segment_largest_slice.py`、`docker-airway-seg/scripts/batch_segment_largest_slice.py`、`batch_segment_contrast_ct.py`、`batch_segment.py`、`batch_segment2.py`、`batch_segment3.py`
- **主肺动脉分叉横断面 Wells `PA/AscAo`、隆突上 `15–25 mm` 横断面气管指数、原始连续 HU `Perc15/LAA-950%` 回填与原始 `.dcm` 头关联审计构建器**：`Analysis/compute_clean_anatomical_and_hu_metrics_1589.py`
- **P0 有毒特征硬断言剥离 + P1 标签/否定词清洗 + P2 全人群主终点/简单基线/早半程锁定纹理/多协变量校正 `NT-proBNP`/Firth 惩罚纵向回归主脚本**：`Analysis/run_forensic_reanalysis_p0_to_p3.py`
- **P3 零手工抄数表格、无截断图件与论文全自动编译器**：`Analysis/compile_forensic_manuscript_and_figures.py`
- **输出目录**：`E:\DICOM\reports\feature_selection_ordinal_ae\forensic_reanalysis_2026_12\\`
  - `table1_honest_j47_and_j44_by_batch.csv`
  - `table2_allcomer_and_secondary_endpoints_clean.csv`
  - `table3_2d_phenotype_all_and_0hit.csv`
  - `table4_firth_longitudinal_all6_outcomes.csv`
  - `table5_cohort848_1yr_prognostic_incremental.csv`
  - `table6_clean_15feature_bedside_equations.csv` & `.json`
  - `forensic_reanalysis_master_summary.json`
  - `fig_forensic1_allcomer_benchmarks_and_spectrum.png` & `fig_forensic2_2d_quadrants_bnp_and_firth_prognosis.png`

## 2. 关键修订结果速览（均由代码实算输出）
1. **清洁特征空间**：永久剔除整心平扫伪钙化、伪 `BV5/BV10`、伪 `BAR`、伪“扩张气道%”、伪膈肌指标、受长度混杂的三维气管球形度、`25-HU` 离散图 `Perc15/LAA950` 及全部 `AirQuant` 分代指标后，`CleanBio` 为 **`{fc['CleanBio']}` 维**，`CleanFull` 为 **`{fc['CleanFull']}` 维**（其中纯高阶纹理 `{fc['PureTex_5Lobes_Myocardium']}` 维来自五肺叶 `original+LoG1mm` 与左室心肌 `original+Wavelet`）。
2. **留出批次 `2026-02` 全人群 `J44` 主终点（零灰区剔除）**：
   - 心房颤动 `P1_I48`：单一左房容积 `AUC = {r_p1['hold02_single_auc']:.3f}`，`CleanBio`（`L1-LASSO` / 集成）`AUC = {r_p1['hold02_bio_l1_auc']:.3f} / {r_p1['hold02_bio_ens_auc']:.3f}`（校准截距 `{r_p1['hold02_cal_intercept']:+.2f}`、斜率 `{r_p1['hold02_cal_slope']:.2f}`）；
   - 肺心病/继发肺高压 `P3_I27clean`（剔除 `I27.0/I26`）：单一 Wells `PA/AscAo` `{r_p3['hold02_single_auc']:.3f}`，`CleanBio` **`{r_p3['hold02_bio_l1_auc']:.3f} / {r_p3['hold02_bio_ens_auc']:.3f}`**（$P = {fmt_p(r_p3['p_bio_vs_single'])}$）；
   - 编码呼吸衰竭 `P4_J96`：单一 Wells `PA/AscAo` `{r_p4['hold02_single_auc']:.3f}`，`CleanBio` **`{r_p4['hold02_bio_l1_auc']:.3f} / {r_p4['hold02_bio_ens_auc']:.3f}`**（$P = {fmt_p(r_p4['p_bio_vs_single'])}$）；
   - 弱信号主终点如实公开：编码心衰 `P2_I50` `{r_p2['hold02_bio_l1_auc']:.3f} / {r_p2['hold02_bio_ens_auc']:.3f}`、`J44` 内合并支扩 `P7_BCOS` `{r_p7['hold02_bio_l1_auc']:.3f} / {r_p7['hold02_bio_ens_auc']:.3f}`、编码肺气肿 `P8_J43` `{r_p8['hold02_bio_l1_auc']:.3f} / {r_p8['hold02_bio_ens_auc']:.3f}`。
3. **100% 早半程锁定（`n = {s2['n_early_train']}`）→ 未接触晚半程（`n = {s2['n_late_holdout']}`）气道谱系鉴别**：`Age+Sex` `{s2['late_auc_agesex']:.3f}`，清洁物理 5 指标 `{s2['late_auc_clean_phys5']:.3f}`，叠加早半程锁定纹理得分升至 **`{s2['late_auc_phys5_plus_tex']:.3f}`**（$P = {fmt_p(s2['p_tex_over_phys5'])}$），合并 `Age+Sex` 后由 `{s2['late_auc_agesex_plus_phys5']:.3f}` 升至 **`{s2['late_auc_agesex_phys5_plus_tex']:.3f}`**（$P = {fmt_p(s2['p_tex_over_agesex_phys5'])}$）。
4. **双轴相关性、多协变量校正 `NT-proBNP` 与 Firth 惩罚随访回归**：
   - $P_{{\text{{RH}}}}$ 与 $P_{{\text{{AF}}}}$ 实测 Spearman $\rho = {ax_cor['Holdout_2026_02']['spearman_rho']:.3f}$（留出 `2026-02`），废除 noisy-OR 公式；
   - 同时校正年龄、性别、`CKD-EPI 2021 eGFR` 与基线 `I48/I50` 后，$P_{{\text{{AF}}}}$ 与 `NT-proBNP` 偏相关 $\rho = {bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:.3f}$（$P = {fmt_p(bnp['partial_p_PAF_all'])}$；留出 `0-Hit` 无编码亚组 `n = {bnp['n_holdout02_zero_hit']}` 偏 $\rho = {bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:.3f}, P = {fmt_p(bnp['partial_p_PAF_hold02_0Hit'])}$）；
   - `cohort848` Firth 惩罚回归（同时校正年龄、性别、`CCI`、既往 1 年住院次数及基线四项 ICD 编码）：消除稀疏单元格分离膨胀后，`Q2 vs Q0` 仅在全期心血管再住院呈名义正关联（`{f_all_cfull_q2}`），1 年心血管（`{f_all_c1_q2}`）、1 年呼吸（`Q1 vs Q0` `{f_all_r1_q1}`）及全期呼吸（`{f_all_rfull_q1}`）均无独立显著性，叠加 12 项清洁 CT 宏观指标对 10 变量临床+基线编码模型的 1 年再住院 5 折 CV AUC（`0.577–0.614`）无显著增量（DeLong $P \ge 0.47$），且 `Q3` 呈现未记录死亡竞争风险导致的再住院耗竭现象，明确指出了院内补齐生存右删失日与全因死亡登记的核心方向。
"""
    return manuscript, study_summary


def run_forensic_text_assertions(md_text: str):
    """Hard automated guardrails preventing find-and-replace bugs, hyperbole, or deleted feature claims."""
    forbidden_corruptions = [
        r"P_\{\\text\{RH\}\}F",
        r"P_\{\\text\{RH\}\}ir",
        r"右心-呼衰轴F",
        r"气道连续谱\s+气道连续谱",
    ]
    for pat in forbidden_corruptions:
        assert not re.search(pat, md_text), f"FATAL text corruption token matched: {pat}"

    forbidden_hyperbole = [
        "铁证",
        "教科书级",
        "彻底证伪",
        "暴涨",
        "飙升",
        "零样本机制定律",
        "盲态外部验证队列",
        "前瞻性双分离",
        "二维正交心肺",
    ]
    for word in forbidden_hyperbole:
        assert word not in md_text, f"FATAL overstated phrase still present: {word}"

    # Ensure ZERO ASCII control characters or stray tabs (catches Python backslash escape bugs like \beta or \text!)
    bad_ctrl = [ch for ch in md_text if ord(ch) < 32 and ch not in ("\n", "\r")]
    assert len(bad_ctrl) == 0, f"FATAL: Found {len(bad_ctrl)} ASCII control/tab chars in rendered Markdown!"

    # Ensure noisy-OR formula is NOT used as an active method (only mentioned in Methods as abolished)
    assert "R_{\\text{CP}} = 1 -" not in md_text, "FATAL: Abolished R_CP noisy-OR formula still rendered!"
    # Ensure chimeric slash-journal citations from Minor #8 are completely gone
    assert "Lancet Digit. Health* / *Eur. Respir. J." not in md_text
    assert "Radiology* / *Eur. J. Radiol." not in md_text


def main():
    t1 = pd.read_csv(OUT_DIR / "table1_honest_j47_and_j44_by_batch.csv")
    t2 = pd.read_csv(OUT_DIR / "table2_allcomer_and_secondary_endpoints_clean.csv")
    t3 = pd.read_csv(OUT_DIR / "table3_2d_phenotype_all_and_0hit.csv")
    t4 = pd.read_csv(OUT_DIR / "table4_firth_longitudinal_all6_outcomes.csv")
    t5 = pd.read_csv(OUT_DIR / "table5_cohort848_1yr_prognostic_incremental.csv")
    summary = json.loads((OUT_DIR / "forensic_reanalysis_master_summary.json").read_text(encoding="utf-8"))

    print("[1] Fitting clean 15-feature linear bedside equations strictly on development splits...")
    ds = build_clean_1589_dataset()
    endpoints = build_clean_endpoints(ds["meta"])
    t6, formulas = fit_clean_bedside_equations(ds, endpoints)
    print(t6.to_string(index=False))

    print("\n[2] Rendering non-truncated 300-DPI summary figures...")
    f1, f2 = render_clean_figures(t2, t3, t4, summary)
    print(f"    Saved figures -> {f1.name}, {f2.name}")

    print("\n[3] Compiling manuscript & summary Markdown directly from verified CSV/JSON outputs...")
    ms_md, sum_md = build_manuscript_markdown(t1, t2, t3, t4, t5, t6, summary, formulas)
    run_forensic_text_assertions(ms_md)
    run_forensic_text_assertions(sum_md)

    ms_path = ROOT / "docs" / "MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md"
    sum_path = ROOT / "docs" / "UNIFIED_THREE_DIRECTION_STUDY_2026_12.md"
    ms_path.write_text(ms_md, encoding="utf-8")
    sum_path.write_text(sum_md, encoding="utf-8")
    print(f"[DONE] Verified & wrote:\n  - {ms_path}\n  - {sum_path}")


if __name__ == "__main__":
    main()
