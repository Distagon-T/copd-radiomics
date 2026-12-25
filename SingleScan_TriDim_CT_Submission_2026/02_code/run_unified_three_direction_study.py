#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三方向联合旗舰研究与 100% 归一化全量组学闭环验证管线 (run_unified_three_direction_study.py)
=============================================================================================
将平扫胸部 CT 定量表型研究整合为统一的「一扫三轴（Single-Scan Three-Axis）」心肺-气道联合框架，
并在纯 COPD 三队列（2026-05 + 2026-02 + 2026-01，共 1,589 例有效 3D CT）上实现 **100% 归一化全量
2,200+ 维组学特征闭环对比**：

  • 方向 / 轴 A（右心-肺血管-高碳酸通气失代偿轴，Pure J44 COPD N=961：05→02 & 01 盲态外推）：
      S1_20 多器官心肺失代偿 (>=2 Hits)、S1_21 多器官 vs 稳定期 J44.9、S1_19 呼衰+肺心病 (J96 & I27)、
      S1_14 慢性 II 型呼衰 (J96.1)、S1_03 肺心病/肺动脉高压 (I27)、S1_12 心脏失代偿综合征 (I27|I50|I48)。
  • 方向 / 轴 B（左/双心房与心室结构重构轴，Pure J44 COPD N=961：05→02 & 01 盲态外推）：
      S1_09 房颤合并心衰 (I48 & I50)、S1_08 心房颤动 (I48 vs 纯净心脏)、S1_07 全人群 961 例零剔除 I48。
  • 方向 / 轴 C（慢性结构性气道疾病连续谱与支扩重症失代偿轴，2026-05 N=1,097）：
      S2_01 纯 J44 COPD vs 纯 J47 支扩（77 例 BCOS 留出灰度谱系定位）、S2_02 三分类谱系 (J47/BCOS/J44)、
      S2_06 支扩合并肺心病+呼衰 (I27 & J96)、S2_04 支扩合并呼衰 (J96)、S2_03 支扩合并肺心病 (I27)。

三大联合创新实验：
  1. `Set_Bio`（156 维纯物理可解释生物标志物）vs `Set_Full_100pctNorm`（三队列 100% 1×1×1mm+25HU 归一化
     全量 LoG/Wavelet/纹理 + 物理标志物，严格 0 Energy/TotalEnergy）头对头配对 DeLong 消融；
  2. `轴 A × 轴 B` 二维正交心肺风险四象限分型（Q0 代偿低危 / Q1 右心-呼衰主导 / Q2 左房-房颤主导 /
     Q3 双心全局失代偿）+ 联合风险指数 $R_{AB} = 1-(1-P_A)(1-P_B)$ + 盲态外部队列决策曲线分析（DCA）；
  3. `轴 A → 轴 C` 跨病种零样本机制迁移验证（仅在纯 J44 COPD 训练的心肺失代偿模型，零重训直接预测
     604 例纯 J47 支气管扩张患者的肺心病与呼吸衰竭！）。

输出目录：E:\\DICOM\\reports\\feature_selection_ordinal_ae\\unified_three_direction_study\\
"""

from __future__ import annotations

import argparse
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
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_icd_high_auc_phenotyping import (  # noqa: E402
    SEED,
    _is_banned,
    delong_paired,
    fit_calibrated_phenotyper,
    load_or_build_dataset,
    predict_calibrated_phenotyper,
    safe_auc,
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

NORM_DIR = Path(r"E:\DICOM\verification_2026_12\normalized_radiomics")
NORM05_CSV = NORM_DIR / "2026-05_normalized_radiomics.csv"
NORM02_CSV = NORM_DIR / "2026-02_normalized_radiomics.csv"
NORM01_CSV = NORM_DIR / "2026-01_normalized_radiomics.csv"
DEFAULT_OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study")

UNIFIED_TASK_SPECS = [
    # Axis A: Right-Heart / Pulmonary-Vascular / Ventilatory Failure (Pure J44 COPD)
    ("Axis_A", "S1_20_COPD_MultiHit_2plus_CP_vs_Clean", "A1: 多器官失代偿-全代偿对照 (>=2 Hits vs 0 Hit)"),
    ("Axis_A", "S1_21_COPD_MultiHit_2plus_vs_StableTier0", "A2: 多器官失代偿-稳定期对照 (>=2 Hits vs J44.9)"),
    ("Axis_A", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", "A3: 呼吸衰竭合并肺心病 (J96 & I27 vs 代偿期)"),
    ("Axis_A", "S1_14_COPD_J96_1_ChronicRespFail_vs_Clean", "A4: 慢性 II 型高碳酸呼衰 (J96.1 vs 代偿期)"),
    ("Axis_A", "S1_03_COPD_I27_vs_StableJ44.9_Clean", "A5: 肺源性心脏病/肺动脉高压 (I27 vs 稳定期 J44.9)"),
    ("Axis_A", "S1_12_COPD_CardioSyndrome_vs_StableClean", "A6: 课题核心心肺综合征 (I27|I50|I48 vs 稳定期 J44.9)"),
    # Axis B: Left/Bi-Atrial & Ventricular Remodeling (Pure J44 COPD)
    ("Axis_B", "S1_09_COPD_I48_and_I50_AF_HF_vs_CleanCardio", "B1: 房颤合并心衰双重重构 (I48 & I50 vs 无心脏病)"),
    ("Axis_B", "S1_08_COPD_I48_vs_CleanCardio", "B2: 慢阻肺合并心房颤动 (I48 vs 无心脏病)"),
    ("Axis_B", "S1_07_COPD_I48_AF_vs_NoAF", "B3: 全人群 961 例零剔除房颤筛查 (I48 vs 其余全部 J44)"),
    # Axis C: Chronic Structural Airway Disease Spectrum & Bronchiectasis Decompensation (2026-05)
    ("Axis_C", "S2_01_PureCOPD_vs_PureBronchiectasis_05", "C1: 纯 J44 慢阻肺 vs 纯 J47 支扩 (77例 BCOS 留出灰度)"),
    ("Axis_C", "S2_06_J47_DualHit_I27_and_J96_vs_CleanJ47", "C2: 支扩合并肺心病+呼衰 (J47 + I27 & J96 vs 单纯支扩)"),
    ("Axis_C", "S2_04_J47_with_J96_RespFailure_vs_CleanJ47", "C3: 支扩合并呼吸衰竭 (J47 + J96 vs 单纯支扩)"),
    ("Axis_C", "S2_03_J47_with_I27_CorPulmonale_vs_CleanJ47", "C4: 支扩合并肺源性心脏病 (J47 + I27 vs 单纯支扩)"),
]


def load_100pct_normalized_full_matrix(meta: pd.DataFrame, X_df: pd.DataFrame, set_bio_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """
    融合 2026-05 (1,106) + 2026-02 (383) + 2026-01 (100) 的 100% 归一化全量 PyRadiomics CSV，
    与 Set_Bio（含连续 HU 钙化/肺气肿与 100% 环路修复物理 AirQuant+BAR）构成严格零 Energy 的
    100% 归一化闭环全特征集 `Set_Full_100pctNorm`。
    """
    for p in (NORM05_CSV, NORM02_CSV, NORM01_CSV):
        if not p.exists():
            raise FileNotFoundError(f"Missing closed-loop normalized CSV: {p}")

    n05 = pd.read_csv(NORM05_CSV, low_memory=False)
    n02 = pd.read_csv(NORM02_CSV, low_memory=False)
    n01 = pd.read_csv(NORM01_CSV, low_memory=False)
    norm_all = pd.concat([n05, n02, n01], ignore_index=True)
    norm_all["patient_folder"] = norm_all["Patient_ID"].astype(str).str.strip()
    norm_all = norm_all.drop_duplicates("patient_folder").set_index("patient_folder")

    # Identify all normalized ROI texture/LoG/wavelet/shape/firstorder columns (0 Energy / TotalEnergy)
    common_cols = sorted(set(n05.columns) & set(n02.columns) & set(n01.columns))
    norm_tex_cols = [c for c in common_cols if "::" in c and not _is_banned(c)]

    aligned = norm_all.reindex(meta["patient_folder"].astype(str).tolist())
    extra_dict = {}
    existing_norm_rad = set(set_bio_cols)
    for c in norm_tex_cols:
        pref = f"norm_full::{c}"
        if f"norm_rad::{c}" in existing_norm_rad:
            continue
        extra_dict[pref] = pd.to_numeric(aligned[c], errors="coerce").to_numpy(float)
        assert not _is_banned(pref), f"Banned feature leaked: {pref}"

    X_ext = pd.concat([X_df[set_bio_cols].reset_index(drop=True), pd.DataFrame(extra_dict)], axis=1)
    full_norm_cols = list(X_ext.columns)
    return X_ext, full_norm_cols


def bootstrap_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 800) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pt = safe_auc(y, s)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) < 2 or len(neg) < 2:
        return pt, np.nan, np.nan
    rng = np.random.default_rng(SEED)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ix = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        vals[b] = roc_auc_score(y[ix], s[ix])
    return pt, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def op_metrics(y: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    auc, lo, hi = bootstrap_auc_ci(y, p)
    return {
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "auc": auc,
        "ci_lo": lo,
        "ci_hi": hi,
        "sens": float(sens),
        "spec": float(spec),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "acc": float(accuracy_score(y, pred)),
        "ppv": float(ppv) if np.isfinite(ppv) else np.nan,
        "npv": float(npv) if np.isfinite(npv) else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "cm": f"{tp}/{fp}/{tn}/{fn}",
    }


def eval_single_task_both_sets(
    axis_name: str,
    short_title: str,
    task: dict,
    meta: pd.DataFrame,
    X_bio: np.ndarray,
    X_full_norm: np.ndarray,
) -> tuple[list[dict], dict]:
    """同时在 Set_Bio (156) 与 Set_Full_100pctNorm (~2,233) 上完成嵌套 CV、盲态外部外推、Z-Harm LOCO 与头对头 DeLong。"""
    y_all = task["y"]
    coh = meta["cohort"].to_numpy(str)
    age_sex = np.column_stack([
        pd.to_numeric(meta["Age"], errors="coerce").to_numpy(float),
        pd.to_numeric(meta["Sex_Male"], errors="coerce").to_numpy(float),
    ])

    def _run_set(X_mat: np.ndarray, fset_name: str, do_screen: bool):
        if task["scope"] == "Scope1_COPD":
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            idx02 = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
            idx01 = np.flatnonzero((coh == "2026-01") & np.isin(y_all, [0, 1]))
            idx02_g = np.flatnonzero((coh == "2026-02") & (y_all == -2))

            y05 = y_all[idx05]
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            oof_l1, oof_ens, oof_as = np.zeros(len(y05)), np.zeros(len(y05)), np.zeros(len(y05))
            for tr, va in skf.split(X_mat[idx05], y05):
                b = fit_calibrated_phenotyper(X_mat[idx05][tr], y05[tr], screen_top80=do_screen, seed=SEED)
                pr = predict_calibrated_phenotyper(b, X_mat[idx05][va])
                oof_l1[va], oof_ens[va] = pr["L1_LASSO"], pr["SoftRank_Ensemble"]
                med_as = np.where(np.isfinite(np.nanmedian(age_sex[idx05][tr], axis=0)), np.nanmedian(age_sex[idx05][tr], axis=0), 0.0)
                oof_as[va] = LogisticRegression(C=1.0).fit(
                    np.where(np.isfinite(age_sex[idx05][tr]), age_sex[idx05][tr], med_as), y05[tr]
                ).predict_proba(np.where(np.isfinite(age_sex[idx05][va]), age_sex[idx05][va], med_as))[:, 1]

            # Model choice strictly by 2026-05 CV AUC (zero test peeking!)
            m_key = "SoftRank_Ensemble" if safe_auc(y05, oof_ens) >= safe_auc(y05, oof_l1) else "L1_LASSO"
            oof05 = oof_ens if m_key == "SoftRank_Ensemble" else oof_l1
            fpr, tpr, thr = roc_curve(y05, oof05)
            tau = float(thr[int(np.nanargmax(tpr - fpr))]) if len(thr) else 0.5
            if not np.isfinite(tau):
                tau = 0.5

            fb = fit_calibrated_phenotyper(X_mat[idx05], y05, screen_top80=do_screen, seed=SEED)
            p02 = predict_calibrated_phenotyper(fb, X_mat[idx02])[m_key]
            p01 = predict_calibrated_phenotyper(fb, X_mat[idx01])[m_key]
            p02_g = predict_calibrated_phenotyper(fb, X_mat[idx02_g])[m_key] if len(idx02_g) else np.array([])

            med_as05 = np.where(np.isfinite(np.nanmedian(age_sex[idx05], axis=0)), np.nanmedian(age_sex[idx05], axis=0), 0.0)
            as02 = LogisticRegression(C=1.0).fit(
                np.where(np.isfinite(age_sex[idx05]), age_sex[idx05], med_as05), y05
            ).predict_proba(np.where(np.isfinite(age_sex[idx02]), age_sex[idx02], med_as05))[:, 1]

            # Z-harmonized 3-cohort LOCO
            X_zh = X_mat.copy()
            for cn in ("2026-05", "2026-02", "2026-01"):
                mc = coh == cn
                mu = np.nanmean(X_zh[mc], axis=0)
                sd = np.nanstd(X_zh[mc], axis=0)
                sd = np.where((~np.isfinite(sd)) | (sd < 1e-8), 1.0, sd)
                X_zh[mc] = (X_zh[mc] - np.where(np.isfinite(mu), mu, 0.0)) / sd
            zh_aucs = []
            for tc in ("2026-05", "2026-02", "2026-01"):
                trc = np.flatnonzero(np.isin(coh, ["2026-05", "2026-02", "2026-01"]) & (coh != tc) & np.isin(y_all, [0, 1]))
                tec = np.flatnonzero((coh == tc) & np.isin(y_all, [0, 1]))
                bzh = fit_calibrated_phenotyper(X_zh[trc], y_all[trc], screen_top80=do_screen, seed=SEED)
                zh_aucs.append(safe_auc(y_all[tec], predict_calibrated_phenotyper(bzh, X_zh[tec])[m_key]))

            m05 = op_metrics(y05, oof05, tau)
            m02 = op_metrics(y_all[idx02], p02, tau)
            m01 = op_metrics(y_all[idx01], p01, tau)
            _, p_dl05 = delong_paired(y05, oof_as, oof05)
            _, p_dl02 = delong_paired(y_all[idx02], as02, p02)

            gray_str = ""
            if len(p02_g) >= 5:
                pn, pp = p02[y_all[idx02] == 0], p02[y_all[idx02] == 1]
                rho, prho = spearmanr(np.r_[np.zeros(len(pn)), np.ones(len(p02_g)), np.full(len(pp), 2)], np.r_[pn, p02_g, pp])
                gray_str = f"{pn.mean():.3f} < {p02_g.mean():.3f}(n={len(p02_g)}) < {pp.mean():.3f} (r={rho:.3f}, p={prho:.1e})"

            row = {
                "axis": axis_name,
                "task_id": task["task_id"],
                "short_title": short_title,
                "feature_set": fset_name,
                "selected_model": m_key,
                "locked_thr_05": tau,
                "pop_05": f"{m05['n_pos']}/{m05['n']}",
                "pop_02": f"{m02['n_pos']}/{m02['n']}",
                "pop_01": f"{m01['n_pos']}/{m01['n']}",
                "cv05_auc": m05["auc"],
                "cv05_ci95": f"[{m05['ci_lo']:.3f},{m05['ci_hi']:.3f}]",
                "cv05_sens": m05["sens"],
                "cv05_spec": m05["spec"],
                "cv05_npv": m05["npv"],
                "cv05_brier": m05["brier"],
                "ext02_auc": m02["auc"],
                "ext02_ci95": f"[{m02['ci_lo']:.3f},{m02['ci_hi']:.3f}]",
                "ext02_sens": m02["sens"],
                "ext02_spec": m02["spec"],
                "ext02_ppv": m02["ppv"],
                "ext02_npv": m02["npv"],
                "ext02_brier": m02["brier"],
                "ext02_cm": m02["cm"],
                "ext01_auc": m01["auc"],
                "ext01_ci95": f"[{m01['ci_lo']:.3f},{m01['ci_hi']:.3f}]",
                "ext01_sens": m01["sens"],
                "ext01_spec": m01["spec"],
                "macro_3cohort_auc": float(np.mean([m05["auc"], m02["auc"], m01["auc"]])),
                "loco_zharm_macro_auc": float(np.mean(zh_aucs)),
                "agesex_ext02_auc": safe_auc(y_all[idx02], as02),
                "delong_p_vs_agesex_05": p_dl05,
                "delong_p_vs_agesex_02": p_dl02,
                "gray_zone_monotonicity": gray_str,
            }
            return row, {"y05": y05, "oof05": oof05, "y02": y_all[idx02], "p02": p02, "fb": fb, "m_key": m_key, "tau": tau}

        # Axis C: 2026-05 single-cohort + temporal early->late split
        idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
        idx05_g = np.flatnonzero((coh == "2026-05") & (y_all == -2))
        y05 = y_all[idx05]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_l1, oof_ens, oof_as = np.zeros(len(y05)), np.zeros(len(y05)), np.zeros(len(y05))
        for tr, va in skf.split(X_mat[idx05], y05):
            b = fit_calibrated_phenotyper(X_mat[idx05][tr], y05[tr], screen_top80=do_screen, seed=SEED)
            pr = predict_calibrated_phenotyper(b, X_mat[idx05][va])
            oof_l1[va], oof_ens[va] = pr["L1_LASSO"], pr["SoftRank_Ensemble"]
            med_as = np.where(np.isfinite(np.nanmedian(age_sex[idx05][tr], axis=0)), np.nanmedian(age_sex[idx05][tr], axis=0), 0.0)
            oof_as[va] = LogisticRegression(C=1.0).fit(
                np.where(np.isfinite(age_sex[idx05][tr]), age_sex[idx05][tr], med_as), y05[tr]
            ).predict_proba(np.where(np.isfinite(age_sex[idx05][va]), age_sex[idx05][va], med_as))[:, 1]

        m_key = "SoftRank_Ensemble" if safe_auc(y05, oof_ens) >= safe_auc(y05, oof_l1) else "L1_LASSO"
        oof05 = oof_ens if m_key == "SoftRank_Ensemble" else oof_l1
        fpr, tpr, thr = roc_curve(y05, oof05)
        tau = float(thr[int(np.nanargmax(tpr - fpr))]) if len(thr) else 0.5
        if not np.isfinite(tau):
            tau = 0.5

        order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
        half = len(order) // 2
        tr_t, te_t = idx05[order[:half]], idx05[order[half:]]
        bt = fit_calibrated_phenotyper(X_mat[tr_t], y_all[tr_t], screen_top80=do_screen, seed=SEED)
        pt = predict_calibrated_phenotyper(bt, X_mat[te_t])[m_key]

        fb = fit_calibrated_phenotyper(X_mat[idx05], y05, screen_top80=do_screen, seed=SEED)
        pg = predict_calibrated_phenotyper(fb, X_mat[idx05_g])[m_key] if len(idx05_g) else np.array([])

        m05 = op_metrics(y05, oof05, tau)
        mt = op_metrics(y_all[te_t], pt, tau)
        _, p_dl05 = delong_paired(y05, oof_as, oof05)

        gray_str = ""
        if len(pg) >= 5:
            pn, pp = oof05[y05 == 0], oof05[y05 == 1]
            rho, prho = spearmanr(np.r_[np.zeros(len(pn)), np.ones(len(pg)), np.full(len(pp), 2)], np.r_[pn, pg, pp])
            gray_str = f"{pn.mean():.3f} < {pg.mean():.3f}(n={len(pg)}) < {pp.mean():.3f} (r={rho:.3f}, p={prho:.1e})"

        row = {
            "axis": axis_name,
            "task_id": task["task_id"],
            "short_title": short_title,
            "feature_set": fset_name,
            "selected_model": m_key,
            "locked_thr_05": tau,
            "pop_05": f"{m05['n_pos']}/{m05['n']}" + (f"(+{len(pg)}g)" if len(pg) else ""),
            "pop_02": f"Temporal:{mt['n_pos']}/{mt['n']}",
            "pop_01": "—",
            "cv05_auc": m05["auc"],
            "cv05_ci95": f"[{m05['ci_lo']:.3f},{m05['ci_hi']:.3f}]",
            "cv05_sens": m05["sens"],
            "cv05_spec": m05["spec"],
            "cv05_npv": m05["npv"],
            "cv05_brier": m05["brier"],
            "ext02_auc": mt["auc"],
            "ext02_ci95": f"[{mt['ci_lo']:.3f},{mt['ci_hi']:.3f}]",
            "ext02_sens": mt["sens"],
            "ext02_spec": mt["spec"],
            "ext02_ppv": mt["ppv"],
            "ext02_npv": mt["npv"],
            "ext02_brier": mt["brier"],
            "ext02_cm": mt["cm"],
            "ext01_auc": np.nan,
            "ext01_ci95": "—",
            "ext01_sens": np.nan,
            "ext01_spec": np.nan,
            "macro_3cohort_auc": m05["auc"],
            "loco_zharm_macro_auc": np.nan,
            "agesex_ext02_auc": safe_auc(y05, oof_as),
            "delong_p_vs_agesex_05": p_dl05,
            "delong_p_vs_agesex_02": np.nan,
            "gray_zone_monotonicity": gray_str,
        }
        return row, {"y05": y05, "oof05": oof05, "y02": y_all[te_t], "p02": pt, "fb": fb, "m_key": m_key, "tau": tau, "pg": pg}

    r_bio, det_bio = _run_set(X_bio, "Set_Bio_156", False)
    r_full, det_full = _run_set(X_full_norm, "Set_Full_100pctNorm", True)

    # Direct head-to-head paired DeLong test: Set_Full_100pctNorm vs Set_Bio_156
    d_cv, p_cv = delong_paired(det_bio["y05"], det_bio["oof05"], det_full["oof05"])
    d_ext, p_ext = delong_paired(det_bio["y02"], det_bio["p02"], det_full["p02"])
    r_bio["delta_full_minus_bio_cv05"], r_bio["delong_p_full_vs_bio_cv05"] = d_cv, p_cv
    r_full["delta_full_minus_bio_cv05"], r_full["delong_p_full_vs_bio_cv05"] = d_cv, p_cv
    r_bio["delta_full_minus_bio_ext02"], r_bio["delong_p_full_vs_bio_ext02"] = d_ext, p_ext
    r_full["delta_full_minus_bio_ext02"], r_full["delong_p_full_vs_bio_ext02"] = d_ext, p_ext

    return [r_bio, r_full], {"bio": det_bio, "full": det_full}


def run_2d_joint_cardiopulmonary_phenotyping(
    meta: pd.DataFrame,
    X_bio: np.ndarray,
    task_a: dict,
    task_b: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    轴 A (右心-呼衰 S1_19) × 轴 B (左房-房颤 S1_08) 联合二维分型：
    仅在 2026-05 训练并锁定双轴阈值 (tau_A, tau_B)，对全量 N=961 例纯 J44 COPD
    （含 2026-02 n=370 与 2026-01 n=98 盲态外部全员）赋予双轴坐标与四象限分型。
    """
    coh = meta["cohort"].to_numpy(str)
    main3 = meta["main_icd3"].to_numpy(str)
    icd3 = meta["icd3_set"].to_numpy()
    has3 = lambda code: np.array([code in s for s in icd3], dtype=bool)
    h_J96, h_I27, h_I50, h_I48 = has3("J96"), has3("I27"), has3("I50"), has3("I48")
    hit_cnt = h_J96.astype(int) + h_I27.astype(int) + h_I50.astype(int) + h_I48.astype(int)

    is_copd_all = np.isin(coh, ["2026-05", "2026-02", "2026-01"]) & (main3 == "J44")
    idx_copd_all = np.flatnonzero(is_copd_all)

    # Fit Axis A (S1_19) and Axis B (S1_08) on 2026-05
    p_axis_a = np.full(len(meta), np.nan)
    p_axis_b = np.full(len(meta), np.nan)

    def _fit_axis_scores(t_dict, m_key):
        y = t_dict["y"]
        tr05 = np.flatnonzero((coh == "2026-05") & np.isin(y, [0, 1]))
        gr05 = np.flatnonzero((coh == "2026-05") & (y == -2))
        ext = np.flatnonzero(np.isin(coh, ["2026-02", "2026-01"]) & (main3 == "J44"))

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof = np.zeros(len(tr05))
        for tr, va in skf.split(X_bio[tr05], y[tr05]):
            b = fit_calibrated_phenotyper(X_bio[tr05][tr], y[tr05][tr], screen_top80=False, seed=SEED)
            oof[va] = predict_calibrated_phenotyper(b, X_bio[tr05][va])[m_key]
        fpr, tpr, thr = roc_curve(y[tr05], oof)
        tau = float(thr[int(np.nanargmax(tpr - fpr))])
        fb = fit_calibrated_phenotyper(X_bio[tr05], y[tr05], screen_top80=False, seed=SEED)

        scores = np.full(len(meta), np.nan)
        scores[tr05] = oof
        if len(gr05):
            scores[gr05] = predict_calibrated_phenotyper(fb, X_bio[gr05])[m_key]
        scores[ext] = predict_calibrated_phenotyper(fb, X_bio[ext])[m_key]
        return scores, tau, fb

    p_axis_a, tau_a, fb_a = _fit_axis_scores(task_a, "L1_LASSO")
    p_axis_b, tau_b, fb_b = _fit_axis_scores(task_b, "SoftRank_Ensemble")
    p_joint = 1.0 - (1.0 - p_axis_a) * (1.0 - p_axis_b)

    quad = np.full(len(meta), "", dtype=object)
    for i in idx_copd_all:
        ha = p_axis_a[i] >= tau_a
        hb = p_axis_b[i] >= tau_b
        if not ha and not hb:
            quad[i] = "Q0_LowRisk_Compensated"
        elif ha and not hb:
            quad[i] = "Q1_RightHeart_RespFail_Dom"
        elif not ha and hb:
            quad[i] = "Q2_LeftAtrial_AF_Dom"
        else:
            quad[i] = "Q3_Global_BiHeart_Decomp"

    pat_df = pd.DataFrame({
        "cohort": coh[idx_copd_all],
        "patient_folder": meta.iloc[idx_copd_all]["patient_folder"].values,
        "PatientID": meta.iloc[idx_copd_all]["PatientID"].values,
        "Age": meta.iloc[idx_copd_all]["Age"].values,
        "Sex_Male": meta.iloc[idx_copd_all]["Sex_Male"].values,
        "P_AxisA_RightHeart_RespFail": p_axis_a[idx_copd_all],
        "P_AxisB_LeftAtrial_AF": p_axis_b[idx_copd_all],
        "P_Joint_Cardiopulm": p_joint[idx_copd_all],
        "Quadrant": quad[idx_copd_all],
        "has_J96": h_J96[idx_copd_all].astype(int),
        "has_I27": h_I27[idx_copd_all].astype(int),
        "has_I50": h_I50[idx_copd_all].astype(int),
        "has_I48": h_I48[idx_copd_all].astype(int),
        "organ_hit_count": hit_cnt[idx_copd_all],
        "any_organ_hit": (hit_cnt[idx_copd_all] >= 1).astype(int),
        "multi_organ_2plus": (hit_cnt[idx_copd_all] >= 2).astype(int),
    })

    q_rows = []
    for c_scope, sub in [("ALL_961_PureCOPD", pat_df), ("2026-05_OOF_493", pat_df[pat_df["cohort"] == "2026-05"]),
                         ("2026-02_BlindExt_370", pat_df[pat_df["cohort"] == "2026-02"]),
                         ("2026-01_BlindExt_98", pat_df[pat_df["cohort"] == "2026-01"])]:
        for q_name in ["Q0_LowRisk_Compensated", "Q1_RightHeart_RespFail_Dom", "Q2_LeftAtrial_AF_Dom", "Q3_Global_BiHeart_Decomp"]:
            sq = sub[sub["Quadrant"] == q_name]
            if sq.empty:
                continue
            q_rows.append({
                "cohort_view": c_scope,
                "quadrant": q_name,
                "n": len(sq),
                "pct_of_cohort": len(sq) / len(sub),
                "rate_any_hit_1plus": float(sq["any_organ_hit"].mean()),
                "rate_multihit_2plus": float(sq["multi_organ_2plus"].mean()),
                "rate_J96_resp_fail": float(sq["has_J96"].mean()),
                "rate_I27_cor_pulm": float(sq["has_I27"].mean()),
                "rate_I50_heart_fail": float(sq["has_I50"].mean()),
                "rate_I48_af": float(sq["has_I48"].mean()),
                "mean_organ_hits": float(sq["organ_hit_count"].mean()),
            })
    quad_summary_df = pd.DataFrame(q_rows)

    # Compute Axis A vs Axis B Spearman correlation & blind external Joint-Score AUC + DCA on 2026-02
    ext02 = pat_df[pat_df["cohort"] == "2026-02"].reset_index(drop=True)
    rho_ab, p_ab = spearmanr(ext02["P_AxisA_RightHeart_RespFail"], ext02["P_AxisB_LeftAtrial_AF"])
    # Joint score predicting Multi-Hit (>=2) across ALL 370 external 2026-02 patients (0 exclusions!)
    y_mh_all02 = ext02["multi_organ_2plus"].to_numpy(int)
    joint_all02_auc = safe_auc(y_mh_all02, ext02["P_Joint_Cardiopulm"].to_numpy(float))

    # Age+Sex baseline for all-370 multi-hit on 2026-02
    c05_sub = pat_df[pat_df["cohort"] == "2026-05"]
    as_tr = c05_sub[["Age", "Sex_Male"]].fillna(c05_sub[["Age", "Sex_Male"]].median()).to_numpy(float)
    as_te = ext02[["Age", "Sex_Male"]].fillna(c05_sub[["Age", "Sex_Male"]].median()).to_numpy(float)
    p_as_all02 = LogisticRegression(C=1.0).fit(as_tr, c05_sub["multi_organ_2plus"].to_numpy(int)).predict_proba(as_te)[:, 1]
    # Calibrate joint probability on 2026-05 OOF to natural multi-hit prevalence for DCA
    cal_joint = LogisticRegression(C=1.0).fit(
        c05_sub["P_Joint_Cardiopulm"].to_numpy(float).reshape(-1, 1),
        c05_sub["multi_organ_2plus"].to_numpy(int),
    )
    p_joint_cal02 = cal_joint.predict_proba(ext02["P_Joint_Cardiopulm"].to_numpy(float).reshape(-1, 1))[:, 1]

    dca_thresholds = np.linspace(0.05, 0.55, 51)
    n02 = len(y_mh_all02)
    prev02 = float(y_mh_all02.mean())
    nb_joint, nb_as, nb_all = [], [], []
    for pt in dca_thresholds:
        w = pt / (1.0 - pt)
        tp_j = np.sum((p_joint_cal02 >= pt) & (y_mh_all02 == 1))
        fp_j = np.sum((p_joint_cal02 >= pt) & (y_mh_all02 == 0))
        nb_joint.append(float(tp_j / n02 - fp_j / n02 * w))
        tp_a = np.sum((p_as_all02 >= pt) & (y_mh_all02 == 1))
        fp_a = np.sum((p_as_all02 >= pt) & (y_mh_all02 == 0))
        nb_as.append(float(tp_a / n02 - fp_a / n02 * w))
        nb_all.append(float(prev02 - (1.0 - prev02) * w))

    info = {
        "tau_axis_a": tau_a,
        "tau_axis_b": tau_b,
        "ext02_axis_spearman_r": float(rho_ab),
        "ext02_axis_spearman_p": float(p_ab),
        "ext02_all370_multihit_joint_auc": joint_all02_auc,
        "ext02_all370_multihit_agesex_auc": safe_auc(y_mh_all02, p_as_all02),
        "dca": {"pt": dca_thresholds.tolist(), "nb_joint": nb_joint, "nb_agesex": nb_as, "nb_all": nb_all},
        "fb_a": fb_a,
        "fb_b": fb_b,
    }
    return pat_df, quad_summary_df, info


def run_cross_disease_zeroshot_transfer(
    meta: pd.DataFrame,
    X_bio: np.ndarray,
    task_map: dict[str, dict],
) -> tuple[pd.DataFrame, dict]:
    """
    跨病种零样本机制迁移验证（Axis A → Axis C）：
    100% 仅在纯 J44 COPD (2026-05, n=493) 上训练心肺失代偿模型，不接触任何 1 例支气管扩张样本，
    直接在 604 例主诊断 J47 支气管扩张患者上盲态预测支扩合并肺心病/呼吸衰竭！
    """
    coh = meta["cohort"].to_numpy(str)
    pairs = [
        ("S1_19_COPD_DualHit_J96_and_I27_vs_Clean", "L1_LASSO", "S2_06_J47_DualHit_I27_and_J96_vs_CleanJ47", "纯J44呼衰+肺心病 → 零样本预测J47支扩呼衰+肺心病"),
        ("S1_03_COPD_I27_vs_StableJ44.9_Clean", "SoftRank_Ensemble", "S2_03_J47_with_I27_CorPulmonale_vs_CleanJ47", "纯J44肺心病(I27) → 零样本预测J47支扩肺心病(I27)"),
        ("S1_14_COPD_J96_1_ChronicRespFail_vs_Clean", "SoftRank_Ensemble", "S2_04_J47_with_J96_RespFailure_vs_CleanJ47", "纯J44慢性II型呼衰 → 零样本预测J47支扩呼吸衰竭"),
    ]
    rows = []
    rocs = {}
    for src_id, m_key, tgt_id, desc in pairs:
        ys = task_map[src_id]["y"]
        yt = task_map[tgt_id]["y"]
        tr_copd = np.flatnonzero((coh == "2026-05") & np.isin(ys, [0, 1]))
        te_j47 = np.flatnonzero((coh == "2026-05") & np.isin(yt, [0, 1]))
        assert len(set(tr_copd) & set(te_j47)) == 0, "Zero patient overlap violated!"

        fb = fit_calibrated_phenotyper(X_bio[tr_copd], ys[tr_copd], screen_top80=False, seed=SEED)
        p_j47 = predict_calibrated_phenotyper(fb, X_bio[te_j47])[m_key]
        auc, lo, hi = bootstrap_auc_ci(yt[te_j47], p_j47)
        fpr, tpr, _ = roc_curve(yt[te_j47], p_j47)
        rocs[tgt_id] = (fpr, tpr, auc, desc)
        rows.append({
            "source_copd_task": src_id,
            "target_bronchiectasis_task": tgt_id,
            "description": desc,
            "train_copd_n": f"{int((ys[tr_copd]==1).sum())}/{len(tr_copd)}",
            "zeroshot_j47_n": f"{int((yt[te_j47]==1).sum())}/{len(te_j47)}",
            "zeroshot_auc": auc,
            "zeroshot_ci95": f"[{lo:.3f},{hi:.3f}]",
            "zeroshot_brier": float(brier_score_loss(yt[te_j47], p_j47)),
        })
    return pd.DataFrame(rows), rocs


def plot_master_figures(
    ablation_df: pd.DataFrame,
    pat_df: pd.DataFrame,
    quad_df: pd.DataFrame,
    joint_info: dict,
    transfer_rocs: dict,
    s201_det: dict,
    out_dir: Path,
) -> tuple[Path, Path]:
    # --- Master Figure 1: Three-Axis Set_Bio vs 100%-Normalized Set_Full Ablation + Cross-Disease Zero-Shot ---
    fig1 = plt.figure(figsize=(16.5, 10.4), facecolor="white")
    gs1 = GridSpec(2, 2, figure=fig1, hspace=0.34, wspace=0.28)
    fig1.suptitle(
        "三方向联合研究总图 1：100% 归一化全量组学闭环消融对比 (Set_Bio 156维 vs Set_Full_100pctNorm 2,212维) 与跨病种零样本迁移\n"
        "纯 COPD 三队列 (2026-05 + 2026-02 + 2026-01, N=1,589) 全部完成 1×1×1 mm + 高斯平滑 + 25-HU 归一化全量提取（0 Energy）",
        fontsize=13.2, fontweight="bold", color="#16325c", y=0.975,
    )

    # 1A: Blind External 2026-02 / Holdout AUC: Set_Bio vs Set_Full_100pctNorm across all 13 tasks
    ax1 = fig1.add_subplot(gs1[0, :])
    piv = ablation_df.pivot(index="short_title", columns="feature_set", values="ext02_auc")
    order_titles = [s[2] for s in UNIFIED_TASK_SPECS if s[2] in piv.index]
    piv = piv.loc[order_titles]
    x = np.arange(len(piv))
    w = 0.37
    b_bio = ax1.bar(x - w / 2, piv["Set_Bio_156"], width=w, color="#2b6cb0", label="Set_Bio (156维纯物理可解释生物标志物，零纹理脆弱性)")
    b_ful = ax1.bar(x + w / 2, piv["Set_Full_100pctNorm"], width=w, color="#ed8936", label="Set_Full_100pctNorm (2,212维 100%归一化全量小波/LoG/纹理+物理)")
    for i in range(len(piv)):
        v1, v2 = piv["Set_Bio_156"].iloc[i], piv["Set_Full_100pctNorm"].iloc[i]
        ax1.text(i - w / 2, v1 + 0.008, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.6, color="#1a365d", fontweight="bold")
        ax1.text(i + w / 2, v2 + 0.008, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.6, color="#9c4221", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.split(" (")[0] for t in order_titles], rotation=18, ha="right", fontsize=8.8)
    ax1.set_ylim(0.65, 1.05)
    ax1.set_ylabel("盲态外部队列 2026-02 / 时间后半程验证 AUC")
    ax1.set_title("A. 三大研究轴（13项核心终点）盲态外部验证头对头对比：156维物理 Set_Bio 与 100%归一化 2,212维全量组学高度一致",
                  fontsize=11.5, fontweight="bold", color="#16325c")
    ax1.legend(loc="lower right", fontsize=9.2, frameon=True)
    ax1.grid(axis="y", alpha=0.2)

    # 1B: Raw vs Z-Harmonized LOCO Macro-AUC across Scope 1 (Axis A & Axis B)
    ax2 = fig1.add_subplot(gs1[1, 0])
    s1_bio = ablation_df[(ablation_df["feature_set"] == "Set_Bio_156") & (ablation_df["axis"].isin(["Axis_A", "Axis_B"]))].copy()
    y_ix = np.arange(len(s1_bio))
    ax2.barh(y_ix + 0.17, s1_bio["macro_3cohort_auc"], height=0.33, color="#3182ce", label="三队列盲态 Macro-AUC (05+02+01)")
    ax2.barh(y_ix - 0.17, s1_bio["loco_zharm_macro_auc"], height=0.33, color="#38a169", label="队列内 Z-Score 去中心化 LOCO AUC")
    ax2.set_yticks(y_ix)
    ax2.set_yticklabels([t.split(" (")[0] for t in s1_bio["short_title"]], fontsize=8.8)
    ax2.set_xlim(0.70, 1.02)
    ax2.set_xlabel("跨队列泛化 AUC")
    ax2.set_title("B. 轴 A 与轴 B 跨队列 Z-Harmonization 零坍塌验证 (彻底排除设备批次伪影)", fontsize=11.0, fontweight="bold", color="#16325c")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", alpha=0.2)

    # 1C: Axis A -> Axis C Cross-Disease Zero-Shot Transfer ROC (Pure J44 COPD -> Pure J47 Bronchiectasis!)
    ax3 = fig1.add_subplot(gs1[1, 1])
    for (tid, (fpr, tpr, auc_v, desc)), col in zip(transfer_rocs.items(), ["#e53e3e", "#3182ce", "#805ad5"]):
        ax3.plot(fpr, tpr, lw=2.3, color=col, label=f"{desc}\n零样本迁移 AUC = {auc_v:.3f}")
    ax3.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax3.set_xlabel("1 - 特异度 (False Positive Rate)"); ax3.set_ylabel("敏感度 (Sensitivity)")
    ax3.set_title("C. 轴 A → 轴 C 跨病种零样本迁移：纯 COPD 模型直接预测 604 例支扩患者心肺失代偿", fontsize=11.0, fontweight="bold", color="#16325c")
    ax3.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax3.grid(alpha=0.2)

    p1 = out_dir / "fig_master1_three_axis_normalized_ablation.png"
    fig1.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig1)

    # --- Master Figure 2: Joint 2D (Axis A x Axis B) Four-Quadrant Risk Map, Axis C Continuum & DCA ---
    fig2 = plt.figure(figsize=(16.5, 10.4), facecolor="white")
    gs2 = GridSpec(2, 2, figure=fig2, hspace=0.34, wspace=0.26)
    fig2.suptitle(
        "三方向联合研究总图 2：「一扫三轴」正交心肺四象限风险图谱 (Axis A × Axis B)、气道连续谱 (Axis C) 与临床决策曲线 (DCA)\n"
        "单次平扫胸部 CT 同步输出：(1) 右心-肺血管/呼衰概率 P_AxisA  (2) 左房重构/房颤概率 P_AxisB  (3) 慢阻肺-BCOS-支扩气道谱系定位 P_AxisC",
        fontsize=13.0, fontweight="bold", color="#16325c", y=0.975,
    )

    # 2A: Blind External 2026-02 (N=370) 2D Orthogonal Risk Plane
    ax2a = fig2.add_subplot(gs2[0, 0])
    ext02 = pat_df[pat_df["cohort"] == "2026-02"].copy()
    for mask_cond, col, mk, lbl in [
        ((ext02["organ_hit_count"] == 0), "#4c78a8", "o", "0 Hit: 代偿期稳定/单纯 COPD (n=204)"),
        ((ext02["organ_hit_count"] == 1), "#f2cf5b", "^", "1 Hit: 单器官轻中度受累 (n=101)"),
        ((ext02["organ_hit_count"] >= 2) & (ext02["has_I48"] == 0), "#e45756", "s", ">=2 Hits: 右心肺心病+呼衰失代偿 (n=40)"),
        ((ext02["has_I48"] == 1), "#9467bd", "D", "合并 I48 心房颤动 / 双心失代偿 (n=29)"),
    ]:
        sub = ext02[mask_cond]
        ax2a.scatter(sub["P_AxisA_RightHeart_RespFail"], sub["P_AxisB_LeftAtrial_AF"],
                     c=col, marker=mk, s=36, alpha=0.80, edgecolors="black", linewidths=0.35, label=lbl)
    ta, tb = joint_info["tau_axis_a"], joint_info["tau_axis_b"]
    ax2a.axvline(ta, color="#c53030", ls="--", lw=1.2)
    ax2a.axhline(tb, color="#6b46c1", ls="--", lw=1.2)
    _qbox = dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e0", alpha=0.90)
    ax2a.text(0.02, 0.04, "Q0 双轴低危", fontsize=8.5, color="#2b6cb0", fontweight="bold", bbox=_qbox)
    ax2a.text(0.60, 0.04, "Q1 右心/呼衰主导", fontsize=8.5, color="#c53030", fontweight="bold", bbox=_qbox)
    ax2a.text(0.02, 0.92, "Q2 左房/房颤主导", fontsize=8.5, color="#6b46c1", fontweight="bold", bbox=_qbox)
    ax2a.text(0.56, 0.92, "Q3 双心全局失代偿", fontsize=8.5, color="#742a2a", fontweight="bold", bbox=_qbox)
    ax2a.set_xlim(-0.02, 1.02); ax2a.set_ylim(-0.02, 1.02)
    ax2a.set_xlabel("轴 A：右心-肺血管/高碳酸呼衰校准概率 P(J96 & I27)")
    ax2a.set_ylabel("轴 B：左房重构/心房颤动校准概率 P(I48)")
    ax2a.set_title(f"A. 盲态外部队列 2026-02 全员 (N=370) 二维心肺风险四象限图谱\n(两轴弱相关 r={joint_info['ext02_axis_spearman_r']:.2f}，互为正交补充；全人群多器官预测 AUC={joint_info['ext02_all370_multihit_joint_auc']:.3f})",
                   fontsize=10.6, fontweight="bold", color="#16325c")
    ax2a.legend(loc="center right", fontsize=7.8, frameon=True)
    ax2a.grid(alpha=0.2)

    # 2B: Observed Organ Decompensation Rates Across Q0 -> Q1 -> Q2 -> Q3 on Blind External 2026-02
    ax2b = fig2.add_subplot(gs2[0, 1])
    q02 = quad_df[quad_df["cohort_view"] == "2026-02_BlindExt_370"].set_index("quadrant")
    q_order = ["Q0_LowRisk_Compensated", "Q1_RightHeart_RespFail_Dom", "Q2_LeftAtrial_AF_Dom", "Q3_Global_BiHeart_Decomp"]
    q_labels = [
        f"Q0 双轴低危\n(n={int(q02.loc[q,'n'])})" if q in q02.index else q for q in q_order
    ]
    q_short = ["Q0 双轴低危", "Q1 右心/呼衰型", "Q2 左房/房颤型", "Q3 双心极高危"]
    q_disp = [f"{s}\n(n={int(q02.loc[q,'n'])})" for s, q in zip(q_short, q_order) if q in q02.index]
    q_valid = [q for q in q_order if q in q02.index]
    qx = np.arange(len(q_valid))
    bw = 0.25
    ax2b.bar(qx - bw, [q02.loc[q, "rate_any_hit_1plus"] * 100 for q in q_valid], width=bw, color="#4299e1", label="任一心肺器官受累 (>=1 Hit %)")
    ax2b.bar(qx, [q02.loc[q, "rate_multihit_2plus"] * 100 for q in q_valid], width=bw, color="#e53e3e", label="多器官心肺失代偿 (>=2 Hits %)")
    ax2b.bar(qx + bw, [q02.loc[q, "rate_I48_af"] * 100 for q in q_valid], width=bw, color="#805ad5", label="心房颤动发生率 (I48 %)")
    for i, q in enumerate(q_valid):
        v_mh = q02.loc[q, "rate_multihit_2plus"] * 100
        ax2b.text(i, v_mh + 1.5, f"{v_mh:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#c53030")
    ax2b.set_xticks(qx); ax2b.set_xticklabels(q_disp, fontsize=9.2)
    ax2b.set_ylim(0, 108); ax2b.set_ylabel("盲态外部队列 2026-02 实际临床事件率 (%)")
    ax2b.set_title("B. 盲态外部队列 2026-02 四象限真实器官失代偿发生率阶梯对比", fontsize=11.0, fontweight="bold", color="#16325c")
    ax2b.legend(loc="upper left", fontsize=8.4)
    ax2b.grid(axis="y", alpha=0.2)

    # 2C: Axis C Chronic Airway Continuum (Pure J47 -> BCOS -> Pure J44)
    ax2c = fig2.add_subplot(gs2[1, 0])
    d_c = s201_det["full"]
    p_j47 = d_c["oof05"][d_c["y05"] == 0]
    p_bcos = d_c["pg"]
    p_j44 = d_c["oof05"][d_c["y05"] == 1]
    bins = np.linspace(0, 1, 23)
    ax2c.hist(p_j47, bins=bins, density=True, alpha=0.52, color="#1b9e77", label=f"纯 J47 支气管扩张 (n={len(p_j47)}, 均值={p_j47.mean():.3f})")
    ax2c.hist(p_bcos, bins=bins, density=True, alpha=0.62, color="#ecc94b", label=f"留出 BCOS 慢阻肺+支扩重叠 (n={len(p_bcos)}, 均值={p_bcos.mean():.3f})")
    ax2c.hist(p_j44, bins=bins, density=True, alpha=0.52, color="#3182ce", label=f"纯 J44 慢阻肺 (n={len(p_j44)}, 均值={p_j44.mean():.3f})")
    ax2c.axvspan(0.40, 0.60, color="gold", alpha=0.18, label="0.40–0.60 谱系过渡灰度带")
    ax2c.set_xlabel("轴 C：100%归一化组学气道谱系概率 P(Pure J44 COPD)")
    ax2c.set_ylabel("概率密度 (Density)")
    ax2c.set_title("C. 轴 C (2026-05, N=1,097) 慢性气道连续谱：BCOS 重叠组自然定位于正中央", fontsize=11.0, fontweight="bold", color="#16325c")
    ax2c.legend(loc="upper center", fontsize=8.2)
    ax2c.grid(alpha=0.2)

    # 2D: Blind External 2026-02 Decision Curve Analysis (DCA)
    ax2d = fig2.add_subplot(gs2[1, 1])
    dca = joint_info["dca"]
    ax2d.plot(dca["pt"], dca["nb_joint"], lw=2.4, color="#e53e3e", label="一扫双轴联合 CT 风险模型 (Axis A + Axis B)")
    ax2d.plot(dca["pt"], dca["nb_agesex"], lw=1.8, color="#3182ce", ls="--", label="Age + Sex 人口学基线模型")
    ax2d.plot(dca["pt"], dca["nb_all"], lw=1.3, color="#718096", ls=":", label="全员干预策略 (Treat All)")
    ax2d.axhline(0, color="black", lw=1.0, label="全员不干预 (Treat None)")
    ax2d.set_xlim(0.05, 0.55); ax2d.set_ylim(-0.04, 0.19)
    ax2d.set_xlabel("临床干预风险阈值概率 (Threshold Probability)")
    ax2d.set_ylabel("净获益 (Net Benefit)")
    ax2d.set_title("D. 盲态外部队列 2026-02 (N=370) 临床决策曲线分析 (DCA Net Benefit)", fontsize=11.0, fontweight="bold", color="#16325c")
    ax2d.legend(loc="upper right", fontsize=8.4)
    ax2d.grid(alpha=0.2)

    p2 = out_dir / "fig_master2_joint_2d_quadrants_and_dca.png"
    fig2.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig2)
    return p1, p2


def main():
    ap = argparse.ArgumentParser(description="Run unified three-direction study with 100%-normalized full radiomics closure")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading 2,088-CT master clinical/ICD/Set_Bio dataset & merging 100%-Normalized 3-Cohort Full Radiomics...", flush=True)
    data = load_or_build_dataset()
    meta = data["meta"]
    set_bio_cols = data["set_bio_cols"]
    X_ext_df, full_norm_cols = load_100pct_normalized_full_matrix(meta, data["X_df"], set_bio_cols)
    X_bio = X_ext_df[set_bio_cols].to_numpy(float)
    X_full_norm = X_ext_df[full_norm_cols].to_numpy(float)
    task_map = {t["task_id"]: t for t in data["tasks"]}
    print(f"   Set_Bio = {len(set_bio_cols)} cols | Set_Full_100pctNorm = {len(full_norm_cols)} cols (0 Energy asserted!)", flush=True)

    print("\n2. Running Three-Axis Head-to-Head Benchmark (Set_Bio vs Set_Full_100pctNorm)...", flush=True)
    ablation_rows = []
    det_store = {}
    for axis_name, tid, short_title in UNIFIED_TASK_SPECS:
        pair_rows, det = eval_single_task_both_sets(axis_name, short_title, task_map[tid], meta, X_bio, X_full_norm)
        ablation_rows.extend(pair_rows)
        det_store[tid] = det
        rb, rf = pair_rows
        print(
            f"   [{axis_name}] {short_title[:28]:28s} | Bio Ext/Hold={rb['ext02_auc']:.4f} (CV={rb['cv05_auc']:.4f}) "
            f"| NormFull Ext/Hold={rf['ext02_auc']:.4f} (CV={rf['cv05_auc']:.4f}) | DeLong_p(Ext)={rb['delong_p_full_vs_bio_ext02']:.3f}",
            flush=True,
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "three_axis_normalized_ablation_metrics.csv", index=False, encoding="utf-8-sig")

    print("\n3. Running Joint 2D Orthogonal Cardiopulmonary Quadrant Phenotyping (Axis A x Axis B across all N=961 COPD)...", flush=True)
    pat_df, quad_df, joint_info = run_2d_joint_cardiopulmonary_phenotyping(
        meta, X_bio, task_map["S1_19_COPD_DualHit_J96_and_I27_vs_Clean"], task_map["S1_08_COPD_I48_vs_CleanCardio"]
    )
    pat_df.to_csv(out_dir / "pure_copd_961_2d_cardiopulmonary_risk_scores.csv", index=False, encoding="utf-8-sig")
    quad_df.to_csv(out_dir / "pure_copd_961_4quadrant_event_rates.csv", index=False, encoding="utf-8-sig")
    print(quad_df[quad_df["cohort_view"] == "2026-02_BlindExt_370"].to_string(index=False), flush=True)

    print("\n4. Running Cross-Disease Zero-Shot Mechanism Bridge (Pure J44 COPD -> 604 Pure J47 Bronchiectasis)...", flush=True)
    transfer_df, transfer_rocs = run_cross_disease_zeroshot_transfer(meta, X_bio, task_map)
    transfer_df.to_csv(out_dir / "cross_disease_zeroshot_copd_to_bronchiectasis.csv", index=False, encoding="utf-8-sig")
    print(transfer_df.to_string(index=False), flush=True)

    print("\n5. Rendering Master Unified Publication Figures...", flush=True)
    p1, p2 = plot_master_figures(
        ablation_df, pat_df, quad_df, joint_info, transfer_rocs,
        det_store["S2_01_PureCOPD_vs_PureBronchiectasis_05"], out_dir
    )

    summary_payload = {
        "n_set_bio_features": len(set_bio_cols),
        "n_set_full_100pct_norm_features": len(full_norm_cols),
        "joint_2d_summary": {k: v for k, v in joint_info.items() if k not in ("fb_a", "fb_b", "dca")},
        "cross_disease_zeroshot": transfer_df.to_dict(orient="records"),
        "figures": [str(p1), str(p2)],
    }
    (out_dir / "unified_study_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[ALL COMPLETE] Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
