#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针对审稿法医级审计与基金任务书（L256014）要求的全面内在效度重构与 V2 物理精确特征重算主脚本
(run_forensic_reanalysis_p0_to_p3.py)
================================================================================================
严格落实审稿意见 P0–P3、M2–M12 的全部内在效度防线，并将基金任务书要求的 6 大类核心定量指标从
V1 粗糙近似算子全面升级为符合权威文献定义的 V2 物理精确算子（同时保留 P0 剥离版 107 维基线作头对头消融）：
  1. [P0 禁用全部 V1 缺陷近似列 + P1 接入 V2 物理校准算子]：
     - 永久禁用并断言 0 残留：V1 原始锐利核整心 CAC_*、V1 1mm 体素壳伪 Vessel_BV5/BV10、V1 非伴行伪 BAR、
       V1 误标“扩张气道%” (Airway_Lobe_*_Volume_pct)、重复气道体积、V1 二维底面填充伪膈肌指标、
       受管段长度混杂的三维气管球形度、重复立方根 PA_Ao_Diameter_Ratio、25-HU 离散图 norm::*Perc15/LAA950，
       以及受拓扑跳数污染的 V1 AirQuant 分代指标 (aq::*_gen*, n_branches, max_generation)；
     - 接入任务书 6 大类 V2 物理精确生物标志物（共 23 项无冗余指标，构成 CleanBio_V2 = 130 维）：
       (Cat 1) 三维欧氏球开运算外周微血管占比 v2::BV5_TBV_pct / BV10_TBV_pct (San José Estépar AJRCCM 2013)；
       (Cat 2) 肺实质内气道-肺/肺叶容积比 (‰)、气道发育不匹配比 Dysanapsis (Smith JAMA 2020) 与三维局部同级
               伴行血管支气管动脉比 v2::Local_Companion_BAR_* (Kuo ERJ Open Res 2024)；
       (Cat 3) 物理空间 σ=1.25mm 核平滑去噪 + 3mm 心包内缩非门控心脏与胸主动脉钙化负荷 v2::Log1p_Denoised_CAC_Agatston
               (SCCT/STR 2016; Chiles Radiology 2015)；
       (Cat 4) 100% 原始连续 HU Perc15/LAA-950%、分叉层横断面 Wells PA/AscAo 与隆突上 15–25 mm 横断面气管指数 TI；
       (Cat 5) 严格限定原生无环气道树 (rescued==0 & 4<=max_gen<=12) 的段级管壁面积比 v2::AQ_NativeTopology_WA_pct_gen3to6；
       (Cat 6) 下叶肺底三维曲面膈肌穹窿高度 (P85-P10, mm) 与矢状径标化拱高比 v2::Diaphragm_3D_DomeHeight_*；
  2. [P1 临床与报告标签清洗]：
     - Table 1 将 J47 (支扩) 与 J44 (COPD) 分列呈现，明确披露单中心 2013–2017 非随机批次划分与急性期扫描占比 (79.9%)；
     - 肺心病/继发肺高压终点剔除原发性肺动脉高压 (I27.0, n=22) 与急性肺栓塞 (I26, n=14)；
     - J96 统一规范命名为“编码呼吸衰竭” (不作无血气佐证的高碳酸/II型归因)；
     - 放射科同次 CT 报告采用分句级中文否定词感知解析 (Negation-Aware NLP)，报告 Cohen's kappa 测量一致性；
  3. [P2 零偷看验证、全人群主终点、P0 vs V2 头对头消融、简单基线对照与统计重构]：
     - 输出专门的《任务书 6 大类指标 V1→V2 物理校准与留出集单变量判别审计表》(table_v2_taskbook_6categories_audit.csv)；
     - 以全人群零剔除终点 (All-Comer P1–P9，新增 P9 缺血性心脏病/冠心病 I20–I25) 为主分析，同时并列评估
       Age+Sex、最佳单指标、CleanMacro-12、CleanBio_P0 (107维)、CleanBio_V2 (130维) 与 CleanFull_V2 (2,185维)，
       给出配对 DeLong ΔAUC(V2 - P0) 与 ΔAUC(V2 - 单指标) 及校准截距/斜率；
     - 气道连续谱 (S1) 100% 仅在早半程 (n=510) 完成特征排序与建模，在晚半程 (n=510) 检验 P0_Phys5 → V2_Phys10 → +LoG纹理；
     - 废除 R_CP noisy-OR 公式与“正交”表述，如实报告 ρ(P_RH, P_AF)；NT-proBNP 同时校正年龄、性别、CKD-EPI 2021 eGFR
       及基线 AF/HF；cohort848 全面采用 Firth 惩罚似然逻辑回归、BH-FDR 校正、>30 天地标与 >365 天确认随访对照验证。
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, norm, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, cohen_kappa_score, roc_curve
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_icd_high_auc_phenotyping import (  # noqa: E402
    SEED,
    _is_banned,
    fit_calibrated_phenotyper,
    load_or_build_dataset,
    predict_calibrated_phenotyper,
    safe_auc,
)
from run_unified_three_direction_study import (  # noqa: E402
    NORM01_CSV,
    NORM02_CSV,
    NORM05_CSV,
    bootstrap_auc_ci,
)

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CLEAN_METRICS_CSV = Path(r"E:\DICOM\verification_2026_12\clean_anatomical_and_continuous_hu_1589.csv")
V2_TASKBOOK_CSV = Path(r"E:\DICOM\verification_2026_12\v2_taskbook_biomarkers_1589.csv")
AQ_RESCUED_CSV = Path(r"E:\DICOM\verification_2026_12\airquant_rescued\airway_features_all_rescued.csv")
OTHER_INFO_XLSX = Path(r"E:\DICOM\results\other-info.xlsx")
COHORT848_XLSX = Path(r"E:\cohort848.xlsx")
OUT_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\forensic_reanalysis_2026_12")


def nid(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.lstrip("0")


# =========================================================================== #
# 1. V1 Toxic Feature Ban & V2 Physically Calibrated Task-Book Allowlist
# =========================================================================== #
TOXIC_SUBSTRINGS = (
    "cac_agatston",
    "cac_volume",
    "cac_mass",
    "vessel_bv5",
    "vessel_bv10",
    "bronchoartery_ratio",
    "airway_lobe_",
    "airway_total_volume",
    "diaphragm_",
    "pa_ao_diameter_ratio",
    "rv_volume_mm3",
    "lv_volume_mm3",
    "firstorder_energy",
    "totalenergy",
    "diagnostics_",
)

ALLOWED_AQ_WHOLETREE = (
    "aq::Pi10",
    "aq::Din_mean_all",
    "aq::Dout_mean_all",
    "aq::LA_mean_all",
    "aq::WA_mean_all",
    "aq::Pi_mean_all",
    "aq::WA_pct_all",
    "aq::TD_ratio_all",
    "aq::TD_ratio_std_all",
    "aq::TD_ratio_cv_all",
    "aq::TD_fwhm_all",
    "aq::TD_fwhm_std",
    "aq::TD_fwhm_cv",
    "aq::wall_hu_mean",
    "aq::wall_hu_std",
    "aq::blur_contrast_mean",
    "aq::blur_trans_width_mean",
    "aq::mean_tortuosity",
    "aq::std_tortuosity",
)

ALLOWED_V2_TASKBOOK_FEATURES = (
    # Category 1: 3D Euclidean Spherical-Opening Microvascular Pruning (San José Estépar AJRCCM 2013)
    "v2::BV5_TBV_pct",
    "v2::BV10_TBV_pct",
    "v2::BV5_to_10_TBV_pct",
    # Category 2: Intraparenchymal Airway-to-Lung/Lobe Ratios, Dysanapsis & Local Companion BAR (Smith JAMA 2020; Kuo ERJ Open Res 2024)
    "v2::Intraparenchymal_Airway_to_Lung_Vol_permille",
    "v2::Dysanapsis_Airway_to_LungCubeRoot",
    "v2::Lobar_Airway_to_Lobe_Vol_permille_RUL",
    "v2::Lobar_Airway_to_Lobe_Vol_permille_RML",
    "v2::Lobar_Airway_to_Lobe_Vol_permille_RLL",
    "v2::Lobar_Airway_to_Lobe_Vol_permille_LLU",
    "v2::Lobar_Airway_to_Lobe_Vol_permille_LLL",
    "v2::Local_Companion_BAR_mean",
    "v2::Local_Companion_BAR_p90",
    "v2::Local_Companion_BAR_gt1_pct",
    # Category 3: Kernel-Harmonized Non-Gated Cardiac & Thoracic Aortic Calcium (Hecht SCCT/STR 2017; Chiles Radiology 2015)
    "v2::Log1p_Denoised_CAC_Agatston",
    "v2::Denoised_ThoracicAorta_Calc_Volume_mm3",
    # Category 5: Native-Topology AirQuant Segmental Generation Metrics (rescued_cycle_break == 0 & 4 <= max_gen <= 12)
    "v2::AQ_NativeTopology_WA_pct_gen3to6",
    "v2::AQ_NativeTopology_WA_pct_gen4",
    "v2::AQ_NativeTopology_TaperingSlope",
    # Category 6: 3D Basal Lung Surface Diaphragmatic Dome Elevation & Arch Ratio
    "v2::Diaphragm_3D_DomeHeight_Mean_mm",
    "v2::Diaphragm_3D_ArchRatio_Mean",
    "v2::Diaphragm_3D_DomeHeight_Right_mm",
    "v2::Diaphragm_3D_DomeHeight_Left_mm",
)


def is_toxic_or_banned_feature(col: str) -> bool:
    if col in ALLOWED_V2_TASKBOOK_FEATURES:
        return False
    cl = col.lower()
    if any(tok in cl for tok in TOXIC_SUBSTRINGS):
        return True
    # Ban 25-HU discretized emphysema / Perc15 features (keep ONLY orig_hu::*)
    if col.startswith("norm::") and ("laa950" in cl or "perc15" in cl):
        return True
    # Ban length-confounded 3D tube sphericity on trachea & bronchial tree
    if ("trachea::" in cl or "lung_trachea_bronchia::" in cl) and "sphericity" in cl:
        return True
    # Ban all V1 AirQuant generation-indexed or hop-count features
    if col.startswith("aq::") and col not in ALLOWED_AQ_WHOLETREE:
        return True
    return False


def build_clean_1589_dataset(apply_qc: bool = True) -> dict:
    if not CLEAN_METRICS_CSV.is_file():
        raise FileNotFoundError(f"Run compute_clean_anatomical_and_hu_metrics_1589.py first: {CLEAN_METRICS_CSV}")
    if not V2_TASKBOOK_CSV.is_file():
        raise FileNotFoundError(f"Run compute_v2_taskbook_biomarkers_1589.py first: {V2_TASKBOOK_CSV}")

    raw = load_or_build_dataset()
    meta_all = raw["meta"]
    X_all = raw["X_df"]

    m3 = meta_all["cohort"].isin(["2026-05", "2026-02", "2026-01"]).to_numpy(bool)
    meta = meta_all.loc[m3].reset_index(drop=True).copy()
    X_base = X_all.loc[m3].reset_index(drop=True).copy()

    pfolders = meta["patient_folder"].astype(str).tolist()
    cm = pd.read_csv(CLEAN_METRICS_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder")
    cm_al = cm.reindex(pfolders).reset_index()

    v2_df = pd.read_csv(V2_TASKBOOK_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder")
    v2_al = v2_df.reindex(pfolders).reset_index()

    # Attach rescued_cycle_break flag for sensitivity analysis
    aq_df = pd.read_csv(AQ_RESCUED_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder")
    meta["aq_rescued"] = pd.to_numeric(meta["patient_folder"].astype(str).map(aq_df["rescued_cycle_break"]), errors="coerce").fillna(0).astype(int)

    # Attach clinical metadata from other-info.xlsx (height, weight, BSA, smoking, dates, CT report)
    oth = pd.read_excel(OTHER_INFO_XLSX)
    oth["nid"] = oth["患者id"].map(nid)
    oth_u = oth.drop_duplicates("nid").set_index("nid")
    meta["nid"] = meta["PatientID"].map(nid)

    for src_col, dst_col in [
        ("身高", "Height_cm"),
        ("体重", "Weight_kg"),
        ("住院天数", "LOS_days"),
        ("呼吸机使用时间小时", "Vent_hours"),
        ("重症监护室天数", "ICU_days"),
        ("特级护理天数", "SpecNurse_days"),
        ("一级护理天数", "Lvl1Nurse_days"),
        ("入院日常生活能力评定表得分", "ADL_score"),
    ]:
        vals = meta["nid"].map(oth_u[src_col]) if src_col in oth_u.columns else pd.Series(np.nan, index=meta.index)
        meta[dst_col] = pd.to_numeric(vals, errors="coerce")

    h_ok = meta["Height_cm"].where((meta["Height_cm"] >= 130) & (meta["Height_cm"] <= 210))
    w_ok = meta["Weight_kg"].where((meta["Weight_kg"] >= 30) & (meta["Weight_kg"] <= 160))
    meta["BSA_m2"] = 0.007184 * (h_ok ** 0.725) * (w_ok ** 0.425)
    meta["BMI"] = w_ok / ((h_ok / 100.0) ** 2)

    smk_num = pd.to_numeric(meta["nid"].map(oth_u["是否吸烟"]), errors="coerce")
    meta["Ever_Smoker"] = np.where(smk_num.isna(), np.nan, (smk_num > 0).astype(float))
    meta["CT_Impression_Text"] = meta["nid"].map(oth_u["检查信息-肺CT-检查印象"]).fillna("").astype(str)
    meta["CT_Findings_Text"] = meta["nid"].map(oth_u["检查信息-肺CT-检查所见"]).fillna("").astype(str)

    for sc in ["raw_slice_thickness_mm", "raw_inplane_spacing_mm", "recon_kernel", "kernel_group", "kvp", "tube_current_ma", "manufacturer", "study_date_dcm", "Trachea_Axial_Length_mm"]:
        meta[sc] = cm_al[sc]
    meta["scan_year"] = meta["patient_folder"].astype(str).str.slice(0, 4)

    # Load 100% normalized ROI features (5 lobes original+LoG1mm, myocardium original+Wavelet, other ROIs shape+firstorder)
    n05 = pd.read_csv(NORM05_CSV, low_memory=False)
    n02 = pd.read_csv(NORM02_CSV, low_memory=False)
    n01 = pd.read_csv(NORM01_CSV, low_memory=False)
    norm_all = pd.concat([n05, n02, n01], ignore_index=True)
    norm_all["patient_folder"] = norm_all["Patient_ID"].astype(str).str.strip()
    norm_all = norm_all.drop_duplicates("patient_folder").set_index("patient_folder")
    common_roi_cols = sorted(c for c in (set(n05.columns) & set(n02.columns) & set(n01.columns)) if "::" in c and not _is_banned(c))
    norm_aligned = norm_all.reindex(pfolders)

    clean_dict: dict[str, np.ndarray] = {}

    # (a) Category 4 clean cross-sectional & continuous-HU physical metrics (11 features)
    for new_c in [
        "PA_AscAo_Diam_Ratio",
        "PA_Inscribed_Diam_mm",
        "AscAo_Inscribed_Diam_mm",
        "Trachea_CrossSec_Index",
        "orig_hu::Lung_Perc15_HU",
        "orig_hu::Lung_LAA950_pct",
        "orig_hu::Lobe_RUL_LAA950_pct",
        "orig_hu::Lobe_LLU_LAA950_pct",
        "orig_hu::Lobe_RLL_LAA950_pct",
        "orig_hu::Lobe_LLL_LAA950_pct",
        "orig_hu::Upper_minus_Lower_LAA950_pct",
    ]:
        clean_dict[f"clean::{new_c}" if "::" not in new_c else new_c] = pd.to_numeric(cm_al[new_c], errors="coerce").to_numpy(float)

    # (b) Pruned P0 Set_Bio features from X_base (0 V1 toxic features! Total P0 = 107 features)
    for col in raw["set_bio_cols"]:
        if is_toxic_or_banned_feature(col):
            continue
        if col in clean_dict:
            continue
        clean_dict[col] = pd.to_numeric(X_base[col], errors="coerce").to_numpy(float)

    p0_bio_cols = list(clean_dict.keys())

    # (c) Add the 23 V2 Physically Calibrated Grant Task-Book Biomarkers -> CleanBio_V2 (130 features)
    v2_taskbook_cols = []
    for v2c in ALLOWED_V2_TASKBOOK_FEATURES:
        if v2c not in v2_al.columns:
            raise KeyError(f"Expected V2 task-book biomarker missing from {V2_TASKBOOK_CSV}: {v2c}")
        clean_dict[v2c] = pd.to_numeric(v2_al[v2c], errors="coerce").to_numpy(float)
        v2_taskbook_cols.append(v2c)

    clean_bio_cols = list(clean_dict.keys())

    # (d) Add clean normalized ROI first-order & texture features for Set_CleanFull_V2 (2,185 features)
    pure_tex_cols = []
    for c in common_roi_cols:
        pref = f"norm_full::{c}"
        if f"norm_rad::{c}" in clean_dict or is_toxic_or_banned_feature(pref):
            continue
        arr = pd.to_numeric(norm_aligned[c], errors="coerce").to_numpy(float)
        clean_dict[pref] = arr
        if any(fam in c for fam in ("_glcm_", "_glrlm_", "_glszm_", "_gldm_", "_ngtdm_")):
            pure_tex_cols.append(pref)

    X_clean = pd.DataFrame(clean_dict)
    clean_full_cols = list(X_clean.columns)

    # Hard assertion: ZERO V1 toxic/pseudo/generation/discretized-emphysema features survived!
    for c in clean_full_cols:
        assert not is_toxic_or_banned_feature(c), f"FATAL: V1 toxic feature leaked into clean space: {c}"

    # Separate read-only audit dataframe ONLY for V1-vs-V2 6-Category Calibration & Univariate Comparison Table
    def _safe_arr(df_src: pd.DataFrame, col_name: str) -> np.ndarray:
        if col_name in df_src.columns:
            return pd.to_numeric(df_src[col_name], errors="coerce").to_numpy(float)
        return np.full(len(meta), np.nan, dtype=float)

    tr_sph = _safe_arr(X_base, "norm_rad::trachea::original_shape_Sphericity")
    if not np.isfinite(tr_sph).any():
        tr_sph = _safe_arr(norm_aligned, "trachea::original_shape_Sphericity")

    audit_df = pd.DataFrame({
        "v1::Vessel_BV5_pct": _safe_arr(X_base, "norm::Vessel_BV5_pct"),
        "v1::Vessel_BV10_pct": _safe_arr(X_base, "norm::Vessel_BV10_pct"),
        "v1::BronchoArtery_Ratio": _safe_arr(X_base, "aq::BronchoArtery_Ratio"),
        "v1::Airway_Lobe_RUL_Volume_pct": _safe_arr(X_base, "norm::Airway_Lobe_RUL_Volume_pct"),
        "v1::Airway_Lobe_RLL_Volume_pct": _safe_arr(X_base, "norm::Airway_Lobe_RLL_Volume_pct"),
        "v1::CAC_Agatston": _safe_arr(X_base, "orig_hu::CAC_Agatston"),
        "v1::Norm25HU_Lung_Perc15_HU": _safe_arr(X_base, "norm::Lung_Perc15_HU"),
        "v1::Trachea_3D_Sphericity": tr_sph,
        "v1::AQ_RescuedContam_WA_pct_gen4": pd.to_numeric(meta["patient_folder"].astype(str).map(aq_df["WA_pct_gen4"]), errors="coerce").to_numpy(float)
        if "WA_pct_gen4" in aq_df.columns else np.full(len(meta), np.nan),
        "v1::AQ_RescuedContam_WA_pct_gen3to6": pd.to_numeric(meta["patient_folder"].astype(str).map(aq_df["WA_pct_gen3to6"]), errors="coerce").to_numpy(float)
        if "WA_pct_gen3to6" in aq_df.columns else np.full(len(meta), np.nan),
        "v1::Diaphragm_R_Fill_Ratio_bottom": _safe_arr(X_base, "norm::Diaphragm_Right_Fill_Ratio_bottom"),
        "v2::Denoised_NonGated_CAC_Agatston": _safe_arr(v2_al, "v2::Denoised_NonGated_CAC_Agatston"),
        "v2::Intraparenchymal_Lobar_Airway_Share_pct_RUL": _safe_arr(v2_al, "v2::Intraparenchymal_Lobar_Airway_Share_pct_RUL"),
    })

    # Pre-specified 12-feature transparent anatomical & continuous-HU macro panel
    clean_macro12_cols = [
        "norm_rad::heart_atrium_left::original_shape_MeshVolume",
        "norm_rad::heart_atrium_right::original_shape_MeshVolume",
        "norm_rad::heart_ventricle_right::original_shape_MeshVolume",
        "norm_rad::heart_ventricle_left::original_shape_MeshVolume",
        "norm::RV_LV_Volume_Ratio",
        "norm::CardioThoracic_Ratio",
        "clean::PA_AscAo_Diam_Ratio",
        "norm::PA_Ao_Volume_Ratio",
        "clean::Trachea_CrossSec_Index",
        "orig_hu::Lung_LAA950_pct",
        "orig_hu::Lung_Perc15_HU",
        "aq::Pi10",
    ]
    for c in clean_macro12_cols:
        assert c in X_clean.columns, f"Missing macro12 column: {c}"

    # Pre-specified 4-Rule Automated Image & Segmentation Quality Control (QC) Gate (CONSORT Waterfall)
    ao_mean = pd.to_numeric(X_clean["norm_rad::aorta::original_firstorder_Mean"], errors="coerce").to_numpy(float)
    pa_mean = pd.to_numeric(X_clean["norm_rad::pulmonary_artery::original_firstorder_Mean"], errors="coerce").to_numpy(float)
    myo_mean = pd.to_numeric(X_clean["norm_rad::heart_myocardium::original_firstorder_Mean"], errors="coerce").to_numpy(float)
    p15_val = pd.to_numeric(X_clean["orig_hu::Lung_Perc15_HU"], errors="coerce").to_numpy(float)

    lobe_cols = [
        "norm::Lobe_RUL_Volume_mm3", "norm::Lobe_RML_Volume_mm3", "norm::Lobe_RLL_Volume_mm3",
        "norm::Lobe_LLU_Volume_mm3", "norm::Lobe_LLL_Volume_mm3",
    ]
    lobe_ml = np.column_stack([pd.to_numeric(X_clean[c], errors="coerce").fillna(0.0).to_numpy(float) / 1e3 for c in lobe_cols])
    lung_ml = pd.to_numeric(X_clean["norm::Lung_Total_Volume_mm3"], errors="coerce").fillna(0.0).to_numpy(float) / 1e3
    ch_cols = [
        "norm_rad::heart_atrium_left::original_shape_MeshVolume",
        "norm_rad::heart_atrium_right::original_shape_MeshVolume",
        "norm_rad::heart_ventricle_left::original_shape_MeshVolume",
        "norm_rad::heart_ventricle_right::original_shape_MeshVolume",
    ]
    ch_ml = np.column_stack([pd.to_numeric(X_clean[c], errors="coerce").fillna(0.0).to_numpy(float) / 1e3 for c in ch_cols])

    g1_contrast = (np.nan_to_num(ao_mean, nan=-999.0) > 100.0) | (np.nan_to_num(pa_mean, nan=-999.0) > 100.0) | (np.nan_to_num(myo_mean, nan=-999.0) > 100.0)
    g2_hu_corrupt = (~g1_contrast) & (np.isnan(p15_val) | (p15_val <= -1000.0) | (p15_val > -400.0))
    g3_lobe_fail = (~g1_contrast) & (~g2_hu_corrupt) & ((lobe_ml <= 1.0).any(axis=1) | (lung_ml < 1000.0))
    g4_chamber_fail = (~g1_contrast) & (~g2_hu_corrupt) & (~g3_lobe_fail) & ((ch_ml <= 5.0).any(axis=1) | (ch_ml >= 400.0).any(axis=1))
    qc_fail = g1_contrast | g2_hu_corrupt | g3_lobe_fail | g4_chamber_fail
    qc_keep = ~qc_fail

    coh_raw = meta["cohort"].to_numpy(str)
    m3_raw = meta["main_icd3"].to_numpy(str)
    consort_qc = {
        "n_initial_total": int(len(meta)),
        "excluded_step1_contrast_ct_gt100HU": int(g1_contrast.sum()),
        "n_after_step1": int((~g1_contrast).sum()),
        "excluded_step2_corrupt_or_missing_continuous_HU": int(g2_hu_corrupt.sum()),
        "n_after_step2": int((~(g1_contrast | g2_hu_corrupt)).sum()),
        "excluded_step3_zero_or_collapsed_pulmonary_lobe": int(g3_lobe_fail.sum()),
        "n_after_step3": int((~(g1_contrast | g2_hu_corrupt | g3_lobe_fail)).sum()),
        "excluded_step4_cardiac_chamber_collapse_or_spillover": int(g4_chamber_fail.sum()),
        "n_excluded_total": int(qc_fail.sum()),
        "n_final_clean_total": int(qc_keep.sum()),
        "by_batch": {},
    }
    for b_id in ("2026-05", "2026-02", "2026-01"):
        mb = coh_raw == b_id
        mk = mb & qc_keep
        consort_qc["by_batch"][b_id] = {
            "raw_total": int(mb.sum()),
            "excluded_contrast": int((mb & g1_contrast).sum()),
            "excluded_hu_corrupt": int((mb & g2_hu_corrupt).sum()),
            "excluded_lobe_fail": int((mb & g3_lobe_fail).sum()),
            "excluded_chamber_fail": int((mb & g4_chamber_fail).sum()),
            "excluded_total": int((mb & qc_fail).sum()),
            "clean_total": int(mk.sum()),
            "clean_J44": int((mk & (m3_raw == "J44")).sum()),
            "clean_J47": int((mk & (m3_raw == "J47")).sum()),
            "clean_other_or_uncoded": int((mk & (~np.isin(m3_raw, ["J44", "J47"]))).sum()),
        }
    consort_qc["clean_J44_all3batches"] = sum(consort_qc["by_batch"][b]["clean_J44"] for b in ("2026-05", "2026-02", "2026-01"))
    consort_qc["clean_J47_dev2026_05"] = consort_qc["by_batch"]["2026-05"]["clean_J47"]

    excl_records = []
    import hashlib
    for idx_e in np.flatnonzero(qc_fail):
        reason = (
            "Gate1_Suspected_Contrast_CT_VesselMean_gt100HU" if g1_contrast[idx_e]
            else ("Gate2_Missing_or_AirClipped_ContinuousHU_Perc15_le_minus1000" if g2_hu_corrupt[idx_e]
                  else ("Gate3_Pulmonary_Lobe_Zero_or_Collapsed_Mask" if g3_lobe_fail[idx_e]
                        else "Gate4_Cardiac_Chamber_Collapse_or_Pericardial_Spillover"))
        )
        anon_ct = "CT_" + hashlib.sha256(f"L256014_ANON_SALT_2026::{meta.iloc[idx_e]['patient_folder']}".encode("utf-8")).hexdigest()[:10].upper()
        excl_records.append({
            "Anon_CaseID": anon_ct,
            "cohort": str(coh_raw[idx_e]),
            "main_icd3": str(m3_raw[idx_e]) if str(m3_raw[idx_e]) else "Uncoded",
            "qc_exclusion_gate": reason,
            "aorta_mean_HU": round(float(ao_mean[idx_e]), 1) if np.isfinite(ao_mean[idx_e]) else np.nan,
            "pa_mean_HU": round(float(pa_mean[idx_e]), 1) if np.isfinite(pa_mean[idx_e]) else np.nan,
            "continuous_Perc15_HU": round(float(p15_val[idx_e]), 1) if np.isfinite(p15_val[idx_e]) else np.nan,
            "min_lobe_mL": round(float(lobe_ml[idx_e].min()), 2),
            "min_chamber_mL": round(float(ch_ml[idx_e].min()), 1),
            "max_chamber_mL": round(float(ch_ml[idx_e].max()), 1),
        })
    qc_excl_df = pd.DataFrame(excl_records)

    if apply_qc:
        meta = meta.loc[qc_keep].reset_index(drop=True)
        X_clean = X_clean.loc[qc_keep].reset_index(drop=True)
        audit_df = audit_df.loc[qc_keep].reset_index(drop=True)

    return {
        "meta": meta,
        "X_clean": X_clean,
        "audit_df": audit_df,
        "consort_qc_flow": consort_qc,
        "qc_exclusions_df": qc_excl_df,
        "macro12_cols": clean_macro12_cols,
        "p0_bio_cols": p0_bio_cols,
        "v2_taskbook_cols": v2_taskbook_cols,
        "clean_bio_cols": clean_bio_cols,
        "clean_full_cols": clean_full_cols,
        "pure_tex_cols": pure_tex_cols,
    }


# =========================================================================== #
# 2. Firth Penalized Logistic Regression, Cox Calibration & Helper Metrics
# =========================================================================== #
def firth_logistic_or(y: np.ndarray, X: np.ndarray, col_names: list[str], max_iter: int = 80, tol: float = 1e-6) -> pd.DataFrame:
    """Exact Firth Jeffreys-prior penalized logistic regression via modified score Newton-Raphson."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    names = ["Intercept"] + list(col_names)
    beta = np.zeros(p + 1, dtype=float)

    for _ in range(max_iter):
        eta = np.clip(Xd @ beta, -30.0, 30.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pi * (1.0 - pi), 1e-10, None)
        W_sqrt = np.sqrt(w)
        XW = Xd * W_sqrt[:, None]
        info = XW.T @ XW
        inv_info = np.linalg.pinv(info + 1e-8 * np.eye(p + 1))
        h = np.sum((XW @ inv_info) * XW, axis=1)
        h = np.clip(h, 0.0, 0.999)
        u_star = Xd.T @ (y - pi + h * (0.5 - pi))
        step = inv_info @ u_star
        if np.max(np.abs(step)) > 2.5:
            step = step * (2.5 / np.max(np.abs(step)))
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new

    eta = np.clip(Xd @ beta, -30.0, 30.0)
    pi = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(pi * (1.0 - pi), 1e-10, None)
    info = (Xd.T * w) @ Xd
    cov = np.linalg.pinv(info + 1e-8 * np.eye(p + 1))
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    z_val = beta / se
    p_val = 2.0 * norm.sf(np.abs(z_val))

    rows = []
    for nm, b, s, zv, pv in zip(names, beta, se, z_val, p_val):
        rows.append({
            "term": nm,
            "beta": float(b),
            "se": float(s),
            "OR": float(np.exp(b)),
            "CI_lo": float(np.exp(b - 1.96 * s)),
            "CI_hi": float(np.exp(b + 1.96 * s)),
            "z": float(zv),
            "p_value": float(pv),
        })
    return pd.DataFrame(rows)


def calibration_intercept_slope(y_true: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """Cox logistic recalibration: logit(y) = alpha + beta_slope * logit(p), plus calibration-in-the-large."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(prob, dtype=float), 1e-5, 1.0 - 1e-5)
    lp = np.log(p / (1.0 - p))
    if len(np.unique(y)) < 2 or len(y) < 6:
        return np.nan, np.nan

    def nll_citl(a):
        z = np.clip(a[0] + lp, -30.0, 30.0)
        return float(np.sum(np.log1p(np.exp(z)) - y * z))

    res_a = minimize(nll_citl, [0.0], method="BFGS")
    citl = float(res_a.x[0])

    def nll_ab(ab):
        z = np.clip(ab[0] + ab[1] * lp, -30.0, 30.0)
        return float(np.sum(np.log1p(np.exp(z)) - y * z))

    res_ab = minimize(nll_ab, [0.0, 1.0], method="BFGS")
    slope = float(res_ab.x[1])
    return citl, slope


def delong_delta_ci(y: np.ndarray, s_ref: np.ndarray, s_cand: np.ndarray) -> tuple[float, float, float, float]:
    """Paired DeLong ΔAUC (cand - ref), 95% CI, and two-sided P-value."""
    y = np.asarray(y, dtype=int)
    sa = np.asarray(s_ref, dtype=float)
    sb = np.asarray(s_cand, dtype=float)
    m = np.isfinite(sa) & np.isfinite(sb)
    y, sa, sb = y[m], sa[m], sb[m]
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan, np.nan, np.nan
    p_case, p_ctrl = [], []
    for s in (sa, sb):
        comp = (s[pos][:, None] > s[neg][None, :]).astype(float) + 0.5 * (s[pos][:, None] == s[neg][None, :])
        p_case.append(comp.mean(axis=1))
        p_ctrl.append(comp.mean(axis=0))
    aucs = [float(np.mean(v)) for v in p_case]
    cov = np.cov(np.vstack(p_case), ddof=1) / len(pos) + np.cov(np.vstack(p_ctrl), ddof=1) / len(neg)
    delta = aucs[1] - aucs[0]
    var_d = max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 0.0)
    se_d = np.sqrt(var_d)
    if se_d <= 1e-12:
        return delta, delta, delta, 1.0
    p_val = float(2.0 * norm.sf(abs(delta) / se_d))
    return float(delta), float(delta - 1.96 * se_d), float(delta + 1.96 * se_d), p_val


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    pv = np.asarray(pvals, dtype=float)
    out = np.full_like(pv, np.nan)
    valid = np.flatnonzero(np.isfinite(pv))
    if len(valid) == 0:
        return out
    m = len(valid)
    order = np.argsort(pv[valid])
    ranked = pv[valid][order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = q[inv]
    return out


def ckd_epi_2021_egfr(scr_umol_l: np.ndarray, age_yr: np.ndarray, sex_male: np.ndarray) -> np.ndarray:
    """Race-free 2021 CKD-EPI creatinine equation (mL/min/1.73m²); Scr converted from μmol/L to mg/dL (/88.4)."""
    scr_mg = np.asarray(scr_umol_l, dtype=float) / 88.4
    age = np.asarray(age_yr, dtype=float)
    male = np.asarray(sex_male, dtype=float) == 1.0
    kappa = np.where(male, 0.9, 0.7)
    alpha = np.where(male, -0.302, -0.241)
    sex_mult = np.where(male, 1.0, 1.012)
    ratio = np.maximum(scr_mg / kappa, 1e-4)
    egfr = 142.0 * (np.minimum(ratio, 1.0) ** alpha) * (np.maximum(ratio, 1.0) ** (-1.200)) * (0.9938 ** age) * sex_mult
    egfr = np.where(np.isfinite(scr_mg) & (scr_mg > 0) & np.isfinite(age), egfr, np.nan)
    return egfr


# =========================================================================== #
# 3. Clean Endpoint Definitions + V1-vs-V2 6-Category Task-Book Physical Audit
# =========================================================================== #
def build_clean_endpoints(meta: pd.DataFrame) -> list[dict]:
    n = len(meta)
    coh = meta["cohort"].to_numpy(str)
    main3 = meta["main_icd3"].to_numpy(str)
    all_icds = meta["all_icds"].tolist()

    def has_prefix(prefixes: tuple[str, ...]) -> np.ndarray:
        return np.array([any(any(code.startswith(p) for p in prefixes) for code in xs) for xs in all_icds], dtype=bool)

    is_j44 = main3 == "J44"

    h_I48 = has_prefix(("I48",))
    h_I50 = has_prefix(("I50",))
    h_J96 = has_prefix(("J96",))
    h_J96_1 = has_prefix(("J96.1",))
    h_J43 = has_prefix(("J43",))
    h_CAD = has_prefix(("I20", "I21", "I22", "I24", "I25"))
    h_I27_any = has_prefix(("I27",))
    h_I27_0 = has_prefix(("I27.0",))  # Primary pulmonary hypertension (n=22)
    h_I26 = has_prefix(("I26",))      # Acute pulmonary embolism (n=14)
    h_I27_clean = h_I27_any & (~h_I27_0) & (~h_I26)
    excl_pe_pph = h_I27_0 | h_I26

    bcos = meta["bcos_any"].to_numpy(int) == 1
    hit_clean = h_J96.astype(int) + h_I27_clean.astype(int) + h_I50.astype(int) + h_I48.astype(int)

    endpoints = []

    def add_ep(eid: str, tier: str, scope: str, label: str, s_mask: np.ndarray, pos_mask: np.ndarray, neg_mask: np.ndarray, best_single_col: str, best_single_name: str):
        y = np.full(n, -1, dtype=int)
        p = s_mask & pos_mask
        ng = s_mask & neg_mask & (~pos_mask)
        y[ng] = 0
        y[p] = 1
        endpoints.append({
            "id": eid,
            "tier": tier,
            "scope": scope,
            "label": label,
            "y": y,
            "single_col": best_single_col,
            "single_name": best_single_name,
        })

    # --- PRIMARY TIER: All-Comer J44 COPD Endpoints (Zero Grey-Zone Exclusions!) ---
    add_ep("P1_AllComer_I48_AF", "Primary_AllComer", "J44_3Batches", "全人群 J44：心房颤动 (I48 vs 无 I48)", is_j44, h_I48, ~h_I48,
           "norm_rad::heart_atrium_left::original_shape_MeshVolume", "LA Volume")
    add_ep("P2_AllComer_I50_HF", "Primary_AllComer", "J44_3Batches", "全人群 J44：心力衰竭 (I50 vs 无 I50)", is_j44, h_I50, ~h_I50,
           "norm_rad::heart_atrium_left::original_shape_MeshVolume", "LA Volume")
    add_ep("P3_AllComer_I27clean_CP", "Primary_AllComer", "J44_3Batches", "全人群 J44：肺心病/继发肺高压 (I27 剔除 I27.0/I26 vs 无 I27)", is_j44 & (~excl_pe_pph), h_I27_clean, ~h_I27_any,
           "clean::PA_AscAo_Diam_Ratio", "Wells PA/AscAo")
    add_ep("P4_AllComer_J96_RF", "Primary_AllComer", "J44_3Batches", "全人群 J44：编码呼吸衰竭 (J96 vs 无 J96)", is_j44, h_J96, ~h_J96,
           "clean::PA_AscAo_Diam_Ratio", "Wells PA/AscAo")
    add_ep("P5_AllComer_AnyDecomp", "Primary_AllComer", "J44_3Batches", "全人群 J44：任一心肺失代偿编码 (≥1 Hit vs 0 Hit)", is_j44 & (~excl_pe_pph), hit_clean >= 1, hit_clean == 0,
           "norm_rad::heart_atrium_right::original_shape_MeshVolume", "RA Volume")
    add_ep("P6_AllComer_Multi2Plus", "Primary_AllComer", "J44_3Batches", "全人群 J44：多器官受累编码 (≥2 Hits vs <2 Hits，零剔除)", is_j44 & (~excl_pe_pph), hit_clean >= 2, hit_clean < 2,
           "norm_rad::heart_atrium_right::original_shape_MeshVolume", "RA Volume")
    add_ep("P7_AllComer_BCOS_in_J44", "Primary_AllComer", "J44_3Batches", "全人群 J44：合并支扩重叠 (BCOS vs 单纯 J44)", is_j44, bcos, ~bcos,
           "orig_hu::Lung_LAA950_pct", "Cont-HU LAA-950%")
    add_ep("P8_AllComer_CodedJ43", "Primary_AllComer", "J44_3Batches", "全人群 J44：病案编码肺气肿诊断核验 (J43 vs 无 J43)", is_j44, h_J43, ~h_J43,
           "orig_hu::Lung_LAA950_pct", "Cont-HU LAA-950%")
    add_ep("P9_AllComer_I25_CAD", "Primary_AllComer", "J44_3Batches", "全人群 J44：缺血性心脏病/冠心病 (I20–I25 vs 无冠心病)", is_j44, h_CAD, ~h_CAD,
           "v2::Log1p_Denoised_CAC_Agatston", "V2 Denoised CAC")

    # --- SECONDARY TIER: Spectrum Holdout & Extreme-Contrast Comparators ---
    is_05_j44_j47 = (coh == "2026-05") & np.isin(main3, ["J44", "J47"])
    pure_j44 = is_05_j44_j47 & (main3 == "J44") & (~bcos) & (~has_prefix(("J47",)))
    pure_j47 = is_05_j44_j47 & (main3 == "J47") & (~bcos) & (~has_prefix(("J44",)))
    add_ep("S1_AirwaySpectrum_J44_vs_J47", "Secondary_Spectrum", "2026_05_EarlyLate", "2026-05 早→晚半程：纯 J44 COPD vs 纯 J47 支扩", is_05_j44_j47, pure_j44, pure_j47,
           "orig_hu::Lung_LAA950_pct", "Cont-HU LAA-950%")
    add_ep("S2_Extreme_J96_and_I27clean_vs_0Hit", "Secondary_ExtremeContrast", "J44_3Batches", "次要极端对照：J96 & I27_clean vs 0-Hit 代偿期", is_j44 & (~excl_pe_pph), h_J96 & h_I27_clean, hit_clean == 0,
           "clean::PA_AscAo_Diam_Ratio", "Wells PA/AscAo")
    add_ep("S3_Extreme_I48_vs_CleanCardio", "Secondary_ExtremeContrast", "J44_3Batches", "次要极端对照：I48 房颤 vs 无心脏编码 J44", is_j44, h_I48, ~(h_I48 | h_I50 | h_I27_any),
           "norm_rad::heart_atrium_left::original_shape_MeshVolume", "LA Volume")
    add_ep("S4_AllComer_J96_1_ChronicRF", "Secondary_AllComerSub", "J44_3Batches", "全人群 J44：编码慢性呼吸衰竭 (J96.1 vs 无 J96.1)", is_j44, h_J96_1, ~h_J96_1,
           "clean::Trachea_CrossSec_Index", "Cross-Sec Tracheal Index")

    return endpoints


def build_v1_vs_v2_taskbook_audit_table(ds: dict, endpoints: list[dict]) -> pd.DataFrame:
    """
    Programmatically audit all 6 Grant Task-Book Categories (L256014):
    V1 physical defect vs V2 physiological distribution (J47 vs J44) & untouched holdout univariate AUC + FDR q.
    """
    meta = ds["meta"]
    Xc = ds["X_clean"]
    aud = ds["audit_df"]
    coh = meta["cohort"].to_numpy(str)
    m3 = meta["main_icd3"].to_numpy(str)
    ep_map = {e["id"]: e for e in endpoints}

    m_j47 = (coh == "2026-05") & (m3 == "J47")
    m_j44 = m3 == "J44"

    def _get_vec(col_name: str) -> np.ndarray:
        if col_name in Xc.columns:
            return Xc[col_name].to_numpy(float)
        return aud[col_name].to_numpy(float)

    def _med_iqr(arr: np.ndarray, d: int = 2) -> str:
        v = arr[np.isfinite(arr)]
        if len(v) == 0:
            return "—"
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        return f"{q50:.{d}f} [{q25:.{d}f}, {q75:.{d}f}]"

    def _dev_and_holdout_idx(eid: str) -> tuple[np.ndarray, np.ndarray]:
        ep = ep_map[eid]
        y_all = ep["y"]
        if ep["scope"] == "J44_3Batches":
            tr_i = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            te_i = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
            return tr_i, te_i
        idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
        order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
        s_idx = idx05[order]
        half = len(s_idx) // 2
        return s_idx[:half], s_idx[half:]

    def _oriented_auc_and_p(y_sub: np.ndarray, x_sub: np.ndarray, dev_med: float | None = None, impute_for_auc: bool = False) -> tuple[float, float, float, str, float]:
        """Compute univariate AUC & Mann-Whitney P; when impute_for_auc=True (high-coverage >95% all-comer markers),
        uses development-median imputation on full all-comer holdout split so univariate AUCs match Fig 1 ROC & Table 3 100%."""
        valid_y = np.isin(y_sub, [0, 1])
        if impute_for_auc and dev_med is not None and np.isfinite(dev_med):
            ys = y_sub[valid_y]
            xs = np.where(np.isfinite(x_sub[valid_y]), x_sub[valid_y], dev_med)
        else:
            ok = np.isfinite(x_sub) & valid_y
            ys, xs = y_sub[ok], x_sub[ok]
        if len(np.unique(ys)) < 2 or (ys == 1).sum() < 3 or (ys == 0).sum() < 3:
            return np.nan, np.nan, np.nan, "—", np.nan
        raw_a = safe_auc(ys, xs)
        sign = "+" if raw_a >= 0.5 else "-"
        xs_dir = xs if raw_a >= 0.5 else -xs
        auc_v, lo_v, hi_v = bootstrap_auc_ci(ys, xs_dir)
        _, p_mw = mannwhitneyu(xs[ys == 1], xs[ys == 0], alternative="two-sided")
        return float(auc_v), float(lo_v), float(hi_v), sign, float(p_mw)

    specs = [
        ("Cat1_BV5", "1. 肺内微血管修剪 (BV5/TBV)",
         "v1::Vessel_BV5_pct", "1mm 体素壳误计大动脉外壁 (J44中位 89.6%)",
         "v2::BV5_TBV_pct", "三维欧氏球开运算 BV5/TBV (%) [r=1.262mm]", 1,
         "P4_AllComer_J96_RF", "留出02 编码呼衰 (J96)"),
        ("Cat1_BV5", "1. 肺内微血管修剪 (BV5/TBV)",
         "v1::Vessel_BV5_pct", "1mm 体素壳误计大动脉外壁",
         "v2::BV5_TBV_pct", "三维欧氏球开运算 BV5/TBV (%)", 1,
         "P3_AllComer_I27clean_CP", "留出02 肺心病 (I27_clean)"),
        ("Cat2_Airway_BAR", "2. 肺实质内气道比/Dysanapsis/伴行BAR",
         "v1::Airway_Lobe_RUL_Volume_pct", "误标“扩张气道%” (未按肺叶体积标化)",
         "v2::Lobar_Airway_to_Lobe_Vol_permille_RUL", "右上叶肺实质内气道-肺叶容积比 (‰)", 2,
         "S1_AirwaySpectrum_J44_vs_J47", "晚半程 纯J44 vs 纯J47"),
        ("Cat2_Airway_BAR", "2. 肺实质内气道比/Dysanapsis/伴行BAR",
         "v1::Airway_Lobe_RLL_Volume_pct", "误标“扩张气道%” (未按肺叶体积标化)",
         "v2::Dysanapsis_Airway_to_LungCubeRoot", "气道发育不匹配比 Dysanapsis (Din/LungVol^1/3)", 2,
         "S1_AirwaySpectrum_J44_vs_J47", "晚半程 纯J44 vs 纯J47"),
        ("Cat2_Airway_BAR", "2. 肺实质内气道比/Dysanapsis/伴行BAR",
         "v1::BronchoArtery_Ratio", "全树均值÷中央主肺动脉 (中位仅 0.193)",
         "v2::Local_Companion_BAR_gt1_pct", "肺实质内同束伴行内腔 BAR>1.0 扩张段占比 (%)", 2,
         "S1_AirwaySpectrum_J44_vs_J47", "晚半程 纯J44 vs 纯J47"),
        ("Cat3_Denoised_CAC", "3. 核平滑去噪非门控心/主动脉钙化",
         "v1::CAC_Agatston", "锐利核整心血池量子噪声 (中位 >3,000)",
         "v2::Denoised_NonGated_CAC_Agatston", "零心表内缩+2mm心外膜冠脉沟软核去噪 CAC Agatston", 1,
         "P9_AllComer_I25_CAD", "留出02 冠心病 (I20–I25)"),
        ("Cat3_Denoised_CAC", "3. 核平滑去噪非门控心/主动脉钙化",
         "v1::CAC_Agatston", "锐利核整心血池量子噪声",
         "v2::Denoised_ThoracicAorta_Calc_Volume_mm3", "心脏视野段核平滑去噪胸主动脉壁钙化体积 (mm³)", 0,
         "P9_AllComer_I25_CAD", "留出02 冠心病 (I20–I25)"),
        ("Cat4_ContHU_Wells_TI", "4. 原始连续HU肺气肿与隆突上横断面气管TI",
         "v1::Norm25HU_Lung_Perc15_HU", "25-HU 离散阶梯截断 (全批次恒为 -924 HU)",
         "orig_hu::Lung_Perc15_HU", "未离散化原始连续 HU 全肺 Perc15 (HU)", 1,
         "S1_AirwaySpectrum_J44_vs_J47", "晚半程 纯J44 vs 纯J47"),
        ("Cat4_ContHU_Wells_TI", "4. 原始连续HU肺气肿与隆突上横断面气管TI",
         "v1::Trachea_3D_Sphericity", "含主支气管分叉且受扫描长度混杂 (ρ=0.149)",
         "clean::Trachea_CrossSec_Index", "隆突上 15–25 mm 横断面气管指数 TI", 3,
         "P4_AllComer_J96_RF", "留出02 编码呼衰 (J96)"),
        ("Cat5_Native_AQ_Gen", "5. 原生无环气道树段级管壁增厚 (G3–6)",
         "v1::AQ_RescuedContam_WA_pct_gen3to6", "混入破环抢救树拓扑跳数 (最大33代错位)",
         "v2::AQ_NativeTopology_WA_pct_gen3to6", "严格原生无环树 (4–12代) 段级 WA%_G3–6 (%)", 1,
         "S1_AirwaySpectrum_J44_vs_J47", "晚半程 纯J44 vs 纯J47"),
        ("Cat6_3D_Diaphragm", "6. 三维肺底曲面膈肌穹窿高度与拱高比",
         "v1::Diaphragm_R_Fill_Ratio_bottom", "二维边界框最底单层体素填充率伪指标",
         "v2::Diaphragm_3D_DomeHeight_Mean_mm", "双下叶肺底三维曲面膈肌穹窿高度 (P85-P10, mm)", 1,
         "P4_AllComer_J96_RF", "留出02 编码呼衰 (J96)"),
    ]

    rows = []
    for cid, dom, v1c, v1_def, v2c, v2_lbl, dig, eid, ep_lbl in specs:
        x1 = _get_vec(v1c)
        x2 = _get_vec(v2c)
        tr_i, h_idx = _dev_and_holdout_idx(eid)
        yh = ep_map[eid]["y"][h_idx]
        n_cov = int(np.isfinite(x2).sum())
        high_cov = (n_cov / float(len(meta))) >= 0.90
        d_med1 = float(np.nanmedian(x1[tr_i])) if np.isfinite(x1[tr_i]).any() else np.nan
        d_med2 = float(np.nanmedian(x2[tr_i])) if np.isfinite(x2[tr_i]).any() else np.nan
        a1, _, _, sgn1, _ = _oriented_auc_and_p(yh, x1[h_idx], dev_med=d_med1, impute_for_auc=high_cov)
        a2, lo2, hi2, sgn2, p2 = _oriented_auc_and_p(yh, x2[h_idx], dev_med=d_med2, impute_for_auc=high_cov)
        rows.append({
            "category_id": cid,
            "taskbook_domain": dom,
            "v1_feature": v1c,
            "v1_j44_median_iqr": _med_iqr(x1[m_j44], dig),
            "v1_defect_summary": v1_def,
            "v2_feature": v2c,
            "v2_label": v2_lbl,
            "v2_coverage": f"{n_cov}/{len(meta)} ({100.0*n_cov/len(meta):.1f}%)",
            "v2_j47_median_iqr": _med_iqr(x2[m_j47], dig),
            "v2_j44_median_iqr": _med_iqr(x2[m_j44], dig),
            "holdout_endpoint": ep_lbl,
            "v1_holdout_auc": f"{a1:.3f} ({sgn1})" if np.isfinite(a1) else "—",
            "v2_holdout_auc": a2,
            "v2_holdout_ci": f"[{lo2:.3f}, {hi2:.3f}]" if np.isfinite(lo2) else "—",
            "v2_direction": sgn2,
            "v2_mwu_p": p2,
        })

    df_aud = pd.DataFrame(rows)
    df_aud["v2_bh_fdr_q"] = bh_fdr(df_aud["v2_mwu_p"].to_numpy(float))
    return df_aud


# =========================================================================== #
# 4. Leak-Free Evaluation Engine (P0 Stripped 107D vs V2 Task-Book 130D vs Full)
# =========================================================================== #
def fit_eval_simple_logistic(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    if X_tr.ndim == 1:
        X_tr = X_tr[:, None]
        X_te = X_te[:, None]
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr_i = np.where(np.isfinite(X_tr), X_tr, med)
    Xte_i = np.where(np.isfinite(X_te), X_te, med)
    mu = Xtr_i.mean(axis=0)
    sd = np.where(Xtr_i.std(axis=0) < 1e-8, 1.0, Xtr_i.std(axis=0))
    clf = LogisticRegression(C=1.0, solver="lbfgs").fit((Xtr_i - mu) / sd, y_tr)
    return clf.predict_proba((Xte_i - mu) / sd)[:, 1]


def cv_oof_simple_logistic(X_s: np.ndarray, y_s: np.ndarray, skf: StratifiedKFold) -> np.ndarray:
    if X_s.ndim == 1:
        X_s = X_s[:, None]
    oof = np.zeros(len(y_s))
    for tr, va in skf.split(X_s, y_s):
        oof[va] = fit_eval_simple_logistic(X_s[tr], y_s[tr], X_s[va])
    return oof


def evaluate_all_endpoints(ds: dict, endpoints: list[dict]) -> tuple[pd.DataFrame, dict]:
    meta = ds["meta"]
    X_clean = ds["X_clean"]
    coh = meta["cohort"].to_numpy(str)
    age_sex = np.column_stack([
        pd.to_numeric(meta["Age"], errors="coerce").to_numpy(float),
        pd.to_numeric(meta["Sex_Male"], errors="coerce").to_numpy(float),
    ])

    X_macro = X_clean[ds["macro12_cols"]].to_numpy(float)
    X_p0bio = X_clean[ds["p0_bio_cols"]].to_numpy(float)
    X_bio = X_clean[ds["clean_bio_cols"]].to_numpy(float)
    X_full = X_clean[ds["clean_full_cols"]].to_numpy(float)

    rows = []
    details = {}

    for ep in endpoints:
        y_all = ep["y"]
        s_col = ep["single_col"]
        x_single = X_clean[s_col].to_numpy(float)

        if ep["scope"] == "J44_3Batches":
            tr_idx = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            te02_idx = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
            te01_idx = np.flatnonzero((coh == "2026-01") & np.isin(y_all, [0, 1]))
        else:
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
            s_idx = idx05[order]
            half = len(s_idx) // 2
            tr_idx, te02_idx = s_idx[:half], s_idx[half:]
            te01_idx = np.array([], dtype=int)

        y_tr, y_02 = y_all[tr_idx], y_all[te02_idx]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

        oof_as = cv_oof_simple_logistic(age_sex[tr_idx], y_tr, skf)
        p02_as = fit_eval_simple_logistic(age_sex[tr_idx], y_tr, age_sex[te02_idx])
        p01_as = fit_eval_simple_logistic(age_sex[tr_idx], y_tr, age_sex[te01_idx]) if len(te01_idx) else np.array([])

        oof_sg = cv_oof_simple_logistic(x_single[tr_idx], y_tr, skf)
        p02_sg = fit_eval_simple_logistic(x_single[tr_idx], y_tr, x_single[te02_idx])
        p01_sg = fit_eval_simple_logistic(x_single[tr_idx], y_tr, x_single[te01_idx]) if len(te01_idx) else np.array([])

        oof_m12 = cv_oof_simple_logistic(X_macro[tr_idx], y_tr, skf)
        p02_m12 = fit_eval_simple_logistic(X_macro[tr_idx], y_tr, X_macro[te02_idx])
        p01_m12 = fit_eval_simple_logistic(X_macro[tr_idx], y_tr, X_macro[te01_idx]) if len(te01_idx) else np.array([])

        # Head-to-head: CleanBio_P0 (107D) vs CleanBio_V2 (130D, primary CleanBio) vs CleanFull_V2 (2,185D)
        set_preds = {}
        for s_name, X_mat, do_scr in [("CleanBio_P0", X_p0bio, False), ("CleanBio", X_bio, False), ("CleanFull", X_full, True)]:
            oof_l1, oof_ens = np.zeros(len(y_tr)), np.zeros(len(y_tr))
            for itr, iva in skf.split(X_mat[tr_idx], y_tr):
                b = fit_calibrated_phenotyper(X_mat[tr_idx][itr], y_tr[itr], screen_top80=do_scr, seed=SEED)
                pr = predict_calibrated_phenotyper(b, X_mat[tr_idx][iva])
                oof_l1[iva], oof_ens[iva] = pr["L1_LASSO"], pr["SoftRank_Ensemble"]
            cv_choice = "SoftRank_Ensemble" if safe_auc(y_tr, oof_ens) >= safe_auc(y_tr, oof_l1) else "L1_LASSO"
            fb = fit_calibrated_phenotyper(X_mat[tr_idx], y_tr, screen_top80=do_scr, seed=SEED)
            pr02 = predict_calibrated_phenotyper(fb, X_mat[te02_idx])
            pr01 = predict_calibrated_phenotyper(fb, X_mat[te01_idx]) if len(te01_idx) else {"L1_LASSO": np.array([]), "SoftRank_Ensemble": np.array([])}
            set_preds[s_name] = {
                "oof_l1": oof_l1, "oof_ens": oof_ens, "cv_choice": cv_choice,
                "oof_cv_chosen": oof_ens if cv_choice == "SoftRank_Ensemble" else oof_l1,
                "p02_l1": pr02["L1_LASSO"], "p02_ens": pr02["SoftRank_Ensemble"],
                "p02_cv_chosen": pr02[cv_choice],
                "p01_l1": pr01["L1_LASSO"], "p01_ens": pr01["SoftRank_Ensemble"],
                "p01_cv_chosen": pr01[cv_choice],
                "fb": fb,
            }

        auc02_as, lo_as, hi_as = bootstrap_auc_ci(y_02, p02_as)
        auc02_sg, lo_sg, hi_sg = bootstrap_auc_ci(y_02, p02_sg)
        auc02_m12, lo_m12, hi_m12 = bootstrap_auc_ci(y_02, p02_m12)
        auc02_p0_l1, lo_p0l1, hi_p0l1 = bootstrap_auc_ci(y_02, set_preds["CleanBio_P0"]["p02_l1"])
        auc02_p0_ens, lo_p0ens, hi_p0ens = bootstrap_auc_ci(y_02, set_preds["CleanBio_P0"]["p02_ens"])
        auc02_bio_l1, lo_bl1, hi_bl1 = bootstrap_auc_ci(y_02, set_preds["CleanBio"]["p02_l1"])
        auc02_bio_ens, lo_bens, hi_bens = bootstrap_auc_ci(y_02, set_preds["CleanBio"]["p02_ens"])
        auc02_full_l1, lo_fl1, hi_fl1 = bootstrap_auc_ci(y_02, set_preds["CleanFull"]["p02_l1"])
        auc02_full_ens, lo_fens, hi_fens = bootstrap_auc_ci(y_02, set_preds["CleanFull"]["p02_ens"])

        p02_p0_sel = set_preds["CleanBio_P0"]["p02_cv_chosen"]
        p02_bio_sel = set_preds["CleanBio"]["p02_cv_chosen"]
        citl_02, cslope_02 = calibration_intercept_slope(y_02, p02_bio_sel)

        d_v2_p0, d_vp_lo, d_vp_hi, p_v2_p0 = delong_delta_ci(y_02, p02_p0_sel, p02_bio_sel)
        d_vs_sg, d_sg_lo, d_sg_hi, p_vs_sg = delong_delta_ci(y_02, p02_sg, p02_bio_sel)
        d_vs_as, _, _, p_vs_as = delong_delta_ci(y_02, p02_as, p02_bio_sel)
        d_full_bio, d_fb_lo, d_fb_hi, p_full_bio = delong_delta_ci(y_02, p02_bio_sel, set_preds["CleanFull"]["p02_cv_chosen"])

        y_01 = y_all[te01_idx] if len(te01_idx) else np.array([], dtype=int)
        if len(y_01) >= 10 and len(np.unique(y_01)) == 2:
            auc01_as, lo01_as, hi01_as = bootstrap_auc_ci(y_01, p01_as)
            auc01_sg, lo01_sg, hi01_sg = bootstrap_auc_ci(y_01, p01_sg)
            auc01_bio_l1, lo01_bl1, hi01_bl1 = bootstrap_auc_ci(y_01, set_preds["CleanBio"]["p01_l1"])
            auc01_bio_ens, lo01_bens, hi01_bens = bootstrap_auc_ci(y_01, set_preds["CleanBio"]["p01_ens"])
            p01_bio_sel = set_preds["CleanBio"]["p01_cv_chosen"]
            auc01_bio_cvsel, lo01_bsel, hi01_bsel = bootstrap_auc_ci(y_01, p01_bio_sel)
            auc01_full_ens, lo01_fens, hi01_fens = bootstrap_auc_ci(y_01, set_preds["CleanFull"]["p01_ens"])
            brier_01 = float(brier_score_loss(y_01, p01_bio_sel))
            citl_01, cslope_01 = calibration_intercept_slope(y_01, p01_bio_sel)
            d01_vs_sg, _, _, p01_vs_sg = delong_delta_ci(y_01, p01_sg, p01_bio_sel)
            ci01_as_s = f"[{lo01_as:.3f}, {hi01_as:.3f}]"
            ci01_sg_s = f"[{lo01_sg:.3f}, {hi01_sg:.3f}]"
            ci01_bl1_s = f"[{lo01_bl1:.3f}, {hi01_bl1:.3f}]"
            ci01_bens_s = f"[{lo01_bens:.3f}, {hi01_bens:.3f}]"
            ci01_bsel_s = f"[{lo01_bsel:.3f}, {hi01_bsel:.3f}]"
            ci01_fens_s = f"[{lo01_fens:.3f}, {hi01_fens:.3f}]"
        else:
            auc01_as = auc01_sg = auc01_bio_l1 = auc01_bio_ens = auc01_bio_cvsel = auc01_full_ens = np.nan
            brier_01 = citl_01 = cslope_01 = d01_vs_sg = p01_vs_sg = np.nan
            ci01_as_s = ci01_sg_s = ci01_bl1_s = ci01_bens_s = ci01_bsel_s = ci01_fens_s = "—"

        row = {
            "endpoint_id": ep["id"],
            "tier": ep["tier"],
            "scope": ep["scope"],
            "label": ep["label"],
            "n_dev": f"{int((y_tr==1).sum())}/{len(y_tr)}",
            "n_holdout02": f"{int((y_02==1).sum())}/{len(y_02)}",
            "n_holdout01": f"{int((y_01==1).sum())}/{len(y_01)}" if len(y_01) else "—",
            "single_marker_name": ep["single_name"],
            "cv05_agesex_auc": safe_auc(y_tr, oof_as),
            "cv05_single_auc": safe_auc(y_tr, oof_sg),
            "cv05_macro12_auc": safe_auc(y_tr, oof_m12),
            "cv05_p0bio_l1_auc": safe_auc(y_tr, set_preds["CleanBio_P0"]["oof_l1"]),
            "cv05_p0bio_ens_auc": safe_auc(y_tr, set_preds["CleanBio_P0"]["oof_ens"]),
            "cv05_bio_l1_auc": safe_auc(y_tr, set_preds["CleanBio"]["oof_l1"]),
            "cv05_bio_ens_auc": safe_auc(y_tr, set_preds["CleanBio"]["oof_ens"]),
            "cv05_full_l1_auc": safe_auc(y_tr, set_preds["CleanFull"]["oof_l1"]),
            "cv05_full_ens_auc": safe_auc(y_tr, set_preds["CleanFull"]["oof_ens"]),
            "bio_cv_selected_model": set_preds["CleanBio"]["cv_choice"],
            "hold02_agesex_auc": auc02_as,
            "hold02_agesex_ci": f"[{lo_as:.3f}, {hi_as:.3f}]",
            "hold02_single_auc": auc02_sg,
            "hold02_single_ci": f"[{lo_sg:.3f}, {hi_sg:.3f}]",
            "hold02_macro12_auc": auc02_m12,
            "hold02_macro12_ci": f"[{lo_m12:.3f}, {hi_m12:.3f}]",
            "hold02_p0bio_l1_auc": auc02_p0_l1,
            "hold02_p0bio_l1_ci": f"[{lo_p0l1:.3f}, {hi_p0l1:.3f}]",
            "hold02_p0bio_ens_auc": auc02_p0_ens,
            "hold02_p0bio_ens_ci": f"[{lo_p0ens:.3f}, {hi_p0ens:.3f}]",
            "hold02_p0bio_cvsel_auc": safe_auc(y_02, p02_p0_sel),
            "hold02_bio_l1_auc": auc02_bio_l1,
            "hold02_bio_l1_ci": f"[{lo_bl1:.3f}, {hi_bl1:.3f}]",
            "hold02_bio_ens_auc": auc02_bio_ens,
            "hold02_bio_ens_ci": f"[{lo_bens:.3f}, {hi_bens:.3f}]",
            "hold02_bio_cvsel_auc": safe_auc(y_02, p02_bio_sel),
            "hold02_full_l1_auc": auc02_full_l1,
            "hold02_full_l1_ci": f"[{lo_fl1:.3f}, {hi_fl1:.3f}]",
            "hold02_full_ens_auc": auc02_full_ens,
            "hold02_full_ens_ci": f"[{lo_fens:.3f}, {hi_fens:.3f}]",
            "hold02_brier_bio": float(brier_score_loss(y_02, p02_bio_sel)),
            "hold02_cal_intercept": citl_02,
            "hold02_cal_slope": cslope_02,
            "delta_v2_vs_p0": d_v2_p0,
            "delta_v2_vs_p0_ci": f"[{d_vp_lo:+.3f}, {d_vp_hi:+.3f}]",
            "p_v2_vs_p0": p_v2_p0,
            "delta_bio_vs_single": d_vs_sg,
            "delta_bio_vs_single_ci": f"[{d_sg_lo:+.3f}, {d_sg_hi:+.3f}]",
            "p_bio_vs_single": p_vs_sg,
            "delta_bio_vs_agesex": d_vs_as,
            "p_bio_vs_agesex": p_vs_as,
            "delta_full_vs_bio": d_full_bio,
            "delta_full_vs_bio_ci": f"[{d_fb_lo:+.3f}, {d_fb_hi:+.3f}]",
            "p_full_vs_bio": p_full_bio,
            "hold01_agesex_auc": auc01_as,
            "hold01_agesex_ci": ci01_as_s,
            "hold01_single_auc": auc01_sg,
            "hold01_single_ci": ci01_sg_s,
            "hold01_bio_l1_auc": auc01_bio_l1,
            "hold01_bio_l1_ci": ci01_bl1_s,
            "hold01_bio_ens_auc": auc01_bio_ens,
            "hold01_bio_ens_ci": ci01_bens_s,
            "hold01_bio_cvsel_auc": auc01_bio_cvsel,
            "hold01_bio_cvsel_ci": ci01_bsel_s,
            "hold01_full_ens_auc": auc01_full_ens,
            "hold01_full_ens_ci": ci01_fens_s,
            "hold01_brier_bio": brier_01,
            "hold01_cal_intercept": citl_01,
            "hold01_cal_slope": cslope_01,
            "hold01_delta_vs_single": d01_vs_sg,
            "hold01_p_vs_single": p01_vs_sg,
        }
        rows.append(row)
        details[ep["id"]] = {
            "tr_idx": tr_idx, "te02_idx": te02_idx, "te01_idx": te01_idx,
            "CleanBio_P0": set_preds["CleanBio_P0"],
            "CleanBio": set_preds["CleanBio"],
            "CleanFull": set_preds["CleanFull"],
        }
        print(
            f"  [{ep['id']:35s}] Hold02: {ep['single_name']}={auc02_sg:.3f} | P0(107D)={safe_auc(y_02, p02_p0_sel):.3f} -> "
            f"V2(130D L1/Ens)={auc02_bio_l1:.3f}/{auc02_bio_ens:.3f} [ΔV2-P0={d_v2_p0:+.3f}, P={p_v2_p0:.3g}] | "
            f"Full(L1/Ens)={auc02_full_l1:.3f}/{auc02_full_ens:.3f}",
            flush=True,
        )

    return pd.DataFrame(rows), details


# =========================================================================== #
# 5. Clean Early-Half -> Late-Half S2_01 (P0 Phys-5 vs V2 Task-Book Phys-10 + LoG Texture)
# =========================================================================== #
def evaluate_clean_s201_early_to_late(ds: dict, ep_s201: dict) -> dict:
    """
    100% of feature selection, L1-LASSO texture Rad-Score fitting, and models are locked ONLY on
    early half of 2026-05 (n_train = 510), evaluated strictly once on untouched late half (n_test = 510).
    Compares P0 Clean Phys-5 vs V2 Task-Book Phys-10 (adding V2 lobar airway/lobe ratio, dysanapsis,
    local companion BAR, and spherical-opening BV5/TBV) +/- early-locked 1,425D texture +/- Age+Sex.
    """
    meta = ds["meta"]
    X_clean = ds["X_clean"]
    coh = meta["cohort"].to_numpy(str)
    y_all = ep_s201["y"]

    idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
    order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
    s_idx = idx05[order]
    half = len(s_idx) // 2
    tr_idx, te_idx = s_idx[:half], s_idx[half:]
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    bcos_idx = np.flatnonzero((coh == "2026-05") & (meta["bcos_any"].to_numpy(int) == 1))

    age_sex = np.column_stack([
        pd.to_numeric(meta["Age"], errors="coerce").to_numpy(float),
        pd.to_numeric(meta["Sex_Male"], errors="coerce").to_numpy(float),
    ])

    phys5_cols = [
        "orig_hu::Lung_LAA950_pct",
        "orig_hu::Lung_Perc15_HU",
        "orig_hu::Upper_minus_Lower_LAA950_pct",
        "aq::Pi10",
        "aq::WA_pct_all",
    ]
    v2_phys10_cols = phys5_cols + [
        "v2::Lobar_Airway_to_Lobe_Vol_permille_RUL",
        "v2::Lobar_Airway_to_Lobe_Vol_permille_RLL",
        "v2::Dysanapsis_Airway_to_LungCubeRoot",
        "v2::Local_Companion_BAR_gt1_pct",
        "v2::BV5_TBV_pct",
    ]

    X_p5 = X_clean[phys5_cols].to_numpy(float)
    X_v2p10 = X_clean[v2_phys10_cols].to_numpy(float)
    X_as_p5 = np.column_stack([age_sex, X_p5])
    X_as_v2p10 = np.column_stack([age_sex, X_v2p10])
    X_tex = X_clean[ds["pure_tex_cols"]].to_numpy(float)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_tex_tr = np.zeros(len(tr_idx))
    for itr, iva in skf.split(X_tex[tr_idx], y_tr):
        med = np.nanmedian(X_tex[tr_idx][itr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_i = np.where(np.isfinite(X_tex[tr_idx][itr]), X_tex[tr_idx][itr], med)
        Xva_i = np.where(np.isfinite(X_tex[tr_idx][iva]), X_tex[tr_idx][iva], med)
        mu = Xtr_i.mean(axis=0)
        sd = np.where(Xtr_i.std(axis=0) < 1e-8, 1.0, Xtr_i.std(axis=0))
        l1 = LogisticRegressionCV(
            Cs=[0.02, 0.05, 0.1, 0.25, 0.5], cv=3, penalty="l1", solver="liblinear",
            scoring="roc_auc", class_weight="balanced", max_iter=1000, random_state=SEED,
        ).fit((Xtr_i - mu) / sd, y_tr[itr])
        oof_tex_tr[iva] = l1.decision_function((Xva_i - mu) / sd)

    med_all_tr = np.nanmedian(X_tex[tr_idx], axis=0)
    med_all_tr = np.where(np.isfinite(med_all_tr), med_all_tr, 0.0)
    Xtr_tex_i = np.where(np.isfinite(X_tex[tr_idx]), X_tex[tr_idx], med_all_tr)
    Xte_tex_i = np.where(np.isfinite(X_tex[te_idx]), X_tex[te_idx], med_all_tr)
    Xbcos_tex_i = np.where(np.isfinite(X_tex[bcos_idx]), X_tex[bcos_idx], med_all_tr)
    mu_tex = Xtr_tex_i.mean(axis=0)
    sd_tex = np.where(Xtr_tex_i.std(axis=0) < 1e-8, 1.0, Xtr_tex_i.std(axis=0))
    l1_tex_locked = LogisticRegressionCV(
        Cs=[0.02, 0.05, 0.1, 0.25, 0.5], cv=3, penalty="l1", solver="liblinear",
        scoring="roc_auc", class_weight="balanced", max_iter=1000, random_state=SEED,
    ).fit((Xtr_tex_i - mu_tex) / sd_tex, y_tr)
    radscore_te = l1_tex_locked.decision_function((Xte_tex_i - mu_tex) / sd_tex)
    radscore_bcos = l1_tex_locked.decision_function((Xbcos_tex_i - mu_tex) / sd_tex)
    n_nonzero_tex = int(np.sum(np.abs(l1_tex_locked.coef_.ravel()) > 1e-8))

    p_te_as = fit_eval_simple_logistic(age_sex[tr_idx], y_tr, age_sex[te_idx])
    p_te_p5 = fit_eval_simple_logistic(X_p5[tr_idx], y_tr, X_p5[te_idx])
    p_te_v2p10 = fit_eval_simple_logistic(X_v2p10[tr_idx], y_tr, X_v2p10[te_idx])
    p_te_as_p5 = fit_eval_simple_logistic(X_as_p5[tr_idx], y_tr, X_as_p5[te_idx])
    p_te_as_v2p10 = fit_eval_simple_logistic(X_as_v2p10[tr_idx], y_tr, X_as_v2p10[te_idx])
    p_te_tex_only = 1.0 / (1.0 + np.exp(-np.clip(radscore_te, -30, 30)))

    p_te_p5_tex = fit_eval_simple_logistic(
        np.column_stack([X_p5[tr_idx], oof_tex_tr]), y_tr,
        np.column_stack([X_p5[te_idx], radscore_te]),
    )
    p_te_v2p10_tex = fit_eval_simple_logistic(
        np.column_stack([X_v2p10[tr_idx], oof_tex_tr]), y_tr,
        np.column_stack([X_v2p10[te_idx], radscore_te]),
    )
    p_te_as_p5_tex = fit_eval_simple_logistic(
        np.column_stack([X_as_p5[tr_idx], oof_tex_tr]), y_tr,
        np.column_stack([X_as_p5[te_idx], radscore_te]),
    )
    p_te_as_v2p10_tex = fit_eval_simple_logistic(
        np.column_stack([X_as_v2p10[tr_idx], oof_tex_tr]), y_tr,
        np.column_stack([X_as_v2p10[te_idx], radscore_te]),
    )
    p_bcos = fit_eval_simple_logistic(
        np.column_stack([X_v2p10[tr_idx], oof_tex_tr]), y_tr,
        np.column_stack([X_v2p10[bcos_idx], radscore_bcos]),
    )

    d_v2_over_p5, lo_v2, hi_v2, p_v2 = delong_delta_ci(y_te, p_te_p5, p_te_v2p10)
    d_tex_over_p5, lo1, hi1, p1 = delong_delta_ci(y_te, p_te_p5, p_te_p5_tex)
    d_tex_over_v2p10, lo_tv2, hi_tv2, p_tv2 = delong_delta_ci(y_te, p_te_v2p10, p_te_v2p10_tex)
    d_tex_over_asp5, lo2, hi2, p2 = delong_delta_ci(y_te, p_te_as_p5, p_te_as_p5_tex)
    d_tex_over_asv2p10, lo3, hi3, p3 = delong_delta_ci(y_te, p_te_as_v2p10, p_te_as_v2p10_tex)

    return {
        "n_early_train": int(len(tr_idx)),
        "n_late_holdout": int(len(te_idx)),
        "n_heldout_BCOS": int(len(bcos_idx)),
        "n_pure_tex_pool": int(len(ds["pure_tex_cols"])),
        "n_nonzero_tex_early_locked": n_nonzero_tex,
        "late_auc_agesex": safe_auc(y_te, p_te_as),
        "late_auc_clean_phys5": safe_auc(y_te, p_te_p5),
        "late_auc_v2_phys10": safe_auc(y_te, p_te_v2p10),
        "delta_v2_phys10_over_phys5": d_v2_over_p5,
        "delta_v2_phys10_over_phys5_ci": f"[{lo_v2:+.3f}, {hi_v2:+.3f}]",
        "p_v2_phys10_over_phys5": p_v2,
        "late_auc_agesex_plus_phys5": safe_auc(y_te, p_te_as_p5),
        "late_auc_agesex_plus_v2_phys10": safe_auc(y_te, p_te_as_v2p10),
        "late_auc_pure_tex_only": safe_auc(y_te, p_te_tex_only),
        "late_auc_phys5_plus_tex": safe_auc(y_te, p_te_p5_tex),
        "late_auc_v2_phys10_plus_tex": safe_auc(y_te, p_te_v2p10_tex),
        "late_auc_agesex_phys5_plus_tex": safe_auc(y_te, p_te_as_p5_tex),
        "late_auc_agesex_v2_phys10_plus_tex": safe_auc(y_te, p_te_as_v2p10_tex),
        "delta_tex_over_phys5": d_tex_over_p5,
        "delta_tex_over_phys5_ci": f"[{lo1:+.3f}, {hi1:+.3f}]",
        "p_tex_over_phys5": p1,
        "delta_tex_over_v2_phys10": d_tex_over_v2p10,
        "delta_tex_over_v2_phys10_ci": f"[{lo_tv2:+.3f}, {hi_tv2:+.3f}]",
        "p_tex_over_v2_phys10": p_tv2,
        "delta_tex_over_agesex_phys5": d_tex_over_asp5,
        "delta_tex_over_agesex_phys5_ci": f"[{lo2:+.3f}, {hi2:+.3f}]",
        "p_tex_over_agesex_phys5": p2,
        "delta_tex_over_agesex_v2_phys10": d_tex_over_asv2p10,
        "delta_tex_over_agesex_v2_phys10_ci": f"[{lo3:+.3f}, {hi3:+.3f}]",
        "p_tex_over_agesex_v2_phys10": p3,
        "late_mean_prob_pure_J47": float(np.mean(p_te_v2p10_tex[y_te == 0])),
        "heldout_mean_prob_BCOS_n77": float(np.mean(p_bcos)),
        "late_mean_prob_pure_J44": float(np.mean(p_te_v2p10_tex[y_te == 1])),
    }


# =========================================================================== #
# 6. Non-Orthogonal 2D Phenotype, Negation-Aware NLP, Adjusted NT-proBNP & Firth Longitudinal
# =========================================================================== #
NEG_CLAUSE_RE = re.compile(r"未见|未提示|无明显|无|不宽|不大|未增宽|未增大|正常|除外|未发现")
POS_PA_RE = re.compile(r"肺动脉.*(?:增宽|扩张|高压|增粗)|肺心病")
POS_CM_RE = re.compile(r"(?:心影|心脏|心房|左房|右房|左心|右心|心腔).*(?:增大|扩大|饱满)|心大")
POS_EF_RE = re.compile(r"胸腔积液|胸水")


def negation_aware_flag(text: str, pos_re: re.Pattern) -> int:
    for clause in re.split(r"[，。；;,\n\r]+", str(text or "")):
        if pos_re.search(clause) and not NEG_CLAUSE_RE.search(clause):
            return 1
    return 0


def run_2d_and_clinical_outcome_reanalysis(ds: dict, endpoints: list[dict], ep_details: dict) -> dict:
    meta = ds["meta"]
    X_clean = ds["X_clean"]
    coh = meta["cohort"].to_numpy(str)
    is_j44 = meta["main_icd3"].to_numpy(str) == "J44"
    idx_j44 = np.flatnonzero(is_j44)

    all_icds = meta["all_icds"].tolist()
    has_p = lambda prefs: np.array([any(any(c.startswith(p) for p in prefs) for c in xs) for xs in all_icds], dtype=bool)
    h_J96 = has_p(("J96",))
    h_I27_any = has_p(("I27",))
    h_I27_clean = h_I27_any & (~has_p(("I27.0", "I26")))
    h_I50 = has_p(("I50",))
    h_I48 = has_p(("I48",))
    y_rh_all = (h_J96 | h_I27_clean).astype(int)
    y_af_all = h_I48.astype(int)

    X_bio = X_clean[ds["clean_bio_cols"]].to_numpy(float)
    tr05_j44 = np.flatnonzero((coh == "2026-05") & is_j44)
    ext_j44 = np.flatnonzero(np.isin(coh, ["2026-02", "2026-01"]) & is_j44)

    def _fit_cv_locked_axis(y_target: np.ndarray):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_l1, oof_ens = np.zeros(len(tr05_j44)), np.zeros(len(tr05_j44))
        for itr, iva in skf.split(X_bio[tr05_j44], y_target[tr05_j44]):
            b = fit_calibrated_phenotyper(X_bio[tr05_j44][itr], y_target[tr05_j44][itr], screen_top80=False, seed=SEED)
            pr = predict_calibrated_phenotyper(b, X_bio[tr05_j44][iva])
            oof_l1[iva], oof_ens[iva] = pr["L1_LASSO"], pr["SoftRank_Ensemble"]
        m_sel = "SoftRank_Ensemble" if safe_auc(y_target[tr05_j44], oof_ens) >= safe_auc(y_target[tr05_j44], oof_l1) else "L1_LASSO"
        oof_sel = oof_ens if m_sel == "SoftRank_Ensemble" else oof_l1
        fpr, tpr, thr = roc_curve(y_target[tr05_j44], oof_sel)
        tau = float(thr[int(np.nanargmax(tpr - fpr))])
        fb = fit_calibrated_phenotyper(X_bio[tr05_j44], y_target[tr05_j44], screen_top80=False, seed=SEED)
        scores = np.full(len(meta), np.nan)
        scores[tr05_j44] = oof_sel
        scores[ext_j44] = predict_calibrated_phenotyper(fb, X_bio[ext_j44])[m_sel]
        return scores, tau, m_sel

    p_rh, tau_rh, m_rh = _fit_cv_locked_axis(y_rh_all)
    p_af, tau_af, m_af = _fit_cv_locked_axis(y_af_all)

    j44_df = meta.iloc[idx_j44].copy().reset_index(drop=True)
    j44_df["orig_meta_idx"] = idx_j44
    j44_df["P_RH"] = p_rh[idx_j44]
    j44_df["P_AF"] = p_af[idx_j44]
    j44_df["has_J96"] = h_J96[idx_j44].astype(int)
    j44_df["has_I27_clean"] = h_I27_clean[idx_j44].astype(int)
    j44_df["has_I50"] = h_I50[idx_j44].astype(int)
    j44_df["has_I48"] = h_I48[idx_j44].astype(int)
    j44_df["zero_hit_baseline"] = ((j44_df["has_J96"] + j44_df["has_I27_clean"] + j44_df["has_I50"] + j44_df["has_I48"]) == 0).astype(int)

    quads = []
    for r_v, a_v in zip(j44_df["P_RH"], j44_df["P_AF"]):
        hr, ha = r_v >= tau_rh, a_v >= tau_af
        if not hr and not ha:
            quads.append("Q0_LowBoth")
        elif hr and not ha:
            quads.append("Q1_HighRH_Only")
        elif not hr and ha:
            quads.append("Q2_HighAF_Only")
        else:
            quads.append("Q3_HighBoth")
    j44_df["Quadrant"] = quads

    axis_corr = {}
    for cname, sdf in [
        ("Pooled_961", j44_df),
        ("Dev_2026_05", j44_df[j44_df["cohort"] == "2026-05"]),
        ("Holdout_2026_02", j44_df[j44_df["cohort"] == "2026-02"]),
        ("Holdout_2026_01", j44_df[j44_df["cohort"] == "2026-01"]),
    ]:
        r_s, p_s = spearmanr(sdf["P_RH"], sdf["P_AF"])
        axis_corr[cname] = {"n": int(len(sdf)), "spearman_rho": float(r_s), "p_value": float(p_s)}

    full_rep = j44_df["CT_Impression_Text"].fillna("") + "。" + j44_df["CT_Findings_Text"].fillna("")
    j44_df["rad_pa_negaware"] = full_rep.map(lambda s: negation_aware_flag(s, POS_PA_RE))
    j44_df["rad_cm_negaware"] = full_rep.map(lambda s: negation_aware_flag(s, POS_CM_RE))
    j44_df["rad_ef_negaware"] = full_rep.map(lambda s: negation_aware_flag(s, POS_EF_RE))

    rad_agreement = {
        "PA_enlargement_rate_all": float(j44_df["rad_pa_negaware"].mean()),
        "PA_enlargement_auc_by_PRH": safe_auc(j44_df["rad_pa_negaware"], j44_df["P_RH"]),
        "PA_enlargement_kappa_at_tauRH": float(cohen_kappa_score(j44_df["rad_pa_negaware"], (j44_df["P_RH"] >= tau_rh).astype(int))),
        "Cardiomegaly_rate_all": float(j44_df["rad_cm_negaware"].mean()),
        "Cardiomegaly_auc_by_PAF": safe_auc(j44_df["rad_cm_negaware"], j44_df["P_AF"]),
        "Cardiomegaly_kappa_at_tauAF": float(cohen_kappa_score(j44_df["rad_cm_negaware"], (j44_df["P_AF"] >= tau_af).astype(int))),
        "Effusion_rate_all": float(j44_df["rad_ef_negaware"].mean()),
    }

    j44_X = X_clean.iloc[idx_j44].reset_index(drop=True)
    la_ml = j44_X["norm_rad::heart_atrium_left::original_shape_MeshVolume"].to_numpy(float) / 1000.0
    acute_mask = j44_df["main_icd5"].isin(["J44.1", "J44.0"]).to_numpy(bool)
    stable_mask = (j44_df["main_icd5"] == "J44.9").to_numpy(bool)
    bsa_ok = j44_df["BSA_m2"].notna().to_numpy(bool)
    la_bsa = np.where(bsa_ok, la_ml / j44_df["BSA_m2"].to_numpy(float), np.nan)

    sens_checks = {
        "acute_j44_pct": float(acute_mask.mean() * 100.0),
        "stable_j44_pct": float(stable_mask.mean() * 100.0),
        "AF_auc_acute_PRH_PAF": safe_auc(j44_df.loc[acute_mask, "has_I48"], j44_df.loc[acute_mask, "P_AF"]),
        "AF_auc_stable_PAF": safe_auc(j44_df.loc[stable_mask, "has_I48"], j44_df.loc[stable_mask, "P_AF"]),
        "RF_auc_acute_PRH": safe_auc(j44_df.loc[acute_mask, "has_J96"], j44_df.loc[acute_mask, "P_RH"]),
        "RF_auc_stable_PRH": safe_auc(j44_df.loc[stable_mask, "has_J96"], j44_df.loc[stable_mask, "P_RH"]),
        "sharp_kernel_j44_n": int((j44_df["kernel_group"] == "Sharp_Lung_Bone").sum()),
        "soft_kernel_j44_n": int((j44_df["kernel_group"] == "Standard_Soft").sum()),
        "sharp_kernel_LAA950_median": float(np.nanmedian(j44_X.loc[j44_df["kernel_group"] == "Sharp_Lung_Bone", "orig_hu::Lung_LAA950_pct"])) if (j44_df["kernel_group"] == "Sharp_Lung_Bone").any() else np.nan,
        "soft_kernel_LAA950_median": float(np.nanmedian(j44_X.loc[j44_df["kernel_group"] == "Standard_Soft", "orig_hu::Lung_LAA950_pct"])) if (j44_df["kernel_group"] == "Standard_Soft").any() else np.nan,
        "sharp_kernel_Perc15_median": float(np.nanmedian(j44_X.loc[j44_df["kernel_group"] == "Sharp_Lung_Bone", "orig_hu::Lung_Perc15_HU"])) if (j44_df["kernel_group"] == "Sharp_Lung_Bone").any() else np.nan,
        "soft_kernel_Perc15_median": float(np.nanmedian(j44_X.loc[j44_df["kernel_group"] == "Standard_Soft", "orig_hu::Lung_Perc15_HU"])) if (j44_df["kernel_group"] == "Standard_Soft").any() else np.nan,
        "sharp_kernel_AF_auc_PAF": safe_auc(j44_df.loc[j44_df["kernel_group"] == "Sharp_Lung_Bone", "has_I48"], j44_df.loc[j44_df["kernel_group"] == "Sharp_Lung_Bone", "P_AF"]),
        "soft_kernel_AF_auc_PAF": safe_auc(j44_df.loc[j44_df["kernel_group"] == "Standard_Soft", "has_I48"], j44_df.loc[j44_df["kernel_group"] == "Standard_Soft", "P_AF"]),
        "sharp_kernel_RF_auc_PRH": safe_auc(j44_df.loc[j44_df["kernel_group"] == "Sharp_Lung_Bone", "has_J96"], j44_df.loc[j44_df["kernel_group"] == "Sharp_Lung_Bone", "P_RH"]),
        "soft_kernel_RF_auc_PRH": safe_auc(j44_df.loc[j44_df["kernel_group"] == "Standard_Soft", "has_J96"], j44_df.loc[j44_df["kernel_group"] == "Standard_Soft", "P_RH"]),
        "BSA_subset_n": int(bsa_ok.sum()),
        "BSA_subset_AF_auc_raw_LA": safe_auc(j44_df.loc[bsa_ok, "has_I48"], la_ml[bsa_ok]),
        "BSA_subset_AF_auc_LA_per_BSA": safe_auc(j44_df.loc[bsa_ok, "has_I48"], la_bsa[bsa_ok]),
        "Native_AQ_only_n": int((j44_df["aq_rescued"] == 0).sum()),
        "Native_AQ_only_RF_auc_PRH": safe_auc(j44_df.loc[j44_df["aq_rescued"] == 0, "has_J96"], j44_df.loc[j44_df["aq_rescued"] == 0, "P_RH"]),
    }

    c848 = pd.read_excel(COHORT848_XLSX)
    c848["nid"] = c848["pid"].map(nid)
    c848 = c848[c848["nid"] != ""].drop_duplicates("nid")
    df848 = j44_df[j44_df["nid"] != ""].drop_duplicates("nid").merge(c848, on="nid", how="inner")
    df848["eGFR"] = ckd_epi_2021_egfr(
        pd.to_numeric(df848["肌酐"], errors="coerce").to_numpy(float),
        pd.to_numeric(df848["年龄"], errors="coerce").to_numpy(float),
        pd.to_numeric(df848["性别_男"], errors="coerce").to_numpy(float),
    )

    bnp_df = df848[df848["NTproBNP"].notna() & (df848["NTproBNP"] > 0) & df848["eGFR"].notna()].copy()
    bnp_df["log10_BNP"] = np.log10(bnp_df["NTproBNP"].to_numpy(float))

    def _partial_spearman(df_sub: pd.DataFrame, x_col: str, y_col: str, cov_cols: list[str]) -> tuple[float, float]:
        sub = df_sub[[x_col, y_col] + cov_cols].dropna()
        if len(sub) < 12:
            return np.nan, np.nan
        rx = rankdata(sub[x_col].to_numpy(float))
        ry = rankdata(sub[y_col].to_numpy(float))
        Z = np.column_stack([np.ones(len(sub))] + [rankdata(sub[c].to_numpy(float)) for c in cov_cols])
        bx, _, _, _ = np.linalg.lstsq(Z, rx, rcond=None)
        by, _, _, _ = np.linalg.lstsq(Z, ry, rcond=None)
        ex, ey = rx - Z @ bx, ry - Z @ by
        r = float(np.corrcoef(ex, ey)[0, 1])
        df_deg = len(sub) - len(cov_cols) - 2
        if df_deg <= 2 or abs(r) >= 1.0:
            return r, np.nan
        t_stat = r * np.sqrt(df_deg / max(1e-12, 1.0 - r * r))
        p_val = float(2.0 * norm.sf(abs(t_stat)))
        return r, p_val

    covs_full = ["年龄", "性别_男", "eGFR", "has_I48", "has_I50"]
    covs_0hit = ["年龄", "性别_男", "eGFR"]
    r_part_all, p_part_all = _partial_spearman(bnp_df, "P_AF", "NTproBNP", covs_full)
    bnp_02 = bnp_df[bnp_df["cohort"] == "2026-02"]
    r_part_02, p_part_02 = _partial_spearman(bnp_02, "P_AF", "NTproBNP", covs_full)
    bnp_02_0hit = bnp_02[bnp_02["zero_hit_baseline"] == 1]
    r_part_02_0hit, p_part_02_0hit = _partial_spearman(bnp_02_0hit, "P_AF", "NTproBNP", covs_0hit)

    y_bnp900_02 = (bnp_02["NTproBNP"].to_numpy(float) >= 900.0).astype(int)
    paf_z02 = (bnp_02["P_AF"].to_numpy(float) - bnp_02["P_AF"].mean()) / max(1e-8, bnp_02["P_AF"].std())
    prh_z02 = (bnp_02["P_RH"].to_numpy(float) - bnp_02["P_RH"].mean()) / max(1e-8, bnp_02["P_RH"].std())
    Xbnp_adj02 = np.column_stack([
        paf_z02,
        prh_z02,
        (bnp_02["年龄"].to_numpy(float) - 75.0) / 10.0,
        bnp_02["性别_男"].to_numpy(float),
        (bnp_02["eGFR"].to_numpy(float) - 80.0) / 20.0,
        bnp_02["has_I48"].to_numpy(float),
        bnp_02["has_I50"].to_numpy(float),
    ])
    firth_bnp02 = firth_logistic_or(y_bnp900_02, Xbnp_adj02, ["P_AF_perSD", "P_RH_perSD", "Age_10y", "Male", "eGFR_20", "Base_I48", "Base_I50"])

    ntprobnp_adjusted = {
        "n_with_bnp_and_egfr_all": int(len(bnp_df)),
        "n_with_bnp_and_egfr_holdout02": int(len(bnp_02)),
        "n_holdout02_zero_hit": int(len(bnp_02_0hit)),
        "partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF": r_part_all,
        "partial_p_PAF_all": p_part_all,
        "partial_rho_PAF_hold02_adj_AgeSexEGFR_AF_HF": r_part_02,
        "partial_p_PAF_hold02": p_part_02,
        "partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR": r_part_02_0hit,
        "partial_p_PAF_hold02_0Hit": p_part_02_0hit,
        "imaging_only_auc_BNP900_hold02_PAF": safe_auc(y_bnp900_02, bnp_02["P_AF"]),
        "firth_hold02_BNP900_PAF_perSD": firth_bnp02[firth_bnp02["term"] == "P_AF_perSD"].iloc[0].to_dict(),
    }

    firth_rows = []
    outcomes_6 = [
        ("y_cardio", "time_to_first_cardio", "1年心血管再住院 (≤365d)"),
        ("y_resp", "time_to_first_resp", "1年呼吸再住院 (≤365d)"),
        ("y_cp", "time_to_first_cp", "1年复合心肺再住院 (≤365d)"),
        ("cardio_event", "time_to_first_cardio", "全随访期心血管事件 (未校正随访时长敏感性)"),
        ("resp_event", "time_to_first_resp", "全随访期呼吸再住院 (含阴性结果完整披露)"),
        ("any_cp_event", "time_to_first_cp", "全随访期复合心肺事件"),
    ]

    # Axis calibration & discrimination on both internal holdout batches (2026-02 and 2026-01)
    axis_holdout_metrics = {}
    for h_tag, h_coh in [("Holdout_2026_02", "2026-02"), ("Holdout_2026_01", "2026-01")]:
        mh = (j44_df["cohort"] == h_coh).to_numpy(bool)
        if int(mh.sum()) >= 10:
            y_rh_h = ((j44_df.loc[mh, "has_J96"] == 1) | (j44_df.loc[mh, "has_I27_clean"] == 1)).astype(int).to_numpy()
            y_j96_h = j44_df.loc[mh, "has_J96"].to_numpy(int)
            y_af_h = j44_df.loc[mh, "has_I48"].to_numpy(int)
            prh_h = j44_df.loc[mh, "P_RH"].to_numpy(float)
            paf_h = j44_df.loc[mh, "P_AF"].to_numpy(float)
            citl_rh, slp_rh = calibration_intercept_slope(y_rh_h, prh_h)
            citl_af, slp_af = calibration_intercept_slope(y_af_h, paf_h)
            auc_rh_j96, lo_rh_j96, hi_rh_j96 = bootstrap_auc_ci(y_j96_h, prh_h)
            auc_af_i48, lo_af_i48, hi_af_i48 = bootstrap_auc_ci(y_af_h, paf_h)
            axis_holdout_metrics[h_tag] = {
                "n_J44": int(mh.sum()),
                "n_J96": int(y_j96_h.sum()),
                "n_RH_composite": int(y_rh_h.sum()),
                "n_I48": int(y_af_h.sum()),
                "PRH_for_J96_auc": auc_rh_j96,
                "PRH_for_J96_ci": f"[{lo_rh_j96:.3f}, {hi_rh_j96:.3f}]",
                "PRH_cal_intercept": citl_rh,
                "PRH_cal_slope": slp_rh,
                "PAF_for_I48_auc": auc_af_i48,
                "PAF_for_I48_ci": f"[{lo_af_i48:.3f}, {hi_af_i48:.3f}]",
                "PAF_cal_intercept": citl_af,
                "PAF_cal_slope": slp_af,
            }

    for sub_tag, sub_d in [
        ("All_cohort848", df848),
        ("Holdout_2026_02", df848[df848["cohort"] == "2026-02"]),
        ("Landmark_gt30d_cohort848", df848[(df848["time_to_first_cp"].isna()) | (df848["time_to_first_cp"] > 30.0)]),
    ]:
        q1_i = (sub_d["Quadrant"] == "Q1_HighRH_Only").astype(float).to_numpy()
        q2_i = (sub_d["Quadrant"] == "Q2_HighAF_Only").astype(float).to_numpy()
        q3_i = (sub_d["Quadrant"] == "Q3_HighBoth").astype(float).to_numpy()
        age_c = ((pd.to_numeric(sub_d["年龄"], errors="coerce") - 75.0) / 10.0).fillna(0.0).to_numpy()
        sex_c = pd.to_numeric(sub_d["性别_男"], errors="coerce").fillna(0.0).to_numpy()
        cci_c = pd.to_numeric(sub_d["CCI"], errors="coerce").fillna(0.0).to_numpy()
        pre_h = pd.to_numeric(sub_d["hosp_count_pre1y"], errors="coerce").fillna(0.0).to_numpy()
        base_af_hf = ((sub_d["has_I48"] == 1) | (sub_d["has_I50"] == 1)).astype(float).to_numpy()
        base_rf_cp = ((sub_d["has_J96"] == 1) | (sub_d["has_I27_clean"] == 1)).astype(float).to_numpy()

        X_f = np.column_stack([q1_i, q2_i, q3_i, age_c, sex_c, cci_c, pre_h, base_af_hf, base_rf_cp])
        c_f = ["Q1_vs_Q0", "Q2_vs_Q0", "Q3_vs_Q0", "Age_10y", "Male", "CCI", "Pre1y_Hosp", "Base_AF_HF", "Base_RF_CP"]

        for ev_col, _, ev_lbl in outcomes_6:
            yv = sub_d[ev_col].to_numpy(int)
            f_res = firth_logistic_or(yv, X_f, c_f)
            for _, rr in f_res[f_res["term"].isin(["Q1_vs_Q0", "Q2_vs_Q0", "Q3_vs_Q0", "Base_AF_HF", "Base_RF_CP"])].iterrows():
                firth_rows.append({
                    "subset": sub_tag,
                    "n_total": int(len(sub_d)),
                    "n_events": int(yv.sum()),
                    "outcome": ev_col,
                    "outcome_label": ev_lbl,
                    "term": rr["term"],
                    "firth_OR": rr["OR"],
                    "CI_lo": rr["CI_lo"],
                    "CI_hi": rr["CI_hi"],
                    "p_raw": rr["p_value"],
                })

    firth_df = pd.DataFrame(firth_rows)
    firth_df["q_bh_fdr"] = np.nan
    for st in firth_df["subset"].unique():
        m_q = (firth_df["subset"] == st) & (firth_df["term"].isin(["Q1_vs_Q0", "Q2_vs_Q0", "Q3_vs_Q0"]))
        firth_df.loc[m_q, "q_bh_fdr"] = bh_fdr(firth_df.loc[m_q, "p_raw"].to_numpy(float))

    idx848_in_meta = df848["orig_meta_idx"].to_numpy(int)
    X848_m12 = X_clean.iloc[idx848_in_meta][ds["macro12_cols"]].to_numpy(float)
    X848_clin = np.column_stack([
        pd.to_numeric(df848["年龄"], errors="coerce").fillna(75.0).to_numpy(float),
        pd.to_numeric(df848["性别_男"], errors="coerce").fillna(0.0).to_numpy(float),
        pd.to_numeric(df848["吸烟_现在"], errors="coerce").fillna(0.0).to_numpy(float),
        pd.to_numeric(df848["吸烟_既往"], errors="coerce").fillna(0.0).to_numpy(float),
        pd.to_numeric(df848["CCI"], errors="coerce").fillna(1.0).to_numpy(float),
        pd.to_numeric(df848["hosp_count_pre1y"], errors="coerce").fillna(0.0).to_numpy(float),
        df848["has_I48"].to_numpy(float),
        df848["has_I50"].to_numpy(float),
        df848["has_I27_clean"].to_numpy(float),
        df848["has_J96"].to_numpy(float),
    ])
    X848_comb = np.column_stack([X848_clin, X848_m12])

    prog_rows = []
    skf8 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    m05_848 = (df848["cohort"] == "2026-05").to_numpy(bool)
    m02_848 = (df848["cohort"] == "2026-02").to_numpy(bool)

    for ev_col, _, ev_lbl in outcomes_6[:3]:
        yv = df848[ev_col].to_numpy(int)
        oof_cl = cv_oof_simple_logistic(X848_clin, yv, skf8)
        oof_ct = cv_oof_simple_logistic(X848_m12, yv, skf8)
        oof_cb = cv_oof_simple_logistic(X848_comb, yv, skf8)
        d_cv, lo_c, hi_c, p_cv = delong_delta_ci(yv, oof_cl, oof_cb)

        p02_cl = fit_eval_simple_logistic(X848_clin[m05_848], yv[m05_848], X848_clin[m02_848])
        p02_ct = fit_eval_simple_logistic(X848_m12[m05_848], yv[m05_848], X848_m12[m02_848])
        p02_cb = fit_eval_simple_logistic(X848_comb[m05_848], yv[m05_848], X848_comb[m02_848])
        d_02, lo_2, hi_2, p_02 = delong_delta_ci(yv[m02_848], p02_cl, p02_cb)

        prog_rows.append({
            "outcome": ev_col,
            "label": ev_lbl,
            "events_all": f"{int(yv.sum())}/{len(yv)}",
            "cv_clin_auc": safe_auc(yv, oof_cl),
            "cv_ct_macro12_auc": safe_auc(yv, oof_ct),
            "cv_combined_auc": safe_auc(yv, oof_cb),
            "cv_delta_ci": f"{d_cv:+.3f} [{lo_c:+.3f}, {hi_c:+.3f}]",
            "cv_delong_p": p_cv,
            "events_hold02": f"{int(yv[m02_848].sum())}/{int(m02_848.sum())}",
            "hold02_clin_auc": safe_auc(yv[m02_848], p02_cl),
            "hold02_ct_macro12_auc": safe_auc(yv[m02_848], p02_ct),
            "hold02_combined_auc": safe_auc(yv[m02_848], p02_cb),
            "hold02_delta_ci": f"{d_02:+.3f} [{lo_2:+.3f}, {hi_2:+.3f}]",
            "hold02_delong_p": p_02,
        })

    q_tab_rows = []
    for view_name, v_df in [
        ("Holdout_2026_02_AllJ44", j44_df[j44_df["cohort"] == "2026-02"]),
        ("Holdout_2026_01_AllJ44", j44_df[j44_df["cohort"] == "2026-01"]),
        ("cohort848_Pooled_0Hit_BaselineCodeFree", df848[df848["zero_hit_baseline"] == 1]),
        ("Holdout_2026_02_0Hit_BaselineCodeFree", df848[(df848["cohort"] == "2026-02") & (df848["zero_hit_baseline"] == 1)]),
    ]:
        for qk in ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]:
            sq = v_df[v_df["Quadrant"] == qk]
            rec = {
                "view": view_name,
                "quadrant": qk,
                "n": int(len(sq)),
                "pct": float(len(sq) / max(1, len(v_df)) * 100.0),
                "J96_pct": float(sq["has_J96"].mean() * 100.0) if len(sq) else np.nan,
                "I27clean_pct": float(sq["has_I27_clean"].mean() * 100.0) if len(sq) else np.nan,
                "I50_pct": float(sq["has_I50"].mean() * 100.0) if len(sq) else np.nan,
                "I48_pct": float(sq["has_I48"].mean() * 100.0) if len(sq) else np.nan,
                "rad_PA_pct": float(sq["rad_pa_negaware"].mean() * 100.0) if len(sq) else np.nan,
                "rad_CM_pct": float(sq["rad_cm_negaware"].mean() * 100.0) if len(sq) else np.nan,
            }
            if "y_resp" in sq.columns:
                rec["y_resp_1y_pct"] = float(sq["y_resp"].mean() * 100.0) if len(sq) else np.nan
                rec["y_cardio_1y_pct"] = float(sq["y_cardio"].mean() * 100.0) if len(sq) else np.nan
                bnp_valid = sq["NTproBNP"].dropna()
                rec["n_with_BNP"] = int(len(bnp_valid))
                rec["NTproBNP_median"] = float(bnp_valid.median()) if len(bnp_valid) else np.nan
            q_tab_rows.append(rec)

    return {
        "axis_models_cv_locked": {"RH_model": m_rh, "tau_RH": tau_rh, "AF_model": m_af, "tau_AF": tau_af},
        "axis_holdout_metrics": axis_holdout_metrics,
        "axis_correlations": axis_corr,
        "radiologist_negation_aware_agreement": rad_agreement,
        "sensitivity_checks": sens_checks,
        "ntprobnp_adjusted": ntprobnp_adjusted,
        "firth_longitudinal_df": firth_df,
        "prognostic_incremental_df": pd.DataFrame(prog_rows),
        "quadrant_views_df": pd.DataFrame(q_tab_rows),
        "j44_df": j44_df,
    }


# =========================================================================== #
# 7. Table 1 Builder (J44 & J47 Separated + Continuous-HU + V2 Task-Book Metrics)
# =========================================================================== #
def build_honest_table1(ds: dict) -> pd.DataFrame:
    meta = ds["meta"].copy()
    Xc = ds["X_clean"]
    aud = ds["audit_df"]
    coh = meta["cohort"].to_numpy(str)
    m3 = meta["main_icd3"].to_numpy(str)

    groups = [
        ("2026-05_J47_Bronchiectasis", (coh == "2026-05") & (m3 == "J47")),
        ("2026-05_J44_COPD_Dev", (coh == "2026-05") & (m3 == "J44")),
        ("2026-02_J44_COPD_Holdout1", (coh == "2026-02") & (m3 == "J44")),
        ("2026-01_J44_COPD_Holdout2", (coh == "2026-01") & (m3 == "J44")),
    ]

    def med_iqr(arr, d=1):
        v = pd.to_numeric(pd.Series(arr), errors="coerce").dropna().to_numpy(float)
        if len(v) == 0:
            return "—"
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        return f"{q50:.{d}f} [{q25:.{d}f}, {q75:.{d}f}]"

    all_icds = meta["all_icds"].tolist()
    has_p = lambda prefs: np.array([any(any(c.startswith(p) for p in prefs) for c in xs) for xs in all_icds], dtype=bool)
    h_I27_clean = has_p(("I27",)) & (~has_p(("I27.0", "I26")))
    h_I50 = has_p(("I50",))
    h_I48 = has_p(("I48",))
    h_J96 = has_p(("J96",))
    h_CAD = has_p(("I20", "I21", "I22", "I24", "I25"))
    is_acute_j44 = meta["main_icd5"].isin(["J44.1", "J44.0"]).to_numpy(bool)

    rows = []
    rows.append({"Variable": "Sample size, n"} | {gn: str(int(gm.sum())) for gn, gm in groups})
    rows.append({"Variable": "Scan year span (2013–2017 %)"} | {
        gn: f"{meta.loc[gm, 'scan_year'].min()}–{meta.loc[gm, 'scan_year'].max()} ({100.0*meta.loc[gm, 'scan_year'].between('2013','2017').mean():.1f}%)"
        for gn, gm in groups
    })
    rows.append({"Variable": "Age, years (median [IQR])"} | {gn: med_iqr(meta.loc[gm, "Age"], 1) for gn, gm in groups})
    rows.append({"Variable": "Male sex, n (%)"} | {
        gn: f"{int((meta.loc[gm, 'Sex_Male']==1).sum())} ({100.0*(meta.loc[gm, 'Sex_Male']==1).mean():.1f}%)" for gn, gm in groups
    })
    rows.append({"Variable": "Ever smoker (among recorded), n/N (%)"} | {
        gn: f"{int((meta.loc[gm, 'Ever_Smoker']==1).sum())}/{int(meta.loc[gm, 'Ever_Smoker'].notna().sum())} "
            f"({100.0*meta.loc[gm, 'Ever_Smoker'].dropna().mean():.1f}%)"
        for gn, gm in groups
    })
    rows.append({"Variable": "BSA available, n (median m²)"} | {
        gn: f"{int(meta.loc[gm, 'BSA_m2'].notna().sum())} ({meta.loc[gm, 'BSA_m2'].median():.2f})" if meta.loc[gm, "BSA_m2"].notna().any() else "0 (—)"
        for gn, gm in groups
    })
    rows.append({"Variable": "Acute exacerbation/infection admission (J44.1/J44.0), n (%)"} | {
        gn: f"{int(is_acute_j44[gm].sum())} ({100.0*is_acute_j44[gm].mean():.1f}%)" if "J44" in gn else "—"
        for gn, gm in groups
    })
    rows.append({"Variable": "Sharp reconstruction kernel, n (%)"} | {
        gn: f"{int((meta.loc[gm, 'kernel_group']=='Sharp_Lung_Bone').sum())} ({100.0*(meta.loc[gm, 'kernel_group']=='Sharp_Lung_Bone').mean():.1f}%)"
        for gn, gm in groups
    })
    for lbl, mask_b in [
        ("Coded respiratory failure (J96), n (%)", h_J96),
        ("Coded cor pulmonale / secondary PH (I27 excl. I27.0/I26), n (%)", h_I27_clean),
        ("Coded heart failure (I50), n (%)", h_I50),
        ("Coded atrial fibrillation (I48), n (%)", h_I48),
        ("Coded ischemic heart disease / CAD (I20–I25), n (%)", h_CAD),
    ]:
        rows.append({"Variable": lbl} | {gn: f"{int(mask_b[gm].sum())} ({100.0*mask_b[gm].mean():.1f}%)" for gn, gm in groups})

    for lbl, col, scale, dig in [
        ("Continuous-HU whole-lung Perc15, HU", "orig_hu::Lung_Perc15_HU", 1.0, 1),
        ("Continuous-HU whole-lung LAA-950, %", "orig_hu::Lung_LAA950_pct", 1.0, 1),
        ("Wells cross-sectional PA/AscAo diameter ratio", "clean::PA_AscAo_Diam_Ratio", 1.0, 3),
        ("3D PA/Ao volume ratio", "norm::PA_Ao_Volume_Ratio", 1.0, 3),
        ("Left atrial 3D volume, mL", "norm_rad::heart_atrium_left::original_shape_MeshVolume", 1e-3, 1),
        ("Right atrial 3D volume, mL", "norm_rad::heart_atrium_right::original_shape_MeshVolume", 1e-3, 1),
        ("RV/LV 3D volume ratio", "norm::RV_LV_Volume_Ratio", 1.0, 2),
        ("3D cardiothoracic ratio (CTR)", "norm::CardioThoracic_Ratio", 1.0, 3),
        ("Cross-sectional tracheal index (15–25 mm above carina)", "clean::Trachea_CrossSec_Index", 1.0, 3),
        ("Whole-tree AirQuant Pi10, mm", "aq::Pi10", 1.0, 2),
        ("V2 spherical-opening microvascular BV5/TBV, %", "v2::BV5_TBV_pct", 1.0, 1),
        ("V2 intraparenchymal airway-to-lung volume ratio, ‰", "v2::Intraparenchymal_Airway_to_Lung_Vol_permille", 1.0, 2),
        ("V2 dysanapsis ratio (Din / LungVol^1/3), mm/L^1/3", "v2::Dysanapsis_Airway_to_LungCubeRoot", 1.0, 2),
        ("V2 homologous inner-lumen BAR > 1.0 ectatic segments, %", "v2::Local_Companion_BAR_gt1_pct", 1.0, 2),
        ("V2 native-topology AirQuant WA%_G3–6, %", "v2::AQ_NativeTopology_WA_pct_gen3to6", 1.0, 1),
        ("V2 3D diaphragmatic dome height (P85–P10), mm", "v2::Diaphragm_3D_DomeHeight_Mean_mm", 1.0, 1),
    ]:
        s_val = Xc[col].to_numpy(float) * scale
        rows.append({"Variable": lbl} | {gn: med_iqr(s_val[gm], dig) for gn, gm in groups})

    # V2 Denoised Non-Gated CAC Agatston (median [IQR] and % >= 100 Agatston)
    cac_v2 = aud["v2::Denoised_NonGated_CAC_Agatston"].to_numpy(float)
    rows.append({"Variable": "V2 denoised non-gated CAC Agatston"} | {gn: med_iqr(cac_v2[gm], 1) for gn, gm in groups})
    rows.append({"Variable": "V2 denoised non-gated CAC ≥ 100 Agatston, n (%)"} | {
        gn: f"{int(np.sum(cac_v2[gm] >= 100.0))} ({100.0*np.nanmean(cac_v2[gm] >= 100.0):.1f}%)" for gn, gm in groups
    })

    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-table2", action="store_true", help="Reuse freshly computed table2 CSV to run steps 4-5 quickly")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96)
    print("RUNNING FORENSIC + V2 GRANT TASK-BOOK RE-ANALYSIS (P0 V1-BAN + V2 CALIBRATED + HEAD-TO-HEAD ABLATION)")
    print("=" * 96)

    ds = build_clean_1589_dataset(apply_qc=True)
    with open(OUT_DIR / "consort_qc_flow_summary.json", "w", encoding="utf-8") as fh_qc:
        json.dump(ds["consort_qc_flow"], fh_qc, ensure_ascii=False, indent=2)
    ds["qc_exclusions_df"].to_csv(OUT_DIR / "table_s1_consort_qc_exclusions.csv", index=False, encoding="utf-8-sig")
    print(f"[0] Automated Pre-Modeling Image & Segmentation QC Gate Applied: {ds['consort_qc_flow']['n_initial_total']} -> {ds['consort_qc_flow']['n_final_clean_total']} clean non-contrast CTs (-{ds['consort_qc_flow']['n_excluded_total']} excluded)")
    print(f"[1] Clean Feature Spaces Built (ZERO V1 toxic features; 23 V2 Task-Book calibrated operators integrated):")
    print(f"    Macro-12 = {len(ds['macro12_cols'])} | CleanBio_P0 = {len(ds['p0_bio_cols'])} | "
          f"CleanBio_V2 = {len(ds['clean_bio_cols'])} (+{len(ds['v2_taskbook_cols'])} V2 Task-Book) | "
          f"CleanFull_V2 = {len(ds['clean_full_cols'])} (PureTex 5-lobes+myo = {len(ds['pure_tex_cols'])})")

    t1_df = build_honest_table1(ds)
    t1_df.to_csv(OUT_DIR / "table1_honest_j47_and_j44_by_batch.csv", index=False, encoding="utf-8-sig")
    print("\n[2] Saved Honest Table 1 (J47 & J44 separated, continuous-HU + 6 V2 Task-Book Biomarkers):")
    print(t1_df.to_string(index=False))

    endpoints = build_clean_endpoints(ds["meta"])

    v2_aud_df = build_v1_vs_v2_taskbook_audit_table(ds, endpoints)
    v2_aud_df.to_csv(OUT_DIR / "table_v2_taskbook_6categories_audit.csv", index=False, encoding="utf-8-sig")
    print("\n[2b] Saved Grant Task-Book 6-Category V1 -> V2 Physical Calibration & Univariate Validation Table:")
    print(v2_aud_df[["taskbook_domain", "v2_label", "v2_j47_median_iqr", "v2_j44_median_iqr", "holdout_endpoint", "v1_holdout_auc", "v2_holdout_auc", "v2_direction", "v2_bh_fdr_q"]].to_string(index=False))

    print("\n[3] Evaluating All-Comer Primary Endpoints (P1-P9) & Secondary Comparators (P0 107D vs V2 130D vs Full 2,185D):")
    t2_path = OUT_DIR / "table2_allcomer_and_secondary_endpoints_clean.csv"
    if args.reuse_table2 and t2_path.is_file():
        ep_df = pd.read_csv(t2_path)
        ep_sub = [e for e in endpoints if e["id"] in ("P3_AllComer_I27clean_CP", "P4_AllComer_J96_RF")]
        _, ep_details = evaluate_all_endpoints(ds, ep_sub)
        print(f"  [Reused cached Table 2 ({len(ep_df)} endpoints) + fitted P3/P4 CleanBio_V2 models]")
    else:
        ep_df, ep_details = evaluate_all_endpoints(ds, endpoints)
        ep_df.to_csv(t2_path, index=False, encoding="utf-8-sig")
    # Save dedicated complete Second Holdout Batch 2026-01 full validation table (zero selective reporting!)
    h01_cols = [
        "endpoint_id", "tier", "label", "n_dev", "n_holdout02", "n_holdout01",
        "single_marker_name", "bio_cv_selected_model",
        "hold01_agesex_auc", "hold01_agesex_ci",
        "hold01_single_auc", "hold01_single_ci",
        "hold01_bio_l1_auc", "hold01_bio_l1_ci",
        "hold01_bio_ens_auc", "hold01_bio_ens_ci",
        "hold01_bio_cvsel_auc", "hold01_bio_cvsel_ci",
        "hold01_full_ens_auc", "hold01_full_ens_ci",
        "hold01_brier_bio", "hold01_cal_intercept", "hold01_cal_slope",
        "hold01_delta_vs_single", "hold01_p_vs_single",
    ]
    ep_df[ep_df["scope"] == "J44_3Batches"][[c for c in h01_cols if c in ep_df.columns]].to_csv(
        OUT_DIR / "table2c_holdout2026_01_full_validation.csv", index=False, encoding="utf-8-sig"
    )

    print("\n[4] Evaluating Clean Early-Half -> Late-Half Airway Spectrum (S1: P0_Phys5 vs V2_Phys10 +/- Early-Locked Texture):")
    ep_s201 = [e for e in endpoints if e["id"] == "S1_AirwaySpectrum_J44_vs_J47"][0]
    s201_res = evaluate_clean_s201_early_to_late(ds, ep_s201)
    print(json.dumps(s201_res, ensure_ascii=False, indent=2))

    # Cross-disease check on J47 (n=604): CleanBio_V2 trained on J44 vs single Wells PA/AscAo alone
    meta = ds["meta"]
    is_j47 = ((meta["cohort"] == "2026-05") & (meta["main_icd3"] == "J47")).to_numpy(bool)
    all_icds = meta["all_icds"].tolist()
    has_p = lambda prefs: np.array([any(any(c.startswith(p) for p in prefs) for c in xs) for xs in all_icds], dtype=bool)
    y_j47_cp = (has_p(("I27",)) & (~has_p(("I27.0", "I26"))))[is_j47].astype(int)
    y_j47_rf = has_p(("J96",))[is_j47].astype(int)
    wells_j47 = ds["X_clean"].loc[is_j47, "clean::PA_AscAo_Diam_Ratio"].to_numpy(float)
    pa_vol_j47 = ds["X_clean"].loc[is_j47, "norm::PA_Ao_Volume_Ratio"].to_numpy(float)
    fb_cp_j44 = ep_details["P3_AllComer_I27clean_CP"]["CleanBio"]["fb"]
    fb_rf_j44 = ep_details["P4_AllComer_J96_RF"]["CleanBio"]["fb"]
    X_bio_j47 = ds["X_clean"].loc[is_j47, ds["clean_bio_cols"]].to_numpy(float)
    p_j47_cp = predict_calibrated_phenotyper(fb_cp_j44, X_bio_j47)[ep_details["P3_AllComer_I27clean_CP"]["CleanBio"]["cv_choice"]]
    p_j47_rf = predict_calibrated_phenotyper(fb_rf_j44, X_bio_j47)[ep_details["P4_AllComer_J96_RF"]["CleanBio"]["cv_choice"]]
    j47_transfer = {
        "n_J47_allcomer": int(is_j47.sum()),
        "AllComer_I27clean_pos": int(y_j47_cp.sum()),
        "AllComer_I27clean_Wells_PAAscAo_auc": safe_auc(y_j47_cp, wells_j47),
        "AllComer_I27clean_PAAoVol_auc": safe_auc(y_j47_cp, pa_vol_j47),
        "AllComer_I27clean_J44CleanBio_auc": safe_auc(y_j47_cp, p_j47_cp),
        "AllComer_J96_pos": int(y_j47_rf.sum()),
        "AllComer_J96_Wells_PAAscAo_auc": safe_auc(y_j47_rf, wells_j47),
        "AllComer_J96_J44CleanBio_auc": safe_auc(y_j47_rf, p_j47_rf),
    }
    print("\n[4b] All-Comer J47 Cross-Disease Check vs Simple PA/Ao Baseline:", json.dumps(j47_transfer, indent=2))

    print("\n[5] Running Non-Orthogonal 2D Audit, Negation-Aware NLP, Adjusted NT-proBNP & Firth Longitudinal Models:")
    clin_res = run_2d_and_clinical_outcome_reanalysis(ds, endpoints, ep_details)
    clin_res["firth_longitudinal_df"].to_csv(OUT_DIR / "table4_firth_longitudinal_all6_outcomes.csv", index=False, encoding="utf-8-sig")
    clin_res["prognostic_incremental_df"].to_csv(OUT_DIR / "table5_cohort848_1yr_prognostic_incremental.csv", index=False, encoding="utf-8-sig")
    clin_res["quadrant_views_df"].to_csv(OUT_DIR / "table3_2d_phenotype_all_and_0hit.csv", index=False, encoding="utf-8-sig")

    print("  Inter-Axis Spearman Correlations (P_RH vs P_AF):", json.dumps(clin_res["axis_correlations"], indent=2))
    print("  Radiologist Negation-Aware Agreement:", json.dumps(clin_res["radiologist_negation_aware_agreement"], indent=2))
    print("  Adjusted NT-proBNP (Age+Sex+eGFR+AF+HF):", json.dumps(clin_res["ntprobnp_adjusted"], indent=2))
    print("  1-Year Incremental Prognostic AUCs (cohort848):\n", clin_res["prognostic_incremental_df"].to_string(index=False))

    master_summary = {
        "consort_qc_flow": ds["consort_qc_flow"],
        "feature_counts": {
            "Macro12": len(ds["macro12_cols"]),
            "CleanBio_P0": len(ds["p0_bio_cols"]),
            "V2_TaskBook": len(ds["v2_taskbook_cols"]),
            "CleanBio": len(ds["clean_bio_cols"]),
            "CleanFull": len(ds["clean_full_cols"]),
            "PureTex_5Lobes_Myocardium": len(ds["pure_tex_cols"]),
            "CleanBio_columns": ds["clean_bio_cols"],
            "V2_TaskBook_columns": ds["v2_taskbook_cols"],
        },
        "s201_clean_early_to_late": s201_res,
        "j47_allcomer_transfer_vs_paao": j47_transfer,
        "axis_models_cv_locked": clin_res["axis_models_cv_locked"],
        "axis_holdout_metrics": clin_res["axis_holdout_metrics"],
        "axis_correlations": clin_res["axis_correlations"],
        "radiologist_negation_aware_agreement": clin_res["radiologist_negation_aware_agreement"],
        "sensitivity_checks": clin_res["sensitivity_checks"],
        "ntprobnp_adjusted": clin_res["ntprobnp_adjusted"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "forensic_reanalysis_master_summary.json", "w", encoding="utf-8") as fh:
        json.dump(master_summary, fh, ensure_ascii=False, indent=2)

    print(f"\n[ALL FORENSIC + V2 TASK-BOOK RE-ANALYSES COMPLETED IN {time.time()-t0:.1f}s] -> {OUT_DIR}")


if __name__ == "__main__":
    main()
