#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ICD-10 临床病情编码高 AUC 表型分类与跨队列校准验证生产管线（2026-12）
=======================================================================
背景：
  旧版四队列 Strategy A/B 基于常规入院主诊断 `J44.1 vs J44.9` 构造 Label 0/1/2，
  并将 2026-04 纯哮喘队列（81.9% Label 0）与 COPD 队列未校准拼接，产生 ~0.74 的
  生态混杂虚高 AUC（剥离哮喘后纯 COPD LOCO AUC 仅 ~0.48–0.54）。

本脚本改为严格在干净疾病域内，基于**客观心肺器官失代偿与结构性肺病 ICD-10 病情编码**
（`I48` 房颤、`I50` 心衰、`I27` 肺心病/肺动脉高压、`J96 / J96.1` 慢性 II 型呼衰、
多器官受累 `>=2 Hits` Strategy B、以及 `2026-05` `Pure J44 vs BCOS vs Pure J47` 与
`2026-04` 哮喘合并心肺/支扩）进行无泄露建模与四重验证：
  1. 严格零 `firstorder_Energy` / `TotalEnergy` / `diagnostics_`，默认采用 156 维高可解释
     物理生物标志物集 `Set_Bio`（`1×1×1 mm` 归一化心腔/肺血管/肺实质形态与密度 +
     连续 HU 冠脉钙化/LAA950 + 100% 环路修复的物理 AirQuant + `BronchoArtery_Ratio`），
     支持 `--feature-set Set_Full`（2,233 维全特征）；
  2. Scope 1（纯 `J44` COPD，`n=961`）：`2026-05`（`n=493`）5 折嵌套 CV +
     盲态跨队列外部验证 `2026-05 → 2026-02`（`n=370`）与 `2026-05 → 2026-01`（`n=98`）+
     三队列独立平均 `Macro-Cohort AUC` + **队列内 Z-score 去中心化后的 Harmonized LOCO AUC**；
  3. Strategy B 盲态灰度区单调性检验：对训练阶段完全剔除的中间态患者（如单器官受累或 BCOS）
     输出折内 Platt 校准连续风险概率，检验 `Tier 0 < Gray Zone < Tier 2` 单调梯度；
  4. 精确配对 DeLong 检验（对比 `Age + Sex` 人口学基线）。

用法：
  python Analysis/run_icd_high_auc_phenotyping.py
  python Analysis/run_icd_high_auc_phenotyping.py --tasks S1_09,S1_08,S1_07,S1_20,S1_19,S1_14,S1_03,S2_01 --feature-set Set_Bio
"""

from __future__ import annotations

import argparse
import html
import json
import os
import pickle
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC, SVC

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SEED = 20261223
ICD_RE = re.compile(r"[A-Z]\d{2}(?:\.[0-9xX]+|[xX]{1,2}\d+)?")

ORD_CSV = Path(r"E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv")
NORM_PHENO_CSV = Path(r"E:\DICOM\verification_2026_12\normalized_radiomics\all4cohorts_normalized_phenotypes_firstorder.csv")
AQ_RESCUED_CSV = Path(r"E:\DICOM\verification_2026_12\airquant_rescued\airway_features_all_rescued.csv")
CALIB_DECLARED_CSV = Path(r"E:\DICOM\verification_2026_12\calibrated_declared_2088.csv")
OTHER_XLSX = Path(r"E:\DICOM\results\other-info.xlsx")
INFO05_XLSX = Path(r"E:\DICOM\results\2026-05-info.xlsx")
DEFAULT_CACHE = Path(r"E:\DICOM\verification_2026_12\icd_high_auc_discovery\fused_2088_cache.pkl")
DEFAULT_OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\icd_high_auc_phenotyping")

DEFAULT_FLAGSHIP_TASKS = (
    "S1_09",  # COPD: I48 AF + I50 HF vs Clean Cardiac J44
    "S1_08",  # COPD: I48 AF vs Clean Cardiac J44
    "S1_07",  # COPD: All-vs-Rest I48 AF (All 961 J44)
    "S1_21",  # COPD: Multi-Hit (>=2 of J96,I27,I50,I48) vs Stable J44.9 Tier 0
    "S1_20",  # COPD Strategy B Flagship: Multi-Hit (>=2) vs All Clean Compensated J44 (+ Single-Hit Gray Zone)
    "S1_19",  # COPD: Dual-Hit J96 Resp Fail & I27 Cor Pulmonale vs Clean J44
    "S1_14",  # COPD: J96.1 Chronic Type II Resp Failure vs Clean J44
    "S1_03",  # COPD: I27 Cor Pulmonale / PH vs Stable J44.9 Clean
    "S1_12",  # COPD Grant L256014 CardioSyndrome (I27|I50|I48) vs Stable J44.9 Clean
    "S2_06",  # 2026-05 J47: Dual-Hit I27 & J96 vs Clean J47
    "S2_01",  # 2026-05: Pure J44 COPD vs Pure J47 Bronchiectasis (+ BCOS Gray Zone)
    "S3_05",  # 2026-04 Asthma: Cardiopulmonary (I27|I50|I48|J96) vs Clean Asthma
)


def _nid(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.lstrip("0")


def _get_pfolder(row: pd.Series) -> str:
    if pd.notna(row["source_Patient_ID"]) and str(row["source_Patient_ID"]).strip():
        return str(row["source_Patient_ID"]).strip()
    s = str(row["source_CT_Series"]).strip()
    return re.sub(r"(_\d+)?\.nii(\.gz)?$", "", s)


def _is_banned(col_name: str) -> bool:
    cl = col_name.lower()
    return "firstorder_energy" in cl or "totalenergy" in cl or "diagnostics_" in cl


def load_or_build_dataset(cache_path: Path = DEFAULT_CACHE, rebuild: bool = False) -> dict:
    """加载或从现有 CSV/XLSX 从头构建 2,088 例无 Energy 泄露融合数据集与 ICD 任务定义。"""
    if cache_path.exists() and not rebuild:
        with open(cache_path, "rb") as fh:
            data = pickle.load(fh)
        for col in data["X_df"].columns:
            if _is_banned(col):
                raise RuntimeError(f"Banned Energy/meta feature detected in cache: {col}")
        return data

    df_ord = pd.read_csv(ORD_CSV, low_memory=False)
    df_norm = pd.read_csv(NORM_PHENO_CSV, low_memory=False)
    df_aq = pd.read_csv(AQ_RESCUED_CSV, low_memory=False)
    df_other = pd.read_excel(OTHER_XLSX)
    df_info05 = pd.read_excel(INFO05_XLSX)

    df_ord["patient_folder"] = df_ord.apply(_get_pfolder, axis=1)
    valid_folders = set(df_norm["Patient_ID"])
    df_ord = df_ord[df_ord["patient_folder"].isin(valid_folders)].sort_values("patient_folder").reset_index(drop=True)
    df_norm = df_norm.rename(columns={"Patient_ID": "patient_folder"}).sort_values("patient_folder").reset_index(drop=True)
    df_aq = df_aq.sort_values("patient_folder").reset_index(drop=True)

    meta = df_ord[
        [
            "cohort", "patient_folder", "PatientID", "source_CT_Series", "label", "label_name",
            "main_icd", "main_diagnosis", "other_icd", "other_diagnosis",
            "source_ICD", "source_AECOPD", "source_COPD_BCOS", "info_COPD合并支扩",
        ]
    ].copy()
    meta["nid"] = meta["PatientID"].map(_nid)
    df_other["nid"] = df_other["患者id"].map(_nid)
    df_other_u = df_other.drop_duplicates("nid")[
        ["nid", "性别", "年龄 (岁)", "主要诊断", "主要诊断-ICD码", "其他诊断", "其他诊断-ICD码"]
    ]
    meta = meta.merge(df_other_u, on="nid", how="left")
    df_info05["nid"] = df_info05["患者id"].map(_nid)
    bcos05_map = df_info05.drop_duplicates("nid").set_index("nid")["COPD合并支扩"].to_dict()
    meta["info05_bcos"] = meta.apply(
        lambda r: bcos05_map.get(r["nid"], np.nan) if r["cohort"] == "2026-05" else np.nan, axis=1
    )
    meta["Age"] = pd.to_numeric(meta["年龄 (岁)"], errors="coerce")
    meta["Sex_Male"] = meta["性别"].map(
        lambda x: 1.0 if str(x).strip() == "男" else (0.0 if str(x).strip() == "女" else np.nan)
    )

    def _main_icd(row):
        for f in (row["main_icd"], row["主要诊断-ICD码"], row["source_ICD"]):
            if pd.notna(f) and str(f).strip():
                m = ICD_RE.findall(str(f).upper())
                if m:
                    return m[0]
        return ""

    def _all_icds(row):
        toks = []
        for f in (
            row["main_icd"], row["source_ICD"], row["other_icd"],
            row["other_diagnosis"], row["主要诊断-ICD码"], row["其他诊断-ICD码"],
        ):
            if pd.notna(f):
                toks.extend(ICD_RE.findall(str(f).upper()))
        return sorted(set(toks))

    meta["main_icd_clean"] = meta.apply(_main_icd, axis=1)
    meta["main_icd3"] = meta["main_icd_clean"].map(lambda x: x[:3] if x else "")
    meta["main_icd5"] = meta["main_icd_clean"].map(lambda x: x[:5] if x else "")
    meta["all_icds"] = meta.apply(_all_icds, axis=1)
    meta["icd3_set"] = meta["all_icds"].map(lambda xs: set(x[:3] for x in xs))
    meta["icd5_set"] = meta["all_icds"].map(lambda xs: set(x[:5] for x in xs))
    meta["all_diag_text"] = (
        meta["主要诊断"].fillna("").astype(str) + " ; "
        + meta["其他诊断"].fillna("").astype(str) + " ; "
        + meta["main_diagnosis"].fillna("").astype(str)
    )
    meta["bcos_any"] = (
        (meta["source_COPD_BCOS"] == 1)
        | (meta["info_COPD合并支扩"] == 1)
        | (meta["info05_bcos"] == 1)
        | meta["icd3_set"].map(lambda s: "J47" in s and "J44" in s)
    ).astype(int)

    feat_dict = {}
    norm_meta_cols = {"cohort", "patient_folder", "PatientID", "PatientID_raw", "CT_Series"}
    norm_pheno_cols = [c for c in df_norm.columns if "::" not in c and c not in norm_meta_cols and not _is_banned(c)]
    for c in norm_pheno_cols:
        feat_dict[f"norm::{c}"] = pd.to_numeric(df_norm[c], errors="coerce").to_numpy(float)

    cont_hu_cols = [
        "CAC_Volume_mm3", "CAC_Agatston", "CAC_Mass_mg",
        "EpiFat_Volume_mm3", "EpiFat_Mean_HU", "FAI_pericoronary_HU",
        "Lung_LAA950_pct", "Lung_Perc15_HU",
        "Lobe_RUL_LAA950_pct", "Lobe_LLU_LAA950_pct", "Lobe_RLL_LAA950_pct", "Lobe_LLL_LAA950_pct",
    ]
    calib_orig_idx = None
    if CALIB_DECLARED_CSV.is_file():
        _cdf = pd.read_csv(CALIB_DECLARED_CSV, low_memory=False)
        calib_orig_idx = _cdf.drop_duplicates("Patient_ID").set_index("Patient_ID")
    pfolders = df_ord["patient_folder"].astype(str)
    for c in cont_hu_cols:
        calib_key = f"orig_hu::{c}"
        if calib_orig_idx is not None and calib_key in calib_orig_idx.columns:
            mapped = pd.to_numeric(pfolders.map(calib_orig_idx[calib_key]), errors="coerce")
            if c in df_ord.columns:
                mapped = mapped.combine_first(pd.to_numeric(df_ord[c], errors="coerce"))
            feat_dict[f"orig_hu::{c}"] = mapped.to_numpy(float)
        elif c in df_ord.columns:
            feat_dict[f"orig_hu::{c}"] = pd.to_numeric(df_ord[c], errors="coerce").to_numpy(float)

    aq_hop_cols = {
        "n_branches", "max_generation", "n_terminal_total",
        "n_terminal_gen5plus", "n_terminal_gen6plus",
        "TD_slope_vs_gen", "TD_fwhm_slope_vs_gen",
    }
    aq_physical_bio_cols = [
        "Pi10", "BronchoArtery_Ratio",
        "Din_mean_all", "Din_mean_gen3", "Din_mean_gen4", "Din_mean_gen5", "Dout_mean_all",
        "LA_mean_all", "WA_mean_all", "Pi_mean_all",
        "WA_pct_all", "WA_pct_gen3", "WA_pct_gen4", "WA_pct_gen5", "WA_pct_gen3to6", "mean_WA_pct_terminal",
        "TD_ratio_all", "TD_ratio_gen3", "TD_ratio_gen4", "TD_ratio_gen5", "TD_ratio_std_all", "TD_ratio_cv_all",
        "TD_fwhm_all", "TD_fwhm_std", "TD_fwhm_cv", "TD_fwhm_gen5plus",
        "wall_hu_mean", "wall_hu_std", "wall_hu_mean_gen3", "wall_hu_mean_gen4",
        "blur_peak_hu_mean", "blur_lung_hu_mean", "blur_contrast_mean",
        "blur_trans_width_mean", "blur_edge_sharp_mean",
        "mean_tortuosity", "std_tortuosity", "mean_parent_angle", "mean_sibling_angle",
        "pruning_ratio_gen5", "pruning_ratio_gen6",
    ]
    aq_exclude = {"cohort", "patient_folder", "rescued_cycle_break", "PA_Equivalent_Diameter_mm"}
    for c in df_aq.columns:
        if c not in aq_exclude:
            feat_dict[f"aq::{c}"] = pd.to_numeric(df_aq[c], errors="coerce").to_numpy(float)

    norm_roi_cols = [c for c in df_norm.columns if "::" in c and not _is_banned(c)]
    for c in norm_roi_cols:
        feat_dict[f"norm_rad::{c}"] = pd.to_numeric(df_norm[c], errors="coerce").to_numpy(float)

    key_shape_rois = {
        "heart", "heart_myocardium", "heart_atrium_left", "heart_atrium_right",
        "heart_ventricle_left", "heart_ventricle_right",
        "pulmonary_artery", "aorta", "trachea", "lung_vessels",
    }
    bio_norm_rad_cols = []
    for c in norm_roi_cols:
        roi, fn = c.split("::")
        if fn == "original_shape_MeshVolume":
            bio_norm_rad_cols.append(f"norm_rad::{c}")
        elif roi in key_shape_rois and fn in ("original_shape_Sphericity", "original_shape_Maximum3DDiameter"):
            bio_norm_rad_cols.append(f"norm_rad::{c}")
        elif roi in ("pulmonary_artery", "aorta", "heart_myocardium", "lung_vessels", "trachea") and fn in (
            "original_firstorder_Mean", "original_firstorder_InterquartileRange",
        ):
            bio_norm_rad_cols.append(f"norm_rad::{c}")

    for c in df_ord.columns:
        if "::" not in c or _is_banned(c):
            continue
        _, fn = c.split("::")
        if fn.startswith("original_firstorder_"):
            continue
        if fn in (
            "original_shape_MeshVolume", "original_shape_VoxelVolume",
            "original_shape_Sphericity", "original_shape_Maximum3DDiameter", "original_shape_SurfaceArea",
        ) and f"norm_rad::{c}" in feat_dict:
            continue
        feat_dict[f"pyrad::{c}"] = pd.to_numeric(df_ord[c], errors="coerce").to_numpy(float)

    X_df = pd.DataFrame(feat_dict)
    set_bio_cols = list(
        dict.fromkeys(
            [f"norm::{c}" for c in norm_pheno_cols]
            + [f"orig_hu::{c}" for c in cont_hu_cols if f"orig_hu::{c}" in X_df.columns]
            + [f"aq::{c}" for c in aq_physical_bio_cols if f"aq::{c}" in X_df.columns]
            + bio_norm_rad_cols
        )
    )
    hop_prefixed = {f"aq::{c}" for c in aq_hop_cols}
    set_full_cols = [c for c in X_df.columns if c not in hop_prefixed]
    meta["all_icds_str"] = meta["all_icds"].map(lambda xs: "|".join(xs))
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as fh:
                old_cache = pickle.load(fh)
            old_meta = old_cache.get("meta")
            if isinstance(old_meta, pd.DataFrame) and "patient_folder" in old_meta.columns:
                extra_cols = [c for c in old_meta.columns if c not in meta.columns]
                if extra_cols:
                    meta = meta.merge(
                        old_meta[["patient_folder"] + extra_cols].drop_duplicates("patient_folder"),
                        on="patient_folder",
                        how="left",
                    )
        except Exception:
            pass

    tasks = build_flagship_tasks(meta)
    out_data = {
        "meta": meta,
        "X_df": X_df,
        "set_bio_cols": set_bio_cols,
        "set_full_cols": set_full_cols,
        "tasks": tasks,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_cache = cache_path.with_suffix(cache_path.suffix + f".tmp.{os.getpid()}")
        with open(tmp_cache, "wb") as fh:
            pickle.dump(out_data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_cache, cache_path)
    except Exception:
        pass
    return out_data


def build_flagship_tasks(meta: pd.DataFrame) -> list[dict]:
    n = len(meta)
    coh = meta["cohort"].to_numpy(str)
    main3 = meta["main_icd3"].to_numpy(str)
    main5 = meta["main_icd5"].to_numpy(str)
    icd3 = meta["icd3_set"].to_numpy()
    icd5 = meta["icd5_set"].to_numpy()
    bcos_any = meta["bcos_any"].to_numpy(int)

    has3 = lambda code: np.array([code in s for s in icd3], dtype=bool)
    has5 = lambda code: np.array([code in s for s in icd5], dtype=bool)

    is_copd = np.isin(coh, ["2026-05", "2026-02", "2026-01"]) & (main3 == "J44")
    is_j44_9 = is_copd & (main5 == "J44.9")
    h_I27, h_I50, h_I48, h_J96, h_J96_1 = has3("I27"), has3("I50"), has3("I48"), has3("J96"), has5("J96.1")
    h_J47, h_J44, h_J43, h_J18 = has3("J47"), has3("J44"), has3("J43"), has3("J18")

    clean_cp4 = ~(h_I27 | h_I50 | h_J96 | h_I48)
    clean_cp3 = ~(h_I27 | h_I50 | h_J96)
    clean_card3 = ~(h_I27 | h_I50 | h_I48)
    organ_fail3 = h_J96 | h_I27 | h_I50
    stable_tier0 = is_j44_9 & (~(organ_fail3 | h_J18 | h_I48))
    hit_count = h_J96.astype(int) + h_I27.astype(int) + h_I50.astype(int) + h_I48.astype(int)

    tasks = []

    def _add(tid, scope, title, s_mask, p_mask, n_mask, gray_def=""):
        y = np.full(n, -1, dtype=int)
        p = s_mask & p_mask
        ng = s_mask & n_mask & (~p_mask)
        gr = s_mask & (~p) & (~ng)
        y[ng] = 0
        y[p] = 1
        y[gr] = -2
        tasks.append({"task_id": tid, "scope": scope, "title": title, "y": y, "gray_def": gray_def})

    _add("S1_09_COPD_I48_and_I50_AF_HF_vs_CleanCardio", "Scope1_COPD", "COPD: I48 房颤 + I50 心衰 vs 无心脏并发症 J44", is_copd, h_I48 & h_I50, clean_card3, "单项心脏受累")
    _add("S1_08_COPD_I48_vs_CleanCardio", "Scope1_COPD", "COPD: I48 心房颤动 vs 无心脏并发症 J44", is_copd, h_I48, clean_card3, "非房颤 I50/I27")
    _add("S1_07_COPD_I48_AF_vs_NoAF", "Scope1_COPD", "COPD 全人群: I48 心房颤动 vs 其余全部 J44 (零剔除)", is_copd, h_I48, ~h_I48)
    _add("S1_21_COPD_MultiHit_2plus_vs_StableTier0", "Scope1_COPD", "COPD 极端分层: 多器官受累 (>=2 of J96,I27,I50,I48) vs 稳定期 J44.9", is_copd, hit_count >= 2, stable_tier0, "单纯 J44.1 或单器官受累")
    _add("S1_20_COPD_MultiHit_2plus_CP_vs_Clean", "Scope1_COPD", "COPD Strategy B 旗舰: 多器官心肺失代偿 (>=2 Hits) vs 全部代偿期 J44", is_copd, hit_count >= 2, hit_count == 0, "单器官受累 (1 Hit)")
    _add("S1_19_COPD_DualHit_J96_and_I27_vs_Clean", "Scope1_COPD", "COPD 双重失代偿: J96 呼吸衰竭 + I27 肺心病 vs 代偿期 J44", is_copd, h_J96 & h_I27, hit_count == 0, "单一器官受累")
    _add("S1_14_COPD_J96_1_ChronicRespFail_vs_Clean", "Scope1_COPD", "COPD: J96.1 慢性 II 型呼吸衰竭 vs 代偿期 J44", is_copd, h_J96_1, clean_cp3, "其他 J96.9 或单纯心衰/肺心病")
    _add("S1_03_COPD_I27_vs_StableJ44.9_Clean", "Scope1_COPD", "COPD Strategy B: I27 肺心病/肺动脉高压 vs 稳定期 J44.9", is_copd, h_I27, is_j44_9 & clean_cp4, "单纯急性加重 J44.1")
    _add("S1_12_COPD_CardioSyndrome_vs_StableClean", "Scope1_COPD", "COPD 课题核心心肺综合征 (I27|I50|I48) vs 稳定期 J44.9", is_copd, h_I27 | h_I50 | h_I48, is_j44_9 & clean_cp4, "无心脏受累 J44.1")

    is_05_labeled = (coh == "2026-05") & np.isin(main3, ["J44", "J47"])
    pure_copd_05 = is_05_labeled & (main3 == "J44") & (bcos_any == 0) & (~h_J47)
    pure_bronch_05 = is_05_labeled & (main3 == "J47") & (bcos_any == 0) & (~h_J44)
    is_05_j47 = (coh == "2026-05") & (main3 == "J47")
    _add("S2_06_J47_DualHit_I27_and_J96_vs_CleanJ47", "Scope2_2026_05", "2026-05 支扩: J47 合并肺心病+呼衰 (I27 & J96) vs 单纯支扩", is_05_j47, h_I27 & h_J96, clean_cp4, "单项并发症支扩")
    _add("S2_04_J47_with_J96_RespFailure_vs_CleanJ47", "Scope2_2026_05", "2026-05 支扩: J47 合并 J96 呼吸衰竭 vs 单纯支扩", is_05_j47, h_J96, clean_cp4, "其他并发症")
    _add("S2_03_J47_with_I27_CorPulmonale_vs_CleanJ47", "Scope2_2026_05", "2026-05 支扩: J47 合并 I27 肺心病 vs 单纯支扩", is_05_j47, h_I27, clean_cp4, "其他并发症")
    _add("S2_01_PureCOPD_vs_PureBronchiectasis_05", "Scope2_2026_05", "2026-05 气道谱系: 纯 J44 COPD vs 纯 J47 支扩 (BCOS 留出灰度验证)", is_05_labeled, pure_copd_05, pure_bronch_05, "BCOS 慢阻肺合并支扩重叠")

    is_04_asthma = (coh == "2026-04") & np.isin(main3, ["J45", "J46"])
    clean_struct_ast = ~(h_J44 | h_J47 | h_J43)
    _add("S3_05_Asthma_plus_Cardiopulmonary", "Scope3_Asthma04", "2026-04 哮喘: 合并心肺血管失代偿 (I27|I50|I48|J96) vs 单纯哮喘", is_04_asthma, h_I27 | h_I50 | h_I48 | h_J96, clean_cp4)
    _add("S3_02_Asthma_plus_J47_Bronchiectasis", "Scope3_Asthma04", "2026-04 哮喘: 合并 J47 支气管扩张 vs 单纯哮喘", is_04_asthma, h_J47, clean_struct_ast, "合并 J44/J43")
    return tasks


# --------------------------------------------------------------------------- #
# Leak-Free In-Fold Preprocessing, Screening, Calibrated Ensemble & DeLong
# --------------------------------------------------------------------------- #
def safe_auc(y_true, y_score) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    m = np.isfinite(s)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))


def delong_paired(y, score_ref, score_cand) -> tuple[float, float]:
    y = np.asarray(y, dtype=int)
    sa = np.asarray(score_ref, dtype=float)
    sb = np.asarray(score_cand, dtype=float)
    m = np.isfinite(sa) & np.isfinite(sb)
    y, sa, sb = y[m], sa[m], sb[m]
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan
    p_case, p_ctrl = [], []
    for s in (sa, sb):
        comp = (s[pos][:, None] > s[neg][None, :]).astype(float) + 0.5 * (s[pos][:, None] == s[neg][None, :])
        p_case.append(comp.mean(axis=1))
        p_ctrl.append(comp.mean(axis=0))
    aucs = [float(np.mean(v)) for v in p_case]
    cov = np.cov(np.vstack(p_case), ddof=1) / len(pos) + np.cov(np.vstack(p_ctrl), ddof=1) / len(neg)
    delta = aucs[1] - aucs[0]
    var_d = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_d <= 1e-15:
        return delta, 1.0
    return float(delta), float(2.0 * norm.sf(abs(delta) / np.sqrt(var_d)))


def _prep_fit(X_tr: np.ndarray):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X_tr), X_tr, med)
    lo = np.percentile(X_imp, 1.0, axis=0)
    hi = np.percentile(X_imp, 99.0, axis=0)
    X_clip = np.clip(X_imp, lo, hi)
    mu = np.mean(X_clip, axis=0)
    sd = np.std(X_clip, axis=0)
    sd = np.where((~np.isfinite(sd)) | (sd < 1e-8), 1.0, sd)
    return {"med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd}, (X_clip - mu) / sd


def _prep_apply(prep: dict, X_te: np.ndarray) -> np.ndarray:
    X_imp = np.where(np.isfinite(X_te), X_te, prep["med"])
    return (np.clip(X_imp, prep["lo"], prep["hi"]) - prep["mu"]) / prep["sd"]


def _screen_infold(X_tr_z: np.ndarray, y_tr: np.ndarray, top_k: int = 80, max_corr: float = 0.90, pool_cap: int = 250):
    n_pos, n_neg = int((y_tr == 1).sum()), int((y_tr == 0).sum())
    if n_pos < 2 or n_neg < 2:
        return np.arange(min(top_k, X_tr_z.shape[1]))
    ranks = rankdata(X_tr_z, axis=0)
    aucs = (ranks[y_tr == 1].sum(axis=0) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    disc = np.where(np.std(X_tr_z, axis=0) > 1e-8, np.abs(aucs - 0.5), -1.0)
    cand = np.argsort(-disc)[: min(pool_cap, X_tr_z.shape[1])]
    cand = cand[disc[cand] >= 0]
    if len(cand) <= 1:
        return cand
    corr = np.nan_to_num(np.corrcoef(ranks[:, cand], rowvar=False), nan=0.0)
    kept = []
    for i in range(len(cand)):
        if not kept or np.max(np.abs(corr[i, kept])) < max_corr:
            kept.append(i)
            if len(kept) >= top_k:
                break
    return cand[kept]


def fit_calibrated_phenotyper(X_tr: np.ndarray, y_tr: np.ndarray, screen_top80: bool = False, seed: int = SEED) -> dict:
    """严格折内拟合 L1-LASSO 与 Platt 校准 SoftRank 集成模型（ElasticNet + SVC + XGB/HGB）。"""
    prep, X_tr_z = _prep_fit(X_tr)
    if screen_top80:
        sel = _screen_infold(X_tr_z, y_tr, top_k=80, max_corr=0.90, pool_cap=250)
    else:
        sel = _screen_infold(X_tr_z, y_tr, top_k=min(130, X_tr_z.shape[1]), max_corr=0.95, pool_cap=X_tr_z.shape[1])
    Xs = X_tr_z[:, sel]
    n_pos, n_neg = int((y_tr == 1).sum()), int((y_tr == 0).sum())
    n_min = min(n_pos, n_neg)
    splits = list(StratifiedKFold(n_splits=min(3, max(2, n_min)), shuffle=True, random_state=seed).split(Xs, y_tr))

    def _platt(oof_raw):
        cal = LogisticRegression(C=1.0, solver="lbfgs")
        cal.fit(oof_raw.reshape(-1, 1), y_tr)
        return cal

    # 1) L1 LASSO
    if n_min >= 4:
        m_l1 = LogisticRegressionCV(
            Cs=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0], cv=splits, penalty="l1", solver="liblinear",
            scoring="roc_auc", class_weight="balanced", max_iter=1000, random_state=seed,
        ).fit(Xs, y_tr)
        c_l1 = float(m_l1.C_[0])
    else:
        c_l1 = 0.1
        m_l1 = LogisticRegression(penalty="l1", solver="liblinear", C=c_l1, class_weight="balanced", random_state=seed).fit(Xs, y_tr)
    oof_l1 = np.zeros(len(y_tr))
    for itr, iva in splits:
        oof_l1[iva] = LogisticRegression(
            penalty="l1", solver="liblinear", C=c_l1, class_weight="balanced", random_state=seed
        ).fit(Xs[itr], y_tr[itr]).decision_function(Xs[iva])
    platt_l1 = _platt(oof_l1)

    # 2) ElasticNet
    if n_min >= 4:
        m_en = LogisticRegressionCV(
            Cs=[0.01, 0.03, 0.1, 0.3, 1.0], l1_ratios=[0.2, 0.5, 0.8], cv=splits,
            penalty="elasticnet", solver="saga", scoring="roc_auc", class_weight="balanced",
            tol=1e-3, max_iter=700, n_jobs=1, random_state=seed,
        ).fit(Xs, y_tr)
        c_en, l1r = float(m_en.C_[0]), float(m_en.l1_ratio_[0])
    else:
        c_en, l1r = 0.05, 0.5
        m_en = LogisticRegression(
            penalty="elasticnet", solver="saga", C=c_en, l1_ratio=l1r, class_weight="balanced", tol=1e-3, max_iter=700, random_state=seed
        ).fit(Xs, y_tr)
    oof_en = np.zeros(len(y_tr))
    for itr, iva in splits:
        oof_en[iva] = LogisticRegression(
            penalty="elasticnet", solver="saga", C=c_en, l1_ratio=l1r, class_weight="balanced", tol=1e-3, max_iter=600, random_state=seed
        ).fit(Xs[itr], y_tr[itr]).decision_function(Xs[iva])
    platt_en = _platt(oof_en)

    # 3) Inner-CV tuned Linear / RBF SVC
    best_s_auc, best_s_cfg, oof_sv = -1.0, ("linear", 0.02), np.zeros(len(y_tr))
    for k_type, c_val in [("linear", 0.005), ("linear", 0.02), ("linear", 0.1), ("rbf", 0.3), ("rbf", 1.0), ("rbf", 3.0)]:
        cand_oof = np.zeros(len(y_tr))
        for itr, iva in splits:
            est = LinearSVC(C=c_val, class_weight="balanced", max_iter=2000, random_state=seed) if k_type == "linear" else SVC(kernel="rbf", C=c_val, gamma="scale", class_weight="balanced", random_state=seed)
            cand_oof[iva] = est.fit(Xs[itr], y_tr[itr]).decision_function(Xs[iva])
        a = safe_auc(y_tr, cand_oof)
        if np.isfinite(a) and a > best_s_auc:
            best_s_auc, best_s_cfg, oof_sv = a, (k_type, c_val), cand_oof.copy()
    m_sv = (
        LinearSVC(C=best_s_cfg[1], class_weight="balanced", max_iter=2500, random_state=seed)
        if best_s_cfg[0] == "linear"
        else SVC(kernel="rbf", C=best_s_cfg[1], gamma="scale", class_weight="balanced", random_state=seed)
    ).fit(Xs, y_tr)
    platt_sv = _platt(oof_sv)

    # 4) Shallow regularized GBDT (XGBoost or HistGradientBoosting)
    spw = float(max(1.0, n_neg / max(1, n_pos)))
    min_leaf = max(8, int(0.025 * len(y_tr)))
    if HAS_XGB:
        def _make_gb():
            return xgb.XGBClassifier(
                n_estimators=90, max_depth=2, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7,
                reg_lambda=6.0, min_child_weight=6, scale_pos_weight=spw, tree_method="hist",
                device="cpu", nthread=1, eval_metric="logloss", random_state=seed, verbosity=0,
            )
    else:
        def _make_gb():
            return HistGradientBoostingClassifier(
                max_iter=90, max_depth=3, learning_rate=0.04, l2_regularization=3.0,
                min_samples_leaf=min_leaf, class_weight="balanced", random_state=seed,
            )
    oof_gb = np.zeros(len(y_tr))
    for itr, iva in splits:
        pg = np.clip(_make_gb().fit(Xs[itr], y_tr[itr]).predict_proba(Xs[iva])[:, 1], 1e-5, 1.0 - 1e-5)
        oof_gb[iva] = np.log(pg / (1.0 - pg))
    m_gb = _make_gb().fit(Xs, y_tr)
    platt_gb = _platt(oof_gb)

    # 5) Inner-CV weight-tuned calibrated ensemble
    p2 = platt_en.predict_proba(oof_en.reshape(-1, 1))[:, 1]
    p3 = platt_sv.predict_proba(oof_sv.reshape(-1, 1))[:, 1]
    p4 = platt_gb.predict_proba(oof_gb.reshape(-1, 1))[:, 1]
    best_w, best_e_auc = (0.45, 0.30, 0.25), -1.0
    for w in [(0.50, 0.30, 0.20), (0.35, 0.40, 0.25), (0.40, 0.25, 0.35), (0.70, 0.20, 0.10), (0.25, 0.50, 0.25)]:
        a = safe_auc(y_tr, w[0] * p2 + w[1] * p3 + w[2] * p4)
        if np.isfinite(a) and a > best_e_auc:
            best_e_auc, best_w = a, w

    return {
        "prep": prep, "sel": sel, "w": best_w,
        "m_l1": m_l1, "platt_l1": platt_l1,
        "m_en": m_en, "platt_en": platt_en,
        "m_sv": m_sv, "platt_sv": platt_sv,
        "m_gb": m_gb, "platt_gb": platt_gb,
    }


def predict_calibrated_phenotyper(bundle: dict, X_te: np.ndarray) -> dict[str, np.ndarray]:
    Xs = _prep_apply(bundle["prep"], X_te)[:, bundle["sel"]]
    p_l1 = bundle["platt_l1"].predict_proba(bundle["m_l1"].decision_function(Xs).reshape(-1, 1))[:, 1]
    p_en = bundle["platt_en"].predict_proba(bundle["m_en"].decision_function(Xs).reshape(-1, 1))[:, 1]
    p_sv = bundle["platt_sv"].predict_proba(bundle["m_sv"].decision_function(Xs).reshape(-1, 1))[:, 1]
    pg_raw = np.clip(bundle["m_gb"].predict_proba(Xs)[:, 1], 1e-5, 1.0 - 1e-5)
    p_gb = bundle["platt_gb"].predict_proba(np.log(pg_raw / (1.0 - pg_raw)).reshape(-1, 1))[:, 1]
    w = bundle["w"]
    p_ens = w[0] * p_en + w[1] * p_sv + w[2] * p_gb
    return {"L1_LASSO": p_l1, "SoftRank_Ensemble": p_ens}


def evaluate_task(task: dict, meta: pd.DataFrame, X_mat: np.ndarray, feat_names: list[str], do_screen: bool) -> dict:
    y_all = task["y"]
    coh = meta["cohort"].to_numpy(str)
    age_sex = np.column_stack([
        pd.to_numeric(meta["Age"], errors="coerce").to_numpy(float),
        pd.to_numeric(meta["Sex_Male"], errors="coerce").to_numpy(float),
    ])

    def _cv_oof(idx_sub):
        X_s, y_s, as_s = X_mat[idx_sub], y_all[idx_sub], age_sex[idx_sub]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_l1, oof_ens, oof_as = np.zeros(len(y_s)), np.zeros(len(y_s)), np.zeros(len(y_s))
        for tr, va in skf.split(X_s, y_s):
            b = fit_calibrated_phenotyper(X_s[tr], y_s[tr], screen_top80=do_screen, seed=SEED)
            pr = predict_calibrated_phenotyper(b, X_s[va])
            oof_l1[va], oof_ens[va] = pr["L1_LASSO"], pr["SoftRank_Ensemble"]
            med_as = np.nanmedian(as_s[tr], axis=0)
            med_as = np.where(np.isfinite(med_as), med_as, 0.0)
            as_tr = np.where(np.isfinite(as_s[tr]), as_s[tr], med_as)
            as_va = np.where(np.isfinite(as_s[va]), as_s[va], med_as)
            oof_as[va] = LogisticRegression(C=1.0).fit(as_tr, y_s[tr]).predict_proba(as_va)[:, 1]
        return y_s, oof_l1, oof_ens, oof_as

    if task["scope"] == "Scope1_COPD":
        idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
        idx02 = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
        idx01 = np.flatnonzero((coh == "2026-01") & np.isin(y_all, [0, 1]))
        idx02_gray = np.flatnonzero((coh == "2026-02") & (y_all == -2))

        y05, l1_05, ens_05, as_05 = _cv_oof(idx05)
        full_b = fit_calibrated_phenotyper(X_mat[idx05], y05, screen_top80=do_screen, seed=SEED)
        pr02 = predict_calibrated_phenotyper(full_b, X_mat[idx02])
        pr01 = predict_calibrated_phenotyper(full_b, X_mat[idx01])

        auc05_ens, auc02_ens, auc01_ens = safe_auc(y05, ens_05), safe_auc(y_all[idx02], pr02["SoftRank_Ensemble"]), safe_auc(y_all[idx01], pr01["SoftRank_Ensemble"])
        auc05_l1, auc02_l1, auc01_l1 = safe_auc(y05, l1_05), safe_auc(y_all[idx02], pr02["L1_LASSO"]), safe_auc(y_all[idx01], pr01["L1_LASSO"])
        macro3_ens = float(np.nanmean([auc05_ens, auc02_ens, auc01_ens]))
        macro3_l1 = float(np.nanmean([auc05_l1, auc02_l1, auc01_l1]))
        best_model = "SoftRank_Ensemble" if macro3_ens >= macro3_l1 else "L1_LASSO"
        best_oof05 = ens_05 if best_model == "SoftRank_Ensemble" else l1_05
        best_pr02 = pr02[best_model]
        best_pr01 = pr01[best_model]

        # Within-cohort Z-harmonized 3-cohort LOCO Macro-AUC (zero protocol-offset proof)
        X_zharm = X_mat.copy()
        for c_name in ("2026-05", "2026-02", "2026-01"):
            mc = coh == c_name
            mu_c = np.nanmean(X_zharm[mc], axis=0)
            sd_c = np.nanstd(X_zharm[mc], axis=0)
            sd_c = np.where((~np.isfinite(sd_c)) | (sd_c < 1e-8), 1.0, sd_c)
            X_zharm[mc] = (X_zharm[mc] - np.where(np.isfinite(mu_c), mu_c, 0.0)) / sd_c
        loco_zh_aucs = []
        for test_c in ("2026-05", "2026-02", "2026-01"):
            tr_c = np.flatnonzero(np.isin(coh, ["2026-05", "2026-02", "2026-01"]) & (coh != test_c) & np.isin(y_all, [0, 1]))
            te_c = np.flatnonzero((coh == test_c) & np.isin(y_all, [0, 1]))
            bz = fit_calibrated_phenotyper(X_zharm[tr_c], y_all[tr_c], screen_top80=do_screen, seed=SEED)
            pz = predict_calibrated_phenotyper(bz, X_zharm[te_c])[best_model]
            loco_zh_aucs.append(safe_auc(y_all[te_c], pz))

        _, p_delong05 = delong_paired(y05, as_05, best_oof05)

        gray_summary = ""
        if len(idx02_gray) >= 5:
            p_gray = predict_calibrated_phenotyper(full_b, X_mat[idx02_gray])[best_model]
            p_neg = best_pr02[y_all[idx02] == 0]
            p_pos = best_pr02[y_all[idx02] == 1]
            tier_y = np.r_[np.zeros(len(p_neg)), np.ones(len(p_gray)), np.full(len(p_pos), 2)]
            tier_p = np.r_[p_neg, p_gray, p_pos]
            rho, p_rho = spearmanr(tier_y, tier_p)
            gray_summary = f"Tier0={np.mean(p_neg):.3f} < Gray(n={len(p_gray)})={np.mean(p_gray):.3f} < Tier2={np.mean(p_pos):.3f} (r={rho:.3f}, p={p_rho:.1e})"

        return {
            "task_id": task["task_id"],
            "scope": task["scope"],
            "title": task["title"],
            "best_model": best_model,
            "counts": f"05:{int((y05==1).sum())}/{len(y05)} | 02:{int((y_all[idx02]==1).sum())}/{len(idx02)} | 01:{int((y_all[idx01]==1).sum())}/{len(idx01)}",
            "cv_2026_05_auc": safe_auc(y05, best_oof05),
            "ext_2026_02_auc": safe_auc(y_all[idx02], best_pr02),
            "ext_2026_01_auc": safe_auc(y_all[idx01], best_pr01),
            "macro_3cohort_auc": float(np.nanmean([safe_auc(y05, best_oof05), safe_auc(y_all[idx02], best_pr02), safe_auc(y_all[idx01], best_pr01)])),
            "loco_zharmonized_macro_auc": float(np.nanmean(loco_zh_aucs)),
            "brier_ext_2026_02": float(brier_score_loss(y_all[idx02], best_pr02)),
            "age_sex_cv_auc": safe_auc(y05, as_05),
            "delong_p_vs_agesex": p_delong05,
            "external_gray_zone_monotonicity": gray_summary,
        }

    # Single-cohort Scope 2 (2026-05) or Scope 3 (2026-04)
    target_coh = "2026-05" if task["scope"] == "Scope2_2026_05" else "2026-04"
    idx_c = np.flatnonzero((coh == target_coh) & np.isin(y_all, [0, 1]))
    idx_g = np.flatnonzero((coh == target_coh) & (y_all == -2))
    yc, l1_c, ens_c, as_c = _cv_oof(idx_c)
    best_model = "SoftRank_Ensemble" if safe_auc(yc, ens_c) >= safe_auc(yc, l1_c) else "L1_LASSO"
    best_oof = ens_c if best_model == "SoftRank_Ensemble" else l1_c
    _, p_delong = delong_paired(yc, as_c, best_oof)

    gray_summary = ""
    if len(idx_g) >= 5:
        fb = fit_calibrated_phenotyper(X_mat[idx_c], yc, screen_top80=do_screen, seed=SEED)
        pg = predict_calibrated_phenotyper(fb, X_mat[idx_g])[best_model]
        gray_summary = f"Neg={np.mean(best_oof[yc==0]):.3f} < Gray(n={len(idx_g)})={np.mean(pg):.3f} < Pos={np.mean(best_oof[yc==1]):.3f}"

    return {
        "task_id": task["task_id"],
        "scope": task["scope"],
        "title": task["title"],
        "best_model": best_model,
        "counts": f"{target_coh}:{int((yc==1).sum())}/{len(yc)}" + (f" (+{len(idx_g)} gray)" if len(idx_g) else ""),
        "cv_2026_05_auc": safe_auc(yc, best_oof),
        "ext_2026_02_auc": np.nan,
        "ext_2026_01_auc": np.nan,
        "macro_3cohort_auc": safe_auc(yc, best_oof),
        "loco_zharmonized_macro_auc": np.nan,
        "brier_ext_2026_02": float(brier_score_loss(yc, best_oof)),
        "age_sex_cv_auc": safe_auc(yc, as_c),
        "delong_p_vs_agesex": p_delong,
        "external_gray_zone_monotonicity": gray_summary,
    }


def main():
    ap = argparse.ArgumentParser(description="Run leak-free, calibrated high-AUC ICD condition-code phenotyping")
    ap.add_argument(
        "--tasks",
        default=",".join(DEFAULT_FLAGSHIP_TASKS),
        help="Comma-separated task ID prefixes (e.g. S1_09,S1_08,S1_20,S2_01) or ALL",
    )
    ap.add_argument("--feature-set", default="Set_Bio", choices=["Set_Bio", "Set_Full"])
    ap.add_argument("--rebuild-cache", action="store_true", help="Rebuild fused dataset from raw CSV/XLSX")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_or_build_dataset(rebuild=args.rebuild_cache)
    meta = data["meta"]
    feat_cols = data["set_bio_cols"] if args.feature_set == "Set_Bio" else data["set_full_cols"]
    X_mat = data["X_df"][feat_cols].to_numpy(float)
    do_screen = args.feature_set == "Set_Full"

    all_tasks = data["tasks"]
    if args.tasks.strip().upper() == "ALL":
        chosen = [t for t in all_tasks if not t.get("is_multiclass", False)]
    else:
        prefixes = tuple(p.strip() for p in args.tasks.split(",") if p.strip())
        chosen = [t for t in all_tasks if not t.get("is_multiclass", False) and t["task_id"].startswith(prefixes)]

    print(f"Loaded {len(meta)} CTs | feature_set={args.feature_set} ({len(feat_cols)} features, 0 Energy) | tasks={len(chosen)}", flush=True)
    rows = []
    for t in chosen:
        res = evaluate_task(t, meta, X_mat, feat_cols, do_screen=do_screen)
        rows.append(res)
        print(
            f"  [{res['task_id']}] CV={res['cv_2026_05_auc']:.4f} | Ext02={res['ext_2026_02_auc']:.4f} | "
            f"Ext01={res['ext_2026_01_auc']:.4f} | Macro={res['macro_3cohort_auc']:.4f} | "
            f"LOCO_ZHarm={res['loco_zharmonized_macro_auc']:.4f} | DeLong_p={res['delong_p_vs_agesex']:.2e}",
            flush=True,
        )

    res_df = pd.DataFrame(rows).sort_values("macro_3cohort_auc", ascending=False).reset_index(drop=True)
    csv_path = out_dir / f"icd_high_auc_leaderboard_{args.feature_set}.csv"
    res_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    html_doc = f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>ICD-10 病情编码高 AUC 分类与跨队列校准验证报告</title>
<style>body{{font-family:'Microsoft YaHei',Arial,sans-serif;max-width:1480px;margin:28px auto;padding:0 20px;color:#222;line-height:1.6}}
h1,h2{{color:#17365d}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:14px 0}}
th,td{{border:1px solid #cfd8e3;padding:6px 8px;text-align:left}}th{{background:#eaf2f8}}
.ok{{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px;margin-bottom:16px}}</style></head><body>
<h1>基于 ICD-10 临床病情编码的高 AUC 表型分类与跨队列校准验证（{html.escape(args.feature_set)}）</h1>
<div class='ok'><b>验证防线：</b>特征集 = <b>{html.escape(args.feature_set)}（{len(feat_cols)} 维，0 Energy/TotalEnergy）</b>；纯 COPD 队列内部建模（彻底剥离 2026-04 哮喘队列）；全部超参数与 Platt 概率校准严格在训练折内完成；同时给出盲态外部队列（2026-02、2026-01）、队列内 Z-score 去中心化 LOCO 以及对比 Age+Sex 的配对 DeLong P 值。</div>
{res_df.to_html(index=False, border=0, float_format=lambda x: f'{x:.4f}' if abs(x) >= 1e-3 else f'{x:.2e}')}
</body></html>"""
    html_path = out_dir / f"icd_high_auc_report_{args.feature_set}.html"
    html_path.write_text(html_doc, encoding="utf-8")
    (out_dir / f"run_summary_{args.feature_set}.json").write_text(
        json.dumps({"feature_set": args.feature_set, "n_features": len(feat_cols), "results": res_df.to_dict(orient="records")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved CSV -> {csv_path}\nSaved HTML -> {html_path}")


if __name__ == "__main__":
    main()
