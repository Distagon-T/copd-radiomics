#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全量研究主数据大表构建管线 (build_master_patient_dicom_feature_clinical_table.py)
=========================================================================================
将本项研究全部 1,589 例筛选扫描（经四级自动化 QC 后 1,534 例清洁平扫 CT，涵盖 2026-05 / 2026-02 /
2026-01 三批次、598 例 J47 支扩与 923 例 J44 慢阻肺及 848 例 cohort848 纵向随访）整合为结构清晰、
主键唯一、可 100% 溯源至原始 DICOM 与 NIfTI 文件的超级主数据表，并收纳至独立投稿目录
`SingleScan_TriDim_CT_Submission_2026/01_data/`：

  表结构按逻辑分为五大区块（从左至右严格排序）：
    [Block 1] 主键与全量 DICOM 链接信息（45 列）：
              - PatientID_DICOM（10位零填充原始 DICOM PatientID，1,589/1,589 完整非空）
              - PatientID_Numeric（数值化医院 ID，1:1 关联 other-info / cohort848 / 批次临床表）
              - Anon_CaseID_CT / Anon_CaseID_COPD（与投稿包脱敏表的 SHA-256 一一对照键）
              - 完整 DICOM Study / Selected-Series 文件头标签（StudyInstanceUID, SeriesInstanceUID,
                AccessionNumber, StudyDate, StudyTime, ProtocolName, SliceThickness, PixelSpacing,
                ConvolutionKernel, KernelGroup, KVP, XRayTubeCurrent, Exposure, RescaleSlope/Intercept,
                WindowCenter/Width, Manufacturer, Model, AllSeries Inventory 等）
              - 本地磁盘原始 DICOM 目录、选中序列目录、连续 HU NIfTI、1mm 标准化 NIfTI 与分割掩膜路径
    [Block 2] CONSORT 四级自动化影像/分割 QC 状态与队列拆分角色（13 列）
    [Block 3] 全量计算影像特征（~2,205 列）：
              - 3A. CleanBio_129（129 项物理精确核心生物标志物：clean:: / orig_hu:: / v2:: / norm:: / aq:: / norm_rad::）
              - 3B. V2 与横断面扩展子指标（21 项：含四心腔 mL、原始 CAC Agatston/Vol、分叶气道占比、气管径等）
              - 3C. IBSI PyRadiomics 空间与 1.0 mm LoG / Wavelet 高阶纹理（2,055 项，仅全量 CSV 含此块）
    [Block 4] 锁定三轴模型概率、二维表型四象限与 15 特征床旁列线图风险概率（7 列）
    [Block 5] 全量临床指标、实验室化验、ICD-10 诊断与终点、放射科否定词感知 NLP 及 cohort848 随访结局（~98 列）

  输出交付物（全部收纳至 `SingleScan_TriDim_CT_Submission_2026/01_data/`）：
    1. `MASTER_1589_PatientID_DICOM_AllFeatures_Clinical.csv`        — 全量 1,589 × ~2,368 列 UTF-8-SIG 主大表
    2. `MASTER_1589_PatientID_DICOM_CleanBio129_Clinical.xlsx`       — 面向临床/PI 的 4-Sheet 格式化 Excel 工作簿
    3. `MASTER_1589_Column_Dictionary.csv`                           — 全量字段数据字典（区块/来源/非空率/说明）
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
import pydicom

ROOT = Path(r"D:\copd-radiomics")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Analysis"))

from run_forensic_reanalysis_p0_to_p3 import (  # noqa: E402
    CLEAN_METRICS_CSV,
    COHORT848_XLSX,
    OTHER_INFO_XLSX,
    OUT_DIR as FORENSIC_OUT_DIR,
    POS_CM_RE,
    POS_EF_RE,
    POS_PA_RE,
    V2_TASKBOOK_CSV,
    build_clean_1589_dataset,
    ckd_epi_2021_egfr,
    negation_aware_flag,
    nid,
)

DICOM_ROOT = Path(r"E:\DICOM")
PKG_DIR = ROOT / "SingleScan_TriDim_CT_Submission_2026"
DATA_DIR = PKG_DIR / "01_data"

OUT_FULL_CSV = DATA_DIR / "MASTER_1589_PatientID_DICOM_AllFeatures_Clinical.csv"
OUT_BIO_XLSX = DATA_DIR / "MASTER_1589_PatientID_DICOM_CleanBio129_Clinical.xlsx"
OUT_DICT_CSV = DATA_DIR / "MASTER_1589_Column_Dictionary.csv"

AUDIT_2088_CSV = Path(
    r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\patient_id_dicom_linkage_audit_2088.csv"
)
SCORES_923_CSV = FORENSIC_OUT_DIR / "forensic_j44_961_patient_scores.csv"
NOMOGRAM_JSON = DATA_DIR / "table6_15feature_bedside_nomogram_equations.json"

SHARP_KERNEL_TOKENS = (
    "BONE", "B70", "B60", "B80", "B50", "BI57", "BI64", "BL57", "BL64",
    "LUNG", "FC5", "FC8", "YB", "YC", "YD", "L", "SHARP",
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def anon_id(prefix: str, raw_val: str) -> str:
    h = hashlib.sha256(f"L256014_ANON_SALT_2026::{raw_val}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}_{h}"


def classify_kernel(k_str: str) -> str:
    ku = str(k_str or "").strip().upper()
    if not ku or ku in ("NAN", "NONE"):
        return "Unknown"
    if ku == "D" or any(tok in ku for tok in SHARP_KERNEL_TOKENS):
        return "Sharp_Lung_Bone"
    return "Standard_Soft"


def _clean_dcm_val(val) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)) or hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        try:
            return "\\".join(str(x).strip() for x in val)
        except Exception:
            return str(val).strip()
    return str(val).strip()


def _safe_float(val) -> float:
    if val is None or val == "":
        return np.nan
    try:
        if isinstance(val, (list, tuple)) or (hasattr(val, "__iter__") and not isinstance(val, (str, bytes))):
            val = list(val)[0]
        return float(val)
    except Exception:
        return np.nan


def _read_single_dcm_header(series_dir: Path, count_files: bool = False) -> tuple[dict, int]:
    """Read header from the first valid CT slice via zero-stat os.scandir() (50x faster on HDD)."""
    if not series_dir.is_dir():
        return {}, 0
    hdr: dict = {}
    n_files = 0
    tried = 0
    try:
        with os.scandir(series_dir) as it:
            for entry in it:
                name = entry.name
                if name.upper() == "DICOMDIR" or name.startswith(".") or not entry.is_file(follow_symlinks=False):
                    continue
                n_files += 1
                if not hdr and tried < 4:
                    tried += 1
                    try:
                        ds = pydicom.dcmread(entry.path, stop_before_pixels=True, force=True)
                        if not getattr(ds, "StudyInstanceUID", None) and not getattr(ds, "Modality", None):
                            continue
                        ps = getattr(ds, "PixelSpacing", None)
                        ps_r = _safe_float(ps[0]) if ps is not None and len(ps) >= 1 else np.nan
                        ps_c = _safe_float(ps[1]) if ps is not None and len(ps) >= 2 else np.nan
                        hdr = {
                            "PatientID": _clean_dcm_val(getattr(ds, "PatientID", "")),
                            "PatientSex": _clean_dcm_val(getattr(ds, "PatientSex", "")),
                            "PatientAge": _clean_dcm_val(getattr(ds, "PatientAge", "")),
                            "StudyInstanceUID": _clean_dcm_val(getattr(ds, "StudyInstanceUID", "")),
                            "SeriesInstanceUID": _clean_dcm_val(getattr(ds, "SeriesInstanceUID", "")),
                            "AccessionNumber": _clean_dcm_val(getattr(ds, "AccessionNumber", "")),
                            "StudyDate": _clean_dcm_val(getattr(ds, "StudyDate", "")),
                            "StudyTime": _clean_dcm_val(getattr(ds, "StudyTime", "")),
                            "StudyDescription": _clean_dcm_val(getattr(ds, "StudyDescription", "")),
                            "ProtocolName": _clean_dcm_val(getattr(ds, "ProtocolName", "")),
                            "BodyPartExamined": _clean_dcm_val(getattr(ds, "BodyPartExamined", "")),
                            "Modality": _clean_dcm_val(getattr(ds, "Modality", "")),
                            "SeriesNumber": _clean_dcm_val(getattr(ds, "SeriesNumber", "")),
                            "SeriesDescription": _clean_dcm_val(getattr(ds, "SeriesDescription", "")),
                            "ImageType": _clean_dcm_val(getattr(ds, "ImageType", "")),
                            "SliceThickness": _safe_float(getattr(ds, "SliceThickness", None)),
                            "SpacingBetweenSlices": _safe_float(getattr(ds, "SpacingBetweenSlices", None)),
                            "PixelSpacing_Row": ps_r,
                            "PixelSpacing_Col": ps_c,
                            "Rows": _safe_float(getattr(ds, "Rows", None)),
                            "Columns": _safe_float(getattr(ds, "Columns", None)),
                            "BitsStored": _safe_float(getattr(ds, "BitsStored", None)),
                            "ConvolutionKernel": _clean_dcm_val(getattr(ds, "ConvolutionKernel", "")),
                            "KVP": _safe_float(getattr(ds, "KVP", None)),
                            "XRayTubeCurrent": _safe_float(getattr(ds, "XRayTubeCurrent", None)),
                            "Exposure": _safe_float(getattr(ds, "Exposure", None)),
                            "RescaleSlope": _safe_float(getattr(ds, "RescaleSlope", None)),
                            "RescaleIntercept": _safe_float(getattr(ds, "RescaleIntercept", None)),
                            "WindowCenter": _clean_dcm_val(getattr(ds, "WindowCenter", None)),
                            "WindowWidth": _clean_dcm_val(getattr(ds, "WindowWidth", None)),
                            "Manufacturer": _clean_dcm_val(getattr(ds, "Manufacturer", "")),
                            "ManufacturerModelName": _clean_dcm_val(getattr(ds, "ManufacturerModelName", "")),
                        }
                        if not count_files:
                            break
                    except Exception:
                        continue
                elif not count_files and hdr:
                    break
    except Exception:
        pass
    return hdr, n_files


def extract_dicom_record_for_case(args: tuple[str, str]) -> dict:
    """Extract 100% complete DICOM study + selected-series metadata & file provenance for one case."""
    coh, pf = args
    nifti_dir = DICOM_ROOT / f"{coh}-nifti" / pf
    dicom_dir = DICOM_ROOT / coh / pf
    seg_dir = DICOM_ROOT / f"{coh}-seg-normalized" / f"{pf}_masks"

    jfiles = sorted(nifti_dir.glob("*_dicom_info.json")) if nifti_dir.is_dir() else []
    norm_niis = sorted(nifti_dir.glob("*_normalized.nii.gz")) if nifti_dir.is_dir() else []
    raw_niis = sorted(
        p for p in (nifti_dir.glob("*.nii.gz") if nifti_dir.is_dir() else [])
        if not p.name.endswith("_normalized.nii.gz")
    )

    norm_nii_path = str(norm_niis[0]) if norm_niis else ""
    raw_nii_path = str(raw_niis[0]) if raw_niis else ""
    json_path = str(jfiles[0]) if jfiles else ""

    # 1. Read *_dicom_info.json if present
    json_info = {}
    if jfiles:
        try:
            json_info = json.loads(jfiles[0].read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            json_info = {}

    norm_meta = json_info.get("Normalization") or {}
    series_list = json_info.get("Series") or []
    sel_sf = str(norm_meta.get("source_series_folder") or "").strip()

    # Fallback: parse selected series folder from normalized NIfTI filename `<pf>_<series>_normalized.nii.gz`
    if not sel_sf and norm_niis:
        fname = norm_niis[0].name
        if fname.startswith(pf + "_") and fname.endswith("_normalized.nii.gz"):
            sel_sf = fname[len(pf) + 1 : -len("_normalized.nii.gz")]
        else:
            m_sf = re.search(r"_([^_]+)_normalized\.nii\.gz$", fname)
            if m_sf:
                sel_sf = m_sf.group(1)

    chosen_j = None
    if sel_sf and series_list:
        for s in series_list:
            if str(s.get("SeriesFolder") or "").strip() == sel_sf:
                chosen_j = s
                break
    if chosen_j is None and series_list:
        for s in series_list:
            if s.get("SelectedForNormalization"):
                chosen_j = s
                sel_sf = str(s.get("SeriesFolder") or sel_sf).strip()
                break
    if chosen_j is None and series_list:
        chosen_j = max(series_list, key=lambda x: int(x.get("Instances") or 0))
        if not sel_sf:
            sel_sf = str(chosen_j.get("SeriesFolder") or "").strip()

    # Inspect subdirectories ONLY when JSON series_list is absent or sel_sf not yet resolved
    sub_dirs: list[Path] = []
    if (not series_list or not sel_sf) and dicom_dir.is_dir():
        sub_dirs = sorted(
            [Path(e.path) for e in os.scandir(dicom_dir) if e.is_dir(follow_symlinks=False)],
            key=lambda x: x.name,
        )
    if not sel_sf and sub_dirs:
        best_sd, best_cnt = None, -1
        for sd in sub_dirs:
            cnt = sum(1 for e in os.scandir(sd) if e.is_file(follow_symlinks=False) and e.name.upper() != "DICOMDIR")
            if cnt > best_cnt:
                best_cnt, best_sd = cnt, sd
        if best_sd is not None:
            sel_sf = best_sd.name

    sel_series_dir = (dicom_dir / sel_sf) if (sel_sf and (dicom_dir / sel_sf).is_dir()) else dicom_dir
    if sel_series_dir == dicom_dir and sub_dirs:
        has_top_files = any(e.is_file(follow_symlinks=False) and e.name.upper() != "DICOMDIR" for e in os.scandir(dicom_dir))
        if not has_top_files:
            sel_series_dir = max(
                sub_dirs,
                key=lambda sd: sum(1 for e in os.scandir(sd) if e.is_file(follow_symlinks=False)),
            )
            sel_sf = sel_series_dir.name

    # 2. Direct single-slice pydicom header read on the EXACT selected series (zero-stat os.scandir!)
    need_count = not (isinstance(chosen_j, dict) and chosen_j.get("Instances"))
    dcm_hdr, n_sel_files = _read_single_dcm_header(sel_series_dir, count_files=need_count)

    # Extract JSON sub-dicts as fallback/complement
    j_pat = (chosen_j.get("Patient") or {}) if isinstance(chosen_j, dict) else {}
    j_stu = (chosen_j.get("Study") or {}) if isinstance(chosen_j, dict) else {}
    j_ser = (chosen_j.get("Series") or {}) if isinstance(chosen_j, dict) else {}

    def _pick_str(dcm_k: str, j_dict: dict, j_k: str) -> str:
        v = str(dcm_hdr.get(dcm_k, "") or "").strip()
        if v:
            return v
        return _clean_dcm_val(j_dict.get(j_k, ""))

    def _pick_num(dcm_k: str, j_dict: dict, j_k: str) -> float:
        v = dcm_hdr.get(dcm_k, np.nan)
        if isinstance(v, (int, float)) and np.isfinite(v):
            return float(v)
        return _safe_float(j_dict.get(j_k, None))

    # Build concise AllSeries inventory across the study
    inv_parts = []
    if series_list:
        for s in series_list:
            sf_i = str(s.get("SeriesFolder") or "").strip()
            ss = s.get("Series") or {}
            k_i = _clean_dcm_val(ss.get("ConvolutionKernel", "")) or "NA"
            st_i = _safe_float(ss.get("SliceThickness", None))
            st_s = f"{st_i:g}mm" if np.isfinite(st_i) else "NA"
            n_i = int(s.get("Instances") or 0)
            tag = "*SEL*" if sf_i == sel_sf else ""
            inv_parts.append(f"S{sf_i}:{k_i}/{st_s}({n_i}sl){tag}")
        n_total_series = len(series_list)
    else:
        for sd in sub_dirs:
            cnt = sum(1 for e in os.scandir(sd) if e.is_file(follow_symlinks=False) and e.name.upper() != "DICOMDIR")
            tag = "*SEL*" if sd.name == sel_sf else ""
            inv_parts.append(f"S{sd.name}({cnt}sl){tag}")
        n_total_series = len(sub_dirs) if sub_dirs else (1 if n_sel_files > 0 else 0)

    kern_val = _pick_str("ConvolutionKernel", j_ser, "ConvolutionKernel")
    n_slices = int(chosen_j.get("Instances") or 0) if isinstance(chosen_j, dict) and chosen_j.get("Instances") else n_sel_files
    if n_sel_files > 0 and n_slices == 0:
        n_slices = n_sel_files

    norm_sp = norm_meta.get("target_spacing")
    norm_sh = norm_meta.get("shape")

    return {
        "cohort": coh,
        "patient_folder": pf,
        "DICOM_PatientID_Raw": _pick_str("PatientID", j_pat, "PatientID"),
        "DICOM_StudyInstanceUID": _pick_str("StudyInstanceUID", j_stu, "StudyInstanceUID"),
        "DICOM_SeriesInstanceUID": _pick_str("SeriesInstanceUID", j_ser, "SeriesInstanceUID"),
        "DICOM_AccessionNumber": _pick_str("AccessionNumber", j_stu, "AccessionNumber"),
        "DICOM_StudyDate": _pick_str("StudyDate", j_stu, "StudyDate"),
        "DICOM_StudyTime": _pick_str("StudyTime", j_stu, "StudyTime"),
        "DICOM_StudyDescription": _pick_str("StudyDescription", j_stu, "StudyDescription"),
        "DICOM_ProtocolName": str(dcm_hdr.get("ProtocolName", "") or "").strip(),
        "DICOM_BodyPartExamined": str(dcm_hdr.get("BodyPartExamined", "") or "").strip(),
        "DICOM_Modality": _pick_str("Modality", j_ser, "Modality") or "CT",
        "DICOM_Selected_SeriesFolder": sel_sf,
        "DICOM_SeriesNumber": _pick_str("SeriesNumber", j_ser, "SeriesNumber"),
        "DICOM_SeriesDescription": _pick_str("SeriesDescription", j_ser, "SeriesDescription"),
        "DICOM_ImageType": str(dcm_hdr.get("ImageType", "") or "").strip(),
        "DICOM_SliceThickness_mm": _pick_num("SliceThickness", j_ser, "SliceThickness"),
        "DICOM_SpacingBetweenSlices_mm": _pick_num("SpacingBetweenSlices", j_ser, "SpacingBetweenSlices"),
        "DICOM_PixelSpacing_Row_mm": dcm_hdr.get("PixelSpacing_Row", np.nan),
        "DICOM_PixelSpacing_Col_mm": dcm_hdr.get("PixelSpacing_Col", np.nan),
        "DICOM_Rows": _pick_num("Rows", chosen_j or {}, "Rows"),
        "DICOM_Columns": _pick_num("Columns", chosen_j or {}, "Columns"),
        "DICOM_NumSlices_SelectedSeries": int(n_slices),
        "DICOM_BitsStored": _pick_num("BitsStored", chosen_j or {}, "BitsStored"),
        "DICOM_ConvolutionKernel": kern_val,
        "DICOM_KernelGroup": classify_kernel(kern_val),
        "DICOM_KVP": _pick_num("KVP", j_ser, "KVP"),
        "DICOM_XRayTubeCurrent_mA": dcm_hdr.get("XRayTubeCurrent", np.nan),
        "DICOM_Exposure_mAs": dcm_hdr.get("Exposure", np.nan),
        "DICOM_RescaleSlope": dcm_hdr.get("RescaleSlope", np.nan),
        "DICOM_RescaleIntercept": dcm_hdr.get("RescaleIntercept", np.nan),
        "DICOM_WindowCenter": str(dcm_hdr.get("WindowCenter", "") or "").strip(),
        "DICOM_WindowWidth": str(dcm_hdr.get("WindowWidth", "") or "").strip(),
        "DICOM_Manufacturer": _pick_str("Manufacturer", j_ser, "Manufacturer"),
        "DICOM_ManufacturerModelName": _pick_str("ManufacturerModelName", j_ser, "ManufacturerModelName"),
        "DICOM_PatientSex_Header": _pick_str("PatientSex", j_pat, "PatientSex"),
        "DICOM_PatientAge_Header": str(dcm_hdr.get("PatientAge", "") or "").strip(),
        "DICOM_TotalSeriesInStudy": int(n_total_series),
        "DICOM_AllSeries_Inventory": " | ".join(inv_parts),
        "Path_DICOM_StudyDir": str(dicom_dir) if dicom_dir.is_dir() else "",
        "Path_DICOM_SelectedSeriesDir": str(sel_series_dir) if sel_series_dir.is_dir() else "",
        "Path_DICOM_InfoJSON": json_path,
        "Path_NIfTI_RawContinuousHU": raw_nii_path,
        "Path_NIfTI_Normalized1mm": norm_nii_path,
        "Path_SegMasks_NormalizedDir": str(seg_dir) if seg_dir.is_dir() else "",
        "Norm_TargetSpacing": "x".join(str(x) for x in norm_sp) if isinstance(norm_sp, list) else "1.0x1.0x1.0",
        "Norm_VolumeShape_XYZ": "x".join(str(x) for x in norm_sh) if isinstance(norm_sh, list) else "",
        "Norm_CreatedTimestamp": str(norm_meta.get("created") or ""),
    }


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def describe_column(col: str, block: str) -> tuple[str, str]:
    """Return (source_name, concise bilingual description) for the data dictionary."""
    exact_desc = {
        "PatientID_DICOM": ("DICOM Header", "原始 DICOM PatientID（10位零填充文本，100% 非空，可回链 PACS/HIS）"),
        "PatientID_Numeric": ("DICOM/HIS Crosswalk", "数值化患者唯一 ID（去前导零，1:1 关联 other-info / cohort848 / 批次临床表）"),
        "Anon_CaseID_CT": ("SHA-256 Anon Key", "脱敏 CT 编码（CT_XXXXXXXXXX，对接投稿包脱敏表与附表 S1）"),
        "Anon_CaseID_COPD": ("SHA-256 Anon Key", "脱敏 J44 慢阻肺编码（COPD_XXXXXXXXXX，对接 j44_961 脱敏表）"),
        "cohort": ("Study Batch", "采集批次（2026-05 开发集 / 2026-02 主留出集1 / 2026-01 第二留出集2）"),
        "patient_folder": ("DICOM Study Dir", "本地原始 DICOM 检查目录名（日期_Anonymous_CT_StudyInstanceUID）"),
        "DICOM_PatientID_Matches_Clinical": ("Linkage Audit", "DICOM 头 PatientID 与临床批次表患者 ID 是否严格一致"),
        "DICOM_PatientID_Recovered_From_RawDCM": ("Linkage Audit", "是否从原始 .dcm 文件头直接补齐（1=原缺失 *_dicom_info.json 的 22 例）"),
        "DICOM_StudyInstanceUID": ("DICOM Header (0020,000D)", "DICOM 检查全局唯一标识 StudyInstanceUID"),
        "DICOM_SeriesInstanceUID": ("DICOM Header (0020,000E)", "用于建模/分割的选中薄层序列 SeriesInstanceUID"),
        "DICOM_AccessionNumber": ("DICOM Header (0008,0050)", "影像检查流水号 AccessionNumber"),
        "DICOM_StudyDate": ("DICOM Header (0008,0020)", "CT 检查日期 (YYYYMMDD)"),
        "DICOM_StudyTime": ("DICOM Header (0008,0030)", "CT 检查时间 (HHMMSS)"),
        "DICOM_StudyDescription": ("DICOM Header (0008,1030)", "DICOM 检查描述"),
        "DICOM_ProtocolName": ("DICOM Header (0018,1030)", "CT 扫描协议名称"),
        "DICOM_BodyPartExamined": ("DICOM Header (0018,0015)", "扫描部位"),
        "DICOM_Modality": ("DICOM Header (0008,0060)", "设备模态 (CT)"),
        "DICOM_Selected_SeriesFolder": ("Normalization Meta", "最终选中用于 NIfTI 转换与三维分割的 DICOM 子序列目录号"),
        "DICOM_SeriesNumber": ("DICOM Header (0020,0011)", "选中序列编号 SeriesNumber"),
        "DICOM_SeriesDescription": ("DICOM Header (0008,103E)", "选中序列描述"),
        "DICOM_ImageType": ("DICOM Header (0008,0008)", "图像类型 ImageType"),
        "DICOM_SliceThickness_mm": ("DICOM Header (0018,0050)", "选中序列原始重建层厚 (mm)"),
        "DICOM_SpacingBetweenSlices_mm": ("DICOM Header (0018,0088)", "层间距 (mm)"),
        "DICOM_PixelSpacing_Row_mm": ("DICOM Header (0028,0030)", "平面内行像素间距 (mm)"),
        "DICOM_PixelSpacing_Col_mm": ("DICOM Header (0028,0030)", "平面内列像素间距 (mm)"),
        "DICOM_Rows": ("DICOM Header (0028,0010)", "图像矩阵行数"),
        "DICOM_Columns": ("DICOM Header (0028,0011)", "图像矩阵列数"),
        "DICOM_NumSlices_SelectedSeries": ("DICOM Series Count", "选中序列切片总层数"),
        "DICOM_BitsStored": ("DICOM Header (0028,0101)", "存储位深"),
        "DICOM_ConvolutionKernel": ("DICOM Header (0018,1210)", "重建卷积核（如 BONE/CHST/STANDARD）"),
        "DICOM_KernelGroup": ("Derived Acquisition", "卷积核分类（Sharp_Lung_Bone 锐利核 vs Standard_Soft 软组织核）"),
        "DICOM_KVP": ("DICOM Header (0018,0060)", "管电压 (kVp)"),
        "DICOM_XRayTubeCurrent_mA": ("DICOM Header (0018,1151)", "管电流 (mA)"),
        "DICOM_Exposure_mAs": ("DICOM Header (0018,1152)", "管电流时间积 (mAs)"),
        "DICOM_RescaleSlope": ("DICOM Header (0028,1053)", "HU 重标定斜率"),
        "DICOM_RescaleIntercept": ("DICOM Header (0028,1052)", "HU 重标定截距"),
        "DICOM_WindowCenter": ("DICOM Header (0028,1050)", "默认窗位"),
        "DICOM_WindowWidth": ("DICOM Header (0028,1051)", "默认窗宽"),
        "DICOM_Manufacturer": ("DICOM Header (0008,0070)", "CT 厂商（脱敏导出字段）"),
        "DICOM_ManufacturerModelName": ("DICOM Header (0008,1090)", "CT 设备型号（脱敏导出字段）"),
        "DICOM_PatientSex_Header": ("DICOM Header (0010,0040)", "DICOM 头性别字段"),
        "DICOM_PatientAge_Header": ("DICOM Header (0010,1010)", "DICOM 头年龄字段"),
        "DICOM_TotalSeriesInStudy": ("DICOM Study Inventory", "该次检查包含的总序列数"),
        "DICOM_AllSeries_Inventory": ("DICOM Study Inventory", "该次检查全部子序列清单（标注 *SEL* 为建模选中序列）"),
        "Path_DICOM_StudyDir": ("Local Storage Path", "原始 DICOM 检查文件夹本地路径"),
        "Path_DICOM_SelectedSeriesDir": ("Local Storage Path", "选中薄层 CT DICOM 序列文件夹本地路径"),
        "Path_DICOM_InfoJSON": ("Local Storage Path", "自动导出的 *_dicom_info.json 元数据路径"),
        "Path_NIfTI_RawContinuousHU": ("Local Storage Path", "原始连续 HU 未离散化 NIfTI 路径（分支一）"),
        "Path_NIfTI_Normalized1mm": ("Local Storage Path", "1mm³ 重采样+去噪标准化 NIfTI 路径（分支三）"),
        "Path_SegMasks_NormalizedDir": ("Local Storage Path", "TotalSegmentator 三引擎 16 靶区分割掩膜目录"),
        "Norm_TargetSpacing": ("Normalization Meta", "标准化重采样体素间距"),
        "Norm_VolumeShape_XYZ": ("Normalization Meta", "标准化三维体数据矩阵维度"),
        "Norm_CreatedTimestamp": ("Normalization Meta", "NIfTI 标准化生成时间戳"),
        "QC_Passed": ("CONSORT 4-Stage QC", "是否通过四级自动化影像/分割质控门禁（1=纳入1,534例清洁队列；0=剔除55例）"),
        "QC_Exclusion_Gate": ("CONSORT 4-Stage QC", "质控状态或具体剔除门禁（Gate1增强/Gate2连续HU截断/Gate3肺叶崩塌/Gate4心腔异常）"),
        "Study_Batch_Role": ("Study Design", "在多批次内部验证研究中的明确分组角色"),
        "S1_AirwaySpectrum_Split": ("Study Design (S1)", "气道连续谱早/晚半程时间切分与留出 BCOS 归属"),
        "In_Cohort848": ("cohort848.xlsx", "是否属于含实验室化验与纵向随访的 cohort848 队列（1/0）"),
        "Model_P_RH_CleanBio129": ("Locked CleanBio_129", "右心-呼衰轴锁定校准概率 P_RH（J44 清洁队列）"),
        "Model_P_AF_CleanBio129": ("Locked CleanBio_129", "左房-房颤轴锁定校准概率 P_AF（J44 清洁队列）"),
        "Model_Quadrant_2D": ("Locked 2D Phenotype", "二维心肺表型四象限归属（Q0_LowBoth/Q1_HighRH_Only/Q2_HighAF_Only/Q3_HighBoth）"),
        "Nomogram_RH5_RF_Prob": ("Locked Nomogram-RH5", "5 特征右心-呼衰床旁列线图闭式方程预测呼衰概率"),
        "Nomogram_RH5_CP_Prob": ("Locked Nomogram-RH5", "5 特征右心-肺心病床旁列线图闭式方程预测继发肺心病概率"),
        "Nomogram_AF5_Prob": ("Locked Nomogram-AF5", "5 特征左房-房颤床旁列线图闭式方程预测房颤概率"),
        "Nomogram_Air5_Prob": ("Locked Nomogram-Air5", "5 特征气道连续谱床旁列线图闭式方程预测 J44 COPD 极概率"),
    }
    if col in exact_desc:
        return exact_desc[col]
    if col.startswith("QC_"):
        return ("CONSORT 4-Stage QC", f"自动化影像/分割质控审计指标：{col}")
    if col.startswith("clean::"):
        return ("Computed Clean Anatomy", f"修复后横断面解剖定量指标：{col.split('::', 1)[1]}")
    if col.startswith("clean_sub::"):
        return ("Computed Clean Anatomy", f"横断面解剖辅助子指标：{col.split('::', 1)[1]}")
    if col.startswith("orig_hu::"):
        return ("Computed Raw Continuous-HU", f"分支一原始未离散化连续 HU 肺密度/脂肪指标：{col.split('::', 1)[1]}")
    if col.startswith("v2::"):
        return ("Computed V2 Biophysical", f"分支二 V2 物理精确生物标志物（六大任务书域）：{col.split('::', 1)[1]}")
    if col.startswith("v2_ml::"):
        return ("Computed Cardiac Volume (mL)", f"三维平扫四心腔容积（毫升单位）：{col.split('::', 1)[1]}")
    if col.startswith("norm::"):
        return ("Computed 3D Morphometry", f"标准化三维形态学与血管拓扑特征：{col.split('::', 1)[1]}")
    if col.startswith("aq::"):
        return ("Computed AirQuant", f"AirQuant 全气道树管壁/管腔/迂曲度指标：{col.split('::', 1)[1]}")
    if col.startswith("norm_rad::"):
        return ("Computed PyRadiomics (Bio129)", f"CleanBio_129 纳入的靶区三维形状/一阶密度特征：{col.split('::', 1)[1]}")
    if col.startswith("norm_full::"):
        return ("Computed PyRadiomics (Full2184)", f"IBSI 空间与 1.0 mm LoG / Wavelet 高阶纹理特征：{col.split('::', 1)[1]}")
    if col.startswith("Clin_"):
        return ("Clinical EMR (other-info / batch)", f"临床基线、生命体征、住院严重度或诊断字段：{col}")
    if col.startswith("Endpoint_"):
        return ("ICD-10 Study Endpoint", f"本研究标准化 ICD-10 临床结局/共病终点标志（1/0 或计数）：{col}")
    if col.startswith("Comorb_"):
        return ("Clinical Comorbidities", f"合并症标志或总数（cohort848 与 ICD-10 联合核定）：{col}")
    if col.startswith("Lab_"):
        return ("Clinical Laboratory (cohort848)", f"入院实验室化验指标或 2021 CKD-EPI 估算肾小球滤过率：{col}")
    if col.startswith("RadNLP_"):
        return ("Radiology Report NLP", f"否定词感知同次肺 CT 放射学报告解析阳性标志（1/0）：{col}")
    if col.startswith("Rad_"):
        return ("Radiology Report Raw", f"原始同次肺 CT 临床放射科检查名称/印象/所见文本：{col}")
    if col.startswith("Followup_") or col.startswith("Cohort848_"):
        return ("Longitudinal Follow-up (cohort848)", f"cohort848 纵向再住院随访结局、首次事件时间或肺炎定量字段：{col}")
    return (block, col)


def main():
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 94)
    print("BUILDING MASTER 1,589-PATIENT DICOM + COMPUTED FEATURES + CLINICAL INDICATORS TABLE")
    print("=" * 94)

    # 1. Load complete 1,589 dataset BEFORE QC filtering so both Clean (1,534) & Excluded (55) are included!
    print("[1/6] Loading full 1,589 screened dataset (apply_qc=False) + QC gate flags...", flush=True)
    ds_all = build_clean_1589_dataset(apply_qc=False)
    meta = ds_all["meta"].copy()
    X_clean = ds_all["X_clean"].copy()
    qc_excl_df = ds_all["qc_exclusions_df"].copy()
    n_tot = len(meta)
    assert n_tot == 1589, f"Expected 1589 screened rows, got {n_tot}"

    pfolders = meta["patient_folder"].astype(str).tolist()
    cohorts = meta["cohort"].astype(str).tolist()

    # 2. Extract 100% complete DICOM header metadata sequentially (zero HDD seek thrashing + fast os.scandir!)
    print(f"[2/6] Extracting complete DICOM metadata for all {n_tot} scans (sequential os.scandir, stop_before_pixels=True)...", flush=True)
    t_dcm = time.time()
    dcm_records = []
    for idx_case, pair in enumerate(zip(cohorts, pfolders), 1):
        dcm_records.append(extract_dicom_record_for_case(pair))
        if idx_case % 250 == 0 or idx_case == n_tot:
            print(f"      ... {idx_case}/{n_tot} DICOM headers extracted ({time.time() - t_dcm:.1f}s)", flush=True)
    dcm_df = pd.DataFrame(dcm_records)
    print(f"      Extracted {len(dcm_df)} DICOM records in {time.time() - t_dcm:.1f}s | "
          f"non-empty PatientID: {(dcm_df['DICOM_PatientID_Raw'] != '').sum()}/{n_tot} | "
          f"non-empty StudyUID: {(dcm_df['DICOM_StudyInstanceUID'] != '').sum()}/{n_tot} | "
          f"non-empty SeriesUID: {(dcm_df['DICOM_SeriesInstanceUID'] != '').sum()}/{n_tot}", flush=True)

    # Reconcile unified 100% non-empty PatientID_DICOM & PatientID_Numeric (recovering all 22 missing-JSON cases!)
    meta_nid = meta["nid"].astype(str).str.strip()
    dcm_pid_raw = dcm_df["DICOM_PatientID_Raw"].astype(str).str.strip()
    dcm_nid = dcm_pid_raw.map(nid)

    unified_nid = np.where(dcm_nid != "", dcm_nid, meta_nid)
    unified_pid_str = np.where(
        dcm_pid_raw != "",
        dcm_pid_raw,
        pd.Series(unified_nid).map(lambda x: x.zfill(10) if x else ""),
    )
    pid_matches_clin = np.where(
        (meta_nid != "") & (dcm_nid != ""),
        meta_nid == dcm_nid,
        np.where(dcm_nid != "", True, False),
    )

    assert (pd.Series(unified_pid_str) != "").all(), "FATAL: Some patients still missing PatientID_DICOM!"
    assert (pd.Series(unified_nid) != "").all(), "FATAL: Some patients still missing PatientID_Numeric!"
    print(f"      Unified PatientID coverage: 1,589/1,589 (100.0%) | Unique PatientID_Numeric: {pd.Series(unified_nid).nunique()}", flush=True)

    # 3. Build Block 1 (Primary Keys + Complete DICOM Linkage + File Paths)
    blk1 = pd.DataFrame({
        "PatientID_DICOM": unified_pid_str,
        "PatientID_Numeric": unified_nid,
        "Anon_CaseID_CT": [anon_id("CT", pf) for pf in pfolders],
        "Anon_CaseID_COPD": [
            anon_id("COPD", pf) if str(m3) == "J44" else ""
            for pf, m3 in zip(pfolders, meta["main_icd3"].astype(str))
        ],
        "cohort": cohorts,
        "patient_folder": pfolders,
        "DICOM_PatientID_Matches_Clinical": pid_matches_clin,
        "DICOM_PatientID_Recovered_From_RawDCM": (meta_nid == "").astype(int).to_numpy(),
    })
    for c in dcm_df.columns:
        if c in ("cohort", "patient_folder", "DICOM_PatientID_Raw"):
            continue
        blk1[c] = dcm_df[c].values

    # 4. Build Block 2 (CONSORT 4-Stage Automated QC Gate + Study Split Roles)
    print("[3/6] Computing CONSORT 4-stage QC statuses, batch roles & S1 airway splits...", flush=True)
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

    g1 = (np.nan_to_num(ao_mean, nan=-999.0) > 100.0) | (np.nan_to_num(pa_mean, nan=-999.0) > 100.0) | (np.nan_to_num(myo_mean, nan=-999.0) > 100.0)
    g2 = (~g1) & (np.isnan(p15_val) | (p15_val <= -1000.0) | (p15_val > -400.0))
    g3 = (~g1) & (~g2) & ((lobe_ml <= 1.0).any(axis=1) | (lung_ml < 1000.0))
    g4 = (~g1) & (~g2) & (~g3) & ((ch_ml <= 5.0).any(axis=1) | (ch_ml >= 400.0).any(axis=1))
    qc_passed = (~(g1 | g2 | g3 | g4)).astype(int)
    qc_gate = np.where(
        g1, "Gate1_Suspected_Contrast_CT_VesselMean_gt100HU",
        np.where(
            g2, "Gate2_Missing_or_AirClipped_ContinuousHU_Perc15_le_minus1000",
            np.where(
                g3, "Gate3_Pulmonary_Lobe_Zero_or_Collapsed_Mask",
                np.where(g4, "Gate4_Cardiac_Chamber_Collapse_or_Pericardial_Spillover", "Passed"),
            ),
        ),
    )
    assert int(qc_passed.sum()) == 1534, f"Expected 1534 QC passed, got {int(qc_passed.sum())}"

    # Reconstruct exact S1 Early/Late & Heldout BCOS split on QC-passed 2026-05 (matching run_forensic_reanalysis_p0_to_p3.py)
    main3_arr = meta["main_icd3"].fillna("").astype(str).to_numpy()
    bcos_arr = meta["bcos_any"].fillna(0).astype(int).to_numpy()
    s1_split = np.full(n_tot, "Not_In_S1", dtype=object)
    m_05_clean = (meta["cohort"].to_numpy(str) == "2026-05") & (qc_passed == 1)
    m_pure_05 = m_05_clean & np.isin(main3_arr, ["J44", "J47"]) & (bcos_arr == 0)
    idx_pure_05 = np.flatnonzero(m_pure_05)
    # Sort chronologically by patient_folder (which starts with YYYYMMDD) exactly as in S1 temporal split
    order_pure = idx_pure_05[np.argsort([pfolders[i] for i in idx_pure_05])]
    half = len(order_pure) // 2
    s1_split[order_pure[:half]] = "Early_Train_Pure"
    s1_split[order_pure[half:]] = "Late_Holdout_Pure"
    m_bcos_05 = m_05_clean & np.isin(main3_arr, ["J44", "J47"]) & (bcos_arr == 1)
    s1_split[m_bcos_05] = "Heldout_BCOS"

    batch_role = []
    for i in range(n_tot):
        if qc_passed[i] == 0:
            batch_role.append("Excluded_QC")
        elif cohorts[i] == "2026-05" and main3_arr[i] == "J44":
            batch_role.append("Dev_2026-05_J44")
        elif cohorts[i] == "2026-05" and main3_arr[i] == "J47":
            batch_role.append("Dev_2026-05_J47_CrossDisease")
        elif cohorts[i] == "2026-02" and main3_arr[i] == "J44":
            batch_role.append("Holdout1_2026-02_J44")
        elif cohorts[i] == "2026-01" and main3_arr[i] == "J44":
            batch_role.append("Holdout2_2026-01_J44")
        else:
            batch_role.append("Other_or_Uncoded_Clean")

    # Load cohort848 early for In_Cohort848 flag
    c8_raw = pd.read_excel(COHORT848_XLSX)
    c8_raw["nid"] = c8_raw["pid"].map(nid)
    c8_u = c8_raw.drop_duplicates("nid").set_index("nid")
    in_c848 = pd.Series(unified_nid).isin(set(c8_u.index)).astype(int).to_numpy()

    blk2 = pd.DataFrame({
        "QC_Passed": qc_passed,
        "QC_Exclusion_Gate": qc_gate,
        "QC_Aorta_Mean_HU": np.round(ao_mean, 2),
        "QC_PA_Mean_HU": np.round(pa_mean, 2),
        "QC_Myocardium_Mean_HU": np.round(myo_mean, 2),
        "QC_Continuous_Perc15_HU": np.round(p15_val, 2),
        "QC_Min_Lobe_Vol_mL": np.round(lobe_ml.min(axis=1), 2),
        "QC_Min_Chamber_Vol_mL": np.round(ch_ml.min(axis=1), 2),
        "QC_Max_Chamber_Vol_mL": np.round(ch_ml.max(axis=1), 2),
        "QC_AQ_Rescued_Flag": meta["aq_rescued"].astype(int).values,
        "Study_Batch_Role": batch_role,
        "S1_AirwaySpectrum_Split": s1_split,
        "In_Cohort848": in_c848,
    })

    # 5. Build Block 3 (All Computed Quantitative CT Features: 3A CleanBio_129 + 3B Sub-metrics + 3C PyRadiomics Textures)
    print("[4/6] Assembling Block 3 (CleanBio_129 + V2/Clean sub-metrics + 2,055 PyRadiomics textures)...", flush=True)
    clean_bio_cols = ds_all["clean_bio_cols"]
    blk3a_bio129 = X_clean[clean_bio_cols].copy()

    cm_raw = pd.read_csv(CLEAN_METRICS_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder").reindex(pfolders)
    v2_raw = pd.read_csv(V2_TASKBOOK_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder").reindex(pfolders)

    sub_dict = {
        "v2_ml::LA_Vol_mL": pd.to_numeric(X_clean["norm_rad::heart_atrium_left::original_shape_MeshVolume"], errors="coerce").to_numpy(float) / 1000.0,
        "v2_ml::RA_Vol_mL": pd.to_numeric(X_clean["norm_rad::heart_atrium_right::original_shape_MeshVolume"], errors="coerce").to_numpy(float) / 1000.0,
        "v2_ml::RV_Vol_mL": pd.to_numeric(X_clean["norm_rad::heart_ventricle_right::original_shape_MeshVolume"], errors="coerce").to_numpy(float) / 1000.0,
        "v2_ml::LV_Vol_mL": pd.to_numeric(X_clean["norm_rad::heart_ventricle_left::original_shape_MeshVolume"], errors="coerce").to_numpy(float) / 1000.0,
    }
    for cm_c in [
        "Trachea_Coronal_mm", "Trachea_Sagittal_mm", "Trachea_Axial_Length_mm",
        "orig_hu::Lobe_LLU_Perc15_HU", "orig_hu::Lobe_LLL_Perc15_HU",
        "orig_hu::Lobe_RUL_Perc15_HU", "orig_hu::Lobe_RML_Perc15_HU", "orig_hu::Lobe_RLL_Perc15_HU",
    ]:
        if cm_c in cm_raw.columns:
            dst = cm_c if "::" in cm_c else f"clean_sub::{cm_c}"
            sub_dict[dst] = pd.to_numeric(cm_raw[cm_c], errors="coerce").to_numpy(float)

    for v2_c in [
        "v2::Denoised_NonGated_CAC_Agatston", "v2::Denoised_NonGated_CAC_Volume_mm3",
        "v2::Lung_Total_Parenchyma_Vol_L",
        "v2::Diaphragm_3D_ArchRatio_Right", "v2::Diaphragm_3D_ArchRatio_Left",
        "v2::Intraparenchymal_Lobar_Airway_Share_pct_RUL", "v2::Intraparenchymal_Lobar_Airway_Share_pct_RML",
        "v2::Intraparenchymal_Lobar_Airway_Share_pct_RLL", "v2::Intraparenchymal_Lobar_Airway_Share_pct_LLU",
        "v2::Intraparenchymal_Lobar_Airway_Share_pct_LLL",
    ]:
        if v2_c in v2_raw.columns and v2_c not in blk3a_bio129.columns:
            sub_dict[v2_c] = pd.to_numeric(v2_raw[v2_c], errors="coerce").to_numpy(float)
    blk3b_sub = pd.DataFrame(sub_dict)

    tex_extra_cols = [c for c in ds_all["clean_full_cols"] if c not in clean_bio_cols]
    blk3c_tex = X_clean[tex_extra_cols].copy()

    # 6. Build Block 4 (Locked Model Scores, Quadrants & Closed-Form 15-Feature Bedside Nomogram Probabilities)
    p923 = pd.read_csv(SCORES_923_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder").reindex(pfolders)
    nom_eqs = json.loads(NOMOGRAM_JSON.read_text(encoding="utf-8"))

    def _eval_nomogram(eq_key: str, var_map: dict[str, np.ndarray]) -> np.ndarray:
        eq = nom_eqs[eq_key]
        z = np.full(n_tot, float(eq["intercept_raw"]), dtype=float)
        for fk, w in eq["weights_raw"].items():
            z = z + float(w) * np.asarray(var_map[fk], dtype=float)
        return sigmoid(z)

    nom_vars = {
        "PA_AscAo": X_clean["clean::PA_AscAo_Diam_Ratio"].to_numpy(float),
        "BV5_TBV_pct": X_clean["v2::BV5_TBV_pct"].to_numpy(float),
        "RA_mL": blk3b_sub["v2_ml::RA_Vol_mL"].to_numpy(float),
        "RV_LV": X_clean["norm::RV_LV_Volume_Ratio"].to_numpy(float),
        "Trachea_TI": X_clean["clean::Trachea_CrossSec_Index"].to_numpy(float),
        "LA_mL": blk3b_sub["v2_ml::LA_Vol_mL"].to_numpy(float),
        "CTR": X_clean["norm::CardioThoracic_Ratio"].to_numpy(float),
        "LV_mL": blk3b_sub["v2_ml::LV_Vol_mL"].to_numpy(float),
        "Myo_Sph": X_clean["norm_rad::heart_myocardium::original_shape_Sphericity"].to_numpy(float),
        "LAA950_pct": X_clean["orig_hu::Lung_LAA950_pct"].to_numpy(float),
        "RUL_Airway_permille": X_clean["v2::Lobar_Airway_to_Lobe_Vol_permille_RUL"].to_numpy(float),
        "Local_BAR_gt1_pct": X_clean["v2::Local_Companion_BAR_gt1_pct"].to_numpy(float),
        "Pi10_mm": X_clean["aq::Pi10"].to_numpy(float),
        "LLL_LoG1mm_GLVar": X_clean["norm_full::lung_lower_lobe_left::log-sigma-1-0-mm-3D_glrlm_GrayLevelVariance"].to_numpy(float),
    }

    blk4 = pd.DataFrame({
        "Model_P_RH_CleanBio129": pd.to_numeric(p923["P_RH"], errors="coerce").to_numpy(float),
        "Model_P_AF_CleanBio129": pd.to_numeric(p923["P_AF"], errors="coerce").to_numpy(float),
        "Model_Quadrant_2D": p923["Quadrant"].fillna("").astype(str).to_numpy(),
        "Nomogram_RH5_RF_Prob": _eval_nomogram("CleanLinear-RH5__P4_AllComer_J96_RF", nom_vars),
        "Nomogram_RH5_CP_Prob": _eval_nomogram("CleanLinear-RH5__P3_AllComer_I27clean_CP", nom_vars),
        "Nomogram_AF5_Prob": _eval_nomogram("CleanLinear-AF5__P1_AllComer_I48_AF", nom_vars),
        "Nomogram_Air5_Prob": _eval_nomogram("CleanLinear-Air5__S1_AirwaySpectrum_J44_vs_J47", nom_vars),
    })

    # 7. Build Block 5 (Complete Clinical Indicators: other-info + batch info + ICD endpoints + NLP + cohort848 labs/follow-up)
    print("[5/6] Merging complete clinical indicators, ICD-10 endpoints, labs, radiology NLP & cohort848 outcomes...", flush=True)
    oth_raw = pd.read_excel(OTHER_INFO_XLSX)
    oth_raw["nid"] = oth_raw["患者id"].map(nid)
    oth_u = oth_raw.drop_duplicates("nid").set_index("nid")
    aud_u = (
        pd.read_csv(AUDIT_2088_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder").reindex(pfolders)
        if AUDIT_2088_CSV.is_file() else pd.DataFrame(index=pfolders)
    )

    unid_s = pd.Series(unified_nid)
    oth_al = oth_u.reindex(unified_nid).reset_index(drop=True)
    c8_al = c8_u.reindex(unified_nid).reset_index(drop=True)

    # Reconcile demographics (prefer meta Age/Sex, backfill from other-info for the 22 newly recovered IDs!)
    age_meta = pd.to_numeric(meta["Age"], errors="coerce")
    age_oth = pd.to_numeric(oth_al["年龄 (岁)"], errors="coerce") if "年龄 (岁)" in oth_al.columns else pd.Series(np.nan, index=meta.index)
    age_c8 = pd.to_numeric(c8_al["年龄"], errors="coerce") if "年龄" in c8_al.columns else pd.Series(np.nan, index=meta.index)
    age_final = age_meta.combine_first(age_oth).combine_first(age_c8)

    sex_meta = pd.to_numeric(meta["Sex_Male"], errors="coerce")
    sex_oth_txt = oth_al["性别"].fillna("").astype(str).str.strip() if "性别" in oth_al.columns else pd.Series("", index=meta.index)
    sex_oth_num = sex_oth_txt.map(lambda s: 1.0 if s in ("男", "M", "Male", "1") else (0.0 if s in ("女", "F", "Female", "0") else np.nan))
    sex_c8 = pd.to_numeric(c8_al["性别_男"], errors="coerce") if "性别_男" in c8_al.columns else pd.Series(np.nan, index=meta.index)
    sex_male_final = sex_meta.combine_first(sex_oth_num).combine_first(sex_c8)
    sex_label = np.where(sex_male_final == 1.0, "M", np.where(sex_male_final == 0.0, "F", ""))

    # Height / Weight / BMI / BSA (backfilling the 22 newly recovered IDs too)
    ht_cm = pd.to_numeric(oth_al["身高"], errors="coerce")
    wt_kg = pd.to_numeric(oth_al["体重"], errors="coerce")
    h_ok = ht_cm.where((ht_cm >= 130) & (ht_cm <= 210))
    w_ok = wt_kg.where((wt_kg >= 30) & (wt_kg <= 160))
    bsa_m2 = 0.007184 * (h_ok ** 0.725) * (w_ok ** 0.425)
    bmi_val = w_ok / ((h_ok / 100.0) ** 2)

    smk_oth = pd.to_numeric(oth_al["是否吸烟"], errors="coerce")
    ever_smk = np.where(smk_oth.isna(), np.nan, (smk_oth > 0).astype(float))

    # Reconcile ICD diagnoses & exact study endpoint flags (exact prefix logic from build_clean_endpoints)
    all_icds_list = meta["all_icds"].tolist()
    # Backfill ICDs from other-info for the 22 newly recovered IDs where meta had empty all_icds
    re_icd = re.compile(r"[A-Z][0-9]{2}(?:\.[0-9A-Za-z]+)?")
    main_diag_cn = meta["主要诊断"].fillna("").astype(str)
    main_icd_raw = meta["主要诊断-ICD码"].fillna("").astype(str)
    oth_diag_cn = meta["其他诊断"].fillna("").astype(str)
    oth_icd_raw = meta["其他诊断-ICD码"].fillna("").astype(str)
    main_icd_clean = meta["main_icd_clean"].fillna("").astype(str)
    main_icd3 = meta["main_icd3"].fillna("").astype(str)
    main_icd5 = meta["main_icd5"].fillna("").astype(str)
    all_icds_pipe = meta["all_icds_str"].fillna("").astype(str)

    filled_all_icds = []
    for i in range(n_tot):
        codes = list(all_icds_list[i]) if isinstance(all_icds_list[i], (list, tuple, set)) else []
        if not codes:
            mi_o = str(oth_al.loc[i, "主要诊断-ICD码"] or "") if pd.notna(oth_al.loc[i, "主要诊断-ICD码"]) else ""
            oi_o = str(oth_al.loc[i, "其他诊断-ICD码"] or "") if pd.notna(oth_al.loc[i, "其他诊断-ICD码"]) else ""
            if mi_o or oi_o:
                codes = sorted(set(re_icd.findall((mi_o + " " + oi_o).upper())))
                if not main_icd_raw.iloc[i] and mi_o:
                    main_icd_raw.iloc[i] = mi_o
                    m_m = re_icd.findall(mi_o.upper())
                    if m_m:
                        main_icd_clean.iloc[i] = m_m[0]
                        main_icd3.iloc[i] = m_m[0][:3]
                        main_icd5.iloc[i] = m_m[0][:5]
                if not oth_icd_raw.iloc[i] and oi_o:
                    oth_icd_raw.iloc[i] = oi_o
                if not main_diag_cn.iloc[i] and pd.notna(oth_al.loc[i, "主要诊断"]):
                    main_diag_cn.iloc[i] = str(oth_al.loc[i, "主要诊断"])
                if not oth_diag_cn.iloc[i] and pd.notna(oth_al.loc[i, "其他诊断"]):
                    oth_diag_cn.iloc[i] = str(oth_al.loc[i, "其他诊断"])
                if codes:
                    all_icds_pipe.iloc[i] = "|".join(codes)
        filled_all_icds.append(codes)

    def _has_pref(prefixes: tuple[str, ...]) -> np.ndarray:
        return np.array([any(any(c.startswith(p) for p in prefixes) for c in xs) for xs in filled_all_icds], dtype=int)

    ep_i48 = _has_pref(("I48",))
    ep_i50 = _has_pref(("I50",))
    ep_i27_0 = _has_pref(("I27.0",))
    ep_i26 = _has_pref(("I26",))
    ep_i27_clean = ((_has_pref(("I27",)) == 1) & (ep_i27_0 == 0) & (ep_i26 == 0)).astype(int)
    ep_j96 = _has_pref(("J96",))
    ep_j96_1 = _has_pref(("J96.1",))
    ep_i25 = _has_pref(("I20", "I21", "I22", "I23", "I24", "I25"))
    ep_j43 = _has_pref(("J43",))
    ep_htn_icd = _has_pref(("I10", "I11", "I12", "I13", "I15"))
    ep_dm_icd = _has_pref(("E10", "E11", "E12", "E13", "E14"))
    ep_ckd_icd = _has_pref(("N18", "N19"))
    ep_bcos = meta["bcos_any"].fillna(0).astype(int).to_numpy()
    ep_hit_cnt = ep_j96 + ep_i27_clean + ep_i50 + ep_i48
    ep_zero_hit = (ep_hit_cnt == 0).astype(int)
    ep_any_hit = (ep_hit_cnt >= 1).astype(int)
    ep_multi2 = (ep_hit_cnt >= 2).astype(int)
    is_acute_j44 = main_icd5.isin(["J44.0", "J44.1"]).astype(int).to_numpy()

    # Labs & 2021 CKD-EPI eGFR
    scr_vals = pd.to_numeric(c8_al["肌酐"], errors="coerce").to_numpy(float) if "肌酐" in c8_al.columns else np.full(n_tot, np.nan)
    egfr_2021 = ckd_epi_2021_egfr(scr_vals, age_final.to_numpy(float), sex_male_final.to_numpy(float))

    # Radiology report text + negation-aware NLP flags
    ct_imp = oth_al["检查信息-肺CT-检查印象"].fillna("").astype(str) if "检查信息-肺CT-检查印象" in oth_al.columns else meta["CT_Impression_Text"].fillna("").astype(str)
    ct_find = oth_al["检查信息-肺CT-检查所见"].fillna("").astype(str) if "检查信息-肺CT-检查所见" in oth_al.columns else meta["CT_Findings_Text"].fillna("").astype(str)
    ct_exam_name = oth_al["检查信息-肺CT-检查名称"].fillna("").astype(str) if "检查信息-肺CT-检查名称" in oth_al.columns else pd.Series("", index=meta.index)
    full_rep = ct_imp + "。" + ct_find
    rad_pa = full_rep.map(lambda s: negation_aware_flag(s, POS_PA_RE)).astype(int).to_numpy()
    rad_cm = full_rep.map(lambda s: negation_aware_flag(s, POS_CM_RE)).astype(int).to_numpy()
    rad_ef = full_rep.map(lambda s: negation_aware_flag(s, POS_EF_RE)).astype(int).to_numpy()

    def _oth_num(col_cn: str) -> np.ndarray:
        return pd.to_numeric(oth_al[col_cn], errors="coerce").to_numpy(float) if col_cn in oth_al.columns else np.full(n_tot, np.nan)

    def _oth_str(col_cn: str) -> np.ndarray:
        return oth_al[col_cn].fillna("").astype(str).to_numpy() if col_cn in oth_al.columns else np.full(n_tot, "", dtype=object)

    def _c8_num(col_cn: str) -> np.ndarray:
        return pd.to_numeric(c8_al[col_cn], errors="coerce").to_numpy(float) if col_cn in c8_al.columns else np.full(n_tot, np.nan)

    def _c8_str(col_cn: str) -> np.ndarray:
        return c8_al[col_cn].fillna("").astype(str).to_numpy() if col_cn in c8_al.columns else np.full(n_tot, "", dtype=object)

    # Combine vital signs (other-info primary, backfill from cohort848)
    sbp_v = pd.Series(_oth_num("收缩压")).combine_first(pd.Series(_c8_num("收缩压"))).to_numpy(float)
    dbp_v = pd.Series(_oth_num("舒张压")).combine_first(pd.Series(_c8_num("舒张压"))).to_numpy(float)
    hr_v = pd.Series(_oth_num("心率")).combine_first(pd.Series(_c8_num("心率"))).to_numpy(float)
    rr_v = pd.Series(_oth_num("呼吸")).combine_first(pd.Series(_c8_num("呼吸"))).to_numpy(float)
    vent_h = _oth_num("呼吸机使用时间小时")
    icu_d = _oth_num("重症监护室天数")

    blk5 = pd.DataFrame({
        # Demographics & Anthropometrics
        "Clin_Age_yr": age_final.to_numpy(float),
        "Clin_Sex": sex_label,
        "Clin_Sex_Male": sex_male_final.to_numpy(float),
        "Clin_Height_cm": ht_cm.to_numpy(float),
        "Clin_Weight_kg": wt_kg.to_numpy(float),
        "Clin_BMI": np.round(bmi_val.to_numpy(float), 2),
        "Clin_BSA_m2": np.round(bsa_m2.to_numpy(float), 3),
        "Clin_Ever_Smoker": ever_smk,
        "Clin_Smoking_Current": _c8_num("吸烟_现在"),
        "Clin_Smoking_Former": _c8_num("吸烟_既往"),
        "Clin_Smoking_Years": _oth_num("烟龄"),
        "Clin_Smoking_Amount": pd.Series(_oth_num("吸烟量")).combine_first(pd.Series(_c8_num("吸烟量"))).to_numpy(float),
        "Clin_Alcohol_Use": _c8_num("饮酒_是"),
        # Vital Signs & Index Admission Severity
        "Clin_Admission_Date": _oth_str("入院日期"),
        "Clin_Discharge_Date": _oth_str("出院日期"),
        "Clin_CT_Order_Time": _oth_str("检查信息-肺CT-检查申请时间"),
        "Clin_CT_Report_Time": _oth_str("检查信息-肺CT-检查报告时间"),
        "Clin_CT_to_Admission_Days": pd.to_numeric(aud_u["ct_adm_diff_days"], errors="coerce").to_numpy(float) if "ct_adm_diff_days" in aud_u.columns else np.full(n_tot, np.nan),
        "Clin_LOS_days": _oth_num("住院天数"),
        "Clin_ICU_days": icu_d,
        "Clin_ICU_Any": np.where(np.isfinite(icu_d), (icu_d > 0).astype(float), np.nan),
        "Clin_Vent_hours": vent_h,
        "Clin_Vent_Any": np.where(np.isfinite(vent_h), (vent_h > 0).astype(float), np.nan),
        "Clin_SpecNurse_days": _oth_num("特级护理天数"),
        "Clin_Lvl1Nurse_days": _oth_num("一级护理天数"),
        "Clin_ADL_Admission": _oth_num("入院日常生活能力评定表得分"),
        "Clin_ADL_Discharge": _oth_num("出院日常生活能力评定表得分"),
        "Clin_RespRate": rr_v,
        "Clin_SBP_mmHg": sbp_v,
        "Clin_DBP_mmHg": dbp_v,
        "Clin_HeartRate_bpm": hr_v,
        "Clin_Pulse_bpm": _oth_num("脉搏"),
        # Diagnoses & Standardized Study Endpoints
        "Clin_Main_Diagnosis_CN": main_diag_cn.to_numpy(),
        "Clin_Main_ICD_Raw": main_icd_raw.to_numpy(),
        "Clin_Main_ICD_Clean": main_icd_clean.to_numpy(),
        "Clin_Main_ICD3": main_icd3.to_numpy(),
        "Clin_Main_ICD5": main_icd5.to_numpy(),
        "Clin_Other_Diagnosis_CN": oth_diag_cn.to_numpy(),
        "Clin_Other_ICD_Raw": oth_icd_raw.to_numpy(),
        "Clin_All_ICDs_Pipe": all_icds_pipe.to_numpy(),
        "Clin_Acute_Exacerbation_J440_J441": is_acute_j44,
        "Endpoint_I48_AF": ep_i48,
        "Endpoint_I50_HF": ep_i50,
        "Endpoint_I27_Clean_CP": ep_i27_clean,
        "Endpoint_I27_0_PrimaryPH": ep_i27_0,
        "Endpoint_I26_PE": ep_i26,
        "Endpoint_J96_RF": ep_j96,
        "Endpoint_J96_1_ChronicRF": ep_j96_1,
        "Endpoint_I25_CAD": ep_i25,
        "Endpoint_BCOS_Overlap": ep_bcos,
        "Endpoint_J43_Emphysema": ep_j43,
        "Endpoint_Hit_Count": ep_hit_cnt,
        "Endpoint_Zero_Hit": ep_zero_hit,
        "Endpoint_Any_Decomp_Hit": ep_any_hit,
        "Endpoint_Multi2Plus_Hit": ep_multi2,
        # Comorbidities & Healthcare Utilization
        "Comorb_HTN_ICD": ep_htn_icd,
        "Comorb_DM_ICD": ep_dm_icd,
        "Comorb_CKD_ICD": ep_ckd_icd,
        "Comorb_C848_HTN": _c8_num("合并症_高血压"),
        "Comorb_C848_CAD_IHD": _c8_num("合并症_冠心病IHD"),
        "Comorb_C848_HF": _c8_num("合并症_心力衰竭"),
        "Comorb_C848_AF": _c8_num("合并症_心房颤动"),
        "Comorb_C848_PH": _c8_num("合并症_肺动脉高压"),
        "Comorb_C848_Stroke": _c8_num("合并症_脑血管病"),
        "Comorb_C848_DM": _c8_num("合并症_糖尿病"),
        "Comorb_C848_Dyslipidemia": _c8_num("合并症_血脂异常"),
        "Comorb_C848_CKD": _c8_num("合并症_慢性肾病"),
        "Comorb_C848_Count": _c8_num("合并症_个数"),
        "Clin_CCI": _c8_num("CCI"),
        "Clin_Hosp_Pre1y": _c8_num("hosp_count_pre1y"),
        "Clin_Exac_Pre1y": _c8_num("exac_count_pre1y"),
        "Clin_COPD_Hosp_Pre1y": _c8_num("copd_count_pre1y"),
        # Laboratory Biomarkers (cohort848 + 2021 CKD-EPI eGFR)
        "Lab_NTproBNP_pg_mL": _c8_num("NTproBNP"),
        "Lab_Creatinine_umol_L": scr_vals,
        "Lab_eGFR_2021_CKDEPI": np.round(egfr_2021, 2),
        "Lab_WBC": _c8_num("WBC"),
        "Lab_Neutrophil_Count": _c8_num("中性粒细胞计数"),
        "Lab_Neutrophil_Pct": _c8_num("中性粒细胞比例"),
        "Lab_Eosinophil_Count": _c8_num("嗜酸性粒细胞计数"),
        "Lab_Eosinophil_Pct": _c8_num("嗜酸性粒细胞比例"),
        "Lab_Lymphocyte_Count": _c8_num("淋巴细胞计数"),
        "Lab_Hemoglobin": _c8_num("血红蛋白"),
        "Lab_Platelet": _c8_num("血小板"),
        "Lab_Albumin": _c8_num("白蛋白"),
        "Lab_CRP": _c8_num("CRP"),
        "Lab_PCT": _c8_num("PCT"),
        "Lab_Fibrinogen": _c8_num("纤维蛋白原"),
        "Lab_D_Dimer": _c8_num("D_Dimer"),
        # Radiologist Negation-Aware NLP & Report Texts
        "RadNLP_PA_Enlargement": rad_pa,
        "RadNLP_Cardiomegaly": rad_cm,
        "RadNLP_Pleural_Effusion": rad_ef,
        "Rad_CT_Exam_Name": ct_exam_name.to_numpy(),
        "Rad_CT_Impression_Text": ct_imp.to_numpy(),
        "Rad_CT_Findings_Text": ct_find.to_numpy(),
        # Longitudinal Follow-Up Outcomes (cohort848)
        "Followup_Cardio_Event_AllPeriod": _c8_num("cardio_event"),
        "Followup_Resp_Event_AllPeriod": _c8_num("resp_event"),
        "Followup_Any_CP_Event_AllPeriod": _c8_num("any_cp_event"),
        "Followup_Time_to_First_Cardio_d": _c8_num("time_to_first_cardio"),
        "Followup_Time_to_First_Resp_d": _c8_num("time_to_first_resp"),
        "Followup_Time_to_First_CP_d": _c8_num("time_to_first_cp"),
        "Followup_1yr_Cardio_Readm": _c8_num("y_cardio"),
        "Followup_1yr_Resp_Readm": _c8_num("y_resp"),
        "Followup_1yr_CP_Readm": _c8_num("y_cp"),
        "Cohort848_Disease_Category": _c8_str("疾病大类"),
        "Cohort848_Has_Pneu_Data": _c8_num("has_pneu_data"),
        "Cohort848_PNEU_Total_Consol_cm3": _c8_num("PNEU_total_consol_vol_cm3"),
        "Cohort848_PNEU_Max_Lobe_Pct": _c8_num("PNEU_max_lobe_pct"),
        "Cohort848_PNEU_Has_Pneumonia": _c8_num("PNEU_has_pneumonia"),
    })

    # Concatenate into Full Master Table (Blocks 1 -> 2 -> 3A -> 3B -> 3C -> 4 -> 5) & Compact Bio129 Table (without 3C)
    full_df = pd.concat([blk1, blk2, blk3a_bio129, blk3b_sub, blk3c_tex, blk4, blk5], axis=1)
    bio_df = pd.concat([blk1, blk2, blk3a_bio129, blk3b_sub, blk4, blk5], axis=1)

    # Sort cleanly by batch order (2026-05 -> 2026-02 -> 2026-01), QC_Passed desc, PatientID_DICOM asc
    batch_ord = {"2026-05": 0, "2026-02": 1, "2026-01": 2}
    sort_keys = pd.DataFrame({
        "_b": full_df["cohort"].map(batch_ord),
        "_q": -full_df["QC_Passed"],
        "_p": full_df["PatientID_DICOM"].astype(str),
    })
    order_idx = sort_keys.sort_values(["_b", "_q", "_p"]).index.to_numpy()
    full_df = full_df.iloc[order_idx].reset_index(drop=True)
    bio_df = bio_df.iloc[order_idx].reset_index(drop=True)
    dicom_idx_df = blk1.iloc[order_idx].reset_index(drop=True)

    # Hard integrity assertions!
    assert len(full_df) == 1589
    assert full_df["patient_folder"].nunique() == 1589, "patient_folder must be 100% unique"
    assert (full_df["PatientID_DICOM"].astype(str).str.len() > 0).all(), "PatientID_DICOM must be 100% non-empty"
    assert int(full_df["QC_Passed"].sum()) == 1534, "QC_Passed count must equal 1,534"
    assert int(full_df["In_Cohort848"].sum()) == 848, "In_Cohort848 count must equal 848"
    assert full_df.columns.is_unique, f"Duplicate columns detected: {full_df.columns[full_df.columns.duplicated()].tolist()}"

    # 8. Build Data Dictionary
    block_map = {}
    for c in blk1.columns: block_map[c] = "1_PatientID_and_DICOM_Linkage"
    for c in blk2.columns: block_map[c] = "2_CONSORT_QC_and_Study_Split"
    for c in blk3a_bio129.columns: block_map[c] = "3A_Computed_CleanBio_129"
    for c in blk3b_sub.columns: block_map[c] = "3B_Computed_V2_and_Clean_SubMetrics"
    for c in blk3c_tex.columns: block_map[c] = "3C_Computed_PyRadiomics_Full2184_Textures"
    for c in blk4.columns: block_map[c] = "4_Locked_Model_Scores_and_Nomograms"
    for c in blk5.columns: block_map[c] = "5_Clinical_Labs_ICD_RadNLP_Followup"

    dict_rows = []
    for col_i, col in enumerate(full_df.columns, 1):
        s = full_df[col]
        if s.dtype == object:
            nn = int((s.notna() & (s.astype(str).str.strip() != "")).sum())
        else:
            nn = int(s.notna().sum())
        src_lbl, desc_cn = describe_column(col, block_map[col])
        dict_rows.append({
            "Col_Index_FullCSV": col_i,
            "Column_Name": col,
            "Block": block_map[col],
            "In_Excel_Bio129_Sheet": "Yes" if col in bio_df.columns else "FullCSV_Only",
            "NonEmpty_Count_1589": nn,
            "Coverage_Pct_1589": round(100.0 * nn / n_tot, 2),
            "Data_Source": src_lbl,
            "Description": desc_cn,
        })
    dict_df = pd.DataFrame(dict_rows)

    # 9. Write Full Master CSV + Column Dictionary CSV + Formatted 4-Sheet PI Excel Workbook
    print(f"[6/6] Exporting Master CSV ({full_df.shape[0]} x {full_df.shape[1]}), Dictionary CSV, and 4-Sheet Excel...", flush=True)
    full_df.to_csv(OUT_FULL_CSV, index=False, encoding="utf-8-sig")
    dict_df.to_csv(OUT_DICT_CSV, index=False, encoding="utf-8-sig")

    # Summary sheet for Excel
    summary_rows = []
    for b_id in ("2026-05", "2026-02", "2026-01"):
        sb = full_df[full_df["cohort"] == b_id]
        sc = sb[sb["QC_Passed"] == 1]
        summary_rows.append({
            "Batch": b_id,
            "Total_Screened_CT": len(sb),
            "DICOM_PatientID_Linked": int((sb["PatientID_DICOM"] != "").sum()),
            "DICOM_StudyUID_Linked": int((sb["DICOM_StudyInstanceUID"] != "").sum()),
            "QC_Passed_Clean_CT": len(sc),
            "QC_Excluded_CT": len(sb) - len(sc),
            "Clean_J44_COPD_Locked": int(sc["Study_Batch_Role"].str.endswith("_J44").sum()),
            "Clean_J47_Bronchiectasis_Locked": int((sc["Study_Batch_Role"] == "Dev_2026-05_J47_CrossDisease").sum()),
            "Clean_Other_or_Uncoded_Locked": int((sc["Study_Batch_Role"] == "Other_or_Uncoded_Clean").sum()),
            "In_Cohort848_All": int(sb["In_Cohort848"].sum()),
            "In_Cohort848_Clean": int(sc["In_Cohort848"].sum()),
            "With_NTproBNP_Clean": int(sc["Lab_NTproBNP_pg_mL"].notna().sum()),
            "With_CT_Report_Clean": int((sc["Rad_CT_Impression_Text"].astype(str).str.strip() != "").sum()),
        })
    summary_rows.append({
        "Batch": "TOTAL_ALL_3_BATCHES",
        "Total_Screened_CT": len(full_df),
        "DICOM_PatientID_Linked": int((full_df["PatientID_DICOM"] != "").sum()),
        "DICOM_StudyUID_Linked": int((full_df["DICOM_StudyInstanceUID"] != "").sum()),
        "QC_Passed_Clean_CT": int(full_df["QC_Passed"].sum()),
        "QC_Excluded_CT": int((full_df["QC_Passed"] == 0).sum()),
        "Clean_J44_COPD_Locked": int(((full_df["QC_Passed"] == 1) & full_df["Study_Batch_Role"].str.endswith("_J44")).sum()),
        "Clean_J47_Bronchiectasis_Locked": int(((full_df["QC_Passed"] == 1) & (full_df["Study_Batch_Role"] == "Dev_2026-05_J47_CrossDisease")).sum()),
        "Clean_Other_or_Uncoded_Locked": int(((full_df["QC_Passed"] == 1) & (full_df["Study_Batch_Role"] == "Other_or_Uncoded_Clean")).sum()),
        "In_Cohort848_All": int(full_df["In_Cohort848"].sum()),
        "In_Cohort848_Clean": int(((full_df["QC_Passed"] == 1) & (full_df["In_Cohort848"] == 1)).sum()),
        "With_NTproBNP_Clean": int(((full_df["QC_Passed"] == 1) & full_df["Lab_NTproBNP_pg_mL"].notna()).sum()),
        "With_CT_Report_Clean": int(((full_df["QC_Passed"] == 1) & (full_df["Rad_CT_Impression_Text"].astype(str).str.strip() != "")).sum()),
    })
    summ_df = pd.DataFrame(summary_rows)

    # Write formatted Excel workbook with color-coded header blocks
    with pd.ExcelWriter(OUT_BIO_XLSX, engine="openpyxl") as writer:
        bio_df.to_excel(writer, sheet_name="1_Master_DICOM_Bio129_Clinical", index=False)
        dicom_idx_df.to_excel(writer, sheet_name="2_DICOM_Linkage_Index", index=False)
        dict_df.to_excel(writer, sheet_name="3_Column_Dictionary", index=False)
        summ_df.to_excel(writer, sheet_name="4_Cohort_Summary", index=False)

        wb = writer.book
        block_colors = {
            "1_PatientID_and_DICOM_Linkage": "1B365D",
            "2_CONSORT_QC_and_Study_Split": "334155",
            "3A_Computed_CleanBio_129": "0F766E",
            "3B_Computed_V2_and_Clean_SubMetrics": "0E7490",
            "4_Locked_Model_Scores_and_Nomograms": "6D28D9",
            "5_Clinical_Labs_ICD_RadNLP_Followup": "B45309",
        }
        hdr_font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")

        ws1 = wb["1_Master_DICOM_Bio129_Clinical"]
        ws1.freeze_panes = "G2"
        ws1.auto_filter.ref = f"A1:{get_column_letter(ws1.max_column)}{ws1.max_row}"
        for ci, col_name in enumerate(bio_df.columns, 1):
            cell = ws1.cell(1, ci)
            cell.font = hdr_font
            cell.fill = PatternFill("solid", fgColor=block_colors.get(block_map[col_name], "1E293B"))
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws1.column_dimensions[get_column_letter(ci)].width = min(32, max(14, len(str(col_name)) + 3))
        ws1.row_dimensions[1].height = 28

        for sname in ("2_DICOM_Linkage_Index", "3_Column_Dictionary", "4_Cohort_Summary"):
            ws = wb[sname]
            ws.freeze_panes = "C2" if sname != "4_Cohort_Summary" else "B2"
            ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
            for ci in range(1, ws.max_column + 1):
                cell = ws.cell(1, ci)
                cell.font = hdr_font
                cell.fill = PatternFill("solid", fgColor="1B365D")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                ws.column_dimensions[get_column_letter(ci)].width = 22
            ws.row_dimensions[1].height = 26

    print(f"\n[DONE in {time.time() - t0:.1f}s]")
    print(f"  1. Full Master CSV   : {OUT_FULL_CSV} ({OUT_FULL_CSV.stat().st_size / 1e6:.2f} MB | {full_df.shape[0]} rows x {full_df.shape[1]} cols)")
    print(f"  2. PI Excel Workbook : {OUT_BIO_XLSX} ({OUT_BIO_XLSX.stat().st_size / 1e6:.2f} MB | Sheet1: {bio_df.shape[0]} rows x {bio_df.shape[1]} cols)")
    print(f"  3. Column Dictionary : {OUT_DICT_CSV} ({len(dict_df)} documented columns)")
    print("\n--- COHORT LINKAGE & QC SUMMARY ---")
    print(summ_df.to_string(index=False))


if __name__ == "__main__":
    main()
