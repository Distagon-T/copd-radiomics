#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
物理生物标志物修复与解剖横断面精确重算管线 (compute_clean_anatomical_and_hu_metrics_1589.py)
========================================================================================
针对审稿审计指出的底层特征物理效度问题（P0/P1 & §3.8/§3.9/V5），在全部 1,589 例主研究三维 CT
（2026-05 n=1,106, 2026-02 n=383, 2026-01 n=100）上重算并输出经严格物理验证的清洁指标表：

  1. 真实横断面主肺动脉/升主动脉内切管径比 (Wells et al., NEJM 2012 口径)：
     - 在主肺动脉干分叉水平轴位层上，利用二维连通域分离前方的升主动脉与后方的降主动脉，
       并以二维欧氏距离变换最大内切圆直径 `2 * max(EDT_2D)` 测定主肺动脉干内切管径
       `PA_Inscribed_Diam_mm` 与同层升主动脉内切管径 `AscAo_Inscribed_Diam_mm` 及比值
       `PA_AscAo_Diam_Ratio`——彻底规避 `heartchambers_highres` 下缘裁剪主动脉长度的影响 (Fix A7)；
  2. 真实横断面主气管刀鞘指数 (Ciccarese et al., Eur J Radiol 2014 口径)：
     - 基于世界坐标定位隆突（主气管掩膜下端），在隆突上方 15–25 mm 标准胸内段逐层测量
       冠状径与矢状径之比 `Trachea_CrossSec_Index = Coronal / Sagittal`，同时记录分割管段总长度
       `Trachea_Axial_Length_mm`，用于量化并剥离旧三维球形度对扫描视野长度的混杂 (Fix §3.9)；
  3. 100% 连续原始 HU 肺气肿与密度指标补齐 (Fix V5)：
     - 对缺失原始连续 HU 肺气肿/Perc15 的病例直接回读原始未离散化连续 HU NIfTI 补算，
       使 `orig_hu::Lung_Perc15_HU`、`orig_hu::Lung_LAA950_pct` 及上/下肺叶连续 HU `LAA-950%`
       达到真正连续 HU 测定，彻底弃用 25-HU 离散图上的 `norm::Lung_Perc15_HU`；
  4. 逐患者 DICOM 采集参数（原始层厚、重建核类别 Sharp vs Standard/Soft、管电压、管电流、厂商）
     与可复现原始 `.dcm` 切片头关联审计构建器 (`--rebuild-dicom-audit`，Fix §3.8)。
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import ndimage
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recalibrate_declared_and_bar_2088 import _resolve_raw_ct  # noqa: E402
from run_icd_high_auc_phenotyping import load_or_build_dataset  # noqa: E402

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

VERIF_DIR = Path(r"E:\DICOM\verification_2026_12")
OUT_CLEAN_CSV = VERIF_DIR / "clean_anatomical_and_continuous_hu_1589.csv"
AUDIT_2088_CSV = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\patient_id_dicom_linkage_audit_2088.csv")

LOBE_MAP = {
    "lung_upper_lobe_left": "LLU",
    "lung_lower_lobe_left": "LLL",
    "lung_upper_lobe_right": "RUL",
    "lung_middle_lobe_right": "RML",
    "lung_lower_lobe_right": "RLL",
}

SHARP_KERNEL_TOKENS = ("BONE", "B70", "B60", "B80", "B50", "BI57", "BI64", "BL57", "BL64", "LUNG", "FC5", "FC8", "YB", "YC", "YD", "L", "SHARP")


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def _classify_kernel(k_str: str) -> str:
    ku = str(k_str or "").strip().upper()
    if not ku or ku in ("NAN", "NONE"):
        return "Unknown"
    if ku == "D" or any(tok in ku for tok in SHARP_KERNEL_TOKENS):
        return "Sharp_Lung_Bone"
    return "Standard_Soft"


def _read_scan_params(nifti_pdir: Path) -> dict:
    out = {
        "raw_slice_thickness_mm": np.nan,
        "raw_inplane_spacing_mm": np.nan,
        "recon_kernel": "",
        "kernel_group": "Unknown",
        "kvp": np.nan,
        "tube_current_ma": np.nan,
        "manufacturer": "",
        "study_date_dcm": "",
    }
    jfiles = list(nifti_pdir.glob("*_dicom_info.json"))
    if not jfiles:
        return out
    try:
        info = json.loads(jfiles[0].read_text(encoding="utf-8", errors="ignore"))
        series_list = info.get("Series") or []
        norm_meta = info.get("Normalization") or {}
        src_sf = str(norm_meta.get("source_series_folder") or "").strip()
        chosen = None
        if src_sf:
            for s in series_list:
                if str(s.get("SeriesFolder") or "").strip() == src_sf:
                    chosen = s
                    break
        if chosen is None:
            for s in series_list:
                if s.get("SelectedForNormalization"):
                    chosen = s
                    break
        if chosen is None and series_list:
            chosen = max(series_list, key=lambda x: int(x.get("Instances") or 0))
        if chosen:
            ser_sub = chosen.get("Series") if isinstance(chosen.get("Series"), dict) else {}
            img_info = chosen.get("Image") if isinstance(chosen.get("Image"), dict) else {}
            acq_info = chosen.get("Acquisition") if isinstance(chosen.get("Acquisition"), dict) else {}
            eq_info = chosen.get("Equipment") if isinstance(chosen.get("Equipment"), dict) else {}
            st_info = chosen.get("Study") if isinstance(chosen.get("Study"), dict) else {}

            st = ser_sub.get("SliceThickness") or img_info.get("SliceThickness") or acq_info.get("SliceThickness")
            if st not in (None, ""):
                try:
                    out["raw_slice_thickness_mm"] = float(st)
                except Exception:
                    pass
            ps = ser_sub.get("PixelSpacing") or img_info.get("PixelSpacing")
            if isinstance(ps, (list, tuple)) and len(ps) >= 1:
                try:
                    out["raw_inplane_spacing_mm"] = float(ps[0])
                except Exception:
                    pass
            kern = ser_sub.get("ConvolutionKernel") or acq_info.get("ConvolutionKernel") or img_info.get("ConvolutionKernel") or ""
            if isinstance(kern, list):
                kern = "/".join(str(x) for x in kern)
            out["recon_kernel"] = str(kern).strip()
            out["kernel_group"] = _classify_kernel(out["recon_kernel"])
            kvp_v = ser_sub.get("KVP") or acq_info.get("KVP")
            if kvp_v not in (None, ""):
                try:
                    out["kvp"] = float(kvp_v)
                except Exception:
                    pass
            ma = ser_sub.get("XRayTubeCurrent") or acq_info.get("XRayTubeCurrent") or acq_info.get("TubeCurrent")
            if ma not in (None, ""):
                try:
                    out["tube_current_ma"] = float(ma)
                except Exception:
                    pass
            mfg = ser_sub.get("Manufacturer") or eq_info.get("Manufacturer") or ""
            out["manufacturer"] = str(mfg).strip()
            out["study_date_dcm"] = str(st_info.get("StudyDate") or "").strip()
    except Exception:
        pass
    return out


def _load_mask_preferring_norm(norm_mdir: Path, orig_mdir: Path, name: str) -> sitk.Image | None:
    p1 = norm_mdir / f"{name}.nii.gz"
    if p1.is_file():
        return sitk.ReadImage(str(p1))
    p2 = orig_mdir / f"{name}.nii.gz"
    if p2.is_file():
        return sitk.ReadImage(str(p2))
    return None


def _compute_trachea_cross_section(tr_img: sitk.Image) -> dict:
    """
    True cross-sectional saber-sheath tracheal index (Coronal / Sagittal width)
    at 15–25 mm superior to the anatomical carina (Ciccarese et al., Eur J Radiol 2014).
    Note: TotalSegmentator's `trachea` class includes the proximal left & right mainstem
    bronchi below the carina; we first detect the anatomical carina bifurcation (`z_carina`)
    scanning superior-to-inferior (where the single lumen splits into >=2 components >=20 mm²
    or widens horizontally >1.35× the upper tracheal shaft coronal width), then measure
    15–25 mm superior to `z_carina`.
    """
    res = {
        "Trachea_CrossSec_Index": np.nan,
        "Trachea_Coronal_mm": np.nan,
        "Trachea_Sagittal_mm": np.nan,
        "Trachea_Axial_Length_mm": np.nan,
    }
    arr = sitk.GetArrayFromImage(tr_img) > 0  # [z, y, x]
    zs = np.flatnonzero(np.any(arr, axis=(1, 2)))
    if len(zs) < 8:
        return res
    dx, dy, dz = [float(s) for s in tr_img.GetSpacing()]
    res["Trachea_Axial_Length_mm"] = float((zs[-1] - zs[0] + 1) * dz)

    # Order axial indices from superior (neck/thoracic inlet) to inferior (carina/mainstem bronchi)
    z_world_0 = tr_img.TransformIndexToPhysicalPoint((0, 0, int(zs[0])))[2]
    z_world_1 = tr_img.TransformIndexToPhysicalPoint((0, 0, int(zs[-1])))[2]
    sup_is_high_idx = z_world_1 >= z_world_0
    z_sup_to_inf = zs[::-1] if sup_is_high_idx else zs

    # Reference coronal caliber in upper intrathoracic tracheal shaft (top 15%-45% of mask)
    u0 = int(0.15 * len(z_sup_to_inf))
    u1 = max(u0 + 3, int(0.45 * len(z_sup_to_inf)))
    upper_cor = []
    for z in z_sup_to_inf[u0:u1]:
        yy, xx = np.nonzero(arr[z])
        if len(xx) >= 10:
            upper_cor.append(float((xx.max() - xx.min() + 1) * dx))
    med_upper_cor = float(np.median(upper_cor)) if upper_cor else 18.0

    # Detect anatomical carina bifurcation scanning superior -> inferior
    z_carina = int(z_sup_to_inf[-1])
    for z in z_sup_to_inf[u0:]:
        sl = arr[z]
        lab, nc = ndimage.label(sl)
        big_comp = sum((float((lab == c).sum()) * dx * dy) >= 20.0 for c in range(1, nc + 1))
        yy, xx = np.nonzero(sl)
        cor_span = float((xx.max() - xx.min() + 1) * dx) if len(xx) else 0.0
        if big_comp >= 2 or cor_span > 1.35 * med_upper_cor:
            z_carina = int(z)
            break

    target_slices = []
    for z in z_sup_to_inf:
        is_superior = (z > z_carina) if sup_is_high_idx else (z < z_carina)
        if not is_superior:
            continue
        dist_above_carina_mm = abs(int(z) - z_carina) * dz
        if 15.0 <= dist_above_carina_mm <= 25.0:
            target_slices.append(int(z))
    if not target_slices:
        # Fallback if suprasternal coverage above carina < 20 mm: middle third above carina
        above_z = [int(z) for z in z_sup_to_inf if ((z > z_carina) if sup_is_high_idx else (z < z_carina))]
        if len(above_z) >= 3:
            lo_i = len(above_z) // 3
            hi_i = max(lo_i + 1, 2 * len(above_z) // 3)
            target_slices = above_z[lo_i:hi_i]

    cor_list, sag_list, ti_list = [], [], []
    for z in target_slices:
        sl = arr[z]
        lab, n = ndimage.label(sl)
        if n > 1:
            counts = np.bincount(lab.ravel())
            counts[0] = 0
            sl = lab == int(np.argmax(counts))
        yy, xx = np.nonzero(sl)
        if len(yy) < 6:
            continue
        cor_mm = float((xx.max() - xx.min() + 1) * dx)
        sag_mm = float((yy.max() - yy.min() + 1) * dy)
        if sag_mm > 4.0 and cor_mm > 4.0:
            cor_list.append(cor_mm)
            sag_list.append(sag_mm)
            ti_list.append(cor_mm / sag_mm)

    if ti_list:
        res["Trachea_CrossSec_Index"] = float(np.median(ti_list))
        res["Trachea_Coronal_mm"] = float(np.median(cor_list))
        res["Trachea_Sagittal_mm"] = float(np.median(sag_list))
    return res


def _compute_wells_pa_ao_bifurcation(pa_img: sitk.Image, ao_img: sitk.Image) -> dict:
    """
    Wells-style cross-sectional Main Pulmonary Artery to Ascending Aorta diameter ratio:
    On co-planar axial slices across the central main PA trunk, separate anterior Ascending Aorta
    from posterior Descending Aorta via 2D connected components, and measure maximum inscribed
    vessel diameter (2 * max 2D EDT in mm) of Main PA and Ascending Aorta.
    Completely invariant to inferior abdominal aorta cropping (A7)!
    """
    res = {
        "PA_Inscribed_Diam_mm": np.nan,
        "AscAo_Inscribed_Diam_mm": np.nan,
        "PA_AscAo_Diam_Ratio": np.nan,
    }
    if ao_img.GetSize() != pa_img.GetSize():
        ao_img = sitk.Resample(ao_img, pa_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, ao_img.GetPixelID())

    pa_arr = sitk.GetArrayFromImage(pa_img) > 0
    ao_arr = sitk.GetArrayFromImage(ao_img) > 0
    dx, dy, _ = [float(s) for s in pa_img.GetSpacing()]

    both_z = np.flatnonzero(np.any(pa_arr, axis=(1, 2)) & np.any(ao_arr, axis=(1, 2)))
    if len(both_z) < 3:
        return res

    # Focus on central 20%-80% of overlapping PA-Ao slices (main PA trunk & bifurcation level)
    i0 = int(0.20 * len(both_z))
    i1 = max(i0 + 1, int(0.80 * len(both_z)))
    cand_z = both_z[i0:i1]

    # Determine anterior direction in world coordinates (LPS: anterior is smaller Y physical coordinate)
    p_y0 = pa_img.TransformIndexToPhysicalPoint((0, 0, int(cand_z[0])))[1]
    p_y10 = pa_img.TransformIndexToPhysicalPoint((0, 10, int(cand_z[0])))[1]
    anterior_is_smaller_y_idx = p_y0 < p_y10

    pa_diams, ao_diams = [], []
    for z in cand_z:
        pa_sl = pa_arr[z]
        ao_sl = ao_arr[z]
        if pa_sl.sum() < 25 or ao_sl.sum() < 25:
            continue

        # Isolate Ascending Aorta (anterior-most substantial component >= 50 mm²)
        lab, n_comp = ndimage.label(ao_sl)
        best_comp = None
        best_ant_score = None
        for cid in range(1, n_comp + 1):
            cmask = lab == cid
            area_mm2 = float(cmask.sum()) * dx * dy
            if area_mm2 < 50.0:
                continue
            cy = float(np.mean(np.nonzero(cmask)[0]))
            ant_score = cy if anterior_is_smaller_y_idx else -cy
            if best_ant_score is None or ant_score < best_ant_score:
                best_ant_score = ant_score
                best_comp = cmask
        if best_comp is None:
            continue

        edt_pa = ndimage.distance_transform_edt(pa_sl, sampling=(dy, dx))
        edt_ao = ndimage.distance_transform_edt(best_comp, sampling=(dy, dx))
        d_pa = 2.0 * float(edt_pa.max())
        d_ao = 2.0 * float(edt_ao.max())
        if d_pa > 8.0 and d_ao > 12.0:
            pa_diams.append(d_pa)
            ao_diams.append(d_ao)

    if pa_diams and ao_diams:
        # 75th percentile across main PA trunk slices captures main PA bifurcation caliber cleanly
        pa_d = float(np.percentile(pa_diams, 75))
        ao_d = float(np.median(ao_diams))
        res["PA_Inscribed_Diam_mm"] = pa_d
        res["AscAo_Inscribed_Diam_mm"] = ao_d
        res["PA_AscAo_Diam_Ratio"] = float(pa_d / ao_d) if ao_d > 0 else np.nan
    return res


def _compute_raw_continuous_hu_emphysema(nifti_pdir: Path, cohort: str, patient: str, orig_mdir: Path, norm_mdir: Path) -> dict:
    """Recompute true continuous-HU whole-lung and 5-lobe Perc15 & LAA-950% directly from raw NIfTI."""
    out = {}
    raw_path = _resolve_raw_ct(nifti_pdir, cohort, patient)
    if raw_path is None or not raw_path.is_file():
        return out
    raw_ct = sitk.ReadImage(str(raw_path))
    ct_arr = sitk.GetArrayFromImage(raw_ct)
    full_lung = np.zeros_like(ct_arr, dtype=bool)
    for mname, key in LOBE_MAP.items():
        m_img = _load_mask_preferring_norm(orig_mdir, norm_mdir, mname)
        if m_img is None:
            continue
        if m_img.GetSize() != raw_ct.GetSize() or not np.allclose(m_img.GetSpacing(), raw_ct.GetSpacing(), rtol=1e-3):
            m_img = sitk.Resample(m_img, raw_ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, m_img.GetPixelID())
        lobe = sitk.GetArrayFromImage(m_img) > 0
        if not lobe.any():
            continue
        hu = ct_arr[lobe]
        out[f"orig_hu::Lobe_{key}_LAA950_pct"] = float(np.mean(hu < -950.0) * 100.0)
        out[f"orig_hu::Lobe_{key}_Perc15_HU"] = float(np.percentile(hu, 15))
        full_lung |= lobe
    if full_lung.any():
        hu_all = ct_arr[full_lung]
        out["orig_hu::Lung_LAA950_pct"] = float(np.mean(hu_all < -950.0) * 100.0)
        out["orig_hu::Lung_Perc15_HU"] = float(np.percentile(hu_all, 15))
    return out


def _worker_job(job: tuple[str, str, bool, bool]) -> dict:
    cohort, patient, need_raw_hu, trachea_dicom_only = job
    nifti_pdir = Path(rf"E:\DICOM\{cohort}-nifti\{patient}")
    norm_mdir = Path(rf"E:\DICOM\{cohort}-seg-normalized\{patient}_masks")
    orig_mdir = Path(rf"E:\DICOM\{cohort}-seg\{patient}_masks")

    row: dict[str, object] = {"cohort": cohort, "patient_folder": patient}
    row.update(_read_scan_params(nifti_pdir))

    try:
        tr_img = _load_mask_preferring_norm(norm_mdir, orig_mdir, "trachea")
        if tr_img is not None:
            row.update(_compute_trachea_cross_section(tr_img))
    except Exception as exc:
        row["trachea_err"] = str(exc)

    if trachea_dicom_only:
        return row

    try:
        pa_img = _load_mask_preferring_norm(norm_mdir, orig_mdir, "pulmonary_artery")
        ao_img = _load_mask_preferring_norm(norm_mdir, orig_mdir, "aorta")
        if pa_img is not None and ao_img is not None:
            row.update(_compute_wells_pa_ao_bifurcation(pa_img, ao_img))
    except Exception as exc:
        row["pa_ao_err"] = str(exc)

    if need_raw_hu:
        try:
            row.update(_compute_raw_continuous_hu_emphysema(nifti_pdir, cohort, patient, orig_mdir, norm_mdir))
        except Exception as exc:
            row["raw_hu_err"] = str(exc)

    return row


def build_dicom_header_linkage_audit_2088(out_csv: Path = AUDIT_2088_CSV) -> pd.DataFrame:
    """
    Reproducible builder for patient_id_dicom_linkage_audit_2088.csv directly from raw .dcm slice headers
    (skipping DICOMDIR) across all 4 cohorts (Fix Reviewer §3.8).
    """
    import pydicom

    oth = pd.read_excel(r"E:\DICOM\results\other-info.xlsx")
    oth["nid"] = oth["患者id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.lstrip("0")
    oth_u = oth.drop_duplicates("nid").set_index("nid")

    rows = []
    for coh in ("2026-01", "2026-02", "2026-04", "2026-05"):
        raw_root = Path(rf"E:\DICOM\{coh}")
        nifti_root = Path(rf"E:\DICOM\{coh}-nifti")
        if not nifti_root.is_dir():
            continue
        for pdir in sorted(nifti_root.iterdir()):
            if not pdir.is_dir():
                continue
            pname = pdir.name
            raw_pdir = raw_root / pname
            dcm_pid, dcm_date, dcm_sex, dcm_age = "", "", "", ""
            if raw_pdir.is_dir():
                for root_d, _, files in os.walk(raw_pdir):
                    found = False
                    for fn in files:
                        if fn.upper() == "DICOMDIR":
                            continue
                        fp = os.path.join(root_d, fn)
                        try:
                            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
                            if "PatientID" in ds or "StudyDate" in ds:
                                dcm_pid = str(getattr(ds, "PatientID", "")).strip().lstrip("0")
                                dcm_date = str(getattr(ds, "StudyDate", "")).strip()
                                dcm_sex = str(getattr(ds, "PatientSex", "")).strip()
                                dcm_age = str(getattr(ds, "PatientAge", "")).strip()
                                found = True
                                break
                        except Exception:
                            continue
                    if found:
                        break
            folder_date = pname.split("_")[0] if "_" in pname else ""
            adm_dt = oth_u.loc[dcm_pid, "入院日期"] if dcm_pid in oth_u.index else np.nan
            rep_dt = oth_u.loc[dcm_pid, "检查信息-肺CT-检查报告时间"] if dcm_pid in oth_u.index else np.nan
            rows.append({
                "cohort": coh,
                "patient_folder": pname,
                "folder_date": folder_date,
                "dcm_pid": dcm_pid,
                "dcm_date": dcm_date,
                "dcm_sex": dcm_sex,
                "dcm_age": dcm_age,
                "nid": dcm_pid if dcm_pid in oth_u.index else "",
                "adm_dt": adm_dt,
                "ct_rep_dt": rep_dt,
            })
    df_aud = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_aud.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df_aud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rebuild-dicom-audit", action="store_true", help="Re-scan raw .dcm headers to rebuild 2,088 audit CSV")
    ap.add_argument("--update-trachea-and-dicom", action="store_true", help="Fast update of carina-referenced trachea TI & DICOM kernel cols on existing CSV")
    args = ap.parse_args()

    if args.rebuild_dicom_audit:
        print("[0] Rebuilding raw .dcm slice header linkage audit across 2,088 folders...", flush=True)
        build_dicom_header_linkage_audit_2088()

    t0 = time.time()
    data = load_or_build_dataset()
    meta = data["meta"]
    X_df = data["X_df"]

    sub_mask = meta["cohort"].isin(["2026-05", "2026-02", "2026-01"]).to_numpy(bool)
    sub_meta = meta.loc[sub_mask].reset_index(drop=True)
    sub_X = X_df.loc[sub_mask].reset_index(drop=True)

    fast_only = bool(args.update_trachea_and_dicom and OUT_CLEAN_CSV.is_file())
    jobs = []
    for i in range(len(sub_meta)):
        coh = str(sub_meta.loc[i, "cohort"])
        pf = str(sub_meta.loc[i, "patient_folder"])
        miss_hu = pd.isna(sub_X.loc[i, "orig_hu::Lung_Perc15_HU"]) or pd.isna(sub_X.loc[i, "orig_hu::Lung_LAA950_pct"])
        jobs.append((coh, pf, bool(miss_hu), fast_only))

    n_need_raw = sum(1 for _, _, m, _ in jobs if m)
    print(f"Computing clean cross-sectional & continuous-HU metrics for {len(jobs)} CTs (fast_update={fast_only}, raw CT backfill needed: {n_need_raw})...", flush=True)

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_worker) as pool:
        res_rows = list(pool.map(_worker_job, jobs, chunksize=16))

    new_df = pd.DataFrame(res_rows)
    if fast_only:
        res_df = pd.read_csv(OUT_CLEAN_CSV, low_memory=False)
        upd_cols = [c for c in new_df.columns if c not in ("cohort", "patient_folder")]
        new_idx = new_df.set_index("patient_folder")
        for c in upd_cols:
            res_df[c] = res_df["patient_folder"].map(new_idx[c])
    else:
        res_df = new_df

    # Merge existing continuous-HU columns and backfill the newly computed missing rows seamlessly
    hu_cols = [
        "orig_hu::Lung_Perc15_HU",
        "orig_hu::Lung_LAA950_pct",
        "orig_hu::Lobe_RUL_LAA950_pct",
        "orig_hu::Lobe_LLU_LAA950_pct",
        "orig_hu::Lobe_RLL_LAA950_pct",
        "orig_hu::Lobe_LLL_LAA950_pct",
    ]
    for c in hu_cols:
        base_s = pd.to_numeric(sub_X[c], errors="coerce") if c in sub_X.columns else pd.Series(np.nan, index=res_df.index)
        if c in res_df.columns:
            res_df[c] = pd.to_numeric(res_df[c], errors="coerce").combine_first(base_s)
        else:
            res_df[c] = base_s

    # Upper-to-Lower Lobe Continuous-HU Emphysema Gradient (clean biophysical marker for COPD vs Bronchiectasis!)
    up_laa = 0.5 * (res_df["orig_hu::Lobe_RUL_LAA950_pct"] + res_df["orig_hu::Lobe_LLU_LAA950_pct"])
    lo_laa = 0.5 * (res_df["orig_hu::Lobe_RLL_LAA950_pct"] + res_df["orig_hu::Lobe_LLL_LAA950_pct"])
    res_df["orig_hu::Upper_minus_Lower_LAA950_pct"] = up_laa - lo_laa

    OUT_CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_CLEAN_CSV, index=False, encoding="utf-8-sig")

    # Diagnostic verification report
    from scipy.stats import spearmanr
    old_sph = pd.to_numeric(sub_X["norm_rad::trachea::original_shape_Sphericity"], errors="coerce")
    valid_t = old_sph.notna() & res_df["Trachea_Axial_Length_mm"].notna() & res_df["Trachea_CrossSec_Index"].notna()
    rho_sph_len, p_sph_len = spearmanr(old_sph[valid_t], res_df.loc[valid_t, "Trachea_Axial_Length_mm"])
    rho_ti_len, p_ti_len = spearmanr(res_df.loc[valid_t, "Trachea_CrossSec_Index"], res_df.loc[valid_t, "Trachea_Axial_Length_mm"])
    rho_sph_ti, _ = spearmanr(old_sph[valid_t], res_df.loc[valid_t, "Trachea_CrossSec_Index"])

    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved -> {OUT_CLEAN_CSV}")
    print(f"  Continuous-HU Lung_Perc15_HU coverage: {res_df['orig_hu::Lung_Perc15_HU'].notna().sum()}/{len(res_df)} "
          f"(nunique={res_df['orig_hu::Lung_Perc15_HU'].nunique()}, median={res_df['orig_hu::Lung_Perc15_HU'].median():.1f} HU)")
    print(f"  Wells PA_AscAo_Diam_Ratio coverage   : {res_df['PA_AscAo_Diam_Ratio'].notna().sum()}/{len(res_df)} "
          f"(median PA={res_df['PA_Inscribed_Diam_mm'].median():.1f} mm, AscAo={res_df['AscAo_Inscribed_Diam_mm'].median():.1f} mm, "
          f"ratio={res_df['PA_AscAo_Diam_Ratio'].median():.3f})")
    print(f"  Trachea_CrossSec_Index coverage      : {res_df['Trachea_CrossSec_Index'].notna().sum()}/{len(res_df)} "
          f"(median TI={res_df['Trachea_CrossSec_Index'].median():.3f}, saber-sheath <0.67 = {(res_df['Trachea_CrossSec_Index']<0.67).mean()*100:.1f}%)")
    print(f"  [Reviewer §3.9 Audit] Old 3D Sphericity vs Segment Length: rho={rho_sph_len:.3f} (P={p_sph_len:.2e})")
    print(f"  [Reviewer §3.9 Audit] True CrossSec TI vs Segment Length : rho={rho_ti_len:.3f} (P={p_ti_len:.2e}) | TI vs old Sphericity rho={rho_sph_ti:.3f}")
    print(f"  Kernel groups: {res_df['kernel_group'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
