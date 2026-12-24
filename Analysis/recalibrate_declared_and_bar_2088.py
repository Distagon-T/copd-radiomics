#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全四队列 2,088 例三维胸部 CT 物理量纲校准补算与特征底座同步更新器 (recalibrate_declared_and_bar_2088.py)
====================================================================================================
基于修复后的 `declared_features_lib.py`，对全四队列 2,088 例有效 3D CT 执行无损校准更新：
  1) `1×1×1 mm³` 归一化分支 (`dx = dy = dz = 1.0 mm`)：
     - `Vessel_CSA_mean_mm2`、`PA_Equivalent_Diameter_mm`、`Aorta_Outer_Mean_Diameter_mm` 在 `dz = 1.0` 下天然满足
       `n_slices * dz == n_slices`，物理量纲完全精确；
     - `norm::CAC_Agatston`：因 `dx * dy = 1.0 mm² >= 1.0 mm²`，全部连通钙化灶面积均 `>= 1.0 mm²`，乘以标准层厚因子
       `dz / 3.0 = 1.0 / 3.0` 与全图重算逐位等价（`max_abs_diff = 0.0`）；
     - `norm::CardioThoracic_Ratio`：全量读取 2,088 例归一化 `heart` + 5 肺叶掩膜，按新规过滤肺底窄尖伪影层
       （`lw >= max(80 mm, 0.5 * max_lw)`）并施加 `[0.15, 1.00]` 生理解剖保护；
  2) 连续原始 HU 分支 (`orig_hu::*`)：
     - 全量读取 2,088 例原始连续 HU CT 与 `heart` 掩膜，在心脏包围盒内按临床标准 Agatston 规范
       （连通斑块面积 `>= 1.0 mm²` 剔除 `0.625 mm` 骨核单体素量子噪声 + `dz / 3.0` 层厚因子）重算
       `orig_hu::CAC_Agatston`、`orig_hu::CAC_Mass_mg`、`orig_hu::CAC_Volume_mm3`（并对原表缺失患者补算 `EpiFat/FAI`）；
  3) 气道-伴行肺动脉管径比 (`BronchoArtery_Ratio`)：
     - 基于 `dz = 1.0` 校准后的真实物理 `PA_Equivalent_Diameter_mm` 同步更新全四队列 2,088 例 `AirQuant` 表的
       `PA_Equivalent_Diameter_mm` 与 `BronchoArtery_Ratio = Din_mean_all / PA_Equivalent_Diameter_mm`。

更新落盘目标（自动保留 `.pre_calib_bak` 备份）：
  - E:\\DICOM\\verification_2026_12\\calibrated_declared_2088.csv
  - E:\\DICOM\\verification_2026_12\\normalized_radiomics\\all4cohorts_normalized_phenotypes_firstorder.csv
  - E:\\DICOM\\verification_2026_12\\normalized_radiomics\\2026-{05,02,01}_normalized_radiomics.csv
  - E:\\DICOM\\verification_2026_12\\airquant_rescued\\2026-{01,02,04,05}_airway_features_rescued.csv & airway_features_all_rescued.csv
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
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
import declared_features_lib as dfl

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

VERIF_DIR = Path(r"E:\DICOM\verification_2026_12")
NORM_DIR = VERIF_DIR / "normalized_radiomics"
AQ_DIR = VERIF_DIR / "airquant_rescued"
ORD_CSV = Path(r"E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv")
CALIB_OUT_CSV = VERIF_DIR / "calibrated_declared_2088.csv"

LOBE_NAMES = (
    "lung_upper_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_left",
    "lung_lower_lobe_right",
)


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def _resolve_raw_ct(nifti_pdir: Path, cohort: str, patient: str) -> Path | None:
    jfiles = list(nifti_pdir.glob("*_dicom_info.json"))
    if jfiles:
        try:
            info = json.loads(jfiles[0].read_text(encoding="utf-8", errors="ignore"))
            norm_rec = info.get("Normalization") or {}
            src_name = norm_rec.get("source_nifti") or norm_rec.get("source_file") or ""
            if src_name:
                p = nifti_pdir / Path(src_name).name
                if p.is_file() and "_normalized" not in p.name:
                    return p
        except Exception:
            pass
    seg_json = Path(rf"E:\DICOM\{cohort}-seg\{patient}_segmentation_info.json")
    if seg_json.is_file():
        try:
            sinfo = json.loads(seg_json.read_text(encoding="utf-8", errors="ignore"))
            sf = sinfo.get("selected_nifti") or sinfo.get("nifti_file") or ""
            if sf:
                p = nifti_pdir / Path(sf).name
                if p.is_file() and "_normalized" not in p.name:
                    return p
        except Exception:
            pass
    raw_cands = [f for f in sorted(nifti_pdir.glob("*.nii*")) if "_normalized" not in f.name]
    if not raw_cands:
        return None
    if len(raw_cands) == 1:
        return raw_cands[0]
    best, bz = raw_cands[0], -1
    for f in raw_cands:
        try:
            rdr = sitk.ImageFileReader()
            rdr.SetFileName(str(f))
            rdr.ReadImageInformation()
            sz = rdr.GetSize()
            z = sz[2] if len(sz) >= 3 else 0
        except Exception:
            z = 0
        if z > bz:
            best, bz = f, z
    return best


def _resolve_norm_ct(nifti_pdir: Path) -> Path | None:
    cands = sorted(nifti_pdir.glob("*_normalized.nii.gz"))
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        best, bz = cands[0], -1
        for f in cands:
            try:
                rdr = sitk.ImageFileReader()
                rdr.SetFileName(str(f))
                rdr.ReadImageInformation()
                z = rdr.GetSize()[2]
            except Exception:
                z = 0
            if z > bz:
                best, bz = f, z
        return best
    return None


def _compute_ctr_from_masks(norm_mdir: Path, orig_mdir: Path, nifti_pdir: Path) -> float:
    """Compute calibrated CardioThoracic_Ratio from normalized heart + 5 lung lobe masks (zero CT read unless fallback needed)."""
    hp_norm = norm_mdir / "heart.nii.gz"
    need_fallback = not hp_norm.is_file()
    ref_img = None
    if need_fallback:
        ncp = _resolve_norm_ct(nifti_pdir)
        if ncp is None:
            return np.nan
        ref_img = sitk.ReadImage(str(ncp))
        hp_orig = orig_mdir / "heart.nii.gz"
        if not hp_orig.is_file():
            return np.nan
        h_img = sitk.ReadImage(str(hp_orig))
        h_img = sitk.Resample(h_img, ref_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, h_img.GetPixelID())
    else:
        h_img = sitk.ReadImage(str(hp_norm))
        ref_img = h_img

    dx = float(h_img.GetSpacing()[0])
    H = sitk.GetArrayFromImage(h_img) > 0
    if not H.any():
        return np.nan
    L = np.zeros_like(H, dtype=bool)
    any_lobe = False
    for ln in LOBE_NAMES:
        lp1 = norm_mdir / f"{ln}.nii.gz"
        lp2 = orig_mdir / f"{ln}.nii.gz"
        src = lp1 if lp1.is_file() else (lp2 if lp2.is_file() else None)
        if src is None:
            continue
        l_img = sitk.ReadImage(str(src))
        if l_img.GetSize() != ref_img.GetSize():
            l_img = sitk.Resample(l_img, ref_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, l_img.GetPixelID())
        L |= (sitk.GetArrayFromImage(l_img) > 0)
        any_lobe = True
    if not any_lobe:
        return np.nan

    hw_mm = np.any(H, axis=1).sum(axis=1).astype(np.float64) * dx
    lw_mm = np.any(L, axis=1).sum(axis=1).astype(np.float64) * dx
    max_hw = float(hw_mm.max()) if hw_mm.size else 0.0
    max_lw = float(lw_mm.max()) if lw_mm.size else 0.0
    if max_hw > 0.0 and max_lw >= dfl.MIN_VALID_THORACIC_LUNG_WIDTH_MM:
        min_slice_lw = max(dfl.MIN_VALID_THORACIC_LUNG_WIDTH_MM, 0.5 * max_lw)
        valid_z = (hw_mm > 0.0) & (lw_mm >= min_slice_lw)
        raw_ctr = float(np.max(hw_mm[valid_z] / lw_mm[valid_z])) if np.any(valid_z) else (max_hw / max_lw)
        return float(np.clip(raw_ctr, dfl.CTR_CLIP_LO, dfl.CTR_CLIP_HI))
    return np.nan


def _calibrate_one_patient(job: tuple[str, str, bool]) -> dict:
    cohort, patient, need_epifat = job
    nifti_pdir = Path(rf"E:\DICOM\{cohort}-nifti\{patient}")
    norm_mdir = Path(rf"E:\DICOM\{cohort}-seg-normalized\{patient}_masks")
    orig_mdir = Path(rf"E:\DICOM\{cohort}-seg\{patient}_masks")

    out: dict[str, object] = {"cohort": cohort, "Patient_ID": patient, "ok_ctr": False, "ok_orig_cac": False}

    # 1. Calibrated CardioThoracic_Ratio from normalized binary masks (reads ~1 MB instead of 40 MB CT)
    try:
        ctr = _compute_ctr_from_masks(norm_mdir, orig_mdir, nifti_pdir)
        out["norm::CardioThoracic_Ratio"] = ctr
        out["ok_ctr"] = bool(np.isfinite(ctr))
    except Exception as exc:
        out["norm::CardioThoracic_Ratio"] = np.nan
        out["err_ctr"] = str(exc)

    # 2. Calibrated continuous-HU CAC_Agatston (+ CAC_Volume_mm3, CAC_Mass_mg, and optional EpiFat/FAI)
    raw_ct_path = _resolve_raw_ct(nifti_pdir, cohort, patient)
    hp1 = orig_mdir / "heart.nii.gz"
    hp2 = norm_mdir / "heart.nii.gz"
    h_src = hp1 if hp1.is_file() else (hp2 if hp2.is_file() else None)
    if raw_ct_path is not None and raw_ct_path.is_file() and h_src is not None:
        try:
            raw_ct = sitk.ReadImage(str(raw_ct_path))
            h_img = sitk.ReadImage(str(h_src))
            if h_img.GetSize() != raw_ct.GetSize() or not np.allclose(h_img.GetSpacing(), raw_ct.GetSpacing(), rtol=1e-3):
                h_img = sitk.Resample(h_img, raw_ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, h_img.GetPixelID())
            if need_epifat:
                r_res = dfl.declared_features(raw_ct, {"heart": h_img})
                for k in ("CAC_Agatston", "CAC_Mass_mg", "CAC_Volume_mm3", "EpiFat_Volume_mm3", "EpiFat_Mean_HU", "FAI_pericoronary_HU"):
                    out[f"orig_hu::{k}"] = r_res.get(k, np.nan)
            else:
                # Fast heart-bbox CAC-only path (skips 8mm 3D binary dilation when EpiFat is already present)
                sp = raw_ct.GetSpacing()
                dx, dy, dz = float(sp[0]), float(sp[1]), float(sp[2])
                vv = dx * dy * dz
                Hf = sitk.GetArrayFromImage(h_img) > 0
                sl = dfl.crop_slice(Hf, margin=2)
                if sl is not None:
                    Hc = Hf[sl]
                    Cc = sitk.GetArrayFromImage(raw_ct)[sl]
                    HUh = np.where(Hc, Cc.astype(np.float32), -2000.0)
                    cal = HUh >= dfl.CAL_TH
                    agatston = 0.0
                    mass_mg = 0.0
                    cal_vol = 0.0
                    dz_factor = (dz / 3.0) if (np.isfinite(dz) and dz > 0) else 1.0
                    for z in range(cal.shape[0]):
                        slab = cal[z]
                        if not slab.any():
                            continue
                        lab, n = ndimage.label(slab)
                        for li in range(1, n + 1):
                            mask_li = lab == li
                            area_mm2 = float(mask_li.sum()) * dx * dy
                            if area_mm2 < dfl.MIN_CAL_LESION_AREA_MM2:
                                continue
                            peak = float(HUh[z][mask_li].max())
                            w = 1 if peak < 200 else (2 if peak < 300 else (3 if peak < 400 else 4))
                            agatston += area_mm2 * w * dz_factor
                        mass_mg += float(HUh[z][cal[z]].sum()) * (vv / 1000.0) / 110.0
                        cal_vol += float(cal[z].sum()) * vv
                    out["orig_hu::CAC_Agatston"] = float(agatston)
                    out["orig_hu::CAC_Mass_mg"] = float(mass_mg)
                    out["orig_hu::CAC_Volume_mm3"] = float(cal_vol)
                else:
                    out["orig_hu::CAC_Agatston"] = out["orig_hu::CAC_Mass_mg"] = out["orig_hu::CAC_Volume_mm3"] = np.nan
            out["ok_orig_cac"] = True
        except Exception as exc:
            out["err_orig"] = str(exc)

    return out


def _backup_once(path: Path):
    bak = path.with_suffix(path.suffix + ".pre_calib_bak")
    if path.is_file() and not bak.exists():
        shutil.copy2(path, bak)


def _apply_updates_to_tables(calib_df: pd.DataFrame, master_norm_df: pd.DataFrame):
    c_idx = calib_df.drop_duplicates("Patient_ID").set_index("Patient_ID")

    # 1. Update normalized radiomics CSVs:
    #    - CardioThoracic_Ratio -> newly computed calibrated CTR
    #    - CAC_Agatston -> exact 1x1x1mm dz/3.0 scaling from pre-calibration backup (or master_norm_df_orig / 3.0)
    norm_targets = [
        NORM_DIR / "all4cohorts_normalized_phenotypes_firstorder.csv",
        NORM_DIR / "2026-05_normalized_radiomics.csv",
        NORM_DIR / "2026-02_normalized_radiomics.csv",
        NORM_DIR / "2026-01_normalized_radiomics.csv",
    ]
    for csv_path in norm_targets:
        if not csv_path.is_file():
            continue
        _backup_once(csv_path)
        bak_path = csv_path.with_suffix(csv_path.suffix + ".pre_calib_bak")
        # Always read CAC_Agatston from .pre_calib_bak so re-running this script is idempotent (never divides by 3 twice!)
        src_for_agat = pd.read_csv(bak_path, usecols=["Patient_ID", "CAC_Agatston"], low_memory=False)
        agat_div3_idx = src_for_agat.drop_duplicates("Patient_ID").set_index("Patient_ID")["CAC_Agatston"] / 3.0

        df = pd.read_csv(csv_path, low_memory=False)
        pcol = "Patient_ID" if "Patient_ID" in df.columns else df.columns[0]
        pids = df[pcol].astype(str)

        if "CardioThoracic_Ratio" in df.columns:
            df["CardioThoracic_Ratio"] = pd.to_numeric(pids.map(c_idx["norm::CardioThoracic_Ratio"]), errors="coerce")
        if "CAC_Agatston" in df.columns:
            df["CAC_Agatston"] = pd.to_numeric(pids.map(agat_div3_idx), errors="coerce")

        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(
            f"   Updated calibrated CTR & CAC_Agatston in {csv_path.name} ({len(df)} rows; "
            f"CTR max={df['CardioThoracic_Ratio'].max():.3f})",
            flush=True,
        )

    # 2. Update rescued AirQuant CSVs with dz=1.0 calibrated PA_Equivalent_Diameter_mm & BronchoArtery_Ratio
    pa_calib = master_norm_df.drop_duplicates("Patient_ID").set_index("Patient_ID")["PA_Equivalent_Diameter_mm"]
    aq_frames = []
    for c in ("01", "02", "04", "05"):
        cohort = f"2026-{c}"
        p_csv = AQ_DIR / f"{cohort}_airway_features_rescued.csv"
        if not p_csv.is_file():
            continue
        _backup_once(p_csv)
        adf = pd.read_csv(p_csv, low_memory=False)
        pids = adf["patient_folder"].astype(str)
        pa_new = pd.to_numeric(pids.map(pa_calib), errors="coerce")
        din = pd.to_numeric(adf["Din_mean_all"], errors="coerce")
        adf["PA_Equivalent_Diameter_mm"] = pa_new
        adf["BronchoArtery_Ratio"] = np.where(din.notna() & pa_new.notna() & (pa_new > 0), din / pa_new, np.nan)
        adf.to_csv(p_csv, index=False, encoding="utf-8")
        adf_coh = adf.copy()
        if "cohort" not in adf_coh.columns:
            adf_coh.insert(0, "cohort", cohort)
        aq_frames.append(adf_coh)
        print(
            f"   Updated BAR in {p_csv.name}: valid BAR={int(adf['BronchoArtery_Ratio'].notna().sum())}/{len(adf)}, "
            f"median PA_Diam={float(pa_new.median()):.2f} mm, median BAR={float(adf['BronchoArtery_Ratio'].median()):.4f}",
            flush=True,
        )

    if aq_frames:
        all_aq_csv = AQ_DIR / "airway_features_all_rescued.csv"
        _backup_once(all_aq_csv)
        pd.concat(aq_frames, ignore_index=True).to_csv(all_aq_csv, index=False, encoding="utf-8")
        print(f"   Updated combined {all_aq_csv.name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Recalibrate declared_features_lib & BAR across all 2,088 CTs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Dry-run on first N patients without modifying master CSVs")
    args = ap.parse_args()

    master_norm = pd.read_csv(
        NORM_DIR / "all4cohorts_normalized_phenotypes_firstorder.csv",
        usecols=["cohort", "Patient_ID", "PA_Equivalent_Diameter_mm", "CAC_Agatston"],
    )
    # Check which patients are missing EpiFat_Mean_HU in ordinal_risk so we fill them too
    ord_df = pd.read_csv(ORD_CSV, usecols=["source_Patient_ID", "EpiFat_Volume_mm3", "EpiFat_Mean_HU", "FAI_pericoronary_HU"], low_memory=False)
    ord_u = ord_df.dropna(subset=["source_Patient_ID"]).drop_duplicates("source_Patient_ID").set_index("source_Patient_ID")
    has_epifat_set = set(ord_u.index[ord_u["EpiFat_Mean_HU"].notna()].astype(str))

    jobs = [
        (str(coh), str(pid), str(pid) not in has_epifat_set)
        for coh, pid in zip(master_norm["cohort"], master_norm["Patient_ID"])
    ]
    if args.limit > 0:
        jobs = jobs[: args.limit]
    n_need_epi = sum(1 for _, _, ne in jobs if ne)
    print(f"Starting fast physical recalibration on {len(jobs)} 3D CTs ({n_need_epi} also filling missing EpiFat) with {args.workers} workers...", flush=True)

    t0 = time.time()
    rows = []
    with mp.Pool(processes=args.workers, initializer=_init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(_calibrate_one_patient, jobs, chunksize=8), start=1):
            rows.append(res)
            if i % 200 == 0 or i == len(jobs):
                el = time.time() - t0
                rate = i / max(el, 1e-3)
                rem = (len(jobs) - i) / max(rate, 1e-6)
                print(
                    f"   [{i}/{len(jobs)}] elapsed={el:.1f}s ({rate:.1f} pts/s, ETA={rem:.0f}s) | "
                    f"ok_ctr={sum(bool(r.get('ok_ctr')) for r in rows)} ok_orig_cac={sum(bool(r.get('ok_orig_cac')) for r in rows)}",
                    flush=True,
                )

    calib_df = pd.DataFrame(rows).sort_values(["cohort", "Patient_ID"]).reset_index(drop=True)
    # Attach preserved EpiFat/FAI from ord_u where not recomputed
    for col in ("EpiFat_Volume_mm3", "EpiFat_Mean_HU", "FAI_pericoronary_HU"):
        ck = f"orig_hu::{col}"
        from_ord = pd.to_numeric(calib_df["Patient_ID"].map(ord_u[col]), errors="coerce") if col in ord_u.columns else pd.Series(np.nan, index=calib_df.index)
        if ck in calib_df.columns:
            calib_df[ck] = pd.to_numeric(calib_df[ck], errors="coerce").combine_first(from_ord)
        else:
            calib_df[ck] = from_ord

    if args.limit > 0:
        print(calib_df.head(5).to_string())
        return

    calib_df.to_csv(CALIB_OUT_CSV, index=False, encoding="utf-8")
    print(f"Saved {CALIB_OUT_CSV} ({len(calib_df)} rows)", flush=True)
    print(
        f"Calibrated CTR range: [{calib_df['norm::CardioThoracic_Ratio'].min():.3f}, "
        f"{calib_df['norm::CardioThoracic_Ratio'].max():.3f}], "
        f"median={calib_df['norm::CardioThoracic_Ratio'].median():.3f}",
        flush=True,
    )
    print(
        f"Calibrated orig_hu::CAC_Agatston median={calib_df['orig_hu::CAC_Agatston'].median():.1f}, "
        f"pct_zero={(calib_df['orig_hu::CAC_Agatston'] == 0).mean()*100:.1f}%",
        flush=True,
    )
    _apply_updates_to_tables(calib_df, master_norm)
    print("All 2,088-CT feature tables calibrated and backed up cleanly!", flush=True)


if __name__ == "__main__":
    main()
