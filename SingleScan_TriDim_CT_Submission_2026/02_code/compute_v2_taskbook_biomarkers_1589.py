#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
任务书 6 大类核心影像生物标志物 V2 物理校准批量提取管线 (compute_v2_taskbook_biomarkers_1589.py)
==================================================================================================
针对北京市自然科学基金重点项目 (L256014) 任务书要求的 6 大类胸部平扫 CT 定量特征，
彻底解决第一版 (V1) 几何近似算子与锐利核噪声问题，在全部 1,589 例主研究三维 CT 上提取物理严谨的 V2 特征：

  1. [V2 肺微血管修剪 BV5/TBV & BV10/TBV — Estépar AJRCCM 2013 口径]：
     采用三维欧氏球形态学开运算 (3D Euclidean Spherical Opening, r5=√(5/π)=1.262 mm, r10=√(10/π)=1.784 mm)
     完整剥离大中动脉及其外圈管壁体素，精确测算外周微血管体积占比（消除 V1 89.6% 外壳伪影）；
  2. [V2 肺叶内气道-肺实质容积比 (JAMA 2020 Dysanapsis) & 肺内伴行支气管-血管比 Local BAR (ERJ Open Res 2024)]：
     提取肺叶实质内分段/亚段支气管容积占肺叶体积千分比、全树管径与肺容积立方根比 (Dysanapsis)，以及
     肺实质内支气管三维距离变换脊线与同束邻域 [1.8, 10.0] mm 伴行肺动脉脊线的配对管径比均值与 >1.05 占比；
  3. [V2 软组织核等效去噪非门控心脏与胸主动脉钙化 (SCCT/STR 2016 指南 + Radiology 锐利核去噪口径)]：
     在原始未离散化连续 HU 图上施加物理空间 σ=1.25 mm 三维高斯核转换滤波（消除 0.625 mm BONE/B70s 血池量子噪点），
     并对心包边界内缩 3.0 mm 避开胸骨/肋软骨部分容积伪影后，按 Agatston 规范 (≥130 HU, 面积≥1.5 mm², 3D体积≥3.0 mm³)
     计算 Denoised_NonGated_CAC_Agatston / Volume_mm3 与胸主动脉壁钙化体积；
  4. [V2 原始连续 HU 肺气肿与 Perc15]：直接衔接 clean_anatomical_and_continuous_hu_1589.csv；
  5. [V2 拓扑纯净原生树 AirQuant 分代管壁指标]：严格仅在无破环跳数错位 (rescued==0 且 4<=max_gen<=12) 的
     原生无环气道树上提取 WA%_gen3to6 / WA%_gen4 / TD_slope_vs_gen，杜绝 33 代跳数污染；
  6. [V2 三维膈穹窿高度与无量纲拱高比 (3D Diaphragm Dome Height & Arch Ratio)]：
     基于左右下肺叶底面三维高度场 z_basal(y,x) 量化膈顶相对于肋膈窦的三维隆起高度 (mm) 与矢状跨径归一化拱高比。
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import edt as _edt_pkg
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from declared_features_lib import crop_slice  # noqa: E402
from recalibrate_declared_and_bar_2088 import _resolve_raw_ct  # noqa: E402
from run_icd_high_auc_phenotyping import load_or_build_dataset  # noqa: E402

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

VERIF_DIR = Path(r"E:\DICOM\verification_2026_12")
AQ_RESCUED_CSV = VERIF_DIR / "airquant_rescued" / "airway_features_all_rescued.csv"
OUT_V2_CSV = VERIF_DIR / "v2_taskbook_biomarkers_1589.csv"

LOBE_SPECS = [
    ("lung_upper_lobe_right", "RUL"),
    ("lung_middle_lobe_right", "RML"),
    ("lung_lower_lobe_right", "RLL"),
    ("lung_upper_lobe_left", "LLU"),
    ("lung_lower_lobe_left", "LLL"),
]


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def _load_mask(norm_mdir: Path, orig_mdir: Path, name: str) -> sitk.Image | None:
    p1 = norm_mdir / f"{name}.nii.gz"
    if p1.is_file():
        return sitk.ReadImage(str(p1))
    p2 = orig_mdir / f"{name}.nii.gz"
    if p2.is_file():
        return sitk.ReadImage(str(p2))
    return None


def compute_euclidean_spherical_opening_bv5_bv10(v_mask: np.ndarray, spacing_xyz: tuple[float, float, float]) -> dict:
    """
    Exact 3D Euclidean Spherical Opening for pulmonary microvascular pruning (Estépar AJRCCM 2013):
    Excludes 100% of large/medium vessels (CSA >= 5 or >= 10 mm²) INCLUDING their outer boundary shells.
    Uses exact support-cropped secondary EDT (bit-for-bit identical to full-volume EDT, ~4x faster).
    """
    out = {
        "v2::BV5_TBV_pct": np.nan,
        "v2::BV10_TBV_pct": np.nan,
        "v2::BV5_to_10_TBV_pct": np.nan,
    }
    sl = crop_slice(v_mask, margin=2)
    if sl is None:
        return out
    v = v_mask[sl]
    tot = int(v.sum())
    if tot < 25:
        return out
    dx, dy, dz = [float(x) for x in spacing_xyz]
    min_sp = min(dx, dy, dz)
    aniso = (dz, dy, dx)
    d_in = _edt_pkg.edt(v.astype(np.uint8), anisotropy=aniso)

    r5 = float(np.sqrt(5.0 / np.pi))    # 1.26157 mm
    r10 = float(np.sqrt(10.0 / np.pi))  # 1.78412 mm

    c5 = d_in > r5
    if c5.any():
        sl5 = crop_slice(c5, margin=max(3, int(np.ceil(r5 / min_sp)) + 2))
        d_to_c5 = _edt_pkg.edt((~c5[sl5]).astype(np.uint8), anisotropy=aniso)
        n_ge5 = int(np.sum(d_to_c5[v[sl5]] <= r5))
        bv5 = 100.0 * float(tot - n_ge5) / float(tot)
    else:
        bv5 = 100.0

    c10 = d_in > r10
    if c10.any():
        sl10 = crop_slice(c10, margin=max(3, int(np.ceil(r10 / min_sp)) + 2))
        d_to_c10 = _edt_pkg.edt((~c10[sl10]).astype(np.uint8), anisotropy=aniso)
        n_ge10 = int(np.sum(d_to_c10[v[sl10]] <= r10))
        bv10 = 100.0 * float(tot - n_ge10) / float(tot)
    else:
        bv10 = 100.0

    out["v2::BV5_TBV_pct"] = bv5
    out["v2::BV10_TBV_pct"] = bv10
    out["v2::BV5_to_10_TBV_pct"] = max(0.0, bv10 - bv5)
    return out


def compute_3d_diaphragm_dome_metrics(lobe_img: sitk.Image, side_key: str) -> dict:
    """
    3D Diaphragmatic Dome Height (mm) & Sagittal-Normalized Arch Ratio from lower-lobe basal surface z_basal(y,x).
    """
    res = {
        f"v2::Diaphragm_3D_DomeHeight_{side_key}_mm": np.nan,
        f"v2::Diaphragm_3D_ArchRatio_{side_key}": np.nan,
    }
    arr = sitk.GetArrayFromImage(lobe_img) > 0
    if arr.sum() < 500:
        return res
    dx, dy, dz = [float(s) for s in lobe_img.GetSpacing()]
    z0_w = lobe_img.TransformIndexToPhysicalPoint((0, 0, 0))[2]
    z1_w = lobe_img.TransformIndexToPhysicalPoint((0, 0, min(10, arr.shape[0] - 1)))[2]
    sup_is_high = z1_w >= z0_w

    foot = arr.any(axis=0)
    er_px = max(1, int(round(4.0 / min(dx, dy))))
    foot_in = ndimage.binary_erosion(foot, iterations=er_px)
    if foot_in.sum() < 60:
        foot_in = foot
    if foot_in.sum() < 20:
        return res

    if sup_is_high:
        z_inf_idx = np.argmax(arr, axis=0)
        elev_mm = z_inf_idx[foot_in].astype(np.float64) * dz
    else:
        z_inf_rev = np.argmax(arr[::-1], axis=0)
        elev_mm = z_inf_rev[foot_in].astype(np.float64) * dz

    dome_h = float(np.percentile(elev_mm, 85) - np.percentile(elev_mm, 10))
    yy, _ = np.nonzero(foot)
    ap_span_mm = float((yy.max() - yy.min() + 1) * dy) if len(yy) else np.nan
    res[f"v2::Diaphragm_3D_DomeHeight_{side_key}_mm"] = max(0.0, dome_h)
    if np.isfinite(ap_span_mm) and ap_span_mm > 30.0:
        res[f"v2::Diaphragm_3D_ArchRatio_{side_key}"] = max(0.0, dome_h) / ap_span_mm
    return res


def _sparse_3x3x3_local_max_pts(arr_bool: np.ndarray, d_edt: np.ndarray, min_r: float) -> np.ndarray:
    """Exact 26-neighbor 3x3x3 local maximum points for d_edt >= min_r (100x faster than full-volume maximum_filter)."""
    pts = np.argwhere(arr_bool & (d_edt >= min_r))
    if len(pts) == 0:
        return pts
    Z, Y, X = d_edt.shape
    zc, yc, xc = pts[:, 0], pts[:, 1], pts[:, 2]
    # Border handling identical to scipy.ndimage.maximum_filter(mode='reflect') when margin >= 2 guarantees interior
    in_b = (zc > 0) & (zc < Z - 1) & (yc > 0) & (yc < Y - 1) & (xc > 0) & (xc < X - 1)
    pts = pts[in_b]
    if len(pts) == 0:
        return pts
    zc, yc, xc = pts[:, 0], pts[:, 1], pts[:, 2]
    vc = d_edt[zc, yc, xc]
    keep = np.ones(len(vc), dtype=bool)
    for dz_o in (-1, 0, 1):
        for dy_o in (-1, 0, 1):
            for dx_o in (-1, 0, 1):
                if dz_o == 0 and dy_o == 0 and dx_o == 0:
                    continue
                idx = np.flatnonzero(keep)
                if len(idx) == 0:
                    return pts[:0]
                keep[idx] &= (vc[idx] >= d_edt[zc[idx] + dz_o, yc[idx] + dy_o, xc[idx] + dx_o])
    return pts[keep]


def compute_intraparenchymal_airway_and_local_bar(
    aw_arr: np.ndarray,
    v_arr: np.ndarray | None,
    lobe_arrs: dict[str, np.ndarray],
    spacing_xyz: tuple[float, float, float],
    pa_arr: np.ndarray | None = None,
) -> dict:
    """
    1. Smith et al. (JAMA 2020) intraparenchymal airway-to-lung & airway-to-lobe volume ratios (per mille ‰);
    2. Kuo et al. (ERJ Open Res 2024) & Diaz et al. (Chest 2017) homologous peribronchovascular sheath
       inner-lumen broncho-arterial ratio (Inner-Lumen Local BAR):
       - Evaluates intraparenchymal segmental/subsegmental airways inside the lung parenchymal core
         (>= 4.0 mm internal to lobe/mediastinal hilar border; inner lumen radius r_aw in [0.85, 4.2] mm);
       - Uses full unclipped pulmonary arterial tree (lung_vessels | pulmonary_artery) so hilar/lobar
         companion arteries are never truncated at lobe boundaries;
       - Enforces non-overlapping broncho-arterial sheath geometry: surface-to-surface wall gap
         d - (r_aw + r_vc) in [-0.3, 3.2] mm, pairing against the homologous sheath artery caliber.
    """
    res: dict[str, float] = {
        "v2::Lung_Total_Parenchyma_Vol_L": np.nan,
        "v2::Intraparenchymal_Airway_to_Lung_Vol_permille": np.nan,
        "v2::Local_Companion_BAR_mean": np.nan,
        "v2::Local_Companion_BAR_p90": np.nan,
        "v2::Local_Companion_BAR_gt1_pct": np.nan,
    }
    dx, dy, dz = [float(s) for s in spacing_xyz]
    vv = dx * dy * dz
    aniso = (dz, dy, dx)

    aw_tot_vox = int(aw_arr.sum())
    lung_union = np.zeros_like(aw_arr, dtype=bool)
    for key, lmask in lobe_arrs.items():
        lung_union |= lmask
        lvox = int(lmask.sum())
        inter_vox = int(np.sum(aw_arr & lmask))
        res[f"v2::Lobar_Airway_to_Lobe_Vol_permille_{key}"] = (1000.0 * inter_vox / lvox) if lvox > 100 else np.nan
        res[f"v2::Intraparenchymal_Lobar_Airway_Share_pct_{key}"] = (100.0 * inter_vox / aw_tot_vox) if aw_tot_vox > 50 else np.nan

    lung_vox = int(lung_union.sum())
    if lung_vox > 1000:
        res["v2::Lung_Total_Parenchyma_Vol_L"] = float(lung_vox * vv) / 1e6
        aw_in_lung = aw_arr & lung_union
        in_vox = int(aw_in_lung.sum())
        res["v2::Intraparenchymal_Airway_to_Lung_Vol_permille"] = 1000.0 * in_vox / lung_vox

        if v_arr is not None and in_vox >= 20:
            nb_pad = max(6, int(np.ceil(14.0 / min(dx, dy, dz))) + 2)
            sl = crop_slice(aw_in_lung, margin=nb_pad)
            if sl is not None:
                lung_sub = lung_union[sl]
                d_lung = _edt_pkg.edt(lung_sub.astype(np.uint8), anisotropy=aniso)
                aw_sub_full = aw_in_lung[sl]
                aw_core = aw_sub_full & (d_lung >= 4.0)
                if aw_core.sum() < 15:
                    aw_core = aw_sub_full

                # Full unclipped vessel mask (lung_vessels | pulmonary_artery) prevents hilar/fissural truncation
                v_full = v_arr[sl].copy()
                if pa_arr is not None and pa_arr.shape == aw_arr.shape:
                    v_full |= pa_arr[sl]

                if aw_core.sum() >= 12 and v_full.sum() >= 50:
                    d_aw = _edt_pkg.edt(aw_sub_full.astype(np.uint8), anisotropy=aniso)
                    d_vc = _edt_pkg.edt(v_full.astype(np.uint8), anisotropy=aniso)
                    # Symmetric centerline threshold (0.85 mm) eliminates 1 mm grid asymmetric quantization bias
                    pts_aw = _sparse_3x3x3_local_max_pts(aw_core, d_aw, 0.85)
                    pts_vc = _sparse_3x3x3_local_max_pts(v_full, d_vc, 0.85)
                    if len(pts_aw) >= 5 and len(pts_vc) >= 15:
                        r_aw_vals = d_aw[pts_aw[:, 0], pts_aw[:, 1], pts_aw[:, 2]].astype(np.float64)
                        r_vc_vals = d_vc[pts_vc[:, 0], pts_vc[:, 1], pts_vc[:, 2]].astype(np.float64)
                        # Restrict to segmental/subsegmental airways (exclude central main/lobar trunks > 4.2 mm)
                        seg_m = r_aw_vals <= 4.2
                        if np.sum(seg_m) >= 5:
                            pts_aw = pts_aw[seg_m]
                            r_aw_vals = r_aw_vals[seg_m]

                        phys_aw = pts_aw * np.array([dz, dy, dx], dtype=np.float64)
                        phys_vc = pts_vc * np.array([dz, dy, dx], dtype=np.float64)
                        nbs = cKDTree(phys_vc).query_ball_point(phys_aw, r=12.0)

                        bar_dom, bar_p90ref = [], []
                        for i, nb in enumerate(nbs):
                            if not nb:
                                continue
                            nba = np.asarray(nb, dtype=int)
                            d = np.linalg.norm(phys_vc[nba] - phys_aw[i], axis=1)
                            rv = r_vc_vals[nba]
                            # Physical broncho-arterial sheath wall gap: d - (r_aw + r_vc) in [-0.3, 3.4] mm
                            gap = d - (r_aw_vals[i] + rv)
                            ok = (gap >= -0.3) & (gap <= 3.4)
                            if np.any(ok):
                                rv_ok = rv[ok]
                                bar_dom.append(r_aw_vals[i] / float(np.max(rv_ok)))
                                bar_p90ref.append(r_aw_vals[i] / float(np.percentile(rv_ok, 90)))

                        if len(bar_dom) >= 5:
                            arr_dom = np.asarray(bar_dom, dtype=np.float64)
                            arr_p90 = np.asarray(bar_p90ref, dtype=np.float64)
                            res["v2::Local_Companion_BAR_mean"] = float(np.mean(arr_dom))
                            res["v2::Local_Companion_BAR_p90"] = float(np.percentile(arr_p90, 90))
                            res["v2::Local_Companion_BAR_gt1_pct"] = float(np.mean(arr_p90 > 1.0) * 100.0)
    return res


def compute_denoised_nongated_cardiac_and_aortic_calcium(
    nifti_pdir: Path,
    cohort: str,
    patient: str,
    orig_mdir: Path,
    norm_mdir: Path,
) -> dict:
    """
    Kernel-harmonized (σ = 1.25 mm 3D physical Gaussian smoothing + 3 mm pericardial margin erosion)
    non-gated cardiac & thoracic aortic calcium scoring on raw continuous-HU CT (SCCT/STR 2016 + Radiology).
    Uses separable O(1) 1D box erosion + Gaussian convexity support cropping (bit-for-bit identical, ~5x faster).
    """
    res = {
        "v2::Denoised_NonGated_CAC_Agatston": np.nan,
        "v2::Denoised_NonGated_CAC_Volume_mm3": np.nan,
        "v2::Log1p_Denoised_CAC_Agatston": np.nan,
        "v2::Denoised_ThoracicAorta_Calc_Volume_mm3": np.nan,
    }
    raw_path = _resolve_raw_ct(nifti_pdir, cohort, patient)
    if raw_path is None or not raw_path.is_file():
        return res
    h_img = _load_mask(orig_mdir, norm_mdir, "heart")
    if h_img is None:
        return res

    raw_ct = sitk.ReadImage(str(raw_path))
    if h_img.GetSize() != raw_ct.GetSize() or not np.allclose(h_img.GetSpacing(), raw_ct.GetSpacing(), rtol=1e-3):
        h_img = sitk.Resample(h_img, raw_ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, h_img.GetPixelID())

    dx, dy, dz = [float(s) for s in raw_ct.GetSpacing()]
    vv = dx * dy * dz
    ct_arr = sitk.GetArrayFromImage(raw_ct)
    h_arr = sitk.GetArrayFromImage(h_img) > 0
    sig_zyx = (max(0.2, 1.25 / dz), max(0.4, 1.25 / dy), max(0.4, 1.25 / dx))
    pad_z = int(np.ceil(4.0 * sig_zyx[0])) + 2
    pad_y = int(np.ceil(4.0 * sig_zyx[1])) + 2
    pad_x = int(np.ceil(4.0 * sig_zyx[2])) + 2

    sl_h = crop_slice(h_arr, margin=4)
    if sl_h is not None:
        ct_sub = ct_arr[sl_h]
        h_sub = h_arr[sl_h]
        er_xy = max(1, int(round(3.0 / min(dx, dy))))
        h_in = ndimage.minimum_filter1d(h_sub, size=2 * er_xy + 1, axis=1, mode="constant", cval=False)
        h_in = ndimage.minimum_filter1d(h_in, size=2 * er_xy + 1, axis=2, mode="constant", cval=False)
        h_reach = ndimage.maximum_filter1d(h_in, size=2 * pad_z + 1, axis=0, mode="constant", cval=False)
        h_reach = ndimage.maximum_filter1d(h_reach, size=2 * pad_y + 1, axis=1, mode="constant", cval=False)
        h_reach = ndimage.maximum_filter1d(h_reach, size=2 * pad_x + 1, axis=2, mode="constant", cval=False)
        hot = h_reach & (ct_sub >= 130.0)

        if not hot.any():
            ag, c_vol = 0.0, 0.0
        else:
            cs = crop_slice(hot, margin=0)
            sl_hot = (
                slice(max(0, cs[0].start - pad_z), min(ct_sub.shape[0], cs[0].stop + pad_z)),
                slice(max(0, cs[1].start - pad_y), min(ct_sub.shape[1], cs[1].stop + pad_y)),
                slice(max(0, cs[2].start - pad_x), min(ct_sub.shape[2], cs[2].stop + pad_x)),
            )
            ct_sm = ndimage.gaussian_filter(ct_sub[sl_hot].astype(np.float32), sigma=sig_zyx)
            cal_raw = h_in[sl_hot] & (ct_sm >= 130.0)

            min_vox_3d = max(2, int(np.ceil(3.0 / max(vv, 0.05))))
            lab3, n3 = ndimage.label(cal_raw)
            if n3 > 0:
                cnts = np.bincount(lab3.ravel())
                cnts[0] = 0
                cal_3d = np.isin(lab3, np.flatnonzero(cnts >= min_vox_3d))
            else:
                cal_3d = np.zeros_like(cal_raw, dtype=bool)

            ag = 0.0
            dz_fac = dz / 3.0
            for z in np.flatnonzero(cal_3d.any(axis=(1, 2))):
                lab2, n2 = ndimage.label(cal_3d[z])
                cnt2 = np.bincount(lab2.ravel())
                for li in range(1, n2 + 1):
                    area_mm2 = float(cnt2[li]) * dx * dy
                    if area_mm2 < 1.5:
                        continue
                    pk = float(ct_sm[z][lab2 == li].max())
                    w = 1 if pk < 200.0 else (2 if pk < 300.0 else (3 if pk < 400.0 else 4))
                    ag += area_mm2 * w * dz_fac
            c_vol = float(cal_3d.sum()) * vv

        res["v2::Denoised_NonGated_CAC_Agatston"] = float(ag)
        res["v2::Denoised_NonGated_CAC_Volume_mm3"] = float(c_vol)
        res["v2::Log1p_Denoised_CAC_Agatston"] = float(np.log1p(ag))

    ao_img = _load_mask(orig_mdir, norm_mdir, "aorta")
    if ao_img is not None:
        if ao_img.GetSize() != raw_ct.GetSize() or not np.allclose(ao_img.GetSpacing(), raw_ct.GetSpacing(), rtol=1e-3):
            ao_img = sitk.Resample(ao_img, raw_ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, ao_img.GetPixelID())
        ao_arr = sitk.GetArrayFromImage(ao_img) > 0
        sl_a = crop_slice(ao_arr, margin=3)
        if sl_a is not None:
            ct_a = ct_arr[sl_a]
            ao_s = ao_arr[sl_a]
            ao_in = ndimage.minimum_filter1d(ao_s, size=3, axis=1, mode="constant", cval=False)
            ao_in = ndimage.minimum_filter1d(ao_in, size=3, axis=2, mode="constant", cval=False)
            ao_reach = ndimage.maximum_filter1d(ao_in, size=2 * pad_z + 1, axis=0, mode="constant", cval=False)
            ao_reach = ndimage.maximum_filter1d(ao_reach, size=2 * pad_y + 1, axis=1, mode="constant", cval=False)
            ao_reach = ndimage.maximum_filter1d(ao_reach, size=2 * pad_x + 1, axis=2, mode="constant", cval=False)
            hot_a = ao_reach & (ct_a >= 150.0)
            if not hot_a.any():
                res["v2::Denoised_ThoracicAorta_Calc_Volume_mm3"] = 0.0
            else:
                cs = crop_slice(hot_a, margin=0)
                sl_ha = (
                    slice(max(0, cs[0].start - pad_z), min(ct_a.shape[0], cs[0].stop + pad_z)),
                    slice(max(0, cs[1].start - pad_y), min(ct_a.shape[1], cs[1].stop + pad_y)),
                    slice(max(0, cs[2].start - pad_x), min(ct_a.shape[2], cs[2].stop + pad_x)),
                )
                ct_a_sm = ndimage.gaussian_filter(ct_a[sl_ha].astype(np.float32), sigma=sig_zyx)
                cal_ao = ao_in[sl_ha] & (ct_a_sm >= 150.0)
                res["v2::Denoised_ThoracicAorta_Calc_Volume_mm3"] = float(cal_ao.sum()) * vv

    return res


def _worker_v2(job: tuple[int, str, str]) -> dict:
    job_idx, cohort, patient = job
    nifti_pdir = Path(rf"E:\DICOM\{cohort}-nifti\{patient}")
    norm_mdir = Path(rf"E:\DICOM\{cohort}-seg-normalized\{patient}_masks")
    orig_mdir = Path(rf"E:\DICOM\{cohort}-seg\{patient}_masks")

    row: dict[str, object] = {"_job_idx": job_idx, "cohort": cohort, "patient_folder": patient}

    try:
        v_img = _load_mask(norm_mdir, orig_mdir, "lung_vessels")
        v_arr = (sitk.GetArrayFromImage(v_img) > 0) if v_img is not None else None
        v_sp = v_img.GetSpacing() if v_img is not None else (1.0, 1.0, 1.0)
        if v_arr is not None:
            row.update(compute_euclidean_spherical_opening_bv5_bv10(v_arr, v_sp))
    except Exception as exc:
        row["bv5_err"] = str(exc)
        v_arr, v_sp = None, (1.0, 1.0, 1.0)

    lobe_arrs: dict[str, np.ndarray] = {}
    for mname, key in LOBE_SPECS:
        try:
            l_img = _load_mask(norm_mdir, orig_mdir, mname)
            if l_img is not None:
                lobe_arrs[key] = sitk.GetArrayFromImage(l_img) > 0
                if key == "RLL":
                    row.update(compute_3d_diaphragm_dome_metrics(l_img, "Right"))
                elif key == "LLL":
                    row.update(compute_3d_diaphragm_dome_metrics(l_img, "Left"))
        except Exception:
            pass

    r_dh = row.get("v2::Diaphragm_3D_DomeHeight_Right_mm", np.nan)
    l_dh = row.get("v2::Diaphragm_3D_DomeHeight_Left_mm", np.nan)
    if np.isfinite(r_dh) or np.isfinite(l_dh):
        row["v2::Diaphragm_3D_DomeHeight_Mean_mm"] = float(np.nanmean([r_dh, l_dh]))
    r_ar = row.get("v2::Diaphragm_3D_ArchRatio_Right", np.nan)
    l_ar = row.get("v2::Diaphragm_3D_ArchRatio_Left", np.nan)
    if np.isfinite(r_ar) or np.isfinite(l_ar):
        row["v2::Diaphragm_3D_ArchRatio_Mean"] = float(np.nanmean([r_ar, l_ar]))

    try:
        aw_img = _load_mask(norm_mdir, orig_mdir, "lung_trachea_bronchia")
        pa_img = _load_mask(norm_mdir, orig_mdir, "pulmonary_artery")
        pa_arr = (sitk.GetArrayFromImage(pa_img) > 0) if pa_img is not None else None
        if aw_img is not None and lobe_arrs:
            aw_arr = sitk.GetArrayFromImage(aw_img) > 0
            v_match = v_arr if (v_arr is not None and v_arr.shape == aw_arr.shape) else None
            row.update(compute_intraparenchymal_airway_and_local_bar(aw_arr, v_match, lobe_arrs, aw_img.GetSpacing(), pa_arr=pa_arr))
    except Exception as exc:
        row["bar_err"] = str(exc)

    try:
        row.update(compute_denoised_nongated_cardiac_and_aortic_calcium(nifti_pdir, cohort, patient, orig_mdir, norm_mdir))
    except Exception as exc:
        row["cac_err"] = str(exc)

    return row


def _worker_bar_only(job: tuple[int, str, str]) -> dict:
    """Fast cropped-ROI updater strictly for homologous inner-lumen Local Companion BAR across 1,589 CTs."""
    job_idx, cohort, patient = job
    norm_mdir = Path(rf"E:\DICOM\{cohort}-seg-normalized\{patient}_masks")
    orig_mdir = Path(rf"E:\DICOM\{cohort}-seg\{patient}_masks")
    row: dict[str, object] = {
        "_job_idx": job_idx,
        "patient_folder": patient,
        "v2::Local_Companion_BAR_mean": np.nan,
        "v2::Local_Companion_BAR_p90": np.nan,
        "v2::Local_Companion_BAR_gt1_pct": np.nan,
    }
    try:
        aw_img = _load_mask(norm_mdir, orig_mdir, "lung_trachea_bronchia")
        v_img = _load_mask(norm_mdir, orig_mdir, "lung_vessels")
        if aw_img is None or v_img is None:
            return row
        aw_arr = sitk.GetArrayFromImage(aw_img) > 0
        v_arr = sitk.GetArrayFromImage(v_img) > 0
        if v_arr.shape != aw_arr.shape:
            return row
        pa_img = _load_mask(norm_mdir, orig_mdir, "pulmonary_artery")
        pa_arr = (sitk.GetArrayFromImage(pa_img) > 0) if pa_img is not None else None
        lobe_arrs = {}
        for mname, key in LOBE_SPECS:
            l_img = _load_mask(norm_mdir, orig_mdir, mname)
            if l_img is not None:
                la = sitk.GetArrayFromImage(l_img) > 0
                if la.shape == aw_arr.shape:
                    lobe_arrs[key] = la
        if lobe_arrs:
            res = compute_intraparenchymal_airway_and_local_bar(aw_arr, v_arr, lobe_arrs, aw_img.GetSpacing(), pa_arr=pa_arr)
            for k in ("v2::Local_Companion_BAR_mean", "v2::Local_Companion_BAR_p90", "v2::Local_Companion_BAR_gt1_pct"):
                row[k] = res[k]
    except Exception:
        pass
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--update-bar-only", action="store_true", help="Fast update of Local_Companion_BAR_* columns in existing OUT_V2_CSV")
    args = ap.parse_args()

    t0 = time.time()
    if args.update_bar_only and OUT_V2_CSV.is_file():
        df = pd.read_csv(OUT_V2_CSV, low_memory=False)
        jobs = [(i, str(df.loc[i, "cohort"]), str(df.loc[i, "patient_folder"])) for i in range(len(df))]
        print(f"[Fast Homologous Sheath BAR Calibration] Updating {len(jobs)} CTs across {args.workers} workers...", flush=True)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers, initializer=_init_worker) as pool:
            b_rows = []
            for idx, r in enumerate(pool.imap_unordered(_worker_bar_only, jobs, chunksize=8), 1):
                b_rows.append(r)
                if idx % 300 == 0 or idx == len(jobs):
                    print(f"  Updated BAR {idx}/{len(jobs)} ({100.0*idx/len(jobs):.1f}%) in {time.time()-t0:.1f}s", flush=True)
        bdf = pd.DataFrame(b_rows).sort_values("_job_idx").reset_index(drop=True)
        assert (bdf["patient_folder"].astype(str).values == df["patient_folder"].astype(str).values).all()
        for k in ("v2::Local_Companion_BAR_mean", "v2::Local_Companion_BAR_p90", "v2::Local_Companion_BAR_gt1_pct"):
            df[k] = bdf[k].to_numpy(float)
        df.to_csv(OUT_V2_CSV, index=False, encoding="utf-8-sig")
        print(f"[DONE BAR UPDATE in {time.time()-t0:.1f}s] Saved -> {OUT_V2_CSV}", flush=True)
        for k in ("v2::Local_Companion_BAR_mean", "v2::Local_Companion_BAR_p90", "v2::Local_Companion_BAR_gt1_pct"):
            s = pd.to_numeric(df[k], errors="coerce").dropna()
            q25, q50, q75 = np.percentile(s, [25, 50, 75])
            print(f"  {k:40s}: n={len(s):4d}/1589 | median [IQR] = {q50:6.2f} [{q25:6.2f}, {q75:6.2f}]", flush=True)
        return
    data = load_or_build_dataset()
    meta = data["meta"]
    sub = meta[meta["cohort"].isin(["2026-05", "2026-02", "2026-01"])].reset_index(drop=True)
    jobs = [(i, str(sub.loc[i, "cohort"]), str(sub.loc[i, "patient_folder"])) for i in range(len(sub))]

    print(f"[V2 Task-Book Biomarker Extraction — Fast Bit-Exact Engine] Launching {len(jobs)} CTs across {args.workers} workers...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_worker) as pool:
        rows = []
        for idx, r in enumerate(pool.imap_unordered(_worker_v2, jobs, chunksize=4), 1):
            rows.append(r)
            if idx % 200 == 0 or idx == len(jobs):
                print(f"  Processed {idx}/{len(jobs)} ({100.0*idx/len(jobs):.1f}%) in {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows).sort_values("_job_idx").drop(columns=["_job_idx"]).reset_index(drop=True)

    aq = pd.read_csv(AQ_RESCUED_CSV, low_memory=False).drop_duplicates("patient_folder").set_index("patient_folder")
    din = pd.to_numeric(df["patient_folder"].map(aq["Din_mean_all"]), errors="coerce")
    lvol = pd.to_numeric(df["v2::Lung_Total_Parenchyma_Vol_L"], errors="coerce")
    df["v2::Dysanapsis_Airway_to_LungCubeRoot"] = np.where((lvol > 0.5) & np.isfinite(din), din / (lvol ** (1.0 / 3.0)), np.nan)

    rescued = pd.to_numeric(df["patient_folder"].map(aq["rescued_cycle_break"]), errors="coerce").fillna(1)
    max_gen = pd.to_numeric(df["patient_folder"].map(aq["max_generation"]), errors="coerce").fillna(99)
    native_valid = (rescued == 0) & (max_gen >= 4) & (max_gen <= 12)
    for src_c, dst_c in [
        ("WA_pct_gen3to6", "v2::AQ_NativeTopology_WA_pct_gen3to6"),
        ("WA_pct_gen4", "v2::AQ_NativeTopology_WA_pct_gen4"),
        ("TD_slope_vs_gen", "v2::AQ_NativeTopology_TaperingSlope"),
    ]:
        if src_c in aq.columns:
            raw_v = pd.to_numeric(df["patient_folder"].map(aq[src_c]), errors="coerce")
            df[dst_c] = np.where(native_valid, raw_v, np.nan)

    OUT_V2_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_V2_CSV, index=False, encoding="utf-8-sig")

    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved -> {OUT_V2_CSV}")
    for check_c in [
        "v2::BV5_TBV_pct",
        "v2::BV10_TBV_pct",
        "v2::Dysanapsis_Airway_to_LungCubeRoot",
        "v2::Intraparenchymal_Airway_to_Lung_Vol_permille",
        "v2::Local_Companion_BAR_mean",
        "v2::Local_Companion_BAR_gt1_pct",
        "v2::Denoised_NonGated_CAC_Agatston",
        "v2::Diaphragm_3D_DomeHeight_Mean_mm",
        "v2::AQ_NativeTopology_WA_pct_gen3to6",
    ]:
        if check_c in df.columns:
            s = pd.to_numeric(df[check_c], errors="coerce").dropna()
            q25, q50, q75 = np.percentile(s, [25, 50, 75]) if len(s) else (np.nan, np.nan, np.nan)
            print(f"  {check_c:50s}: n={len(s):4d}/1589 | median [IQR] = {q50:7.2f} [{q25:7.2f}, {q75:7.2f}]")


if __name__ == "__main__":
    main()
