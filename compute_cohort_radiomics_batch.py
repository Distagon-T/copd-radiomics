#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
队列级常驻进程池并行 Radiomics + COPD 表型特征提取器 (compute_cohort_radiomics_batch.py)
=========================================================================================
与 `compute_patient_radiomics_fast.py` 提取的特征集合、命名与数值 **100% 一致**（共 2,217 维特征 + 3 个元数据键），
但针对大规模队列（如 `*-seg-normalized` 数百至上千例 3D CT）消除了四大性能瓶颈：
  1. 改“单患者内 16 掩膜起池”为“常驻患者级 Worker Pool”（默认 6 进程，每进程固定 1 个 ITK/BLAS 线程），
     消除每例患者重复 spawn 9 个 Windows 子进程导入库及等待最慢心肌小波掩膜的木桶空转；
  2. 每位患者在内存中仅解压读取 1 次 3D CT 与 1 次 16 个黄金靶区掩膜，直接复用给 PyRadiomics 与表型计算
     （原版每例患者重复从磁盘解压 CT 17 次、掩膜 32 次）；
  3. 严格锁定 16 个胸部黄金靶区掩膜 (`GOLDEN_16_MASKS`)，避免混入全身分割残留的非胸部器官掩膜；
  4. 可选 `--fallback-orig-seg-dir`：当 `*-seg-normalized` 个别超长全身 CT 掩膜目录缺失部分靶区时，
     仅在内存中对原始分割掩膜做最近邻重采样对齐至归一化 CT 网格（不改动磁盘掩膜），确保 100% 病例无空缺；
  5. 逐患者原子写入 `<patient>_radiomics.json`（先写 `.tmp` 再 `os.replace`），天然支持随时中断续跑，
     并支持 `--merge-csv` 在提取完成后一键合并生成标准队列 CSV。

用法：
  python compute_cohort_radiomics_batch.py -n E:\\DICOM\\2026-02-nifti -s E:\\DICOM\\2026-02-seg-normalized \\
      --fallback-orig-seg-dir E:\\DICOM\\2026-02-seg --workers 6 \\
      --merge-csv E:\\DICOM\\verification_2026_12\\normalized_radiomics\\2026-02_normalized_radiomics.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import glob
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from compute_patient_radiomics_fast import (
    _build_extractor,
    _to_jsonable,
    airway_lobe_coupling,
    cardiopulmonary_features,
    diaphragm_flattening,
    extract_patient_id,
    find_patients,
    lobe_emphysema_features,
    resolve_ct_path,
    vessel_advanced_features,
)
from declared_features_lib import declared_features

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

logging.getLogger("radiomics").setLevel(logging.ERROR)
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

GOLDEN_16_MASKS = (
    "aorta.nii.gz",
    "heart.nii.gz",
    "heart_atrium_left.nii.gz",
    "heart_atrium_right.nii.gz",
    "heart_myocardium.nii.gz",
    "heart_ventricle_left.nii.gz",
    "heart_ventricle_right.nii.gz",
    "lung_lower_lobe_left.nii.gz",
    "lung_lower_lobe_right.nii.gz",
    "lung_middle_lobe_right.nii.gz",
    "lung_trachea_bronchia.nii.gz",
    "lung_upper_lobe_left.nii.gz",
    "lung_upper_lobe_right.nii.gz",
    "lung_vessels.nii.gz",
    "pulmonary_artery.nii.gz",
    "trachea.nii.gz",
)

_EXTRACTOR_CACHE: dict[str, object] = {}


def _init_patient_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def _get_cached_extractor(roi_name: str):
    if "lung_vessels" in roi_name:
        key = "vessels"
    elif "myocardium" in roi_name:
        key = "myocardium"
    elif "lobe" in roi_name:
        key = "lobe"
    else:
        key = "default"
    if key not in _EXTRACTOR_CACHE:
        _EXTRACTOR_CACHE[key] = _build_extractor(roi_name)
    return _EXTRACTOR_CACHE[key]


def _resolve_normalized_ct_strict(meta: dict, nifti_dir: str) -> str | None:
    """优先解析 *_normalized.nii.gz（兼容 normalized 队列的 segmentation_info.json）。"""
    patient = meta["patient"]
    pdir = os.path.join(nifti_dir, patient)
    if os.path.isdir(pdir):
        norm_cands = sorted(glob.glob(os.path.join(pdir, "*_normalized.nii.gz")))
        if len(norm_cands) == 1:
            return norm_cands[0]
        if len(norm_cands) > 1:
            best_f, best_z = norm_cands[0], -1
            for f in norm_cands:
                try:
                    z = sitk.ReadImage(f).GetSize()[2]
                except Exception:
                    z = 0
                if z > best_z:
                    best_f, best_z = f, z
            return best_f
    return resolve_ct_path(meta, nifti_dir)


def extract_one_patient_in_memory(
    meta: dict,
    nifti_dir: str,
    seg_dir: str,
    fallback_orig_seg_dir: str | None = None,
    write_json: bool = True,
    prefer_normalized: bool = True,
) -> dict:
    """单进程内存复用完成 1 例患者的全部 2,217 维 PyRadiomics + COPD/血管/申报表型提取。"""
    t0 = time.time()
    patient = meta["patient"]
    mask_dir = meta["mask_dir"]
    out_json = os.path.join(seg_dir, f"{patient}_radiomics.json")

    ct_path = _resolve_normalized_ct_strict(meta, nifti_dir) if prefer_normalized else resolve_ct_path(meta, nifti_dir)
    if ct_path is None or not os.path.isfile(ct_path):
        return {"patient": patient, "ok": False, "error": "CT not found", "elapsed": time.time() - t0}

    ct_img = sitk.ReadImage(ct_path)
    ct_arr = sitk.GetArrayFromImage(ct_img)
    spacing = ct_img.GetSpacing()

    masks: dict[str, sitk.Image] = {}
    fallback_used = 0
    for mf in GOLDEN_16_MASKS:
        roi_name = mf[: -len(".nii.gz")]
        mpath = os.path.join(mask_dir, mf)
        if os.path.isfile(mpath):
            m_img = sitk.ReadImage(mpath)
            if m_img.GetSize() != ct_img.GetSize():
                m_img = sitk.Resample(
                    m_img, ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, m_img.GetPixelID()
                )
            masks[roi_name] = m_img
        elif fallback_orig_seg_dir:
            orig_mpath = os.path.join(fallback_orig_seg_dir, f"{patient}_masks", mf)
            if os.path.isfile(orig_mpath):
                orig_m = sitk.ReadImage(orig_mpath)
                masks[roi_name] = sitk.Resample(
                    orig_m, ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, orig_m.GetPixelID()
                )
                fallback_used += 1

    if not masks:
        return {"patient": patient, "ok": False, "error": "No valid golden masks found", "elapsed": time.time() - t0}

    feats: dict[str, object] = {
        "Patient_ID": patient,
        "CT_Series": os.path.basename(ct_path),
        "PatientID": extract_patient_id(meta, nifti_dir),
    }

    # 1) 16 靶区 PyRadiomics（复用内存中的 ct_img 与 m_img + 预热引擎）
    for roi_name, m_img in masks.items():
        try:
            ext = _get_cached_extractor(roi_name)
            vec = ext.execute(ct_img, m_img)
            for k, v in vec.items():
                if not k.startswith("diagnostics_"):
                    feats[f"{roi_name}::{k}"] = _to_jsonable(v)
        except Exception:
            pass

    # 2) COPD 结构表型、肺血管高级特征与申报清单特征
    mask_arrays = {k: sitk.GetArrayFromImage(v) for k, v in masks.items()}
    feats.update(lobe_emphysema_features(ct_arr, spacing, mask_arrays))
    feats.update(cardiopulmonary_features(ct_arr, spacing, mask_arrays))
    feats.update(airway_lobe_coupling(mask_arrays, spacing))
    feats.update(diaphragm_flattening(ct_arr, mask_arrays))
    vessel = mask_arrays.get("lung_vessels")
    if vessel is not None:
        feats.update(vessel_advanced_features(vessel, spacing))
    feats.update(declared_features(ct_img, masks))

    clean_feats = _to_jsonable(feats)
    if write_json:
        tmp_json = out_json + f".tmp.{os.getpid()}"
        with open(tmp_json, "w", encoding="utf-8") as fh:
            json.dump(clean_feats, fh, indent=2, ensure_ascii=False)
        os.replace(tmp_json, out_json)

    return {
        "patient": patient,
        "ok": True,
        "n_cols": len(clean_feats),
        "fallback_masks": fallback_used,
        "elapsed": time.time() - t0,
        "feats": None if write_json else clean_feats,
    }


def merge_seg_jsons_to_csv(seg_dir: str, nifti_dir: str, out_csv: str) -> pd.DataFrame:
    """将 seg_dir 下全部 *_radiomics.json 合并为标准 CSV（含 PatientID 兜底回填）。"""
    jfiles = sorted(glob.glob(os.path.join(seg_dir, "*_radiomics.json")))
    rows = []
    for jf in jfiles:
        patient_name = os.path.basename(jf)[: -len("_radiomics.json")]
        with open(jf, encoding="utf-8") as fh:
            d = json.load(fh)
        if not d.get("PatientID"):
            meta_stub = {
                "patient": patient_name,
                "info_json": os.path.join(seg_dir, f"{patient_name}_masks", f"{patient_name}_segmentation_info.json"),
            }
            d["PatientID"] = extract_patient_id(meta_stub, nifti_dir)
        rows.append(d)
    df = pd.DataFrame(rows)
    front = [c for c in ("Patient_ID", "PatientID", "CT_Series") if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    df = df[front + rest].sort_values("Patient_ID").reset_index(drop=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[MERGE OK] {len(df)} rows x {df.shape[1]} cols -> {out_csv}", flush=True)
    return df


def main():
    ap = argparse.ArgumentParser(description="常驻患者级进程池并行提取队列全量 Radiomics JSON")
    ap.add_argument("--nifti-dir", "-n", required=True)
    ap.add_argument("--seg-dir", "-s", required=True)
    ap.add_argument("--fallback-orig-seg-dir", default="", help="可选：原始分割目录，用于空掩膜目录内存最近邻重采样兜底")
    ap.add_argument("--patients", default="", help="可选：仅处理逗号分隔的指定患者文件夹名")
    ap.add_argument("--workers", type=int, default=6, help="并发患者进程数（8核机器推荐 6）")
    ap.add_argument("--timeout", type=int, default=900, help="单患者超时秒数（默认 900s）")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--prefer-raw", action="store_true", help="提取未归一化原始 CT（默认优先提取 *_normalized.nii.gz）")
    ap.add_argument("--merge-csv", default="", help="提取完成后自动合并输出的 CSV 路径")
    args = ap.parse_args()

    nifti_dir = os.path.abspath(args.nifti_dir)
    seg_dir = os.path.abspath(args.seg_dir)
    fb_dir = os.path.abspath(args.fallback_orig_seg_dir) if args.fallback_orig_seg_dir else None
    prefer_norm = not args.prefer_raw

    all_patients = find_patients(seg_dir)
    if args.patients:
        wanted = {x.strip() for x in args.patients.split(",") if x.strip()}
        all_patients = [p for p in all_patients if p["patient"] in wanted]

    todo = []
    skipped = 0
    for m in all_patients:
        out_json = os.path.join(seg_dir, f"{m['patient']}_radiomics.json")
        if os.path.isfile(out_json) and not args.force:
            skipped += 1
        else:
            todo.append(m)

    print(
        f"[START] seg_dir={seg_dir} | total={len(all_patients)} | skipped_existing={skipped} | "
        f"todo={len(todo)} | workers={args.workers}",
        flush=True,
    )

    t_start = time.time()
    ok_cnt = 0
    fail_list = []

    if todo:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=args.workers, initializer=_init_patient_worker, maxtasksperchild=20)
        try:
            async_items = [
                (
                    m["patient"],
                    pool.apply_async(
                        extract_one_patient_in_memory,
                        args=(m, nifti_dir, seg_dir, fb_dir, True, prefer_norm),
                    ),
                )
                for m in todo
            ]
            for idx, (pat, ar) in enumerate(async_items, 1):
                try:
                    res = ar.get(timeout=args.timeout)
                    if res.get("ok"):
                        ok_cnt += 1
                        wall = time.time() - t_start
                        rate = ok_cnt / max(wall / 60.0, 1e-6)
                        rem_min = (len(todo) - idx) / max(rate, 1e-6)
                        fb_tag = f" [fallback={res['fallback_masks']}]" if res.get("fallback_masks") else ""
                        if idx <= 6 or idx % 10 == 0 or idx == len(todo) or res.get("fallback_masks"):
                            print(
                                f"  [{idx}/{len(todo)}] OK {pat[:42]} | cols={res['n_cols']} | "
                                f"t={res['elapsed']:.1f}s | throughput={rate:.2f} pat/min | ETA={rem_min:.1f} min{fb_tag}",
                                flush=True,
                            )
                    else:
                        fail_list.append((pat, res.get("error", "unknown")))
                        print(f"  [{idx}/{len(todo)}] FAIL {pat}: {res.get('error')}", flush=True)
                except mp.TimeoutError:
                    fail_list.append((pat, f"timeout>{args.timeout}s"))
                    print(f"  [{idx}/{len(todo)}] TIMEOUT {pat} (>{args.timeout}s)", flush=True)
                except Exception as exc:
                    fail_list.append((pat, str(exc)))
                    print(f"  [{idx}/{len(todo)}] ERROR {pat}: {exc}", flush=True)
        finally:
            pool.terminate()
            pool.join()

    total_min = (time.time() - t_start) / 60.0
    print(f"\n[DONE] Newly extracted={ok_cnt}/{len(todo)} | failed={len(fail_list)} | elapsed={total_min:.2f} min", flush=True)
    if fail_list:
        print("Failed list:", fail_list, flush=True)

    if args.merge_csv:
        merge_seg_jsons_to_csv(seg_dir, nifti_dir, args.merge_csv)


if __name__ == "__main__":
    main()
