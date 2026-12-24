# -*- coding: utf-8 -*-
"""
补算申报清单中缺失的 9 类特征（基于已有分割掩膜 + 原始 CT，无需新分割模型）
==============================================================================
数据：建模表 patients_feature_label.csv（含患者列表、队列、source_CT_Series、
      已有气道指标 Din_mean_all 等）+ 原始 CT（E:\\DICOM\\<队列>-nifti\\<患者>\\）
      + 分割掩膜（E:\\DICOM\\<队列>-seg\\<患者>_masks\\，16 个 ROI，与 CT 同空间）
输出：每患者一行，新列如下

  1) Vessel_Volume_mm3            肺血管体积（lung_vessels 掩膜体素 × 体素体积）
  2) Vessel_CSA_mean_mm2          肺血管平均横截面积（体积 / 含血管的轴向层数）
  3) BronchoArtery_Ratio          支气管-血管比（代理：气道 Din_mean_all / 主肺动脉等效直径）
  4) CAC_Agatston                 冠脉钙化 Agatston 积分（heart 掩膜内 HU>=130，按层连接域面积×HU权重）
  5) CAC_Mass_mg                  钙化质量积分（ΣHU×体素体积/110）
  6) EpiFat_Volume_mm3            心包脂肪体积（heart 掩膜膨胀 8mm 内 HU∈[-190,-30]）
  7) EpiFat_Mean_HU               心包脂肪平均密度
  8) FAI_pericoronary_HU          冠周脂肪衰减指数（代理：heart 掩膜膨胀 3mm 内脂肪平均 HU）
  9) Aorta_Outer_Mean_Diameter_mm 主动脉平均外径（2*sqrt(V/(π·L))，按层平均）
 10) Aorta_Wall_Fraction          主动脉壁占比（1 - 内缩2mm后体积/原始体积）
 11) Aorta_Wall_Thickness_mm_approx 主动脉壁厚近似（wall_fraction × 外径/2，注意：非增强CT无管腔分割，
     本值仅为形态学代理，需用专用血管壁分割验证）
 12) CardioThoracic_Ratio         心胸比（心脏最大横径 / 同层肺轮廓内横径，取最大值）

说明：原始 CT 直接读（dcm2nii 已应用 slope/intercept → 值为 HU）；掩膜为二值。
     脂/钙化阈值基于 HU；FAI/壁厚为明示的近似代理，用于申报量级评估。
用法：
  python compute_declared_features.py [--csv E:\\DICOM\\results\\patients_feature_label.csv]
      [--out E:\\DICOM\\results\\declared_features_computed.csv] [--limit N] [--patients "id1,id2"]
断点续传：已存在于 --out 的患者跳过。
"""
import argparse
import os
import re
import sys
import datetime
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DEFAULT_CSV = r"E:\DICOM\results\patients_feature_label.csv"
DEFAULT_OUT = r"E:\DICOM\results\declared_features_computed.csv"
COHORT_MAP = {"Jan-26": "2026-01", "Feb-26": "2026-02", "Apr-26": "2026-04", "May-26": "2026-05"}
from declared_features_lib import MASK_NAMES, crop_slice, declared_features, equiv_diameter_from_vol, voxel_vol


def compute_patient(ct_img, masks, din_mean_all):
    """调用共享库 declared_features_lib 计算全部 12 项申报特征，并补充 BronchoArtery_Ratio。"""
    res = declared_features(ct_img, masks, din_mean_all=din_mean_all)
    pa_d = res.get("PA_Equivalent_Diameter_mm", np.nan)
    if np.isfinite(din_mean_all) and np.isfinite(pa_d) and pa_d > 0:
        res["BronchoArtery_Ratio"] = float(din_mean_all) / float(pa_d)
    else:
        res["BronchoArtery_Ratio"] = np.nan
    return res


def resolve_paths(row):
    ser = row["source_CT_Series"]
    if not isinstance(ser, str):
        return None
    folder = ser.rsplit("_", 1)[0]
    m = re.search(r"_(\d+)\.nii\.gz$", ser)
    if not m:
        return None
    raw = COHORT_MAP.get(row["cohort"])
    if not raw:
        return None
    ct = os.path.join("E:/DICOM", raw + "-nifti", folder, ser)
    md = os.path.join("E:/DICOM", raw + "-seg", folder + "_masks")
    return ct, md


def _process_one(meta):
    """多进程 worker：加载 CT+掩膜并计算一个患者的特征。meta 为 dict。"""
    import SimpleITK as _sitk
    row = {"PatientID": meta["PatientID"], "cohort": meta["cohort"]}
    try:
        paths = resolve_paths(meta)
        if paths is None:
            row["_err"] = "no_path"
            return row
        ct, md = paths
        if not os.path.exists(ct):
            row["_err"] = "no_ct"
            return row
        ct_img = _sitk.ReadImage(ct)
        masks = {}
        for n in MASK_NAMES:
            p = os.path.join(md, n + ".nii.gz")
            masks[n] = _sitk.ReadImage(p) if os.path.exists(p) else None
        din = float(meta["Din_mean_all"]) if np.isfinite(meta.get("Din_mean_all", np.nan)) else np.nan
        feats = compute_patient(ct_img, masks, din)
        row.update(feats)
        row["_err"] = ""
    except Exception as e:
        row["_err"] = str(e)[:120]
    return row


OUT_COLS = ["PatientID", "cohort", "Vessel_Volume_mm3", "Vessel_CSA_mean_mm2",
            "PA_Equivalent_Diameter_mm", "BronchoArtery_Ratio",
            "CAC_Agatston", "CAC_Mass_mg", "CAC_Volume_mm3",
            "EpiFat_Volume_mm3", "EpiFat_Mean_HU", "FAI_pericoronary_HU",
            "Aorta_Outer_Mean_Diameter_mm", "Aorta_Wall_Fraction",
            "Aorta_Wall_Thickness_mm_approx", "CardioThoracic_Ratio", "_err"]


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--patients", default=None)
    ap.add_argument("--workers", type=int, default=4, help="并行进程数（每进程约 1.5-2GB 内存）")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, low_memory=False, dtype={"PatientID": str})
    df["PatientID"] = df["PatientID"].astype(str).str.replace(r"\.0$", "", regex=True)
    if args.patients:
        ids = set(args.patients.split(","))
        df = df[df["PatientID"].isin(ids)]
    if args.limit:
        df = df.head(args.limit)
    df = df[df["source_CT_Series"].notna()].reset_index(drop=True)
    print(f"待处理患者: {len(df)}", flush=True)

    done_rows = []
    done_ids = set()
    if os.path.exists(args.out):
        try:
            prev = pd.read_csv(args.out, low_memory=False, dtype={"PatientID": str})
            done_rows = prev.to_dict("records")
            done_ids = set(prev["PatientID"].astype(str))
            print(f"[resume] 已有 {len(done_ids)} 例", flush=True)
        except Exception:
            pass

    todo = []
    for _, r in df.iterrows():
        pid = r["PatientID"]
        if pid in done_ids:
            continue
        todo.append({"PatientID": pid, "cohort": r["cohort"],
                     "source_CT_Series": r["source_CT_Series"],
                     "Din_mean_all": r.get("Din_mean_all", np.nan)})
    print(f"待计算: {len(todo)} 例，workers={args.workers}", flush=True)
    t0 = datetime.datetime.now()
    done_rows_out = []
    with Pool(processes=args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_process_one, todo, chunksize=4), 1):
            done_rows_out.append({k: res.get(k, np.nan) for k in OUT_COLS})
            if i % 50 == 0 or i == len(todo):
                all_rows = done_rows + done_rows_out
                pd.DataFrame(all_rows).to_csv(args.out, index=False)
                print(f"[{i}/{len(todo)}] elapsed={datetime.datetime.now()-t0}", flush=True)
    out_df = pd.DataFrame(done_rows + done_rows_out)
    out_df.to_csv(args.out, index=False)
    n_err = int((out_df.get("_err", "").astype(str) != "").sum()) if "_err" in out_df else 0
    print(f"[done] 完成 {len(out_df)} 例，失败 {n_err} 例 -> {args.out}", flush=True)
    if "_err" in out_df:
        print(out_df.loc[out_df["_err"].astype(str) != "", ["PatientID", "_err"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
