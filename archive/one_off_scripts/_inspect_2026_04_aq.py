# -*- coding: utf-8 -*-
"""临时检查：2026-04 新 AQ 特征(airway_features_all.csv) 与合并表 AQ 列对比。"""
import sys
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

MERGED = r"D:\copd-radiomics\radiomics_2026_04_clinical_merged.csv"
AQ = r"E:\DICOM\2026-04-Airway_features\airway_features_all.csv"

aq = pd.read_csv(AQ, dtype={"patient_folder": str})
aq_cols = [c for c in aq.columns if c != "patient_folder"]
print("新 AQ 表:", aq.shape, "| AQ 特征列:", len(aq_cols))

m = pd.read_csv(MERGED, dtype={"Patient_ID": str, "PatientID": str})
print("合并表:", m.shape)
m_patients = set(m["Patient_ID"].dropna())
aq_patients = set(aq["patient_folder"].dropna())
print("合并表患者:", len(m_patients), "| AQ 表患者:", len(aq_patients))
print("AQ 患者 ∩ 合并表患者:", len(aq_patients & m_patients))
print("AQ 患者不在合并表:", len(aq_patients - m_patients))
print("合并表患者在 AQ:", len(m_patients & aq_patients))

# AQ 列在合并表中存在情况
exist = [c for c in aq_cols if c in m.columns]
missing = [c for c in aq_cols if c not in m.columns]
print("\nAQ 列已存在于合并表:", len(exist))
print("AQ 列缺失于合并表(需新增):", len(missing))
print("  新增列:", missing)

# 关键列缺值：合并表现在 vs AQ 表
print("\n关键列非空患者数 (合并表现有 vs 新 AQ 表):")
for c in ["Pi10", "TD_fwhm_all", "blur_contrast_mean", "wall_hu_mean", "WA_pct_all"]:
    if c in m.columns:
        mn = int(m[c].notna().sum())
    else:
        mn = "(无此列)"
    an = int(aq[c].notna().sum()) if c in aq.columns else "(无)"
    print(f"  {c:<20} merged={mn}  aq={an}")

# 有多少合并表患者缺 AQ 但 AQ 表里有值（可被填充）
key = "Pi10"
if key in m.columns and key in aq.columns:
    aq_map = aq.set_index("patient_folder")[key].dropna()
    m_na = m[m[key].isna()]
    fillable = len(set(m_na["Patient_ID"]) & set(aq_map.index))
    print(f"\n合并表 {key} 为空的 {len(m_na)} 例中，AQ 表有值可填: {fillable}")
