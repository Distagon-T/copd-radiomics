import json
import re
from collections import Counter

import openpyxl
import pandas as pd

XLSX = r"D:\copd-radiomics\asthma.xlsx"
RAD = r"E:\DICOM\2026-04-seg\2026-04-integrated_radiomics_aq.csv"

rad = pd.read_csv(RAD, usecols=["PatientID"])
rad_ids = {str(int(float(x))) for x in rad["PatientID"].dropna()}

wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
ws = wb.active
headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
wanted = [
    "患者id", "已提取CT", "性别", "年龄 (岁)", "住院天数", "重症监护室天数",
    "呼吸机使用时间小时", "三十一日内再住院目的", "主要诊断", "主要诊断-ICD码",
    "其他诊断", "其他诊断-ICD码", "是否吸烟", "吸烟量", "戒烟时长",
    "氧饱和度-定量结果", "氧分压-定量结果", "住院首次-FEV 1 % FVC实测值1",
    "住院首次-FEV 1 % FVC实测值2", "住院首次-FEV 1实测值1", "住院首次-FEV 1实测值2",
]
idx = {name: headers.index(name) for name in wanted if name in headers}
print("FIELDS", json.dumps({k: v + 1 for k, v in idx.items()}, ensure_ascii=True))

rows = []
for row in ws.iter_rows(min_row=2, values_only=True):
    if not row or row[0] is None:
        continue
    sid = str(row[0]).strip()
    try:
        sid = str(int(float(sid)))
    except ValueError:
        pass
    if sid in rad_ids:
        rows.append({name: row[i] for name, i in idx.items()})

print("MATCHED_ROWS", len(rows))
for name in wanted[1:]:
    if name not in idx:
        continue
    vals = [r.get(name) for r in rows]
    nonempty = [v for v in vals if v is not None and str(v).strip() != ""]
    print("FIELD", name, "nonnull", len(nonempty), "unique", len(set(map(str, nonempty))))
    print("VALUES", json.dumps(Counter(map(str, nonempty)).most_common(15), ensure_ascii=True))
