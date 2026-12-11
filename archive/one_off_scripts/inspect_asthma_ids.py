import openpyxl
import pandas as pd

xlsx = r"D:\copd-radiomics\asthma.xlsx"
csv = r"E:\DICOM\2026-04-seg\2026-04-integrated_radiomics_aq.csv"

df = pd.read_csv(csv, usecols=["PatientID"])
csv_ids = {str(int(float(x))) for x in df["PatientID"].dropna()}

wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
ws = wb.active
ids = []
for row in ws.iter_rows(min_row=2, min_col=1, max_col=1, values_only=True):
    if row[0] is None:
        continue
    try:
        ids.append(str(int(float(row[0]))))
    except (TypeError, ValueError):
        ids.append(str(row[0]).strip())

overlap = sorted(set(ids) & csv_ids)
print(f"clinical_rows={len(ids)} clinical_unique={len(set(ids))}")
print(f"csv_ids={len(csv_ids)} overlap={len(overlap)} sample={overlap[:20]}")
print(f"clinical_sample={ids[:20]}")
print(f"clinical_min={min(ids)} clinical_max={max(ids)}")
