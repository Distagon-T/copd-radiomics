# -*- coding: utf-8 -*-
"""
扫描参数审计 (CT protocol audit across 4 cohorts)
==================================================
背景：研究队列全部为平扫 CT（无造影剂），因此 firstorder_Energy/TotalEnergy 的
跨队列/跨标签差异若显著，最可能的解释是 CT 扫描参数（kVp/mA/mAs/卷积核/层厚/
像素间距/重建野/协议等）的系统性差异。本脚本从每个患者“实际用于建模的 series”
（source_CT_Series 指向的原始 DICOM 目录）读取 DICOM 头，汇总各参数：
  1) 按队列 (Jan-26/Feb-26/Apr-26/May-26) 的分布与差异检验 (Kruskal-Wallis)
  2) 按标签 (0/1/2) 的分布与差异检验（先看是否与标签相关 → 协议-标签混杂）
  3) 输出 HTML 报告 + per-patient CSV + 汇总 CSV

用法：
  python Analysis/scan_param_audit.py
输出：
  E:\DICOM\reports\feature_selection_ordinal_ae\scan_param_audit\
    scan_params_by_patient.csv
    scan_param_audit_summary.csv
    scan_param_audit_report.html
"""
import os
import re
import sys
import json
import glob
import base64
import datetime
import numpy as np
import pandas as pd
import pydicom
from io import StringIO

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

INPUT = r"E:\DICOM\results\patients_feature_label.csv"
RAW_ROOT = r"E:\DICOM"
OUT_DIR = r"E:\DICOM\reports\feature_selection_ordinal_ae\scan_param_audit"
COHORT_MAP = {"Jan-26": "2026-01", "Feb-26": "2026-02", "Apr-26": "2026-04", "May-26": "2026-05"}

# DICOM 中要提取的扫描参数（数值/字符串）
NUMERIC_TAGS = [
    ("KVP", "KVP"),
    ("XRayTubeCurrent", "mA"),
    ("Exposure", "mAs"),
    ("SliceThickness", "slice_thickness_mm"),
    ("ReconstructionDiameter", "recon_diameter_mm"),
    ("DataCollectionDiameter", "data_collect_diameter_mm"),
    ("FocalSpots", "focal_spot_mm"),
    ("GeneratorPower", "generator_power_kw"),
    ("TotalCollimationWidth", "total_collimation_mm"),
    ("ConvolutionKernel", None),  # string
    ("FilterType", None),  # string
    ("BodyPartExamined", None),  # string
    ("ProtocolName", None),  # string
    ("SeriesDescription", None),  # string
    ("ManufacturerModelName", None),  # string
    ("StationName", None),  # string
    ("SoftwareVersions", None),  # string
    ("DeviceSerialNumber", None),  # string
    ("ImageType", None),  # string list
    ("PatientPosition", None),  # string
    ("RescaleIntercept", None),  # numeric
    ("RescaleSlope", None),  # numeric
    ("StudyDate", None),  # string
    ("AcquisitionDate", None),  # string
    ("StudyTime", None),  # string
]
# PixelSpacing 单独处理（list）
PIXEL_SPACING_TAG = "PixelSpacing"


def load_patients():
    df = pd.read_csv(INPUT, low_memory=False, dtype={"PatientID": str})
    df["PatientID"] = df["PatientID"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(7)
    df["raw_dir"] = df["cohort"].map(COHORT_MAP)
    return df


def resolve_series_path(row):
    ser = row["source_CT_Series"]
    if not isinstance(ser, str):
        return None
    folder = ser.rsplit("_", 1)[0]
    m = re.search(r"_(\d+)\.nii\.gz$", ser)
    if not m:
        return None
    base = os.path.join(RAW_ROOT, row["raw_dir"], folder)
    sf = os.path.join(base, m.group(1))
    if not os.path.isdir(sf):
        return None
    files = [f for f in os.listdir(sf) if os.path.isfile(os.path.join(sf, f))]
    if not files:
        return None
    # 排序：数字优先（DICOM 无扩展名 1,2,...,N），非数字放后
    def _key(f):
        return (0, int(f)) if f.isdigit() else (1, f)
    files = sorted(files, key=_key)
    return sf, files


def read_header(path):
    d = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    return d


def safe_get(ds, tag):
    try:
        el = ds[tag]
    except Exception:
        return None
    v = el.value
    if isinstance(v, pydicom.multival.MultiValue):
        v = list(v)
    if isinstance(v, list):
        v = [str(x) for x in v]
    return v


def parse_float(v):
    if v is None:
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_series_params(series_dir, files):
    """读取一个 series 的扫描参数。静态参数取第一片；mA/mAs 在中间 3 片取中位数。"""
    out = {}
    try:
        n = len(files)
        sample_idx = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
        sample_idx = [i for i in sample_idx if 0 <= i < n]
        headers = []
        for i in sample_idx:
            try:
                headers.append(read_header(os.path.join(series_dir, files[i])))
            except Exception:
                continue
        if not headers:
            return None
        h0 = headers[0]
        for tag, name in NUMERIC_TAGS:
            v = safe_get(h0, tag)
            if name is None:
                if isinstance(v, list):
                    out[tag] = ";".join(v)
                elif v is not None:
                    out[tag] = str(v)
                else:
                    out[tag] = np.nan
            else:
                out[name] = parse_float(v)
        # PixelSpacing
        ps = safe_get(h0, PIXEL_SPACING_TAG)
        if isinstance(ps, list) and len(ps) >= 2:
            out["pixel_row_mm"] = parse_float(ps[1])
            out["pixel_col_mm"] = parse_float(ps[0])
            out["pixel_area_mm2"] = out["pixel_row_mm"] * out["pixel_col_mm"]
        else:
            out["pixel_row_mm"] = np.nan
            out["pixel_col_mm"] = np.nan
            out["pixel_area_mm2"] = np.nan
        # mA / mAs 中位数（采样片）
        ma_vals = [parse_float(safe_get(h, "XRayTubeCurrent")) for h in headers]
        mas_vals = [parse_float(safe_get(h, "Exposure")) for h in headers]
        out["mA_median"] = np.nanmedian([v for v in ma_vals if not np.isnan(v)]) if any(not np.isnan(v) for v in ma_vals) else np.nan
        out["mAs_median"] = np.nanmedian([v for v in mas_vals if not np.isnan(v)]) if any(not np.isnan(v) for v in mas_vals) else np.nan
        out["n_slices"] = n
        # 机型推断：ImageType 里可能含 CT_SOMx（Siemens 私有一号）
        it = safe_get(h0, "ImageType")
        if isinstance(it, list):
            it = ";".join(str(x) for x in it)
        out["ImageType"] = str(it) if it is not None else np.nan
        # 从 ImageType 推断机型
        s = str(out.get("ImageType", ""))
        if "SOM" in s.upper():
            out["scanner_family"] = "Siemens"
        elif "REVOLUTION" in s.upper() or "GE" in s.upper():
            out["scanner_family"] = "GE"
        elif "CANON" in s.upper() or "TOSHIBA" in s.upper():
            out["scanner_family"] = "Canon/Toshiba"
        else:
            out["scanner_family"] = np.nan
        out["read_ok"] = 1
        return out
    except Exception as e:
        out["read_err"] = str(e)[:100]
        out["read_ok"] = 0
        return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_patients()
    rows = []
    cache_path = os.path.join(OUT_DIR, "scan_params_by_patient.csv")
    done_ids = set()
    if os.path.exists(cache_path):
        try:
            prev = pd.read_csv(cache_path, low_memory=False, dtype={"PatientID": str})
            done_ids = set(prev["PatientID"].astype(str))
            rows = prev.to_dict("records")
            print(f"[cache] 已有 {len(done_ids)} 例，断点续传")
        except Exception:
            rows = []
    t0 = datetime.datetime.now()
    total = len(df)
    for i, (_, r) in enumerate(df.iterrows()):
        pid = r["PatientID"]
        if pid in done_ids:
            continue
        meta = {
            "PatientID": pid,
            "cohort": r["cohort"],
            "label": r.get("label"),
            "source_CT_Series": r.get("source_CT_Series"),
        }
        sr = resolve_series_path(r)
        if sr is None:
            meta["read_ok"] = 0
            meta["read_err"] = "no_series"
            rows.append(meta)
            continue
        series_dir, files = sr
        p = parse_series_params(series_dir, files)
        if p is None:
            meta["read_ok"] = 0
            meta["read_err"] = "no_header"
            rows.append(meta)
            continue
        meta.update(p)
        rows.append(meta)
        if (i + 1) % 100 == 0:
            try:
                pd.DataFrame(rows).to_csv(cache_path, index=False)
                print(f"[{i+1}/{total}] elapsed {datetime.datetime.now()-t0}", flush=True)
            except Exception as e:
                print("cache write fail:", e, flush=True)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(cache_path, index=False)
    print(f"[done] {len(out_df)} patients -> {cache_path}", flush=True)

    build_report(out_df, os.path.join(OUT_DIR, "scan_param_audit_report.html"))


def main_safe():
    try:
        main()
    except KeyboardInterrupt:
        print("[interrupted] progress already cached; rerun to resume", flush=True)
        sys.exit(130)


def kruskal_p(groups):
    from scipy.stats import kruskal, chi2_contingency
    g = [np.asarray(x, dtype=float)[~np.isnan(np.asarray(x, dtype=float))] for x in groups]
    g = [x for x in g if len(x) > 0]
    if len(g) < 2 or min(len(x) for x in g) < 2:
        return np.nan
    try:
        return float(kruskal(*g).pvalue)
    except Exception:
        return np.nan


def cramers_v(obs):
    from scipy.stats import chi2_contingency
    try:
        chi2, p, dof, _ = chi2_contingency(obs)
        n = obs.sum()
        if n == 0:
            return np.nan, np.nan
        v = float(np.sqrt((chi2 / n) / min(obs.shape[0] - 1, obs.shape[1] - 1))) if min(obs.shape) > 1 else np.nan
        return v, float(p)
    except Exception:
        return np.nan, np.nan


def build_report(odf, html_path):
    from scipy.stats import kruskal
    odf = odf.copy()
    odf["label"] = pd.to_numeric(odf["label"], errors="coerce")
    num_cols = ["KVP", "mA", "mA_median", "mAs", "mAs_median", "slice_thickness_mm",
                "pixel_row_mm", "pixel_col_mm", "pixel_area_mm2", "recon_diameter_mm",
                "data_collect_diameter_mm", "focal_spot_mm", "generator_power_kw",
                "total_collimation_mm", "RescaleIntercept", "RescaleSlope", "n_slices"]
    cat_cols = ["ConvolutionKernel", "FilterType", "BodyPartExamined", "ProtocolName",
                "SeriesDescription", "scanner_family", "PatientPosition", "ManufacturerModelName"]
    rows_sum = []
    for c in num_cols:
        if c not in odf.columns:
            continue
        s = pd.to_numeric(odf[c], errors="coerce")
        per = {}
        for cohort in ["Jan-26", "Feb-26", "Apr-26", "May-26"]:
            sub = s[odf["cohort"] == cohort]
            if sub.notna().sum() == 0:
                per[cohort] = np.nan
            else:
                per[cohort] = sub.median()
        p_cohort = kruskal_p([s[odf["cohort"] == c] for c in ["Jan-26", "Feb-26", "Apr-26", "May-26"]])
        # 队列内 标签(0/1/2) 差异：每个队列单独 Kruskal，取最小 p + 显著队列数
        lab_ps = []
        for cohort in ["Jan-26", "Feb-26", "Apr-26", "May-26"]:
            m = odf["cohort"] == cohort
            lp = kruskal_p([s[m & (odf["label"] == l)] for l in [0, 1, 2]])
            lab_ps.append(lp)
        min_lab_p = np.nanmin(lab_ps) if any(not np.isnan(x) for x in lab_ps) else np.nan
        n_sig_lab = int(sum(1 for x in lab_ps if not np.isnan(x) and x < 0.05))
        rows_sum.append({
            "param": c, "type": "numeric",
            "median_Jan-26": per["Jan-26"], "median_Feb-26": per["Feb-26"],
            "median_Apr-26": per["Apr-26"], "median_May-26": per["May-26"],
            "kruskal_p_across_cohort": p_cohort,
            "min_p_label_within_cohort": min_lab_p,
            "n_cohorts_label_p<0.05": n_sig_lab,
            "p_label_Jan": lab_ps[0], "p_label_Feb": lab_ps[1],
            "p_label_Apr": lab_ps[2], "p_label_May": lab_ps[3],
        })
    for c in cat_cols:
        if c not in odf.columns:
            continue
        vc = odf[c].astype(str).value_counts()
        top = vc.head(6).to_dict()
        # 跨队列：各队列的 top1 类别 + Cramér's V
        # 简化：报告 每个队列最常见的 3 个值
        per = {}
        for cohort in ["Jan-26", "Feb-26", "Apr-26", "May-26"]:
            sub = odf[odf["cohort"] == cohort][c].astype(str).value_counts().head(3)
            per[cohort] = ";".join(f"{k}({v})" for k, v in sub.items())
        # Cramér's V (cohort x value)
        ct = pd.crosstab(odf["cohort"], odf[c].astype(str))
        v, p = cramers_v(ct.values)
        rows_sum.append({
            "param": c, "type": "categorical",
            "median_Jan-26": per["Jan-26"], "median_Feb-26": per["Feb-26"],
            "median_Apr-26": per["Apr-26"], "median_May-26": per["May-26"],
            "cramers_v_across_cohort": v, "cramers_p_across_cohort": p,
        })
    sum_df = pd.DataFrame(rows_sum)
    sum_df.to_csv(os.path.join(OUT_DIR, "scan_param_audit_summary.csv"), index=False)

    # 按 cohort x label 的 Energy 相关参数（代表性强度特征）做表
    te_cols = [c for c in odf.columns if "TotalEnergy" in c]
    # ---- HTML ----
    def fmt(x, nd=3):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return ""
        return f"{x:.{nd}f}" if isinstance(x, float) else str(x)

    html = []
    html.append("<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'>")
    html.append("<title>CT 扫描参数审计 (4 队列)</title>")
    html.append("<style>body{font-family:'Microsoft YaHei',Arial,sans-serif;margin:24px;color:#222} "
                "h1{font-size:22px} h2{font-size:17px;border-bottom:2px solid #bbb;padding-bottom:4px;margin-top:34px} "
                "table{border-collapse:collapse;font-size:12.5px;margin:10px 0} th,td{border:1px solid #ccc;padding:4px 7px} "
                "th{background:#f0f0f0} tr:nth-child(even){background:#fafafa} "
                ".warn{background:#fff3cd} .bad{background:#f8d7da} .good{background:#d4edda} "
                ".note{color:#555;font-size:13px}</style></head><body>")
    html.append("<h1>CT 扫描参数审计：四队列平扫 CT 协议差异检查</h1>")
    html.append(f"<p class='note'>生成时间 {datetime.datetime.now():%Y-%m-%d %H:%M} ｜ "
                f"成功读取 {int(odf['read_ok'].sum())}/{len(odf)} 例 ｜ 数据源：每个患者实际建模所用 series 的原始 DICOM 头</p>")
    # 队列-标签平衡
    html.append("<h2>1. 队列 × 标签 分布（混杂前提）</h2>")
    ctab = pd.crosstab(odf["cohort"], odf["label"])
    html.append("<table><tr><th>队列</th>" + "".join(f"<th>Label {l}</th>" for l in ctab.columns) + "<th>合计</th></tr>")
    for cohort, row in ctab.iterrows():
        html.append(f"<tr><td>{cohort}</td>" + "".join(f"<td>{int(v)}</td>" for v in row) + f"<td>{int(row.sum())}</td></tr>")
    html.append("</table>")
    # 数值参数表
    html.append("<h2>2. 数值扫描参数：跨队列差异 + 队列内标签差异</h2>")
    html.append("<p class='note'>kruskal_p_across_cohort &lt; 0.05 → 该参数在四个队列间分布不同；"
                "min_p_label_within_cohort &lt; 0.05 → 该参数在队列内部与标签相关（协议-标签混杂风险）。</p>")
    html.append("<table><tr><th>参数</th><th>Jan-26<br>中位</th><th>Feb-26<br>中位</th><th>Apr-26<br>中位</th>"
                "<th>May-26<br>中位</th><th>跨队列 KW p</th><th>队列内标签最小p</th><th>标签p&lt;0.05队列数</th>"
                "<th>p_label Jan/Feb/Apr/May</th></tr>")
    for _, r in sum_df[sum_df["type"] == "numeric"].iterrows():
        cls = ""
        if not np.isnan(r["kruskal_p_across_cohort"]) and r["kruskal_p_across_cohort"] < 0.05:
            cls = "warn"
        if not np.isnan(r["min_p_label_within_cohort"]) and r["min_p_label_within_cohort"] < 0.05:
            cls = "bad"
        html.append(f"<tr class='{cls}'><td><b>{r['param']}</b></td>"
                    f"<td>{fmt(r['median_Jan-26'])}</td><td>{fmt(r['median_Feb-26'])}</td>"
                    f"<td>{fmt(r['median_Apr-26'])}</td><td>{fmt(r['median_May-26'])}</td>"
                    f"<td>{fmt(r['kruskal_p_across_cohort'],4)}</td>"
                    f"<td>{fmt(r['min_p_label_within_cohort'],4)}</td>"
                    f"<td>{int(r['n_cohorts_label_p<0.05'])}</td>"
                    f"<td>{fmt(r['p_label_Jan'],3)}/{fmt(r['p_label_Feb'],3)}/{fmt(r['p_label_Apr'],3)}/{fmt(r['p_label_May'],3)}</td></tr>")
    html.append("</table>")
    # 类别参数表
    html.append("<h2>3. 类别扫描参数：各队列最常见取值 + 跨队列 Cramér's V</h2>")
    html.append("<table><tr><th>参数</th><th>Jan-26 top</th><th>Feb-26 top</th><th>Apr-26 top</th><th>May-26 top</th>"
                "<th>Cramér's V</th><th>p</th></tr>")
    for _, r in sum_df[sum_df["type"] == "categorical"].iterrows():
        cls = "good" if (not np.isnan(r.get("cramers_p_across_cohort", np.nan)) and r["cramers_p_across_cohort"] > 0.05) else "warn"
        if np.isnan(r.get("cramers_p_across_cohort", np.nan)):
            cls = ""
        html.append(f"<tr class='{cls}'><td><b>{r['param']}</b></td>"
                    f"<td>{r['median_Jan-26']}</td><td>{r['median_Feb-26']}</td>"
                    f"<td>{r['median_Apr-26']}</td><td>{r['median_May-26']}</td>"
                    f"<td>{fmt(r.get('cramers_v_across_cohort', np.nan),3)}</td>"
                    f"<td>{fmt(r.get('cramers_p_across_cohort', np.nan),4)}</td></tr>")
    html.append("</table>")
    # 重点：强度相关参数 × 队列 × 标签
    html.append("<h2>4. 关键强度相关参数：队列 × 标签 中位数（Energy 混杂的直接证据）</h2>")
    key_cols = ["KVP", "mAs_median", "mA_median", "slice_thickness_mm", "pixel_area_mm2", "recon_diameter_mm"]
    html.append("<table><tr><th>参数</th><th>队列</th><th>Label0</th><th>Label1</th><th>Label2</th><th>KW p (队列内)</th></tr>")
    for c in key_cols:
        if c not in odf.columns:
            continue
        for cohort in ["Jan-26", "Feb-26", "Apr-26", "May-26"]:
            m = odf["cohort"] == cohort
            vals = {}
            for l in [0, 1, 2]:
                sub = pd.to_numeric(odf[m & (odf["label"] == l)][c], errors="coerce")
                vals[l] = sub.median() if sub.notna().any() else np.nan
            p = kruskal_p([pd.to_numeric(odf[m & (odf["label"] == l)][c], errors="coerce") for l in [0, 1, 2]])
            cls = "bad" if (not np.isnan(p) and p < 0.05) else ""
            html.append(f"<tr class='{cls}'><td><b>{c}</b></td><td>{cohort}</td>"
                        f"<td>{fmt(vals[0])}</td><td>{fmt(vals[1])}</td><td>{fmt(vals[2])}</td>"
                        f"<td>{fmt(p,4)}</td></tr>")
    html.append("</table>")
    html.append("<h2>5. 结论（自动摘要）</h2><ul>")
    sig_num = sum_df[(sum_df["type"] == "numeric") & (sum_df["kruskal_p_across_cohort"] < 0.05)]
    lab_sig = sum_df[(sum_df["type"] == "numeric") & (sum_df["min_p_label_within_cohort"] < 0.05)]
    html.append(f"<li>跨队列显著差异的数值参数：{len(sig_num)} 个（{', '.join(sig_num['param'].tolist()) if len(sig_num) else '无'}）。</li>")
    html.append(f"<li>队列内与标签显著相关的数值参数：{len(lab_sig)} 个（{', '.join(lab_sig['param'].tolist()) if len(lab_sig) else '无'}）→ 协议-标签混杂{'存在风险' if len(lab_sig) else '未见'}。</li>")
    for c in cat_cols:
        if c in sum_df["param"].values:
            v = sum_df.loc[sum_df["param"] == c, "cramers_v_across_cohort"].iloc[0]
            p = sum_df.loc[sum_df["param"] == c, "cramers_p_across_cohort"].iloc[0]
            if not np.isnan(v):
                html.append(f"<li>类别参数 <b>{c}</b>：Cramér's V={v:.3f} (p={p:.3g}) → {'各队列协议不同' if p < 0.05 else '各队列一致'}。</li>")
    html.append("</ul>")
    html.append("</body></html>")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
    print("report =", html_path)


if __name__ == "__main__":
    main_safe()
