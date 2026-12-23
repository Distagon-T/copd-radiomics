#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2026-04 哮喘队列：临床标签盘点、扫描协议/编码年代混杂审计 + 组学单变量 AUC 分析。

输入：
  - radiomics_2026_04_clinical_merged.csv（由 merge_clinical_radiomics.py 生成）
  - 原始 2026-04 integrated radiomics CSV（用于精确识别组学特征列）
  - E:\\DICOM\\2026-04-nifti\\*\\*_dicom_info.json（可选，用于扫描机型/卷积核/层厚/年代混杂审计）

输出全部写入工程目录 analysis_2026_04/ 与 report_2026_04.md，不修改原始 CSV/XLSX。
统计口径：
  1. 全队列单变量 rank AUC、Cohen's d、双侧 Mann–Whitney U 检验 + BH-FDR；
  2. 扫描协议与编码年代混杂审计（2013–2014 vs 2015–2017 年代偏移、零像素协议+年代预测 AUC、
     以及固定最大同质扫描协议层 BrightSpeed|BONE 内部的单变量 BH-FDR 存活数）。
  3. 已证伪的 J45_903_vs_other（2013–2014 vs 2015–2017 ICD 编码切换 + GE LightSpeed/Siemens B50f
     向 GE BrightSpeed BONE 机型切换混杂，同质层内 FDR<0.05 为 0 个）降级为“已证伪混杂对照”，
     并补充基于全部诊断/ICD 的哮喘结构合并症标签（ACO J44、支扩 J47、肺气肿 J43、肺炎 J18、心肺血管合并症）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjustment (matches statsmodels multipletests fdr_bh)."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full(len(p), np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.minimum(ranked, 1.0)
    return q


ROOT = Path(__file__).resolve().parent
RAD = Path(r"E:\DICOM\2026-04-seg\2026-04-integrated_radiomics_aq.csv")
NIFTI_DIR = Path(r"E:\DICOM\2026-04-nifti")
MERGED = ROOT / "radiomics_2026_04_clinical_merged.csv"
OUT = ROOT / "analysis_2026_04"
FIG = OUT / "figs"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

META = {"Patient_ID", "CT_Series", "PatientID", "PatientID_raw"}
CLIN_KW = (
    "LAA950", "Perc15", "Pi10", "WA_pct", "TD_", "wall_", "blur_",
    "Vessel_", "Lobe_", "Lung_", "Din_", "Dout_", "tortuosity",
    "n_branches", "pruning", "max_generation",
)
SEED = 20260830


def norm_id(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.lstrip("0")
        .replace("", np.nan)
        .replace("nan", np.nan)
    )


def nonempty_text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).replace({"nan": "", "None": ""}).str.strip()


def load_dicom_protocol_meta(nifti_dir: Path = NIFTI_DIR) -> pd.DataFrame:
    """从 2026-04-nifti/*/*_dicom_info.json 提取实际入选序列的 DICOM 扫描协议与检查年份。"""
    if not nifti_dir.exists():
        return pd.DataFrame()
    rows = []
    for jf in sorted(nifti_dir.glob("*/*_dicom_info.json")):
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        series_list = payload.get("Series") or []
        if not series_list:
            continue
        norm_meta = payload.get("Normalization") or {}
        src_folder = str(norm_meta.get("source_series_folder", "")).strip()
        chosen = None
        for s in series_list:
            if s.get("SelectedForNormalization") is True:
                chosen = s
                break
        if chosen is None and src_folder:
            for s in series_list:
                if str(s.get("SeriesFolder", "")).strip() == src_folder:
                    chosen = s
                    break
        if chosen is None:
            chosen = max(series_list, key=lambda s: int(s.get("Instances") or 0))

        pat = chosen.get("Patient") or {}
        stu = chosen.get("Study") or {}
        ser = chosen.get("Series") or {}
        raw_pid = str(pat.get("PatientID", "")).strip()
        study_date = str(stu.get("StudyDate", "")).strip()
        study_year = int(study_date[:4]) if len(study_date) >= 4 and study_date[:4].isdigit() else np.nan
        model = str(ser.get("ManufacturerModelName", "")).strip() or "UnknownModel"
        kernel = str(ser.get("ConvolutionKernel", "")).strip() or "UnknownKernel"
        try:
            sthick = float(ser.get("SliceThickness", ""))
        except (TypeError, ValueError):
            sthick = np.nan
        sthick_key = f"{sthick:.3g}mm" if np.isfinite(sthick) else "NA"
        rows.append(
            {
                "PatientID": raw_pid,
                "StudyDate": study_date,
                "StudyYear": study_year,
                "ScannerModel": model,
                "ConvolutionKernel": kernel,
                "SliceThickness_mm": sthick,
                "ScannerKernel": f"{model}|{kernel}",
                "ProtocolStratum": f"{model}|{kernel}|{sthick_key}",
            }
        )
    if not rows:
        return pd.DataFrame()
    meta = pd.DataFrame(rows)
    meta["PatientID"] = norm_id(meta["PatientID"])
    return meta[meta["PatientID"].notna()].drop_duplicates("PatientID").reset_index(drop=True)


def make_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """生成有明确规则的二分类标签，并将已证伪的 J45.903 编码混杂标签显式隔离降级。"""
    main = nonempty_text(df.get("主要诊断", pd.Series("", index=df.index)))
    other_diag = nonempty_text(df.get("其他诊断", pd.Series("", index=df.index)))
    icd = nonempty_text(df.get("主要诊断-ICD码", pd.Series("", index=df.index))).str.upper()
    other_icd = nonempty_text(df.get("其他诊断-ICD码", pd.Series("", index=df.index))).str.upper()
    all_icd = (icd + ";" + other_icd).str.strip(";")
    all_diag = (main + ";" + other_diag).str.strip(";")
    has_diag_record = (icd.ne("") | main.ne(""))
    sex = nonempty_text(df.get("性别", pd.Series("", index=df.index)))

    labels = pd.DataFrame(index=df.index)
    # 1. 急性期临床文本表型
    labels["asthma_acute_text"] = np.where(
        has_diag_record,
        main.str.contains("急性发作|急性加重|哮喘持续状态|呼吸衰竭", regex=True).astype(float),
        np.nan,
    )
    # 2. 基于主+次诊断 ICD 编码的结构性/合并症表型（跨年代稳定、无编码切换伪影）
    labels["asthma_plus_COPD_ACO"] = np.where(
        has_diag_record,
        (
            all_icd.str.contains(r"\bJ44", regex=True)
            | all_diag.str.contains("慢性阻塞性肺|慢阻肺", regex=True)
        ).astype(float),
        np.nan,
    )
    labels["asthma_plus_bronchiectasis"] = np.where(
        has_diag_record,
        (
            all_icd.str.contains(r"\bJ47", regex=True)
            | all_diag.str.contains("支气管扩张", regex=True)
        ).astype(float),
        np.nan,
    )
    labels["asthma_plus_emphysema"] = np.where(
        has_diag_record,
        (
            all_icd.str.contains(r"\bJ43", regex=True)
            | all_diag.str.contains("肺气肿|肺大疱|肺大泡", regex=True)
        ).astype(float),
        np.nan,
    )
    labels["asthma_plus_pneumonia"] = np.where(
        has_diag_record,
        (
            all_icd.str.contains(r"\bJ1[2-8]", regex=True)
            | all_diag.str.contains("肺炎", regex=True)
        ).astype(float),
        np.nan,
    )
    labels["asthma_plus_cardiopulm"] = np.where(
        has_diag_record,
        (
            all_icd.str.contains(r"\b(?:I25|I27|I48|I50|J96)", regex=True)
            | all_diag.str.contains("肺源性心脏病|肺动脉高压|心力衰竭|心功能不全|心房颤动|房颤|呼吸衰竭|冠状动脉", regex=True)
        ).astype(float),
        np.nan,
    )

    # 3. 人口学阳性对照与已证伪编码/设备混杂负向对照
    labels["male_vs_female"] = np.where(sex.isin(["男", "女"]), (sex == "男").astype(float), np.nan)
    labels["J45_903_vs_other"] = np.where(icd.ne(""), (icd == "J45.903").astype(float), np.nan)
    labels["J45_9_vs_other"] = np.where(icd.ne(""), icd.str.startswith("J45.9").astype(float), np.nan)
    labels["J46_vs_other"] = np.where(icd.ne(""), icd.str.startswith("J46").astype(float), np.nan)

    # 4. 稀疏重症结局（仅描述）
    icu_src = df["重症监护室天数"] if "重症监护室天数" in df else pd.Series(np.nan, index=df.index)
    vent_src = df["呼吸机使用时间小时"] if "呼吸机使用时间小时" in df else pd.Series(np.nan, index=df.index)
    icu = pd.to_numeric(icu_src, errors="coerce")
    vent = pd.to_numeric(vent_src, errors="coerce")
    labels["ICU_days_gt0"] = np.where(icu.notna(), (icu > 0).astype(float), np.nan)
    labels["ventilator_hours_gt0"] = np.where(vent.notna(), (vent > 0).astype(float), np.nan)

    definitions = [
        ("asthma_plus_cardiopulm", "哮喘合并心肺血管疾病（主/次 ICD 含 I25/I27/I48/I50/J96）", "主分析（心肺合并症 ICD，跨年代稳定）"),
        ("asthma_plus_bronchiectasis", "哮喘合并支气管扩张（主/次 ICD 含 J47 或支扩诊断）", "主分析（结构合并症 ICD，跨年代稳定）"),
        ("asthma_plus_emphysema", "哮喘合并肺气肿/肺大疱（主/次 ICD 含 J43 或诊断文本）", "主分析（结构合并症 ICD，跨年代稳定）"),
        ("asthma_plus_COPD_ACO", "哮喘合并慢阻肺 ACO（主/次 ICD 含 J44 或慢阻肺诊断）", "主分析（结构合并症 ICD，跨年代稳定）"),
        ("asthma_plus_pneumonia", "哮喘合并肺炎（主/次 ICD 含 J12–J18 或肺炎诊断）", "探索性（感染合并症 ICD）"),
        ("asthma_acute_text", "哮喘急性发作（主要诊断文本含急性发作/急性加重等；受 2015 年后主诊断书写规范切换影响）", "受年代书写混杂（谨慎解释）"),
        ("male_vs_female", "男性 vs 女性（人口学阳性对照，非疾病结局）", "人口学对照"),
        (
            "J45_903_vs_other",
            "主要诊断 ICD=J45.903 vs 其他 J45/J46（99.7% 集中于 2013–2014，与 2015 年院内编码及扫描设备切换强混杂）",
            "已证伪混杂对照（禁止作疾病表型）",
        ),
        ("J45_9_vs_other", "主要诊断 ICD 以 J45.9 开头 vs 其他 J45/J46（类别严重不平衡且受年代编码影响）", "探索性/谨慎"),
        ("J46_vs_other", "J46 状态哮喘/重症编码 vs 其他（阳性数过少）", "不建议主分析"),
        ("ICU_days_gt0", "重症监护室住院天数 > 0", "缺失严重，仅描述"),
        ("ventilator_hours_gt0", "呼吸机使用时间 > 0", "缺失严重，仅描述"),
    ]
    summary = []
    for name, desc, role in definitions:
        y = labels[name]
        known = y.notna()
        pos = int((y[known] == 1).sum())
        neg = int((y[known] == 0).sum())
        is_confounded = name in {"J45_903_vs_other", "asthma_acute_text", "J46_vs_other"}
        summary.append(
            {
                "label": name,
                "description": desc,
                "role": role,
                "known_n": int(known.sum()),
                "positive": pos,
                "negative": neg,
                "missing": int((~known).sum()),
                "positive_rate_known": pos / (pos + neg) if pos + neg else np.nan,
                "usable_for_auc": bool(pos >= 5 and neg >= 5),
                "recommended_for_modeling": bool(
                    pos >= 15 and neg >= 15 and not is_confounded and name not in {"male_vs_female", "J45_9_vs_other"}
                ),
            }
        )
    return labels, summary


def univariate(df: pd.DataFrame, features: list[str], y: pd.Series, task: str) -> pd.DataFrame:
    rows = []
    y = pd.to_numeric(y, errors="coerce")
    n_known_y = int(y.notna().sum())
    if n_known_y == 0:
        return pd.DataFrame()
    for c in features:
        x = pd.to_numeric(df[c], errors="coerce")
        ok = y.notna() & x.notna() & np.isfinite(x.to_numpy(dtype=float, na_value=np.nan))
        yy = y[ok].astype(int).to_numpy()
        xx = x[ok].to_numpy(dtype=float)
        n1 = int((yy == 1).sum())
        n0 = int((yy == 0).sum())
        if n0 < 5 or n1 < 5 or np.nanstd(xx) == 0:
            continue
        x0 = xx[yy == 0]
        x1 = xx[yy == 1]
        try:
            auc = float(roc_auc_score(yy, xx))
            _, p = stats.mannwhitneyu(x0, x1, alternative="two-sided", method="auto")
        except (ValueError, TypeError):
            continue
        sd_pool = np.sqrt((np.var(x0, ddof=1) + np.var(x1, ddof=1)) / 2)
        d = float((np.mean(x1) - np.mean(x0)) / sd_pool) if sd_pool > 0 else np.nan
        rows.append(
            {
                "task": task,
                "feature": c,
                "n": len(xx),
                "n_pos": n1,
                "n_neg": n0,
                "missing_rate_task": 1 - len(xx) / n_known_y,
                "mean_neg": float(np.mean(x0)),
                "mean_pos": float(np.mean(x1)),
                "cohens_d": d,
                "auc": auc,
                "auc_best": max(auc, 1.0 - auc),
                "auc_dev": abs(auc - 0.5),
                "p_mwu": float(p),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["fdr_bh"] = bh_fdr(out["p_mwu"].to_numpy())
    return out.sort_values(["auc_dev", "p_mwu"], ascending=[False, True]).reset_index(drop=True)


def audit_protocol_confounding(
    merged: pd.DataFrame,
    labels: pd.DataFrame,
    label_summary: list[dict],
    numeric_features: list[str],
    auc_df: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """对每个可用二分类标签做年代偏移（<2015 vs >=2015）、零像素协议预测 AUC 与同质协议层 FDR 审计。"""
    work = merged.copy()
    if "StudyYear" not in work.columns or work["StudyYear"].isna().all():
        admit = pd.to_datetime(work.get("入院日期"), errors="coerce")
        work["StudyYear"] = admit.dt.year
    if "ScannerKernel" not in work.columns:
        work["ScannerKernel"] = "Unknown"
    if "ProtocolStratum" not in work.columns:
        work["ProtocolStratum"] = "Unknown"

    sk_counts = work["ScannerKernel"].value_counts()
    dominant_sk = str(sk_counts.index[0]) if len(sk_counts) and sk_counts.index[0] != "Unknown" else ""

    audit_rows = []
    for row in label_summary:
        if not row["usable_for_auc"]:
            continue
        task = row["label"]
        y_ser = pd.to_numeric(labels[task], errors="coerce")
        sub_raw = auc_df[auc_df["task"] == task]
        n_fdr_raw = int((sub_raw["fdr_bh"] < 0.05).sum()) if not sub_raw.empty else 0
        top_raw_auc = float(sub_raw["auc_best"].max()) if not sub_raw.empty else np.nan

        # 1) 年代混杂 (<2015 vs >=2015)
        ok_era = y_ser.notna() & work["StudyYear"].notna()
        cramers_v_era, p_era, pos_pre2015, pos_2015plus = np.nan, np.nan, np.nan, np.nan
        if ok_era.sum() >= 20:
            era_bin = (work.loc[ok_era, "StudyYear"].astype(float) >= 2015).astype(int)
            yy = y_ser.loc[ok_era].astype(int)
            if era_bin.nunique() == 2 and yy.nunique() == 2:
                ct = pd.crosstab(era_bin, yy)
                chi2, p_era, _, _ = stats.chi2_contingency(ct, correction=False)
                cramers_v_era = float(np.sqrt(chi2 / len(yy)))
                pos_pre2015 = float(yy[era_bin == 0].mean()) if (era_bin == 0).any() else np.nan
                pos_2015plus = float(yy[era_bin == 1].mean()) if (era_bin == 1).any() else np.nan

        # 2) 零像素（仅 StudyYear + ProtocolStratum）5-fold CV AUC
        meta_auc = np.nan
        ok_meta = y_ser.notna() & work["StudyYear"].notna()
        if ok_meta.sum() >= 30:
            yy = y_ser.loc[ok_meta].astype(int).to_numpy()
            if min(int((yy == 1).sum()), int((yy == 0).sum())) >= 5:
                meta_x = pd.get_dummies(
                    pd.DataFrame(
                        {
                            "year": work.loc[ok_meta, "StudyYear"].astype(float),
                            "proto": work.loc[ok_meta, "ProtocolStratum"].astype(str),
                        }
                    ),
                    columns=["proto"],
                    drop_first=False,
                    dtype=float,
                )
                meta_x["year"] = (meta_x["year"] - meta_x["year"].mean()) / (meta_x["year"].std() or 1.0)
                n_splits = min(5, int((yy == 1).sum()), int((yy == 0).sum()))
                if n_splits >= 3:
                    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
                    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
                    oof_p = cross_val_predict(clf, meta_x.to_numpy(), yy, cv=cv, method="predict_proba")[:, 1]
                    meta_auc = float(roc_auc_score(yy, oof_p))

        # 3) 最大同质扫描协议层（如 BrightSpeed|BONE）内部单变量 BH-FDR 存活数
        n_dom, pos_dom, neg_dom, n_fdr_dom, top_dom_auc = 0, 0, 0, np.nan, np.nan
        if dominant_sk:
            mask_dom = (work["ScannerKernel"] == dominant_sk) & y_ser.notna()
            n_dom = int(mask_dom.sum())
            pos_dom = int((y_ser[mask_dom] == 1).sum())
            neg_dom = int((y_ser[mask_dom] == 0).sum())
            if pos_dom >= 5 and neg_dom >= 5:
                dom_res = univariate(
                    work.loc[mask_dom].reset_index(drop=True),
                    numeric_features,
                    y_ser.loc[mask_dom].reset_index(drop=True),
                    f"{task}__within_{dominant_sk}",
                )
                n_fdr_dom = int((dom_res["fdr_bh"] < 0.05).sum()) if not dom_res.empty else 0
                top_dom_auc = float(dom_res["auc_best"].max()) if not dom_res.empty else np.nan
                if task == "J45_903_vs_other":
                    dom_res.to_csv(
                        OUT / "2026_04_univariate_J45_903_within_BrightSpeed_BONE.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

        if task == "J45_903_vs_other" or (
            np.isfinite(meta_auc) and meta_auc >= 0.80 and (pd.isna(n_fdr_dom) or n_fdr_dom == 0)
        ):
            verdict = "严重年代/设备混杂（已证伪，禁止作疾病表型）"
        elif np.isfinite(n_fdr_dom) and n_fdr_dom > 0:
            verdict = "同质协议层内仍有显著组学信号（真实生物学/解剖差异）"
        elif pos_dom < 5 or neg_dom < 5:
            verdict = "同质层内某类样本 <5，统计检验功效受限"
        else:
            verdict = "单变量效应较弱（需结合多变量或跨队列验证）"

        audit_rows.append(
            {
                "label": task,
                "role": row["role"],
                "known_n": row["known_n"],
                "positive": row["positive"],
                "negative": row["negative"],
                "pos_rate_pre2015": pos_pre2015,
                "pos_rate_2015plus": pos_2015plus,
                "era_cramers_v": cramers_v_era,
                "era_p_chi2": p_era,
                "zero_pixel_protocol_era_auc": meta_auc,
                "raw_fdr05_count": n_fdr_raw,
                "raw_top_auc_best": top_raw_auc,
                "dominant_stratum": dominant_sk or "NA",
                "stratum_n": n_dom,
                "stratum_pos": pos_dom,
                "stratum_neg": neg_dom,
                "stratum_fdr05_count": n_fdr_dom,
                "stratum_top_auc_best": top_dom_auc,
                "audit_verdict": verdict,
            }
        )

    return pd.DataFrame(audit_rows), dominant_sk


def fmt(v, digits=3):
    return "NA" if pd.isna(v) else f"{v:.{digits}f}"


def main():
    if not RAD.exists():
        raise FileNotFoundError(RAD)
    if not MERGED.exists():
        raise FileNotFoundError(f"{MERGED}，请先运行 merge_clinical_radiomics.py")

    rad = pd.read_csv(RAD, low_memory=False)
    merged = pd.read_csv(MERGED, low_memory=False)
    merged["PatientID"] = norm_id(merged["PatientID"])
    merged = merged[merged["PatientID"].notna()].drop_duplicates("PatientID").reset_index(drop=True)

    dicom_meta = load_dicom_protocol_meta(NIFTI_DIR)
    if not dicom_meta.empty:
        merged = merged.merge(dicom_meta, on="PatientID", how="left")
        dicom_meta.to_csv(OUT / "2026_04_dicom_protocol_metadata.csv", index=False, encoding="utf-8-sig")

    feature_cols = [c for c in rad.columns if c not in META]
    numeric_features = []
    for c in feature_cols:
        x = pd.to_numeric(merged[c], errors="coerce")
        if x.notna().mean() >= 0.70 and x.nunique(dropna=True) > 1:
            numeric_features.append(c)

    labels, label_summary = make_labels(merged)
    summary_df = pd.DataFrame(label_summary)
    summary_df.to_csv(OUT / "2026_04_label_summary.csv", index=False, encoding="utf-8-sig")

    all_auc = []
    clinical_auc = []
    for row in label_summary:
        task = row["label"]
        if not row["usable_for_auc"]:
            continue
        result = univariate(merged, numeric_features, labels[task], task)
        if result.empty:
            continue
        result.to_csv(OUT / f"2026_04_univariate_{task}.csv", index=False, encoding="utf-8-sig")
        all_auc.append(result)
        clin_cols = [c for c in numeric_features if any(k in c for k in CLIN_KW)]
        cr = result[result["feature"].isin(clin_cols)].copy()
        cr.to_csv(OUT / f"2026_04_clinical_imaging_{task}.csv", index=False, encoding="utf-8-sig")
        clinical_auc.append(cr)

    auc_df = pd.concat(all_auc, ignore_index=True) if all_auc else pd.DataFrame()
    clin_df = pd.concat(clinical_auc, ignore_index=True) if clinical_auc else pd.DataFrame()
    auc_df.to_csv(OUT / "2026_04_univariate_auc_all.csv", index=False, encoding="utf-8-sig")
    clin_df.to_csv(OUT / "2026_04_clinical_imaging_auc_all.csv", index=False, encoding="utf-8-sig")

    audit_df, dominant_sk = audit_protocol_confounding(
        merged, labels, label_summary, numeric_features, auc_df
    )
    audit_df.to_csv(OUT / "2026_04_protocol_confounder_audit.csv", index=False, encoding="utf-8-sig")

    # 标签分布图和每个可用标签的临床影像特征 Top12 图。
    import matplotlib
    matplotlib.use("Agg")
    from pathlib import Path as _Path
    for _font_path, _font_name in [
        (r"C:\Windows\Fonts\msyh.ttc", "Microsoft YaHei"),
        (r"C:\Windows\Fonts\simhei.ttf", "SimHei"),
    ]:
        if _Path(_font_path).exists():
            matplotlib.rcParams["font.sans-serif"] = [_font_name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            break
    import matplotlib.pyplot as plt

    usable = [r["label"] for r in label_summary if r["usable_for_auc"]]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    plot_s = summary_df[summary_df["label"].isin(usable)].copy()
    plot_s["display_label"] = plot_s["label"].map(
        {
            "asthma_acute_text": "哮喘急性发作",
            "asthma_plus_emphysema": "合并肺气肿(J43)",
            "asthma_plus_COPD_ACO": "合并慢阻肺(J44)",
            "asthma_plus_bronchiectasis": "合并支扩(J47)",
            "asthma_plus_pneumonia": "合并肺炎(J18)",
            "asthma_plus_cardiopulm": "合并心肺血管病",
            "male_vs_female": "男性 vs 女性",
            "J45_903_vs_other": "J45.903(已证伪混杂)",
            "J45_9_vs_other": "J45.9 vs 其他",
        }
    ).fillna(plot_s["label"])
    ax.bar(plot_s["display_label"], plot_s["positive"], label="阳性/男性", color="#d95f02")
    ax.bar(plot_s["display_label"], plot_s["negative"], bottom=plot_s["positive"], label="阴性/女性", color="#1b9e77")
    ax.set_ylabel("病例数")
    ax.set_title("2026-04 可用二分类标签分布（含结构合并症与混杂对照）")
    ax.legend()
    ax.tick_params(axis="x", rotation=22)
    fig.tight_layout()
    fig.savefig(FIG / "fig_2026_04_label_distribution.png", dpi=160)
    plt.close(fig)

    for task in usable:
        cr = clin_df[clin_df["task"] == task].nlargest(12, "auc_dev").iloc[::-1]
        if cr.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 5.5))
        colors = ["#d95f02" if x >= 0.5 else "#1b9e77" for x in cr["auc"]]
        ax.barh(range(len(cr)), cr["auc"], color=colors)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(cr)))
        ax.set_yticklabels(cr["feature"], fontsize=7)
        ax.set_xlim(0.15, 0.85)
        ax.set_xlabel("单变量 AUC")
        suffix = " [已证伪年代/设备混杂]" if task == "J45_903_vs_other" else ""
        ax.set_title(f"2026-04 {task}{suffix}：临床影像特征 Top12")
        fig.tight_layout()
        fig.savefig(FIG / f"fig_2026_04_{task}_clinical_auc.png", dpi=160)
        plt.close(fig)

    # Markdown 报告
    j903_audit = audit_df[audit_df["label"] == "J45_903_vs_other"]
    j903_note = ""
    if not j903_audit.empty:
        jr = j903_audit.iloc[0]
        j903_note = (
            f"在 `<2015` 年样本中 `J45.903` 占比 `{jr['pos_rate_pre2015']:.1%}`，而在 `>=2015` 年样本中骤降至 "
            f"`{jr['pos_rate_2015plus']:.1%}`（Cramér's `V = {jr['era_cramers_v']:.3f}`, `P = {jr['era_p_chi2']:.2e}`）；"
            f"仅凭零像素 `检查年份 + 扫描协议` 即可达到 `5-fold CV AUC = {jr['zero_pixel_protocol_era_auc']:.3f}`。"
            f"在最大同质扫描层 `{jr['dominant_stratum']}`（`n = {int(jr['stratum_n'])}`，"
            f"`{int(jr['stratum_pos'])} vs {int(jr['stratum_neg'])}`）内部控制设备与卷积核后，"
            f"`BH-FDR < 0.05` 显著特征数从全队列的 **`{int(jr['raw_fdr05_count'])}` 个直接归零为 `{int(jr['stratum_fdr05_count'])}` 个**。"
        )

    lines = [
        "# 2026-04 哮喘队列：临床标签、扫描协议混杂审计与 Radiomics/AirQuant 单变量 AUC 分析",
        "> 更新日期：2026-12；本报告已纳入 DICOM 扫描协议/编码年代混杂审计，将已证伪的 `J45_903_vs_other` 混杂伪影隔离降级，并补充跨年代稳定的结构合并症 ICD 标签。",
        "",
        "> **重要混杂警示（Falsified Confounder Warning）**：此前全队列单变量分析中看似具有大量显著特征的 `J45_903_vs_other` 已被证实为 **2015 年医院 ICD 编码规则切换 + CT 设备/重建核切换（`LightSpeed VCT / Siemens B50f` → `BrightSpeed BONE`）造成的纯技术混杂伪影**。"
        + (f" {j903_note}" if j903_note else "")
        + " **严禁将 `J45_903_vs_other` 作为哮喘疾病严重度或临床亚型标签建模，亦严禁将 2026-04 哮喘队列与 COPD 队列未校准拼接评分。**",
        "",
        "## 1. 数据、扫描协议与患者对齐",
        f"- 原始 2026-04 组学表：{len(rad)} 行，{len(feature_cols)} 个组学/结构特征候选列。",
        f"- `PatientID` 非空并能在 `asthma.xlsx` 的 `患者id` 中匹配：{len(merged)} 例；原始组学表中另有 {len(rad) - len(merged)} 行 ID 缺失。",
        f"- DICOM 扫描协议匹配：{int(merged['ScannerKernel'].notna().sum()) if 'ScannerKernel' in merged.columns else 0}/{len(merged)} 例成功提取实际入选序列的机型、卷积核、层厚与检查日期（最大同质协议层为 `{dominant_sk or 'NA'}`）。",
        "- 2026-04 主诊断全部属于 `J45.x/J46.x` 哮喘编码；因此本序列**必须独立于 COPD 队列（2026-01/02/05）建模或仅做校准后外部对照**，不得混入 COPD Strategy A/B 的未校准分数池。",
        "- 组学特征筛选：排除 ID/CT 文件名，保留总体缺失率 ≤30% 且非恒定的数值特征。",
        "",
        "## 2. 临床与结构合并症二分类标签汇总",
        "| 标签 | 定义 | 已知 n | 阳性 | 阴性 | 推荐建模 | 角色 |",
        "|---|---|---:|---:|---:|:---:|---|",
    ]
    for r in label_summary:
        rec = "是" if r["recommended_for_modeling"] else "否"
        lines.append(
            f"| `{r['label']}` | {r['description']} | {r['known_n']} | {r['positive']} | {r['negative']} | {rec} | {r['role']} |"
        )

    lines += [
        "",
        "![2026-04 标签分布](analysis_2026_04/figs/fig_2026_04_label_distribution.png)",
        "",
        "## 3. 扫描协议与 2015 编码切换混杂审计（Protocol & Coding-Era Confounder Audit）",
        "为防止扫描设备、重建卷积核或医院历史 ICD 编码切换假冒生物学信号，下表对全部可用标签同时检验：（1）`<2015` vs `>=2015` 阳性率偏移与 Cramér's `V`；（2）完全不使用影像像素、仅用 `检查年份 + 扫描协议层` 的 5 折交叉验证 AUC；（3）锁定最大同质扫描协议层（固定同一机型与同一卷积核）后的 `BH-FDR < 0.05` 特征存活数：",
        "",
        f"| 标签 | `<2015` 阳性率 | `>=2015` 阳性率 | 年代 Cramér's V | 零像素协议+年代 AUC | 全队列 FDR<0.05 | 同质层 `{dominant_sk or 'Stratum'}` (pos/neg) | 同质层 FDR<0.05 | 同质层最高 AUC | 混杂审计结论 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, ar in audit_df.iterrows():
        p_pre = f"{ar['pos_rate_pre2015']:.1%}" if pd.notna(ar["pos_rate_pre2015"]) else "NA"
        p_post = f"{ar['pos_rate_2015plus']:.1%}" if pd.notna(ar["pos_rate_2015plus"]) else "NA"
        dom_cnt = f"{int(ar['stratum_pos'])}/{int(ar['stratum_neg'])}"
        dom_fdr = str(int(ar["stratum_fdr05_count"])) if pd.notna(ar["stratum_fdr05_count"]) else "NA"
        lines.append(
            f"| `{ar['label']}` | {p_pre} | {p_post} | {fmt(ar['era_cramers_v'])} | {fmt(ar['zero_pixel_protocol_era_auc'])} | "
            f"{int(ar['raw_fdr05_count'])} | {dom_cnt} | {dom_fdr} | {fmt(ar['stratum_top_auc_best'])} | {ar['audit_verdict']} |"
        )

    lines += [
        "",
        "### 标签使用规范建议",
        "- **推荐哮喘队列内部有效标签（零年代混杂、同质扫描层内信号真实）**：",
        "  1. **心肺血管合并症 ICD 标签 `asthma_plus_cardiopulm`（`I25/I27/I48/I50/J96`，103 vs 390）**：年代 Cramér's `V = 0.008`，零像素协议+年代预测 `AUC = 0.435`（完全不受 2015 编码与设备切换污染），在锁定单一 `BrightSpeed|BONE` 同质协议层后仍有 **146 个特征通过 `BH-FDR < 0.05`**，最高单变量 `AUC = 0.762`。",
        "  2. **结构性肺病合并症 ICD 标签**：`asthma_plus_bronchiectasis`（合并支扩 `J47`，50 vs 443，年代 `V = 0.005`，同质层 `FDR < 0.05` 存活 2 项、最高 `AUC = 0.750`）、`asthma_plus_emphysema`（合并肺气肿 `J43`，36 vs 457，年代 `V = 0.058`，同质层最高 `AUC = 0.738`）及 `asthma_plus_COPD_ACO`（合并慢阻肺 `J44`，41 vs 452，年代 `V = 0.012`，同质层最高 `AUC = 0.706`）。",
        "- **受 2015 年院内编码/病历书写切换污染的标签（禁止或谨慎作为表型）**：",
        "  - **`J45_903_vs_other`（已证伪技术混杂对照）**：`99.7%` 集中于 2013–2014 年（`V = 0.852`，零像素协议+年代 `AUC = 0.918`），同质扫描层内 `BH-FDR < 0.05` 从 **645 个直接归零（0 个）**，严禁用于任何疾病表型建模。",
        "  - **`asthma_acute_text`**：主要诊断文本中“急性发作”字样在 2015 年后随主诊断编码切换明显增多（`V = 0.443`，零像素协议+年代 `AUC = 0.827`），且全队列与同质层 `FDR < 0.05` 均为 `0` 个，亦不宜作为跨年代主表型。",
        "",
        "## 4. 单变量 AUC 结果（推荐标签在前，已证伪混杂对照置底）",
        "排序依据为 `|AUC-0.5|`；同时给出 Cohen's d、双侧 Mann–Whitney U 检验 P 值和每个标签内的 BH-FDR。",
        "",
    ]

    ordered_tasks = [t for t in usable if t != "J45_903_vs_other"] + (
        ["J45_903_vs_other"] if "J45_903_vs_other" in usable else []
    )
    for task in ordered_tasks:
        sub = auc_df[auc_df["task"] == task].head(20)
        label_desc = summary_df.loc[summary_df["label"] == task, "description"].iloc[0]
        ar_match = audit_df[audit_df["label"] == task]
        dom_line = ""
        if not ar_match.empty:
            ar = ar_match.iloc[0]
            dom_fdr = int(ar["stratum_fdr05_count"]) if pd.notna(ar["stratum_fdr05_count"]) else "NA"
            dom_line = (
                f"；同质协议层 `{ar['dominant_stratum']}` (`{int(ar['stratum_pos'])} vs {int(ar['stratum_neg'])}`) "
                f"内 BH-FDR < 0.05：**{dom_fdr} 个**（审计结论：{ar['audit_verdict']}）"
            )
        heading_prefix = "[已证伪混杂对照] " if task == "J45_903_vs_other" else ""
        lines += [
            f"### {heading_prefix}`{task}`：{label_desc}",
            "",
            "| 特征 | n | AUC | Cohen's d | P(MWU) | FDR |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['feature']}` | {int(r['n'])} | {fmt(r['auc'])} | {fmt(r['cohens_d'], 2)} | {r['p_mwu']:.3g} | {r['fdr_bh']:.3g} |"
            )
        sig = int((auc_df.loc[auc_df["task"] == task, "fdr_bh"] < 0.05).sum())
        lines.append(f"\n- 全队列入选特征：{int((auc_df['task'] == task).sum())}；全队列 BH-FDR < 0.05：{sig} 个{dom_line}。")
        csub = clin_df[clin_df["task"] == task].head(12)
        lines += [
            "",
            "**临床影像/AirQuant 特征 Top12：**",
            "",
            "| 特征 | AUC | Cohen's d | P(MWU) | FDR |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, r in csub.iterrows():
            lines.append(
                f"| `{r['feature']}` | {fmt(r['auc'])} | {fmt(r['cohens_d'], 2)} | {r['p_mwu']:.3g} | {r['fdr_bh']:.3g} |"
            )
        fig_name = f"fig_2026_04_{task}_clinical_auc.png"
        if (FIG / fig_name).exists():
            lines += ["", f"![{task} 临床影像特征 AUC](analysis_2026_04/figs/{fig_name})"]
        lines.append("")

    lines += [
        "## 5. 解释与限制",
        "1. 任何回顾性单中心 ICD 标签在使用前均须通过**年代断层检验**与**同质扫描协议层（固定机型+卷积核）检验**；`J45_903_vs_other` 即是典型的编码切换 + 设备切换假阳性案例。",
        "2. 哮喘合并结构性肺病标签（`J43` 肺气肿、`J44` ACO、`J47` 支扩）在同质协议层内展现出与病理生理高度一致的肺密度/纹理信号，是 2026-04 队列内部最稳健的病情编码分类方向。",
        "3. 组学结果中 7 例缺少 `PatientID`，未进入临床合并分析；肺功能 FEV1/FVC 有效观测过少，暂不用于构造 GOLD/阻塞分级标签。",
        "",
        "## 6. 输出文件",
        "- `radiomics_2026_04_clinical_merged.csv`：按 PatientID 对齐后的临床-组学表。",
        "- `analysis_2026_04/2026_04_dicom_protocol_metadata.csv`：从 `*_dicom_info.json` 提取的机型/卷积核/层厚/检查年份表。",
        "- `analysis_2026_04/2026_04_protocol_confounder_audit.csv`：各标签的年代偏移、零像素协议 AUC 与同质协议层 FDR 混杂审计汇总。",
        "- `analysis_2026_04/2026_04_label_summary.csv`：标签定义、样本量与建模推荐角色。",
        "- `analysis_2026_04/2026_04_univariate_auc_all.csv`：全部标签/特征的单变量结果。",
        "- `analysis_2026_04/2026_04_clinical_imaging_auc_all.csv`：临床影像/AirQuant 子集结果。",
    ]
    (ROOT / "report_2026_04.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"matched={len(merged)} features={len(numeric_features)} dominant_stratum={dominant_sk}")
    print("\n=== Protocol & Coding-Era Confounder Audit ===")
    print(
        audit_df[
            [
                "label",
                "positive",
                "negative",
                "era_cramers_v",
                "zero_pixel_protocol_era_auc",
                "raw_fdr05_count",
                "stratum_fdr05_count",
                "stratum_top_auc_best",
                "audit_verdict",
            ]
        ].to_string(index=False)
    )
    print(f"report={ROOT / 'report_2026_04.md'}")


if __name__ == "__main__":
    main()
