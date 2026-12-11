#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按阶梯式AE风险方案构建四序列PatientID合并大表。

四个输入序列纵向合并，每一行对应一个序列中的一个病人；病人信息表
通过规范化后的 PatientID/患者id 连接。输出保留全部Radiomics/AirQuant
特征、关键原始病历字段、标签及标签判定依据。

默认执行：
    python Analysis/build_ordinal_risk_cohort.py

默认输出到 E:\\DICOM\\results：
    ordinal_risk_all_patients_feature_label.csv
    ordinal_risk_label_summary.csv
    ordinal_risk_unresolved.csv
    ordinal_risk_build_report.md
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(r"E:\DICOM\results")
ROOT = Path(__file__).resolve().parents[1]

AQ_PREFIXES = (
    "TD_", "blur_", "wall_", "WA_", "Din_", "Dout_", "mean_", "Pi10",
    "Vessel_", "Lobe_", "Lung_", "Airway_", "PA_", "Diaphragm_", "pca_",
    "RV_", "LV_", "CAC_", "tortuosity", "n_branches", "pruning",
    "max_generation", "terminal", "generation", "branch", "junction",
)
SOURCE_META = {
    "PatientID", "Patient_ID", "PatientID_raw", "Patient_ID_long", "CT_Series",
    "ICD", "AECOPD", "COPD_BCOS", "label", "Label", "main_diagnosis",
    "J44.0_vs_J44.9", "J44.0_vs_J44.9_label",
}


def norm_col(value) -> str:
    return re.sub(r"[\s_()\-]+", "", str(value)).lower()


def norm_id(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    out = out.str.lstrip("0")
    return out.mask(out.isin(["", "<NA>", "nan", "None"]))


def find_col(columns, exact=(), contains=()):
    cols = list(columns)
    by_norm = {norm_col(c): c for c in cols}
    for key in exact:
        if norm_col(key) in by_norm:
            return by_norm[norm_col(key)]
    for c in cols:
        n = norm_col(c)
        if any(norm_col(k) in n for k in contains):
            return c
    return None


def find_id_col(columns):
    # PatientID优先于Patient_ID：后者在02/05表中通常是CT文件夹名。
    for preferred in ("PatientID", "患者id", "病人id"):
        if preferred in columns:
            return preferred
    return find_col(columns, contains=("patientid", "患者id", "病人id"))


def is_feature_col(col: str) -> bool:
    if col in SOURCE_META or col.startswith("info_"):
        return False
    if "::" in str(col):
        return True
    return any(str(col).startswith(prefix) for prefix in AQ_PREFIXES)


def read_info(path: Path, sheet):
    if sheet is None:
        return None
    return pd.read_excel(path, sheet_name=sheet)


def truthy(value) -> bool:
    if pd.isna(value):
        return False
    s = str(value).strip().lower()
    if s in {"1", "1.0", "true", "yes", "y", "是", "有", "阳性", "阳性(+)"}:
        return True
    return any(k in s for k in ("合并支气管扩张", "支气管扩张", "支扩"))


def number_flag(value):
    try:
        if pd.isna(value):
            return np.nan
        return float(value) > 0
    except (TypeError, ValueError):
        return np.nan


def series_or_blank(df: pd.DataFrame, col, index) -> pd.Series:
    if col is None or col not in df.columns:
        return pd.Series("", index=index, dtype="string")
    return df[col].fillna("").astype("string")


def prepare_cohort(cohort: str, feature_path: Path, info_path: Path | None, sheet):
    feat = pd.read_csv(feature_path, low_memory=False)
    fkey = find_id_col(feat.columns)
    if fkey is None:
        raise ValueError(f"{feature_path} 未找到PatientID列")
    feat = pd.concat([feat, norm_id(feat[fkey]).rename("_key")], axis=1)

    feature_cols = [c for c in feat.columns if is_feature_col(c)]
    if not feature_cols:
        raise ValueError(f"{feature_path} 未识别到组学/AirQuant特征列")

    if cohort == "2026-04":
        # 2026-04文件已经是组学与Asthma.xlsx的合并结果，临床列直接从该文件取出。
        info_id = fkey
        info_cols = [c for c in feat.columns if c not in feature_cols and c not in SOURCE_META and c != "_key"]
        info_copy = feat[info_cols].copy()
        info_copy.columns = [f"info_{c}" for c in info_cols]
        merged = pd.concat([feat, info_copy], axis=1)
        info_output_cols = [f"info_{c}" for c in info_cols]
        info_match = merged["_key"].notna()
    else:
        info_raw = read_info(info_path, sheet)
        info_id = find_id_col(info_raw.columns)
        if info_id is None:
            raise ValueError(f"{info_path} 未找到患者id列")
        info_raw["_key"] = norm_id(info_raw[info_id])
        duplicate_info = int(info_raw["_key"].notna().sum() - info_raw["_key"].dropna().nunique())
        if duplicate_info:
            info_raw = info_raw.drop_duplicates("_key", keep="first")
        info_cols = [c for c in info_raw.columns if c not in {"_key", info_id}]
        info = info_raw[["_key"] + info_cols].copy()
        info_key = "_key"

        # 信息字段统一加info_前缀，避免和组学表中的ICD/AECOPD等源字段混淆。
        rename_info = {c: f"info_{c}" for c in info_cols}
        info = info.rename(columns=rename_info)
        merged = feat.merge(info, left_on="_key", right_on="_key", how="left", suffixes=("", "_info"))
        info_output_cols = list(rename_info.values())
        info_match = merged[info_output_cols].notna().any(axis=1) if info_output_cols else merged["_key"].notna()

    # 从信息列中定位规范标签所需字段；不同序列字段略有差异，按关键词自动识别。
    info_names = info_output_cols
    main_dx = find_col(info_names, contains=("主要诊断",))
    main_icd = find_col(info_names, contains=("主要诊断icd",))
    other_dx = find_col(info_names, contains=("其他诊断",))
    other_icd = find_col(info_names, contains=("其他诊断icd",))
    bcos_col = find_col(info_names, contains=("copd合并支气管扩张", "支气管扩张"))

    dx_main = series_or_blank(merged, main_dx, merged.index)
    dx_other = series_or_blank(merged, other_dx, merged.index)
    icd_main = series_or_blank(merged, main_icd, merged.index)
    icd_other = series_or_blank(merged, other_icd, merged.index)
    source_icd = series_or_blank(merged, "ICD", merged.index)
    all_dx = (dx_main + " " + dx_other).str.upper()
    all_icd = (icd_main + " " + icd_other + " " + source_icd).str.upper()
    all_text = (all_dx + " " + all_icd).str.replace(r"\s+", "", regex=True)

    source_aecopd = merged["AECOPD"].apply(number_flag) if "AECOPD" in merged else pd.Series(np.nan, index=merged.index)
    source_bcos = merged["COPD_BCOS"].apply(number_flag) if "COPD_BCOS" in merged else pd.Series(np.nan, index=merged.index)
    info_bcos = merged[bcos_col].apply(truthy) if bcos_col else pd.Series(False, index=merged.index)

    is_asthma = all_text.str.contains(r"J45|J46|哮喘", regex=True, na=False)
    is_copd = all_text.str.contains(r"J44|慢性阻塞性肺疾病|COPD", regex=True, na=False)
    has_j46 = all_text.str.contains(r"J46", regex=True, na=False)
    has_j440 = all_text.str.contains(r"J44\.0", regex=True, na=False)
    has_j441 = all_text.str.contains(r"J44\.1", regex=True, na=False)
    asthma_acute_text = dx_main.str.contains(r"急性发作|急性加重|哮喘持续状态|呼吸衰竭", regex=True, na=False)
    # 兼容既有项目中的AECOPD源标签：J44.0*或源表AECOPD=1均视为COPD急性事件。
    acute_copd = has_j440 | source_aecopd.eq(True)
    has_bcos = info_bcos | source_bcos.eq(True)
    has_bronchiectasis_text = all_text.str.contains(r"支气管扩张|支扩|J47", regex=True, na=False)
    has_bcos = has_bcos | (is_copd & has_bronchiectasis_text)
    has_aco = is_asthma & is_copd
    acute = has_j46 | asthma_acute_text | acute_copd

    labels = pd.Series(pd.NA, index=merged.index, dtype="Int64")
    reasons = pd.Series("无法按当前规则判定", index=merged.index, dtype="string")
    # Label 2优先级最高；若同时存在BCOS/ACO与急性信息，按急性失代偿处理。
    labels.loc[acute] = 2
    reasons.loc[has_j46 & acute] = "J46急性/重症编码"
    reasons.loc[(~has_j46) & asthma_acute_text & acute] = "J45相关诊断文本含急性发作/急性加重/呼吸衰竭"
    reasons.loc[(~has_j46) & (~asthma_acute_text) & has_j440 & acute] = "COPD主要/相关ICD含J44.0"
    reasons.loc[(~has_j46) & (~asthma_acute_text) & (~has_j440) & acute] = "既有工程AECOPD标记=1"

    stable_vulnerable = (~acute) & (has_bcos | has_aco)
    labels.loc[stable_vulnerable] = 1
    reasons.loc[(~acute) & has_bcos] = "稳定期COPD合并支气管扩张/BCOS"
    reasons.loc[(~acute) & (~has_bcos) & has_aco] = "稳定期哮喘-慢阻肺共存（ACO规则）"

    stable_copd = (~acute) & (~has_bcos) & (~has_aco) & is_copd & all_text.str.contains(r"J44\.9", regex=True, na=False)
    stable_asthma = (~acute) & (~has_bcos) & (~has_aco) & is_asthma & (~all_text.str.contains(r"J46", regex=True, na=False))
    labels.loc[stable_copd | stable_asthma] = 0
    reasons.loc[stable_copd] = "稳定期J44.9且无BCOS表现"
    reasons.loc[stable_asthma] = "J45哮喘且无急性文本记录"

    out = pd.DataFrame({
        "cohort": cohort,
        "PatientID": merged["_key"],
        "info_match": info_match.astype(bool),
        "label": labels,
        "label_name": labels.map({0: "稳定代偿期", 1: "结构易损期", 2: "急性失代偿期"}),
        "label_reason": reasons,
        "main_diagnosis": dx_main,
        "main_icd": icd_main,
        "other_diagnosis": dx_other,
        "other_icd": icd_other,
        "feature_source": feature_path.name,
    })

    # 保存原始源字段，便于审计标签是否由源表已有标注触发；一次性拼接避免DataFrame碎片化。
    source_cols = [c for c in ["Patient_ID", "PatientID_raw", "CT_Series", "ICD", "AECOPD", "COPD_BCOS"] if c in merged.columns]
    source_part = merged[source_cols].copy().rename(columns={c: f"source_{c}" for c in source_cols})
    feature_part = merged[feature_cols].copy()
    info_part = merged[info_output_cols].copy()
    out = pd.concat([out, source_part, feature_part, info_part], axis=1)
    return out, feature_cols, int(info_match.sum()), int(merged["_key"].isna().sum())


def locate(name: str, fallback: str | None = None) -> Path:
    p = RESULTS / name
    if p.exists():
        return p
    if fallback:
        q = RESULTS / fallback
        if q.exists():
            return q
    raise FileNotFoundError(f"找不到 {p}" + (f" 或 {RESULTS / fallback}" if fallback else ""))


def build(args):
    specs = [
        ("2026-01", locate("2026-01-integrated_radiomics_aq_numid.csv"), locate("2026-01-info.xlsx"), 0),
        ("2026-02", locate("2026-02-integrated_radiomics_aq_numid.csv", "2026-02-integrated_radiomics_aq_aligned01_labeled.csv"), locate("2026-02-info.xlsx"), "Sheet2"),
        ("2026-05", locate("2026-05-integrated_radiomics_aq_numid.csv", "2026-05-integrated_radiomics_aq_aligned01_labeled.csv"), locate("2026-05-info.xlsx"), 0),
        ("2026-04", locate("radiomics_2026_04_clinical_merged.csv"), None, None),
    ]
    frames = []
    feature_sets = []
    matching = []
    for cohort, fpath, ipath, sheet in specs:
        print(f"读取 {cohort}: {fpath.name}")
        frame, feats, matched, missing_key = prepare_cohort(cohort, fpath, ipath, sheet)
        frames.append(frame)
        feature_sets.append(set(feats))
        matching.append((cohort, len(frame), matched, missing_key, fpath.name))
        print(f"  rows={len(frame)} features={len(feats)} info_matched={matched} missing_PatientID={missing_key}")

    all_features = sorted(set().union(*feature_sets))
    meta_cols = [
        "cohort", "PatientID", "info_match", "label", "label_name", "label_reason",
        "main_diagnosis", "main_icd", "other_diagnosis", "other_icd", "feature_source",
        "source_Patient_ID", "source_PatientID_raw", "source_CT_Series", "source_ICD",
        "source_AECOPD", "source_COPD_BCOS",
    ]
    info_cols = sorted({c for f in frames for c in f.columns if c.startswith("info_")})
    final_cols = [c for c in meta_cols if any(c in f.columns for f in frames)] + all_features + info_cols
    combined = pd.concat([f.reindex(columns=final_cols) for f in frames], ignore_index=True)
    combined["label"] = combined["label"].astype("Int64")

    # 同一PatientID若出现在多个序列中保留多行，并明确报告重复情况；不擅自覆盖序列特征。
    valid_keys = combined["PatientID"].dropna()
    duplicate_ids = valid_keys[valid_keys.duplicated(keep=False)].value_counts()
    dup_path = args.output.parent / "ordinal_risk_duplicate_patientids.csv"
    if not duplicate_ids.empty:
        duplicate_ids.rename("row_count").rename_axis("PatientID").reset_index().to_csv(dup_path, index=False, encoding="utf-8-sig")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False, encoding="utf-8-sig")

    summary_rows = []
    for cohort, g in combined.groupby("cohort", dropna=False):
        for label, name in [(0, "稳定代偿期"), (1, "结构易损期"), (2, "急性失代偿期")]:
            summary_rows.append({"cohort": cohort, "label": label, "label_name": name, "n": int((g["label"] == label).sum())})
        summary_rows.append({"cohort": cohort, "label": "NA", "label_name": "未能按规则判定", "n": int(g["label"].isna().sum())})
    summary_rows.append({"cohort": "ALL", "label": "ALL", "label_name": "总行数", "n": len(combined)})
    summary_rows.append({"cohort": "ALL", "label": "NA", "label_name": "PatientID缺失", "n": int(combined["PatientID"].isna().sum())})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.summary, index=False, encoding="utf-8-sig")

    unresolved = combined[combined["label"].isna() | combined["PatientID"].isna()][
        [c for c in ["cohort", "PatientID", "info_match", "label_reason", "main_diagnosis", "main_icd", "source_ICD", "source_AECOPD", "source_COPD_BCOS"] if c in combined.columns]
    ]
    unresolved.to_csv(args.unresolved, index=False, encoding="utf-8-sig")

    lines = [
        "# 阶梯式AE风险标签：四序列PatientID合并表构建报告",
        "",
        "## 输入与连接",
        "",
        "- 连接键：各特征表的 `PatientID`；病历表的 `患者id`。统一去除空白、数值型 `.0` 和前导零。",
        "- 四个序列纵向合并；若同一PatientID出现在多个序列，保留多行并单独输出重复ID清单。",
        "- 输出表保留所有识别到的Radiomics/AirQuant特征，以及关键病历字段、源表字段和标签判定依据。",
        "",
        "| 序列 | 特征文件 | 行数 | 成功连接信息行数 | PatientID缺失行数 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in matching:
        lines.append(f"| {row[0]} | `{row[4]}` | {row[1]} | {row[2]} | {row[3]} |")
    lines += [
        "",
        "## 标签规则",
        "",
        "- **Label 0 稳定代偿期**：无急性判定、无BCOS/ACO；稳定COPD要求出现J44.9，稳定哮喘要求出现J45且无急性文本。",
        "- **Label 1 结构易损期**：无急性判定，但符合BCOS（病历/源表支扩信息、J47或支气管扩张文本）或ACO（同时出现哮喘和COPD证据）。",
        "- **Label 2 急性失代偿期**：J46、J45相关诊断文本含急性发作/急性加重/哮喘持续状态/呼吸衰竭，或COPD含J44.0；为兼容既有工程AECOPD标注，源表 `AECOPD=1` 也触发Label 2。",
        "- 标签优先级为 Label 2 > Label 1 > Label 0；无法满足明确规则者保留为NA，不强行归类。",
        "",
        "## 输出",
        "",
        f"- `{args.output.name}`：所有病人特征、病历字段与Label。",
        f"- `{args.summary.name}`：按序列统计Label分布。",
        f"- `{args.unresolved.name}`：PatientID缺失或无法按规则判定的病例。",
    ]
    if not duplicate_ids.empty:
        lines.append(f"- `{dup_path.name}`：跨序列重复PatientID。")
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"完成: rows={len(combined)} columns={len(combined.columns)} features={len(all_features)}")
    print(summary.to_string(index=False))
    print(f"output={args.output}")
    print(f"summary={args.summary}")
    print(f"unresolved={args.unresolved}")
    print(f"report={args.report}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=RESULTS / "ordinal_risk_all_patients_feature_label.csv")
    ap.add_argument("--summary", type=Path, default=RESULTS / "ordinal_risk_label_summary.csv")
    ap.add_argument("--unresolved", type=Path, default=RESULTS / "ordinal_risk_unresolved.csv")
    ap.add_argument("--report", type=Path, default=RESULTS / "ordinal_risk_build_report.md")
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
