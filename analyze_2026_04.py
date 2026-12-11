#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2026-04 哮喘队列：临床标签盘点 + 组学单变量 AUC 初步分析。

输入：
  - radiomics_2026_04_clinical_merged.csv（由 merge_clinical_radiomics.py 生成）
  - 原始 2026-04 integrated radiomics CSV（用于精确识别组学特征列）

输出全部写入工程目录 analysis_2026_04/，不修改原始 CSV/XLSX。
统计口径与既有报告一致：单变量 rank AUC、Cohen's d、双侧 Mann–Whitney U
检验，并在每个标签内做 Benjamini–Hochberg FDR 校正。
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parent
RAD = Path(r"E:\DICOM\2026-04-seg\2026-04-integrated_radiomics_aq.csv")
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


def norm_id(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            .str.lstrip("0").replace("", np.nan).replace("nan", np.nan))


def nonempty_text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).replace({"nan": "", "None": ""}).str.strip()


def make_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """生成有明确规则、且适合初步二分类分析的标签。"""
    main = nonempty_text(df.get("主要诊断", pd.Series("", index=df.index)))
    icd = nonempty_text(df.get("主要诊断-ICD码", pd.Series("", index=df.index))).str.upper()
    sex = nonempty_text(df.get("性别", pd.Series("", index=df.index)))

    labels = pd.DataFrame(index=df.index)
    labels["asthma_acute_text"] = main.str.contains(
        "急性发作|急性加重|哮喘持续状态|呼吸衰竭", regex=True
    ).astype(float)
    labels["J45_903_vs_other"] = np.where(icd.ne(""), (icd == "J45.903").astype(float), np.nan)
    labels["J45_9_vs_other"] = np.where(icd.ne(""), icd.str.startswith("J45.9").astype(float), np.nan)
    labels["J46_vs_other"] = np.where(icd.ne(""), icd.str.startswith("J46").astype(float), np.nan)
    labels["male_vs_female"] = np.where(sex.isin(["男", "女"]), (sex == "男").astype(float), np.nan)

    # 这些变量可作为临床结局候选，但本队列缺失/阳性数太少，默认不进入主 AUC 排名。
    icu_src = df["重症监护室天数"] if "重症监护室天数" in df else pd.Series(np.nan, index=df.index)
    vent_src = df["呼吸机使用时间小时"] if "呼吸机使用时间小时" in df else pd.Series(np.nan, index=df.index)
    icu = pd.to_numeric(icu_src, errors="coerce")
    vent = pd.to_numeric(vent_src, errors="coerce")
    labels["ICU_days_gt0"] = np.where(icu.notna(), (icu > 0).astype(float), np.nan)
    labels["ventilator_hours_gt0"] = np.where(vent.notna(), (vent > 0).astype(float), np.nan)

    definitions = [
        ("asthma_acute_text", "哮喘急性发作（主要诊断文本含急性发作/急性加重/哮喘持续状态/呼吸衰竭）", "主分析"),
        ("J45_903_vs_other", "主要诊断 ICD=J45.903 vs 其他 J45/J46（编码表型，非严格严重度）", "探索性"),
        ("J45_9_vs_other", "主要诊断 ICD 以 J45.9 开头 vs 其他 J45/J46（类别不平衡）", "探索性/谨慎"),
        ("J46_vs_other", "J46 状态哮喘/重症编码 vs 其他（阳性数预计很少）", "不建议主分析"),
        ("male_vs_female", "男性 vs 女性（人口学对照，不是疾病结局）", "对照"),
        ("ICU_days_gt0", "重症监护室住院天数 > 0", "缺失严重，仅描述"),
        ("ventilator_hours_gt0", "呼吸机使用时间 > 0", "缺失严重，仅描述"),
    ]
    summary = []
    for name, desc, role in definitions:
        y = labels[name]
        known = y.notna()
        pos = int((y[known] == 1).sum())
        neg = int((y[known] == 0).sum())
        summary.append({
            "label": name, "description": desc, "role": role,
            "known_n": int(known.sum()), "positive": pos, "negative": neg,
            "missing": int((~known).sum()),
            "positive_rate_known": pos / (pos + neg) if pos + neg else np.nan,
            "usable_for_auc": bool(pos >= 5 and neg >= 5),
        })
    return labels, summary


def univariate(df: pd.DataFrame, features: list[str], y: pd.Series, task: str) -> pd.DataFrame:
    rows = []
    y = pd.to_numeric(y, errors="coerce")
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
        rows.append({
            "task": task, "feature": c, "n": len(xx), "n_pos": n1, "n_neg": n0,
            "missing_rate_task": 1 - len(xx) / int(y.notna().sum()),
            "mean_neg": float(np.mean(x0)), "mean_pos": float(np.mean(x1)),
            "cohens_d": d, "auc": auc, "auc_dev": abs(auc - 0.5), "p_mwu": float(p),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["fdr_bh"] = multipletests(out["p_mwu"].to_numpy(), method="fdr_bh")[1]
    return out.sort_values(["auc_dev", "p_mwu"], ascending=[False, True]).reset_index(drop=True)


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
    feature_cols = [c for c in rad.columns if c not in META]
    numeric_features = []
    for c in feature_cols:
        # 先按总体缺失率剔除极稀疏特征，保持与既有模型 max_missing=30% 的口径一致。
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

    # 标签分布图和每个可用标签的临床影像特征 Top12 图。
    import matplotlib
    matplotlib.use("Agg")
    # 优先使用Windows中文字体，避免PNG中的中文标签显示为方框。
    from pathlib import Path as _Path
    for _font_path, _font_name in [
        (r"C:\\Windows\\Fonts\\msyh.ttc", "Microsoft YaHei"),
        (r"C:\\Windows\\Fonts\\simhei.ttf", "SimHei"),
    ]:
        if _Path(_font_path).exists():
            matplotlib.rcParams["font.sans-serif"] = [_font_name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            break
    import matplotlib.pyplot as plt

    usable = [r["label"] for r in label_summary if r["usable_for_auc"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_s = summary_df[summary_df["label"].isin(usable)].copy()
    plot_s["label"] = plot_s["label"].map({
        "asthma_acute_text": "哮喘急性发作",
        "J45_903_vs_other": "J45.903 vs 其他",
        "J45_9_vs_other": "J45.9 vs 其他",
        "male_vs_female": "男性 vs 女性",
    }).fillna(plot_s["label"])
    ax.bar(plot_s["label"], plot_s["positive"], label="阳性/男性", color="#d95f02")
    ax.bar(plot_s["label"], plot_s["negative"], bottom=plot_s["positive"], label="阴性/女性", color="#1b9e77")
    ax.set_ylabel("病例数"); ax.set_title("2026-04 可用二分类标签分布"); ax.legend()
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(FIG / "fig_2026_04_label_distribution.png", dpi=160); plt.close(fig)

    for task in usable:
        cr = clin_df[clin_df["task"] == task].nlargest(12, "auc_dev").iloc[::-1]
        if cr.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 5.5))
        colors = ["#d95f02" if x >= 0.5 else "#1b9e77" for x in cr["auc"]]
        ax.barh(range(len(cr)), cr["auc"], color=colors)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(cr))); ax.set_yticklabels(cr["feature"], fontsize=7)
        ax.set_xlim(0.25, 0.75); ax.set_xlabel("单变量 AUC")
        ax.set_title(f"2026-04 {task}：临床影像特征 Top12")
        fig.tight_layout(); fig.savefig(FIG / f"fig_2026_04_{task}_clinical_auc.png", dpi=160); plt.close(fig)

    # Markdown 报告。
    lines = [
        "# 2026-04 哮喘队列：临床标签与 Radiomics/AirQuant 单变量 AUC 初步分析",
        "> 分析日期：2026-08-30；本报告用于探索性特征筛选，不替代独立验证或多变量模型。",
        "",
        "## 1. 数据与患者对齐",
        f"- 原始 2026-04 组学表：{len(rad)} 行，{len(feature_cols)} 个组学/结构特征候选列。",
        f"- `PatientID` 非空并能在 `asthma.xlsx` 的 `患者id` 中匹配：{len(merged)} 例；原始组学表中另有 {len(rad)-len(merged)} 行 ID 缺失。",
        "- 2026-04 主诊断全部属于 J45.x/J46.x 哮喘编码；因此本序列不直接使用既有 COPD 任务 AECOPD/COPD_BCOS。",
        "- 组学特征筛选：排除 ID/CT 文件名，保留总体缺失率 ≤30% 且非恒定的数值特征；单变量计算使用该特征的完整观测。",
        "",
        "## 2. 可作为分类标签的临床指标",
        "| 标签 | 定义 | 已知 n | 阳性 | 阴性 | 角色 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in label_summary:
        lines.append(f"| `{r['label']}` | {r['description']} | {r['known_n']} | {r['positive']} | {r['negative']} | {r['role']} |")
    lines += [
        "",
        "### 标签建议",
        "- **首选主标签：哮喘急性发作**。按既有工程规则，主要诊断文本含“急性发作/急性加重/哮喘持续状态/呼吸衰竭”记为 1，否则为 0。该标签在本队列中阳性数足够进行初步 AUC 分析。",
        "- `J45.903 vs 其他` 可以作为探索性编码表型，但不能直接解释为某一确定的哮喘严重度，除非医院 ICD 编码字典明确支持。",
        "- `J45.9 vs 其他` 类别明显不平衡；`J46 vs 其他`、ICU/呼吸机结局阳性数或有效观测过少，不适合作为当前主分析标签。",
        "- 性别可作为人口学对照标签，但不是疾病结局。吸烟字段在表中以 0/2/3 编码，未找到可靠代码本，不将其强行解释为当前/既往吸烟。",
        "- 肺功能 FEV1/FVC、FEV1%预计值在匹配病例中有效观测极少，暂不建议据此构造阻塞或 GOLD 分级标签。",
        "",
        "## 3. 单变量 AUC 结果",
        "排序依据为 `|AUC-0.5|`；同时给出 Cohen's d、双侧 Mann–Whitney U 检验 P 值和每个标签内的 BH-FDR。AUC 方向仅表示特征值越大是否更偏向阳性组，不代表因果关系。",
    ]
    for task in usable:
        sub = auc_df[auc_df["task"] == task].head(20)
        label_desc = summary_df.loc[summary_df["label"] == task, "description"].iloc[0]
        lines += [f"### `{task}`：{label_desc}", "", "| 特征 | n | AUC | Cohen's d | P(MWU) | FDR |", "|---|---:|---:|---:|---:|---:|"]
        for _, r in sub.iterrows():
            lines.append(f"| `{r['feature']}` | {int(r['n'])} | {fmt(r['auc'])} | {fmt(r['cohens_d'],2)} | {r['p_mwu']:.3g} | {r['fdr_bh']:.3g} |")
        sig = int((auc_df.loc[auc_df["task"] == task, "fdr_bh"] < 0.05).sum())
        lines.append(f"\n- 全部入选特征：{int((auc_df['task'] == task).sum())}；BH-FDR < 0.05：{sig} 个。")
        csub = clin_df[clin_df["task"] == task].head(12)
        lines += ["", "**临床影像/AirQuant 特征 Top12：**", "", "| 特征 | AUC | Cohen's d | P(MWU) | FDR |", "|---|---:|---:|---:|---:|"]
        for _, r in csub.iterrows():
            lines.append(f"| `{r['feature']}` | {fmt(r['auc'])} | {fmt(r['cohens_d'],2)} | {r['p_mwu']:.3g} | {r['fdr_bh']:.3g} |")
        fig_name = f"fig_2026_04_{task}_clinical_auc.png"
        if (FIG / fig_name).exists():
            lines += ["", f"![{task} 临床影像特征 AUC](analysis_2026_04/figs/{fig_name})"]
        lines.append("")

    lines += [
        "## 4. 解释与限制",
        "1. 这是同一 2026-04 队列上的探索性单变量筛选，不能把最小 P 值或最高 AUC 直接当作独立验证结果；2273 个特征的多重比较使原始 P 值尤其容易产生假阳性，因此报告 BH-FDR。",
        "2. 哮喘急性发作标签来自主要诊断文本，和组学采集/住院时期存在时间耦合，可能反映急性期状态而非稳定的患者表型。",
        "3. 组学结果中 7 例缺少 `PatientID`，未进入临床合并分析；其他临床检验字段缺失率差异很大。",
        "4. 下一步应固定标签规则，预先划分训练/验证集或进行嵌套交叉验证，并在独立序列上验证候选特征；不建议用本表筛选出的全部 Top 特征直接建立最终模型。",
        "",
        "## 5. 输出文件",
        "- `radiomics_2026_04_clinical_merged.csv`：按 PatientID 对齐后的临床-组学表。",
        "- `clinical_2026_04_variable_report.csv`：工程已有脚本生成的临床变量可用性盘点。",
        "- `analysis_2026_04/2026_04_label_summary.csv`：标签定义与分布。",
        "- `analysis_2026_04/2026_04_univariate_auc_all.csv`：全部标签/特征的单变量结果。",
        "- `analysis_2026_04/2026_04_clinical_imaging_auc_all.csv`：临床影像/AirQuant 子集结果。",
    ]
    (ROOT / "report_2026_04.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"matched={len(merged)} features={len(numeric_features)} usable_labels={usable}")
    for task in usable:
        sub = auc_df[auc_df["task"] == task].head(8)
        print(f"\n[{task}] n={int(summary_df.loc[summary_df.label == task, 'known_n'].iloc[0])}")
        for _, r in sub.iterrows():
            print(f"{r['feature'][:62]:62s} AUC={r['auc']:.3f} d={r['cohens_d']:+.2f} p={r['p_mwu']:.3g} fdr={r['fdr_bh']:.3g}")
    print(f"report={ROOT / 'report_2026_04.md'}")


if __name__ == "__main__":
    main()
