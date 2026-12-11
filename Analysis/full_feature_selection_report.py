#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""完整的三分类AE风险Feature筛选报告。

本流程读取当前四序列合并表，结合历史COPD报告和结果文件，生成：
  - one-vs-rest/两两AUC、Kruskal-Wallis的候选Feature清单；
  - 相关性去冗余后的候选集；
  - 跨序列稳定性检查；
  - pooled apparent ROC及bootstrap CI；
  - AUC图、ROC图、特征热图、相关性热图；
  - Markdown和独立HTML报告。

注意：ROC图是同一混合队列上的表观单变量性能，不能替代按PatientID/序列分层的
交叉验证或外部验证。
"""

import base64
import html
import mimetypes
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import auc, roc_curve, roc_auc_score


RESULTS = Path(r"E:\DICOM\results")
REPORTS = Path(r"E:\DICOM\reports")
INPUT = RESULTS / "ordinal_risk_all_patients_feature_label.csv"
OLD_AUC = RESULTS / "ordinal_feature_auc"
OUT = REPORTS / "feature_selection_ordinal_ae"
FIG = OUT / "figs"
SEED = 42

META = {"cohort", "PatientID", "info_match", "label", "label_name", "label_reason",
        "main_diagnosis", "main_icd", "other_diagnosis", "other_icd", "feature_source",
        "source_Patient_ID", "source_PatientID_raw", "source_CT_Series", "source_ICD",
        "source_AECOPD", "source_COPD_BCOS"}
PREFIXES = ("TD_", "blur_", "wall_", "WA_", "Din_", "Dout_", "mean_", "Pi10",
            "Vessel_", "Lobe_", "Lung_", "Airway_", "PA_", "Diaphragm_", "pca_",
            "RV_", "LV_", "CAC_", "BronchoArtery_", "EpiFat_", "FAI_", "Aorta_",
            "CardioThoracic_", "tortuosity", "n_branches", "pruning",
            "max_generation", "terminal", "generation", "branch", "junction")


def is_feature(c):
    return c not in META and not c.startswith("info_") and ("::" in c or c.startswith(PREFIXES))


def bootstrap_ci(x, y, n_boot=500, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=int)
    observed = roc_auc_score(y, x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], x[idx]))
    return float(observed), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def read_history():
    class TextParser(HTMLParser):
        def __init__(self):
            super().__init__(); self.title = ""; self.text = []; self.in_title = False
        def handle_starttag(self, tag, attrs): self.in_title = tag.lower() == "title"
        def handle_endtag(self, tag): self.in_title = False
        def handle_data(self, data):
            if self.in_title: self.title += data
            self.text.append(data)
    rows = []
    for path in sorted(REPORTS.glob("*.html")):
        parser = TextParser()
        try:
            parser.feed(path.read_text(encoding="utf-8", errors="ignore"))
            text = " ".join(parser.text)
        except Exception:
            text = ""
        rows.append({"file": path.name, "title": parser.title.strip(), "bytes": path.stat().st_size,
                     "has_AECOPD": "AECOPD" in text, "has_COPD_BCOS": "COPD_BCOS" in text,
                     "has_J44": "J44.0" in text or "J44.9" in text, "has_AirQuant": "AirQuant" in text,
                     "has_external_validation": "外部验证" in text or "external" in text.lower(),
                     "has_bootstrap": "bootstrap" in text.lower() or "Bootstrap" in text})
    hist = pd.DataFrame(rows)
    hist.to_csv(OUT / "historical_report_inventory.csv", index=False, encoding="utf-8-sig")
    return hist


def load_data():
    header = pd.read_csv(INPUT, nrows=0)
    features = [c for c in header.columns if is_feature(c)]
    data = pd.read_csv(INPUT, usecols=["cohort", "PatientID", "label"] + features, low_memory=False)
    data["label"] = pd.to_numeric(data["label"], errors="coerce")
    data = data[data.label.isin([0, 1, 2])].reset_index(drop=True)
    return data, features


def nonredundant_selection(data, summary, max_n=30, corr_cut=.90):
    ranked = summary.dropna(subset=["pairwise_auc_macro"]).copy()
    ranked = ranked.sort_values(["pairwise_auc_macro", "pairwise_auc_min"], ascending=False)
    ranked = ranked[ranked["kruskal_fdr"].fillna(1) < .05]
    pool = ranked.head(250)["feature"].tolist()
    if not pool:
        return [], pd.DataFrame()
    matrix = data[pool].apply(pd.to_numeric, errors="coerce")
    matrix = matrix.fillna(matrix.median()).fillna(0)
    corr = matrix.corr(method="spearman").abs()
    selected = []
    for f in pool:
        if not selected or max(float(corr.loc[f, s]) for s in selected) < corr_cut:
            selected.append(f)
        if len(selected) >= max_n:
            break
    out = ranked[ranked.feature.isin(selected)].copy()
    out["selected_nonredundant"] = True
    out["selection_order"] = out.feature.map({f: i + 1 for i, f in enumerate(selected)})
    return selected, out.sort_values("selection_order")


def cohort_stability(data, selected):
    rows = []
    for feature in selected:
        for cohort, g in data.groupby("cohort"):
            x = pd.to_numeric(g[feature], errors="coerce").to_numpy(dtype=float)
            yall = g.label.to_numpy()
            for low, high in [(0, 1), (0, 2), (1, 2)]:
                ok = np.isfinite(x) & np.isin(yall, [low, high])
                y = (yall[ok] == low).astype(int); z = x[ok]
                if (y == 1).sum() < 5 or (y == 0).sum() < 5 or np.std(z) == 0:
                    continue
                raw = roc_auc_score(y, z)
                rows.append({"feature": feature, "cohort": cohort, "comparison": f"class_{low}_vs_class_{high}",
                             "n": len(z), "auc": raw, "auc_best": max(raw, 1 - raw), "direction": 1 if raw >= .5 else -1})
    return pd.DataFrame(rows)


def plot_roc(data, rows, name, title):
    import matplotlib
    matplotlib.use("Agg")
    for p, n in [(r"C:\Windows\Fonts\msyh.ttc", "Microsoft YaHei"), (r"C:\Windows\Fonts\simhei.ttf", "SimHei")]:
        if Path(p).exists(): matplotlib.rcParams["font.sans-serif"] = [n, "DejaVu Sans"]; break
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    for j, row in enumerate(rows):
        x = pd.to_numeric(data[row["feature"]], errors="coerce").to_numpy(dtype=float)
        if row["comparison"].startswith("class_") and "vs_class" in row["comparison"]:
            m = re.match(r"class_(\d+)_vs_class_(\d+)", row["comparison"]); low, high = int(m.group(1)), int(m.group(2)); ok = np.isfinite(x) & np.isin(data.label, [low, high]); y = (data.label.to_numpy()[ok] == low).astype(int)
        else:
            cls = int(row["class"]); ok = np.isfinite(x); y = (data.label.to_numpy()[ok] == cls).astype(int)
        z = x[ok]; direction = 1 if row["auc"] >= .5 else -1; z = direction * z
        fpr, tpr, _ = roc_curve(y, z); observed, lo, hi = bootstrap_ci(z, y)
        ax.plot(fpr, tpr, lw=2, label=f"{row['feature'][:42]} | AUC={observed:.3f} [{lo:.3f},{hi:.3f}]")
    ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set(xlabel="1 - Specificity", ylabel="Sensitivity", title=title); ax.legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig(FIG / name, dpi=180); plt.close(fig)


def make_plots(data, summary, ovr, pair, selected):
    import matplotlib
    matplotlib.use("Agg")
    for p, n in [(r"C:\Windows\Fonts\msyh.ttc", "Microsoft YaHei"), (r"C:\Windows\Fonts\simhei.ttf", "SimHei")]:
        if Path(p).exists(): matplotlib.rcParams["font.sans-serif"] = [n, "DejaVu Sans"]; break
    import matplotlib.pyplot as plt
    dist = data.label.value_counts().reindex([0, 1, 2], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.bar(["Label 0", "Label 1", "Label 2"], dist, color=["#4c78a8", "#f2cf5b", "#e45756"]); ax.set_ylabel("N"); ax.set_title("Ordinal label distribution"); fig.tight_layout(); fig.savefig(FIG / "label_distribution.png", dpi=180); plt.close(fig)
    top = summary.dropna(subset=["pairwise_auc_macro"]).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7)); ax.barh(range(len(top)), top.pairwise_auc_macro, color="#4c78a8"); ax.axvline(.5, color="gray", linestyle="--"); ax.set_yticks(range(len(top))); ax.set_yticklabels(top.feature, fontsize=7); ax.set_xlim(.5, 1); ax.set_xlabel("Macro pairwise best-direction AUC"); ax.set_title("Top 20 features"); fig.tight_layout(); fig.savefig(FIG / "top20_auc.png", dpi=180); plt.close(fig)
    if selected:
        m = data[selected].apply(pd.to_numeric, errors="coerce"); m = (m - m.mean()) / m.std(); m = m.fillna(0); order = np.argsort(data.label.to_numpy()); m = m.iloc[order].iloc[::max(1, len(m) // 300)]
        fig, ax = plt.subplots(figsize=(12, 7)); im = ax.imshow(m.T, aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5); ax.set_yticks(range(len(selected))); ax.set_yticklabels(selected, fontsize=6); ax.set_xlabel("Patients ordered by label"); ax.set_title("Selected feature z-score heatmap"); fig.colorbar(im, ax=ax, label="z-score"); fig.tight_layout(); fig.savefig(FIG / "selected_feature_heatmap.png", dpi=180); plt.close(fig)
        corr = data[selected].apply(pd.to_numeric, errors="coerce").corr(method="spearman").fillna(0)
        fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(len(selected))); ax.set_yticks(range(len(selected))); ax.set_xticklabels(selected, rotation=90, fontsize=5); ax.set_yticklabels(selected, fontsize=5); ax.set_title("Selected feature Spearman correlation"); fig.colorbar(im, ax=ax, label="rho"); fig.tight_layout(); fig.savefig(FIG / "selected_feature_correlation.png", dpi=180); plt.close(fig)
    # OVR: each class plot the two strongest unique features.
    ovr_rows = []
    for cls in [0, 1, 2]:
        q = ovr[ovr["class"] == cls].sort_values("auc_best", ascending=False)
        for _, r in q.iterrows():
            if r.feature not in [x["feature"] for x in ovr_rows]: ovr_rows.append(r.to_dict())
            if sum(x["class"] == cls for x in ovr_rows) >= 2: break
    plot_roc(data, ovr_rows, "roc_ovr_top_features.png", "Top one-vs-rest feature ROC curves")
    pair_rows = []
    for comp in ["class_0_vs_class_1", "class_0_vs_class_2", "class_1_vs_class_2"]:
        q = pair[pair.comparison == comp].sort_values("auc_best", ascending=False)
        for _, r in q.iterrows():
            if r.feature not in [x["feature"] for x in pair_rows]: pair_rows.append(r.to_dict()); break
    plot_roc(data, pair_rows, "roc_pairwise_top_features.png", "Top pairwise feature ROC curves")


def historical_comparison(hist):
    rows = []
    for _, r in hist.iterrows():
        rows.append({"source": r["file"], "scope": "historical HTML report", "key": "AECOPD/COPD_BCOS/J44 tasks" if r.has_AECOPD else "historical report", "note": "external validation/bootstrap/AirQuant markers present" if r.has_external_validation else "report inventory only"})
    for p in [REPORTS / "fusion_boot_ci.csv", REPORTS / "aq_fusion_results.csv", REPORTS / "clinical_uni_aligned.csv"]:
        if p.exists(): rows.append({"source": p.name, "scope": "historical result table", "key": "numeric AUC/fusion/clinical-univariate results", "note": "available for comparison"})
    out = pd.DataFrame(rows); out.to_csv(OUT / "historical_comparison_inventory.csv", index=False, encoding="utf-8-sig"); return out


def historical_numeric_comparison():
    rows = []
    p = REPORTS / "fusion_boot_ci.csv"
    if p.exists():
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            rows.append({"source": p.name, "task": r.get("task"), "configuration": "radTop100+aqTop20 bootstrap",
                         "ext_02": r.get("ext_02"), "ext_01": r.get("ext_01"),
                         "ci_02": f"[{r.get('ci02_lo', np.nan):.3f},{r.get('ci02_hi', np.nan):.3f}]",
                         "ci_01": f"[{r.get('ci01_lo', np.nan):.3f},{r.get('ci01_hi', np.nan):.3f}]"})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "historical_numeric_comparison.csv", index=False, encoding="utf-8-sig")
    return out


def md_table(df, cols, n=20):
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.head(n).iterrows():
        vals = []
        for c in cols:
            v = r.get(c, np.nan); vals.append("NA" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)))
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def embed_html(md):
    body = []; lines = md.splitlines(); i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s: i += 1; continue
        if s.startswith("!["):
            m = re.match(r"!\[([^]]*)\]\(([^)]+)\)", s); p = OUT / m.group(2) if m else None
            if p and p.exists(): body.append(f"<figure><img src='data:{mimetypes.guess_type(p.name)[0] or 'image/png'};base64,{base64.b64encode(p.read_bytes()).decode()}'><figcaption>{html.escape(m.group(1))}</figcaption></figure>")
        elif s.startswith("| "):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                r = lines[i].strip()
                if not re.fullmatch(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?", r): rows.append([x.strip() for x in r.strip("|").split("|")])
                i += 1
            if rows:
                body.append("<table><thead><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in rows[0]) + "</tr></thead><tbody>"); body += ["<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r) + "</tr>" for r in rows[1:]]; body.append("</tbody></table>")
            continue
        elif s.startswith("# "): body.append(f"<h1>{html.escape(s[2:])}</h1>")
        elif s.startswith("## "): body.append(f"<h2>{html.escape(s[3:])}</h2>")
        elif s.startswith("### "): body.append(f"<h3>{html.escape(s[4:])}</h3>")
        elif s.startswith("> "): body.append(f"<blockquote>{html.escape(s[2:])}</blockquote>")
        elif s.startswith("- "): body.append(f"<p>• {html.escape(s[2:])}</p>")
        else: body.append(f"<p>{html.escape(s)}</p>")
        i += 1
    css = "body{font-family:Segoe UI,'Microsoft YaHei',sans-serif;max-width:1200px;margin:24px auto;padding:0 24px;line-height:1.65}h1,h2{color:#1f3b6b}table{border-collapse:collapse;width:100%;font-size:.9em}th,td{border:1px solid #ccd;padding:6px}th{background:#eef3f8}figure{text-align:center}figure img{max-width:96%}blockquote{background:#f6f8fb;border-left:4px solid #4472c4;padding:8px 14px}"
    return "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><style>" + css + "</style></head><body>" + "\n".join(body) + "</body></html>"


def main():
    if not INPUT.exists(): raise FileNotFoundError(INPUT)
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    hist = read_history(); data, features = load_data()
    ovr = pd.read_csv(OLD_AUC / "feature_auc_ovr_all.csv", low_memory=False)
    pair = pd.read_csv(OLD_AUC / "feature_auc_pairwise_all.csv", low_memory=False)
    kw = pd.read_csv(OLD_AUC / "feature_kruskal_all.csv", low_memory=False)
    summary = pd.read_csv(OLD_AUC / "feature_auc_summary.csv", low_memory=False)
    selected, selected_df = nonredundant_selection(data, summary)
    selected_df.to_csv(OUT / "selected_nonredundant_features.csv", index=False, encoding="utf-8-sig")
    summary.head(100).to_csv(OUT / "candidate_features_top100.csv", index=False, encoding="utf-8-sig")
    stability = cohort_stability(data, selected); stability.to_csv(OUT / "selected_feature_cohort_stability.csv", index=False, encoding="utf-8-sig")
    make_plots(data, summary, ovr, pair, selected)
    historical_comparison(hist)
    hist_num = historical_numeric_comparison()
    dist = data.label.value_counts().reindex([0, 1, 2], fill_value=0)
    lines = ["# 三分类AE风险任务：完整Feature筛选报告", "> 目标：Label 0稳定代偿期、Label 1结构易损期、Label 2急性失代偿期。本文先以单变量AUC完成候选Feature筛选，再提出后续模型验证方案。", "", "## 1. 数据与历史报告交叉对比", "", f"- 当前有效Label病例：{len(data)}；Feature：{len(features)}个；标签分布为0/1/2 = {dist[0]}/{dist[1]}/{dist[2]}。", "- 历史HTML报告主要围绕AECOPD、COPD_BCOS、J44.0 vs J44.9和AirQuant融合，采用单变量AUC、TopK、Logistic、bootstrap及跨序列外部验证。", "- 当前三分类任务与历史COPD任务的共同点是使用CT结构/纹理和气道/血管特征；差异是当前Label 1为结构易损过渡态，且加入了2026-04哮喘队列。", "- 具体历史报告清单见`historical_report_inventory.csv`，历史结果表清单见`historical_comparison_inventory.csv`。", "", "### 历史数值结果对照", "", "| 来源 | 任务 | 配置 | 02外部AUC | 01外部AUC |", "|---|---|---|---:|---:|"]
    for _, r in hist_num.iterrows():
        lines.append(f"| {r['source']} | {r['task']} | {r['configuration']} | {r['ext_02']:.3f} {r['ci_02']} | {r['ext_01']:.3f} {r['ci_01']} |")
    lines += ["", "- 历史COPD_BCOS的radTop100+aqTop20外部AUC为02约0.603、01约0.693；这是多变量模型的外部验证结果，不能与当前单Feature pooled AUC直接等同。", "", "## 2. AUC筛选口径", "", "- one-vs-rest：分别计算Label 0/1/2对其余类别的AUC。", "- 两两AUC：计算0 vs 1、0 vs 2、1 vs 2；`auc_best=max(AUC,1-AUC)`仅用于消除feature方向，不改变原始AUC。", "- 同时保留Wilcoxon/Mann-Whitney P、Cohen's d和BH-FDR；Kruskal-Wallis作为三分类总体筛选。", "- 综合排名优先使用三组两两AUC宏平均；之后以绝对Spearman相关系数<0.90进行去冗余。", "", "## 3. 结果概览", "", f"- OVR显著检验：{int((ovr.fdr_bh < .05).sum())}/{len(ovr)}；两两显著检验：{int((pair.fdr_bh < .05).sum())}/{len(pair)}；Kruskal显著检验：{int((kw.fdr_bh < .05).sum())}/{len(kw)}。", "- 这些显著数量不能直接解释为独立生物学Feature数量，因为同一器官的形态/一阶统计量高度相关，且混合序列可能存在队列混杂。", "", "![标签分布](figs/label_distribution.png)", "", "![Top20 AUC](figs/top20_auc.png)", "", "## 4. 综合AUC Top 30", ""]
    lines += md_table(summary, ["feature", "pairwise_auc_macro", "pairwise_auc_min", "auc_ovr_0", "auc_ovr_1", "auc_ovr_2", "kruskal_fdr"], 30)
    lines += ["", "## 5. 去冗余候选集", "", f"- 初始候选按综合AUC和Kruskal FDR筛选，再按|Spearman rho|<0.90贪心去冗余，得到{len(selected)}个候选。", "- 这一过程通常会从主动脉、肺动脉、气管等高度相关的形态特征簇中保留少量代表Feature，避免把同一生物结构重复计权。", ""]
    lines += md_table(selected_df, ["selection_order", "feature", "pairwise_auc_macro", "pairwise_auc_min", "kruskal_fdr"], 30)
    lines += ["", "![去冗余Feature热图](figs/selected_feature_heatmap.png)", "", "![去冗余Feature相关性](figs/selected_feature_correlation.png)", "", "## 6. ROC曲线", "", "- ROC为混合队列内单变量表观ROC，并使用500次bootstrap给出AUC 95% CI；方向已按最佳方向展示。", "- 由于Feature筛选和ROC展示使用同一数据集，曲线不能作为泛化性能估计。", "", "![OVR ROC](figs/roc_ovr_top_features.png)", "", "![两两ROC](figs/roc_pairwise_top_features.png)", "", "## 7. Label 1与不平衡处理建议", "", "- Label 1只有104例，单Feature难以同时区分其与Label 0/2；应优先采用类别权重、分层重复交叉验证和严格的外部验证。", "- 推荐主分析先使用`class_weight='balanced'`或等价加权损失；SMOTE只能在每个训练折内部执行，不能在全数据划分前过采样。", "- 可将“类别权重”和“训练折内SMOTE”作为预先定义的敏感性分析，两者使用相同的特征筛选和外部验证拆分。", "- 不建议对验证集/测试集SMOTE，也不建议用bootstrap复制病例后再随机划分训练测试集。", "", "## 8. 统计与生物学解释边界", "", "- 当前主动脉/肺动脉形态、血管扭曲度等Feature的AUC关联支持其作为候选心肺结构表型，但不能单凭本分析证明肺动脉高压、低氧性血管收缩或急性黏液栓塞的因果机制。", "- 2026-05中存在大量规则外的单纯J47支气管扩张病例；未归类病例不应被强行当作BCOS Label 1。", "- 下一步应按PatientID去重、按序列/病种分层划分训练验证集，并报告macro-AUC、balanced accuracy、每类召回率和混淆矩阵。", "", "## 9. 输出文件", "", "- `candidate_features_top100.csv`：综合AUC候选Top100。", "- `selected_nonredundant_features.csv`：FDR和相关性去冗余后的候选集。", "- `selected_feature_cohort_stability.csv`：候选Feature在各序列中的两两AUC稳定性。", "- `feature_auc_ovr_all.csv`、`feature_auc_pairwise_all.csv`、`feature_kruskal_all.csv`：原始完整统计结果副本见`E:/DICOM/results/ordinal_feature_auc/`。", "- `historical_report_inventory.csv`、`historical_comparison_inventory.csv`：历史报告交叉对比清单。"]
    md = "\n".join(lines) + "\n"; (OUT / "feature_selection_ordinal_ae_report.md").write_text(md, encoding="utf-8"); (OUT / "feature_selection_ordinal_ae_report.html").write_text(embed_html(md), encoding="utf-8")
    print(f"rows={len(data)} features={len(features)} selected={len(selected)} output={OUT}")


if __name__ == "__main__": main()
