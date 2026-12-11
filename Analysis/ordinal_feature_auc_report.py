#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三分类AE风险任务的单变量Feature分类潜力分析。

迁移自Rscripts中的refine.R/wilcox.R/wilcox_Kruskal.R思路：
one-vs-rest AUC、两两AUC、Wilcoxon/Mann-Whitney和Kruskal-Wallis。
"""
import base64
import html
import mimetypes
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

RESULTS = Path(r"E:\DICOM\results")
INPUT = RESULTS / "ordinal_risk_all_patients_feature_label.csv"
OUT = RESULTS / "ordinal_feature_auc"
FIG = OUT / "figs"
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


def fdr(p):
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def two_group(x, y):
    x0, x1 = x[y == 0], x[y == 1]
    auc = float(roc_auc_score(y, x))
    p = float(stats.mannwhitneyu(x0, x1, alternative="two-sided", method="auto").pvalue)
    sp = np.sqrt((np.var(x0, ddof=1) + np.var(x1, ddof=1)) / 2)
    d = float((x1.mean() - x0.mean()) / sp) if sp > 0 else np.nan
    return auc, max(auc, 1 - auc), p, d


def analyze(data, features):
    labels = data["label"].to_numpy()
    ovr, pair, kw = [], [], []
    for feature in features:
        xall = pd.to_numeric(data[feature], errors="coerce").to_numpy(dtype=float)
        for cls in (0, 1, 2):
            ok = np.isfinite(xall)
            y = (labels[ok] == cls).astype(int)
            x = xall[ok]
            n1, n0 = int(y.sum()), int((1 - y).sum())
            if n1 < 5 or n0 < 5 or np.std(x) == 0:
                continue
            auc, best, p, d = two_group(x, y)
            ovr.append({"feature": feature, "comparison": f"class_{cls}_vs_rest", "class": cls,
                        "n": len(x), "n_pos": n1, "n_neg": n0, "auc": auc, "auc_best": best,
                        "auc_dev": abs(auc - .5), "cohens_d": d, "p_mwu": p})
        for low, high in ((0, 1), (0, 2), (1, 2)):
            ok = np.isfinite(xall) & np.isin(labels, [low, high])
            y = (labels[ok] == low).astype(int)
            x = xall[ok]
            n1, n0 = int(y.sum()), int((1 - y).sum())
            if n1 < 5 or n0 < 5 or np.std(x) == 0:
                continue
            auc, best, p, d = two_group(x, y)
            pair.append({"feature": feature, "comparison": f"class_{low}_vs_class_{high}",
                         "positive_class": low, "negative_class": high, "n": len(x),
                         "n_positive": n1, "n_negative": n0, "auc": auc, "auc_best": best,
                         "auc_dev": abs(auc - .5), "cohens_d": d, "p_mwu": p})
        groups = [xall[np.isfinite(xall) & (labels == cls)] for cls in (0, 1, 2)]
        if all(len(g) >= 5 for g in groups):
            h, p = stats.kruskal(*groups)
            kw.append({"feature": feature, "n": sum(map(len, groups)), "n_class0": len(groups[0]),
                       "n_class1": len(groups[1]), "n_class2": len(groups[2]),
                       "kruskal_h": float(h), "p_kruskal": float(p)})
    o, p, k = pd.DataFrame(ovr), pd.DataFrame(pair), pd.DataFrame(kw)
    if not o.empty:
        o["fdr_bh"] = fdr(o.p_mwu); o = o.sort_values(["auc_best", "p_mwu"], ascending=[False, True])
    if not p.empty:
        p["fdr_bh"] = fdr(p.p_mwu); p = p.sort_values(["auc_best", "p_mwu"], ascending=[False, True])
    if not k.empty:
        k["fdr_bh"] = fdr(k.p_kruskal); k = k.sort_values(["fdr_bh", "p_kruskal"])
    return o.reset_index(drop=True), p.reset_index(drop=True), k.reset_index(drop=True)


def summary_table(ovr, pair, kw, features):
    rows = []
    for feature in features:
        row = {"feature": feature}
        for cls in (0, 1, 2):
            q = ovr[(ovr.feature == feature) & (ovr["class"] == cls)]
            row[f"auc_ovr_{cls}"] = q.iloc[0].auc_best if len(q) else np.nan
            row[f"fdr_ovr_{cls}"] = q.iloc[0].fdr_bh if len(q) else np.nan
        q = pair[pair.feature == feature]
        vals = q.auc_best.to_numpy() if len(q) == 3 else []
        row["pairwise_auc_macro"] = np.mean(vals) if len(vals) == 3 else np.nan
        row["pairwise_auc_min"] = np.min(vals) if len(vals) == 3 else np.nan
        row["kruskal_fdr"] = kw.loc[kw.feature == feature, "fdr_bh"].iloc[0] if any(kw.feature == feature) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["pairwise_auc_macro", "auc_ovr_1"], ascending=False, na_position="last").reset_index(drop=True)


def figures(data, summary):
    import matplotlib
    matplotlib.use("Agg")
    for p, n in [(r"C:\Windows\Fonts\msyh.ttc", "Microsoft YaHei"), (r"C:\Windows\Fonts\simhei.ttf", "SimHei")]:
        if Path(p).exists():
            matplotlib.rcParams["font.sans-serif"] = [n, "DejaVu Sans"]; matplotlib.rcParams["axes.unicode_minus"] = False; break
    import matplotlib.pyplot as plt
    dist = data.label.value_counts().reindex([0, 1, 2], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.bar(["Label 0", "Label 1", "Label 2"], dist, color=["#4c78a8", "#f2cf5b", "#e45756"]); ax.set_ylabel("病例数"); ax.set_title("三分类标签分布"); fig.tight_layout(); fig.savefig(FIG / "label_distribution.png", dpi=160); plt.close(fig)
    top = summary.dropna(subset=["pairwise_auc_macro"]).head(20).iloc[::-1]
    if len(top):
        fig, ax = plt.subplots(figsize=(10, 7)); ax.barh(range(len(top)), top.pairwise_auc_macro, color="#4c78a8"); ax.axvline(.5, color="black", linestyle="--"); ax.set_yticks(range(len(top))); ax.set_yticklabels(top.feature, fontsize=7); ax.set_xlim(.5, 1); ax.set_xlabel("两两AUC宏平均（最佳方向）"); ax.set_title("Top 20三分类Feature"); fig.tight_layout(); fig.savefig(FIG / "top20_pairwise_auc.png", dpi=160); plt.close(fig)


def md_table(df, cols, n=30):
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.head(n).iterrows():
        vals = []
        for c in cols:
            v = r.get(c, np.nan); vals.append("NA" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)))
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def html_report(md):
    out, i = [], 0
    lines = md.splitlines()
    while i < len(lines):
        s = lines[i].strip()
        if not s: i += 1; continue
        if s.startswith("!["):
            m = re.match(r"!\[([^]]*)\]\(([^)]+)\)", s); p = RESULTS / m.group(2) if m else None
            if p and p.exists(): out.append(f"<figure><img src='data:{mimetypes.guess_type(p.name)[0] or 'image/png'};base64,{base64.b64encode(p.read_bytes()).decode()}'><figcaption>{html.escape(m.group(1))}</figcaption></figure>")
        elif s.startswith("| "):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                r = lines[i].strip();
                if not re.fullmatch(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?", r): rows.append([x.strip() for x in r.strip("|").split("|")])
                i += 1
            if rows:
                out.append("<table><thead><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in rows[0]) + "</tr></thead><tbody>")
                out += ["<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r) + "</tr>" for r in rows[1:]]; out.append("</tbody></table>")
            continue
        elif s.startswith("# "): out.append(f"<h1>{html.escape(s[2:])}</h1>")
        elif s.startswith("## "): out.append(f"<h2>{html.escape(s[3:])}</h2>")
        elif s.startswith("### "): out.append(f"<h3>{html.escape(s[4:])}</h3>")
        elif s.startswith("> "): out.append(f"<blockquote>{html.escape(s[2:])}</blockquote>")
        elif s.startswith("- "): out.append(f"<p>• {html.escape(s[2:])}</p>")
        else: out.append(f"<p>{html.escape(s)}</p>")
        i += 1
    css = "body{font-family:Segoe UI,'Microsoft YaHei',sans-serif;max-width:1200px;margin:24px auto;padding:0 24px;line-height:1.65}h1,h2{color:#1f3b6b}table{border-collapse:collapse;width:100%;font-size:.9em}th,td{border:1px solid #ccd;padding:6px}th{background:#eef3f8}figure{text-align:center}figure img{max-width:96%}blockquote{background:#f6f8fb;border-left:4px solid #4472c4;padding:8px 14px}"
    return "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><style>" + css + "</style></head><body>" + "\n".join(out) + "</body></html>"


def main():
    if not INPUT.exists(): raise FileNotFoundError(INPUT)
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    header = pd.read_csv(INPUT, nrows=0); features = [c for c in header.columns if is_feature(c)]
    data = pd.read_csv(INPUT, usecols=["cohort", "PatientID", "label"] + features, low_memory=False)
    data["label"] = pd.to_numeric(data["label"], errors="coerce"); data = data[data.label.isin([0, 1, 2])].reset_index(drop=True)
    o, p, k = analyze(data, features); sm = summary_table(o, p, k, features)
    o.to_csv(OUT / "feature_auc_ovr_all.csv", index=False, encoding="utf-8-sig"); p.to_csv(OUT / "feature_auc_pairwise_all.csv", index=False, encoding="utf-8-sig"); k.to_csv(OUT / "feature_kruskal_all.csv", index=False, encoding="utf-8-sig"); sm.to_csv(OUT / "feature_auc_summary.csv", index=False, encoding="utf-8-sig"); sm.head(100).to_csv(OUT / "feature_auc_top100.csv", index=False, encoding="utf-8-sig")
    figures(data, sm)
    dist = data.label.value_counts().reindex([0, 1, 2], fill_value=0); top = sm.iloc[0] if len(sm) else None
    lines = ["# 三分类AE风险任务：Feature分类潜力报告", "> 以单变量AUC为首要评价标准；结果用于初筛，不替代多变量模型和独立验证。", "", "## 1. 数据与方法", "", f"- 有效Label 0/1/2病例：{len(data)}；Label 0={dist[0]}，Label 1={dist[1]}，Label 2={dist[2]}。", f"- 识别到组学/气道特征：{len(features)}个。", "- 每个feature计算one-vs-rest AUC、三组两两AUC、Wilcoxon/Mann-Whitney P、Cohen's d和BH-FDR，并计算三分类Kruskal-Wallis检验。", "- 同时报告`auc_best=max(AUC,1-AUC)`，用于消除单个feature方向的影响。", "", "## 2. 结果概览", "", f"- one-vs-rest检验数：{len(o)}；BH-FDR < 0.05：{int((o.fdr_bh < .05).sum()) if len(o) else 0}。", f"- 两两AUC检验数：{len(p)}；BH-FDR < 0.05：{int((p.fdr_bh < .05).sum()) if len(p) else 0}。", f"- Kruskal-Wallis检验数：{len(k)}；BH-FDR < 0.05：{int((k.fdr_bh < .05).sum()) if len(k) else 0}。"]
    if top is not None: lines.append(f"- Top feature：`{top.feature}`；两两AUC宏平均={top.pairwise_auc_macro:.3f}，最弱两两AUC={top.pairwise_auc_min:.3f}。")
    lines += ["", "![标签分布](ordinal_feature_auc/figs/label_distribution.png)", "", "![Top20](ordinal_feature_auc/figs/top20_pairwise_auc.png)", "", "## 3. Top 30 Feature", ""]
    lines += md_table(sm, ["feature", "pairwise_auc_macro", "pairwise_auc_min", "auc_ovr_0", "auc_ovr_1", "auc_ovr_2", "kruskal_fdr"], 30)
    lines += ["", "## 4. 旧R脚本整合说明", "", "- `refine.R`/`wilcox.R`：迁移单变量AUC与Wilcoxon思想。", "- `wilcox_Kruskal.R`：迁移Kruskal-Wallis和两两比较思想。", "- `classify.R`：校准、H-L和DCA留到后续模型阶段；三分类应采用one-vs-rest或multinomial模型后再使用。", "- `surv_R.R`：生存分析，与当前Label 0/1/2任务无关。", "", "## 5. 输出文件", "", "- `feature_auc_summary.csv`：每个feature的综合AUC摘要。", "- `feature_auc_ovr_all.csv`：one-vs-rest结果。", "- `feature_auc_pairwise_all.csv`：两两AUC结果。", "- `feature_kruskal_all.csv`：三分类Kruskal-Wallis结果。"]
    md = "\n".join(lines) + "\n"; (OUT / "ordinal_feature_auc_report.md").write_text(md, encoding="utf-8"); (OUT / "ordinal_feature_auc_report.html").write_text(html_report(md), encoding="utf-8")
    print(f"rows={len(data)} features={len(features)} ovr={len(o)} pairwise={len(p)} kruskal={len(k)} output={OUT}")


if __name__ == "__main__": main()
