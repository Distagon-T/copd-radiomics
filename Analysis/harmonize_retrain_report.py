"""Protocol-confounding correction (within-cohort standardization) + retrain.

Between-cohort differences in scan protocol / contrast / body habitus can
inflate pooled AUC. This script harmonizes every feature with a within-cohort
z-score (each cohort is centered/scaled to mean 0 / sd 1 per feature), then
re-trains the two models already used:

  1. top-25 Linear SVM  (fixed global top-25 features, decision-score AUC)
  2. glmnet (L1 logistic, nested in-fold screening + LASSO selection)

It reports the AUC before vs after harmonization to quantify how much of the
apparent performance was protocol confounding.
"""

from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path

os.environ["SVM_KERNEL"] = "linear"   # 强制 linear（避免环境变量残留）

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from lasso_svm_nested import find_col, is_feature
from lasso_svm_ordinal import INPUT, CLASSES, safe_auc
from lasso_svm_strategy_ab import screen_binary, fit_lasso, predict_lasso
from svm_lasso_topk_alpha import impute_fit, zscore_fit, zscore_apply, fit_svm, predict_svm, tune_svm, TOP_K

SEED = 20260830
OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\harmonize_report")
SVM_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\svm_lasso_top25")
AB_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\strategy_ab")


def load_work():
    df = pd.read_csv(INPUT, low_memory=False)
    pid = find_col(df, ["PatientID", "patient_id", "Patient_ID"])
    lab = find_col(df, ["Label", "label"])
    coh = find_col(df, ["cohort", "Cohort", "sequence", "序列"], False)
    if coh is None:
        coh = "_cohort"; df[coh] = "pooled"
    names = [c for c in df.columns if is_feature(c)]
    valid = pd.to_numeric(df[lab], errors="coerce").isin(CLASSES)
    work = df.loc[valid, [pid, coh, lab] + names].copy()
    work["Label"] = pd.to_numeric(work[lab], errors="coerce").astype(int)
    work["cohort"] = work[coh].astype(str)
    work = work.drop_duplicates(pid).reset_index(drop=True)
    X_all = work[names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return work, X_all, names, work.Label.to_numpy(int), work.cohort.to_numpy(str)


def within_cohort_zscore(X, groups):
    """Per cohort, per feature: (x - cohort_mean) / cohort_sd  (unsupervised)."""
    Xh = X.copy()
    for coh in np.unique(groups):
        m = groups == coh
        mu = np.nanmean(Xh[m], axis=0)
        sd = np.nanstd(Xh[m], axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        Xh[m] = (Xh[m] - mu) / sd
    return Xh


def run_topk_svm(work, Xh, names, label, groups, s, topk):
    keep = np.arange(len(work)) if s == "A" else np.flatnonzero(np.isin(label, [0, 2]))
    ybin = (label[keep] != 0).astype(int) if s == "A" else (label[keep] == 2).astype(int)
    idx = [names.index(f) for f in topk]
    outer = GroupKFold(n_splits=work.cohort.nunique())
    ys, ss = [], []
    for tr0, te0 in outer.split(Xh[keep], ybin, groups[keep]):
        tr, te_in = keep[tr0], keep[te0]
        imp = impute_fit(Xh[tr][:, idx])
        Xtr = imp.transform(Xh[tr][:, idx])
        Xte = imp.transform(Xh[te_in][:, idx])
        sc = zscore_fit(Xtr)
        Xtr, Xte = zscore_apply(sc, Xtr), zscore_apply(sc, Xte)
        C = tune_svm(Xtr, ybin[tr0])
        m = fit_svm(Xtr, ybin[tr0], C)
        score, _ = predict_svm(m, Xte)
        yte = (label[te_in] != 0).astype(int) if s == "A" else (label[te_in] == 2).astype(int)
        ys.append(yte); ss.append(score)
    y_all, score_all = np.concatenate(ys), np.concatenate(ss)
    return safe_auc(y_all, score_all)


def run_glmnet(work, Xh, names, label, groups, s):
    keep = np.arange(len(work)) if s == "A" else np.flatnonzero(np.isin(label, [0, 2]))
    ybin = (label[keep] != 0).astype(int) if s == "A" else (label[keep] == 2).astype(int)
    outer = GroupKFold(n_splits=work.cohort.nunique())
    ys, ss = [], []
    for tr0, te0 in outer.split(Xh[keep], ybin, groups[keep]):
        tr, te_in = keep[tr0], keep[te0]
        ytr = ybin[tr0]
        cand, _ = screen_binary(Xh[tr], ytr, names)
        idx = [names.index(f) for f in cand]
        lb = fit_lasso(Xh[tr][:, idx], ytr, cand)
        _, score, _ = predict_lasso(lb, Xh[te_in][:, idx])
        yte = (label[te_in] != 0).astype(int) if s == "A" else (label[te_in] == 2).astype(int)
        ys.append(yte); ss.append(score)
    y_all, score_all = np.concatenate(ys), np.concatenate(ss)
    return safe_auc(y_all, score_all)


def data_uri(p):
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def table_html(df, n=50):
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


CSS = "<style>body{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1200px;margin:30px auto;padding:0 24px;line-height:1.6;color:#222}h1,h2{color:#17365d}table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 20px}th,td{border:1px solid #d9e2f3;padding:5px 7px}th{background:#eaf2f8}figure{display:inline-block;vertical-align:top;width:70%;margin:8px;text-align:center}figure img{max-width:100%;border:1px solid #ddd}figcaption{font-size:12px;color:#555}.note{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}.ok{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px}code{background:#f3f3f3;padding:2px 4px}</style>"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    work, X_all, names, label, groups = load_work()
    Xh = within_cohort_zscore(X_all, groups)

    topk = {}
    for s in ["A", "B"]:
        topk[s] = [str(x) for x in pd.read_csv(SVM_DIR / f"top{TOP_K}_features_strategy_{s}.csv")["feature"].dropna()]

    # original (unharmonized) AUC from existing reports
    svm_orig = {s: float(pd.read_csv(SVM_DIR / f"svm_lasso_top{TOP_K}_strategy_{s}_linear_summary.csv")["auc"].iloc[0]) for s in ["A", "B"]}
    ab = pd.read_csv(AB_DIR / "strategy_ab_summary.csv")
    glm_orig = {s: float(ab.loc[ab.strategy.str.startswith(f"{s}_") & ab.strategy.str.contains("_LASSO"), "auc"].iloc[0]) for s in ["A", "B"]}

    rows = []
    for s in ["A", "B"]:
        svm_h = run_topk_svm(work, Xh, names, label, groups, s, topk[s])
        glm_h = run_glmnet(work, Xh, names, label, groups, s)
        rows.append({"strategy": s, "model": "top25_LinearSVM", "original_auc": svm_orig[s], "harmonized_auc": svm_h, "delta": svm_h - svm_orig[s]})
        rows.append({"strategy": s, "model": "glmnet(LASSO)", "original_auc": glm_orig[s], "harmonized_auc": glm_h, "delta": glm_h - glm_orig[s]})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "harmonize_auc_comparison.csv", index=False, encoding="utf-8-sig")

    # simple bar chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(comp))
    w = 0.35
    ax.bar(x - w / 2, comp["original_auc"], w, label="original", color="#999999")
    ax.bar(x + w / 2, comp["harmonized_auc"], w, label="after within-cohort standardization", color="#2ca02c")
    ax.set_xticks(x); ax.set_xticklabels([f"{r.strategy} {r.model}" for r in comp.itertuples()], fontsize=8)
    ax.set_ylim(0.4, 0.85); ax.set_ylabel("Pooled OOF AUC"); ax.legend(); ax.grid(axis="y", alpha=.2); ax.axhline(.5, ls="--", color="gray")
    fig.tight_layout()
    p = OUT / "harmonize_auc_comparison.png"; fig.savefig(p, dpi=170); plt.close(fig)

    json.dump({"n": len(work), "n_features": len(names), "comparison": comp.to_dict(orient="records")},
              open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>Protocol harmonization report</title>{CSS}</head><body>
<h1>协议混杂校正（队内标准化）前后对比报告</h1>
<p>有效病例 {len(work)}，初始特征 {len(names)}。针对 top-25 SVM 与 glmnet 的 pooled OOF AUC（decision/log-odds）对比：<b>original</b> = 不做任何协方差校正；<b>harmonized</b> = 每个特征在每个队列内做 z-score（消除队列间均值/方差差异，非监督、不涉及标签）。</p>
{table_html(comp, 10)}
<div class="ok">解读：若 harmonized AUC 明显低于 original，说明原来的高 AUC 有一部分来自扫描协议/队列间差异（混杂乐观）；若两者接近，说明信号在消除协议差异后仍然存在、更可信。</div>
<h2>图：校正前后 AUC</h2>
<figure><img src="{data_uri(p)}"><figcaption>harmonize_auc_comparison</figcaption></figure>
<h2>方法说明</h2>
<ul>
<li>队内标准化：对每个特征，用该队列的均值/标准差做 z-score（训练与测试队列各自用自己的统计量，均不涉及标签）。</li>
<li>top-25 SVM：固定全局 top-25 特征 + Linear SVM（C∈0.01–10，训练折内选），AUC 用 decision function。</li>
<li>glmnet：L1 logistic（LogisticRegressionCV，penalty='l1'，saga，balanced 权重），每个外层训练折内重新单变量筛选 + LASSO 选特征，AUC 用 log-odds。</li>
<li>完整 CSV 见 <code>harmonize_auc_comparison.csv</code>。</li>
</ul>
<div class="note">ComBat 的完整经验贝叶斯版本可进一步去除方差/协方差结构，这里用队内 z-score 作为透明可复现的第一步；若需要我也可以补 ComBat 版。</div></body></html>"""
    (OUT / "harmonize_report.html").write_text(html_text, encoding="utf-8")
    print(comp.to_string(index=False))
    print(f"report={OUT / 'harmonize_report.html'}")


if __name__ == "__main__":
    main()
