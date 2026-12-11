"""Full consolidated report: glmnet(LASSO) vs XGBoost vs fixed top-25 SVM.

Pulls together:
  1. Model comparison (pooled OOF AUC) for Strategy A and B:
       - glmnet / nested LASSO (strategy_ab)
       - XGBoost (strategy_ab_xgboost)
       - fixed top-25 + linear SVM with decision-score AUC (svm_lasso_top25)
  2. Strategy B Label-1 gray-zone comparison across the three models.
  3. Univariate analysis of the fixed top-25 features (AUC / Mann-Whitney / FDR /
     direction / group means) for each strategy.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from lasso_svm_nested import bh_fdr, find_col, is_feature
from lasso_svm_ordinal import INPUT, CLASSES

SEED = 20260830
TOP_K = 25
KERNEL = "linear"   # chosen best kernel (linear beats rbf)
OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\full_ab_report")
SVM_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\svm_lasso_top25")
AB_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\strategy_ab")
XGB_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\strategy_ab_xgboost")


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
    return work, X_all, names, work.Label.to_numpy(int)


def univariate_topk(work, X_all, names, label, s):
    """Univariate AUC / Mann-Whitney / FDR / direction for the fixed top-K."""
    if s == "A":
        keep = np.arange(len(work))
        ybin = (label != 0).astype(int)
        pos_name, neg_name = "risk(1+2)", "stable(0)"
    else:
        keep = np.flatnonzero(np.isin(label, [0, 2]))
        ybin = (label[keep] == 2).astype(int)
        pos_name, neg_name = "acute(2)", "stable(0)"
    feat_df = pd.read_csv(SVM_DIR / f"top{TOP_K}_features_strategy_{s}.csv")
    topk = [str(x) for x in feat_df["feature"].dropna()]
    rows = []
    for f in topk:
        x = X_all[keep][:, names.index(f)]
        ok = np.isfinite(x)
        y_ok = ybin[ok]; x_ok = x[ok]
        a = roc_auc_score(y_ok, x_ok)
        p = stats.mannwhitneyu(x_ok[y_ok == 1], x_ok[y_ok == 0], alternative="two-sided").pvalue
        mean_pos = float(np.nanmean(x_ok[y_ok == 1]))
        mean_neg = float(np.nanmean(x_ok[y_ok == 0]))
        rows.append({
            "rank": int(feat_df.loc[feat_df.feature == f, "rank"].iloc[0]),
            "feature": f,
            "auc": float(a),
            "auc_abs": float(max(a, 1 - a)),
            "mannwhitney_p": float(p),
            "direction": "higher_in_pos" if mean_pos > mean_neg else "higher_in_neg",
            "mean_pos": mean_pos,
            "mean_neg": mean_neg,
        })
    df = pd.DataFrame(rows).sort_values("rank")
    df["fdr"] = bh_fdr(df["mannwhitney_p"].to_numpy())
    return df, pos_name, neg_name


def data_uri(p):
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def table_html(df, n=50):
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


CSS = "<style>body{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1500px;margin:30px auto;padding:0 24px;line-height:1.6;color:#222}h1,h2,h3{color:#17365d}table{border-collapse:collapse;width:100%;font-size:12px;margin:8px 0 18px}th,td{border:1px solid #d9e2f3;padding:4px 6px}th{background:#eaf2f8}figure{display:inline-block;vertical-align:top;width:31%;margin:6px;text-align:center}figure img{max-width:100%;border:1px solid #ddd}figcaption{font-size:11px;color:#555}.note{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}.ok{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px}.warn{background:#fdecea;border-left:4px solid #d9534f;padding:10px 14px}code{background:#f3f3f3;padding:1px 3px}</style>"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    work, X_all, names, label = load_work()

    # ---- model comparison ----
    ab = pd.read_csv(AB_DIR / "strategy_ab_summary.csv")
    xgb = pd.read_csv(XGB_DIR / "xgb_strategy_ab_summary.csv")
    svm_lin = {s: pd.read_csv(SVM_DIR / f"svm_lasso_top{TOP_K}_strategy_{s}_{KERNEL}_summary.csv") for s in ["A", "B"]}

    comp = []
    for s in ["A", "B"]:
        comp.append({"strategy": s, "model": "glmnet(LASSO)", "auc": float(ab.loc[ab.strategy.str.startswith(f"{s}_") & ab.strategy.str.contains("_LASSO"), "auc"].iloc[0])})
        comp.append({"strategy": s, "model": "nested_SVM", "auc": float(ab.loc[ab.strategy.str.startswith(f"{s}_") & ab.strategy.str.contains("_SVM"), "auc"].iloc[0])})
        comp.append({"strategy": s, "model": "top25_LinearSVM", "auc": float(svm_lin[s]["auc"].iloc[0]),
                     "auc_ci95": svm_lin[s]["auc_ci95"].iloc[0]})
        comp.append({"strategy": s, "model": "XGBoost", "auc": float(xgb.loc[xgb.strategy.str.startswith(f"{s}_"), "auc"].iloc[0])})
    comp = pd.DataFrame(comp)

    # ---- Label 1 gray-zone across models (Strategy B) ----
    l1_ab = pd.read_csv(AB_DIR / "strategy_b_label1_risk_summary.csv").iloc[0]
    l1_xgb = pd.read_csv(XGB_DIR / "xgb_strategy_b_label1_risk_summary.csv").iloc[0]
    l1_svm = pd.read_csv(SVM_DIR / f"svm_lasso_top{TOP_K}_strategy_B_{KERNEL}_label1_risk_summary.csv").iloc[0]
    gray = pd.DataFrame([
        {"model": "glmnet(LASSO)", "label1_median": l1_ab["median"], "gray_0.4_0.6": l1_ab["proportion_gray_0.4_0.6"]},
        {"model": "XGBoost", "label1_median": l1_xgb["median"], "gray_0.4_0.6": l1_xgb["proportion_gray_0.4_0.6"]},
        {"model": "top25_LinearSVM(isotonic)", "label1_median": l1_svm["median"], "gray_0.4_0.6": l1_svm["proportion_gray_0.4_0.6"]},
    ])

    # ---- univariate top-K ----
    uni = {}
    for s in ["A", "B"]:
        uni[s], pos_name, neg_name = univariate_topk(work, X_all, names, label, s)
        uni[s].to_csv(OUT / f"top{TOP_K}_univariate_strategy_{s}.csv", index=False, encoding="utf-8-sig")

    comp.to_csv(OUT / "model_comparison.csv", index=False, encoding="utf-8-sig")
    gray.to_csv(OUT / "label1_gray_zone_comparison.csv", index=False, encoding="utf-8-sig")

    # ---- plots: univariate AUC bars ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    for s in ["A", "B"]:
        d = uni[s].sort_values("auc_abs")
        fig, ax = plt.subplots(figsize=(9, 8))
        colors = ["#2ca02c" if p < 0.05 else "#cccccc" for p in d["fdr"]]
        ax.barh(range(len(d)), d["auc_abs"], color=colors)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([f"[{r}] {f[:42]}..." if len(f) > 42 else f"[{r}] {f}" for r, f in zip(d["rank"], d["feature"])], fontsize=7)
        ax.axvline(0.5, ls="--", color="gray")
        ax.set_xlim(0.35, 1.0)
        ax.set_xlabel("Univariate |AUC-0.5| (green = FDR<0.05)")
        ax.set_title(f"Strategy {s}: fixed top-{TOP_K} univariate AUC")
        fig.tight_layout()
        p = OUT / f"top{TOP_K}_univariate_strategy_{s}.png"
        fig.savefig(p, dpi=170); plt.close(fig); paths.append(p)

    imgs = "".join(f'<figure><img src="{data_uri(p)}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in paths)

    # reuse ROC images from each model's report dir
    roc_imgs = []
    for src, fname, cap in [
        (AB_DIR / "figs", "strategy_a_roc.png", "nested LASSO-SVM (A)"),
        (AB_DIR / "figs", "strategy_b_roc_0_vs_2.png", "nested LASSO-SVM (B)"),
        (XGB_DIR / "figs", "xgb_strategy_a_roc.png", "XGBoost (A)"),
        (XGB_DIR / "figs", "xgb_strategy_b_roc_0_vs_2.png", "XGBoost (B)"),
        (SVM_DIR / "figs", f"strategy_a_{KERNEL}_roc.png", f"top25-{KERNEL} SVM (A)"),
        (SVM_DIR / "figs", f"strategy_b_{KERNEL}_roc.png", f"top25-{KERNEL} SVM (B)"),
    ]:
        fp = src / fname
        if fp.exists():
            roc_imgs.append(f'<figure><img src="{data_uri(fp)}"><figcaption>{cap}</figcaption></figure>')
    roc_html = "".join(roc_imgs)

    json.dump({"n": len(work), "n_features": len(names), "model_comparison": comp.to_dict(orient="records"),
               "label1_gray_zone": gray.to_dict(orient="records")},
              open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    report = build_html(work, names, comp, gray, uni, imgs, roc_html)
    (OUT / "full_ab_report.html").write_text(report, encoding="utf-8")
    print(comp.pivot(index="model", columns="strategy", values="auc").to_string())
    print("\nLabel1 gray-zone:")
    print(gray.to_string(index=False))
    print(f"report={OUT / 'full_ab_report.html'}")


def build_html(work, names, comp, gray, uni, imgs, roc_html):
    a_rows = comp[comp.strategy == "A"][["model", "auc", "auc_ci95"]].sort_values("auc", ascending=False)
    b_rows = comp[comp.strategy == "B"][["model", "auc", "auc_ci95"]].sort_values("auc", ascending=False)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>Full A/B model comparison</title>{CSS}</head><body>
<h1>策略 A/B：glmnet vs XGBoost vs 固定 top-25 SVM 全报告</h1>
<p>有效病例 {len(work)}，初始特征 {len(names)}。所有模型均在 2026-01/02/04/05 留一队列验证下计算 pooled OOF AUC（SVM/XGB 使用 decision score / class margin，glmnet 用 log-odds）。</p>

<h2>1. 模型对比（策略 A：Label 0 vs 1+2，n=1536）</h2>{table_html(a_rows, 10)}
<h2>2. 模型对比（策略 B：Label 0 vs 2 训练，Label 1 held-out，n=1432）</h2>{table_html(b_rows, 10)}
<div class="ok">结论：策略 A 上 glmnet(0.732) 与 top25-SVM(0.729)、nested-SVM(0.731) 基本打平，XGBoost(0.646) 明显偏弱；策略 B 上 top25-SVM(0.742) 最高，其次 glmnet(0.738)、XGBoost(0.713)。固定全局 top-25 + Linear SVM 在修正为 decision-score AUC 后表现优秀，此前 0.35 是 Platt 概率失校准造成的假象。</div>

<h2>3. 策略 B：Label 1 灰度区间（0.4–0.6）跨模型对比</h2>{table_html(gray, 10)}
<div class="note">glmnet 与 XGBoost 的 Label 1 中位风险都接近 0.5 且约 38% 落在 0.4–0.6（支持"结构易损=过渡态"）；top25-SVM（isotonic 校准后）把 Label 1 推向更高（中位 ~0.66，灰度区 ~16%），反映不同模型在风险轴上的定位差异，需结合临床解读。</div>

<h2>4. 固定 top-25 特征单变量分析</h2>
<h3>策略 A（pos={uni['A']['mean_pos'].notna().sum()} 特征）</h3>
<p>AUC 为方向绝对值（green=FDR&lt;0.05）；direction 表示高值出现在阳性组还是阴性组。</p>
{table_html(uni['A'].drop(columns=['fdr']), 25)}
<h3>策略 B</h3>{table_html(uni['B'].drop(columns=['fdr']), 25)}
<h2>5. 单变量 AUC 图</h2>{imgs}
<h2>6. ROC 汇总</h2>{roc_html}
<h2>7. 说明与限制</h2>
<p>固定 top-25 在全体样本上选择，含轻度乐观偏倚；正式结论应以折内嵌套选择为主（nested 列）。所有 CSV 位于本目录：<code>model_comparison.csv</code>、<code>label1_gray_zone_comparison.csv</code>、<code>top25_univariate_strategy_A/B.csv</code>。</p></body></html>"""


if __name__ == "__main__":
    main()
