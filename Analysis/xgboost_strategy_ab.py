"""XGBoost versions of the two acute-exacerbation deployment strategies.

Mirrors lasso_svm_strategy_ab.py: the same nested leave-one-cohort-out design,
the same in-fold univariate screening (screen_binary) and L1-logistic (LASSO)
feature selection, but the final predictive model is XGBoost instead of SVM.

  * Strategy A: Label 0  vs  (Label 1 + Label 2)  -- aggressive screening pool.
  * Strategy B: train only on Label 0 vs Label 2, then score held-out Label 1
    patients with P(Label 2) from XGBoost as a continuous risk score.

ROC/AUC uses XGBoost raw class margin; the Strategy B risk score is the
XGBoost probability of Label 2 (a proper 0-1 probability, unlike the SVM Platt
probability which is miscalibrated under balanced weights).
"""

from __future__ import annotations

import base64
import html
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_curve
from sklearn.model_selection import GroupKFold, ParameterGrid, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from lasso_svm_strategy_ab import (
    INPUT,
    CLASSES,
    SEED,
    auc_ci,
    binary_metrics,
    find_col,
    fit_lasso,
    is_feature,
    safe_auc,
    screen_binary,
    table,
)

REPORT_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\strategy_ab_xgboost")
FIG = REPORT_DIR / "figs"
XGB_GRID = list(ParameterGrid({"n_estimators": [100, 250], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1]}))


def fit_xgb(X, y, p):
    imp = SimpleImputer(strategy="median")
    z = imp.fit_transform(X)
    weights = compute_sample_weight(class_weight="balanced", y=y)
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        n_jobs=1,
        random_state=SEED,
        verbosity=0,
        n_estimators=p["n_estimators"],
        max_depth=p["max_depth"],
        learning_rate=p["learning_rate"],
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
    )
    model.fit(z, y, sample_weight=weights)
    return {"imp": imp, "model": model}


def predict_xgb(b, X):
    z = b["imp"].transform(X)
    proba = b["model"].predict_proba(z)[:, 1]
    margin = np.asarray(b["model"].predict(z, output_margin=True)).ravel()
    pred = b["model"].predict(z).astype(int)
    return proba, margin, pred


def tune_xgb(X, y):
    scores = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for tr, va in cv.split(X, y):
        for p in XGB_GRID:
            m = fit_xgb(X[tr], y[tr], p)
            _, _, pred = predict_xgb(m, X[va])
            scores.setdefault((p["n_estimators"], p["max_depth"], p["learning_rate"]), []).append(float(balanced_accuracy_score(y[va], pred)))
    means = {k: float(np.mean(v)) for k, v in scores.items()}
    key = max(means, key=means.get)
    return {"n_estimators": key[0], "max_depth": key[1], "learning_rate": key[2]}, means


def plot_results(a, b, imp_sum):
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, ax = plt.subplots(figsize=(6, 5))
    y = a.binary_target.to_numpy(int)
    s = a.xgb_score.to_numpy(float)
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, lw=2, label=f"Strategy A AUC={safe_auc(y, s):.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="False-positive rate", ylabel="Sensitivity", title="XGBoost Strategy A: Label 0 vs Label 1+2 ROC")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    p = FIG / "xgb_strategy_a_roc.png"; fig.savefig(p, dpi=180); plt.close(fig); paths.append(p)

    b02 = b[b.Label.isin([0, 2])]
    yy = (b02.Label == 2).astype(int).to_numpy()
    ss = b02.xgb_score.to_numpy(float)
    fig, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(yy, ss)
    ax.plot(fpr, tpr, lw=2, label=f"Label 0 vs 2 AUC={safe_auc(yy, ss):.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="False-positive rate", ylabel="Sensitivity", title="XGBoost Strategy B: pure Label 0 vs 2 ROC")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    p = FIG / "xgb_strategy_b_roc_0_vs_2.png"; fig.savefig(p, dpi=180); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {0: "#4c78a8", 1: "#f2cf5b", 2: "#e45756"}
    labels = {0: "Label 0", 1: "Label 1 (not trained)", 2: "Label 2"}
    for c in CLASSES:
        ax.hist(b.loc[b.Label == c, "risk_score_label2"], bins=np.linspace(0, 1, 21), alpha=.55, label=labels[c], color=colors[c], density=True)
    ax.axvspan(.4, .6, color="#999999", alpha=.2, label="gray zone 0.4–0.6")
    ax.set(xlabel="Risk score = XGBoost P(Label 2)", ylabel="Density", title="XGBoost Strategy B continuous risk scores")
    ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
    p = FIG / "xgb_strategy_b_risk_score_distribution.png"; fig.savefig(p, dpi=180); plt.close(fig); paths.append(p)

    top = imp_sum.sort_values("mean_gain", ascending=False).head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top["feature"], top["mean_gain"], color="#2ca02c")
    ax.set(xlabel="Mean gain importance (Strategy B, outer folds)", title="XGBoost feature importance")
    ax.grid(axis="x", alpha=.2); fig.tight_layout()
    p = FIG / "xgb_feature_importance.png"; fig.savefig(p, dpi=180); plt.close(fig); paths.append(p)
    return paths


def imgs_html(paths):
    return "".join(f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in paths)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT, low_memory=False)
    pid = find_col(df, ["PatientID", "patient_id", "Patient_ID"])
    lab = find_col(df, ["Label", "label"])
    cohort = find_col(df, ["cohort", "Cohort", "sequence", "序列"], False)
    if cohort is None:
        cohort = "_cohort"; df[cohort] = "pooled"
    names = [c for c in df.columns if is_feature(c)]
    valid = pd.to_numeric(df[lab], errors="coerce").isin(CLASSES)
    work = df.loc[valid, [pid, cohort, lab] + names].copy()
    work["Label"] = pd.to_numeric(work[lab], errors="coerce").astype(int)
    work["cohort"] = work[cohort].astype(str)
    work = work.drop_duplicates(pid).reset_index(drop=True)
    X = work[names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y3 = work.Label.to_numpy(int)
    groups = work.cohort.to_numpy(str)

    outer = GroupKFold(n_splits=work.cohort.nunique())
    arows, brows, folds, selections, imp_rows = [], [], [], [], []
    for fold, (tr, te) in enumerate(outer.split(X, y3, groups), 1):
        ya = (y3[tr] != 0).astype(int)
        pa, _ = tune_xgb(X[tr], ya)
        ca, _ = screen_binary(X[tr], ya, names)
        ci = [names.index(f) for f in ca]
        lb = fit_lasso(X[tr][:, ci], ya, ca)
        lsel = lb["selected"]
        selections.extend({"fold": fold, "feature": f, "strategy": "A"} for f in lsel)
        si = [ca.index(f) for f in lsel]
        xb = fit_xgb(X[tr][:, ci][:, si], ya, pa)
        ap, ascore, apred = predict_xgb(xb, X[te][:, ci][:, si])
        ya_test = (y3[te] != 0).astype(int)
        folds.append({"fold": fold, "strategy": "A", "test_cohort": ";".join(sorted(set(groups[te]))), "best_params": json.dumps(pa), "n_screened": len(ca), "n_lasso_selected": len(lsel), **binary_metrics(ya_test, ascore, apred)})
        for i, ri in enumerate(te):
            arows.append({"row_index": int(ri), "PatientID": str(work.iloc[ri][pid]), "cohort": groups[ri], "Label": int(y3[ri]), "binary_target": int(y3[ri] != 0), "xgb_score": float(ascore[i]), "xgb_risk_probability": float(ap[i]), "predicted": int(apred[i])})

        tr02 = tr[np.isin(y3[tr], [0, 2])]
        yb = (y3[tr02] == 2).astype(int)
        pb, _ = tune_xgb(X[tr02], yb)
        cb, _ = screen_binary(X[tr02], yb, names)
        cbi = [names.index(f) for f in cb]
        lbb = fit_lasso(X[tr02][:, cbi], yb, cb)
        lselb = lbb["selected"]
        selections.extend({"fold": fold, "feature": f, "strategy": "B"} for f in lselb)
        sib = [cb.index(f) for f in lselb]
        xbb = fit_xgb(X[tr02][:, cbi][:, sib], yb, pb)
        bp, bscore, bpred = predict_xgb(xbb, X[te][:, cbi][:, sib])
        te02 = np.isin(y3[te], [0, 2])
        yb_test = (y3[te][te02] == 2).astype(int)
        folds.append({"fold": fold, "strategy": "B", "test_cohort": ";".join(sorted(set(groups[te]))), "best_params": json.dumps(pb), "n_screened": len(cb), "n_lasso_selected": len(lselb), **binary_metrics(yb_test, bscore[te02], bpred[te02])})
        for i, ri in enumerate(te):
            brows.append({"row_index": int(ri), "PatientID": str(work.iloc[ri][pid]), "cohort": groups[ri], "Label": int(y3[ri]), "risk_score_label2": float(bp[i]), "xgb_score": float(bscore[i]), "predicted_02": int(bpred[i])})
        gain = np.asarray(xbb["model"].feature_importances_, dtype=float)
        for f, g in zip(lselb, gain):
            imp_rows.append({"fold": fold, "strategy": "B", "feature": f, "gain": float(g)})

    a = pd.DataFrame(arows).sort_values("row_index").reset_index(drop=True)
    b = pd.DataFrame(brows).sort_values("row_index").reset_index(drop=True)
    a.to_csv(REPORT_DIR / "xgb_strategy_a_oof_predictions.csv", index=False, encoding="utf-8-sig")
    b.to_csv(REPORT_DIR / "xgb_strategy_b_oof_risk_scores.csv", index=False, encoding="utf-8-sig")
    fold_df = pd.DataFrame(folds)
    fold_df.to_csv(REPORT_DIR / "xgb_strategy_ab_loco_fold_metrics.csv", index=False, encoding="utf-8-sig")

    ya_all = a.binary_target.to_numpy()
    b02 = b[b.Label.isin([0, 2])]
    yb_all = (b02.Label == 2).astype(int).to_numpy()
    rows = []
    for name, yv, scorev, predv in [
        ("A_Label0_vs_1plus2_XGB", ya_all, a.xgb_score.to_numpy(), a.predicted.to_numpy()),
        ("B_Label0_vs_2_only_XGB", yb_all, b02.xgb_score.to_numpy(), b02.predicted_02.to_numpy()),
    ]:
        ci = auc_ci(yv, scorev)
        rows.append({**{"strategy": name, "auc_ci95": f"[{ci[1]:.3f},{ci[2]:.3f}]"}, **binary_metrics(yv, scorev, predv)})
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT_DIR / "xgb_strategy_ab_summary.csv", index=False, encoding="utf-8-sig")

    l1 = b[b.Label == 1].risk_score_label2
    l1sum = pd.DataFrame([{"n": len(l1), "mean": l1.mean(), "median": l1.median(), "q1": l1.quantile(.25), "q3": l1.quantile(.75), "p10": l1.quantile(.10), "p90": l1.quantile(.90), "proportion_below_0.4": float((l1 < .4).mean()), "proportion_gray_0.4_0.6": float(((l1 >= .4) & (l1 <= .6)).mean()), "proportion_above_0.6": float((l1 > .6).mean())}])
    l1sum.to_csv(REPORT_DIR / "xgb_strategy_b_label1_risk_summary.csv", index=False, encoding="utf-8-sig")
    byc = []
    for coh, g in b.groupby("cohort"):
        g1 = g.loc[g.Label == 1, "risk_score_label2"]
        byc.append({"cohort": coh, "n_total": len(g), "n_label1": int((g.Label == 1).sum()), "label1_mean_risk": float(g1.mean()) if len(g1) else np.nan, "label1_median_risk": float(g1.median()) if len(g1) else np.nan, "label1_gray_zone_fraction": float(((g1 >= .4) & (g1 <= .6)).mean()) if len(g1) else np.nan})
    pd.DataFrame(byc).to_csv(REPORT_DIR / "xgb_strategy_b_label1_by_cohort.csv", index=False, encoding="utf-8-sig")

    sf = pd.DataFrame({"feature": names})
    counts = Counter(x["feature"] for x in selections)
    sf["frequency"] = sf.feature.map(counts).fillna(0).astype(int)
    sf["selection_rate"] = sf.frequency / work.cohort.nunique()
    sf.sort_values(["frequency", "feature"], ascending=[False, True]).to_csv(REPORT_DIR / "xgb_strategy_ab_lasso_selection_frequency.csv", index=False, encoding="utf-8-sig")
    imp_sum = pd.DataFrame(imp_rows).groupby("feature", as_index=False).agg(mean_gain=("gain", "mean"), folds_present=("fold", "nunique"))
    imp_sum.sort_values("mean_gain", ascending=False).to_csv(REPORT_DIR / "xgb_feature_importance.csv", index=False, encoding="utf-8-sig")

    paths = plot_results(a, b, imp_sum)
    json.dump({"n": len(work), "n_features": len(names), "xgboost_version": xgb.__version__, "summary": summary.to_dict(orient="records"), "label1_risk_summary": l1sum.to_dict(orient="records"), "strategy_b_label1_by_cohort": byc}, open(REPORT_DIR / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    report = build_report(work, names, summary, fold_df, l1sum, imp_sum, sf, paths)
    (REPORT_DIR / "xgb_strategy_ab_report.html").write_text(report, encoding="utf-8")
    (REPORT_DIR / "xgb_strategy_ab_report.md").write_text("# XGBoost Strategy A/B\n\n完整解释和图表见 `xgb_strategy_ab_report.html`。", encoding="utf-8")
    print(summary.to_string(index=False))
    print("Label1 risk summary:")
    print(l1sum.to_string(index=False))
    print(f"report={REPORT_DIR / 'xgb_strategy_ab_report.html'}")


def build_report(work, names, summary, fold_df, l1sum, imp_sum, sf, paths):
    imgs = imgs_html(paths)
    stable = sf.sort_values(["frequency", "feature"], ascending=[False, True]).head(30)
    prev = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\strategy_ab\strategy_ab_summary.csv")
    if prev.exists():
        old = pd.read_csv(prev)
        old = old[old.strategy.str.endswith("_SVM") | old.strategy.str.endswith("_LASSO")]
        comparison = pd.concat([old, summary], ignore_index=True)
    else:
        comparison = summary
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>Strategy A/B XGBoost</title><style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.6;color:#222}}h1,h2{{color:#17365d}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 20px}}th,td{{border:1px solid #d9e2f3;padding:5px 7px}}th{{background:#eaf2f8}}figure{{display:inline-block;vertical-align:top;width:47%;margin:8px;text-align:center}}figure img{{max-width:100%;border:1px solid #ddd}}.note{{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}}.ok{{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px}}</style></head><body><h1>策略 A/B：XGBoost 风险预警报告</h1><p>有效病例 {len(work)}，初始特征 {len(names)}。外层采用 2026-01/02/04/05 留一序列验证；内层重新做单变量筛选、LASSO 特征选择与 XGBoost 超参搜索（n_estimators/max_depth/learning_rate）。类别不平衡用训练折 balanced sample weight 处理，未用 SMOTE。</p>
<h2>1. XGBoost 结果</h2>{table(summary)}
<h2>2. 与 LASSO/SVM 策略 A/B 对比</h2>{table(comparison)}
<p>XGBoost 的 AUC 使用原始 class margin 计算；策略 B 的风险分采用 XGBoost 概率 P(Label 2)，这是严格 0–1 的连续量，可直接用于灰度区间判定。</p>
<h2>3. 策略 B：Label 1 灰度区间（held-out）</h2>{table(l1sum)}
<div class='ok'>0.4–0.6 灰度区间是探索性区间，非临床结局校准阈值。若 Label 1 分数集中在中间，支持其作为稳定↔急性过渡态的假设；若偏向两端，则提示过渡态假设未获支持或标签存在异质性。</div>
<h2>4. 各序列外层结果</h2>{table(fold_df, 20)}
<h2>5. XGBoost 特征重要性（策略 B）</h2>{table(imp_sum.sort_values('mean_gain', ascending=False), 25)}
<h2>6. LASSO 选择稳定性（特征选择阶段）</h2>{table(stable, 30)}
<h2>7. 图表</h2>{imgs}
<h2>8. 结论与限制</h2><p>XGBoost 作为非线性模型，若在策略 A/B 上相对 LASSO/SVM 有提升，说明存在非线性/交互效应；若没有提升，则提示线性可加信号已接近饱和。Label 1 的 held-out 连续风险分仍需以前瞻性随访终点验证灰度区间的临床意义。</p><p>限制：候选特征可能含上一阶段预筛选乐观偏倚（本脚本内层已重新筛选）；跨序列验证不等同独立医院外部队列；风险分为代理终点构造。</p><p>机器可读结果：<code>xgb_strategy_a_oof_predictions.csv</code>、<code>xgb_strategy_b_oof_risk_scores.csv</code>、<code>xgb_strategy_ab_loco_fold_metrics.csv</code>、<code>xgb_strategy_ab_summary.csv</code>、<code>xgb_strategy_b_label1_risk_summary.csv</code>、<code>xgb_feature_importance.csv</code>、<code>summary.json</code>。</p></body></html>"""


if __name__ == "__main__":
    main()
