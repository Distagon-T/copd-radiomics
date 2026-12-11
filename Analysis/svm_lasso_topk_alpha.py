"""SVM with elastic-net (alpha-tunable) top-K features, Strategy A/B.

Mirrors the R script Rscripts/svm_lasso_top25_strategy_ab.R:

  1. Feature selection: run elastic-net logistic regression (alpha/l1_ratio grid
     {0.5, 0.8, 1.0}) on the working population, pick the best mixing by CV, and
     take the TOP_K features with largest |coefficient| as a FIXED feature set.
  2. Classify with Linear SVM (C grid pushed to small values for strong
     regularization) under leave-one-cohort-out, with STRICT Z-score scaling
     computed on the training fold only and applied to the test fold.
  3. Strategy A = Label 0 vs (Label 1 + 2); Strategy B = train on Label 0 vs 2,
     score held-out Label 1 with P(Label 2).

Outputs OOF predictions, fold metrics, summary + bootstrap CI and an HTML report.
"""

from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import SVC

from lasso_svm_nested import find_col, is_feature
from lasso_svm_ordinal import INPUT, CLASSES, safe_auc

SEED = 20260830
TOP_K = 25
KERNEL = os.environ.get("SVM_KERNEL", "linear")   # SVM 核：linear / rbf
GAMMA = "scale"                    # rbf 用；"scale"=1/n_features，也可设 0.01/0.1/1
L1_GRID = [0.5, 0.8, 1.0]          # 弹性网混合系数（1.0=纯LASSO）
C_GRID = [0.01, 0.1, 1, 10]        # 强正则化：向极小值推移
OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\svm_lasso_top25")
FIG = OUT / "figs"


def impute_fit(X):
    imp = SimpleImputer(strategy="median")
    imp.fit(X)
    return imp


def zscore_fit(X):
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    return mu, sd


def zscore_apply(sc, X):
    mu, sd = sc
    return (X - mu) / sd


def pre_screen(X, y, names, top=400):
    """Fast univariate pre-screen by |AUC-0.5| to shrink the elastic-net pool."""
    rows = []
    for j, name in enumerate(names):
        x = X[:, j]
        ok = np.isfinite(x)
        if ok.sum() < max(20, int(0.5 * len(y))) or np.unique(x[ok]).size < 2:
            continue
        pos, neg = ok & (y == 1), ok & (y == 0)
        if pos.sum() < 3 or neg.sum() < 3:
            continue
        try:
            a = float(roc_auc_score(y[ok], x[ok]))
            rows.append((name, max(a, 1.0 - a)))
        except ValueError:
            continue
    if not rows:
        return names[: min(top, len(names))]
    rows.sort(key=lambda t: -t[1])
    return [r[0] for r in rows[:top]]


def fit_elasticnet_topk(X, y, names, k=TOP_K):
    """Elastic-net logistic top-k features with alpha (l1_ratio) tuning."""
    pool = pre_screen(X, y, names, top=400)          # 预筛：缩小弹性网候选池
    idx = [names.index(f) for f in pool]
    imp = impute_fit(X[:, idx])
    Xz = imp.transform(X[:, idx])
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    lr = LogisticRegressionCV(
        Cs=6,
        cv=inner,
        penalty="elasticnet",
        solver="saga",
        l1_ratios=list(L1_GRID),
        class_weight="balanced",
        scoring="neg_log_loss",
        max_iter=3000,
        n_jobs=-1,
        random_state=SEED,
    )
    lr.fit(Xz, y)
    l1 = float(lr.l1_ratio_)
    coef = np.asarray(lr.coef_[0])
    ord_idx = np.argsort(-np.abs(coef))[:k]
    return [pool[i] for i in ord_idx], l1


def fit_svm(Xz, y, C):
    return SVC(kernel=KERNEL, C=C, gamma=GAMMA, class_weight="balanced", probability=False, random_state=SEED).fit(Xz, y)


def fit_calibrated(Xz, y, C):
    """Isotonic-calibrated SVM for a proper 0-1 risk score (Platt is unreliable)."""
    base = SVC(kernel=KERNEL, C=C, gamma=GAMMA, class_weight="balanced", probability=False, random_state=SEED)
    cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
    cal.fit(Xz, y)
    return cal


def predict_svm(m, Xz):
    # AUC 一律使用 decision function（Platt 概率在 balanced 权重下失校准）
    return m.decision_function(Xz), m.predict(Xz).astype(int)


def tune_svm(Xz, y):
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best_C, best_score = C_GRID[0], -np.inf
    for C in C_GRID:
        vals = []
        for tr, va in inner.split(Xz, y):
            m = fit_svm(Xz[tr], y[tr], C)
            vals.append(float(balanced_accuracy_score(y[va], m.predict(Xz[va]))))
        sc = float(np.mean(vals))
        if sc > best_score:
            best_score, best_C = sc, C
    return best_C


def binary_metrics(y, score, pred, proba=None):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "auc": safe_auc(y, score),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(sens) if np.isfinite(sens) else np.nan,
        "specificity": float(spec) if np.isfinite(spec) else np.nan,
    }


def bootstrap_auc(y, score, n_boot=1000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        v = safe_auc(y[ix], score[ix])
        if np.isfinite(v):
            vals.append(v)
    return safe_auc(y, score), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def data_uri(p):
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def table_html(df, n=30):
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


CSS = "<style>body{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.6;color:#222}h1,h2{color:#17365d}table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 20px}th,td{border:1px solid #d9e2f3;padding:5px 7px}th{background:#eaf2f8}figure{display:inline-block;vertical-align:top;width:47%;margin:8px;text-align:center}figure img{max-width:100%;border:1px solid #ddd}.note{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}.ok{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px}code{background:#f3f3f3;padding:2px 4px}</style>"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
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
    label = work.Label.to_numpy(int)
    groups = work.cohort.to_numpy(str)

    reports = {}
    for s in ["A", "B"]:
        if s == "A":
            keep = np.arange(len(work))
            ybin = (label != 0).astype(int)
        else:
            keep = np.flatnonzero(np.isin(label, [0, 2]))
            ybin = (label[keep] == 2).astype(int)

        # fixed top-K features + chosen alpha (elastic net), on full working population
        topk, alpha_chosen = fit_elasticnet_topk(X_all[keep], ybin, names, TOP_K)
        idx = [names.index(f) for f in topk]
        pd.DataFrame({"feature": topk, "rank": np.arange(1, len(topk) + 1), "chosen_alpha": alpha_chosen}).to_csv(
            OUT / f"top{TOP_K}_features_strategy_{s}.csv", index=False, encoding="utf-8-sig")

        outer = GroupKFold(n_splits=work.cohort.nunique())
        oof_rows, fold_rows = [], []
        for fold, (tr0, te0) in enumerate(outer.split(X_all[keep], ybin, groups[keep]), 1):
            tr = keep[tr0]
            te_in = keep[te0]                      # working-population test rows
            te_all = np.flatnonzero(groups == groups[te_in[0]])  # full test cohort (incl Label 1)
            ytr = ybin[tr0]

            imp = impute_fit(X_all[tr][:, idx])
            Xtr = imp.transform(X_all[tr][:, idx])
            Xte = imp.transform(X_all[te_all][:, idx])
            sc = zscore_fit(Xtr)
            Xtr, Xte = zscore_apply(sc, Xtr), zscore_apply(sc, Xte)

            C = tune_svm(Xtr, ytr)
            m = fit_svm(Xtr, ytr, C)
            score, pred = predict_svm(m, Xte)
            cal_proba = fit_calibrated(Xtr, ytr, C).predict_proba(Xte)[:, 1] if s == "B" else None

            pos_te = np.array([np.where(te_all == r)[0][0] for r in te_in])
            if s == "A":
                yte = (label[te_in] != 0).astype(int)
            else:
                yte = (label[te_in] == 2).astype(int)
            fold_rows.append({"fold": fold, "strategy": s, "test_cohort": ";".join(sorted(set(groups[te_all]))),
                              "best_C": C, "n_features": len(topk), "chosen_alpha": alpha_chosen,
                              **binary_metrics(yte, score[pos_te], pred[pos_te])})
            for i, ri in enumerate(te_all):
                if s == "A":
                    oof_rows.append({"row_index": int(ri), "PatientID": str(work.iloc[ri][pid]), "cohort": groups[ri],
                                     "Label": int(label[ri]), "binary_target": int(label[ri] != 0),
                                     "svm_score": float(score[i]), "predicted": int(pred[i])})
                else:
                    oof_rows.append({"row_index": int(ri), "PatientID": str(work.iloc[ri][pid]), "cohort": groups[ri],
                                     "Label": int(label[ri]), "risk_score_label2": float(cal_proba[i]),
                                     "svm_score": float(score[i]), "predicted_02": int(pred[i])})

        oof = pd.DataFrame(oof_rows).sort_values("row_index").reset_index(drop=True)
        oof.to_csv(OUT / f"svm_lasso_top{TOP_K}_strategy_{s}_{KERNEL}_oof.csv", index=False, encoding="utf-8-sig")
        fold_df = pd.DataFrame(fold_rows)
        fold_df.to_csv(OUT / f"svm_lasso_top{TOP_K}_strategy_{s}_{KERNEL}_fold_metrics.csv", index=False, encoding="utf-8-sig")

        if s == "A":
            y_all = oof.binary_target.to_numpy(int)
            pooled = binary_metrics(y_all, oof.svm_score.to_numpy(float), oof.predicted.to_numpy(int))
            ci = bootstrap_auc(y_all, oof.svm_score.to_numpy(float))
        else:
            b02 = oof[oof.Label.isin([0, 2])]
            y_all = (b02.Label == 2).astype(int).to_numpy()
            pooled = binary_metrics(y_all, b02.svm_score.to_numpy(float), b02.predicted_02.to_numpy(int))
            ci = bootstrap_auc(y_all, b02.svm_score.to_numpy(float))
            l1 = oof.loc[oof.Label == 1, "risk_score_label2"]
            l1sum = pd.DataFrame([{"n": len(l1), "mean": l1.mean(), "median": l1.median(),
                                   "q1": l1.quantile(.25), "q3": l1.quantile(.75),
                                   "p10": l1.quantile(.10), "p90": l1.quantile(.90),
                                   "proportion_below_0.4": float((l1 < .4).mean()),
                                   "proportion_gray_0.4_0.6": float(((l1 >= .4) & (l1 <= .6)).mean()),
                                   "proportion_above_0.6": float((l1 > .6).mean())}])
            l1sum.to_csv(OUT / f"svm_lasso_top{TOP_K}_strategy_B_{KERNEL}_label1_risk_summary.csv", index=False, encoding="utf-8-sig")
        # build summary row explicitly (avoid dict-unpack edge cases)
        row = dict(pooled)
        row["strategy"] = f"{s}_top{TOP_K}_{KERNEL}SVM"
        row["auc_ci95"] = f"[{ci[1]:.3f},{ci[2]:.3f}]"
        row["chosen_alpha"] = float(alpha_chosen)
        pd.DataFrame([row]).to_csv(OUT / f"svm_lasso_top{TOP_K}_strategy_{s}_{KERNEL}_summary.csv", index=False, encoding="utf-8-sig")
        reports[s] = {"oof": oof, "fold_df": fold_df, "pooled": pooled, "ci": ci, "topk": topk, "alpha": alpha_chosen}
        if s == "B":
            reports[s]["l1sum"] = l1sum

    # ---------- plots ----------
    paths = []
    for s in ["A", "B"]:
        oof = reports[s]["oof"]
        if s == "A":
            y = oof.binary_target.to_numpy(int); score = oof.svm_score.to_numpy(float)
        else:
            b02 = oof[oof.Label.isin([0, 2])]; y = (b02.Label == 2).astype(int).to_numpy(); score = b02.svm_score.to_numpy(float)
        fig, ax = plt.subplots(figsize=(6, 5))
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, lw=2, label=f"Strategy {s} AUC={safe_auc(y, score):.3f}")
        ax.plot([0, 1], [0, 1], "k--"); ax.set(xlabel="False-positive rate", ylabel="Sensitivity",
                                               title=f"Strategy {s}: {KERNEL} SVM (top{TOP_K}) ROC"); ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
        p = FIG / f"strategy_{s.lower()}_{KERNEL}_roc.png"; fig.savefig(p, dpi=180); plt.close(fig); paths.append(p)
    # risk distribution (Strategy B)
    oof = reports["B"]["oof"]
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {0: "#4c78a8", 1: "#f2cf5b", 2: "#e45756"}
    for c in CLASSES:
        sub = oof.loc[oof.Label == c, "risk_score_label2"].dropna()
        if len(sub):
            ax.hist(sub, bins=np.linspace(0, 1, 21), alpha=.55, color=colors[c], label=f"Label {c} (n={len(sub)})", density=True)
    ax.axvspan(.4, .6, color="#999999", alpha=.2, label="gray zone 0.4–0.6")
    ax.set(xlabel="Risk score = P(Label 2)", ylabel="Density", title="Strategy B risk-score distribution"); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
    p = FIG / f"strategy_b_{KERNEL}_risk_distribution.png"; fig.savefig(p, dpi=180); plt.close(fig); paths.append(p)

    summary = pd.concat([pd.read_csv(OUT / f"svm_lasso_top{TOP_K}_strategy_{s}_{KERNEL}_summary.csv") for s in ["A", "B"]], ignore_index=True)
    json.dump({"n": len(work), "n_features": len(names), "top_k": TOP_K, "kernel": KERNEL, "l1_grid": L1_GRID, "c_grid": C_GRID,
               "summary": summary.to_dict(orient="records"),
               "strategy_a_features": reports["A"]["topk"], "strategy_a_alpha": reports["A"]["alpha"],
               "strategy_b_features": reports["B"]["topk"], "strategy_b_alpha": reports["B"]["alpha"],
               "label1_risk_summary": reports["B"].get("l1sum", pd.DataFrame()).to_dict(orient="records")},
              open(OUT / f"summary_{KERNEL}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    html_text = build_report(work, names, summary, reports, paths)
    (OUT / f"svm_lasso_top{TOP_K}_report_{KERNEL}.html").write_text(html_text, encoding="utf-8")
    print(summary.to_string(index=False))
    print(reports["B"]["l1sum"].to_string(index=False))
    print(f"report={OUT / f'svm_lasso_top{TOP_K}_report_{KERNEL}.html'}")


def build_report(work, names, summary, reports, paths):
    imgs = "".join(f'<figure><img src="{data_uri(p)}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in paths)
    feats = "<br>".join(f"<code>{html.escape(f)}</code>" for f in reports["A"]["topk"][:15])
    feats_b = "<br>".join(f"<code>{html.escape(f)}</code>" for f in reports["B"]["topk"][:15])
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>SVM + elastic-net top{TOP_K} report</title>{CSS}</head><body>
<h1>策略 A/B：弹性网(LASSO) top-{TOP_K} 特征 + Linear SVM 报告</h1>
<p>有效病例 {len(work)}，初始特征 {len(names)}。设计：在全体训练人群上做<b>弹性网逻辑回归</b>（alpha/l1_ratio ∈ {L1_GRID}，自动选最优混合），取 |系数| 最大的 {TOP_K} 个特征作为<b>固定输入</b>；再用 <b>Linear SVM</b>（C ∈ {C_GRID}，向极小值强正则化）做 leave-one-cohort-out 验证，每折内用<b>训练集</b>均值/方差做 Z-score 缩放并变换测试集。</p>
<h2>1. pooled OOF 结果</h2>{table_html(summary)}
<h2>2. 各序列外层结果</h2>{table_html(reports['A']['fold_df'], 20)}<h3>策略 B</h3>{table_html(reports['B']['fold_df'], 20)}
<h2>3. 策略 B：Label 1 灰度区间（held-out）</h2>{table_html(reports['B']['l1sum'])}
<div class="ok">0.4–0.6 为探索性灰度区间。Label 1 风险分中位数/落入比例见上表，若集中在中间则支持其作为稳定↔急性过渡态的假设。</div>
<h2>4. 选中的 top-{TOP_K} 特征</h2>
<p>策略 A（最优 alpha = {reports['A']['alpha']}）：</p>{feats}
<p>策略 B（最优 alpha = {reports['B']['alpha']}）：</p>{feats_b}
<p>完整清单见 <code>top{TOP_K}_features_strategy_A/B.csv</code>。</p>
<h2>5. 图表</h2>{imgs}
<h2>6. 说明与限制</h2>
<div class="note">固定 top-{TOP_K} 在全体样本上选择，验证时测试折信息会轻度进入特征选择（轻微乐观偏倚）。若要严格无泄漏，应把特征选择放进每个训练折内（对应 R 脚本的 <code>SELECT_IN_FOLD=TRUE</code>）。AUC 使用 SVM decision score 计算；风险分使用 SVM 概率。</div>
<p>本 Python 版本与 <code>Rscripts/svm_lasso_top25_strategy_ab.R</code> 同设计、可直接对照；R 版本可在顶部调整 TOP_K / ALPHA_GRID / C_GRID / KERNEL / SELECT_IN_FOLD 等参数。完整机器可读结果见本目录 OOF、折叠指标、特征清单、summary.json。</p></body></html>"""


if __name__ == "__main__":
    main()
