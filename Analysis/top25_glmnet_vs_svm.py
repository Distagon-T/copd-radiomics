"""Three-way controlled comparison on the FIXED global top-25 features.

Same fixed top-25 features, same leave-one-cohort-out, same per-fold median
impute + strict Z-score (train mean/sd -> test), same C tuning protocol
(inner 3-fold balanced accuracy, C in {0.01,0.1,1,10}). The ONLY difference
is the classifier:

  1. Linear SVM            (kernel='linear', class_weight='balanced')
  2. glmnet / L1 logistic  (penalty='l1', solver='saga', class_weight='balanced')

A third row is the existing NESTED in-fold LASSO-SVM (from strategy_ab) shown
as a reference for how per-fold feature selection performs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import SVC

from lasso_svm_nested import find_col, is_feature
from lasso_svm_ordinal import INPUT, CLASSES, safe_auc
from svm_lasso_topk_alpha import (
    TOP_K,
    impute_fit,
    zscore_fit,
    zscore_apply,
)

SEED = 20260830
C_GRID = [0.01, 0.1, 1, 10]
OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\svm_lasso_top25")
FEAT_FILE = OUT / "top25_features_strategy_{s}.csv"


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
    return work, X_all, names, work.Label.to_numpy(int), work.cohort.to_numpy(str), pid


def fit_model(Xz, y, C, kind):
    if kind == "svm":
        return SVC(kernel="linear", C=C, class_weight="balanced", probability=True, random_state=SEED).fit(Xz, y)
    return LogisticRegression(penalty="l1", solver="saga", C=C, class_weight="balanced", max_iter=5000, random_state=SEED).fit(Xz, y)


def proba_of(m, Xz):
    return m.predict_proba(Xz)[:, 1]


def decision_of(m, Xz):
    return m.decision_function(Xz)


def tune(Xz, y, kind):
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best_C, best = C_GRID[0], -np.inf
    for C in C_GRID:
        vals = []
        for tr, va in inner.split(Xz, y):
            m = fit_model(Xz[tr], y[tr], C, kind)
            p = proba_of(m, Xz[va])
            yy = y[va]
            vals.append(float(balanced_accuracy_score(yy, (p >= 0.5).astype(int))))
        sc = float(np.mean(vals))
        if sc > best:
            best, best_C = sc, C
    return best_C


def main():
    work, X_all, names, label, groups, pid = load_work()
    comparison = []
    for s in ["A", "B"]:
        keep = np.arange(len(work)) if s == "A" else np.flatnonzero(np.isin(label, [0, 2]))
        ybin = (label[keep] != 0).astype(int) if s == "A" else (label[keep] == 2).astype(int)
        # load fixed top-25 features
        feat_df = pd.read_csv(str(FEAT_FILE).format(s=s))
        topk = [str(x) for x in feat_df["feature"].dropna()]
        idx = [names.index(f) for f in topk]

        outer = GroupKFold(n_splits=work.cohort.nunique())
        oof = {"svm_p": [], "svm_d": [], "glmnet_p": [], "glmnet_d": []}
        for fold, (tr0, te0) in enumerate(outer.split(X_all[keep], ybin, groups[keep]), 1):
            tr, te_in = keep[tr0], keep[te0]
            te_all = np.flatnonzero(groups == groups[te_in[0]])
            ytr = ybin[tr0]
            imp = impute_fit(X_all[tr][:, idx])
            Xtr = imp.transform(X_all[tr][:, idx])
            Xte = imp.transform(X_all[te_all][:, idx])
            sc = zscore_fit(Xtr)
            Xtr, Xte = zscore_apply(sc, Xtr), zscore_apply(sc, Xte)
            pos_te = np.array([np.where(te_all == r)[0][0] for r in te_in])
            for kind in ["svm", "glmnet"]:
                C = tune(Xtr, ytr, kind)
                m = fit_model(Xtr, ytr, C, kind)
                p = proba_of(m, Xte)
                d = decision_of(m, Xte)
                oof[f"{kind}_p"].append(p[pos_te])
                oof[f"{kind}_d"].append(d[pos_te])
        rows = {}
        for tag in ["svm_p", "svm_d", "glmnet_p", "glmnet_d"]:
            y_all = np.concatenate([(label[keep[te0]] != 0).astype(int) if s == "A" else (label[keep[te0]] == 2).astype(int) for _, te0 in outer.split(X_all[keep], ybin, groups[keep])])
            score = np.concatenate(oof[tag])
            rows[tag] = {"auc": safe_auc(y_all, score), "n": len(y_all)}
        comparison.append({"strategy": s, "n_features": len(topk),
                           "svm_auc_proba": rows["svm_p"]["auc"], "svm_auc_decision": rows["svm_d"]["auc"],
                           "glmnet_auc_proba": rows["glmnet_p"]["auc"], "glmnet_auc_decision": rows["glmnet_d"]["auc"]})
        print(f"Strategy {s}: fixed-top{len(topk)}")
        print(f"   LinearSVM  AUC(proba)={rows['svm_p']['auc']:.4f}  AUC(decision)={rows['svm_d']['auc']:.4f}")
        print(f"   glmnet     AUC(proba)={rows['glmnet_p']['auc']:.4f}  AUC(decision)={rows['glmnet_d']['auc']:.4f}")

    comp = pd.DataFrame(comparison)
    comp.to_csv(OUT / "fixed_top25_svm_vs_glmnet.csv", index=False, encoding="utf-8-sig")

    # reference: nested in-fold LASSO-SVM from strategy_ab
    prev = pd.read_csv(Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\strategy_ab\strategy_ab_summary.csv"))
    ref = prev[prev.strategy.str.contains("_LASSO") | prev.strategy.str.contains("_SVM")][["strategy", "auc"]]
    print("\nReference (nested in-fold LASSO-SVM from strategy_ab):")
    print(ref.to_string(index=False))
    json.dump({"fixed_top25_svm": comp.to_dict(orient="records"), "reference_nested": ref.to_dict(orient="records")},
              open(OUT / "fixed_top25_svm_vs_glmnet.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
