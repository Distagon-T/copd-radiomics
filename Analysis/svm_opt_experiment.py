"""SVM hyperparameter / preprocessing optimization experiment (fixed top-25).

Tests variants against the baseline (linear + z-score + balanced + C{0.01..10})
using leave-one-cohort-out decision-score AUC:

  1. baseline
  2. wider C grid            {0.003..30}
  3. no class weight
  4. tuned positive-class weight multiplier {0.5,1,2,3}
  5. robust scaling (median/IQR) instead of z-score
  6. rbf kernel with gamma grid {0.001..10}
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

from lasso_svm_nested import find_col, is_feature
from lasso_svm_ordinal import INPUT, CLASSES, safe_auc
from svm_lasso_topk_alpha import impute_fit, TOP_K

SEED = 20260830
OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\full_ab_report")
SVM_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\svm_lasso_top25")
C_STD = [0.01, 0.1, 1, 10]
C_WIDE = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]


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


def scale_fit(X, mode):
    if mode == "z":
        mu = np.nanmean(X, axis=0); sd = np.nanstd(X, axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        return ("z", mu, sd)
    med = np.nanmedian(X, axis=0)
    q = np.nanpercentile(X, [25, 75], axis=0)
    iqr = q[1] - q[0]
    iqr[~np.isfinite(iqr) | (iqr == 0)] = 1.0
    return ("robust", med, iqr)


def scale_apply(sc, X):
    kind, a, b = sc
    return (X - a) / b


def cw_map(y, cw):
    n0, n1, n = sum(y == 0), sum(y == 1), len(y)
    if cw is None:
        return None
    if cw == "balanced":
        return {0: n / (2 * n0), 1: n / (2 * n1)}
    b = {0: n / (2 * n0), 1: n / (2 * n1)}
    return {0: b[0], 1: b[1] * cw}


def fit_svc(Xz, y, C, kernel, gamma, cw):
    return SVC(kernel=kernel, C=C, gamma=gamma, class_weight=cw_map(y, cw),
               probability=False, random_state=SEED).fit(Xz, y)


def inner_tune(Xz, y, grid, kernel, gamma, cw, scaler):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best = None; best_score = -np.inf
    for C in grid:
        vals = []
        for tr, va in cv.split(Xz, y):
            m = fit_svc(Xz[tr], y[tr], C, kernel, gamma, cw)
            vals.append(float(balanced_accuracy_score(y[va], m.predict(Xz[va]))))
        sc = float(np.mean(vals))
        if sc > best_score:
            best_score, best = sc, C
    return best


def run_config(work, X_all, names, label, groups, s, topk, kernel, gamma, scaler, cw, c_grid):
    keep = np.arange(len(work)) if s == "A" else np.flatnonzero(np.isin(label, [0, 2]))
    ybin = (label[keep] != 0).astype(int) if s == "A" else (label[keep] == 2).astype(int)
    idx = [names.index(f) for f in topk]
    outer = GroupKFold(n_splits=work.cohort.nunique())
    ys, ss = [], []
    for tr0, te0 in outer.split(X_all[keep], ybin, groups[keep]):
        tr, te_in = keep[tr0], keep[te0]
        imp = impute_fit(X_all[tr][:, idx])
        Xtr = imp.transform(X_all[tr][:, idx])
        Xte = imp.transform(X_all[te_in][:, idx])
        sc = scale_fit(Xtr, scaler)
        Xtr, Xte = scale_apply(sc, Xtr), scale_apply(sc, Xte)
        C = inner_tune(Xtr, ybin[tr0], c_grid, kernel, gamma, cw, scaler)
        m = fit_svc(Xtr, ybin[tr0], C, kernel, gamma, cw)
        score = m.decision_function(Xte)
        yte = (label[te_in] != 0).astype(int) if s == "A" else (label[te_in] == 2).astype(int)
        ys.append(yte); ss.append(score)
    return safe_auc(np.concatenate(ys), np.concatenate(ss))


def main():
    work, X_all, names, label, groups = load_work()
    topk = {}
    for s in ["A", "B"]:
        topk[s] = [str(x) for x in pd.read_csv(SVM_DIR / f"top{TOP_K}_features_strategy_{s}.csv")["feature"].dropna()]

    configs = [
        ("baseline_linear_z_bal_Cstd", dict(kernel="linear", gamma="scale", scaler="z", cw="balanced", c_grid=C_STD)),
        ("wideC_linear_z_bal", dict(kernel="linear", gamma="scale", scaler="z", cw="balanced", c_grid=C_WIDE)),
        ("noWeight_linear_z", dict(kernel="linear", gamma="scale", scaler="z", cw=None, c_grid=C_STD)),
        ("tunedPosWeight_linear_z", dict(kernel="linear", gamma="scale", scaler="z", cw=2.0, c_grid=C_STD)),
        ("robust_linear_bal", dict(kernel="linear", gamma="scale", scaler="robust", cw="balanced", c_grid=C_STD)),
        ("rbf_gammagrid_z_bal", dict(kernel="rbf", gamma=0.1, scaler="z", cw="balanced", c_grid=C_STD)),
    ]
    rows = []
    for s in ["A", "B"]:
        for name, cfg in configs:
            auc = run_config(work, X_all, names, label, groups, s, topk[s], **cfg)
            rows.append({"strategy": s, "config": name, "auc": auc})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "svm_opt_experiment.csv", index=False, encoding="utf-8-sig")
    json.dump(rows, open(OUT / "svm_opt_experiment.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    piv = df.pivot(index="config", columns="strategy", values="auc")
    print(piv.to_string())
    print(f"\nsaved: {OUT / 'svm_opt_experiment.csv'}")


if __name__ == "__main__":
    main()
