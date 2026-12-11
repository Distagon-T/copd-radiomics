"""TotalEnergy/Energy intensity-feature confounder sensitivity check.

The strongest single-variable features in both strategies are first-order
TotalEnergy/Energy of large structures (trachea/aorta/pulmonary_artery), which
may reflect scan protocol / contrast / body-habitus confounding rather than
airway pathology. This script checks:

  1. Per-cohort within-cohort univariate AUC of those intensity features
     (does the signal survive within each sequence, or is it only between
     cohorts?).
  2. Cohort means of those features (is one sequence systematically higher?).
  3. Model-level: rerun the fixed top-25 Linear SVM (decision AUC) with the
     intensity features excluded, and with intensity features ONLY, to see how
     much the model depends on them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from lasso_svm_nested import find_col, is_feature
from lasso_svm_ordinal import INPUT, CLASSES, safe_auc
from svm_lasso_topk_alpha import impute_fit, zscore_fit, zscore_apply, fit_svm, predict_svm, tune_svm

SEED = 20260830
TOP_K = 25
KERNEL = "linear"
OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\full_ab_report")
SVM_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\svm_lasso_top25")
INTENSITY_SUB = ("firstorder_TotalEnergy", "firstorder_Energy")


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


def loocv_auc(work, X_all, names, label, groups, s, topk):
    if len(topk) < 3:
        return np.nan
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
        sc = zscore_fit(Xtr)
        Xtr, Xte = zscore_apply(sc, Xtr), zscore_apply(sc, Xte)
        C = tune_svm(Xtr, ybin[tr0])
        m = fit_svm(Xtr, ybin[tr0], C)
        score, _ = predict_svm(m, Xte)
        yte = (label[te_in] != 0).astype(int) if s == "A" else (label[te_in] == 2).astype(int)
        ys.append(yte); ss.append(score)
    return safe_auc(np.concatenate(ys), np.concatenate(ss))


def main():
    work, X_all, names, label, groups = load_work()
    feature_rows, model_rows = [], []
    for s in ["A", "B"]:
        keep = np.arange(len(work)) if s == "A" else np.flatnonzero(np.isin(label, [0, 2]))
        ybin = (label[keep] != 0).astype(int) if s == "A" else (label[keep] == 2).astype(int)
        feat_df = pd.read_csv(SVM_DIR / f"top{TOP_K}_features_strategy_{s}.csv")
        topk = [str(x) for x in feat_df["feature"].dropna()]

        # per-cohort univariate AUC + cohort means for intensity features
        for f in topk:
            if not (INTENSITY_SUB[0] in f or INTENSITY_SUB[1] in f):
                continue
            x = X_all[keep][:, names.index(f)]
            ok = np.isfinite(x)
            overall = roc_auc_score(ybin[ok], x[ok])
            row = {"strategy": s, "feature": f, "overall_auc": float(overall)}
            for coh in sorted(work.cohort.unique()):
                cm = (groups[keep] == coh) & ok
                row[f"auc_{coh}"] = roc_auc_score(ybin[cm], x[cm]) if np.unique(ybin[cm]).size == 2 else np.nan
                row[f"mean_{coh}"] = float(np.nanmean(x[cm])) if cm.sum() else np.nan
            feature_rows.append(row)

        # model-level dependence on intensity features
        int_feats = [f for f in topk if INTENSITY_SUB[0] in f or INTENSITY_SUB[1] in f]
        no_int = [f for f in topk if f not in int_feats]
        model_rows.append({
            "strategy": s, "n_topk": len(topk), "n_intensity": len(int_feats), "n_no_intensity": len(no_int),
            "full_auc": loocv_auc(work, X_all, names, label, groups, s, topk),
            "no_intensity_auc": loocv_auc(work, X_all, names, label, groups, s, no_int),
            "intensity_only_auc": loocv_auc(work, X_all, names, label, groups, s, int_feats),
        })

    feat_df = pd.DataFrame(feature_rows)
    mod_df = pd.DataFrame(model_rows)
    feat_df.to_csv(OUT / "totalenergy_confounder_per_cohort.csv", index=False, encoding="utf-8-sig")
    mod_df.to_csv(OUT / "intensity_exclusion_model_check.csv", index=False, encoding="utf-8-sig")
    json.dump({"feature_rows": feature_rows, "model_rows": model_rows},
              open(OUT / "totalenergy_confounder.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("=== Model-level intensity dependence (Linear SVM, decision AUC) ===")
    print(mod_df.to_string(index=False))
    print("\n=== Top intensity features: overall vs per-cohort AUC ===")
    cols = ["strategy", "feature", "overall_auc"] + [f"auc_{c}" for c in sorted(work.cohort.unique())]
    print(feat_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
