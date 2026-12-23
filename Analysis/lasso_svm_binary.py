"""Binary LASSO -> SVM strategies for the Pure-COPD acute-exacerbation risk cohorts.

2026-12 Methodological Fixes:
  1. Pure-COPD Default Population (`2026-01`, `2026-02`, `2026-05`):
     Excludes the `2026-04` (`Apr-26`) pure-asthma cohort by default so cross-disease
     prevalence/organ-volume shifts (`81.9%` Label 0 in asthma vs `13%–23%` in COPD) no
     longer create ecological pooling inflation. (`--include-asthma` is available only
     for diagnostic comparison, and still evaluates per-cohort.)
  2. Excludes `firstorder_Energy` / `firstorder_TotalEnergy` volume-protocol confounders
     by default (`--keep-energy` optional for legacy audit).
  3. Per-Cohort Evaluation & Fold-Internal Probability Calibration:
     Replaces raw uncalibrated cross-cohort pooled `decision_function` AUC as the primary
     metric with:
       - Per-cohort LOCO AUCs, `macro_cohort_auc` (unweighted mean across cohorts), and
         `weighted_cohort_auc` (sample-size-weighted mean across cohorts);
       - Fold-calibrated probabilities (prior-odds prevalence calibration for L1 logistic
         and inner 3-fold `CalibratedClassifierCV` sigmoid calibration for SVM, both fit
         strictly on the training fold) + Brier score;
       - Within-COPD Stratified 5-Fold Nested CV (stratified by `cohort + target`).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import warnings
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from lasso_svm_nested import (
    COHORT_MAP,
    CORR_CUT,
    MAX_CANDIDATES,
    MAX_SCREEN_POOL,
    PARAM_GRID,
    PURE_COPD_COHORTS,
    SEED,
    bh_fdr,
    find_col,
    is_feature,
    normalize_cohort_values,
)
from lasso_svm_ordinal import safe_auc

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

INPUT = Path(r"E:\DICOM\results\patients_feature_label.csv")
BASE_OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae")
OUT_A = BASE_OUT / "strategy_A_pure_copd"
OUT_B = BASE_OUT / "strategy_B_pure_copd"

GRAY_LOW, GRAY_HIGH = 0.4, 0.6


def fmt(x, digits: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:.{digits}f}"


def calibrate_balanced_proba(proba_bal: np.ndarray, train_pos_rate: float) -> np.ndarray:
    """Convert balanced-prior P(Y=1) to training-prevalence-calibrated P(Y=1) via Bayes prior-odds."""
    p = np.clip(np.asarray(proba_bal, dtype=float), 1e-6, 1.0 - 1e-6)
    pi = float(np.clip(train_pos_rate, 1e-4, 1.0 - 1e-4))
    logit = np.log(p / (1.0 - p)) + np.log(pi / (1.0 - pi))
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))


# --------------------------------------------------------------------------- #
# Data loading (Pure COPD default)
# --------------------------------------------------------------------------- #
def load_frame(
    pure_copd: bool = True,
    exclude_energy: bool = True,
    input_path: Path = INPUT,
) -> tuple[pd.DataFrame, list[str], str, str]:
    df = pd.read_csv(input_path, low_memory=False)
    pid = find_col(df, ["PatientID", "patient_id", "Patient_ID"])
    label_col = find_col(df, ["Label", "label"])
    cohort_col = find_col(df, ["cohort", "Cohort", "sequence", "序列"], False)
    if cohort_col is None:
        cohort_col = "_cohort"
        df[cohort_col] = "pooled"
    feature_names = [c for c in df.columns if is_feature(c, exclude_energy=exclude_energy)]
    valid = pd.to_numeric(df[label_col], errors="coerce").isin([0, 1, 2])
    work = df.loc[valid, [pid, cohort_col, label_col] + feature_names].copy()
    work["PatientID"] = work[pid].astype(str)
    work["Label"] = pd.to_numeric(work[label_col], errors="coerce").astype(int)
    work["cohort"] = normalize_cohort_values(work[cohort_col])
    if pure_copd:
        work = work[work["cohort"].isin(PURE_COPD_COHORTS)].copy()
    work = work.drop_duplicates("PatientID").reset_index(drop=True)
    return work, feature_names, "PatientID", label_col


def cohort_label_counts(work: pd.DataFrame) -> pd.DataFrame:
    return work.groupby(["cohort", "Label"]).size().unstack(fill_value=0).reset_index()


# --------------------------------------------------------------------------- #
# Binary screening / feature selection
# --------------------------------------------------------------------------- #
def screen_features_binary(X, y, names, max_candidates=MAX_CANDIDATES):
    """Mann-Whitney U + BH-FDR + |AUC-0.5| ranking + Spearman de-redundancy."""
    n = len(y)
    rows = []
    for j, name in enumerate(names):
        x = X[:, j]
        finite = np.isfinite(x)
        nf = int(finite.sum())
        if nf < max(20, int(0.5 * n)) or np.unique(x[finite]).size < 2:
            continue
        pos = finite & (y == 1)
        neg = finite & (y == 0)
        if pos.sum() < 3 or neg.sum() < 3 or np.unique(x[pos]).size < 2 or np.unique(x[neg]).size < 2:
            continue
        try:
            p = float(stats.mannwhitneyu(x[pos], x[neg], alternative="two-sided").pvalue)
        except Exception:
            p = np.nan
        try:
            raw = roc_auc_score(y[finite], x[finite])
            auc = max(float(raw), 1.0 - float(raw))
        except ValueError:
            auc = np.nan
        rows.append({"feature": name, "mannwhitney_p": p, "auc": auc, "observed_fraction": float(nf / n)})
    stats_df = pd.DataFrame(rows)
    if stats_df.empty:
        raise RuntimeError("No usable feature passed the binary nested screening step")
    stats_df["fdr"] = bh_fdr(stats_df["mannwhitney_p"].to_numpy())
    ranked = stats_df[stats_df["fdr"].fillna(1) < 0.05].sort_values(["auc", "fdr"], ascending=[False, True])
    if ranked.empty:
        ranked = stats_df.sort_values("auc", ascending=False)
    pool = ranked.head(MAX_SCREEN_POOL)["feature"].tolist()
    mat = pd.DataFrame(X[:, [names.index(f) for f in pool]], columns=pool).copy()
    mat = mat.fillna(mat.median()).fillna(0)
    corr = mat.corr(method="spearman").abs().fillna(0)
    selected = []
    for f in pool:
        if not selected or max(float(corr.loc[f, s]) for s in selected) < CORR_CUT:
            selected.append(f)
        if len(selected) >= max_candidates:
            break
    if len(selected) < min(5, max_candidates):
        selected = pool[: min(max_candidates, len(pool))]
    stats_df["selected_nested"] = stats_df["feature"].isin(selected)
    stats_df["selection_order"] = stats_df["feature"].map({f: i + 1 for i, f in enumerate(selected)})
    return selected, stats_df.sort_values(["selected_nested", "selection_order", "auc"], ascending=[False, True, False])


def fit_lasso_binary(X, y, names):
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "lasso",
                LogisticRegressionCV(
                    Cs=12,
                    cv=inner,
                    penalty="l1",
                    solver="liblinear",
                    class_weight="balanced",
                    scoring="neg_log_loss",
                    max_iter=2500,
                    random_state=SEED,
                    refit=True,
                ),
            ),
        ]
    )
    model.fit(X, y)
    coef = model.named_steps["lasso"].coef_[:, : len(names)]
    keep = np.flatnonzero(np.max(np.abs(coef), axis=0) > 1e-7)
    if len(keep) == 0:
        keep = np.argsort(np.max(np.abs(coef), axis=0))[::-1][: min(3, len(names))]
    return model, [names[i] for i in keep], coef


def make_svm_binary(C, gamma, probability=False):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=C, gamma=gamma, probability=probability, class_weight="balanced", random_state=SEED)),
        ]
    )


def fit_calibrated_svm_binary(X_tr, y_tr, C, gamma):
    """Fit raw balanced SVM (for decision_function) + fold-internal 3-fold sigmoid calibrator."""
    svm_raw = make_svm_binary(C, gamma, probability=False)
    svm_raw.fit(X_tr, y_tr)
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    cv_k = min(3, n_pos, n_neg)
    if cv_k >= 2:
        cal = CalibratedClassifierCV(
            estimator=make_svm_binary(C, gamma, probability=False),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=cv_k, shuffle=True, random_state=SEED),
        )
        cal.fit(X_tr, y_tr)
    else:
        cal = None
    return svm_raw, cal


def predict_calibrated_svm_proba(cal, svm_raw, X_eval, train_pos_rate: float) -> np.ndarray:
    if cal is not None:
        idx1 = list(cal.classes_).index(1)
        return cal.predict_proba(X_eval)[:, idx1]
    sc = svm_raw.decision_function(X_eval)
    p_bal = 1.0 / (1.0 + np.exp(-np.clip(sc, -30.0, 30.0)))
    return calibrate_balanced_proba(p_bal, train_pos_rate)


def fit_inner_binary(Xtr, ytr, Xval, yval, feature_names):
    selected, screen_df = screen_features_binary(Xtr, ytr, feature_names)
    idx = [feature_names.index(f) for f in selected]
    lasso, lasso_selected, _ = fit_lasso_binary(Xtr[:, idx], ytr, selected)
    if not lasso_selected:
        lasso_selected = selected[:3]
    sv_idx = [selected.index(f) for f in lasso_selected]
    scores = {}
    for param in PARAM_GRID:
        svm = make_svm_binary(param["C"], param["gamma"], probability=False)
        svm.fit(Xtr[:, idx][:, sv_idx], ytr)
        pred = svm.predict(Xval[:, idx][:, sv_idx])
        scores.setdefault((param["C"], str(param["gamma"])), []).append(float(balanced_accuracy_score(yval, pred)))
    return lasso, selected, lasso_selected, screen_df, scores


def tune_binary(X, y, feature_names):
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    keys = [(p["C"], str(p["gamma"])) for p in PARAM_GRID]
    scores = {k: [] for k in keys}
    for train, val in inner.split(X, y):
        _, _, _, _, fold_scores = fit_inner_binary(X[train], y[train], X[val], y[val], feature_names)
        for k, vals in fold_scores.items():
            scores[k].extend(vals)
    mean_scores = {k: float(np.mean(v)) if v else -np.inf for k, v in scores.items()}
    best_key = max(mean_scores, key=mean_scores.get)
    best = {"C": float(best_key[0]), "gamma": best_key[1] if best_key[1] == "scale" else float(best_key[1])}
    return best, mean_scores


def positive_proba(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


# --------------------------------------------------------------------------- #
# Binary & Cohort-Aware Calibrated Metrics
# --------------------------------------------------------------------------- #
def binary_metrics(y, pred, score, proba=None):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    out = {
        "n": int(len(y)),
        "n_neg": int((y == 0).sum()),
        "n_pos": int((y == 1).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity_recall": float(sens) if np.isfinite(sens) else np.nan,
        "specificity": float(spec) if np.isfinite(spec) else np.nan,
        "ppv": float(ppv) if np.isfinite(ppv) else np.nan,
        "npv": float(npv) if np.isfinite(npv) else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": safe_auc(y, score),
    }
    if proba is not None:
        p_clean = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
        try:
            out["average_precision"] = float(average_precision_score(y, p_clean))
        except ValueError:
            out["average_precision"] = np.nan
        try:
            out["brier_score"] = float(brier_score_loss(y, p_clean))
        except ValueError:
            out["brier_score"] = np.nan
    return out


def cohort_aware_oof_metrics(
    y: np.ndarray,
    cohorts: np.ndarray,
    pred: np.ndarray,
    raw_score: np.ndarray,
    cal_proba: np.ndarray,
    model_name: str,
) -> tuple[dict, pd.DataFrame]:
    """Compute per-cohort metrics + macro/weighted cohort AUC (free of cross-cohort ecological pooling bias)."""
    y = np.asarray(y, dtype=int)
    cohorts = np.asarray(cohorts, dtype=str)
    pred = np.asarray(pred, dtype=int)
    raw_score = np.asarray(raw_score, dtype=float)
    cal_proba = np.clip(np.asarray(cal_proba, dtype=float), 0.0, 1.0)

    per_rows = []
    for c in sorted(np.unique(cohorts)):
        m = cohorts == c
        yc = y[m]
        met_c = binary_metrics(yc, pred[m], raw_score[m], cal_proba[m])
        per_rows.append(
            {
                "model": model_name,
                "cohort": c,
                "prevalence": float(yc.mean()) if len(yc) else np.nan,
                "mean_cal_proba": float(np.mean(cal_proba[m])) if len(yc) else np.nan,
                **met_c,
            }
        )
    per_df = pd.DataFrame(per_rows)
    valid_auc = per_df[np.isfinite(per_df["auc"])]
    macro_cohort_auc = float(valid_auc["auc"].mean()) if not valid_auc.empty else np.nan
    weighted_cohort_auc = (
        float(np.average(valid_auc["auc"], weights=valid_auc["n"])) if not valid_auc.empty else np.nan
    )
    macro_bal_acc = float(per_df["balanced_accuracy"].mean()) if not per_df.empty else np.nan
    cal_metrics = binary_metrics(y, (cal_proba >= 0.5).astype(int), cal_proba, cal_proba)
    legacy_raw = binary_metrics(y, pred, raw_score, cal_proba)

    summary = {
        "model": model_name,
        "n": int(len(y)),
        "n_cohorts": int(len(per_df)),
        "macro_cohort_auc": macro_cohort_auc,
        "weighted_cohort_auc": weighted_cohort_auc,
        "calibrated_oof_auc": cal_metrics["auc"],
        "brier_calibrated": cal_metrics.get("brier_score", np.nan),
        "average_precision_calibrated": cal_metrics.get("average_precision", np.nan),
        "macro_cohort_balanced_accuracy": macro_bal_acc,
        "balanced_accuracy": legacy_raw["balanced_accuracy"],
        "sensitivity_recall": legacy_raw["sensitivity_recall"],
        "specificity": legacy_raw["specificity"],
        "f1": legacy_raw["f1"],
        "legacy_uncalibrated_pooled_auc": legacy_raw["auc"],
    }
    for _, r in per_df.iterrows():
        summary[f"auc_{r['cohort']}"] = r["auc"]
    return summary, per_df


def bootstrap_macro_cohort_ci(
    y: np.ndarray,
    cohorts: np.ndarray,
    score: np.ndarray,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Stratified-by-cohort bootstrap 95% CI for macro_cohort_auc and weighted_cohort_auc."""
    rng = np.random.default_rng(SEED)
    y = np.asarray(y, dtype=int)
    cohorts = np.asarray(cohorts, dtype=str)
    score = np.asarray(score, dtype=float)
    uniq = sorted(np.unique(cohorts))

    def _calc(idx_map):
        aucs, weights = [], []
        for c in uniq:
            ix = idx_map[c]
            v = safe_auc(y[ix], score[ix])
            if np.isfinite(v):
                aucs.append(v)
                weights.append(len(ix))
        if not aucs:
            return np.nan, np.nan
        return float(np.mean(aucs)), float(np.average(aucs, weights=weights))

    base_map = {c: np.flatnonzero(cohorts == c) for c in uniq}
    pt_macro, pt_weighted = _calc(base_map)
    b_macro, b_weighted = [], []
    for _ in range(n_boot):
        boot_map = {c: rng.choice(ix, size=len(ix), replace=True) for c, ix in base_map.items()}
        m_val, w_val = _calc(boot_map)
        if np.isfinite(m_val):
            b_macro.append(m_val)
            b_weighted.append(w_val)
    return pd.DataFrame(
        [
            {
                "metric": "macro_cohort_auc",
                "estimate": pt_macro,
                "ci95_low": float(np.quantile(b_macro, 0.025)) if b_macro else np.nan,
                "ci95_high": float(np.quantile(b_macro, 0.975)) if b_macro else np.nan,
                "n_boot": len(b_macro),
            },
            {
                "metric": "weighted_cohort_auc",
                "estimate": pt_weighted,
                "ci95_low": float(np.quantile(b_weighted, 0.025)) if b_weighted else np.nan,
                "ci95_high": float(np.quantile(b_weighted, 0.975)) if b_weighted else np.nan,
                "n_boot": len(b_weighted),
            },
        ]
    )


def bootstrap_binary_ci(y, score, n_boot=1000):
    rng = np.random.default_rng(SEED)
    point = safe_auc(y, score)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        v = safe_auc(y[idx], score[idx])
        if np.isfinite(v):
            vals.append(v)
    return pd.DataFrame(
        [
            {
                "metric": "auc",
                "estimate": point,
                "ci95_low": np.quantile(vals, 0.025) if vals else np.nan,
                "ci95_high": np.quantile(vals, 0.975) if vals else np.nan,
                "n_boot": len(vals),
            }
        ]
    )


# --------------------------------------------------------------------------- #
# Core nested leave-one-cohort-out & within-COPD 5-fold CV loops
# --------------------------------------------------------------------------- #
def nested_loco_binary(work, feature_names, X, groups, train_idx, y_train, out_dir, predict_extra=False):
    """Run nested LASSO->SVM binary pipeline with leave-one-cohort-out and fold-calibrated probabilities."""
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_groups = groups[train_idx]
    n_splits = len(np.unique(train_groups))
    if n_splits < 2:
        raise ValueError(f"LOCO requires >=2 cohorts, got {np.unique(train_groups)}")
    outer = GroupKFold(n_splits=n_splits)
    oof_rows, fold_rows, selection_rows = [], [], []
    train_set = set(int(i) for i in train_idx)

    for fold, (tr, te) in enumerate(outer.split(X[train_idx], y_train, train_groups), 1):
        train_row_idx = train_idx[tr]
        test_row_idx = train_idx[te]
        y_tr = y_train[tr]
        pi_tr = float(np.mean(y_tr == 1))

        best, inner_scores = tune_binary(X[train_row_idx], y_tr, feature_names)
        selected, screen_df = screen_features_binary(X[train_row_idx], y_tr, feature_names)
        screen_df["outer_fold"] = fold
        screen_df.to_csv(out_dir / f"nested_outer{fold}_screening.csv", index=False, encoding="utf-8-sig")

        idx = [feature_names.index(f) for f in selected]
        lasso, lasso_selected, _ = fit_lasso_binary(X[train_row_idx][:, idx], y_tr, selected)
        selection_rows.extend({"fold": fold, "feature": f} for f in lasso_selected)
        sv_idx = [selected.index(f) for f in lasso_selected]

        svm_raw, svm_cal = fit_calibrated_svm_binary(
            X[train_row_idx][:, idx][:, sv_idx], y_tr, best["C"], best["gamma"]
        )

        test_cohorts = set(groups[test_row_idx])
        predict_idx = test_row_idx
        if predict_extra:
            extra = np.array([i for i in range(len(work)) if i not in train_set and groups[i] in test_cohorts], dtype=int)
            if len(extra):
                predict_idx = np.concatenate([test_row_idx, extra])

        lasso_pred = lasso.predict(X[predict_idx][:, idx]).astype(int)
        svm_pred = svm_raw.predict(X[predict_idx][:, idx][:, sv_idx]).astype(int)
        lasso_score = lasso.decision_function(X[predict_idx][:, idx])
        svm_score = svm_raw.decision_function(X[predict_idx][:, idx][:, sv_idx])
        lasso_bal_proba = positive_proba(lasso, X[predict_idx][:, idx])
        lasso_cal_proba = calibrate_balanced_proba(lasso_bal_proba, pi_tr)
        svm_cal_proba = predict_calibrated_svm_proba(svm_cal, svm_raw, X[predict_idx][:, idx][:, sv_idx], pi_tr)

        pos_of = {int(r): i for i, r in enumerate(predict_idx)}
        te_pos = np.array([pos_of[int(r)] for r in test_row_idx])
        lm = binary_metrics(y_train[te], lasso_pred[te_pos], lasso_score[te_pos], lasso_cal_proba[te_pos])
        sm = binary_metrics(y_train[te], svm_pred[te_pos], svm_score[te_pos], svm_cal_proba[te_pos])
        for model, met in [("LASSO", lm), ("SVM", sm)]:
            fold_rows.append(
                {
                    "fold": fold,
                    "test_cohort": ";".join(sorted(test_cohorts)),
                    "model": model,
                    "train_prevalence": pi_tr,
                    "best_params": json.dumps(best),
                    "n_screened": len(selected),
                    "n_lasso_selected": len(lasso_selected),
                    "inner_best_balanced_accuracy": max(inner_scores.values()),
                    **met,
                }
            )
        for i, row_i in enumerate(predict_idx):
            oof_rows.append(
                {
                    "row_index": int(row_i),
                    "PatientID": str(work.iloc[row_i]["PatientID"]),
                    "cohort": groups[row_i],
                    "Label": int(work.iloc[row_i]["Label"]),
                    "in_train": bool(int(row_i) in train_set),
                    "lasso_pred": int(lasso_pred[i]),
                    "svm_pred": int(svm_pred[i]),
                    "lasso_score": float(lasso_score[i]),
                    "svm_score": float(svm_score[i]),
                    "lasso_proba": float(lasso_cal_proba[i]),
                    "lasso_balanced_proba": float(lasso_bal_proba[i]),
                    "svm_proba": float(svm_cal_proba[i]),
                }
            )

    oof = pd.DataFrame(oof_rows).sort_values("row_index").reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows)
    selection_obs = pd.DataFrame(selection_rows)
    sf = pd.DataFrame({"feature": feature_names})
    if selection_obs.empty:
        sf["frequency"] = 0
    else:
        counts = selection_obs.groupby("feature").size()
        sf = sf.join(counts.rename("frequency"), on="feature").fillna(0)
    sf["frequency"] = sf["frequency"].astype(int)
    sf["selection_rate"] = sf["frequency"] / n_splits
    sf.sort_values(["frequency", "feature"], ascending=[False, True], inplace=True)
    return oof, fold_df, sf


def nested_within_copd_5fold_binary(work, feature_names, X, groups, train_idx, y_train, n_splits: int = 5):
    """Stratified 5-fold nested CV inside Pure-COPD (stratified jointly by cohort + target)."""
    strata = np.array([f"{groups[r]}_{y}" for r, y in zip(train_idx, y_train)])
    min_stratum = pd.Series(strata).value_counts().min()
    strat_target = strata if min_stratum >= n_splits else y_train
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_rows = []
    for fold, (tr, te) in enumerate(outer.split(X[train_idx], strat_target), 1):
        tr_rows = train_idx[tr]
        te_rows = train_idx[te]
        y_tr = y_train[tr]
        pi_tr = float(np.mean(y_tr == 1))
        best, _ = tune_binary(X[tr_rows], y_tr, feature_names)
        selected, _ = screen_features_binary(X[tr_rows], y_tr, feature_names)
        idx = [feature_names.index(f) for f in selected]
        lasso, lasso_selected, _ = fit_lasso_binary(X[tr_rows][:, idx], y_tr, selected)
        sv_idx = [selected.index(f) for f in lasso_selected]
        svm_raw, svm_cal = fit_calibrated_svm_binary(X[tr_rows][:, idx][:, sv_idx], y_tr, best["C"], best["gamma"])

        l_pred = lasso.predict(X[te_rows][:, idx]).astype(int)
        s_pred = svm_raw.predict(X[te_rows][:, idx][:, sv_idx]).astype(int)
        l_sc = lasso.decision_function(X[te_rows][:, idx])
        s_sc = svm_raw.decision_function(X[te_rows][:, idx][:, sv_idx])
        l_cal = calibrate_balanced_proba(positive_proba(lasso, X[te_rows][:, idx]), pi_tr)
        s_cal = predict_calibrated_svm_proba(svm_cal, svm_raw, X[te_rows][:, idx][:, sv_idx], pi_tr)
        for i, ri in enumerate(te_rows):
            oof_rows.append(
                {
                    "row_index": int(ri),
                    "cohort": groups[ri],
                    "y_true": int(y_train[te[i]]),
                    "lasso_pred": int(l_pred[i]),
                    "svm_pred": int(s_pred[i]),
                    "lasso_score": float(l_sc[i]),
                    "svm_score": float(s_sc[i]),
                    "lasso_proba": float(l_cal[i]),
                    "svm_proba": float(s_cal[i]),
                }
            )
    cv_oof = pd.DataFrame(oof_rows).sort_values("row_index").reset_index(drop=True)
    summaries = []
    for m_key, m_name in [("lasso", "LASSO_5fold_within_COPD"), ("svm", "SVM_5fold_within_COPD")]:
        s_dict, _ = cohort_aware_oof_metrics(
            cv_oof["y_true"].to_numpy(int),
            cv_oof["cohort"].to_numpy(str),
            cv_oof[f"{m_key}_pred"].to_numpy(int),
            cv_oof[f"{m_key}_score"].to_numpy(float),
            cv_oof[f"{m_key}_proba"].to_numpy(float),
            m_name,
        )
        summaries.append(s_dict)
    return cv_oof, pd.DataFrame(summaries)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def data_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def fig_roc(y, oof, title, fname):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cohorts = oof["cohort"].to_numpy(str)
    for model, color in [("lasso", "#1f77b4"), ("svm", "#d62728")]:
        prob = oof[f"{model}_proba"].to_numpy(float)
        fpr, tpr, _ = roc_curve(y, prob)
        s_dict, _ = cohort_aware_oof_metrics(
            y, cohorts, oof[f"{model}_pred"].to_numpy(int), oof[f"{model}_score"].to_numpy(float), prob, model.upper()
        )
        ax.plot(
            fpr,
            tpr,
            lw=2,
            color=color,
            label=f"{model.upper()} Macro-Cohort AUC={s_dict['macro_cohort_auc']:.3f} (Cal-OOF={s_dict['calibrated_oof_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title=title)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    return fig


def fig_pr(y, oof, title, fname):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for model, color in [("lasso", "#1f77b4"), ("svm", "#d62728")]:
        proba = oof[f"{model}_proba"].to_numpy(float)
        prec, rec, _ = precision_recall_curve(y, proba)
        ax.plot(rec, prec, lw=2, color=color, label=f"{model.upper()} AP={average_precision_score(y, proba):.3f}")
    baseline = y.mean()
    ax.axhline(baseline, ls="--", lw=0.8, color="gray", label=f"prevalence={baseline:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title=title)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def fig_confusion(y, pred, title, fname):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cmn[i, j]:.1%})",
                ha="center",
                va="center",
                color="white" if cmn[i, j] > 0.5 else "black",
            )
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True", title=title)
    fig.colorbar(im, ax=ax, label="Row proportion")
    fig.tight_layout()
    return fig


def fig_frequency(sf, fname, title="LASSO feature-selection stability"):
    top = sf.sort_values("frequency", ascending=False).head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.barh(top["feature"], top["frequency"], color="#2ca02c")
    ax.set_xlim(0, max(1, int(sf["frequency"].max())))
    ax.set_xlabel("Outer folds selected by LASSO")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return fig


def fig_risk_distribution(oof, fname, proba_col="lasso_proba", title="Drop & Predict calibrated risk-score distribution"):
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    bins = np.linspace(0, 1, 31)
    for label, color, name in [
        (0, "#1f77b4", "Label 0 (stable COPD)"),
        (1, "#ff7f0e", "Label 1 (held-out structural)"),
        (2, "#d62728", "Label 2 (acute decompensation)"),
    ]:
        sub = oof[oof["Label"] == label][proba_col].dropna().to_numpy(float)
        if len(sub):
            ax.hist(sub, bins=bins, alpha=0.45, color=color, label=f"{name} (n={len(sub)})", density=True)
    ax.axvspan(GRAY_LOW, GRAY_HIGH, color="gold", alpha=0.25, label=f"gray zone [{GRAY_LOW:.1f}, {GRAY_HIGH:.1f}]")
    ax.set(xlabel="Calibrated risk probability P(Label 2)", ylabel="Density", title=title)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def fig_risk_box(oof, fname, proba_col="lasso_proba", title="Calibrated risk score by true label"):
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    data = [oof[oof["Label"] == c][proba_col].dropna().to_numpy(float) for c in [0, 1, 2]]
    ax.boxplot(data, tick_labels=["Label 0", "Label 1", "Label 2"], showmeans=True)
    ax.axhspan(GRAY_LOW, GRAY_HIGH, color="gold", alpha=0.2)
    ax.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax.set(ylabel="Calibrated risk score P(Label 2)", title=title)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


def save_figs(figs, fig_dir):
    paths = []
    for fig, fname in figs:
        p = fig_dir / fname
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths


def table_html(df, n=30):
    if df is None or df.empty:
        return "<p>No rows.</p>"
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


CSS = """<style>body{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;color:#222;line-height:1.5}h1,h2,h3{color:#17365d}table.data{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 20px}table.data th,table.data td{border:1px solid #d9e2f3;padding:5px 7px;text-align:left}table.data th{background:#eaf2f8}figure{display:inline-block;vertical-align:top;margin:8px;width:46%;text-align:center}figure img{max-width:100%;height:auto;border:1px solid #ddd}figcaption{font-size:12px;color:#555}.note{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}.ok{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px}code{background:#f3f3f3;padding:2px 4px}</style>"""


def imgs_html(paths):
    return "".join(f'<figure><img src="{data_uri(p)}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in paths)


# --------------------------------------------------------------------------- #
# Strategy A
# --------------------------------------------------------------------------- #
def run_strategy_A(pure_copd: bool = True, exclude_energy: bool = True, out_dir: Path | None = None):
    out_a = out_dir or (OUT_A if pure_copd else BASE_OUT / "strategy_A_all_cohorts_calibrated")
    out_a.mkdir(parents=True, exist_ok=True)
    work, feature_names, pid, _ = load_frame(pure_copd=pure_copd, exclude_energy=exclude_energy)
    X = work[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    groups = work["cohort"].to_numpy(str)
    y_bin = (work["Label"].to_numpy(int) >= 1).astype(int)
    train_idx = np.arange(len(work))

    counts = (
        work.assign(risk=pd.Series(y_bin).map({0: "Label 0 (stable)", 1: "Label 1+2 (risk)"}))
        .groupby(["cohort", "risk"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    counts.to_csv(out_a / "cohort_binary_counts.csv", index=False, encoding="utf-8-sig")

    oof, fold_df, sf = nested_loco_binary(work, feature_names, X, groups, train_idx, y_bin, out_a)
    oof.to_csv(out_a / "nested_oof_predictions_loco.csv", index=False, encoding="utf-8-sig")
    fold_df.to_csv(out_a / "nested_loco_fold_metrics.csv", index=False, encoding="utf-8-sig")
    sf.to_csv(out_a / "nested_lasso_selection_frequency.csv", index=False, encoding="utf-8-sig")

    y_bin_all = (oof["Label"].to_numpy(int) >= 1).astype(int)
    coh_all = oof["cohort"].to_numpy(str)
    lasso_sum, lasso_per = cohort_aware_oof_metrics(
        y_bin_all, coh_all, oof["lasso_pred"].to_numpy(int), oof["lasso_score"].to_numpy(float), oof["lasso_proba"].to_numpy(float), "LASSO_LOCO"
    )
    svm_sum, svm_per = cohort_aware_oof_metrics(
        y_bin_all, coh_all, oof["svm_pred"].to_numpy(int), oof["svm_score"].to_numpy(float), oof["svm_proba"].to_numpy(float), "SVM_LOCO"
    )
    _, cv5_summary = nested_within_copd_5fold_binary(work, feature_names, X, groups, train_idx, y_bin)

    cohort_summary = pd.concat([pd.DataFrame([lasso_sum, svm_sum]), cv5_summary], ignore_index=True)
    per_cohort_df = pd.concat([lasso_per, svm_per], ignore_index=True)
    cohort_summary.to_csv(out_a / "nested_cohort_calibrated_metrics.csv", index=False, encoding="utf-8-sig")
    per_cohort_df.to_csv(out_a / "nested_per_cohort_metrics.csv", index=False, encoding="utf-8-sig")

    boot = pd.concat(
        [
            bootstrap_macro_cohort_ci(y_bin_all, coh_all, oof["lasso_score"].to_numpy(float)).assign(model="LASSO"),
            bootstrap_macro_cohort_ci(y_bin_all, coh_all, oof["svm_score"].to_numpy(float)).assign(model="SVM"),
        ],
        ignore_index=True,
    )
    boot.to_csv(out_a / "nested_macro_cohort_auc_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    cm = pd.DataFrame(
        confusion_matrix(y_bin_all, oof["svm_pred"].to_numpy(int), labels=[0, 1]),
        index=["true_stable", "true_risk"],
        columns=["pred_stable", "pred_risk"],
    )
    cm.to_csv(out_a / "svm_oof_confusion_matrix.csv", encoding="utf-8-sig")

    figs = [
        (fig_roc(y_bin_all, oof, "Strategy A Pure-COPD Calibrated ROC", "strategy_A_oof_roc.png"), "strategy_A_oof_roc.png"),
        (fig_pr(y_bin_all, oof, "Strategy A Pure-COPD Precision-Recall", "strategy_A_oof_pr.png"), "strategy_A_oof_pr.png"),
        (fig_confusion(y_bin_all, oof["svm_pred"].to_numpy(int), "Strategy A SVM confusion matrix", "strategy_A_confusion.png"), "strategy_A_confusion.png"),
        (fig_frequency(sf, "strategy_A_lasso_frequency.png"), "strategy_A_lasso_frequency.png"),
    ]
    paths = save_figs(figs, out_a / "figs")

    summary = {
        "strategy": "A",
        "pure_copd": pure_copd,
        "exclude_energy": exclude_energy,
        "cohorts_included": sorted(work["cohort"].unique().tolist()),
        "task": "Label 0 vs (Label 1 + Label 2)",
        "n": len(work),
        "n_features": len(feature_names),
        "cohort_calibrated_summary": cohort_summary.to_dict(orient="records"),
        "per_cohort_metrics": per_cohort_df.to_dict(orient="records"),
        "bootstrap_macro_cohort_auc": boot.to_dict(orient="records"),
    }
    (out_a / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = build_report_A(work, counts, cohort_summary, per_cohort_df, boot, fold_df, sf, paths, pure_copd, exclude_energy)
    (out_a / "lasso_svm_strategy_A_report.html").write_text(report, encoding="utf-8")
    (out_a / "strategy_A_report.html").write_text(report, encoding="utf-8")
    print(json.dumps({"strategy": "A", "pure_copd": pure_copd, "n": len(work), "summary": cohort_summary.to_dict(orient="records"), "output": str(out_a)}, ensure_ascii=False, indent=2))
    return out_a


def build_report_A(work, counts, cohort_summary, per_cohort_df, boot, fold_df, sf, paths, pure_copd, exclude_energy):
    pop_desc = "纯 COPD 队列（2026-01 / 2026-02 / 2026-05，已剥离 2026-04 哮喘队列）" if pure_copd else "四队列按队列校准评估（含 2026-04 哮喘对照，禁止未校准拼接作为主指标）"
    energy_desc = "已剔除 firstorder_Energy / TotalEnergy 器官体积混杂项" if exclude_energy else "保留 Energy 特征（仅历史审计）"
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>Strategy A - Pure-COPD Calibrated LASSO SVM</title>{CSS}</head><body>
<h1>策略 A：激进预警模式 — 纯 COPD / 按队列校准 LASSO → SVM 报告</h1>
<div class="ok"><b>2026-12 方法学修复：</b>建模人群 = <b>{pop_desc}</b>；特征池 = <b>{energy_desc}</b>；主评价指标改为<b>按队列分别计算后的 Macro-Cohort AUC / Weighted-Cohort AUC、折内先验校准概率 Brier Score 以及纯 COPD 内部 5 折交叉验证 AUC</b>（彻底停止跨哮喘+COPD 拼接未校准 decision score）。</div>
<h2>1. 数据与各序列分布</h2>
<ul><li>有效样本：<b>{len(work)}</b>；入选特征池：<b>{len(sf)}</b>。</li></ul>
{table_html(counts)}
<h2>2. 主结果：按队列校准 LOCO 与纯 COPD 5-Fold 嵌套交叉验证</h2>{table_html(cohort_summary)}
<h3>各队列独立 AUC 与概率校准明细</h3>{table_html(per_cohort_df)}
<h3>Macro/Weighted Cohort AUC Bootstrap 95% CI</h3>{table_html(boot)}
<h2>3. 外层 LOCO 折叠明细</h2>{table_html(fold_df, 20)}
<h2>4. LASSO 特征选择稳定性</h2>{table_html(sf.head(30))}
<h2>5. 图表</h2>{imgs_html(paths)}
</body></html>"""


# --------------------------------------------------------------------------- #
# Strategy B
# --------------------------------------------------------------------------- #
def run_strategy_B(pure_copd: bool = True, exclude_energy: bool = True, out_dir: Path | None = None):
    out_b = out_dir or (OUT_B if pure_copd else BASE_OUT / "strategy_B_all_cohorts_calibrated")
    out_b.mkdir(parents=True, exist_ok=True)
    work, feature_names, pid, _ = load_frame(pure_copd=pure_copd, exclude_energy=exclude_energy)
    X = work[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    groups = work["cohort"].to_numpy(str)
    label = work["Label"].to_numpy(int)

    train_mask = np.isin(label, [0, 2])
    train_idx = np.flatnonzero(train_mask)
    y_train = (label[train_idx] == 2).astype(int)

    counts = (
        work.assign(cohort_label=work["Label"].map({0: "0_stable", 1: "1_structural", 2: "2_acute"}))
        .groupby(["cohort", "cohort_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    counts.to_csv(out_b / "cohort_label_counts.csv", index=False, encoding="utf-8-sig")

    oof, fold_df, sf = nested_loco_binary(work, feature_names, X, groups, train_idx, y_train, out_b, predict_extra=True)
    oof.to_csv(out_b / "nested_oof_predictions_loco.csv", index=False, encoding="utf-8-sig")
    fold_df.to_csv(out_b / "nested_loco_fold_metrics.csv", index=False, encoding="utf-8-sig")
    sf.to_csv(out_b / "nested_lasso_selection_frequency.csv", index=False, encoding="utf-8-sig")

    train_oof = oof[oof["in_train"]].reset_index(drop=True)
    y02 = (train_oof["Label"] == 2).astype(int).to_numpy(int)
    coh02 = train_oof["cohort"].to_numpy(str)
    lasso_sum, lasso_per = cohort_aware_oof_metrics(
        y02, coh02, train_oof["lasso_pred"].to_numpy(int), train_oof["lasso_score"].to_numpy(float), train_oof["lasso_proba"].to_numpy(float), "LASSO_LOCO"
    )
    svm_sum, svm_per = cohort_aware_oof_metrics(
        y02, coh02, train_oof["svm_pred"].to_numpy(int), train_oof["svm_score"].to_numpy(float), train_oof["svm_proba"].to_numpy(float), "SVM_LOCO"
    )
    _, cv5_summary = nested_within_copd_5fold_binary(work, feature_names, X, groups, train_idx, y_train)

    cohort_summary = pd.concat([pd.DataFrame([lasso_sum, svm_sum]), cv5_summary], ignore_index=True)
    per_cohort_df = pd.concat([lasso_per, svm_per], ignore_index=True)
    cohort_summary.to_csv(out_b / "nested_cohort_calibrated_metrics.csv", index=False, encoding="utf-8-sig")
    per_cohort_df.to_csv(out_b / "nested_per_cohort_metrics.csv", index=False, encoding="utf-8-sig")

    boot = pd.concat(
        [
            bootstrap_macro_cohort_ci(y02, coh02, train_oof["lasso_score"].to_numpy(float)).assign(model="LASSO"),
            bootstrap_macro_cohort_ci(y02, coh02, train_oof["svm_score"].to_numpy(float)).assign(model="SVM"),
        ],
        ignore_index=True,
    )
    boot.to_csv(out_b / "nested_macro_cohort_auc_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    cm = pd.DataFrame(
        confusion_matrix(y02, train_oof["svm_pred"].to_numpy(int), labels=[0, 1]),
        index=["true_0", "true_2"],
        columns=["pred_0", "pred_2"],
    )
    cm.to_csv(out_b / "svm_oof_confusion_matrix.csv", encoding="utf-8-sig")

    risk_summary = risk_score_summary(oof, "lasso_proba")
    risk_summary.to_csv(out_b / "label_risk_score_summary.csv", index=False, encoding="utf-8-sig")
    risk_summary_svm = risk_score_summary(oof, "svm_proba")
    risk_summary_svm.to_csv(out_b / "label_risk_score_summary_svm_proba.csv", index=False, encoding="utf-8-sig")

    figs = [
        (fig_roc(y02, train_oof, "Strategy B Pure-COPD Calibrated ROC (Label 0 vs 2)", "strategy_B_oof_roc.png"), "strategy_B_oof_roc.png"),
        (fig_confusion(y02, train_oof["svm_pred"].to_numpy(int), "Strategy B SVM confusion (0 vs 2)", "strategy_B_confusion.png"), "strategy_B_confusion.png"),
        (fig_risk_distribution(oof, "strategy_B_risk_distribution.png", "lasso_proba"), "strategy_B_risk_distribution.png"),
        (fig_risk_box(oof, "strategy_B_risk_box.png", "lasso_proba"), "strategy_B_risk_box.png"),
        (fig_frequency(sf, "strategy_B_lasso_frequency.png"), "strategy_B_lasso_frequency.png"),
    ]
    paths = save_figs(figs, out_b / "figs")

    pi_full = float(np.mean(y_train == 1))
    selected_final, _ = screen_features_binary(X[train_idx], y_train, feature_names)
    idx_f = [feature_names.index(f) for f in selected_final]
    lasso_f, lasso_sel_f, _ = fit_lasso_binary(X[train_idx][:, idx_f], y_train, selected_final)
    sv_idx_f = [selected_final.index(f) for f in lasso_sel_f]
    best_f, _ = tune_binary(X[train_idx], y_train, feature_names)
    svm_f_raw, svm_f_cal = fit_calibrated_svm_binary(X[train_idx][:, idx_f][:, sv_idx_f], y_train, best_f["C"], best_f["gamma"])
    final_lasso_proba = calibrate_balanced_proba(positive_proba(lasso_f, X[:, idx_f]), pi_full)
    final_proba = predict_calibrated_svm_proba(svm_f_cal, svm_f_raw, X[:, idx_f][:, sv_idx_f], pi_full)
    final_score = svm_f_raw.decision_function(X[:, idx_f][:, sv_idx_f])
    final_df = pd.DataFrame(
        {
            "PatientID": work["PatientID"],
            "cohort": groups,
            "Label": label,
            "lasso_risk_proba": final_lasso_proba,
            "svm_risk_proba": final_proba,
            "svm_score": final_score,
        }
    )
    final_df.to_csv(out_b / "final_model_risk_scores.csv", index=False, encoding="utf-8-sig")
    joblib.dump(
        {"lasso": lasso_f, "svm_raw": svm_f_raw, "svm_cal": svm_f_cal, "train_prevalence": pi_full, "selected_features": lasso_sel_f, "classes": [0, 1]},
        out_b / "final_lasso_svm_models.joblib",
    )

    summary = {
        "strategy": "B",
        "pure_copd": pure_copd,
        "exclude_energy": exclude_energy,
        "cohorts_included": sorted(work["cohort"].unique().tolist()),
        "task": "Drop & Predict: train Label 0 vs 2, score held-out Label 1",
        "n_total": len(work),
        "n_train": int(train_mask.sum()),
        "n_label1_heldout": int((~train_mask).sum()),
        "n_features": len(feature_names),
        "cohort_calibrated_summary": cohort_summary.to_dict(orient="records"),
        "per_cohort_metrics": per_cohort_df.to_dict(orient="records"),
        "bootstrap_macro_cohort_auc": boot.to_dict(orient="records"),
        "risk_score_summary_lasso_proba": risk_summary.to_dict(orient="records"),
        "risk_score_summary_svm_proba": risk_summary_svm.to_dict(orient="records"),
        "final_selected_features": lasso_sel_f,
        "final_svm_best_params": best_f,
    }
    (out_b / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = build_report_B(
        work, counts, cohort_summary, per_cohort_df, boot, fold_df, sf,
        risk_summary, risk_summary_svm, paths, lasso_sel_f, best_f,
        n_train=int(train_mask.sum()), n_label1=int((~train_mask).sum()),
        pure_copd=pure_copd, exclude_energy=exclude_energy,
    )
    (out_b / "lasso_svm_strategy_B_report.html").write_text(report, encoding="utf-8")
    (out_b / "strategy_B_report.html").write_text(report, encoding="utf-8")
    print(json.dumps({"strategy": "B", "pure_copd": pure_copd, "n_total": len(work), "summary": cohort_summary.to_dict(orient="records"), "output": str(out_b)}, ensure_ascii=False, indent=2))
    return out_b


def risk_score_summary(oof, proba_col="lasso_proba"):
    rows = []
    for label in [0, 1, 2]:
        sub = oof[oof["Label"] == label][proba_col].dropna().to_numpy(float)
        if len(sub) == 0:
            continue
        rows.append(
            {
                "label": int(label),
                "n": int(len(sub)),
                "median": float(np.median(sub)),
                "mean": float(np.mean(sub)),
                "q25": float(np.quantile(sub, 0.25)),
                "q75": float(np.quantile(sub, 0.75)),
                "pct_in_gray_zone_0.4_0.6": float(np.mean((sub >= GRAY_LOW) & (sub <= GRAY_HIGH))),
                "pct_below_0.4": float(np.mean(sub < GRAY_LOW)),
                "pct_above_0.6": float(np.mean(sub > GRAY_HIGH)),
                "pct_predicted_risk_at_0.5": float(np.mean(sub >= 0.5)),
            }
        )
    return pd.DataFrame(rows)


def build_report_B(
    work, counts, cohort_summary, per_cohort_df, boot, fold_df, sf,
    risk_summary, risk_summary_svm, paths, final_selected, best_params,
    n_train=0, n_label1=0, pure_copd=True, exclude_energy=True,
):
    pop_desc = "纯 COPD 队列（2026-01 / 2026-02 / 2026-05，已剥离 2026-04 哮喘队列）" if pure_copd else "四队列按队列校准评估"
    energy_desc = "已剔除 firstorder_Energy / TotalEnergy 器官体积混杂项" if exclude_energy else "保留 Energy 特征（仅历史审计）"
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>Strategy B - Pure-COPD Calibrated Drop and Predict</title>{CSS}</head><body>
<h1>策略 B：连续概率映射（Drop &amp; Predict）— 纯 COPD / 按队列校准报告</h1>
<div class="ok"><b>2026-12 方法学修复：</b>建模人群 = <b>{pop_desc}</b>；特征池 = <b>{energy_desc}</b>；主评价指标改为<b>按队列独立计算后的 Macro-Cohort AUC / Weighted-Cohort AUC、折内校准概率 Brier Score 以及纯 COPD 5 折交叉验证 AUC</b>。SVM 概率改用折内无加权 3-fold <code>CalibratedClassifierCV</code> sigmoid 校准，消除原 <code>class_weight='balanced'</code> Platt 概率倒置问题。</div>
<h2>1. 数据与方法</h2>
<ul><li>有效样本：<b>{len(work)}</b>；训练集（Label 0 ∪ 2）：<b>{n_train}</b>；held-out Label 1：<b>{n_label1}</b>；特征池：<b>{len(sf)}</b>。</li></ul>
{table_html(counts)}
<h2>2. 主结果：Label 0 vs 2 按队列校准 LOCO 与纯 COPD 5-Fold 嵌套交叉验证</h2>{table_html(cohort_summary)}
<h3>各队列独立 AUC 与概率校准明细</h3>{table_html(per_cohort_df)}
<h3>Macro/Weighted Cohort AUC Bootstrap 95% CI</h3>{table_html(boot)}
<h2>3. Drop &amp; Predict 校准风险分布（LASSO 先验校准概率）</h2>
{table_html(risk_summary)}
<h4>附：折内 Sigmoid 校准后的 SVM 概率分布</h4>
{table_html(risk_summary_svm)}
<h2>4. 外层 LOCO 折叠明细</h2>{table_html(fold_df, 20)}
<h2>5. LASSO 特征选择稳定性</h2>{table_html(sf.head(30))}
<h2>6. 图表</h2>{imgs_html(paths)}
<h2>7. 最终部署模型（apparent，全纯 COPD Label 0 ∪ 2 拟合）</h2>
<p>最优 SVM 参数 <code>{html.escape(str(best_params))}</code>；LASSO 保留特征：{', '.join(f'<code>{html.escape(x)}</code>' for x in final_selected)}。</p>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Pure-COPD / Cohort-Calibrated Binary LASSO -> SVM (Strategy A & B)")
    ap.add_argument("strategy", nargs="?", default="AB", choices=["A", "B", "AB", "a", "b", "ab"])
    ap.add_argument("--include-asthma", action="store_true", help="Include 2026-04 asthma cohort (diagnostic per-cohort comparison only)")
    ap.add_argument("--keep-energy", action="store_true", help="Keep firstorder_Energy / TotalEnergy features (legacy audit only)")
    ap.add_argument("--out-dir", default="", help="Optional custom parent directory")
    args = ap.parse_args()

    pure_copd = not args.include_asthma
    exclude_energy = not args.keep_energy
    st = args.strategy.upper()
    base = Path(args.out_dir) if args.out_dir else None
    if st in ("A", "AB"):
        run_strategy_A(pure_copd=pure_copd, exclude_energy=exclude_energy, out_dir=(base / "strategy_A") if base else None)
    if st in ("B", "AB"):
        run_strategy_B(pure_copd=pure_copd, exclude_energy=exclude_energy, out_dir=(base / "strategy_B") if base else None)


if __name__ == "__main__":
    main()
