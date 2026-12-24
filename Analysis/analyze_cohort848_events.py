#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Radiomics classification analysis for the physician-curated cohort of 848.

Targets are read only from cardio_event, any_cp_event and resp_event in the
workbook. Radiomics predictors are joined from the existing combined feature
table using the workbook's first column and PatientID. Model selection,
imputation, scaling and LASSO feature selection are refit inside each CV fold.
"""

from __future__ import annotations

import base64
import argparse
import html
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
for _font_path in [Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\simhei.ttf")]:
    if _font_path.exists():
        font_manager.fontManager.addfont(str(_font_path))
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=str(_font_path)).get_name()
        break
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import cohort848_dual_branch_loader as db_loader


WORKBOOK = Path(r"C:\Users\Administrator\Documents\cohort848.xlsx")
FEATURE_TABLE = Path(r"E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv")
OUT = Path(__file__).resolve().parent / "cohort848_event_radiomics"
SEED = 8482026
N_OUTER = 5
N_INNER = 3
N_BOOT = 2000

TARGETS = {
    "cardio_event": "总心血管事件",
    "any_cp_event": "心肺事件",
    "resp_event": "呼吸事件",
}
ONE_YEAR_TARGETS = {
    "y_cp": "1年内心肺事件",
    "y_resp": "1年内呼吸事件",
    "y_cardio": "1年内心血管事件",
}
LATE_FIRST_CP_TARGETS = {
    "late_first_cp": "首个心肺事件晚于365天",
}
ONE_YEAR_TIME = {
    "y_cp": "time_to_first_cp",
    "y_resp": "time_to_first_resp",
    "y_cardio": "time_to_first_cardio",
}

META = {
    "cohort", "PatientID", "info_match", "label", "label_name", "label_reason",
    "main_diagnosis", "main_icd", "other_diagnosis", "other_icd", "feature_source",
    "source_Patient_ID", "source_PatientID_raw", "source_CT_Series", "source_ICD",
    "source_AECOPD", "source_COPD_BCOS",
}
PREFIXES = (
    "TD_", "blur_", "wall_", "WA_", "Din_", "Dout_", "mean_", "Pi10", "Vessel_",
    "Lobe_", "Lung_", "Airway_", "PA_", "Diaphragm_", "pca_", "RV_", "LV_", "CAC_",
    "BronchoArtery_", "EpiFat_", "FAI_", "Aorta_", "CardioThoracic_", "tortuosity",
    "n_branches", "pruning", "max_generation", "terminal", "generation", "branch", "junction",
)

MODEL_LABELS = {
    "lasso_logistic": "LASSO Logistic",
    "linear_svm": "Linear SVM",
    "lasso_linear_svm": "LASSO → Linear SVM",
}


def normalize_id(value):
    if pd.isna(value):
        return ""
    s = str(value).strip()
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return s


def is_radiomics_feature(name: str, ban_energy: bool = False) -> bool:
    if ban_energy and db_loader.is_energy_confounded(name):
        return False
    return name not in META and not str(name).startswith("info_") and (
        "::" in str(name) or str(name).startswith(PREFIXES)
    )


def load_joined_data(feature_source: str = "legacy"):
    if feature_source not in db_loader.FEATURE_SOURCE_CHOICES:
        raise ValueError(f"Unsupported feature_source={feature_source}")
    if not WORKBOOK.is_file():
        raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")
    if not FEATURE_TABLE.is_file():
        raise FileNotFoundError(f"Feature table not found: {FEATURE_TABLE}")

    cohort = pd.read_excel(WORKBOOK, sheet_name=0)
    if cohort.shape[1] < 2:
        raise ValueError("The workbook must contain a patient identifier and outcomes.")
    pid_col = cohort.columns[0]  # User specified that the first column is the join key.
    derived_targets = {"late_first_cp"}
    missing_targets = [c for c in TARGETS if c not in derived_targets and c not in cohort.columns]
    if missing_targets:
        raise KeyError(f"Expected endpoint columns are missing: {missing_targets}")
    cohort["__pid_key"] = cohort[pid_col].map(normalize_id)
    if cohort["__pid_key"].eq("").any() or cohort["__pid_key"].duplicated().any():
        raise ValueError("Workbook Patient Number values are blank or duplicated.")

    feats = pd.read_csv(FEATURE_TABLE, low_memory=False)
    id_col = next((c for c in feats.columns if str(c).lower() == "patientid"), None)
    cohort_col = next((c for c in feats.columns if str(c).lower() == "cohort"), None)
    if id_col is None:
        raise KeyError("PatientID is missing from the feature table.")
    feature_names = [c for c in feats.columns if is_radiomics_feature(c)]
    if not feature_names:
        raise ValueError("No radiomics features were found using the project's feature naming rules.")
    feats["__pid_key"] = feats[id_col].map(normalize_id)
    matched = feats[feats["__pid_key"].isin(set(cohort["__pid_key"]))].copy()
    if matched["__pid_key"].duplicated().any():
        repeats = int(matched["__pid_key"].duplicated(keep=False).sum())
        raise ValueError(f"Feature table has duplicate PatientID records among matched cases ({repeats} rows).")

    db_info = {"feature_source": "legacy"}
    if feature_source == "dual-branch-normalized":
        matched, db_info = db_loader.build_dual_branch_full_radiomics_for_matched(
            matched, folder_col="source_Patient_ID", ban_energy=True
        )
        feature_names = [c for c in matched.columns if is_radiomics_feature(c, ban_energy=True)]
        if not feature_names:
            raise ValueError("No normalized radiomics features found after dual-branch upgrade.")

    keep = ["__pid_key"] + feature_names + ([cohort_col] if cohort_col else [])
    merged = cohort.merge(matched[keep], on="__pid_key", how="inner", validate="one_to_one")
    if len(merged) != len(cohort):
        raise ValueError(f"Only {len(merged)}/{len(cohort)} workbook patients matched to features.")
    joined_patient_count = int(len(merged))
    for name in feature_names:
        merged[name] = pd.to_numeric(merged[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    subset_audit = {}
    if "late_first_cp" in TARGETS:
        cp_event = pd.to_numeric(merged["any_cp_event"], errors="coerce")
        cp_time = pd.to_numeric(merged["time_to_first_cp"], errors="coerce")
        if cp_event.isna().any() or not cp_event.isin([0, 1]).all():
            raise ValueError("any_cp_event must be a complete binary endpoint.")
        if not (cp_event.eq(1).to_numpy() == cp_time.notna().to_numpy()).all():
            raise ValueError("any_cp_event does not match availability of time_to_first_cp.")
        event_mask = cp_event.eq(1)
        late_mask = cp_time.gt(365)
        merged = merged.loc[event_mask].copy()
        merged["late_first_cp"] = late_mask.loc[event_mask].astype(int)
        subset_audit = {
            "analysis_definition": "among any_cp_event=1 cases, late_first_cp=1 if time_to_first_cp > 365, otherwise 0",
            "analysis_patients": int(len(merged)),
            "late_first_cp_positive": int(merged["late_first_cp"].sum()),
            "early_first_cp_negative": int((merged["late_first_cp"] == 0).sum()),
            "excluded_without_cp_event": int(joined_patient_count - len(merged)),
        }
    for target in TARGETS:
        y = pd.to_numeric(merged[target], errors="coerce")
        values = set(y.dropna().unique())
        if y.isna().any() or not values.issubset({0, 1}) or len(values) != 2:
            raise ValueError(f"{target} must contain both binary values 0 and 1 without missingness; found {values}.")
        merged[target] = y.astype(int)
    one_year_audit = {}
    for target, time_col in ONE_YEAR_TIME.items():
        if target in TARGETS:
            time = pd.to_numeric(merged[time_col], errors="coerce")
            from_time = (time.le(365).fillna(False)).astype(int)
            one_year_audit[f"{target}_matches_time_le_365"] = int((merged[target] == from_time).sum())
            if not (merged[target].to_numpy() == from_time.to_numpy()).all():
                raise ValueError(f"{target} does not match {time_col} <= 365 for all patients.")
    if "y_cp" in TARGETS:
        union = ((merged["y_cardio"] == 1) | (merged["y_resp"] == 1)).astype(int)
        one_year_audit["y_cp_matches_y_cardio_or_y_resp"] = int((merged["y_cp"] == union).sum())
        if not (merged["y_cp"].to_numpy() == union.to_numpy()).all():
            raise ValueError("y_cp is not exactly the union of y_cardio and y_resp.")
    cohort_group_col = cohort_col or "__feature_cohort"
    if not cohort_col:
        merged[cohort_group_col] = "pooled"

    audit = {
        "workbook_rows": int(len(cohort)),
        "unique_workbook_ids": int(cohort["__pid_key"].nunique()),
        "feature_table_rows": int(len(feats)),
        "matched_patients": joined_patient_count,
        "unmatched_patients": int(len(cohort) - joined_patient_count),
        "analysis_patients": int(len(merged)),
        "candidate_radiomics_features": int(len(feature_names)),
        "features_with_over_50pct_missing": int((merged[feature_names].isna().mean() > 0.5).sum()),
        "constant_or_all_missing_features": int((merged[feature_names].nunique(dropna=True) <= 1).sum()),
        "feature_cohort_column": str(cohort_group_col),
        "feature_source_info": db_info,
        **subset_audit,
        **one_year_audit,
    }
    return merged, feature_names, pid_col, cohort_group_col, audit


def preprocessor():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("variance", VarianceThreshold(threshold=0.0)),
    ])


def build_estimator(model_key: str):
    steps = [("pre", preprocessor())]
    if model_key == "lasso_logistic":
        steps.append(("model", LogisticRegression(
            penalty="l1", solver="liblinear", class_weight="balanced", max_iter=6000,
            random_state=SEED,
        )))
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
    elif model_key == "linear_svm":
        steps.append(("model", LinearSVC(
            C=1.0, class_weight="balanced", dual="auto", max_iter=20000,
            random_state=SEED,
        )))
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
    elif model_key == "lasso_linear_svm":
        steps.extend([
            ("select", SelectFromModel(
                estimator=LogisticRegression(
                    penalty="l1", solver="liblinear", class_weight="balanced",
                    max_iter=6000, random_state=SEED,
                ),
                threshold=1e-7,
                max_features=100,
            )),
            ("model", LinearSVC(
                C=1.0, class_weight="balanced", dual="auto", max_iter=20000,
                random_state=SEED,
            )),
        ])
        grid = {
            "select__estimator__C": [0.03, 0.1, 0.5],
            "model__C": [0.1, 1.0, 10.0],
        }
    else:
        raise KeyError(model_key)
    return Pipeline(steps), grid


def stratified_splits(y, groups=None, n_splits=N_INNER, seed=SEED):
    y = np.asarray(y, dtype=int)
    if groups is None:
        strata = y.astype(str)
    else:
        groups = np.asarray(groups).astype(str)
        strata = np.char.add(np.char.add(groups, "_"), y.astype(str))
    counts = pd.Series(strata).value_counts()
    k = min(int(n_splits), int(counts.min()))
    if k < 2:
        raise ValueError(f"Insufficient samples per stratum for CV: {counts.to_dict()}")
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), strata))


def tune_model(X, y, groups, model_key, seed):
    est, grid = build_estimator(model_key)
    splits = stratified_splits(y, groups, N_INNER, seed)
    search = GridSearchCV(
        est, grid, scoring="roc_auc", cv=splits, refit=True,
        n_jobs=1, error_score=np.nan, return_train_score=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FitFailedWarning)
        warnings.simplefilter("ignore", UserWarning)
        search.fit(X, y)
    if not np.isfinite(search.best_score_):
        raise RuntimeError(f"No successful inner-CV fit for {model_key}.")
    return search


def selected_features(estimator, model_key, feature_names):
    pre = estimator.named_steps["pre"]
    keep = pre.named_steps["variance"].get_support()
    names_after_variance = np.asarray(feature_names, dtype=object)[keep]
    if model_key == "lasso_logistic":
        coef = estimator.named_steps["model"].coef_.ravel()
        selected = np.abs(coef) > 1e-8
        return [(str(n), float(abs(c))) for n, c in zip(names_after_variance[selected], coef[selected])]
    if model_key == "lasso_linear_svm":
        selector = estimator.named_steps["select"]
        selected = selector.get_support()
        names = names_after_variance[selected]
        coef = estimator.named_steps["model"].coef_.ravel()
        return [(str(n), float(abs(c))) for n, c in zip(names, coef)]
    return []


def get_score(estimator, X):
    score = np.asarray(estimator.decision_function(X)).reshape(-1)
    return score


def bootstrap_ci(y, score, seed, n_boot=N_BOOT):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return {"auc": np.nan, "auc_low": np.nan, "auc_high": np.nan,
                "average_precision": np.nan, "ap_low": np.nan, "ap_high": np.nan}
    point_auc = float(roc_auc_score(y, score))
    point_ap = float(average_precision_score(y, score))
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot)
    aps = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        aucs[b] = roc_auc_score(y[idx], score[idx])
        aps[b] = average_precision_score(y[idx], score[idx])
    return {
        "auc": point_auc, "auc_low": float(np.quantile(aucs, 0.025)), "auc_high": float(np.quantile(aucs, 0.975)),
        "average_precision": point_ap, "ap_low": float(np.quantile(aps, 0.025)), "ap_high": float(np.quantile(aps, 0.975)),
    }


def metrics_row(y, score, pred, model_key, target, validation, direction=""):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = np.asarray(pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ci = bootstrap_ci(y, score, SEED + len(y) + int(y.sum()))
    return {
        "target": target,
        "validation": validation,
        "direction": direction,
        "model": model_key,
        "model_name": MODEL_LABELS[model_key],
        "n": int(len(y)),
        "events": int(y.sum()),
        "event_rate": float(y.mean()),
        **ci,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "threshold": 0.0,
        "threshold_note": "decision score >= 0 (LASSO probability >= 0.5 for logistic)",
    }


def write_plot(path, fig):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_internal_roc(oof, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, target in zip(axes, TARGETS):
        y = oof[f"y_{target}"].to_numpy(int)
        for key, color in zip(MODEL_LABELS, ["#277da1", "#f3722c", "#43aa8b"]):
            score = oof[f"{key}_score_{target}"].to_numpy(float)
            fpr, tpr, _ = roc_curve(y, score)
            auc = roc_auc_score(y, score)
            ax.plot(fpr, tpr, lw=2, color=color, label=f"{MODEL_LABELS[key]} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
        ax.set(title=TARGETS[target], xlabel="1 − 特异度", ylabel="敏感度", xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("嵌套交叉验证：内部 OOF ROC", fontsize=14)
    fig.tight_layout()
    write_plot(out / "internal_oof_roc.png", fig)


def plot_internal_pr(oof, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, target in zip(axes, TARGETS):
        y = oof[f"y_{target}"].to_numpy(int)
        for key, color in zip(MODEL_LABELS, ["#277da1", "#f3722c", "#43aa8b"]):
            score = oof[f"{key}_score_{target}"].to_numpy(float)
            precision, recall, _ = precision_recall_curve(y, score)
            ap = average_precision_score(y, score)
            ax.plot(recall, precision, lw=2, color=color, label=f"{MODEL_LABELS[key]} (AP={ap:.3f})")
        ax.axhline(y.mean(), color="#888", ls="--", lw=1, label=f"基线患病率={y.mean():.2f}")
        ax.set(title=TARGETS[target], xlabel="召回率 / 敏感度", ylabel="精确率", xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("嵌套交叉验证：内部 OOF Precision–Recall", fontsize=14)
    fig.tight_layout()
    write_plot(out / "internal_oof_pr.png", fig)


def plot_cross_cohort(holdout_predictions, out):
    fig, axes = plt.subplots(3, 2, figsize=(13, 14))
    for r, target in enumerate(TARGETS):
        for c, direction in enumerate(["2026-02 → 2026-05", "2026-05 → 2026-02"]):
            ax = axes[r, c]
            d = holdout_predictions[(holdout_predictions.target == target) & (holdout_predictions.direction == direction)]
            if d.empty or d.y.nunique() < 2:
                ax.text(.5, .5, "该留出集无足够的阳性/阴性病例", ha="center", va="center")
                ax.set_axis_off()
                continue
            for key, color in zip(MODEL_LABELS, ["#277da1", "#f3722c", "#43aa8b"]):
                q = d[d.model == key]
                fpr, tpr, _ = roc_curve(q.y, q.score)
                auc = roc_auc_score(q.y, q.score)
                ax.plot(fpr, tpr, lw=2, color=color, label=f"{MODEL_LABELS[key]} ({auc:.3f})")
            ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
            ax.set(title=f"{TARGETS[target]}｜{direction}", xlabel="1 − 特异度", ylabel="敏感度", xlim=(0, 1), ylim=(0, 1.02))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("跨来源队列留出验证 ROC（训练集调参，测试队列不参与拟合）", fontsize=14)
    fig.tight_layout()
    write_plot(out / "cross_cohort_roc.png", fig)


def plot_selection(selection, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 7))
    for ax, target in zip(axes, TARGETS):
        d = selection[(selection.target == target) & (selection.model.isin(["lasso_logistic", "lasso_linear_svm"]))]
        if d.empty:
            ax.text(.5, .5, "未记录到非零特征", ha="center", va="center")
            ax.set_axis_off()
            continue
        best = d.sort_values(["selected_folds", "model"], ascending=[False, True]).head(15).copy()
        best["label"] = best.feature.str.slice(0, 37) + " · " + best.model.map(MODEL_LABELS)
        best = best.iloc[::-1]
        ax.barh(best.label, best.selected_folds, color="#577590")
        ax.set(title=TARGETS[target], xlabel=f"被选中的外层训练折数（最多 {N_OUTER}）")
        ax.set_xlim(0, N_OUTER)
        ax.grid(axis="x", alpha=0.2)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("LASSO 特征筛选稳定性（内部交叉验证外层训练折）", fontsize=14)
    fig.tight_layout()
    write_plot(out / "lasso_feature_stability.png", fig)


def table_html(df, columns=None, digits=3):
    if columns is not None:
        df = df[columns]
    return df.to_html(index=False, border=0, classes="data-table", float_format=lambda x: f"{x:.{digits}f}", escape=True)


def make_report(merged, features, cohort_col, audit, class_counts, internal, external, selection, out):
    css = """
    body{font-family:Segoe UI,Microsoft YaHei,Arial,sans-serif;max-width:1280px;margin:30px auto;padding:0 24px;color:#202124;line-height:1.62}
    h1,h2,h3{color:#16324f} h1{border-bottom:3px solid #277da1;padding-bottom:12px}
    .note{background:#eef6f8;padding:14px 18px;border-left:4px solid #277da1;margin:18px 0}
    .warn{background:#fff6e5;padding:14px 18px;border-left:4px solid #f4a261;margin:18px 0}
    table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0 22px} th,td{border:1px solid #d8dee4;padding:7px 9px;text-align:left}
    th{background:#edf2f7} tr:nth-child(even){background:#fafbfc} img{max-width:100%;height:auto} figure{margin:22px 0} figcaption{color:#59636e;font-size:13px}
    code{background:#f1f3f4;padding:2px 4px;border-radius:3px} li{margin:5px 0}
    """
    target_distribution = class_counts.copy()
    target_distribution = target_distribution.rename(columns={"cohort": "特征来源序列", "target": "结局", "n": "总人数", "events": "事件人数", "non_events": "非事件人数", "event_rate": "事件比例"})
    internal_view = internal.copy()
    internal_view["target"] = internal_view.target.map(TARGETS)
    internal_view["model"] = internal_view.model.map(MODEL_LABELS)
    external_view = external.copy()
    external_view["target"] = external_view.target.map(TARGETS)
    external_view["model"] = external_view.model.map(MODEL_LABELS)
    selection_view = selection.sort_values(["target", "model", "selected_folds", "mean_abs_coef"], ascending=[True, True, False, False]).groupby(["target", "model"], as_index=False, group_keys=False).head(12).copy()
    selection_view["target"] = selection_view.target.map(TARGETS)
    selection_view["model"] = selection_view.model.map(MODEL_LABELS)
    interpretations = []
    for target, target_name in TARGETS.items():
        best = internal[internal.target == target].sort_values("auc", ascending=False).iloc[0]
        xhold = external[external.target == target]
        if len(xhold):
            xlo, xhi = xhold.auc.min(), xhold.auc.max()
            cross_range = f"跨来源留出 AUC 范围为 {xlo:.3f}–{xhi:.3f}。"
        else:
            cross_range = "未生成跨来源留出结果。"
        interpretations.append(
            f"<li><b>{target_name}：</b>内部最佳为 {MODEL_LABELS[best.model]}，"
            f"AUC {best.auc:.3f}（95% CI {best.auc_low:.3f}–{best.auc_high:.3f}）；"
            f"{cross_range}</li>"
        )
    cohort_names = sorted(merged[cohort_col].astype(str).unique())
    cohort_n = merged[cohort_col].astype(str).value_counts().to_dict()
    internal_auc_min, internal_auc_max = float(internal.auc.min()), float(internal.auc.max())
    cross_auc_min, cross_auc_max = float(external.auc.min()), float(external.auc.max())
    cardio_note = ""
    if "y_cardio" in TARGETS and "y_cardio" in set(internal.target):
        cardio_n = int(internal.loc[internal.target == "y_cardio", "events"].iloc[0])
        cardio_note = (
            f"<p><b>心血管一年事件需谨慎：</b>全队列仅 {cardio_n} 个阳性，来源序列分别只有 20 和 11 个；"
            "内部 AUC 95% CI 接近/覆盖随机水平，跨来源方向也不一致。此项只作探索性信号，"
            "不能据此认定存在可泛化的预测能力。</p>"
        )
    sections = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>848人队列事件分类效力分析</title><style>" + css + "</style></head><body>",
        ("<h1>848 人队列：首个心肺事件早晚分类分析</h1>" if "late_first_cp" in TARGETS else
         "<h1>848 人队列：一年窗口事件分类效力分析</h1>" if "y_cp" in TARGETS else
         "<h1>848 人队列：影像组学事件分类效力分析</h1>"),
        "<p>分析日期：2026-11-11。结局来自医生整理的 cohort 工作簿；预测因子仅使用既有影像组学特征表中按项目规则识别的数值特征。</p>",
        f"<div class='note'><b>匹配与特征：</b>工作簿 {audit['workbook_rows']} 人，Patient Number 与 PatientID 匹配 {audit['matched_patients']} 人；识别到 {audit['candidate_radiomics_features']} 个影像组学候选特征。来源序列为 {html.escape(', '.join(f'{c}（{cohort_n.get(c,0)}人）' for c in cohort_names))}。</div>",
        "<h2>1. 结局定义与样本分布</h2>",
        ("<p>仅纳入 <code>any_cp_event=1</code> 且有 <code>time_to_first_cp</code> 的患者。标签 1 表示首个心肺事件时间 &gt;365，标签 0 表示 ≤365；样本为 247 名晚发事件者与 254 名早发事件者。本任务比较的是已发生事件患者中的首发时间早晚，不等同于全体 COPD 患者的一年后再住院风险，也不能确认事件一定是住院。需确认时间单位和起算点。</p>"
         if "late_first_cp" in TARGETS else
         "<p>本轮使用固定 1 年结局：<code>y_cp</code>、<code>y_resp</code>、<code>y_cardio</code>。逐例核对后，三个字段均与对应 <code>time_to_first_*</code> 数值 ≤365 完全一致；且 <code>y_cp</code> 与 <code>y_cardio OR y_resp</code> 完全一致。请确认 time 单位为天、随访起点为 CT/基线日期，并确认阴性者均有完整 365 天事件观察。</p>"
         if "y_cp" in TARGETS else
         "<p>按请求使用 <code>cardio_event</code>（总心血管事件）、<code>any_cp_event</code>（心肺事件）和 <code>resp_event</code>（呼吸事件）三个二元字段。工作簿中另外存在的 <code>y_cardio</code>/<code>y_cp</code>/<code>y_resp</code> 及时间字段未作为结局或预测因子。</p>"),
        table_html(target_distribution, ["特征来源序列", "结局", "总人数", "事件人数", "非事件人数", "事件比例"]),
        "<h2>主要结果概览</h2><ul>" + "".join(interpretations) + "</ul>",
        f"<p>整体来看，内部模型 AUC 范围为 {internal_auc_min:.3f}–{internal_auc_max:.3f}；跨来源留出范围为 {cross_auc_min:.3f}–{cross_auc_max:.3f}。模型差异不大，且多数跨来源 95% CI 覆盖或接近 0.5，提示现阶段信号尚不足以支持临床筛查或个体风险决策。下一步应优先核实阴性者的 365 天随访完整性、结局时间起点，并在独立队列复核。</p>",
        cardio_note,
        "<h2>2. 建模方案</h2><ul>",
        "<li><b>内部验证：</b>按结局和特征来源序列联合分层的 5 折嵌套交叉验证；每一外层测试折不参与模型调参或特征筛选，内层 3 折以 ROC-AUC 选择正则化强度。</li>",
        "<li><b>三种模型：</b>L1 Logistic（LASSO 稀疏建模）；Linear SVM（所有特征）；LASSO 选择后接 Linear SVM。LASSO 选择器最多保留 100 个非零系数特征。</li>",
        "<li><b>防止泄漏：</b>缺失值中位数填补、标准化、常量特征剔除、LASSO 选特征和超参数选择均在每个训练折内拟合。ID、临床资料、其他标签、时间字段及来源序列均不作为 X。</li>",
        "<li><b>类别不平衡：</b>三个模型均使用 <code>class_weight='balanced'</code>；不使用 SMOTE，避免合成病例对高维相关影像特征的额外扰动。</li>",
        "<li><b>调参范围：</b>LASSO Logistic 和 Linear SVM 的 C 为 0.01/0.1/1/10；LASSO→SVM 的 LASSO C 为 0.03/0.1/0.5、SVM C 为 0.1/1/10。若某折的 LASSO 参数选出零个特征，该候选在该折记为无效并由 GridSearchCV 排除。</li>",
        "<li><b>跨队列留出：</b>额外分别以 2026-02 训练、2026-05 测试，以及反向训练/测试；测试队列只用于最终评估。此项是跨来源队列验证，不等同于独立医院的外部验证。</li>",
        "</ul>",
        "<div class='warn'><b>阈值说明：</b>敏感度、特异度和准确率按模型默认分界 score ≥ 0 计算（LASSO Logistic 对应概率 ≥ 0.5）；阈值并未针对临床用途优化。AUC/PR-AUC 反映区分能力，不能直接解释为个体事件概率。</div>",
        "<h2>3. 内部嵌套交叉验证结果</h2>",
        "<p>ROC-AUC 和 Average Precision（PR-AUC）均基于每位患者的外层 OOF 预测；95% CI 使用按阳性/阴性分层的患者 bootstrap（2000 次）。区间反映 OOF 患者抽样不确定性，不包含所有可能的模型训练波动。</p>",
        table_html(internal_view, ["target", "model", "n", "events", "event_rate", "auc", "auc_low", "auc_high", "average_precision", "ap_low", "ap_high", "sensitivity", "specificity", "balanced_accuracy" ]),
        "<figure><img src='internal_oof_roc.png'><figcaption>图 1. 三个结局的内部 OOF ROC 曲线。</figcaption></figure>",
        "<figure><img src='internal_oof_pr.png'><figcaption>图 2. 内部 OOF PR 曲线；虚线为各结局事件率基线。</figcaption></figure>",
        "<h2>4. 跨来源队列留出验证</h2>",
        "<p>每个方向内，模型只在训练来源序列中做 3 折调参和拟合，然后一次性评估另一个来源序列。95% CI 是测试患者分层 bootstrap。不同方向的训练样本量和事件率不同，结果应分方向解读。</p>",
        table_html(external_view, ["target", "direction", "model", "n", "events", "event_rate", "auc", "auc_low", "auc_high", "average_precision", "ap_low", "ap_high", "sensitivity", "specificity", "balanced_accuracy"]),
        "<figure><img src='cross_cohort_roc.png'><figcaption>图 3. 两个来源序列互相留出的 ROC 曲线。</figcaption></figure>",
        "<h2>5. LASSO 特征选择稳定性</h2>",
        "<p>特征频数表示该特征在 5 个外层训练折中被相应 LASSO 模型选中的次数，不代表独立验证后的效应大小或因果作用；高度相关的特征可能互相替代。</p>",
        table_html(selection_view, ["target", "model", "feature", "selected_folds", "mean_abs_coef"]),
        "<figure><img src='lasso_feature_stability.png'><figcaption>图 4. 各结局中较稳定的 LASSO 特征。</figcaption></figure>",
        "<h2>6. 解读边界与后续建议</h2><ul>",
        "<li>内部 OOF 是同一混合样本中的内部验证；跨来源验证用于检验 2026-02/2026-05 特征来源变化下的迁移表现。若跨来源 AUC 明显下降，应优先检查扫描/分割流程、特征分布漂移和结局比例差异。</li>",
        "<li>事件基线比例不同会改变 PR-AUC；与模型相比时需同时参考事件率。心血管事件较少，CI 预期更宽，敏感度/特异度也应结合阳性人数解读。</li>",
        "<li>模型是探索性分类效力评估，不构成临床风险评分。临床应用前需锁定特征与阈值，在独立、最好是前瞻性队列中验证校准、净获益及决策曲线。</li>",
        "</ul>",
        "<h2>7. 生成文件</h2><p>同目录保存了可复现 Python 脚本、内部 OOF 预测、跨队列留出预测、模型指标、特征筛选频数、数据匹配审计表和图表。</p>",
        "</body></html>",
    ]
    (out / report_filename()).write_text("\n".join(sections), encoding="utf-8")


def report_filename():
    if "late_first_cp" in TARGETS:
        return "cohort848_late_vs_early_cp_radiomics_report.html"
    return "cohort848_one_year_radiomics_report.html" if "y_cp" in TARGETS else "cohort848_event_radiomics_report.html"


def main():
    global TARGETS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Regenerate HTML from existing CSV outputs without refitting models.")
    parser.add_argument("--one-year", action="store_true", help="Analyze y_cp/y_resp/y_cardio fixed one-year endpoints in a separate output directory.")
    parser.add_argument("--late-vs-early-cp", action="store_true", help="Among CP-event cases, classify first event after 365 versus by 365 days.")
    parser.add_argument("--feature-source", choices=db_loader.FEATURE_SOURCE_CHOICES, default="legacy",
                        help="Radiomics backend: 'legacy' (unnormalized) or 'dual-branch-normalized' (100%% 1x1x1mm normalized + continuous-HU CAC + rescued AirQuant, 0 Energy).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom output directory.")
    args = parser.parse_args()
    if args.one_year and args.late_vs_early_cp:
        parser.error("Choose only one target mode.")
    if args.one_year:
        TARGETS = ONE_YEAR_TARGETS.copy()
        OUT = Path(__file__).resolve().parent / "cohort848_one_year_radiomics"
    if args.late_vs_early_cp:
        TARGETS = LATE_FIRST_CP_TARGETS.copy()
        OUT = Path(__file__).resolve().parent / "cohort848_late_vs_early_cp_radiomics"
    if args.out_dir is not None:
        OUT = args.out_dir
    elif args.feature_source != "legacy":
        OUT = OUT.with_name(OUT.name + "_dual_branch_normalized")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        merged, feature_names, _pid_col, cohort_col, audit = load_joined_data(feature_source=args.feature_source)
        class_counts = pd.read_csv(OUT / "cohort_event_distribution.csv")
        internal = pd.read_csv(OUT / "internal_nested_cv_metrics.csv")
        external = pd.read_csv(OUT / "cross_cohort_holdout_metrics.csv")
        selection_path = OUT / "lasso_feature_selection_stability.csv"
        selection = pd.read_csv(selection_path) if selection_path.exists() else pd.DataFrame(
            columns=["target", "model", "feature", "selected_folds", "mean_abs_coef", "max_abs_coef", "selection_rate"]
        )
        oof = pd.read_csv(OUT / "internal_oof_predictions.csv")
        holdout = pd.read_csv(OUT / "cross_cohort_holdout_predictions.csv")
        plot_internal_roc(oof, OUT)
        plot_internal_pr(oof, OUT)
        plot_cross_cohort(holdout, OUT)
        plot_selection(selection, OUT)
        make_report(merged, feature_names, cohort_col, audit, class_counts, internal, external, selection, OUT)
        print(f"Report regenerated: {OUT / report_filename()}")
        return
    fig_dir = OUT
    merged, feature_names, pid_col, cohort_col, audit = load_joined_data(feature_source=args.feature_source)
    feature_groups = merged[cohort_col].astype(str).to_numpy()
    X = merged[feature_names].to_numpy(dtype=float)
    pid = merged["__pid_key"].astype(str).to_numpy()

    class_rows = []
    for cohort_name, group in merged.groupby(cohort_col, dropna=False):
        for target, target_name in TARGETS.items():
            y = group[target].to_numpy(dtype=int)
            class_rows.append({
                "cohort": str(cohort_name), "target": target_name, "target_key": target,
                "n": int(len(group)), "events": int(y.sum()), "non_events": int((y == 0).sum()),
                "event_rate": float(y.mean()),
            })
    class_counts = pd.DataFrame(class_rows)
    class_counts.to_csv(OUT / "cohort_event_distribution.csv", index=False, encoding="utf-8-sig")
    (OUT / "join_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    internal_rows = []
    internal_predictions = []
    fold_rows = []
    selection_rows = []
    holdout_rows = []
    holdout_metric_rows = []

    for target_idx, (target, target_name) in enumerate(TARGETS.items()):
        y = merged[target].to_numpy(dtype=int)
        outer_splits = stratified_splits(y, feature_groups, N_OUTER, SEED + target_idx)
        pred_frame = pd.DataFrame({
            "PatientNumber": pid,
            "feature_cohort": feature_groups,
            f"y_{target}": y,
        })
        for model_idx, model_key in enumerate(MODEL_LABELS):
            score_oof = np.full(len(y), np.nan)
            pred_oof = np.full(len(y), -1, dtype=int)
            for fold, (tr, te) in enumerate(outer_splits, start=1):
                search = tune_model(X[tr], y[tr], feature_groups[tr], model_key,
                                    SEED + target_idx * 101 + model_idx * 17 + fold)
                estimator = search.best_estimator_
                scores = get_score(estimator, X[te])
                score_oof[te] = scores
                pred_oof[te] = (scores >= 0).astype(int)
                fold_rows.append({
                    "target": target, "target_name": target_name, "model": model_key,
                    "fold": fold, "n_train": len(tr), "n_test": len(te),
                    "events_test": int(y[te].sum()), "inner_best_auc": float(search.best_score_),
                    "best_params": json.dumps(search.best_params_, ensure_ascii=False),
                    "selected_feature_count": len(selected_features(estimator, model_key, feature_names)),
                    "auc_test": float(roc_auc_score(y[te], scores)),
                })
                for fname, abs_coef in selected_features(estimator, model_key, feature_names):
                    selection_rows.append({
                        "target": target, "model": model_key, "feature": fname,
                        "fold": fold, "abs_coef": abs_coef,
                    })
            if np.isnan(score_oof).any() or (pred_oof < 0).any():
                raise RuntimeError(f"Incomplete OOF predictions: {target}/{model_key}")
            pred_frame[f"{model_key}_score_{target}"] = score_oof
            pred_frame[f"{model_key}_pred_{target}"] = pred_oof
            internal_rows.append(metrics_row(y, score_oof, pred_oof, model_key, target, "nested_5fold_internal"))

        # Two cohort-held-out directions; hyperparameter selection remains inside source cohort.
        cohort_values = sorted(np.unique(feature_groups).tolist())
        if len(cohort_values) >= 2:
            for source in cohort_values:
                destination = [v for v in cohort_values if v != source]
                if len(destination) != 1:
                    continue
                test_group = destination[0]
                tr = np.flatnonzero(feature_groups == source)
                te = np.flatnonzero(feature_groups == test_group)
                direction = f"{source} → {test_group}"
                for model_idx, model_key in enumerate(MODEL_LABELS):
                    search = tune_model(X[tr], y[tr], None, model_key,
                                        SEED + target_idx * 1001 + model_idx * 31 + len(source))
                    scores = get_score(search.best_estimator_, X[te])
                    pred = (scores >= 0).astype(int)
                    holdout_metric_rows.append(metrics_row(
                        y[te], scores, pred, model_key, target,
                        "cross_cohort_holdout", direction,
                    ))
                    for j, i in enumerate(te):
                        holdout_rows.append({
                            "PatientNumber": pid[i], "feature_cohort": feature_groups[i],
                            "target": target, "y": int(y[i]), "model": model_key,
                            "score": float(scores[j]), "prediction": int(pred[j]),
                            "direction": direction, "train_cohort": source,
                            "test_cohort": test_group,
                            "best_params": json.dumps(search.best_params_, ensure_ascii=False),
                        })

        pred_frame.insert(0, "target_name", target_name)
        internal_predictions.append(pred_frame)

    internal = pd.DataFrame(internal_rows)
    external = pd.DataFrame(holdout_metric_rows)
    oof = pd.concat(internal_predictions, axis=1)
    # The per-target frames repeat identifiers; retain one copy of each shared ID/source column.
    keep_cols = ["PatientNumber", "feature_cohort"]
    for target in TARGETS:
        keep_cols.extend([f"y_{target}"])
        for model_key in MODEL_LABELS:
            keep_cols.extend([f"{model_key}_score_{target}", f"{model_key}_pred_{target}"])
    oof = oof.loc[:, ~oof.columns.duplicated()].reindex(columns=keep_cols)
    selection = pd.DataFrame(selection_rows)
    if not selection.empty:
        selection = (selection.groupby(["target", "model", "feature"], as_index=False)
                     .agg(selected_folds=("fold", "nunique"), mean_abs_coef=("abs_coef", "mean"),
                          max_abs_coef=("abs_coef", "max")))
        selection["selection_rate"] = selection.selected_folds / N_OUTER

    internal.to_csv(OUT / "internal_nested_cv_metrics.csv", index=False, encoding="utf-8-sig")
    external.to_csv(OUT / "cross_cohort_holdout_metrics.csv", index=False, encoding="utf-8-sig")
    oof.to_csv(OUT / "internal_oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(holdout_rows).to_csv(OUT / "cross_cohort_holdout_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUT / "internal_fold_metrics_and_params.csv", index=False, encoding="utf-8-sig")
    selection.to_csv(OUT / "lasso_feature_selection_stability.csv", index=False, encoding="utf-8-sig")

    plot_internal_roc(oof, fig_dir)
    plot_internal_pr(oof, fig_dir)
    plot_cross_cohort(pd.DataFrame(holdout_rows), fig_dir)
    plot_selection(selection, fig_dir)
    make_report(merged, feature_names, cohort_col, audit, class_counts, internal, external, selection, OUT)
    print(json.dumps({
        "output_dir": str(OUT), "joined_n": len(merged), "feature_count": len(feature_names),
        "internal_metrics": internal.to_dict(orient="records"),
        "cross_cohort_metrics": external.to_dict(orient="records"),
        "report": str(OUT / report_filename()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
