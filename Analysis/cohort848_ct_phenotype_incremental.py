"""Nested-CV analysis of CT phenotypes for 180-day/1-year cohort848 events.

Run with the project's copd-radiomics Python environment. Inputs are the cohort
workbook and the existing PatientID-keyed combined radiomics table. All derived
artifacts are written below Analysis/cohort848_ct_phenotype_incremental/.
"""
from __future__ import annotations

import base64
import argparse
import json
import warnings
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import cohort848_dual_branch_loader as db_loader


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = Path(r"C:\Users\Administrator\Documents\cohort848.xlsx")
FEATURE_TABLE = Path(r"E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv")
OUT = Path(__file__).resolve().parent / "cohort848_ct_phenotype_incremental"
SEED = 848202611
N_OUTER = 5
N_INNER = 3
N_BOOT = 1000

_CJK_FONT = Path(r"C:\Windows\Fonts\msyh.ttc")
if _CJK_FONT.exists():
    font_manager.fontManager.addfont(str(_CJK_FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(_CJK_FONT)).get_name()
plt.rcParams["axes.unicode_minus"] = False

CLINICAL = {
    "年龄": "年龄",
    "性别_男": "男性",
    "__ever_smoking": "现在或既往吸烟",
    "hosp_count_pre1y": "既往1年住院次数",
    "CCI": "Charlson合并症指数",
    "合并症_冠心病IHD": "冠心病",
    "合并症_心力衰竭": "心力衰竭",
    "NTproBNP": "NT-proBNP",
    "CRP": "CRP",
    "嗜酸性粒细胞计数": "嗜酸性粒细胞计数",
}
PHENOTYPES = {
    "Parenchymal": [
        "IMG_Lung_LAA950_pct", "IMG_Lung_Perc15_HU", "IMG_Lung_Total_Volume_mm3",
        "Lobe_RUL_LAA950_pct",
    ],
    "Airway": [
        "IMG_Pi10", "IMG_WA_pct_gen3to6", "TD_slope_vs_gen", "mean_sibling_angle",
    ],
    "Vascular": [
        "IMG_PA_Ao_Diameter_Ratio", "IMG_Vessel_BV5_pct", "IMG_pruning_ratio_gen5",
        "IMG_Vessel_Fractal_Dim", "IMG_Vessel_Branching_Density_per_mm",
    ],
    "Cardiac": [
        "IMG_RV_LV_Volume_Ratio", "IMG_heart_ventricle_right__original_shape_Sphericity",
        "IMG_heart_atrium_left__original_shape_MeshVolume", "IMG_CAC_Volume_mm3",
    ],
}
PHENOTYPE_LABELS = {
    "Parenchymal": "肺实质破坏/过度充气",
    "Airway": "气道重塑",
    "Vascular": "肺血管修剪/肺动脉负荷",
    "Cardiac": "心腔负荷/冠脉钙化",
}
FEATURE_SETS: dict[str, list[str]] = {
    "Clinical": list(CLINICAL),
    **PHENOTYPES,
}
FEATURE_SETS["CT_all"] = [f for group in PHENOTYPES.values() for f in group]
FEATURE_SETS["Clinical+CT"] = FEATURE_SETS["Clinical"] + FEATURE_SETS["CT_all"]
KEY_FEATURE_SETS = ["Clinical", "CT_all", "Clinical+CT"]

MAIN_TARGETS = {
    "resp_180": ("180天呼吸事件", "time_to_first_resp", 180),
    "cardio_180": ("180天心血管事件", "time_to_first_cardio", 180),
    "resp_365": ("1年呼吸事件", "time_to_first_resp", 365),
    "cardio_365": ("1年心血管事件", "time_to_first_cardio", 365),
}
UNION_TARGETS = {"cp_180": "180天心肺事件并集", "cp_365": "1年心肺事件并集"}
MODEL_LABELS = {"lasso_logistic": "LASSO Logistic", "linear_svm": "Linear SVM"}


def normalize_id(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    try:
        z = float(s)
        if np.isfinite(z) and z.is_integer():
            return str(int(z))
    except (TypeError, ValueError):
        pass
    return s


def load_data(feature_source: str = "legacy", include_bar: bool = False) -> tuple[pd.DataFrame, dict]:
    if feature_source not in db_loader.FEATURE_SOURCE_CHOICES:
        raise ValueError(f"Unsupported feature_source={feature_source}; choose from {db_loader.FEATURE_SOURCE_CHOICES}")
    if not WORKBOOK.is_file():
        raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")
    if not FEATURE_TABLE.is_file():
        raise FileNotFoundError(f"Feature table not found: {FEATURE_TABLE}")
    cohort = pd.read_excel(WORKBOOK, sheet_name=0)
    pid_col = cohort.columns[0]
    cohort["__pid_key"] = cohort[pid_col].map(normalize_id)
    if cohort["__pid_key"].eq("").any() or cohort["__pid_key"].duplicated().any():
        raise ValueError("Workbook PID is blank or duplicated.")

    table = pd.read_csv(FEATURE_TABLE, low_memory=False)
    pid_feature = next((c for c in table.columns if str(c).lower() == "patientid"), None)
    if pid_feature is None:
        raise KeyError("PatientID is missing from the combined feature table.")
    table["__pid_key"] = table[pid_feature].map(normalize_id)
    wanted = ["cohort", "main_icd", "source_COPD_BCOS"] + [
        "Lobe_RUL_LAA950_pct", "TD_slope_vs_gen", "mean_sibling_angle"
    ]
    if "source_Patient_ID" in table.columns:
        wanted.append("source_Patient_ID")
    missing = [c for c in wanted if c not in table.columns]
    if missing:
        raise KeyError(f"Required feature-table columns are missing: {missing}")
    matched = table.loc[table["__pid_key"].isin(set(cohort["__pid_key"])), ["__pid_key"] + wanted].copy()
    if matched["__pid_key"].duplicated().any():
        raise ValueError("Matched PatientID records are not one-to-one in the feature table.")
    data = cohort.merge(matched, on="__pid_key", how="inner", validate="one_to_one")
    if len(data) != len(cohort):
        raise ValueError(f"Only {len(data)}/{len(cohort)} cohort patients matched to CT features.")

    # Reset feature sets cleanly before optional BAR expansion
    PHENOTYPES["Airway"] = ["IMG_Pi10", "IMG_WA_pct_gen3to6", "TD_slope_vs_gen", "mean_sibling_angle"]
    db_info = {"feature_source": "legacy"}
    if feature_source == "dual-branch-normalized":
        if "source_Patient_ID" not in data.columns:
            raise KeyError("source_Patient_ID is required in FEATURE_TABLE for dual-branch-normalized alignment.")
        pid_to_folder = dict(zip(data["__pid_key"].astype(str), data["source_Patient_ID"].astype(str)))
        data, db_info = db_loader.apply_dual_branch_normalized_To_phenotypes(
            data, pid_to_folder, pid_key_col="__pid_key"
        )
        if include_bar:
            PHENOTYPES["Airway"] = PHENOTYPES["Airway"] + ["BronchoArtery_Ratio"]
    FEATURE_SETS["Airway"] = list(PHENOTYPES["Airway"])
    FEATURE_SETS["CT_all"] = [f for group in PHENOTYPES.values() for f in group]
    FEATURE_SETS["Clinical+CT"] = FEATURE_SETS["Clinical"] + FEATURE_SETS["CT_all"]

    data["__ever_smoking"] = data[["吸烟_现在", "吸烟_既往"]].apply(
        pd.to_numeric, errors="coerce"
    ).max(axis=1, skipna=False)
    for feature in set(FEATURE_SETS["Clinical"] + FEATURE_SETS["CT_all"]):
        data[feature] = pd.to_numeric(data[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)

    # The supplied y labels are checked against observed first-event time. A missing
    # event time is kept as zero here, as in the workbook's existing labels.
    for key, ycol, time_col in [
        ("resp_365", "y_resp", "time_to_first_resp"),
        ("cardio_365", "y_cardio", "time_to_first_cardio"),
    ]:
        t = pd.to_numeric(data[time_col], errors="coerce")
        observed = (t.notna() & t.le(365)).astype(int)
        supplied = pd.to_numeric(data[ycol], errors="coerce")
        if supplied.isna().any() or not np.array_equal(supplied.to_numpy(dtype=int), observed.to_numpy()):
            raise ValueError(f"{ycol} does not match {time_col} <= 365 under missing-as-no-event coding.")

    targets = {}
    for key, (_label, time_col, days) in MAIN_TARGETS.items():
        t = pd.to_numeric(data[time_col], errors="coerce")
        targets[key] = (t.notna() & t.le(days)).astype(int).to_numpy()
    targets["cp_180"] = ((targets["resp_180"] == 1) | (targets["cardio_180"] == 1)).astype(int)
    targets["cp_365"] = ((targets["resp_365"] == 1) | (targets["cardio_365"] == 1)).astype(int)

    available = []
    source_map = {"Lobe_RUL_LAA950_pct": "merged radiomics table"}
    source_map.update({"TD_slope_vs_gen": "merged radiomics table", "mean_sibling_angle": "merged radiomics table"})
    if feature_source == "dual-branch-normalized":
        for col in db_loader.PHENOTYPE_NORM_MAP:
            source_map[col] = "1x1x1mm normalized CT (dual-branch)"
        for col in db_loader.PHENOTYPE_AQ_MAP:
            source_map[col] = "100% cycle-rescued AirQuant (k=0)"
        source_map["IMG_CAC_Volume_mm3"] = "continuous-HU CT branch (pre-25HU floor)"
    for set_name, features in FEATURE_SETS.items():
        for feature in features:
            if feature in CLINICAL:
                source = "cohort workbook"
            elif feature == "__ever_smoking":
                source = "derived from current/prior smoking fields"
            else:
                source = source_map.get(feature, "cohort workbook")
            available.append({
                "feature_set": set_name,
                "feature": feature,
                "display_name": CLINICAL.get(feature, feature),
                "source": source,
                "n_available": int(data[feature].notna().sum()),
                "missing_pct": float(data[feature].isna().mean()),
            })
    for feature, display in [
        ("BMI", "BMI（工作簿无此列）"),
        ("PNEU_total_consol_vol_cm3", "PNEU实变总容积"),
        ("PNEU_consol_weighted_HU", "PNEU加权实变HU"),
        ("PCT", "PCT"),
    ]:
        n_available = int(data[feature].notna().sum()) if feature in data.columns else 0
        available.append({"feature_set": "availability only", "feature": feature,
                          "display_name": display, "source": "cohort workbook",
                          "n_available": n_available, "missing_pct": 1 - n_available / len(data)})
    audit = {
        "workbook_rows": int(len(cohort)),
        "unique_pid": int(cohort["__pid_key"].nunique()),
        "feature_table_rows": int(len(table)),
        "matched_rows": int(len(data)),
        "source_n": data["cohort"].value_counts(dropna=False).to_dict(),
        "target_counts": {k: {"n": int(len(y)), "events": int(np.sum(y)), "non_events": int(len(y)-np.sum(y))} for k, y in targets.items()},
        "y365_matches_time": {"y_resp": int((targets["resp_365"] == pd.to_numeric(data["y_resp"], errors="coerce")).sum()),
                              "y_cardio": int((targets["cardio_365"] == pd.to_numeric(data["y_cardio"], errors="coerce")).sum())},
        "time_fields": {
            col: {"known": int(pd.to_numeric(data[col], errors="coerce").notna().sum()),
                  "missing": int(pd.to_numeric(data[col], errors="coerce").isna().sum())}
            for col in ["time_to_first_resp", "time_to_first_cardio", "time_to_first_cp"]
        },
        "patient_id_exported": False,
        "feature_source_info": db_info,
    }
    return data, {"targets": targets, "audit": audit, "availability": pd.DataFrame(available)}


def make_splits(y: np.ndarray, groups: np.ndarray | None, n_splits: int, seed: int):
    y = np.asarray(y, dtype=int)
    if groups is None:
        strata = y.astype(str)
    else:
        groups = np.asarray(groups).astype(str)
        strata = np.char.add(np.char.add(groups, "_"), y.astype(str))
    counts = pd.Series(strata).value_counts()
    k = min(n_splits, int(counts.min()))
    if k < 2:
        raise ValueError(f"Insufficient cases for stratified CV: {counts.to_dict()}")
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), strata))


def pipeline_and_grid(model_key: str):
    pre = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ]
    if model_key == "lasso_logistic":
        pre.append(("model", LogisticRegression(
            penalty="l1", solver="liblinear", class_weight=None, max_iter=10000, random_state=SEED,
        )))
        grid = {"model__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}
    elif model_key == "linear_svm":
        pre.append(("model", LinearSVC(
            class_weight="balanced", dual="auto", max_iter=30000, random_state=SEED,
        )))
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
    else:
        raise KeyError(model_key)
    return Pipeline(pre), grid


def tune_model(X, y, groups, model_key, seed):
    estimator, grid = pipeline_and_grid(model_key)
    splits = make_splits(y, groups, N_INNER, seed)
    search = GridSearchCV(
        estimator, grid, scoring="roc_auc", cv=splits, refit=True,
        n_jobs=1, error_score="raise", return_train_score=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(X, y)
    return search


def model_score(estimator, model_key, X):
    if model_key == "lasso_logistic":
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X).reshape(-1)


def bootstrap_auc(y, score, seed, n_boot=N_BOOT):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    point = float(roc_auc_score(y, score))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ix = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        vals[b] = roc_auc_score(y[ix], score[ix])
    return point, float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def basic_metrics(y, score, probability, seed):
    auc, low, high = bootstrap_auc(y, score, seed)
    row = {
        "n": int(len(y)), "events": int(np.sum(y)), "event_rate": float(np.mean(y)),
        "auc": auc, "auc_low": low, "auc_high": high,
        "average_precision": float(average_precision_score(y, score)),
    }
    if probability:
        row["brier"] = float(brier_score_loss(y, score))
        row["mean_predicted_risk"] = float(np.mean(score))
        row["observed_risk"] = float(np.mean(y))
    else:
        row["brier"] = np.nan
        row["mean_predicted_risk"] = np.nan
        row["observed_risk"] = float(np.mean(y))
    return row


def fit_nested(X, y, groups, model_key, seed, keep_coefficients=False):
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups).astype(str)
    outer = make_splits(y, groups, N_OUTER, seed)
    scores = np.full(len(y), np.nan)
    fold_rows, coef_rows = [], []
    for fold, (train, test) in enumerate(outer, start=1):
        search = tune_model(X.iloc[train], y[train], groups[train], model_key, seed + fold * 31)
        fitted = search.best_estimator_
        scores[test] = model_score(fitted, model_key, X.iloc[test])
        fold_rows.append({
            "fold": fold, "n_train": len(train), "n_test": len(test),
            "events_test": int(y[test].sum()), "inner_best_auc": float(search.best_score_),
            "best_params": json.dumps(search.best_params_),
            "auc_test": float(roc_auc_score(y[test], scores[test])),
        })
        if keep_coefficients and model_key == "lasso_logistic":
            coef = fitted.named_steps["model"].coef_.ravel()
            for name, value in zip(X.columns, coef):
                coef_rows.append({"fold": fold, "feature": name, "coefficient": float(value),
                                  "selected": bool(abs(value) > 1e-8)})
    if np.isnan(scores).any():
        raise RuntimeError("Nested CV failed to produce complete out-of-fold predictions.")
    return scores, pd.DataFrame(fold_rows), pd.DataFrame(coef_rows)


def fit_external(X_train, y_train, X_test, y_test, model_key, seed):
    search = tune_model(X_train, y_train, None, model_key, seed)
    score = model_score(search.best_estimator_, model_key, X_test)
    return score, search.best_params_, float(search.best_score_)


def delong_paired(y, score_a, score_b):
    """Paired DeLong comparison using case/control placement values."""
    y = np.asarray(y, dtype=int)
    scores = [np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)]
    case = np.flatnonzero(y == 1)
    control = np.flatnonzero(y == 0)
    placements_case, placements_control = [], []
    for s in scores:
        c = s[case][:, None]
        n = s[control][None, :]
        comp = (c > n).astype(float) + 0.5 * (c == n)
        placements_case.append(comp.mean(axis=1))
        placements_control.append(comp.mean(axis=0))
    aucs = [float(np.mean(v)) for v in placements_case]
    cov_case = np.cov(np.vstack(placements_case), ddof=1) / len(case)
    cov_control = np.cov(np.vstack(placements_control), ddof=1) / len(control)
    covariance = cov_case + cov_control
    delta = aucs[1] - aucs[0]
    var_delta = float(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    if var_delta <= 0:
        return delta, np.nan
    return delta, float(2 * norm.sf(abs(delta / np.sqrt(var_delta))))


def incremental_stats(y, p_base, p_full, seed, n_boot=N_BOOT):
    y = np.asarray(y, dtype=int)
    delta, p_delong = delong_paired(y, p_base, p_full)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    def nri_idi(ix):
        yy, a, b = y[ix], p_base[ix], p_full[ix]
        d = b - a
        ev, no = d[yy == 1], d[yy == 0]
        nri = (np.mean(ev > 0) - np.mean(ev < 0)) + (np.mean(no < 0) - np.mean(no > 0))
        idi = (np.mean(b[yy == 1]) - np.mean(b[yy == 0])) - (np.mean(a[yy == 1]) - np.mean(a[yy == 0]))
        return float(nri), float(idi)

    nri, idi = nri_idi(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boot_nri, boot_idi, boot_delta = [], [], []
    for _ in range(n_boot):
        ix = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        bnri, bidi = nri_idi(ix)
        boot_nri.append(bnri)
        boot_idi.append(bidi)
        boot_delta.append(roc_auc_score(y[ix], p_full[ix]) - roc_auc_score(y[ix], p_base[ix]))
    return {
        "delta_auc_full_minus_clinical": float(delta), "delong_p": p_delong,
        "delta_auc_boot_low": float(np.quantile(boot_delta, .025)),
        "delta_auc_boot_high": float(np.quantile(boot_delta, .975)),
        "continuous_nri": nri, "nri_low": float(np.quantile(boot_nri, .025)),
        "nri_high": float(np.quantile(boot_nri, .975)),
        "idi": idi, "idi_low": float(np.quantile(boot_idi, .025)),
        "idi_high": float(np.quantile(boot_idi, .975)),
    }


def decision_curve(y, probabilities, thresholds):
    y = np.asarray(y, dtype=int)
    prevalence = float(y.mean())
    rows = []
    for threshold in thresholds:
        predicted = probabilities >= threshold
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        nb_model = tp / len(y) - fp / len(y) * threshold / (1 - threshold)
        nb_all = prevalence - (1 - prevalence) * threshold / (1 - threshold)
        rows.extend([
            {"threshold": threshold, "strategy": "Model", "net_benefit": nb_model},
            {"threshold": threshold, "strategy": "Treat all", "net_benefit": nb_all},
            {"threshold": threshold, "strategy": "Treat none", "net_benefit": 0.0},
        ])
    return rows


def save_roc_plot(oof: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    chosen = ["Clinical", "CT_all", "Clinical+CT"]
    for ax, target in zip(axes.flat, MAIN_TARGETS):
        sub = oof[(oof.target == target) & (oof.model == "lasso_logistic") & (oof.feature_set.isin(chosen))]
        for name in chosen:
            row = sub[sub.feature_set == name]
            y, score = row.y.to_numpy(int), row.score.to_numpy(float)
            fpr, tpr, _ = roc_curve(y, score)
            ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC {roc_auc_score(y, score):.3f})")
        # The separate-axis SVM comparison is presented as decision scores.
        svm = oof[(oof.target == target) & (oof.model == "linear_svm") & oof.feature_set.isin(chosen)]
        for name in chosen:
            row = svm[svm.feature_set == name]
            if len(row):
                fpr, tpr, _ = roc_curve(row.y.to_numpy(int), row.score.to_numpy(float))
                ax.plot(fpr, tpr, lw=1.3, ls="--", label=f"SVM {name} (AUC {roc_auc_score(row.y, row.score):.3f})")
        ax.plot([0, 1], [0, 1], color="gray", ls=":")
        ax.set(title=MAIN_TARGETS[target][0], xlabel="1 - specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc_internal_oof.png", dpi=170)
    plt.close(fig)


def save_dca_plot(dca: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, target in zip(axes.flat, MAIN_TARGETS):
        sub = dca[dca.target == target]
        for feature_set, part in sub.groupby("feature_set"):
            model = part[part.strategy == "Model"]
            ax.plot(model.threshold, model.net_benefit, label=feature_set, lw=2)
        for strategy in ["Treat all", "Treat none"]:
            part = sub[sub.strategy == strategy].drop_duplicates("threshold")
            ax.plot(part.threshold, part.net_benefit, label=strategy, lw=1.4, ls="--")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(title=MAIN_TARGETS[target][0], xlabel="Risk threshold", ylabel="Net benefit")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "decision_curves.png", dpi=170)
    plt.close(fig)


def save_calibration_plot(oof: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, target in zip(axes.flat, MAIN_TARGETS):
        part = oof[(oof.target == target) & (oof.model == "lasso_logistic") &
                   (oof.feature_set.isin(["Clinical", "Clinical+CT"]))]
        for feature_set, sub in part.groupby("feature_set"):
            observed, predicted = calibration_curve(
                sub.y.to_numpy(int), sub.score.to_numpy(float), n_bins=6, strategy="quantile"
            )
            ax.plot(predicted, observed, marker="o", lw=1.8, label=feature_set)
        ax.plot([0, 1], [0, 1], color="gray", ls=":", label="Ideal")
        ax.set(title=MAIN_TARGETS[target][0], xlabel="Mean predicted risk", ylabel="Observed event rate",
               xlim=(0, min(1.0, max(.2, float(part.score.max()) * 1.05))),
               ylim=(0, min(1.0, max(.2, float(part.y.mean()) * 2.2))))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "calibration_internal_oof.png", dpi=170)
    plt.close(fig)


def save_auc_heatmap(metrics: pd.DataFrame, out: Path):
    table = metrics[(metrics.model == "lasso_logistic") & metrics.target.isin(MAIN_TARGETS)]
    piv = table.pivot(index="target", columns="feature_set", values="auc")
    order = ["Clinical", "Parenchymal", "Airway", "Vascular", "Cardiac", "CT_all", "Clinical+CT"]
    piv = piv.reindex(index=list(MAIN_TARGETS), columns=order)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    im = ax.imshow(piv.values, vmin=.35, vmax=.75, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)), piv.columns, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(piv.index)), [MAIN_TARGETS[t][0] for t in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            value = piv.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if value < .69 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="OOF AUC")
    fig.tight_layout()
    fig.savefig(out / "auc_feature_set_heatmap.png", dpi=170)
    plt.close(fig)


def save_availability(availability: pd.DataFrame, out: Path):
    a = availability.drop_duplicates("feature").sort_values("missing_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, .27 * len(a))))
    ax.barh(a.display_name, a.missing_pct * 100, color="#3973ac")
    ax.set(xlabel="Missing (%)", title="Candidate predictor availability (n=848)")
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(out / "predictor_missingness.png", dpi=170)
    plt.close(fig)


def embed_image(path: Path, alt: str) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{alt}" src="data:image/png;base64,{encoded}">'


def html_table(frame: pd.DataFrame, digits=3) -> str:
    if frame.empty:
        return "<p>无可展示记录。</p>"
    show = frame.copy()
    for col in show.select_dtypes(include="number"):
        show[col] = show[col].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    return show.to_html(index=False, escape=True, border=0, classes="data")


def build_report(out: Path, data: pd.DataFrame, audit: dict, metrics: pd.DataFrame,
                 external: pd.DataFrame, incremental: pd.DataFrame, consistency: pd.DataFrame,
                 construct: pd.DataFrame, coefficients: pd.DataFrame, availability: pd.DataFrame,
                 missing_time: pd.DataFrame):
    clinical_full = incremental.copy()
    met_view = metrics[["target", "model", "feature_set", "n", "events", "event_rate", "auc", "auc_low", "auc_high", "average_precision", "brier", "mean_predicted_risk", "observed_risk"]].copy()
    ext_view = external[["target", "direction", "model", "feature_set", "n", "events", "auc", "auc_low", "auc_high", "brier"]].copy()
    con_view = construct[["target", "direction", "model", "n", "events", "auc", "auc_low", "auc_high"]].copy() if len(construct) else construct
    resp_ext = external[(external.target == "resp_365") & (external.model == "lasso_logistic") &
                        (external.feature_set.isin(["Clinical", "Clinical+CT"]))]
    ext_comparisons = []
    for direction, block in resp_ext.groupby("direction"):
        by_set = block.set_index("feature_set")
        if {"Clinical", "Clinical+CT"}.issubset(by_set.index):
            ext_comparisons.append(
                f"{direction}：{by_set.loc['Clinical','auc']:.3f} → {by_set.loc['Clinical+CT','auc']:.3f}"
            )
    resp_inc = incremental[incremental.target == "resp_365"].iloc[0]
    ext_summary = "；".join(ext_comparisons)
    coef_view = coefficients[coefficients.feature_set.eq("Clinical+CT")].copy()
    if len(coef_view):
        coef_view["direction_consistency"] = (
            coef_view.mean_coefficient.abs() / coef_view.mean_abs_coefficient.replace(0, np.nan)
        ).fillna(0.0)
        coef_view["display_feature"] = coef_view.feature.map(lambda f: CLINICAL.get(f, f))
        coef_view = coef_view.sort_values(["target", "selection_rate", "mean_abs_coefficient"], ascending=[True, False, False])
        coef_view = coef_view[["target", "display_feature", "selected_folds", "selection_rate", "mean_coefficient", "mean_abs_coefficient", "direction_consistency"]]

    key_direction_features = {
        "IMG_Lung_LAA950_pct": "全肺 LAA950",
        "Lobe_RUL_LAA950_pct": "右上叶 LAA950",
        "IMG_Lung_Perc15_HU": "全肺 Perc15_HU",
        "IMG_Lung_Total_Volume_mm3": "肺总容积",
        "IMG_heart_atrium_left__original_shape_MeshVolume": "左房 MeshVolume",
        "IMG_RV_LV_Volume_Ratio": "RV/LV 容积比",
        "IMG_CAC_Volume_mm3": "冠脉钙化体积",
        "IMG_PA_Ao_Diameter_Ratio": "肺动脉/主动脉直径比",
        "TD_slope_vs_gen": "AirQuant TD slope",
    }
    direction_rows = []
    for feature, display in key_direction_features.items():
        row = {"预设 CT 指标": display}
        for target in MAIN_TARGETS:
            match = coefficients[(coefficients.target == target) &
                                 (coefficients.feature_set == "Clinical+CT") &
                                 (coefficients.feature == feature)]
            if match.empty:
                row[MAIN_TARGETS[target][0]] = "未进入"
            else:
                m = match.iloc[0]
                coefficient = float(m.mean_coefficient)
                ratio = abs(coefficient) / float(m.mean_abs_coefficient) if m.mean_abs_coefficient else 0.0
                row[MAIN_TARGETS[target][0]] = f"{coefficient:+.3f}; {int(m.selected_folds)}/5折; 稳定度{ratio:.2f}"
        direction_rows.append(row)
    direction_table = pd.DataFrame(direction_rows)
    direction_table.to_csv(out / "axis_specific_ct_coefficient_directions.csv", index=False, encoding="utf-8-sig")

    sources = ", ".join(f"{k}: {v}" for k, v in audit["source_n"].items())
    events_table = pd.DataFrame([
        {"结局": MAIN_TARGETS[k][0], "N": audit["target_counts"][k]["n"], "事件": audit["target_counts"][k]["events"],
         "未记录事件": audit["target_counts"][k]["non_events"], "事件率": audit["target_counts"][k]["events"] / audit["target_counts"][k]["n"]}
        for k in MAIN_TARGETS
    ])
    cand = availability.drop_duplicates("feature")[["display_name", "source", "n_available", "missing_pct"]].copy()
    cand["missing_pct"] *= 100
    cand = cand.rename(columns={"display_name": "指标", "source": "来源", "n_available": "非缺失N", "missing_pct": "缺失%"})
    html = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>cohort848 CT表型增量预测分析</title>
    <style>body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1240px;margin:32px auto;padding:0 24px;color:#202a34;line-height:1.55}}h1,h2,h3{{color:#173b5e}}.note{{background:#fff5da;border-left:5px solid #d89b13;padding:12px 16px;margin:14px 0}}.blue{{background:#eef6fc;border-left:5px solid #3973ac;padding:12px 16px;margin:14px 0}}table.data{{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0 24px}}table.data th,table.data td{{border:1px solid #d9e1e8;padding:6px 8px;text-align:left}}table.data th{{background:#edf3f8;position:sticky;top:0}}img{{max-width:100%;height:auto;border:1px solid #e5e9ed;margin:8px 0 20px}}code{{background:#f3f5f7;padding:2px 4px}}.small{{color:#536474;font-size:13px}}</style></head><body>
    <h1>cohort848：分轴结局与 CT 表型增量价值</h1>
    <p>分析代码：<code>Analysis/cohort848_ct_phenotype_incremental.py</code>。本报告使用固定 180 天和 1 年结局，以呼吸与心血管事件分轴建模；心肺并集只作为决策层检查。队列 N={len(data)}，来源分布：{sources}。</p>
    <div class="note"><b>时间窗解释限制：</b>病例的事件时间只在发生过事件的人群中有值；其余患者时间为空，且工作簿没有随访截止日/删失时间。现有 1 年标签与“时间≤365天、空值记为0”一致，180天标签也按相同规则推导。时间缺失情况如下：{html_table(missing_time)} 非事件对照是否完整观察到对应时间窗未知；以下结果均为现有标签定义下的探索性分类，不是已验证的前瞻风险模型。</div>
    <div class="note"><b>时间锚点限制：</b>本数据没有可核对的 CT/index 日期、事件日期和化验采样日期。报告假设 time_to_first_* 以 CT/index 为起点；若不成立，或 NT-proBNP/CRP/嗜酸细胞采自事件之后，预测分析存在时间泄漏。</div>
    <h2>1. 结局分布</h2>{html_table(events_table)}
    <p>既往完整随访事件字段仍显示呼吸和心血管事件重叠。组合风险 <code>1-(1-P_resp)(1-P_cardio)</code> 隐含条件独立；本分析把它与直接预测并集的结果作为探索性核对，不把它预设为已校准的个体风险。</p>
    {html_table(consistency)}
    <h2>2. 特征层级与数据可用性</h2>
    <p>主 CT 层共 {len(FEATURE_SETS['CT_all'])} 个预先指定指标：肺实质 {len(PHENOTYPES['Parenchymal'])}、气道 {len(PHENOTYPES['Airway'])}、肺血管 {len(PHENOTYPES['Vascular'])}、心腔/冠脉 {len(PHENOTYPES['Cardiac'])}。未做全队列数千纹理特征筛选；LASSO 的缺失填补、标准化、特征收缩和参数调优均在每个训练折内完成。</p>
    <p>候选临床基线包含年龄、性别、吸烟、既往1年住院次数、CCI、冠心病、心衰、NT-proBNP、CRP 和嗜酸性粒细胞。BMI 与 PCT 不在该工作簿中。PNEU 实变量仅 439/848 有值，PNEU 加权 HU 仅 294/848 有值，故未将其插补后混入主 CT 分析；否则缺失模式可能携带来源/采集流程信息。应先补齐并确认其测量时点，再作为独立敏感性分析。</p>
    {embed_image(out / 'predictor_missingness.png','候选变量缺失率')}{html_table(cand)}
    <h2>3. 内部嵌套交叉验证</h2>
    <p>内部验证采用按来源×标签分层的 5 折外层交叉验证，内层 3 折以 ROC-AUC 调参。主模型为不加类别权重的 LASSO Logistic，以保留可解释风险概率；线性 SVM（类别权重平衡）作 AUC 判别敏感性分析。每个特征集合都独立拟合：临床、四个 CT 轴、CT 全层、临床+CT。AUC 95% CI 由 OOF 预测分层 bootstrap 得到；该区间没有完全涵盖模型训练不确定性。</p>
    {embed_image(out / 'auc_feature_set_heatmap.png','各预测因子集合的OOF AUC热图')}{html_table(met_view)}
    {embed_image(out / 'roc_internal_oof.png','主要模型内部OOF ROC曲线')}
    <h2>4. 临床基线加入 CT 的增量检查</h2>
    <p>同一组外层折的临床模型与临床+CT 模型配对比较。DeLong 检验比较 pooled OOF ROC AUC；该近似检验没有计入不同折训练集重叠造成的相关性，p 值仅作探索，不能当作独立验证的确认性推断。连续 NRI/IDI 的区间由固定 OOF 预测的分层 bootstrap 计算，也没有完整传播模型重训不确定性。NRI 对微小概率方向变化敏感，应与 ΔAUC、校准和净获益共同解释；不以单个 NRI>0 作为临床价值证据。</p>
    <p><b>本轮呼吸轴观察：</b>1年呼吸事件的内部 ΔAUC={resp_inc.delta_auc_full_minus_clinical:.3f}（OOF DeLong p={resp_inc.delong_p:.3f}，OOF bootstrap 95%CI {resp_inc.delta_auc_boot_low:.3f}–{resp_inc.delta_auc_boot_high:.3f}）；跨来源临床→临床+CT AUC 为 {ext_summary}。内部增益值得后续验证，但留出来源的点估计仍约0.54–0.58，不能据内部 p 值认定具临床效用。</p>
    {html_table(clinical_full)}
    <h3>校准与决策曲线</h3><p>LASSO Logistic 内部 OOF 概率的均值与观察事件率、Brier 分数列于上表；校准图按预测概率分箱，样本少的心血管结局仅作描述。决策曲线基于内部 OOF 概率，与“全部干预/均不干预”比较。阈值区间是绘图范围，不代表临床已认可的处置阈值。</p>{embed_image(out / 'calibration_internal_oof.png','临床与临床加CT模型的校准图')}{embed_image(out / 'decision_curves.png','内部OOF决策曲线')}
    <h2>5. 跨来源留一验证</h2>
    <p>分别在 2026-02 训练、2026-05 测试，以及反向训练/测试。该设计检验扫描/队列来源的可迁移性，但两批数据并非已证实的不同医院外部队列。</p>{html_table(ext_view)}
    <h2>6. ICD/支扩表型构念效度检查</h2>
    <p>在同一 matched cohort 上，以 CT 全层单独预测 J44.0 vs J44.9（只保留这两类 ICD）及医生来源标签 COPD_BCOS（排除标签缺失）；仍使用嵌套 CV 和双向来源留出。它只检查 CT 表型是否能复现既往诊断相关结构差异，不能证明事件预测有效，也不能将旧队列 AUC 与本轮数字直接等同。</p>{html_table(con_view)}
    <p class="small">项目既往报告中，J44.0 vs J44.9 在一个来源留出方向曾报告 AUC≈0.624；COPD_BCOS 的 radTop100+aqTop20 曾报告约 0.603/0.693。旧分析样本、特征和调参流程与本轮不同，仅作背景参照。</p>
    <h2>7. LASSO 特征方向与稳定性</h2>
    <p>预设 CT 指标在呼吸/心血管轴间的系数方向如下。系数基于各训练折内标准化数据；“稳定度”是平均系数绝对值/平均绝对系数，接近1表示折间符号较一致。初步可见 Perc15_HU、右上叶 LAA950、CAC 体积在两个 1 年结局中的方向不同；这与分轴建模的动机相符，但不证明机制，也可能受小样本和共线性影响。</p>{html_table(direction_table)}
    <p>完整临床+CT 模型中各变量的非零系数频率与平均系数如下。符号不应解释为因果作用；低选择频率或低方向稳定度提示共线性/样本扰动仍明显。</p>{html_table(coef_view)}
    <h2>8. 解释与下一步</h2>
    <ul><li>Resp 与 cardio 分轴建模避免把不同病理方向强行压进单一线性系数；但 cardio 事件仅 20 例（180天）和 31 例（1年），其拟合、外部 AUC、NRI/IDI 都高度不稳定。</li><li>跨来源结果与内部 OOF 结果同时看；如果某一来源外验下降，先排查事件率、CT 重建/量纲、缺失模式和临床采样时点，再判断是否存在真实生物学异质性。</li><li>现有数据不足以确认预测时间窗、非事件随访完整性和临床基线测量时序。正式预测研究应补充 index date、事件日期、末次随访/删失日期，并先冻结变量定义。</li><li>仅当 CT 加入后在独立时间/医院队列保持校准、AUC 增益和阈值相关净获益，才讨论临床应用；本轮是探索性模型比较。</li></ul>
    <h2>方法参考</h2><ul><li><a href="https://www.bmj.com/content/385/bmj-2023-078378">TRIPOD+AI：预测模型开发与评估报告规范</a></li><li><a href="https://pubmed.ncbi.nlm.nih.gov/3203132/">DeLong 等：相关 ROC 曲线 AUC 比较</a></li><li><a href="https://pubmed.ncbi.nlm.nih.gov/17569110/">Pencina 等：新增预测因子的 AUC、NRI 与 IDI 评估</a></li><li><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC2577036/">Vickers &amp; Elkin：决策曲线与净获益</a></li></ul>
    <p class="small">自动生成。AUC、NRI/IDI、DCA 均用于研究性比较，不构成临床决策阈值或患者级建议。</p></body></html>'''
    (out / "cohort848_ct_phenotype_incremental_report.html").write_text(html, encoding="utf-8")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Regenerate plots and HTML from saved CSV results without refitting.")
    parser.add_argument("--feature-source", choices=db_loader.FEATURE_SOURCE_CHOICES, default="legacy",
                        help="CT feature backend: 'legacy' (workbook/unnormalized) or 'dual-branch-normalized' (1x1x1mm normalized + continuous-HU CAC + 100%% rescued AirQuant).")
    parser.add_argument("--include-bar", action="store_true", help="Include rescued BronchoArtery_Ratio (CT_18) when using --feature-source dual-branch-normalized.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom output directory.")
    args = parser.parse_args()
    if args.out_dir is not None:
        OUT = args.out_dir
    elif args.feature_source != "legacy":
        suffix = "_dual_branch_normalized_bar" if args.include_bar else "_dual_branch_normalized"
        OUT = OUT.with_name(OUT.name + suffix)
    OUT.mkdir(parents=True, exist_ok=True)
    data, loaded = load_data(feature_source=args.feature_source, include_bar=args.include_bar)
    if args.report_only:
        audit = loaded["audit"]
        availability = pd.read_csv(OUT / "predictor_availability.csv")
        metrics = pd.read_csv(OUT / "internal_nested_cv_metrics.csv")
        oof = pd.read_csv(OUT / "internal_oof_predictions.csv")
        external = pd.read_csv(OUT / "cross_source_holdout_metrics.csv")
        incremental = pd.read_csv(OUT / "clinical_ct_incremental_statistics.csv")
        consistency = pd.read_csv(OUT / "event_overlap_and_horizon_audit.csv")
        dca = pd.read_csv(OUT / "decision_curve_data.csv")
        construct = pd.read_csv(OUT / "construct_validity_metrics.csv")
        missing_time = pd.read_csv(OUT / "event_time_missingness.csv")
        coefficients = pd.read_csv(OUT / "lasso_feature_stability.csv")
        save_roc_plot(oof[oof.target.isin(MAIN_TARGETS)], OUT)
        save_dca_plot(dca, OUT)
        save_calibration_plot(oof[oof.target.isin(MAIN_TARGETS)], OUT)
        save_auc_heatmap(metrics, OUT)
        save_availability(availability, OUT)
        build_report(OUT, data, audit, metrics, external, incremental, consistency,
                     construct, coefficients, availability, missing_time)
        print(f"Report regenerated: {OUT / 'cohort848_ct_phenotype_incremental_report.html'}")
        return
    targets = loaded["targets"]
    groups = data["cohort"].astype(str).to_numpy()
    audit = loaded["audit"]
    availability = loaded["availability"]
    availability.to_csv(OUT / "predictor_availability.csv", index=False, encoding="utf-8-sig")

    # Follow-up and outcome overlap audit.
    consistency_rows = []
    for days, rkey, ckey, cpkey in [
        (180, "resp_180", "cardio_180", "cp_180"),
        (365, "resp_365", "cardio_365", "cp_365"),
    ]:
        r, c = targets[rkey], targets[ckey]
        overlap = int(np.sum((r == 1) & (c == 1)))
        consistency_rows.append({
            "horizon_days": days, "resp_events": int(r.sum()), "cardio_events": int(c.sum()),
            "both": overlap, "union": int(targets[cpkey].sum()),
            "overlap_if_independent_expected": float(r.mean() * c.mean() * len(r)),
        })
    consistency = pd.DataFrame(consistency_rows)
    consistency.to_csv(OUT / "event_overlap_and_horizon_audit.csv", index=False, encoding="utf-8-sig")
    missing_time_rows = []
    for event_col, time_col, label in [
        ("resp_event", "time_to_first_resp", "呼吸事件"),
        ("cardio_event", "time_to_first_cardio", "心血管事件"),
        ("any_cp_event", "time_to_first_cp", "心肺事件并集"),
    ]:
        times = pd.to_numeric(data[time_col], errors="coerce")
        event = pd.to_numeric(data[event_col], errors="coerce")
        missing_time_rows.append({
            "事件类型": label, "全期事件病例": int(event.sum()),
            "事件时间已知": int(times.notna().sum()),
            "事件时间缺失": int(times.isna().sum()),
            "时间缺失且标记无事件": int((times.isna() & event.eq(0)).sum()),
        })
    missing_time = pd.DataFrame(missing_time_rows)
    missing_time.to_csv(OUT / "event_time_missingness.csv", index=False, encoding="utf-8-sig")
    (OUT / "analysis_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # Internal nested CV for the four axis endpoints and two union comparators.
    oof_rows, metric_rows, fold_rows, coef_rows = [], [], [], []
    target_display = {k: v[0] for k, v in MAIN_TARGETS.items()} | UNION_TARGETS
    for target_i, target in enumerate(list(MAIN_TARGETS) + list(UNION_TARGETS)):
        print(f"[internal CV] {target_display[target]} ({target_i + 1}/{len(MAIN_TARGETS) + len(UNION_TARGETS)})", flush=True)
        y = targets[target]
        sets = FEATURE_SETS if target in MAIN_TARGETS else {"Clinical+CT": FEATURE_SETS["Clinical+CT"]}
        for set_i, (set_name, features) in enumerate(sets.items()):
            X = data[features]
            model_keys = ["lasso_logistic", "linear_svm"] if set_name in KEY_FEATURE_SETS else ["lasso_logistic"]
            for model_i, model_key in enumerate(model_keys):
                seed = SEED + target_i * 1009 + set_i * 71 + model_i * 17
                score, folds, coefs = fit_nested(
                    X, y, groups, model_key, seed,
                    keep_coefficients=(model_key == "lasso_logistic" and set_name == "Clinical+CT"),
                )
                is_prob = model_key == "lasso_logistic"
                result = basic_metrics(y, score, is_prob, seed + 809)
                metric_rows.append({
                    "target": target, "target_name": target_display[target], "model": model_key,
                    "model_name": MODEL_LABELS[model_key], "feature_set": set_name,
                    "feature_count": len(features), **result,
                })
                folds["target"] = target
                folds["model"] = model_key
                folds["feature_set"] = set_name
                fold_rows.extend(folds.to_dict("records"))
                if len(coefs):
                    coefs["target"] = target
                    coefs["feature_set"] = set_name
                    coef_rows.extend(coefs.to_dict("records"))
                for i, value in enumerate(score):
                    oof_rows.append({
                        "patient_index": i + 1, "cohort": groups[i], "target": target,
                        "target_name": target_display[target], "y": int(y[i]),
                        "model": model_key, "feature_set": set_name,
                        "score": float(value), "is_probability": is_prob,
                    })

    oof = pd.DataFrame(oof_rows)
    metrics = pd.DataFrame(metric_rows)
    folds = pd.DataFrame(fold_rows)
    coefs = pd.DataFrame(coef_rows)
    oof.to_csv(OUT / "internal_oof_predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "internal_nested_cv_metrics.csv", index=False, encoding="utf-8-sig")
    folds.to_csv(OUT / "internal_fold_metrics_and_params.csv", index=False, encoding="utf-8-sig")

    # Paired increment statistics and DCA for clinical baseline vs full model.
    incremental_rows, dca_rows = [], []
    for target in MAIN_TARGETS:
        base = oof[(oof.target == target) & (oof.model == "lasso_logistic") & (oof.feature_set == "Clinical")].sort_values("patient_index")
        full = oof[(oof.target == target) & (oof.model == "lasso_logistic") & (oof.feature_set == "Clinical+CT")].sort_values("patient_index")
        y = base.y.to_numpy(int)
        stat = incremental_stats(y, base.score.to_numpy(float), full.score.to_numpy(float), SEED + sum(map(ord, target)))
        incremental_rows.append({"target": target, "target_name": MAIN_TARGETS[target][0], **stat})
        prevalence = float(y.mean())
        hi = min(.50, max(.10, 2.0 * prevalence)) if prevalence > .08 else min(.15, max(.03, 3.0 * prevalence))
        lo = max(.002, min(.01, prevalence / 5))
        thresholds = np.linspace(lo, hi, 50)
        for feature_set, pred in [("Clinical", base.score.to_numpy(float)), ("Clinical+CT", full.score.to_numpy(float))]:
            for row in decision_curve(y, pred, thresholds):
                row.update({"target": target, "target_name": MAIN_TARGETS[target][0], "feature_set": feature_set})
                dca_rows.append(row)
    incremental = pd.DataFrame(incremental_rows)
    dca = pd.DataFrame(dca_rows)
    incremental.to_csv(OUT / "clinical_ct_incremental_statistics.csv", index=False, encoding="utf-8-sig")
    dca.to_csv(OUT / "decision_curve_data.csv", index=False, encoding="utf-8-sig")

    # Cross-source held-out evaluation for the three primary model blocks.
    external_rows, external_prediction_rows = [], []
    cohort_values = sorted(np.unique(groups).tolist())
    for target_i, target in enumerate(MAIN_TARGETS):
        print(f"[cross-source] {MAIN_TARGETS[target][0]} ({target_i + 1}/{len(MAIN_TARGETS)})", flush=True)
        y = targets[target]
        for source in cohort_values:
            dest = [v for v in cohort_values if v != source]
            if len(dest) != 1:
                continue
            test_group = dest[0]
            tr, te = np.flatnonzero(groups == source), np.flatnonzero(groups == test_group)
            for set_i, set_name in enumerate(KEY_FEATURE_SETS):
                features = FEATURE_SETS[set_name]
                for model_i, model_key in enumerate(["lasso_logistic", "linear_svm"]):
                    seed = SEED + 50000 + target_i * 1001 + set_i * 37 + model_i * 11 + len(source)
                    score, params, inner_auc = fit_external(
                        data.iloc[tr][features], y[tr], data.iloc[te][features], y[te], model_key, seed,
                    )
                    result = basic_metrics(y[te], score, model_key == "lasso_logistic", seed + 2)
                    external_rows.append({
                        "target": target, "target_name": MAIN_TARGETS[target][0],
                        "direction": f"{source} -> {test_group}", "train_cohort": source,
                        "test_cohort": test_group, "model": model_key, "model_name": MODEL_LABELS[model_key],
                        "feature_set": set_name, "inner_cv_auc": inner_auc,
                        "best_params": json.dumps(params), **result,
                    })
                    for j, i in enumerate(te):
                        external_prediction_rows.append({
                            "patient_index": int(i + 1), "cohort": groups[i], "target": target,
                            "model": model_key, "feature_set": set_name,
                            "y": int(y[i]), "score": float(score[j]),
                            "direction": f"{source} -> {test_group}",
                        })
    external = pd.DataFrame(external_rows)
    external_predictions = pd.DataFrame(external_prediction_rows)
    external.to_csv(OUT / "cross_source_holdout_metrics.csv", index=False, encoding="utf-8-sig")
    external_predictions.to_csv(OUT / "cross_source_holdout_predictions.csv", index=False, encoding="utf-8-sig")

    # Construct-validity checks: existing diagnostic labels, CT-only, same validation design.
    construct_rows, construct_pred_rows = [], []
    icd = data["main_icd"].fillna("").astype(str)
    j440, j449 = icd.str.startswith("J44.0"), icd.str.startswith("J44.9")
    tasks = []
    ix = np.flatnonzero(j440 | j449)
    tasks.append(("J44.0_vs_J44.9", np.where(j440.iloc[ix], 1, 0), ix))
    bcos = pd.to_numeric(data["source_COPD_BCOS"], errors="coerce")
    ix = np.flatnonzero(bcos.isin([0, 1]))
    tasks.append(("COPD_BCOS", bcos.iloc[ix].astype(int).to_numpy(), ix))
    ct_features = FEATURE_SETS["CT_all"]
    for task_i, (target, y, ix) in enumerate(tasks):
        print(f"[construct validity] {target} ({task_i + 1}/{len(tasks)})", flush=True)
        gr = groups[ix]
        for model_i, model_key in enumerate(["lasso_logistic", "linear_svm"]):
            score, fold, _ = fit_nested(
                data.iloc[ix][ct_features], y, gr, model_key,
                SEED + 70000 + task_i * 101 + model_i * 19,
            )
            row = basic_metrics(y, score, model_key == "lasso_logistic", SEED + 70100 + task_i * 71 + model_i)
            construct_rows.append({"target": target, "direction": "nested_5fold_internal", "model": model_key,
                                   "feature_set": "CT_all", **row})
            for i, sc in zip(ix, score):
                construct_pred_rows.append({"patient_index": int(i + 1), "cohort": groups[i], "target": target,
                                            "model": model_key, "y": int(y[np.where(ix == i)[0][0]]), "score": float(sc),
                                            "direction": "nested_5fold_internal"})
        for source in cohort_values:
            dest = [v for v in cohort_values if v != source]
            if len(dest) != 1:
                continue
            test_group = dest[0]
            tr_local = np.flatnonzero(gr == source)
            te_local = np.flatnonzero(gr == test_group)
            if len(tr_local) == 0 or len(te_local) == 0:
                continue
            for model_i, model_key in enumerate(["lasso_logistic", "linear_svm"]):
                seed = SEED + 80000 + task_i * 1001 + model_i * 23 + len(source)
                score, params, inner_auc = fit_external(
                    data.iloc[ix[tr_local]][ct_features], y[tr_local],
                    data.iloc[ix[te_local]][ct_features], y[te_local], model_key, seed,
                )
                result = basic_metrics(y[te_local], score, model_key == "lasso_logistic", seed + 1)
                construct_rows.append({"target": target, "direction": f"{source} -> {test_group}",
                                       "model": model_key, "feature_set": "CT_all", "inner_cv_auc": inner_auc,
                                       "best_params": json.dumps(params), **result})
                for j, local_i in enumerate(te_local):
                    construct_pred_rows.append({"patient_index": int(ix[local_i] + 1), "cohort": gr[local_i],
                                                "target": target, "model": model_key, "y": int(y[local_i]),
                                                "score": float(score[j]), "direction": f"{source} -> {test_group}"})
    construct = pd.DataFrame(construct_rows)
    construct.to_csv(OUT / "construct_validity_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(construct_pred_rows).to_csv(OUT / "construct_validity_predictions.csv", index=False, encoding="utf-8-sig")

    # Compare the independence formula against a directly trained union model.
    formula_rows = []
    for horizon, rkey, ckey, cpkey in [(180, "resp_180", "cardio_180", "cp_180"), (365, "resp_365", "cardio_365", "cp_365")]:
        resp = oof[(oof.target == rkey) & (oof.model == "lasso_logistic") & (oof.feature_set == "Clinical+CT")].sort_values("patient_index")
        cardio = oof[(oof.target == ckey) & (oof.model == "lasso_logistic") & (oof.feature_set == "Clinical+CT")].sort_values("patient_index")
        cp_direct = oof[(oof.target == cpkey) & (oof.model == "lasso_logistic") & (oof.feature_set == "Clinical+CT")].sort_values("patient_index")
        p_union = 1 - (1 - resp.score.to_numpy(float)) * (1 - cardio.score.to_numpy(float))
        y_union = targets[cpkey]
        for method, score in [("axis_independence_formula", p_union), ("direct_union_model", cp_direct.score.to_numpy(float))]:
            res = basic_metrics(y_union, score, True, SEED + horizon + (0 if method.startswith("axis") else 9))
            formula_rows.append({"horizon_days": horizon, "method": method, **res})
    formula_check = pd.DataFrame(formula_rows)
    formula_check.to_csv(OUT / "union_probability_formula_check.csv", index=False, encoding="utf-8-sig")
    consistency = consistency.merge(formula_check[["horizon_days", "method", "auc", "auc_low", "auc_high", "brier"]], on="horizon_days", how="left")

    coefficient_summary = pd.DataFrame()
    if len(coefs):
        coefficient_summary = (coefs.groupby(["target", "feature_set", "feature"], as_index=False)
                               .agg(selected_folds=("selected", "sum"), mean_coefficient=("coefficient", "mean"),
                                    mean_abs_coefficient=("coefficient", lambda s: float(np.mean(np.abs(s))))))
        coefficient_summary["selection_rate"] = coefficient_summary.selected_folds / N_OUTER
        coefficient_summary.to_csv(OUT / "lasso_feature_stability.csv", index=False, encoding="utf-8-sig")

    consistency.to_csv(OUT / "event_overlap_and_horizon_audit.csv", index=False, encoding="utf-8-sig")
    save_roc_plot(oof[oof.target.isin(MAIN_TARGETS)], OUT)
    save_dca_plot(dca, OUT)
    save_calibration_plot(oof[oof.target.isin(MAIN_TARGETS)], OUT)
    save_auc_heatmap(metrics, OUT)
    save_availability(availability, OUT)
    build_report(OUT, data, audit, metrics, external, incremental, consistency,
                 construct, coefficient_summary, availability, missing_time)
    key_metrics = metrics[(metrics.target.isin(MAIN_TARGETS)) &
                          (metrics.feature_set.isin(KEY_FEATURE_SETS)) &
                          (metrics.model == "lasso_logistic")]
    print(json.dumps({
        "output_dir": str(OUT),
        "report": str(OUT / "cohort848_ct_phenotype_incremental_report.html"),
        "matched_patients": len(data),
        "main_lasso_auc": key_metrics[["target", "feature_set", "events", "auc", "auc_low", "auc_high", "brier"]].round(3).to_dict("records"),
        "delta_auc": incremental[["target", "delta_auc_full_minus_clinical", "delong_p", "continuous_nri", "idi"]].round(3).to_dict("records"),
        "external_rows": len(external), "construct_validity_rows": len(construct),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
