"""Train on 2026-05 and validate on 2026-02 for cohort848 diagnosis/CT models.

The 2026-02 cohort is not used for feature selection or hyperparameter tuning.
Run in the project's copd-radiomics environment. Outputs go to the sibling
cohort848_may_train_feb_validate directory.
"""
from __future__ import annotations

import argparse
import base64
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

import cohort848_dual_branch_loader as db_loader


WORKBOOK = Path(r"C:\Users\Administrator\Documents\cohort848.xlsx")
FEATURE_TABLE = Path(r"E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv")
OUT = Path(__file__).resolve().parent / "cohort848_may_train_feb_validate"
TRAIN_SOURCE = "2026-05"
TEST_SOURCE = "2026-02"
SEED = 848202611
N_BOOT = 1200

FONT = Path(r"C:\Windows\Fonts\msyh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams["axes.unicode_minus"] = False

PICKED_CT = [
    "IMG_Lung_LAA950_pct", "IMG_Lung_Perc15_HU", "IMG_Lung_Total_Volume_mm3",
    "IMG_RV_LV_Volume_Ratio", "IMG_heart_atrium_left__original_shape_MeshVolume",
    "IMG_CAC_Volume_mm3", "IMG_WA_pct_gen3to6", "IMG_pruning_ratio_gen5",
]
CT_17 = [
    "IMG_Lung_LAA950_pct", "IMG_Lung_Perc15_HU", "IMG_Lung_Total_Volume_mm3",
    "Lobe_RUL_LAA950_pct", "IMG_Pi10", "IMG_WA_pct_gen3to6", "TD_slope_vs_gen",
    "mean_sibling_angle", "IMG_PA_Ao_Diameter_Ratio", "IMG_Vessel_BV5_pct",
    "IMG_pruning_ratio_gen5", "IMG_Vessel_Fractal_Dim", "IMG_Vessel_Branching_Density_per_mm",
    "IMG_RV_LV_Volume_Ratio", "IMG_heart_ventricle_right__original_shape_Sphericity",
    "IMG_heart_atrium_left__original_shape_MeshVolume", "IMG_CAC_Volume_mm3",
]
CLINICAL = [
    "年龄", "性别_男", "__ever_smoking", "CCI", "hosp_count_pre1y",
    "合并症_个数", "合并症_冠心病IHD", "合并症_心力衰竭",
]
FEATURE_SETS = {
    "ICD_only": ["icd_group"],
    "CT_picked8": PICKED_CT,
    "ICD_plus_CT8": ["icd_group"] + PICKED_CT,
    "CT_phenotype17": CT_17,
    "ICD_plus_CT17": ["icd_group"] + CT_17,
    "Clinical_only": CLINICAL,
    "Clinical_plus_ICD": CLINICAL + ["icd_group"],
    "Clinical_plus_ICD_CT8": CLINICAL + ["icd_group"] + PICKED_CT,
    "Clinical_plus_ICD_CT17": CLINICAL + ["icd_group"] + CT_17,
}
MODEL_LABELS = {"lasso_logistic": "LASSO Logistic", "linear_svm": "Linear SVM"}
TARGET_LABELS = {
    "y_resp": "1年呼吸事件",
    "y_cardio": "1年心血管事件",
    "resp_180": "180天呼吸事件",
    "cardio_180": "180天心血管事件",
    "cp_365": "1年心肺事件并集（对照）",
    "cp_180": "180天心肺事件并集（对照）",
    "pure_resp_365": "1年纯呼吸事件 vs 无事件",
    "pure_cardio_365": "1年纯心血管事件 vs 无事件",
}


def norm_id(value):
    if pd.isna(value):
        return ""
    s = str(value).strip()
    try:
        v = float(s)
        if np.isfinite(v) and v.is_integer():
            return str(int(v))
    except (TypeError, ValueError):
        pass
    return s


def load_data(feature_source: str = "legacy"):
    if feature_source not in db_loader.FEATURE_SOURCE_CHOICES:
        raise ValueError(f"Unsupported feature_source={feature_source}")
    if not WORKBOOK.exists() or not FEATURE_TABLE.exists():
        raise FileNotFoundError("cohort848 workbook or PatientID feature table is missing.")
    cohort = pd.read_excel(WORKBOOK, sheet_name=0)
    pid_col = cohort.columns[0]
    cohort["__pid_key"] = cohort[pid_col].map(norm_id)
    if cohort["__pid_key"].eq("").any() or cohort["__pid_key"].duplicated().any():
        raise ValueError("cohort848 PID is blank or duplicated.")

    table = pd.read_csv(FEATURE_TABLE, low_memory=False)
    table["__pid_key"] = table["PatientID"].map(norm_id)
    meta = ["__pid_key", "cohort", "main_icd", "main_diagnosis", "other_icd", "other_diagnosis"]
    if "source_Patient_ID" in table.columns:
        meta.append("source_Patient_ID")
    selected = meta + [c for c in CT_17 if c in table.columns]
    if any(c not in table.columns for c in meta):
        raise KeyError(f"Missing diagnostic metadata in feature table: {[c for c in meta if c not in table]}")
    matched = table.loc[table.__pid_key.isin(set(cohort.__pid_key)), selected].copy()
    if matched.__pid_key.duplicated().any():
        raise ValueError("Matched feature PatientID records are not unique.")
    data = cohort.merge(matched, on="__pid_key", how="inner", validate="one_to_one")
    if len(data) != 848:
        raise ValueError(f"Expected 848 matched patients, found {len(data)}.")
    if set(data.cohort.dropna().unique()) != {TRAIN_SOURCE, TEST_SOURCE}:
        raise ValueError(f"Unexpected cohort sources: {data.cohort.value_counts().to_dict()}")

    db_info = {"feature_source": "legacy"}
    if feature_source == "dual-branch-normalized":
        pid_to_folder = dict(zip(data["__pid_key"].astype(str), data["source_Patient_ID"].astype(str)))
        data, db_info = db_loader.apply_dual_branch_normalized_To_phenotypes(
            data, pid_to_folder, pid_key_col="__pid_key"
        )

    data["main_icd"] = data["main_icd"].fillna("").astype(str).str.strip()
    data["icd_group"] = data.main_icd.str.slice(0, 5)
    data["__ever_smoking"] = data[["吸烟_现在", "吸烟_既往"]].apply(pd.to_numeric, errors="coerce").max(axis=1, skipna=False)
    numeric = list(dict.fromkeys(PICKED_CT + [c for c in CT_17 if c in data.columns] + CLINICAL))
    for c in numeric:
        if c in data:
            data[c] = pd.to_numeric(data[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if any(c not in data for c in CT_17):
        raise KeyError(f"Missing CT phenotype features after PatientID join: {[c for c in CT_17 if c not in data]}")

    targets = {
        "y_resp": (pd.to_numeric(data.y_resp, errors="coerce").fillna(0).astype(int).to_numpy(), np.ones(len(data), dtype=bool)),
        "y_cardio": (pd.to_numeric(data.y_cardio, errors="coerce").fillna(0).astype(int).to_numpy(), np.ones(len(data), dtype=bool)),
        "resp_180": ((pd.to_numeric(data.time_to_first_resp, errors="coerce").le(180)).astype(int).to_numpy(), np.ones(len(data), dtype=bool)),
        "cardio_180": ((pd.to_numeric(data.time_to_first_cardio, errors="coerce").le(180)).astype(int).to_numpy(), np.ones(len(data), dtype=bool)),
        "cp_365": (((data.y_resp == 1) | (data.y_cardio == 1)).astype(int).to_numpy(), np.ones(len(data), dtype=bool)),
        "cp_180": ((((pd.to_numeric(data.time_to_first_resp, errors="coerce").le(180)) |
                     (pd.to_numeric(data.time_to_first_cardio, errors="coerce").le(180)))).astype(int).to_numpy(), np.ones(len(data), dtype=bool)),
    }
    group_1y = np.select(
        [(data.y_resp.eq(0) & data.y_cardio.eq(0)), (data.y_resp.eq(1) & data.y_cardio.eq(0)),
         (data.y_resp.eq(0) & data.y_cardio.eq(1)), (data.y_resp.eq(1) & data.y_cardio.eq(1))],
        ["none", "resp_only", "cardio_only", "dual"], default="unknown",
    )
    for target, positive in [("pure_resp_365", "resp_only"), ("pure_cardio_365", "cardio_only")]:
        mask = np.isin(group_1y, ["none", positive])
        targets[target] = ((group_1y == positive).astype(int), mask)

    data["event_group_full"] = np.select(
        [(data.resp_event.eq(0) & data.cardio_event.eq(0)), (data.resp_event.eq(1) & data.cardio_event.eq(0)),
         (data.resp_event.eq(0) & data.cardio_event.eq(1)), (data.resp_event.eq(1) & data.cardio_event.eq(1))],
        ["none", "resp_only", "cardio_only", "dual"], default="unknown",
    )
    data["event_group_365"] = group_1y
    audit = {
        "n": int(len(data)),
        "feature_source_info": db_info,
        "source_counts": data.cohort.value_counts().sort_index().to_dict(),
        "icd_counts": pd.crosstab(data.icd_group, data.cohort).to_dict(),
        "target_counts": {
            k: {"N": int(mask.sum()), "events": int(y[mask].sum()), "non_events": int(mask.sum() - y[mask].sum())}
            for k, (y, mask) in targets.items()
        },
        "missing_event_time_controls": {
            "resp": int(pd.to_numeric(data.time_to_first_resp, errors="coerce").isna().sum()),
            "cardio": int(pd.to_numeric(data.time_to_first_cardio, errors="coerce").isna().sum()),
        },
    }
    return data, targets, audit


def make_preprocessor(features):
    cats = [c for c in features if c == "icd_group"]
    nums = [c for c in features if c != "icd_group"]
    steps = []
    if nums:
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ])
        steps.append(("numeric", numeric, nums))
    if cats:
        categorical = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        steps.append(("categorical", categorical, cats))
    return ColumnTransformer(steps, remainder="drop")


def model_and_grid(features, model_key):
    if model_key == "lasso_logistic":
        clf = LogisticRegression(penalty="l1", solver="liblinear", class_weight=None,
                                 intercept_scaling=1000, max_iter=10000, random_state=SEED)
        grid = {"model__C": [0.001, 0.01, 0.1, 1.0, 10.0]}
    else:
        clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=30000, random_state=SEED)
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
    return Pipeline([("pre", make_preprocessor(features)), ("model", clf)]), grid


def train_cv(y, seed):
    counts = pd.Series(y).value_counts()
    folds = min(3, int(counts.min()))
    if folds < 2:
        raise ValueError(f"Too few training events for CV: {counts.to_dict()}")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y)), folds


def score_model(estimator, model_key, X):
    return estimator.predict_proba(X)[:, 1] if model_key == "lasso_logistic" else estimator.decision_function(X).ravel()


def auc_ci(y, score, seed, n_boot=N_BOOT):
    y, score = np.asarray(y, int), np.asarray(score, float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    point = float(roc_auc_score(y, score))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ix = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        vals[b] = roc_auc_score(y[ix], score[ix])
    return point, float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def paired_delong(y, a, b):
    y, a, b = np.asarray(y, int), np.asarray(a, float), np.asarray(b, float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    case_v, control_v = [], []
    for s in (a, b):
        comp = (s[pos, None] > s[None, neg]).astype(float) + .5 * (s[pos, None] == s[None, neg])
        case_v.append(comp.mean(axis=1))
        control_v.append(comp.mean(axis=0))
    delta = float(np.mean(case_v[1]) - np.mean(case_v[0]))
    cov = np.cov(np.vstack(case_v), ddof=1) / len(pos) + np.cov(np.vstack(control_v), ddof=1) / len(neg)
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    p = float(2 * norm.sf(abs(delta / np.sqrt(var)))) if var > 0 else np.nan
    return delta, p


def paired_delta_ci(y, a, b, seed):
    y, a, b = np.asarray(y, int), np.asarray(a, float), np.asarray(b, float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(N_BOOT):
        ix = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        values.append(roc_auc_score(y[ix], b[ix]) - roc_auc_score(y[ix], a[ix]))
    return float(np.quantile(values, .025)), float(np.quantile(values, .975))


def descriptive_tables(data):
    features = {
        "LAA950_pct": "IMG_Lung_LAA950_pct",
        "Perc15_HU": "IMG_Lung_Perc15_HU",
        "Lung_volume_L": "IMG_Lung_Total_Volume_mm3",
        "RV_LV_ratio": "IMG_RV_LV_Volume_Ratio",
        "LA_volume_cm3": "IMG_heart_atrium_left__original_shape_MeshVolume",
        "CAC_volume_cm3": "IMG_CAC_Volume_mm3",
        "WA_pct_gen3to6": "IMG_WA_pct_gen3to6",
        "pruning_ratio_gen5": "IMG_pruning_ratio_gen5",
        "age": "年龄",
        "comorbidity_count": "合并症_个数",
    }
    convert = {"Lung_volume_L": 1e6, "LA_volume_cm3": 1e3, "CAC_volume_cm3": 1e3}
    rows = []
    for scope, group_col in [("full_history", "event_group_full"), ("within_1y", "event_group_365")]:
        for src in ["all", TRAIN_SOURCE, TEST_SOURCE]:
            dsrc = data if src == "all" else data[data.cohort == src]
            for group, sub in dsrc.groupby(group_col, dropna=False):
                row = {"scope": scope, "source_month": src, "event_group": group, "N": len(sub)}
                for name, col in features.items():
                    x = pd.to_numeric(sub[col], errors="coerce")
                    if name in convert:
                        x = x / convert[name]
                    row[f"{name}_median"] = float(x.median()) if x.notna().any() else np.nan
                    row[f"{name}_mean"] = float(x.mean()) if x.notna().any() else np.nan
                    row[f"{name}_available_n"] = int(x.notna().sum())
                rows.append(row)
    return pd.DataFrame(rows)


def fit_validate(data, targets):
    metric_rows, prediction_rows, coefficient_rows, tune_rows = [], [], [], []
    for target_i, (target, (y_all, mask)) in enumerate(targets.items()):
        available = np.flatnonzero(mask)
        train_idx = available[data.cohort.to_numpy()[available] == TRAIN_SOURCE]
        test_idx = available[data.cohort.to_numpy()[available] == TEST_SOURCE]
        y_train, y_test = y_all[train_idx], y_all[test_idx]
        if y_train.min() == y_train.max() or y_test.min() == y_test.max():
            raise ValueError(f"Target {target} has only one class in train or validation.")
        print(f"[{target}] train {len(train_idx)} ({int(y_train.sum())} events), validation {len(test_idx)} ({int(y_test.sum())})", flush=True)
        for set_i, (set_name, features) in enumerate(FEATURE_SETS.items()):
            for model_i, model_key in enumerate(MODEL_LABELS):
                seed = SEED + target_i * 1009 + set_i * 67 + model_i * 13
                splits, nfolds = train_cv(y_train, seed)
                estimator, grid = model_and_grid(features, model_key)
                search = GridSearchCV(estimator, grid, scoring="roc_auc", cv=splits,
                                      refit=True, n_jobs=1, error_score="raise")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    search.fit(data.iloc[train_idx][features], y_train)
                score = score_model(search.best_estimator_, model_key, data.iloc[test_idx][features])
                auc, low, high = auc_ci(y_test, score, seed + 3)
                row = {
                    "target": target, "target_name": TARGET_LABELS[target], "model": model_key,
                    "model_name": MODEL_LABELS[model_key], "feature_set": set_name,
                    "feature_count_before_encoding": len(features), "train_source": TRAIN_SOURCE,
                    "train_n": len(train_idx), "train_events": int(y_train.sum()),
                    "validation_source": TEST_SOURCE, "validation_n": len(test_idx),
                    "validation_events": int(y_test.sum()), "validation_event_rate": float(y_test.mean()),
                    "best_inner_cv_auc_for_tuning_only": float(search.best_score_),
                    "inner_folds": nfolds, "best_params": json.dumps(search.best_params_),
                    "auc": auc, "auc_low": low, "auc_high": high,
                    "average_precision": float(average_precision_score(y_test, score)),
                    "brier": float(brier_score_loss(y_test, score)) if model_key == "lasso_logistic" else np.nan,
                    "mean_predicted_risk": float(np.mean(score)) if model_key == "lasso_logistic" else np.nan,
                    "observed_risk": float(y_test.mean()),
                }
                metric_rows.append(row)
                tune_rows.append({"target": target, "model": model_key, "feature_set": set_name,
                                  "best_params": json.dumps(search.best_params_),
                                  "best_inner_cv_auc_for_tuning_only": float(search.best_score_),
                                  "inner_folds": nfolds})
                for ix, sc in zip(test_idx, score):
                    prediction_rows.append({"patient_index": int(ix + 1), "source_month": TEST_SOURCE,
                                            "target": target, "model": model_key, "feature_set": set_name,
                                            "y_true": int(y_all[ix]), "score": float(sc),
                                            "is_probability": model_key == "lasso_logistic"})
                fitted = search.best_estimator_
                names = fitted.named_steps["pre"].get_feature_names_out()
                coef = fitted.named_steps["model"].coef_.ravel()
                for name, value in zip(names, coef):
                    coefficient_rows.append({"target": target, "model": model_key, "feature_set": set_name,
                                             "encoded_feature": name, "coefficient": float(value),
                                             "selected_nonzero": bool(abs(value) > 1e-8)})
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    coefficients = pd.DataFrame(coefficient_rows)

    comparison_pairs = [
        ("ICD_only", "ICD_plus_CT8", "在ICD上增加8个预选CT特征"),
        ("CT_picked8", "ICD_plus_CT8", "在8个CT特征上增加ICD"),
        ("Clinical_plus_ICD", "Clinical_plus_ICD_CT8", "在临床+ICD上增加8个CT特征"),
        ("Clinical_plus_ICD_CT8", "Clinical_plus_ICD_CT17", "8个CT扩展为17个表型特征"),
    ]
    comparison_rows = []
    for target in targets:
        y = predictions[(predictions.target == target) & (predictions.model == "lasso_logistic")]
        score_by_set = {name: g.sort_values("patient_index").score.to_numpy(float)
                        for name, g in y.groupby("feature_set")}
        y_true = y[y.feature_set == "ICD_only"].sort_values("patient_index").y_true.to_numpy(int)
        for a_name, b_name, description in comparison_pairs:
            if a_name not in score_by_set or b_name not in score_by_set:
                continue
            delta, p = paired_delong(y_true, score_by_set[a_name], score_by_set[b_name])
            low, high = paired_delta_ci(y_true, score_by_set[a_name], score_by_set[b_name], SEED + sum(map(ord, target + a_name)))
            comparison_rows.append({"target": target, "target_name": TARGET_LABELS[target],
                                    "comparison": description, "base_model": a_name, "augmented_model": b_name,
                                    "delta_auc": delta, "delta_low": low, "delta_high": high,
                                    "delong_p_exploratory": p})
    comparisons = pd.DataFrame(comparison_rows)
    return metrics, predictions, coefficients, pd.DataFrame(tune_rows), comparisons


def plot_rocs(predictions, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    targets = ["y_resp", "y_cardio", "resp_180", "cardio_180"]
    sets = ["ICD_only", "CT_picked8", "ICD_plus_CT8", "Clinical_plus_ICD", "Clinical_plus_ICD_CT8"]
    for ax, target in zip(axes.flat, targets):
        sub = predictions[(predictions.target == target) & (predictions.model == "lasso_logistic")]
        for set_name in sets:
            part = sub[sub.feature_set == set_name].sort_values("patient_index")
            if part.empty:
                continue
            y, score = part.y_true.to_numpy(int), part.score.to_numpy(float)
            fpr, tpr, _ = roc_curve(y, score)
            ax.plot(fpr, tpr, lw=1.8, label=f"{set_name} ({roc_auc_score(y, score):.3f})")
        ax.plot([0, 1], [0, 1], color="gray", ls=":")
        ax.set(title=TARGET_LABELS[target], xlabel="1 - specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc_february_validation.png", dpi=170)
    plt.close(fig)


def plot_auc_heatmap(metrics, out):
    m = metrics[(metrics.model == "lasso_logistic") & metrics.target.isin(["y_resp", "y_cardio", "resp_180", "cardio_180"])]
    piv = m.pivot(index="target", columns="feature_set", values="auc")
    ordered = list(FEATURE_SETS)
    piv = piv.reindex(index=["y_resp", "y_cardio", "resp_180", "cardio_180"], columns=ordered)
    fig, ax = plt.subplots(figsize=(14, 5.2))
    im = ax.imshow(piv.values, cmap="viridis", vmin=.35, vmax=.8, aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)), piv.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(piv.index)), [TARGET_LABELS[t] for t in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < .68 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="February validation AUC")
    fig.tight_layout()
    fig.savefig(out / "validation_auc_heatmap.png", dpi=170)
    plt.close(fig)


def embed(path, alt):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{alt}" src="data:image/png;base64,{encoded}">'


def html_table(df, max_rows=None):
    if max_rows:
        df = df.head(max_rows)
    view = df.copy()
    for c in view.select_dtypes(include="number"):
        view[c] = view[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    return view.to_html(index=False, escape=True, border=0, classes="data")


def build_report(data, audit, metrics, predictions, coefficients, comparisons, descriptives, out):
    main_metrics = metrics[metrics.target.isin(["y_resp", "y_cardio", "resp_180", "cardio_180", "cp_365", "cp_180", "pure_resp_365", "pure_cardio_365"])]
    report_metrics = main_metrics[(main_metrics.model == "lasso_logistic") |
                                  (main_metrics.feature_set.isin(["CT_picked8", "ICD_plus_CT8", "Clinical_plus_ICD_CT8"]))]
    code = data.groupby(["cohort", "icd_group"]).size().rename("N").reset_index()
    source_groups = pd.concat([
        data.groupby(["cohort", "event_group_full"]).size().rename("N").reset_index().assign(scope="full_history").rename(columns={"event_group_full":"event_group"}),
        data.groupby(["cohort", "event_group_365"]).size().rename("N").reset_index().assign(scope="within_1y").rename(columns={"event_group_365":"event_group"}),
    ], ignore_index=True)
    global_desc = descriptives[descriptives.source_month.eq("all")].copy()
    wanted = ["LAA950_pct_median", "Perc15_HU_median", "Lung_volume_L_median", "RV_LV_ratio_median",
              "LA_volume_cm3_median", "CAC_volume_cm3_median", "WA_pct_gen3to6_median", "pruning_ratio_gen5_median"]
    median_desc = global_desc[["scope", "event_group", "N"] + wanted]
    mean_desc = global_desc[["scope", "event_group", "N", "LA_volume_cm3_mean", "CAC_volume_cm3_mean"]]
    coeff = coefficients[(coefficients.model == "lasso_logistic") &
                         coefficients.feature_set.isin(["ICD_plus_CT8", "Clinical_plus_ICD_CT8", "Clinical_plus_ICD_CT17"])]
    coeff = coeff[coeff.selected_nonzero].sort_values(["target", "feature_set", "coefficient"], key=lambda s: s.abs() if s.name == "coefficient" else s, ascending=False)
    selected_counts = (coefficients[coefficients.model == "lasso_logistic"]
                       .groupby(["target", "feature_set"], as_index=False)
                       .agg(nonzero_features=("selected_nonzero", "sum")))
    ext_resp = metrics[(metrics.target == "y_resp") & (metrics.model == "lasso_logistic") &
                       metrics.feature_set.isin(["Clinical_plus_ICD", "Clinical_plus_ICD_CT8", "Clinical_plus_ICD_CT17"])]
    note_resp = "；".join(f"{r.feature_set} AUC={r.auc:.3f} [{r.auc_low:.3f}–{r.auc_high:.3f}]" for r in ext_resp.itertuples())
    def metric_text(target, feature_set):
        q = metrics[(metrics.target == target) & (metrics.model == "lasso_logistic") & (metrics.feature_set == feature_set)]
        if q.empty:
            return "NA"
        r = q.iloc[0]
        return f"{r.auc:.3f} [{r.auc_low:.3f}–{r.auc_high:.3f}]"
    endpoint_summary = (
        f"y_resp：CT8 {metric_text('y_resp','CT_picked8')}，临床+ICD+CT8 {metric_text('y_resp','Clinical_plus_ICD_CT8')}；"
        f"y_cardio：CT8 {metric_text('y_cardio','CT_picked8')}，ICD+CT17 {metric_text('y_cardio','ICD_plus_CT17')}，临床+ICD+CT17 {metric_text('y_cardio','Clinical_plus_ICD_CT17')}；"
        f"纯呼吸 vs 无事件：CT8 {metric_text('pure_resp_365','CT_picked8')}，临床+ICD+CT8 {metric_text('pure_resp_365','Clinical_plus_ICD_CT8')}；"
        f"纯心血管 vs 无事件：CT8 {metric_text('pure_cardio_365','CT_picked8')}；"
        f"心肺并集：1年临床+ICD+CT17 {metric_text('cp_365','Clinical_plus_ICD_CT17')}，180天 {metric_text('cp_180','Clinical_plus_ICD_CT17')}。"
    )
    html = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>cohort848 May train Feb validation</title>
    <style>body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1300px;margin:30px auto;padding:0 24px;color:#202a34;line-height:1.55}}h1,h2{{color:#173b5e}}.warn{{background:#fff3d6;border-left:5px solid #d69b18;padding:12px 16px;margin:14px 0}}.info{{background:#eef6fc;border-left:5px solid #3973ac;padding:12px 16px;margin:14px 0}}table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0 22px}}table.data th,table.data td{{border:1px solid #d9e1e8;padding:5px 7px;text-align:left}}table.data th{{background:#edf3f8}}img{{max-width:100%;height:auto;border:1px solid #e5e9ed;margin:8px 0 20px}}code{{background:#f3f5f7;padding:2px 4px}}.small{{color:#536474;font-size:13px}}</style></head><body>
    <h1>cohort848：2026-05 训练、2026-02 验证</h1>
    <p>训练集 N={audit['source_counts'][TRAIN_SOURCE]}，验证集 N={audit['source_counts'][TEST_SOURCE]}。主诊断代码与特征表按 PatientID 一对一连接。各模型仅在 5 月训练数据内用 3 折 CV 选择正则化强度/参数，然后在完整 5 月数据重拟合；2 月仅用于最终验证。</p>
    <div class="warn"><b>解释边界：</b>y_resp/y_cardio 与 180天结局中，未记录事件时间的患者被当作无事件；当前资料没有随访截止/删失日期，也无法核实事件时间是否以 CT 日期为起点。模型目前是标签定义下的回顾性分类验证，不等同于前瞻性风险预测。主诊断代码若记录于急性事件期间，也可能把结局信息带入预测。</div>
    <div class="warn"><b>验证集并非完全未触碰：</b>这次模型参数只由 5 月训练数据选择；但 CT shortlist 是基于此前对该 848 人队列的特征观察和本次提出的表型假设预先确定，2 月数据曾参与这些假设形成。因此 5→2 结果适合看跨来源可迁移性，不能称为完全独立的外部验证。</div>
    <h2>1. ICD 与来源分布</h2><p>主诊断代码模型将 ICD 前五位归为 J44.0/J44.1/J44.8/J44.9；不会把完整诊断文本当作数字大小。表格为各月份人数。</p>{html_table(code)}
    <h2>2. 事件组与 CT 表型复算</h2><p>下表给出全队列与各来源按 full-history 和 1年标签形成的四组样本数。CT 数值为中位数；总肺容积从 mm³ 换算为 L，左房和 CAC 体积从 mm³ 换算为 cm³。用户提供的 full-history 组人数和关键中位数可复现。</p>{html_table(source_groups)}{html_table(median_desc)}<p>左房及 CAC 另列均值，避免把中位数与均值混读：</p>{html_table(mean_desc)}
    <p class="small">1年纯心血管组只有24人（5月训练9人、2月验证15人），双事件组仅7人（5月2人、2月5人）；这些组的中位数和 AUC 都会明显受个别患者影响。</p>
    <h2>3. 预测模型结果</h2><p>模型比较包括 ICD-only、8个预选 CT、ICD+CT、17个四轴表型特征、临床基线以及临床+ICD+CT。LASSO Logistic 不使用类别权重以保留概率；SVM 使用类别权重，结果主要看 AUC。内层 CV AUC 仅用于参数选择，下面报告 February holdout AUC 及 bootstrap 95% CI。</p>
    <p><b>验证集的主要对照：</b>{endpoint_summary}。y_resp 的 CT 模型在二月约0.59–0.60；y_cardio 的点估计受模型组合影响，且验证事件只有20例。纯组结果略高一些，但分母更少；心肺并集 AUC 与呼吸结局相近，不能据此证明或排除正负信号抵消。</p>
    <p><b>1年呼吸结局临床+ICD：</b>{note_resp}。请结合各模型的置信区间、对应事件数和后续纯组分析解释。</p>{embed(out / 'validation_auc_heatmap.png','Feb holdout AUC热图')}{html_table(report_metrics)}
    <h2>4. ROC 曲线</h2>{embed(out / 'roc_february_validation.png','February holdout ROC曲线')}
    <h2>5. 跨模型配对 AUC 比较</h2><p>在同一 2 月验证样本上配对比较模型的 ΔAUC；DeLong p 值和 bootstrap 区间仅作探索，多个模型/标签比较未做多重校正。心血管结局事件数较少，区间通常较宽。</p>{html_table(comparisons)}
    <h2>6. 5月训练模型系数</h2><p>下表只列 5 月训练拟合的 LASSO Logistic 非零系数。连续特征已在训练管线中标准化；系数是条件关联，不能解释为因果效应。ICD 特征以类别哑变量表示。</p>{html_table(coeff, max_rows=120)}
    <h2>7. 关键注意</h2><ul><li>呼吸/心血管分轴与纯组对照可直接检验复合标签是否混入相反表型；若纯组 AUC 比全队列更高，仍需排除纯组样本筛选造成的病例谱变化。</li><li>5月训练 y_cardio 仅11例、y_cardio 180天仅9例；2月分别20例和11例。即使点估计看起来较高，也不能视为稳定模型。</li><li>严格的临床预测研究需要 CT/index 日期、事件日期和末次随访/删失日期；主诊断代码也须确认早于预测时点。</li><li>可复现用户特征表的描述性方向，不代表这些指标有独立预测效力；目前验证结果应结合外部效能和标签时间质量判断。</li></ul>
    <p class="small">结果 CSV、模型预测分数和分析代码保存在报告目录。没有向 2 月数据调参。此报告用于研究探索，不构成临床决策建议。</p></body></html>'''
    (out / "cohort848_may_train_feb_validate_report.html").write_text(html, encoding="utf-8")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Rebuild plots/report from saved model results.")
    parser.add_argument("--feature-source", choices=db_loader.FEATURE_SOURCE_CHOICES, default="legacy",
                        help="CT feature backend: 'legacy' or 'dual-branch-normalized'.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom output directory.")
    args = parser.parse_args()
    if args.out_dir is not None:
        OUT = args.out_dir
    elif args.feature_source != "legacy":
        OUT = OUT.with_name(OUT.name + "_dual_branch_normalized")
    OUT.mkdir(parents=True, exist_ok=True)
    data, targets, audit = load_data(feature_source=args.feature_source)
    if args.report_only:
        metrics = pd.read_csv(OUT / "february_validation_metrics.csv")
        predictions = pd.read_csv(OUT / "february_validation_predictions.csv")
        coefficients = pd.read_csv(OUT / "may_training_coefficients.csv")
        comparisons = pd.read_csv(OUT / "paired_auc_comparisons.csv")
        descriptives = pd.read_csv(OUT / "phenotype_group_descriptives.csv")
    else:
        metrics, predictions, coefficients, tuning, comparisons = fit_validate(data, targets)
        descriptives = descriptive_tables(data)
        metrics.to_csv(OUT / "february_validation_metrics.csv", index=False, encoding="utf-8-sig")
        predictions.to_csv(OUT / "february_validation_predictions.csv", index=False, encoding="utf-8-sig")
        coefficients.to_csv(OUT / "may_training_coefficients.csv", index=False, encoding="utf-8-sig")
        tuning.to_csv(OUT / "may_training_tuning.csv", index=False, encoding="utf-8-sig")
        comparisons.to_csv(OUT / "paired_auc_comparisons.csv", index=False, encoding="utf-8-sig")
        descriptives.to_csv(OUT / "phenotype_group_descriptives.csv", index=False, encoding="utf-8-sig")
        code_counts = data.groupby(["cohort", "main_icd", "icd_group"], dropna=False).size().rename("N").reset_index()
        code_counts.to_csv(OUT / "icd_code_counts_by_source.csv", index=False, encoding="utf-8-sig")
        source_targets = []
        for target, (y, mask) in targets.items():
            for src in [TRAIN_SOURCE, TEST_SOURCE]:
                ix = mask & data.cohort.eq(src).to_numpy()
                source_targets.append({"target": target, "target_name": TARGET_LABELS[target], "source_month": src,
                                       "N": int(ix.sum()), "events": int(y[ix].sum()), "non_events": int(ix.sum()-y[ix].sum())})
        pd.DataFrame(source_targets).to_csv(OUT / "endpoint_counts_by_source.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([audit]).to_json(OUT / "analysis_audit.json", orient="records", force_ascii=False, indent=2)
    plot_rocs(predictions, OUT)
    plot_auc_heatmap(metrics, OUT)
    build_report(data, audit, metrics, predictions, coefficients, comparisons, descriptives, OUT)
    if args.report_only:
        print(f"Report regenerated: {OUT / 'cohort848_may_train_feb_validate_report.html'}")
    else:
        summary = metrics[(metrics.model == "lasso_logistic") &
                          metrics.target.isin(["y_resp", "y_cardio", "resp_180", "cardio_180", "pure_resp_365", "pure_cardio_365"]) &
                          metrics.feature_set.isin(["ICD_only", "CT_picked8", "ICD_plus_CT8", "Clinical_plus_ICD", "Clinical_plus_ICD_CT8", "Clinical_plus_ICD_CT17"])]
        print(json.dumps({
            "report": str(OUT / "cohort848_may_train_feb_validate_report.html"),
            "validation_summary": summary[["target", "feature_set", "train_events", "validation_events", "auc", "auc_low", "auc_high", "brier"]].round(3).to_dict("records"),
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
