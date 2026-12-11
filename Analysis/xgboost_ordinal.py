"""XGBoost analysis for the ordinal acute-exacerbation risk cohort.

The script uses the same 30 non-redundant features and the same four-cohort
leave-one-cohort-out validation used by the preceding LASSO/SVM report. Two
XGBoost variants are evaluated:
  * XGB_30_candidates: all 30 features from the preceding report
  * XGB_after_LASSO: the 23 features retained by the final LASSO model

Class imbalance is handled with training-fold sample weights. No SMOTE is used.
ROC/AUC uses XGBoost raw class margins, while classification metrics and
log-loss use probabilities.
"""

from __future__ import annotations

import base64
import html
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.colors import Normalize
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

INPUT = Path(r"E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv")
CANDIDATES = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\selected_nonredundant_features.csv")
LASSO_SELECTED = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\lasso_svm\final_lasso_selected_features.csv")
PREV_OOF = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\lasso_svm\oof_predictions_loco.csv")
OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\xgboost")
FIG = OUT / "figs"
SEED = 20260830
CLASSES = np.array([0, 1, 2])


def find_col(df: pd.DataFrame, names: list[str], required: bool = True) -> str | None:
    lower = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    if required:
        raise KeyError(f"Cannot find any of {names}")
    return None


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, score))
    except ValueError:
        return float("nan")


def safe_macro_auc(y: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, score, labels=CLASSES, multi_class="ovr", average="macro"))
    except ValueError:
        vals = [safe_auc((y == c).astype(int), score[:, c]) for c in CLASSES]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")


def metrics(y: np.ndarray, proba: np.ndarray, scores: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-7, 1 - 1e-7), labels=CLASSES)),
        "auc_macro_ovr": safe_macro_auc(y, scores),
        **{f"auc_ovr_{c}": safe_auc((y == c).astype(int), scores[:, c]) for c in CLASSES},
    }


def fit_xgb(X: np.ndarray, y: np.ndarray) -> GridSearchCV:
    estimator = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "xgb",
                xgb.XGBClassifier(
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    device="cpu",
                    n_jobs=1,
                    random_state=SEED,
                    verbosity=0,
                ),
            ),
        ]
    )
    # A deliberately compact grid is more appropriate for n=1536 and a small
    # candidate set than an unrestricted high-capacity search.
    params = {
        "xgb__n_estimators": [100, 250],
        "xgb__max_depth": [2, 3, 4],
        "xgb__learning_rate": [0.03, 0.1],
        "xgb__min_child_weight": [1, 5],
        "xgb__subsample": [0.8],
        "xgb__colsample_bytree": [0.8],
    }
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    grid = GridSearchCV(
        estimator,
        params,
        scoring="balanced_accuracy",
        cv=inner,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    weights = compute_sample_weight(class_weight="balanced", y=y)
    grid.fit(X, y, xgb__sample_weight=weights)
    return grid


def predict_model(grid: GridSearchCV, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proba = grid.predict_proba(X)
    pred = grid.predict(X).astype(int)
    transformed = grid.best_estimator_.named_steps["imputer"].transform(X)
    raw = grid.best_estimator_.named_steps["xgb"].predict(transformed, output_margin=True)
    raw = np.asarray(raw)
    if raw.ndim == 1:
        raw = raw.reshape(-1, len(CLASSES))
    model_classes = list(grid.best_estimator_.named_steps["xgb"].classes_)
    order = [model_classes.index(c) for c in CLASSES]
    return proba[:, order], raw[:, order], pred


def bootstrap_ci(y: np.ndarray, oof: pd.DataFrame, prefix: str = "xgb", model_name: str = "XGBoost", n_boot: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    scores = oof[[f"{prefix}_s{c}" for c in CLASSES]].to_numpy(float)
    point = [safe_auc((y == c).astype(int), scores[:, c]) for c in CLASSES]
    point.append(safe_macro_auc(y, scores))
    samples = [[] for _ in range(4)]
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yy, ss = y[idx], scores[idx]
        vals = [safe_auc((yy == c).astype(int), ss[:, c]) for c in CLASSES]
        vals.append(safe_macro_auc(yy, ss))
        for i, v in enumerate(vals):
            if np.isfinite(v):
                samples[i].append(v)
    names = ["auc_ovr_0", "auc_ovr_1", "auc_ovr_2", "auc_macro_ovr"]
    return pd.DataFrame([
        {"model": model_name, "metric": n, "estimate": v, "ci95_low": np.quantile(s, .025), "ci95_high": np.quantile(s, .975), "n_boot": len(s)}
        for n, v, s in zip(names, point, samples)
    ])


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def plot_outputs(combined: pd.DataFrame, xgb_oof: pd.DataFrame, importance: pd.DataFrame) -> list[Path]:
    FIG.mkdir(parents=True, exist_ok=True)
    outputs = []
    y = combined["Label"].to_numpy(int)
    colors = {"LASSO": "#1f77b4", "SVM": "#d62728", "XGBoost": "#2ca02c"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for c, ax in zip(CLASSES, axes):
        yy = (y == c).astype(int)
        for model in ["LASSO", "SVM", "XGBoost"]:
            score = combined[f"{model}_s{c}"].to_numpy(float)
            auc = safe_auc(yy, score)
            fpr, tpr, _ = roc_curve(yy, score)
            ax.plot(fpr, tpr, lw=2, color=colors[model], label=f"{model} AUC={auc:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=.8)
        ax.set(title=f"Label {c} vs rest", xlabel="False-positive rate", ylabel="True-positive rate")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Pooled OOF ROC: LASSO, SVM and XGBoost")
    fig.tight_layout()
    p = FIG / "oof_roc_model_comparison.png"
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p)

    xpred = xgb_oof["xgb_pred"].to_numpy(int)
    cm = confusion_matrix(y, xpred, labels=CLASSES)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.3, 4.5))
    im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i,j]}\n({cmn[i,j]:.1%})", ha="center", va="center", color="white" if cmn[i,j] > .5 else "black")
    ax.set(xticks=range(3), yticks=range(3), xlabel="Predicted label", ylabel="True label", title="XGBoost pooled OOF confusion matrix")
    fig.colorbar(im, ax=ax, label="Row proportion")
    fig.tight_layout()
    p = FIG / "xgb_oof_confusion_matrix.png"
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p)

    top = importance.sort_values("mean_gain", ascending=False).head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.barh(top["feature"], top["mean_gain"], color="#2ca02c")
    ax.set(xlabel="Mean gain importance across outer folds", title="XGBoost feature importance")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    p = FIG / "xgb_feature_importance.png"
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p)

    comparison = []
    for model in ["LASSO", "SVM", "XGBoost"]:
        s = combined[[f"{model}_s{c}" for c in CLASSES]].to_numpy(float)
        comparison.append({"model": model, "macro_auc": safe_macro_auc(y, s), **{f"label_{c}_auc": safe_auc((y == c).astype(int), s[:, c]) for c in CLASSES}})
    comp = pd.DataFrame(comparison).set_index("model")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    comp.plot(kind="bar", ax=ax, color=["#9467bd", "#ff9896", "#98df8a"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pooled OOF AUC")
    ax.set_title("Model AUC comparison")
    ax.grid(axis="y", alpha=.2)
    ax.legend(title="Metric", fontsize=8)
    fig.tight_layout()
    p = FIG / "model_auc_comparison.png"
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(p)
    return outputs


def fmt(x):
    return "NA" if x is None or not np.isfinite(x) else f"{x:.3f}"


def table_html(df: pd.DataFrame, n=30):
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT, low_memory=False)
    pid = find_col(df, ["PatientID", "patient_id", "Patient_ID"])
    label_col = find_col(df, ["Label", "label"])
    cohort_col = find_col(df, ["cohort", "Cohort", "sequence", "序列"], required=False)
    if cohort_col is None:
        cohort_col = "_cohort"
        df[cohort_col] = "pooled"
    cand_df = pd.read_csv(CANDIDATES)
    cand_col = find_col(cand_df, ["feature", "Feature", "feature_name"])
    candidates = [str(x) for x in cand_df[cand_col].dropna() if str(x) in df.columns]
    lasso_df = pd.read_csv(LASSO_SELECTED)
    lasso_col = find_col(lasso_df, ["feature", "Feature", "feature_name"])
    lasso_features = [str(x) for x in lasso_df[lasso_col].dropna() if str(x) in candidates]
    valid = pd.to_numeric(df[label_col], errors="coerce").isin(CLASSES)
    work = df.loc[valid, [pid, cohort_col, label_col] + candidates].copy()
    work["Label"] = pd.to_numeric(work[label_col], errors="coerce").astype(int)
    work["cohort"] = work[cohort_col].astype(str)
    work = work.drop_duplicates(subset=[pid], keep="first").reset_index(drop=True)
    Xdf = work[candidates].apply(pd.to_numeric, errors="coerce")
    usable = [f for f in candidates if Xdf[f].notna().sum() >= max(20, int(.5 * len(work))) and Xdf[f].nunique(dropna=True) > 1]
    lasso_features = [f for f in lasso_features if f in usable]
    X = Xdf[usable].to_numpy(float)
    y = work["Label"].to_numpy(int)
    groups = work["cohort"].to_numpy(str)
    feature_sets = {"XGB_30_candidates": usable, "XGB_after_LASSO": lasso_features}
    outer = GroupKFold(n_splits=work["cohort"].nunique())
    rows = {name: [] for name in feature_sets}
    fold_metrics = []
    importance_rows = []
    final_grids = {}
    for fold, (train, test) in enumerate(outer.split(X, y, groups), start=1):
        for name, features in feature_sets.items():
            idx = [usable.index(f) for f in features]
            grid = fit_xgb(X[train][:, idx], y[train])
            proba, scores, pred = predict_model(grid, X[test][:, idx])
            met = metrics(y[test], proba, scores, pred)
            fold_metrics.append({"fold": fold, "test_cohort": ";".join(sorted(set(groups[test]))), "model": name, "best_params": json.dumps(grid.best_params_), "n_features": len(features), **met})
            for i, row_i in enumerate(test):
                rows[name].append({"row_index": int(row_i), "PatientID": str(work.iloc[row_i][pid]), "cohort": groups[row_i], "Label": int(y[row_i]), "xgb_pred": int(pred[i]), **{f"xgb_p{c}": float(proba[i, c]) for c in CLASSES}, **{f"xgb_s{c}": float(scores[i, c]) for c in CLASSES}})
            gain = np.asarray(grid.best_estimator_.named_steps["xgb"].feature_importances_, dtype=float)
            for f, value in zip(features, gain):
                importance_rows.append({"fold": fold, "model": name, "feature": f, "gain": float(value)})
            if fold == 1:
                final_grids[name] = None

    all_oof = {}
    pooled_rows = []
    bootstrap_rows = []
    importance = pd.DataFrame(importance_rows)
    for name, fold_rows in rows.items():
        oof = pd.DataFrame(fold_rows).sort_values("row_index").reset_index(drop=True)
        short = "xgb30" if name == "XGB_30_candidates" else "xgb_lasso"
        oof.to_csv(OUT / f"{short}_oof_predictions_loco.csv", index=False, encoding="utf-8-sig")
        scores = oof[[f"xgb_s{c}" for c in CLASSES]].to_numpy(float)
        proba = oof[[f"xgb_p{c}" for c in CLASSES]].to_numpy(float)
        met = metrics(y, proba, scores, oof["xgb_pred"].to_numpy(int))
        pooled_rows.append({"model": name, **met})
        bootstrap_rows.append(bootstrap_ci(y, oof, "xgb", name))
        all_oof[name] = oof
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(OUT / "xgb_pooled_oof_metrics.csv", index=False, encoding="utf-8-sig")
    bootstrap = pd.concat(bootstrap_rows, ignore_index=True)
    bootstrap.to_csv(OUT / "xgb_pooled_oof_auc_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    fold_df = pd.DataFrame(fold_metrics)
    fold_df.to_csv(OUT / "xgb_loco_fold_metrics.csv", index=False, encoding="utf-8-sig")
    imp_summary = importance.groupby(["model", "feature"], as_index=False).agg(mean_gain=("gain", "mean"), sd_gain=("gain", "std"), folds_present=("fold", "nunique"))
    imp_summary["sd_gain"] = imp_summary["sd_gain"].fillna(0)
    imp_summary.to_csv(OUT / "xgb_feature_importance.csv", index=False, encoding="utf-8-sig")

    # Fit final models on all labelled patients for export only.
    final_summary = {}
    final_oof = all_oof["XGB_after_LASSO"]
    for name, features in feature_sets.items():
        idx = [usable.index(f) for f in features]
        grid = fit_xgb(X[:, idx], y)
        final_summary[name] = {"features": features, "best_params": grid.best_params_, "apparent": metrics(y, *((lambda z: (z[0], z[1], z[2]))(predict_model(grid, X[:, idx]))))}
        joblib.dump({"model": grid, "features": features, "classes": CLASSES.tolist()}, OUT / f"{name.lower()}_final_model.joblib")
    (OUT / "xgb_final_model_summary.json").write_text(json.dumps({"n": len(work), "usable_features": usable, "models": final_summary, "xgboost_version": xgb.__version__, "class_weighting": "balanced training-fold sample weights", "smote": False}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Combine prior LASSO/SVM OOF scores with XGBoost for a directly comparable plot/table.
    prev = pd.read_csv(PREV_OOF)
    prev["PatientID"] = prev["PatientID"].astype(str)
    compare = prev[["PatientID", "cohort", "Label"] + [f"lasso_s{c}" for c in CLASSES] + [f"svm_s{c}" for c in CLASSES]].copy()
    x30 = all_oof["XGB_30_candidates"].copy()
    compare = compare.merge(x30[["PatientID"] + [f"xgb_s{c}" for c in CLASSES]], on="PatientID", how="inner")
    compare = compare.rename(columns={**{f"lasso_s{c}": f"LASSO_s{c}" for c in CLASSES}, **{f"svm_s{c}": f"SVM_s{c}" for c in CLASSES}, **{f"xgb_s{c}": f"XGBoost_s{c}" for c in CLASSES}})
    compare.to_csv(OUT / "model_comparison_oof_scores.csv", index=False, encoding="utf-8-sig")
    combined = pd.DataFrame({"Label": compare["Label"], **{f"LASSO_s{c}": compare[f"LASSO_s{c}"] for c in CLASSES}, **{f"SVM_s{c}": compare[f"SVM_s{c}"] for c in CLASSES}, **{f"XGBoost_s{c}": compare[f"XGBoost_s{c}"] for c in CLASSES}})
    plots = plot_outputs(combined, x30, imp_summary[imp_summary["model"] == "XGB_30_candidates"])
    report = build_report(work, usable, lasso_features, pooled, bootstrap, fold_df, imp_summary, final_summary, plots)
    (OUT / "xgboost_report.html").write_text(report, encoding="utf-8")
    (OUT / "xgboost_report.md").write_text(build_markdown(work, pooled, bootstrap, imp_summary, final_summary), encoding="utf-8")
    print(json.dumps({"n": len(work), "xgboost_version": xgb.__version__, "pooled": pooled.to_dict(orient="records"), "output": str(OUT)}, ensure_ascii=False, indent=2))


def build_markdown(work, pooled, bootstrap, imp, final_summary):
    lines = ["| Model | Accuracy | Balanced accuracy | Macro-F1 | Macro OVR-AUC | Label0 | Label1 | Label2 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in pooled.iterrows():
        lines.append(f"| {r['model']} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['macro_f1']:.3f} | {r['auc_macro_ovr']:.3f} | {r['auc_ovr_0']:.3f} | {r['auc_ovr_1']:.3f} | {r['auc_ovr_2']:.3f} |")
    top = imp[imp["model"] == "XGB_30_candidates"].sort_values("mean_gain", ascending=False).head(15)
    return f"""# XGBoost 三分类分析报告

样本数：{len(work)}。主验证采用按 2026-01/02/04/05 序列的 leave-one-cohort-out。XGBoost 使用训练折类别平衡 sample weight，没有使用 SMOTE。

## pooled OOF 结果

{chr(10).join(lines)}

XGBoost 的 ROC/AUC 使用原始 class margin，分类指标和 log-loss 使用预测概率。完整 bootstrap CI 见 `xgb_pooled_oof_auc_bootstrap_ci.csv`。

## XGB_30_candidates 的重要特征

{chr(10).join(f"- `{r.feature}`：mean gain={r.mean_gain:.4f}，出现在 {int(r.folds_present)}/4 个外层折叠" for r in top.itertuples())}

最终全队列模型只用于导出，apparent 结果不能替代 OOF 泛化结果。当前 Label 1 仍应重点结合 CI 和跨序列表现解释。

"""


def build_report(work, usable, lasso_features, pooled, bootstrap, fold_df, imp, final_summary, plots):
    pooled_html = table_html(pooled, 10)
    boot_html = table_html(bootstrap, 20)
    fold_html = table_html(fold_df, 30)
    imp_html = table_html(imp.sort_values(["model", "mean_gain"], ascending=[True, False]), 50)
    images = "".join(f'<figure><img src="{data_uri(p)}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in plots)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>XGBoost ordinal risk report</title><style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.5;color:#222}}h1,h2{{color:#17365d}}table.data{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 22px}}table.data th,table.data td{{border:1px solid #d9e2f3;padding:5px 7px;text-align:left}}table.data th{{background:#eaf2f8}}figure{{display:inline-block;vertical-align:top;margin:8px;width:47%;text-align:center}}figure img{{max-width:100%;height:auto;border:1px solid #ddd}}figcaption{{font-size:12px;color:#555}}.note{{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}}</style></head><body><h1>XGBoost 三分类特征与模型报告</h1><p>本报告接续单 feature AUC 和 LASSO-SVM 报告，使用相同的 30 个非冗余候选特征、1536 个有效病例和四序列 leave-one-cohort-out 验证。</p><h2>1. 方法</h2><ul><li><b>XGB_30_candidates</b>：使用全部 30 个候选特征。</li><li><b>XGB_after_LASSO</b>：使用上一阶段最终 LASSO 保留的 {len(lasso_features)} 个特征。</li><li>训练折内使用类别平衡 sample weight；没有使用 SMOTE。</li><li>内部 3 折网格搜索 n_estimators、max_depth、learning_rate、min_child_weight；树模型使用 hist/CPU。</li><li>ROC/AUC 使用原始 class margin，避免不同外层折概率校准尺度的影响。</li></ul><div class="note">候选特征在上一阶段已用全体样本完成预筛选，因此本分析的外层验证仍可能有轻度预筛选乐观偏倚。正式研究应把单变量筛选、去冗余、LASSO、调参全部嵌套在每个训练折内。</div><h2>2. pooled OOF 性能</h2>{pooled_html}<h3>AUC bootstrap 95% CI</h3>{boot_html}<h2>3. 外层折叠明细</h2>{fold_html}<h2>4. XGBoost 特征重要性</h2>{imp_html}<h2>5. 与 LASSO/SVM 的 ROC 对比</h2>{images}<h2>6. 结论</h2><p>优先使用 pooled OOF 和 bootstrap CI 评价模型，不使用最终全队列拟合的 apparent AUC 作为泛化性能。Label 1 的样本量较少，任何提升都需要在独立序列或嵌套交叉验证中重复确认。</p><p>机器可读结果、OOF 预测、模型文件和图像均位于本报告同目录。</p></body></html>"""


if __name__ == "__main__":
    main()
