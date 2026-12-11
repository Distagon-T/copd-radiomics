"""Finalize SMOTE reports from already saved OOF predictions."""

import base64
import html
from collections import Counter
import pandas as pd
import numpy as np

import smote_sensitivity_ordinal as smote


def main():
    df = pd.read_csv(smote.INPUT, low_memory=False)
    pid = smote.find_col(df, ["PatientID", "patient_id", "Patient_ID"])
    label_col = smote.find_col(df, ["Label", "label"])
    valid = pd.to_numeric(df[label_col], errors="coerce").isin(smote.CLASSES)
    candidate_df = pd.read_csv(smote.CANDIDATE_FILE)
    candidate_col = smote.find_col(candidate_df, ["feature", "Feature", "feature_name"])
    names = [str(x) for x in candidate_df[candidate_col].dropna() if str(x) in df.columns]
    work = df.loc[valid, [pid, cohort_col, label_col] + names].copy() if (cohort_col := smote.find_col(df, ["cohort", "Cohort", "sequence", "序列"], False)) else df.loc[valid, [pid, label_col] + names].copy()
    if "cohort" not in work.columns:
        work["cohort"] = "pooled"
    work["Label"] = pd.to_numeric(work[label_col], errors="coerce").astype(int)
    work = work.drop_duplicates(pid).reset_index(drop=True)
    y = work["Label"].to_numpy(int)
    svm_oof = pd.read_csv(smote.OUT / "smote_nested_oof_predictions_loco.csv")
    xgb_oof = pd.read_csv(smote.OUT / "smote_nested_xgb_oof_predictions_loco.csv")
    fold_path = smote.OUT / "smote_nested_loco_fold_metrics.csv"
    fold_df = pd.read_csv(fold_path) if fold_path.exists() else pd.DataFrame()
    sf_path = smote.OUT / "smote_lasso_selection_frequency.csv"
    if sf_path.exists():
        sf = pd.read_csv(sf_path)
    else:
        # Reconstruct only LASSO selection stability; no SVM/XGBoost refit.
        X = work[names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        groups = work["cohort"].astype(str).to_numpy()
        selections = []
        outer = smote.GroupKFold(n_splits=work["cohort"].nunique())
        for fold, (train, _) in enumerate(outer.split(X, y, groups), 1):
            cand, _ = smote.screen_features(X[train], y[train], names)
            ci = [names.index(f) for f in cand]
            lb = smote.fit_lasso_smote(X[train][:, ci], y[train], cand)
            selections.extend({"fold": fold, "feature": f} for f in lb["selected"])
        counts = Counter(x["feature"] for x in selections)
        sf = pd.DataFrame({"feature": names})
        sf["frequency"] = sf.feature.map(counts).fillna(0).astype(int)
        sf["selection_rate"] = sf.frequency / work["cohort"].nunique()
        sf.to_csv(sf_path, index=False, encoding="utf-8-sig")
    if fold_df.empty:
        rows = []
        for cohort, g in svm_oof.groupby("cohort", sort=True):
            yy = g.Label.to_numpy(int)
            rows.extend([
                {"fold": "reconstructed", "test_cohort": cohort, "model": "LASSO_SMOTE", **smote.multiclass_metrics(yy, g[[f"lasso_p{c}" for c in smote.CLASSES]].to_numpy(), pred=g.lasso_pred.to_numpy(int), scores=g[[f"lasso_s{c}" for c in smote.CLASSES]].to_numpy())},
                {"fold": "reconstructed", "test_cohort": cohort, "model": "SVM_SMOTE", **smote.multiclass_metrics(yy, g[[f"svm_p{c}" for c in smote.CLASSES]].to_numpy(), pred=g.svm_pred.to_numpy(int), scores=g[[f"svm_s{c}" for c in smote.CLASSES]].to_numpy())},
            ])
            gx = xgb_oof[xgb_oof.cohort == cohort]
            rows.append({"fold": "reconstructed", "test_cohort": cohort, "model": "XGBoost_SMOTE", **smote.multiclass_metrics(yy, gx[[f"xgb_p{c}" for c in smote.CLASSES]].to_numpy(), pred=gx.xgb_pred.to_numpy(int), scores=gx[[f"xgb_s{c}" for c in smote.CLASSES]].to_numpy())})
        fold_df = pd.DataFrame(rows)
        fold_df.to_csv(fold_path, index=False, encoding="utf-8-sig")
    pooled = pd.DataFrame([
        {"model": "LASSO_SMOTE", **smote.multiclass_metrics(y, svm_oof[[f"lasso_p{c}" for c in smote.CLASSES]].to_numpy(), pred=svm_oof.lasso_pred.to_numpy(int), scores=svm_oof[[f"lasso_s{c}" for c in smote.CLASSES]].to_numpy())},
        {"model": "SVM_SMOTE", **smote.multiclass_metrics(y, svm_oof[[f"svm_p{c}" for c in smote.CLASSES]].to_numpy(), pred=svm_oof.svm_pred.to_numpy(int), scores=svm_oof[[f"svm_s{c}" for c in smote.CLASSES]].to_numpy())},
        {"model": "XGBoost_SMOTE", **smote.multiclass_metrics(y, xgb_oof[[f"xgb_p{c}" for c in smote.CLASSES]].to_numpy(), pred=xgb_oof.xgb_pred.to_numpy(int), scores=xgb_oof[[f"xgb_s{c}" for c in smote.CLASSES]].to_numpy())},
    ])
    pooled.to_csv(smote.OUT / "smote_nested_pooled_metrics.csv", index=False, encoding="utf-8-sig")
    boot = pd.concat([
        smote.bootstrap(y, svm_oof[[f"lasso_s{c}" for c in smote.CLASSES]], "LASSO_SMOTE"),
        smote.bootstrap(y, svm_oof[[f"svm_s{c}" for c in smote.CLASSES]], "SVM_SMOTE"),
        smote.bootstrap(y, xgb_oof[[f"xgb_s{c}" for c in smote.CLASSES]], "XGBoost_SMOTE"),
    ], ignore_index=True)
    boot.to_csv(smote.OUT / "smote_nested_auc_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    previous = pd.read_csv(smote.OUT / "oof_predictions_loco.csv") if (smote.OUT / "oof_predictions_loco.csv").exists() else None
    plots = smote.plot_results(svm_oof, xgb_oof, sf)
    section = "<hr><h2>SMOTE sensitivity analysis</h2><p>SMOTE sensitivity analysis using the 30 fixed non-redundant candidates from the preceding report. Preprocessing, LASSO, model tuning and SMOTE were performed only within training folds; validation/test folds were untouched. Primary class-weight results remain above. Because the 30-candidate list was fixed before this sensitivity analysis, this is not a full 2267-feature nested discovery pipeline.</p>" + smote.table_html(pooled) + "<h3>SMOTE nested AUC bootstrap 95% CI</h3>" + smote.table_html(boot) + "<h3>Plots</h3>" + "".join(f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in plots)
    smote.append_to_report(smote.OUT / "lasso_svm_report.html", section)
    smote.append_to_report(smote.OUT.parent / "xgboost" / "xgboost_report.html", section)
    standalone = "<!doctype html><html><head><meta charset='utf-8'><style>body{font-family:Arial,'Microsoft YaHei';max-width:1400px;margin:30px auto;line-height:1.5}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd;padding:5px}th{background:#eef3f8}figure{display:inline-block;width:47%;vertical-align:top}figure img{max-width:100%}</style></head><body><h1>SMOTE nested sensitivity analysis</h1>" + section + "</body></html>"
    (smote.OUT / "smote_sensitivity_report.html").write_text(standalone, encoding="utf-8")
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
