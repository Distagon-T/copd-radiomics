"""Finalize the nested LASSO-SVM report from saved OOF results.

This is useful when model fitting has completed but report rendering needs to
be rerun without refitting the nested models.
"""

from pathlib import Path
import pandas as pd

import lasso_svm_nested as nested


def main():
    df = pd.read_csv(nested.INPUT, low_memory=False)
    pid = nested.find_col(df, ["PatientID", "patient_id", "Patient_ID"])
    label_col = nested.find_col(df, ["Label", "label"])
    cohort_col = nested.find_col(df, ["cohort", "Cohort", "sequence", "序列"], False)
    if cohort_col is None:
        cohort_col = "_cohort"
        df[cohort_col] = "pooled"
    feature_names = [c for c in df.columns if nested.is_feature(c)]
    valid = pd.to_numeric(df[label_col], errors="coerce").isin(nested.CLASSES)
    work = df.loc[valid, [pid, cohort_col, label_col] + feature_names].copy()
    work["Label"] = pd.to_numeric(work[label_col], errors="coerce").astype(int)
    work["cohort"] = work[cohort_col].astype(str)
    work = work.drop_duplicates(pid).reset_index(drop=True)
    y = work.Label.to_numpy(int)
    oof = pd.read_csv(nested.OUT / "nested_oof_predictions_loco.csv")
    fold_df = pd.read_csv(nested.OUT / "nested_loco_fold_metrics.csv")
    pooled = pd.read_csv(nested.OUT / "nested_pooled_oof_metrics.csv")
    boot = pd.read_csv(nested.OUT / "nested_pooled_oof_auc_bootstrap_ci.csv")
    sf = pd.read_csv(nested.OUT / "nested_lasso_selection_frequency.csv")
    previous_metrics = pd.read_csv(nested.OUT / "pooled_oof_metrics.csv") if (nested.OUT / "pooled_oof_metrics.csv").exists() else pd.DataFrame()
    previous_oof = pd.read_csv(nested.OUT / "oof_predictions_loco.csv") if (nested.OUT / "oof_predictions_loco.csv").exists() else None
    old_for_plot = previous_oof if previous_oof is not None and all(f"svm_s{c}" in previous_oof.columns for c in nested.CLASSES) else None
    plots = nested.create_plots(oof, old_for_plot, sf)
    report = nested.build_report(work, feature_names, pooled, boot, fold_df, sf, previous_metrics, plots)
    (nested.OUT / "lasso_svm_report.html").write_text(report, encoding="utf-8")
    (nested.OUT / "lasso_svm_nested_report.html").write_text(report, encoding="utf-8")
    (nested.OUT / "lasso_svm_nested_report.md").write_text(nested.build_md(work, pooled, boot, sf), encoding="utf-8")
    print(f"finalized report: {nested.OUT / 'lasso_svm_report.html'}")


if __name__ == "__main__":
    main()
