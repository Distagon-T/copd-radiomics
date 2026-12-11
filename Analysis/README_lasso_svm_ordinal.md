# Ordinal-risk LASSO → SVM analysis

`lasso_svm_ordinal.py` continues the ordinal feature-selection workflow using the 30 non-redundant features from `feature_selection_ordinal_ae/selected_nonredundant_features.csv`.

Run in the existing environment:

```text
C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe Analysis\lasso_svm_ordinal.py
```

The script reads `E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv` and writes all machine-readable results and the embedded-image report to:

`E:\DICOM\reports\feature_selection_ordinal_ae\lasso_svm\`

Main files:

- `lasso_svm_report.html`: complete report
- `pooled_oof_metrics.csv`: pooled leave-one-cohort-out performance
- `pooled_oof_auc_bootstrap_ci.csv`: bootstrap 95% CI for OOF AUC
- `loco_fold_metrics.csv`: per-sequence outer-fold metrics
- `oof_predictions_loco.csv`: patient-level OOF predictions and scores
- `final_lasso_coefficients.csv`: final multinomial LASSO coefficients
- `lasso_selection_frequency.csv`: selection stability across outer folds
- `final_lasso_svm_models.joblib`: final fitted model bundle

The primary ROC/AUC is calculated from model decision scores. This avoids comparing independently Platt-calibrated SVM probabilities across different outer folds. `class_weight='balanced'` is used; SMOTE is intentionally not used in the primary analysis.
