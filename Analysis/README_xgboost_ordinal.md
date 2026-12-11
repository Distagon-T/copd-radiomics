# Ordinal-risk XGBoost analysis

Run in the existing environment:

```text
C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe Analysis\xgboost_ordinal.py
```

The script uses the same merged ordinal cohort, 30 non-redundant candidates,
and leave-one-cohort-out validation as the LASSO-SVM analysis. It evaluates
both all 30 candidates and the 23 features retained by the final LASSO.
Training-fold balanced sample weights are used instead of SMOTE.

Outputs are written to:

`E:\DICOM\reports\feature_selection_ordinal_ae\xgboost\`

The main report is `xgboost_report.html`; machine-readable OOF metrics,
bootstrap AUC intervals, feature importance, predictions, plots, and final
model bundles are in the same directory.
