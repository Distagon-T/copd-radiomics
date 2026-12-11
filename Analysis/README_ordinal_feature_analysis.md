# 新三分类AE风险任务分析流程

`ordinal_feature_auc_report.py` 是当前项目的可执行主流程，读取
`E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv`，输出三分类feature的
one-vs-rest AUC、两两AUC、Wilcoxon/Mann-Whitney检验、Kruskal-Wallis检验、BH-FDR、CSV和HTML报告。

```bash
python Analysis/ordinal_feature_auc_report.py
```

`ordinal_feature_auc.R` 是不依赖旧项目绝对路径的R实现，整合了旧目录中适合当前任务的统计方法：

- `refine.R` / `wilcox.R`：单变量AUC与Wilcoxon；
- `wilcox_Kruskal.R`：Kruskal-Wallis与两两比较；
- `classify.R` / `dca.r`：暂保留给后续one-vs-rest或multinomial模型的校准、H-L和DCA；
- `surv_R.R`：生存分析，与当前Label 0/1/2不适用。

R脚本运行示例：

```bash
Rscript Analysis/ordinal_feature_auc.R \
  E:/DICOM/results/ordinal_risk_all_patients_feature_label.csv \
  E:/DICOM/results/ordinal_feature_auc_r
```
