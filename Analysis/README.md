# COPD 多序列影像与纵向心肺事件分析脚本总览

> 📖 研究背景、方法与主要结论详见 **[../docs/README.md](../docs/README.md)**；核心模块逻辑与代码审计见 **[../docs/ARCHITECTURE_AND_DEEP_DIVE.md](../docs/ARCHITECTURE_AND_DEEP_DIVE.md)**。

本目录按研究推进阶段存放 **五条临床分析主线** 的可执行脚本与研究文档：

1. **三队列（2026-01 / 02 / 05）COPD 跨序列外部验证**（§1–§2）
2. **2026-04 哮喘队列探索入口**（§6）
3. **四序列阶梯式 AE 风险（Ordinal 0/1/2 · Strategy A/B · 保护区工程）**（§7）
4. **`cohort848` 纵向心肺事件与 CT 表型增量价值研究**（§8，**最新主线**）
5. **`2026-05` 单队列早期专项探索**（§9）

## 0. 环境与数据

- **Python**: `C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe`（Python 3.10；pyRadiomics/sklearn/scipy/pandas/matplotlib）
- **数据路径**（绝对路径，Windows）：
  - 特征表：
    - `E:\DICOM\2026-05-seg\2026-05-integrated_radiomics_aq.csv`（1106 行 × 4964 列）
    - `E:\DICOM\2026-02-seg\2026-02-integrated_radiomics_aq.csv`（383 行 × 4580 列）
    - `E:\DICOM\2026-01-seg\2026-01-integrated_radiomics_aq.csv`（100 行 × 2280 列，`integrate_2026_01.py` 生成）
  - 标签源（ICD 码）：
    - 2026-05：`E:\DICOM\2026-05\2026-5-9-overlap.xlsx`
    - 2026-02：`E:\DICOM\2026-02-seg\2026-2提取.xlsx`
    - 2026-01：`E:\DICOM\2026-01\2026-1标注信息.xlsx`
  - 数字 PatientID：各序列 `*-nifti\*\*_dicom_info.json` 的 `Series[].Patient.PatientID`
- **输出目录**：`E:\DICOM\reports\`（HTML/MD 报告 + `figs\`）、`E:\DICOM\2026-0x-seg\`（中间表/log）
- **join 键**：一律用 `Patient_ID`（长串目录名）；**不要**用 `PatientID`（临床号与 DICOM 号是两套体系）

## 1. 处理流程（按序执行）

```
① 标签一致化        build_bcos_labels_consistent.py      → labels_ae_bcos_2026_05/02.csv
② 2026-01 整合      integrate_2026_01.py                 → 2026-01-integrated_radiomics_aq.csv
③ PatientID 转数字  convert_pid_to_numeric_v2.py <02|05>  → *_numid.csv + <tag>_pid_map.csv
④ 规约到胸部标准    clean_to_2026_01_standard.py         → *_aligned01.csv（剔除肾上腺/肾/椎体等非胸部器官）
⑤ 补标签列          add_labels_to_aligned.py             → *_aligned01_labeled.csv
⑥ 三队列外部验证    run_3cohort_aligned.py               → 外验 AUC + 临床单变量 AUC
⑦ 补充分析/报告     run_aq_only / run_fusion_aqtopk / run_fusion_boot_ci / run_bootstrap_balance /
                    run_topk_generalization / missing_stats / run_report_balanced / run_final_report
```

> 📌 **申报清单补算特征**（不在此目录，见根 `README.md` §5.1）：根目录
> `compute_declared_features.py`（基于已有 16 掩膜 + 原始 HU CT 多进程补算 12 个缺失特征：
> 肺血管体积/CSA、PA 直径/支气管-血管比、CAC Agatston/MS、心包脂肪体积/密度、FAI、
> 主动脉外径/壁厚、心胸比）→ `merge_declared_features.py`（并入
> `E:\DICOM\results\patients_feature_label.csv` 与 ordinal 建模表，按 PatientID，.bak 备份）。
> 新前缀（`EpiFat_/FAI_/Aorta_/BronchoArtery_/CardioThoracic_`）已加入 `is_feature()` 白名单，
> 下游 LASSO/SVM 建模自动纳入。

## 2. 脚本清单

| 脚本 | 用法 | 输入 | 输出 |
|---|---|---|---|
| `build_bcos_labels_consistent.py` | `python build_bcos_labels_consistent.py` | 三序列 xlsx/overlap | `labels_ae_bcos_*_csv`（含 `ICD/AECOPD/COPD_BCOS`） |
| `integrate_2026_01.py` | `python integrate_2026_01.py` | 2026-01 radiomics JSON + airway CSV + 标签 | `2026-01-integrated_radiomics_aq.csv` |
| `convert_pid_to_numeric_v2.py` | `python convert_pid_to_numeric_v2.py <02\|05>` | integrated CSV + nifti json | `*_numid.csv`、`<tag>_pid_map.csv` |
| `clean_to_2026_01_standard.py` | `python clean_to_2026_01_standard.py` | 02/05 integrated | `*_aligned01.csv`（2273 胸部特征） |
| `add_labels_to_aligned.py` | `python add_labels_to_aligned.py` | aligned01 + labels | `*_aligned01_labeled.csv` |
| `run_3cohort_aligned.py` | `python run_3cohort_aligned.py` | 三份 aligned01_labeled | `report_aligned3cohort.html/.md`、`clinical_uni_aligned.csv` |
| `run_final_report.py` | `python run_final_report.py` | 各结果 CSV | `report_COPD_final.html/.md`（综合报告）+ 特征清单 |
| `run_aq_only.py` | `python run_aq_only.py` | 三队列 + labels | `aq_only.log`（aq 单独评估） |
| `run_fusion_aqtopk.py` | `python run_fusion_aqtopk.py` | 三队列 + labels | `report_aq_fusion.html/.md`、`aq_fusion_results.csv` |
| `run_fusion_boot_ci.py` | `python run_fusion_boot_ci.py` | 融合模型 | `fusion_boot_ci.csv` + 森林图 |
| `run_bootstrap_balance.py` | `python run_bootstrap_balance.py` | 三队列 | `bootstrap_balance_results.csv` + 森林图 |
| `run_topk_generalization.py` | `python run_topk_generalization.py` | 三队列 | `topk_gen.log`（TopK 外验） |
| `missing_stats.py` | `python missing_stats.py` | 三特征表 | `missing_stats.log`、`missing_patients.csv` |
| `run_report_balanced.py` | `python run_report_balanced.py` | 各结果 | `report_balanced_3cohort.html/.md` |

### 2.1 补充/早期脚本（同一项目）

| 脚本 | 说明 |
|---|---|
| `run_bcos_validate_consistent.py` | 一致 ICD 标签下 2026-05→02 外部验证（早期版，被 `run_3cohort_aligned.py` 取代） |
| `run_bcos_validate_j44.py` | COPD_BCOS 任务仅限 J44 的 CV+外验 |
| `run_3cohort_validate.py` | 早期三队列外验（被 `run_3cohort_aligned.py` 取代） |
| `run_bcos_study_2026_05(_v2).py` / `run_bcos_finish.py` | COPD+BCOS 特征筛选研究（Top100、CV 0.698 来源） |
| `rerun_2026_05_internal.py` / `rerun_2026_05_bcos_task.py` | 2026-05 内部任务重现（验证旧效果是否还在） |

## 3. 标签口径（一致）

| 标签 | 定义 | 备注 |
|---|---|---|
| `AECOPD` | 主要诊断-ICD码 前缀 `J44.1*`(急性加重) 或 `J44.0*`(急性下呼吸道感染) → 1；`J44.9*/J44.8*` → 0 | 仅 J44(COPD) 有效；J47(支扩) 为 NaN |
| `COPD_BCOS` | 医生标注 `COPD合并支扩==1` → 1，否则 0 | 三序列同口径，但患病率差异大(6%) |
| `J44.0 vs J44.9` | `J44.0` → 1 vs `J44.9` → 0（最均衡的候选任务） | 仅 J44 内 |

## 4. 关键结论（截至 2026-08-29）

1. **跨序列泛化总体偏弱**（多数外验 AUC 0.5–0.6）；`J44.0 vs J44.9 → 2026-02` 外验 0.624，95%CI **[0.510,0.720] 下界 >0.5**，是唯一统计显著的任务。
2. **aq(AirQuant) 特征可用且与 rad 互补**：COPD_BCOS 上 `radTop100+aqTop20` 融合外验 02=0.576 / 01=0.677，优于 rad 全量。
3. **单临床影像特征分辨力**：COPD_BCOS 上 `LAA950`(肺气肿 0.64)、`TD_fwhm`(0.64)、`Vessel_Junction`(0.64)、`WA_pct`(0.64) 单个即可达 AUC≈0.64。
4. **2026-02/05 原表扩展器官特征(肾上腺/肾/椎体/肋骨等)缺失率高**，已按 2026-01 胸部标准规约（2273 密集特征）。
5. 建议补充稳定期(J44.9)与支扩阳性样本缓解不平衡。

## 5. 注意

- 本机有"长时程重 DataFrame 操作会被静默 kill"的问题 → 大表读写建议用分块(chunksize)；避免逐特征 scipy 循环（用向量化 rank AUC 或 sklearn）。
- 2026-05 的 AECOPD 标签只在 J44 内定义（758 例 J47 为 NaN），建模前先过滤。
- 报告输出到 `E:\DICOM\reports\`（HTML 自包含，图已 base64 内嵌）。

---

## 6. 2026-04 哮喘队列分析（`analyze_2026_04.py`）

- [`analyze_2026_04.py`](analyze_2026_04.py)：调用根目录 [`../analyze_2026_04.py`](../analyze_2026_04.py) 执行 493 例哮喘患者的单变量 AUC 与标签分布统计，并将生成的 [`../report_2026_04.md`](../report_2026_04.md) 转为独立嵌入图像的 HTML 报告。

---

## 7. 四序列阶梯式 AE 风险、Strategy A/B 与保护区工程

### 7.1 队列构建与单变量评估
| 脚本 / 文档 | 用途 |
|---|---|
| `build_ordinal_risk_cohort.py` | 合并 `2026-01 / 02 / 04 / 05` 四序列并按 PatientID 对齐，输出 `ordinal_risk_all_patients_feature_label.csv` |
| `ordinal_feature_auc_report.py` / `ordinal_feature_auc.R` | 三分类 AE 风险单变量 OVR AUC、两两 AUC、Wilcoxon / Kruskal-Wallis 与 BH-FDR 报告（说明见 [README_ordinal_feature_analysis.md](README_ordinal_feature_analysis.md)） |

### 7.2 嵌套留一队列（LOCO）建模与 Strategy A/B
| 脚本 / 文档 | 用途 |
|---|---|
| `lasso_svm_ordinal.py` / `lasso_svm_nested.py` | 三分类 LASSO → SVM（嵌套 LOCO 验证，含 `is_feature()` 白名单与 FDR+Spearman 筛选；说明见 [README_lasso_svm_ordinal.md](README_lasso_svm_ordinal.md)） |
| `xgboost_ordinal.py` / `xgboost_strategy_ab.py` | 对应三分类与 Strategy A/B 的 XGBoost 对照模型（说明见 [README_xgboost_ordinal.md](README_xgboost_ordinal.md)） |
| `lasso_svm_binary.py` / `lasso_svm_strategy_ab.py` | 二分类 Strategy A（`0 vs 1+2`）与 Strategy B（`0 vs 2`，`Label 1` 作灰区风险评分） |
| `run_strategy_A_alert.py` / `run_strategy_B_drop_predict.py` | Strategy A 与 Strategy B 的快捷调用入口 |
| `finalize_lasso_svm_nested.py` / `generate_lasso_svm_initial_report.py` / `full_feature_selection_report.py` | 嵌套 LASSO-SVM 汇总与初版/全量特征筛选报告 |

### 7.3 强度混杂排查、敏感性分析与保护区特征工程
| 脚本 | 用途 |
|---|---|
| `intensity_confounder_check.py` / `scan_param_audit.py` | 排查 `firstorder_Energy/TotalEnergy` 扫描协议混杂与四序列 CT 扫描参数审计 |
| `harmonize_retrain_report.py` / `smote_sensitivity_ordinal.py` / `finalize_smote_sensitivity.py` | 跨队列协调重训及折内 SMOTE 过采样敏感性对比 |
| `top25_glmnet_vs_svm.py` / `svm_lasso_topk_alpha.py` / `svm_opt_experiment.py` / `topk_svm_full_report.py` | Fixed Top-25、Elastic-Net `alpha` 与 SVM 预处理/核参数对照实验（对应 [../Rscripts/svm_lasso_top25_strategy_ab.R](../Rscripts/svm_lasso_top25_strategy_ab.R)） |
| `optimize_lasso_svm_binary.py` / `report_optimized_lasso_svm.py` | 基于 `RobustScaler` / L1 / Elastic-Net 与 `PROTECTED` 保护区的受控优化与报告 |
| `declared_eng.py` / `optimize_declared_eng.py` | 将 9 项申报特征压缩为 5 项 z-score 复合分（+ `Pi10/BV5/BV10` 组成 8 项保护区） |
| `report_declared_protected.py` / `report_final.py` | 保护区联合组学+AQ 综合报告（单变量 AUC、ROC、混淆矩阵、相关热图、灰区分布与临床意义表） |

---

## 8. `cohort848` 纵向心肺事件与 CT 表型增量研究（最新）

> 核心方法与前瞻计划见 [`cohort848_longitudinal_collection_plan.md`](cohort848_longitudinal_collection_plan.md)。  
> **双分支归一化与 100% 破环气道统一底座（`cohort848_dual_branch_loader.py`）**：以下五支分析脚本默认保持 `--feature-source legacy`（100% 复现历史未归一化基线，不覆盖既有目录），传入 **`--feature-source dual-branch-normalized`**（可选加 `--include-bar` 纳入 `BronchoArtery_Ratio` 构成 18 项表型）即可一键切换至「`1×1×1 mm³ + σ=0.5 mm + 25-HU` 100% 归一化组学 + 连续 HU 钙化双分支保护 + `kernel=0` 树干优先破环 100% 恢复 `AirQuant` + `0 Energy` 去混杂」统一新特征底座，并自动输出至 `*_dual_branch_normalized/` 独立子目录。

| 脚本 | 用途 | 输出目录 |
|---|---|---|
| `cohort848_dual_branch_loader.py` | 共享双分支特征升级加载器：将 848 例患者无损对齐至 `05+02` 100% 归一化组学与 100% 破环 `AirQuant` 表，保护连续 HU 钙化并施加 `CTR` 边界保护与 `0 Energy` 过滤 | —（供下述 5 支管线调用） |
| `analyze_cohort848_events.py` | 对 848 例队列（2026-05 + 2026-02）直接用全量组学做全期/1年/`late_vs_early_cp` 嵌套 CV 与跨队列验证（支持 `--feature-source dual-branch-normalized`） | `cohort848_event_radiomics*/`、`cohort848_one_year_radiomics*/` |
| `cohort848_ct_phenotype_incremental.py` | **主基座**：10 项临床变量 vs 预设 4 轴 17/18 项 CT 表型（实质/气道/血管/心脏）在 180 天/1 年事件上的配对嵌套 CV、DeLong、NRI/IDI、DCA 与构造效度分析（支持 `--feature-source dual-branch-normalized --include-bar`） | `cohort848_ct_phenotype_incremental*/` |
| `cohort848_one_year_incremental.py` | 1 年呼吸 / 心血管 / 并集事件专项配对嵌套 CV + May 训练 → Feb 外部验证（支持 `--feature-source dual-branch-normalized --include-bar`） | `cohort848_one_year_incremental*/` |
| `cohort848_all_event_incremental.py` | 全随访期呼吸 / 心血管 / 并集事件的临床 vs CT 增量分析与 DCA（支持 `--feature-source dual-branch-normalized --include-bar`） | `cohort848_all_event_incremental*/` |
| `cohort848_may_train_feb_validate.py` | 严格时间/批次留出验证（`2026-05` 全量调参训练 → `2026-02` 独立验证，支持 `--feature-source dual-branch-normalized`） | `cohort848_may_train_feb_validate*/` |
| `build_cohort848_longitudinal_summary_report.py` | 汇总 1 年与全期增量对比及样本量测算，生成自包含 HTML 汇总报告 | `cohort848_longitudinal_summary_report.html` |

---

## 9. `2026-05` 单队列专项早期探索脚本

从根目录归集至本目录的单队列早期分析脚本（读取 `seg_results` 等早期中间产物）：
- `run_bcos_2026_05.py` / `run_bcos_phenotype_2026_05.py`：BCOS（慢阻肺合并支扩）表型及急性加重判别
- `run_copd_acute_2026_05.py` / `run_copd_ae_cause_2026_05.py` / `run_aecause_topmodel_2026_05.py`：COPD 急性期与加重诱因判别
- `run_bronch_hemoptysis_2026_05.py` / `run_hemoptysis_topmodel_2026_05.py`：支气管扩张伴咯血风险模型
- `run_vessel_boost_2026_05.py` / `run_nsfc_2026_05.py` / `run_night_seg.py`：肺血管特征增强、基金预实验与夜间批量分割脚本

---

## 10. 「一扫三轴」100% 归一化闭环、心肺四象限与床旁极简列线图联合研究（2026-12）

> 完整学术论文初稿见 [`../docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md`](../docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md)；详细实验结论见 [`../docs/UNIFIED_THREE_DIRECTION_STUDY_2026_12.md`](../docs/UNIFIED_THREE_DIRECTION_STUDY_2026_12.md)；队列级常驻进程池归一化组学批提取器见根目录 [`../compute_cohort_radiomics_batch.py`](../compute_cohort_radiomics_batch.py)。

| 脚本 | 用途 | 输出目录 (`E:\DICOM\reports\feature_selection_ordinal_ae\`) |
|---|---|---|
| `run_icd_high_auc_phenotyping.py` | 纯疾病域内 ICD-10 客观器官失代偿表型高 AUC 无泄露嵌套建模、盲态外部队列校准与 Z-score 去中心化 LOCO 验证 | `icd_high_auc_phenotyping/` |
| `run_unified_three_direction_study.py` | 三队列 `1,589` 例 100% 归一化闭环消融（`Set_Bio` 156 维 vs `Set_Full_100pctNorm` 2,212 维）、二维正交心肺四象限（`Q0–Q3`）、DCA 净获益与 `COPD → 支扩` 跨病种零样本迁移 | `unified_three_direction_study/` |
| `run_three_axis_feature_clinical_report.py` | 三轴模型入选气道特征（`AirQuant` + 中央/分叶气道）与组学特征 5 折频次/权重提取、全集 2,212 维单变量 AUC+BH-FDR、Spearman/Pearson 相关性与临床意义双格式报告 | `unified_three_direction_study/feature_clinical_report/` |
| `run_texture_radscore_and_lasso_catalog.py` | `1,425` 维纯高阶空间纹理组学（`GLCM/GLRLM/GLSZM/GLDM/NGTDM`）四方消融、折外无泄漏 `L1-LASSO Texture Rad-Score` 边际增益检验及 10 旗舰模型最终 `L1-LASSO` 精确非零系数导出 | `unified_three_direction_study/texture_and_lasso_catalog/` |
| `run_case_atlas_and_bedside_nomogram.py` | 代表性患者真实 3D CT 16 靶区分割叠加 + 1mm LoG 滤波 + 六维表型雷达图谱（盲态 `2026-02` 四象限 & `2026-05` 气道连续谱），以及三轴 15 特征（每轴 5 项零重叠）临床床旁列线图外部验证 | `unified_three_direction_study/atlas_and_bedside_nomogram/` |
