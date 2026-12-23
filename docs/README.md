# COPD 多序列影像组学 + AirQuant 气道特征研究说明

> 研究主题：基于胸部 CT 的 **radiomics + AirQuant(气道/肺气肿/血管)** 特征，在慢阻肺(COPD)三序列队列上做**跨序列外部验证**。
> 日期：2026-08-29（2026-12 完整重启重算与审计报告见 **[VERIFICATION_REPORT_2026_12.md](VERIFICATION_REPORT_2026_12.md)**）　|　代码：见 `Analysis/`　|　报告：`E:\DICOM\reports\` & `E:\DICOM\verification_2026_12\`

---

## 1. 项目概述

利用三个不同批次/年份的慢阻肺胸部 CT 队列（2026-05 训练，2026-01 / 2026-02 外部验证），评估从 CT 影像提取的 radiomics 与 AirQuant 结构化气道指标，在三个分类任务上的**泛化能力**。

- **核心问题**：这些特征在训练队列内是否有效？能否跨序列迁移到另一批 CT 数据？
- **主要发现**：跨序列泛化整体偏弱；但 **J44.0 vs J44.9（感染 vs 稳定）** 与 **COPD_BCOS 的 rad+aq 融合模型** 显示出有意义（虽弱）的信号；单临床影像特征（LAA950/TD/WA/Vessel）在 COPD_BCOS 上可达 AUC≈0.64。

## 2. 数据队列

| 队列 | 例数(特征表) | 来源 | 说明 |
|---|---|---|---|
| 2026-05 | 1106（含 J47 支扩 610） | `E:\DICOM\2026-05-seg\..._integrated_radiomics_aq.csv` | 训练队列；J44 慢阻肺 500 例 |
| 2026-02 | 383 | `E:\DICOM\2026-02-seg\..._integrated_radiomics_aq.csv` | 外部验证；纯 J44 |
| 2026-01 | 100 | `E:\DICOM\2026-01-seg\..._integrated_radiomics_aq.csv` | 外部验证；纯 J44，最干净(缺失1%) |

- **ID 规范**：临床号(`患者id`)与 DICOM `PatientID` 是两套体系，**统一用 `Patient_ID`(长串目录名) join**；数字 PatientID 从 nifti `dicom_info.json` 提取。
- **标签来源**：三队列均以 `主要诊断-ICD码` 派生，口径一致。

## 3. 标签定义（一致口径）

| 标签 | 规则 | 备注 |
|---|---|---|
| `AECOPD` | ICD 前缀 `J44.1*`(急性加重) 或 `J44.0*`(急性下呼吸道感染) → 1；`J44.9*/J44.8*` → 0 | 仅 J44 有效；J47(支扩)=NaN |
| `COPD_BCOS` | 医生标注 `COPD合并支扩==1` → 1，否则 0 | 三队列同口径，阳性率均 ~6% |
| `J44.0 vs J44.9` | `J44.0`(感染) → 1 vs `J44.9`(稳定) → 0 | 阳性率最均衡(02 达 40%) |

分布：
| 任务 | 2026-05 | 2026-02 | 2026-01 |
|---|---|---|---|
| AECOPD | 264/84 (76%) | 309/61 (84%) | 82/16 (84%) |
| COPD_BCOS | 46/652 (7%) | 22/348 (6%) | 6/92 (6%) |
| J44.0 vs J44.9 | 32/84 (28%) | 40/60 (40%) | 6/16 (27%) |

## 4. 特征工程

- **radiomics**：pyRadiomics 纹理/形态/小波（器官分割内）。
- **AirQuant(aq)**：气道（`TD_/WA_/Din_/Dout_/wall_/blur_/Pi10`）、肺气肿（`Lobe_*_LAA950_pct`/`Perc15_HU`）、血管（`Vessel_*`）。
- **特征对齐（重要）**：2026-02/05 原表含大量**非胸部扩展器官**特征（`adrenal_gland/kidney/vertebrae/rib/hip` 等，缺失率高且与胸部研究无关），已按 **2026-01 胸部标准**规约，三队列统一为 **2273 个密度一致特征**（脚本 `clean_to_2026_01_standard.py`）。
- **缺失处理**：剔除 >50% 缺失列；余下中位数填补（`fillna(median).fillna(0)`）。

## 5. 方法

- **模型**：Logistic Regression（liblinear, `class_weight=balanced`, C=1.0）。
- **内部验证**：2026-05 内 5 折分层 CV。
- **外部验证**：2026-05 全量训练 → 预测 2026-01 / 2026-02，报告 AUC。
- **特征筛选**：单变量 AUC（向量化 rank 法）TopK；融合 `radTop100 + aqTop20`。
- **置信区间**：测试集 bootstrap 重采样 500 次。
- **不平衡**：多数类下采样(balanced) 对比。

## 6. 结果汇总

### 6.1 对齐后外部验证（训练 2026-05）

| 任务 | 配置 | 05 CV | 02 外验 | 01 外验 |
|---|---|---|---|---|
| AECOPD | rad+aq 全量 | 0.565 | 0.525 | 0.575 |
| | radTop100+aqTop20 | 0.534 | 0.549 | 0.627 |
| COPD_BCOS | rad+aq 全量 | 0.479 | 0.501 | 0.631 |
| | **radTop100+aqTop20** | 0.660 | **0.576** | **0.677** |
| J44.0 vs J44.9 | rad+aq 全量 | 0.591 | **0.626** | **0.656** |
| | radTop100+aqTop20 | 0.688 | 0.514 | 0.438 |

### 6.2 临床影像单特征 AUC（2026-05 训练集）

**COPD_BCOS（最强）**：`TD_fwhm_all` 0.644、`Lobe_RLL_LAA950_pct`(肺气肿) 0.643、`Vessel_Junction_Count` 0.641、`WA_pct_all` 0.637、`Lobe_LLL_LAA950_pct` 0.635
**J44.0 vs J44.9**：`Vessel_Tortuosity_Mean` 0.632、`Lobe_RLL_Perc15_HU` 0.626、`wall_hu_kurt` 0.610
**AECOPD**：弱（最高 0.563）

### 6.3 Bootstrap 95%CI（radTop100+aqTop20 融合）

| 任务 | 02 外验 | 01 外验 |
|---|---|---|
| J44.0 vs J44.9 | 0.624 [**0.510**, 0.720] | 0.656 [0.319, 1.000] |
| COPD_BCOS | 0.603 [0.481, 0.722] | 0.693 [0.537, 0.855] |
| AECOPD | 0.570 [0.495, 0.653] | 0.621 [0.476, 0.768] |

> 唯一统计显著（CI 下界 > 0.5）的是 **J44.0 vs J44.9 → 2026-02**。

### 6.4 aq 特征单独评估

| 任务 | aq 单变量有信号数 | aq-only CV | 说明 |
|---|---|---|---|
| COPD_BCOS | **60/106** | 0.532 | TD_fwhm/LAA950/WA_pct 强 |
| J44.0 vs J44.9 | 58/106 | 0.576 | Vessel/Perc15 强 |
| AECOPD | 8/106 | 0.497 | 基本无信号 |

## 7. 结论与局限

**结论**
1. 跨序列泛化整体偏弱（多数外验 AUC 0.5–0.6），提示特征存在队列特异性/过拟合。
2. **J44.0 vs J44.9** 是唯一统计显著的任务（02 外验 0.624，CI 下界 >0.5）。
3. **aq 特征并非无用**：COPD_BCOS 上 `radTop100+aqTop20` 融合（01=0.677）优于 rad 全量；单临床特征（肺气肿 LAA950、气道 TD/WA、血管）即达 AUC≈0.64，影像表型符合病理。
4. **特征筛选 > 全量**：rad 全量(2157 维)过拟合，精选 Top100+aqTop20 泛化更好。

**局限**
- 样本不平衡严重（AECOPD 阳性 76-84%、COPD_BCOS 阳性仅 6%）；2026-01 阳性极少（COPD_BCOS 6 例、J44.0 6 例），CI 极宽。
- 扩展器官特征缺失率高，已剔除；但 2026-01 未算 `Vessel_/Lobe_` 完整集（已用其标准规约）。
- 标签由 ICD 码派生，无文本诊断交叉验证。
- 建议补充稳定期(J44.9)与支扩阳性样本；考虑 ComBat/域适应缓解跨序列偏移。

## 8. 复现指南

1. 环境：`conda activate copd-radiomics`（Python 3.10）。
2. 按 `Analysis/README.md` 的流程 ①→⑦ 执行：
   - 标签一致化 → 2026-01 整合 → PatientID 转数字 → 规约胸部标准 → 补标签 → 三队列外验 → 补充分析/报告。
3. 每个脚本都有 `用法: python xxx.py` 注释。
4. 输出均落在 `E:\DICOM\reports\`（HTML 自包含）+ 各序列 `2026-0x-seg\`（中间表/log）。

## 9. 产物清单（`E:\DICOM\reports\`）

| 文件 | 内容 |
|---|---|
| `report_COPD_final.html/.md` | **综合正式报告**（摘要/方法/结果/结论 + 对齐验证 + 临床单变量） |
| `report_balanced_3cohort.html/.md` | 均衡任务 + TopK + Bootstrap 报告 |
| `report_aligned3cohort.html/.md` | 对齐后三队列外验 + 临床单变量 |
| `report_aq_fusion.html/.md` | rad+aqTopK 融合对比 |
| `clinical_uni_aligned.csv` | 93 临床特征 × 3 任务单变量 AUC |
| `copd_bcos_radtop100_features.csv` / `copd_bcos_aqtop20_features.csv` | 最优模型特征清单 |
| `missing_patients.csv` / `missing_stats.log` | 缺失/补跑清单 |

---

## 10. 后续演进研究（2026-08-30 ~ 2026-11-12）

在完成上述三序列（2026-01/02/05）横断面外部验证后，项目围绕**病种拓展、阶梯风险分层、临床检查文本结构化、以及纵向随访事件预测**推进了四个阶段的工作：

### 10.1 2026-04 哮喘队列初步探索（2026-08-30）

- **数据与对齐**：`2026-04` 组学表 500 行中有 **493 例**成功与 `Asthma.xlsx` 患者 ID 匹配，主诊断均属 `J45.x/J46.x` 哮喘编码。
- **分析入口**：根目录 [analyze_2026_04.py](../analyze_2026_04.py) 与 [Analysis/analyze_2026_04.py](../Analysis/analyze_2026_04.py)，输出 [report_2026_04.md](../report_2026_04.md)。
- **主要结果**：在 2250 个候选特征中，主标签 `asthma_acute_text`（52/493 阳性）经 BH-FDR 校正后无 `<0.05` 特征；探索性编码表型 `J45_903_vs_other`（287/493）有 639 个 FDR `<0.05` 特征。

### 10.2 四序列阶梯式 AE 风险、Strategy A/B 与保护区工程（2026-08-30 ~ 09-01）

- **研究重构**：合并 `2026-01 / 02 / 04 / 05` 四序列（`n=1536`、2267 维对齐特征，[build_ordinal_risk_cohort.py](../Analysis/build_ordinal_risk_cohort.py)），构建阶梯标签 `0/1/2` 并在**留一队列交叉验证（LOCO）**下对比 LASSO、Linear/RBF SVM 与 XGBoost。
- **两套临床部署策略**（[lasso_svm_strategy_ab.py](../Analysis/lasso_svm_strategy_ab.py)、[Rscripts/strategy_ab_summary.json](../Rscripts/strategy_ab_summary.json)）：
  - **Strategy A（`Label 0 vs 1+2` 积极筛查，n=1536）**：LASSO AUC `0.732`（95%CI `[0.706, 0.759]`），SVM AUC `0.731`（`[0.705, 0.758]`）。
  - **Strategy B（仅用 `0 vs 2` 训练并将 `Label 1` 视为灰区，n=1432）**：LASSO AUC `0.738`（`[0.712, 0.765]`），SVM AUC `0.679`（`[0.651, 0.706]`）；held-out `Label 1`（`n=104`）预测风险均值 `0.504`，其中 `37.5%` 落在 `[0.4, 0.6]` 灰区。
- **关键方法学发现**：
  - **扫描协议强度混杂**（[intensity_confounder_check.py](../Analysis/intensity_confounder_check.py)、[optimize_lasso_svm_binary.py](../Analysis/optimize_lasso_svm_binary.py)）：朴素全局 top-25 筛选会被 `firstorder_Energy / TotalEnergy` 霸占，做队内标准化后 AUC 塌缩至 `~0.55`；采用 `RobustScaler` + 折内 Mann-Whitney/FDR + Spearman `r < 0.90` 去冗余 + L1 LASSO 后显著缓解。
  - **保护区复合工程**（[declared_eng.py](../Analysis/declared_eng.py)、[report_declared_protected.py](../Analysis/report_declared_protected.py)、[report_final.py](../Analysis/report_final.py)）：将 9 项申报补算特征压缩为 5 个临床域 z-score 复合分（`PAH_vascular`、`CAC_score`、`FatInflam_score`、`CTR_score`、`BAR_score`），再联合 `Pi10`、`Vessel_BV5_pct`、`Vessel_BV10_pct` 构成 8 项保护区强制进入模型，避免冗余信号稀释线性边界。

### 10.3 临床检查文本规则量化管线（2026-09-28）

- **脚本与标准**：[extract_exam_quantified_csv.py](../extract_exam_quantified_csv.py) → [make_compact_exam_features.py](../make_compact_exam_features.py)，评分规范见 [quantified_exam_scoring_standards.md](../quantified_exam_scoring_standards.md)。
- **提取范围**：从心电图（ECG）、心脏超声（Echo）与支气管镜报告文本中，经分句与局部否定过滤提取三值状态标志（`1` 明确存在 / `0` 明确否定 / 空值未提及）、瓣膜反流 1–6 级有序严重度、QRS 时限（含比较符）、`PASP`、支气管镜生命体征、灌洗回收率与活检次数，输出宽表与精简表。

### 10.4 `cohort848` 纵向心肺事件与 CT 表型增量价值研究（2026-11-11 ~ 11-12）

- **队列与结局**（[cohort848_ct_phenotype_incremental.py](../Analysis/cohort848_ct_phenotype_incremental.py)、[cohort848_one_year_incremental.py](../Analysis/cohort848_one_year_incremental.py)、[cohort848_all_event_incremental.py](../Analysis/cohort848_all_event_incremental.py)）：
  - 基于医师整理的 848 例纯 COPD 队列（`2026-05` 482 例 + `2026-02` 366 例），精确 1:1 对齐至 2089 行特征合并表。
  - **1 年事件（≤365 天）**：呼吸事件 `y_resp` 230/848（27.1%）、心血管事件 `y_cardio` 31/848（3.7%）、心肺并集 `cp_365` 254/848（30.0%）。
  - **全随访期事件**：呼吸 448/848、心血管 127/848、心肺并集 501/848（注：400 例呼吸对照和 721 例心血管对照缺失精确事件/删失日期）。
- **核心发现（为何从“全量组学”收敛到“预设 4 轴表型”）**：
  1. **直接用全量 2280 维组学预测 1 年事件泛化弱**（[analyze_cohort848_events.py](../Analysis/analyze_cohort848_events.py)）：嵌套 5 折 CV 下 1 年 `y_cp` AUC `0.541–0.557`、`y_resp` `0.545–0.570`、`y_cardio` `0.581–0.619`；时间分化任务 `late_vs_early_cp` 仅 `0.502–0.537`。
  2. **预设 17 项 CT 结构-功能表型（肺实质 / 气道 / 血管 / 心脏四轴）联合 10 项临床变量展现出真实增量价值**（[cohort848_one_year_incremental/nested_cv_metrics.csv](../Analysis/cohort848_one_year_incremental/nested_cv_metrics.csv)）：
     - **1 年呼吸事件（LASSO-Logistic）**：`Clinical` AUC `0.568`（`0.521–0.615`）→ `Clinical+CT` **`0.616`**（`0.574–0.658`），配对 **ΔAUC `+0.047`（`0.005–0.090`），DeLong `p = 0.0355`**，连续 NRI `0.257`，IDI `0.019`；`2026-05` 训练 → `2026-02` 外验 `0.564 → 0.600`。
     - **1 年心血管事件（LASSO-Logistic）**：`Clinical` AUC `0.642` → `Clinical+CT` **`0.699`**（`0.610–0.775`），ΔAUC `+0.057`（`-0.001–0.126`，DeLong `p = 0.0887`，受限于 31 例事件）；May→Feb 外验 `0.665 → 0.682`。
     - **全随访期事件**（[cohort848_all_event_incremental.py](../Analysis/cohort848_all_event_incremental.py)）：纯 `CT_all` 在全期呼吸（`0.609` vs `0.548`）与全期心血管（`0.612` vs `0.584`）上亦高于 `Clinical` 基线。
- **前瞻性转化规划**：基于现有局限（对照组缺少随访删失时间、1 年心血管事件率仅 ~3.7%），形成 [cohort848_longitudinal_collection_plan.md](../Analysis/cohort848_longitudinal_collection_plan.md) 与总结报告生成脚本 [build_cohort848_longitudinal_summary_report.py](../Analysis/build_cohort848_longitudinal_summary_report.py)，明确安定/急性入组时间锚点、Andersen–Gill / PWP 重复住院建模与多中心扩充目标。
