# 「一扫三维」平扫胸部 CT 心肺失代偿与慢性气道连续谱联合研究总结（2026-12）

> 📄 **完整学术论文初稿（含双语摘要、IMRaD 全文、Tables 1–7、Figures 1–8 图注与床旁闭式方程）**：**[MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md](MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md)**

本报告记录 `2026-02-seg-normalized`（`383 / 383` 例，100%）归一化全量组学提取闭环，以及将**右心-呼衰轴（肺源性右心-肺血管/呼衰失代偿，`P_RH`）+ 左房-房颤轴（共病源性左房重构与房颤电基质，`P_AF`）+ 气道连续谱（慢性结构性气道连续谱与支扩失代偿，`P_Air`）**整合为统一框架的完整可复现实验结果。

## 1. 复现脚本与产物路径
- **队列级常驻进程池归一化组学提取器**：`compute_cohort_radiomics_batch.py`（与 `compute_patient_radiomics_fast.py` 2,220 列逐项 `max_abs_diff = 0.0`）
- **三方向联合研究与 100% 归一化闭环消融主脚本**：`Analysis/run_unified_three_direction_study.py`
- **模型气道/组学特征权重、单变量 AUC、相关性与临床意义报告管线**：`Analysis/run_three_axis_feature_clinical_report.py`（支持 `--plot-only` 快速重绘）
- **高阶纹理组学四方消融、折外 `L1-LASSO Texture Rad-Score` 增量与最终 `L1-LASSO` 非零特征清单管线**：`Analysis/run_texture_radscore_and_lasso_catalog.py`（支持 `--plot-only` 快速重绘）
- **典型病例真实三维 CT 分割雷达图谱 & 15 特征极简临床床旁列线图验证管线**：`Analysis/run_case_atlas_and_bedside_nomogram.py`（支持 `--plot-only` 快速重绘）
- **多源原始临床表 × 2,088 例原始 DICOM 零错连审计、同期 CT（`≤ 30d`）敏感性分析、客观 `NT-proBNP`/住院危重度/放射科报告一致性与四象限纵向双分离验证（含纯盲态 `2026-02 n=366` 及控制基线已知 ICD 增量检验）管线**：`Analysis/run_linkage_audit_and_clinical_validation.py`（支持 `--skip-sensitivity` 快速重绘 Figure 8）
- **研究汇报 PPT 与四象限动态图解/配音解说视频生成管线**：`Analysis/build_presentation_ppt.py`、`Analysis/build_four_quadrants_explainer_video_and_ppt.py` & `Analysis/build_four_quadrants_narrated_video.py`
- **已闭环的三队列归一化全量组学表（合计 `1,589 / 1,589` 例 = 100%）**：
  - `E:\DICOM\verification_2026_12\normalized_radiomics\2026-05_normalized_radiomics.csv` (`1,106 × 2,220`)
  - `E:\DICOM\verification_2026_12\normalized_radiomics\2026-02_normalized_radiomics.csv` (`383 × 2,220`)
  - `E:\DICOM\verification_2026_12\normalized_radiomics\2026-01_normalized_radiomics.csv` (`100 × 2,220`)
- **联合研究统计表与主图输出目录**：`E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\`
  - `table1_baseline_demographics_and_ct_characteristics.csv`（三队列 `N = 1,589` 人口学、CT 采集参数、ICD-10 器官失代偿终点与定量 CT 基线特征 `Table 1`）
  - `three_axis_normalized_ablation_metrics.csv`（13 项终点 × 2 套特征空间 `Set_Bio_156` vs `Set_Full_100pctNorm_2212` 配对 DeLong 对比）
  - `pure_copd_961_2d_cardiopulmonary_risk_scores.csv` & `pure_copd_961_4quadrant_event_rates.csv`
  - `cross_disease_zeroshot_copd_to_bronchiectasis.csv`
  - `feature_clinical_report\`（9 模型 5 折入选频次与回归系数表、气道特征专项单变量 AUC 榜、8 终点 2,212 维单变量 AUC+BH-FDR 表、26 签名特征 Spearman/Pearson 矩阵及自包含 `report.html/.md`）
  - `texture_and_lasso_catalog\`（`1,425` 维纯高阶纹理四方消融与折外 `Texture Rad-Score` 配对 DeLong 表 `four_tier_texture_radscore_ablation.csv`、10 旗舰模型全部非零 `L1-LASSO` 特征与回归系数详表 `final_lasso_nonzero_features_all_models.csv`、纯纹理 `Rad-Score` 公式表 `pure_texture_lasso_radscore_formulas.csv` 及双主图）
  - `atlas_and_bedside_nomogram\`（盲态外部 `2026-02` 四象限真实 CT 16 靶区分割叠加雷达图谱 `fig_atlas1_four_quadrant_ct_radar.png`、气道连续谱真实 CT+1mm LoG 滤波图谱 `fig_atlas2_airway_continuum_ct_radar.png`、三轴 15 特征床旁列线图 `fig_nomogram_three_axis_bedside_scorecard.png` 及积分公式 `bedside_nomogram_scoring_formulas.json`）
  - `clinical_validation_audit\`（全库 `2,088` 例 DICOM 切片头关联审计表 `../patient_id_dicom_linkage_audit_2088.csv`、`≤30d` 同期 CT 敏感性表 `contemporaneous_ct_sensitivity_30d.csv`、客观生化与零 ICD `NT-proBNP` 预测表 `biochemical_construct_validity_cohort848.csv` & `zero_icd_ntprobnp_prediction_auc.csv`、住院危重度与放射科盲态报告一致性表 `inpatient_acuity_and_radiologist_concordance_961.csv`、前瞻性四象限事件率及校正 Age+Sex+CCI 多因素 OR 表 `longitudinal_multivariable_adjusted_or_cohort848.csv`、纯盲态 `2026-02 (n=366)` 独立多因素 `aOR`/亚临床 `0-Hit` `NT-proBNP`/控制基线已知 ICD 增量表 `blind_2026_02_subclinical_and_baseline_adjusted_validation.csv` 与主图 `Figure 8` `fig_clinical_biochemical_and_longitudinal_quadrant_validation.png`）

## 2. 核心定量结论摘要
1. **解剖尺度-特征模态匹配规律**：在心腔与肺大血管失代偿任务（右心-呼衰轴 & 左房-房颤轴）上，`156` 维纯物理特征集 `Set_Bio` 与 `2,212` 维 100% 归一化全量组学 `Set_Full_100pctNorm` 跨队列盲态外部泛化高度一致（`2026-02` 盲态外部 AUC：多器官失代偿 `0.878–0.894`、呼衰+肺心病 `0.915–0.945`、慢性 II 型呼衰 `0.883–0.891`、房颤 `0.918–0.939`、房颤+心衰 `0.960–0.967`、全人群 961 例零剔除房颤 `0.900–0.902`）；而在肺实质/管周病变主导的气道谱系鉴别（气道连续谱 `Pure J44 vs Pure J47` 及 `J47 + J96`）上，归一化 `LoG(σ=1.0 mm)` 纹理带来显著增量（`0.908 → 0.929`, $P = 0.0141$；`0.896 → 0.934`, $P = 0.0206$）。
2. **双轴四象限正交风险分型（盲态外部 `2026-02` 全员 `N = 370` 零剔除）**：
   - `Q0` 双轴低危代偿型（`63.8%`）：多器官失代偿率仅 `5.9%`；
   - `Q1` 右心-呼衰主导型（`18.1%`）：多器官失代偿 `34.3%`（`J96` 呼衰 `46.3%`、`I27` 肺心病 `43.3%`、`I48` 房颤仅 `6.0%`）；
   - `Q2` 左房-房颤主导型（`4.3%`）：`I48` 房颤高达 `43.8%`（`34.4×`，外部 `01` 达 `66.7%`），而 **`J96` 呼吸衰竭在 `2026-02` 与 `2026-01` 两大盲态外部队列均为 `0.0%`（`0 / 28`）**，实现左心电重构与通气衰竭的正交解耦；
   - `Q3` 双心全局失代偿型（`13.8%`）：任一器官失代偿高达 **`84.3%`**，多器官失代偿达 **`45.1%`**（`Q0` 的 `7.6` 倍，全集多器官率 `51.1%`）。
3. **跨病种零样本机制迁移（`Pure J44 COPD → Pure J47 Bronchiectasis`）**：仅在纯 `J44` COPD 上训练的心肺失代偿模型，零重训直接预测 `604` 例纯 `J47` 支气管扩张患者的呼衰+肺心病（`S2_06`）、肺心病（`S2_03`）与呼吸衰竭（`S2_04`），零样本 AUC 分别达 **`0.984 [0.970, 0.995]`**、**`0.930 [0.893, 0.962]`** 与 **`0.901 [0.861, 0.935]`**。
4. **特征相关性、跨模态耦合与 15 特征极简临床床旁列线图（每轴 Top 5 零重叠指标）**：
   - `AirQuant` 中远端管壁重塑指标（`WA%_G4/G5`、`TD_fwhm_gen5+`）与全部非气道组学最大相关性仅 $|\rho| = 0.24–0.31$，提供独立正交气道几何信息；同时 `aq::Pi10` 与微血管 `Vessel_BV5%` 呈显著负相关（$\rho = -0.365$，气道炎症-低氧微血管修剪偶联），下叶气道容积占比与中下叶 `LoG(1mm)` 异质性显著正相关（$\rho = +0.445$）。
   - 仅保留每轴 5 项零重叠可解释指标（共 15 项特征）构建线性 Logistic 床旁列线图（`0–100` 分标尺）：在盲态外部队列 `2026-02` 上，`Nomogram-RH5`（`PA/Ao容积比 + RA容积 + RV/LV + BV5% + 主气管球形度`）预测呼衰+肺心病 `AUC = 0.941 [0.899, 0.976]`（保留 156 维全模型 **`99.6%`** 性能，DeLong $P = 0.553$；跨病种零样本预测支扩肺心+呼衰 `AUC = 0.980`）、预测多器官失代偿 `AUC = 0.868`（保留 **`98.8%`**，$P = 0.539$）；经 `CTR` 物理边界校准后，`Nomogram-AF5`（`LA容积 + LA球形度 + RA最大跨径 + 心胸比CTR + 心肌球形度`）预测房颤 `AUC = 0.944 [0.894, 0.980]`（保留 **`100.6%`**，$P = 0.602$）、房颤+心衰 `AUC = 0.971 [0.935, 0.994]`（保留 **`100.9%`**）；`Nomogram-Air5`（`RUL气道% + RLL气道% + WA%_G4 + LUL肺气肿% + LLL LoG1mm方差`）时间外推 `AUC = 0.881`（保留 `Set_Bio` **`97.0%`** 性能，较纯物理 5 指标 `0.802` 净增 `+0.079`）。
5. **高阶空间纹理组学四方消融与最终 `L1-LASSO` 精确非零特征谱**：
   - `1,425` 维纯二阶/高阶纹理矩阵（`GLCM/GLRLM/GLSZM/GLDM/NGTDM`，零体积/形状/血管/`AirQuant`）单独建模在气道连续谱 `S2_01` 与 `S2_04` 盲态时间留出集分别达 **`0.880`** 与 **`0.899`**，在盲态 `2026-02` 预测呼衰+肺心病达 **`0.854`**；在 5 项床旁纯物理指标上叠加 1 维折外无泄漏 `L1-LASSO Texture Rad-Score` 使气道连续谱 `S2_01` 盲态 AUC 从 **`0.802` 跃升至 `0.897`（`ΔAUC = +0.095`，配对 DeLong $P = 1.83 \times 10^{-9}$）**，`S2_04` 从 **`0.900` 提升至 `0.918`（$P = 0.0017$）**。
   - 在 `2,212` 维 100% 归一化全池上，最终 `L1-LASSO` 模型分别精确筛出 **`16` 项**（右心-呼衰轴 `S1_19`，盲态 02 `0.932`；`Set_Bio` LASSO 筛出 `20` 项达 `0.945`）、**`17` 项**（右心-呼衰轴 `J96.1`，盲态 02 `0.887`，主气管球形度 `-0.538` 排第 1）、**`8` 项**（左房-房颤轴 `I48` 房颤，盲态 02 `0.930`）、**`47` 项**（气道连续谱 `J44 vs J47`，外推 `0.926`，含 `23` 项高阶纹理占 `43.5%` $|\beta|$）及 **`19` 项**（气道连续谱 `支扩+呼衰`，外推 `0.918`）。
6. **`cohort848` 纵向管线特征底座统一、全库 `2,088` 例物理标尺重校准与 `declared_features_lib.py` 跨平台修复**：
   - `declared_features_lib.py`（及 `mac_pyradiomics/`、`docker-radiomics-full/`、`docker-radiomics-seg/` 四端同步副本）与 `Analysis/recalibrate_declared_and_bar_2088.py` 已在全部 `2,088` 例 3D CT 上统一按真实轴向物理长度 `n_slices * dz` 计算 `Vessel_CSA_mean_mm2` 与等效管径，按临床 Agatston 规范施加 `>= 1.0 mm²` 连通斑块过滤与 `(dz / 3.0)` 层厚因子，完成 `BronchoArtery_Ratio` 全队列重算，并为 `CardioThoracic_Ratio` 增加肺底窄尖伪影屏蔽与 `[0.15, 1.00]` 保护（26 项非 GPU 单元测试全通）。
   - `Analysis/cohort848_dual_branch_loader.py` 为 `cohort848` 全部五支纵向分析脚本接入无破坏性 `--feature-source dual-branch-normalized --include-bar` 参数：在 `848/848` 例患者上，1 年呼吸急性加重再住院嵌套 CV 从纯临床 `0.550` **显著跃升至 `0.627`（`ΔAUC = +0.077`, DeLong $P = 0.0008^{**}$, `cNRI = 0.325`；`May→Feb` 独立外验纯影像达 `0.611`）**，1 年心血管事件嵌套 CV `CT_18` 达 **`0.694`**（`Clinical+CT_18` 达 **`0.705`**, `cNRI = 0.372`），全期心肺复合事件显著升至 **`0.605`（$P = 0.026^{*}$）**。
7. **全库 `2,088` 例原始 DICOM `PatientID` 零错连审计、客观 `NT-proBNP`/住院危重度/放射科一致性与前瞻性双分离预后验证（Table 7 & Figure 8）**：
   - 全部 `2,088` 例 CT 为 `2,088` 位唯一患者（`0` 重复），既有已关联患者原始 DICOM `PatientID == 临床患者id` **`2,057 / 2,057`（`100.00%` 零错连）**，`E:\cohort848.xlsx` 与 `other-info.xlsx` 年龄/性别/`I48`/`I50`/`I27` **`848 / 848`（`100.00%`）一致**；从真实 `.dcm` 切片头找回 `29 / 31` 例旧管线留空 ID（全库可关联率 **`99.90%`**），剔除 `50` 例跨期（`>30d`）扫描后 9 项旗舰模型盲态 `|ΔAUC| ≤ 0.006`。
   - **零 ICD 客观构念验证**：血浆 `NT-proBNP`（`n = 645`）跨 `Q0 → Q3` 跃升近 **10 倍（`144.1 → 228.7 → 1,126.0 → 1,370.0 pg/mL`, Kruskal $P = 1.81 \times 10^{-34}$；盲态 `02` $P = 8.40 \times 10^{-12}$）**，左房-房颤轴 零 ICD 预测 `NT-proBNP ≥ 900 / ≥ 1,800 pg/mL` 达 **`AUC = 0.822 / 0.847`（盲态 `0.801 / 0.828`）**，且在纯盲态 `2026-02` `0-Hit` 亚临床单纯 COPD（无任何 `J96/I27/I50/I48` 编码，`n = 150`）中仍与 `NT-proBNP` 显著正相关（**$\rho = +0.315, P = 8.52 \times 10^{-5}$**）；住院机械通气（`Q1 13.8%` vs `Q2 2.2%`, 右心-呼衰轴 `AUC = 0.754`）与放射科盲态报告（`Q1` 肺动脉增宽 `23.9%` `AUC = 0.829`；`Q2/Q3` 心影增大 `45.7%/54.0%` `AUC = 0.785`、胸水 `41.3%/34.3%`）呈教科书级解剖双分离。
   - **前瞻性纵向双分离（`cohort848`, `n = 848` & 纯盲态 `2026-02`, `n = 366`）**：精确 1 年 KM 曲线显著分层（心肺 Log-Rank $P = 0.0029$、心血管 $P = 0.0061$、呼吸 $P = 0.0136$）；校正 Age + Sex + CCI 后，**`Q2` 独立预测全期心血管事件（`47.1%`, `aOR = 4.93 [2.38–10.19], P = 1.69 × 10⁻⁵`；纯盲态 `02` `56.2%`, `aOR = 5.15 [1.79–14.79], P = 0.0023`，额外控制基线已知 `I48|I50` 后仍达 `aOR = 4.55 [1.51–13.72], P = 0.0071`，而基线 `I48|I50` 本身失去显著性 $P = 0.44$）及 1 年心血管事件（`aOR = 4.21, P = 0.020`；纯盲态 `02` `aOR = 9.92 [2.41–40.87], P = 0.0015`，控制基线 `I48|I50` 后 `aOR = 8.54, P = 0.0059`）**，而 **`Q1` 独立预测 1 年呼吸再住院（`aOR = 1.73 [1.19–2.51], P = 0.0042`；纯盲态 `02` `aOR = 2.60 [1.47–4.61], P = 0.0011`，额外控制基线已知 `J96|I27` 后仍达 `aOR = 1.98 [1.06–3.72], P = 0.032`）及 1 年复合心肺事件（`aOR = 1.81 [1.25–2.60], P = 0.0015`；纯盲态 `02` `aOR = 2.70, P = 0.00055`，控制基线 `J96|I27` 后 `aOR = 1.99, P = 0.028`）**。
