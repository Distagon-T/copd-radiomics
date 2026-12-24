# 「一扫三轴」平扫胸部 CT 心肺失代偿与慢性气道连续谱联合研究总结（2026-12）

本报告记录 `2026-02-seg-normalized`（`383 / 383` 例，100%）归一化全量组学提取闭环，以及将**方向 A（右心-肺血管/呼衰失代偿轴）+ 方向 B（左房/心室重构与房颤轴）+ 方向 C（慢性结构性气道连续谱与支扩失代偿轴）**整合为统一框架的完整可复现实验结果。

## 1. 复现脚本与产物路径
- **队列级常驻进程池归一化组学提取器**：`compute_cohort_radiomics_batch.py`（与 `compute_patient_radiomics_fast.py` 2,220 列逐项 `max_abs_diff = 0.0`）
- **三方向联合研究与 100% 归一化闭环消融主脚本**：`Analysis/run_unified_three_direction_study.py`
- **模型气道/组学特征权重、单变量 AUC、相关性与临床意义报告管线**：`Analysis/run_three_axis_feature_clinical_report.py`（支持 `--plot-only` 快速重绘）
- **典型病例真实三维 CT 分割雷达图谱 & 15 特征极简临床床旁列线图验证管线**：`Analysis/run_case_atlas_and_bedside_nomogram.py`（支持 `--plot-only` 快速重绘）
- **已闭环的三队列归一化全量组学表（合计 `1,589 / 1,589` 例 = 100%）**：
  - `E:\DICOM\verification_2026_12\normalized_radiomics\2026-05_normalized_radiomics.csv` (`1,106 × 2,220`)
  - `E:\DICOM\verification_2026_12\normalized_radiomics\2026-02_normalized_radiomics.csv` (`383 × 2,220`)
  - `E:\DICOM\verification_2026_12\normalized_radiomics\2026-01_normalized_radiomics.csv` (`100 × 2,220`)
- **联合研究统计表与主图输出目录**：`E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\`
  - `three_axis_normalized_ablation_metrics.csv`（13 项终点 × 2 套特征空间 `Set_Bio_156` vs `Set_Full_100pctNorm_2212` 配对 DeLong 对比）
  - `pure_copd_961_2d_cardiopulmonary_risk_scores.csv` & `pure_copd_961_4quadrant_event_rates.csv`
  - `cross_disease_zeroshot_copd_to_bronchiectasis.csv`
  - `feature_clinical_report\`（9 模型 5 折入选频次与回归系数表、气道特征专项单变量 AUC 榜、8 终点 2,212 维单变量 AUC+BH-FDR 表、26 签名特征 Spearman/Pearson 矩阵及自包含 `report.html/.md`）
  - `atlas_and_bedside_nomogram\`（盲态外部 `2026-02` 四象限真实 CT 16 靶区分割叠加雷达图谱 `fig_atlas1_four_quadrant_ct_radar.png`、气道连续谱真实 CT+1mm LoG 滤波图谱 `fig_atlas2_airway_continuum_ct_radar.png`、三轴 15 特征床旁列线图 `fig_nomogram_three_axis_bedside_scorecard.png` 及积分公式 `bedside_nomogram_scoring_formulas.json`）

## 2. 核心定量结论摘要
1. **解剖尺度-特征模态匹配规律**：在心腔与肺大血管失代偿任务（轴 A & 轴 B）上，`156` 维纯物理特征集 `Set_Bio` 与 `2,212` 维 100% 归一化全量组学 `Set_Full_100pctNorm` 跨队列盲态外部泛化高度一致（`2026-02` 盲态外部 AUC：多器官失代偿 `0.878–0.899`、呼衰+肺心病 `0.912–0.944`、慢性 II 型呼衰 `0.883–0.891`、房颤 `0.932–0.939`、房颤+心衰 `0.955`、全人群 961 例零剔除房颤 `0.897–0.898`）；而在肺实质/管周病变主导的气道谱系鉴别（轴 C `Pure J44 vs Pure J47` 及 `J47 + J96`）上，归一化 `LoG(σ=1.0 mm)` 纹理带来显著增量（`0.906 → 0.929`, $P = 0.0076$；`0.896 → 0.933`, $P = 0.0223$）。
2. **双轴四象限正交风险分型（盲态外部 `2026-02` 全员 `N = 370` 零剔除）**：
   - `Q0` 双轴低危代偿型（`61.6%`）：多器官失代偿率仅 `6.1%`；
   - `Q1` 右心-呼衰主导型（`21.4%`）：多器官失代偿 `31.6%`（`J96` 呼衰 `40.5%`、`I27` 肺心病 `39.2%`、`I48` 房颤仅 `5.1%`）；
   - `Q2` 左房-房颤主导型（`3.2%`）：`I48` 房颤高达 `50.0%`，而 **`J96` 呼吸衰竭在全部三个队列均为 `0.0%`**，实现左心电重构与通气衰竭的正交解耦；
   - `Q3` 双心全局失代偿型（`13.8%`）：任一器官失代偿高达 **`88.2%`**，多器官失代偿达 **`45.1%`**（`Q0` 的 `7.3` 倍）。
3. **跨病种零样本机制迁移（`Pure J44 COPD → Pure J47 Bronchiectasis`）**：仅在纯 `J44` COPD 上训练的心肺失代偿模型，零重训直接预测 `604` 例纯 `J47` 支气管扩张患者的呼衰+肺心病（`S2_06`）、肺心病（`S2_03`）与呼吸衰竭（`S2_04`），零样本 AUC 分别达 **`0.984 [0.970, 0.995]`**、**`0.927 [0.890, 0.961]`** 与 **`0.903 [0.864, 0.936]`**。
4. **特征相关性、跨模态耦合与 15 特征极简临床床旁列线图（每轴 Top 5 零重叠指标）**：
   - `AirQuant` 中远端管壁重塑指标（`WA%_G4/G5`、`TD_fwhm_gen5+`）与全部非气道组学最大相关性仅 $|\rho| = 0.24–0.31$，提供独立正交气道几何信息；同时 `aq::Pi10` 与微血管 `Vessel_BV5%` 呈显著负相关（$\rho = -0.365$，气道炎症-低氧微血管修剪偶联），下叶气道容积占比与中下叶 `LoG(1mm)` 异质性显著正相关（$\rho = +0.445$）。
   - 仅保留每轴 5 项零重叠可解释指标（共 15 项特征）构建线性 Logistic 床旁列线图（`0–100` 分标尺）：在盲态外部队列 `2026-02` 上，`Nomogram-A5`（`PA/Ao容积比 + RA容积 + RV/LV + BV5% + 主气管球形度`）预测呼衰+肺心病 `AUC = 0.941 [0.899, 0.976]`（保留 156 维全模型 **`99.7%`** 性能，DeLong $P = 0.640$；跨病种零样本预测支扩肺心+呼衰 `AUC = 0.980`）、预测多器官失代偿 `AUC = 0.868`（保留 **`98.8%`**，$P = 0.528$）；`Nomogram-B5`（`LA容积 + LA球形度 + RA最大跨径 + 心胸比CTR + 心肌球形度`）预测房颤 `AUC = 0.935`（保留 **`100.4%`**，$P = 0.752$）、房颤+心衰 `AUC = 0.969`（保留 **`101.1%`**）；`Nomogram-C5`（`RUL气道% + RLL气道% + WA%_G4 + LUL肺气肿% + LLL LoG1mm方差`）时间外推 `AUC = 0.881`（保留 `Set_Bio` **`97.2%`** 性能，较纯物理 5 指标 `0.802` 净增 `+0.079`）。
