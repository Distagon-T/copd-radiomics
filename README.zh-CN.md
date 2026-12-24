# COPD 心肺影像表型分析与心肺事件智能预测

面向慢性气道疾病（慢阻肺 / 支气管扩张 / 哮喘）的胸部 CT 影像表型分析与心肺事件风险预测研究。本仓库实现了从 **CT 图像分割 → 影像组学 / 结构-功能特征提取 → 多模态融合建模 → 可解释报告** 的完整计算管线，是北京市自然科学基金-大兴创新联合基金重点项目 *L256014「融合心肺影像与多维临床特征的慢性气道疾病患者心肺事件智能预测模型研究」* 的算法实现与数据分析部分。

> **English**: 请参见 [README.md](README.md)

## 📌 快速导航

| 链接 | 内容 |
|---|---|
| 📄 **旗舰论文完整初稿（2026-12）** | [docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md](docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md) — 单次平扫胸部 CT「一扫三轴」定量表型研究（`N = 1,589`、全套表 1–6 与 15 特征床旁闭式方程） |
| 🧭 **一扫三轴联合研究与重算验证** | [docs/UNIFIED_THREE_DIRECTION_STUDY_2026_12.md](docs/UNIFIED_THREE_DIRECTION_STUDY_2026_12.md) & [docs/VERIFICATION_REPORT_2026_12.md](docs/VERIFICATION_REPORT_2026_12.md) — 100% 归一化闭环、高阶纹理四方消融、四象限分型、跨病种零样本迁移与方法学审计 |
| 📖 **研究说明总览** | [docs/README.md](docs/README.md) — 三队列验证、Ordinal/Strategy A-B、检查文本量化、`cohort848` 纵向增量研究 |
| 🧪 **分析脚本索引** | [Analysis/README.md](Analysis/README.md) — 全部临床建模与报告脚本用法索引 |
| 🏗️ **核心模块深剖与代码审计** | [docs/ARCHITECTURE_AND_DEEP_DIVE.md](docs/ARCHITECTURE_AND_DEEP_DIVE.md) — 特征口径、嵌套建模逻辑与重构建议 |
| 🩺 **检查文本量化标准** | [quantified_exam_scoring_standards.md](quantified_exam_scoring_standards.md) — ECG / 心超 / 支气管镜文本量化规则 |
| 📋 **纵向队列收集方案** | [Analysis/cohort848_longitudinal_collection_plan.md](Analysis/cohort848_longitudinal_collection_plan.md) — 前瞻性 COPD 重复住院与心肺事件研究方案 |

## 项目背景与目的

慢性气道疾病患者常合并较高的心血管事件与严重呼吸系统不良事件（合称**心肺事件**）风险，而现有风险评估工具的准确性有限。胸部 CT 蕴含肺、气道、心脏与大血管的丰富结构与功能信息，但尚缺大规模、自动化的定量分析方法。

本项目旨在：

- **构建多模态数据库**：整合胸部 CT 影像、肺功能、实验室检验、用药与人口学等多维临床表型及心肺事件结局；
- **自动高通量影像标志物提取**：从胸部 CT 精准分割肺-心-血管结构，自动量化肺气肿负荷、小气道重塑、肺血管重构、心脏体积与冠脉钙化等指标，并提取高维影像组学特征；
- **多模态融合建模**：融合影像标志物与临床指标，构建静态与动态心肺事件风险预测模型，实现个体化风险分层；
- **可解释与临床转化**：以可解释分析（特征贡献、SHAP）支撑临床决策，最终封装为可嵌入 HIS/EMR 的心肺风险评估智能体。

本仓库覆盖其中的核心计算管线：**影像分割 → 特征提取 → 建模评估 → 报告生成**。

## 技术路线

```mermaid
flowchart TD
    A[胸部 CT 影像<br/>DICOM / NIfTI] --> A1[各向同性归一化<br/>1x1x1 mm 重采样]
    A1 --> B[CT 分割<br/>TotalSegmentator 三引擎级联]
    B --> C[16 个靶区掩膜<br/>肺叶 · 气道 · 血管 · 心脏]
    C --> D[影像组学特征<br/>PyRadiomics 多维定量特征]
    C --> E[COPD 结构-功能表型<br/>肺叶气肿 · 气道-肺叶耦合 · 心肺 · 膈肌]
    C --> F[肺血管高级特征<br/>Vessel_* 分支 / 密度 / 迂曲 / 分形]
    C --> F2[申报清单补算特征<br/>CAC · 心包脂肪 · FAI · CTR · 主动脉壁 · 血管CSA]
    B --> G[气道三维建模与量化<br/>AirQuant · Pi10 · 壁厚 · FWHM]
    T[临床检查文本<br/>ECG · 心超 · 支气管镜] --> T1[检查文本规则量化<br/>extract_exam_quantified_csv.py]
    D & E & F & F2 & G & T1 --> H[特征筛选与多模态融合<br/>LASSO / Linear SVM / XGBoost / 预设表型]
    H --> I[模型评估<br/>嵌套 CV · 留一队列 / 外验 · DeLong · NRI/IDI · DCA]
    I --> J[报告生成<br/>ROC · 单变量表 · 森林图 · 校准曲线]
```

## 方法

### 0. CT 归一化

分割前先将每位患者的胸部 CT 各向同性重采样为 **1×1×1 mm** 体素（消除层厚与面内分辨率差异），再施加**轻度高斯平滑**（默认 σ=0.5 mm）抑制加锐重建核的高频噪声，最后做**固定 25-HU 灰度离散化**以保证影像组学可重复性。[`normalize_ct_batch.py`](normalize_ct_batch.py) 可对整个队列自动化完成：

1. 读取每例 `<患者>_dicom_info.json`，按 DICOM `Instances` 选**层数最多**的序列（json 缺失时兜底用 `nibabel` 量 z 轴层数）；
2. 用 SimpleITK 将该 CT 重采样为 1×1×1 mm 各向同性体素（默认线性插值，`--interp bspline` 可选），保持 origin / direction，越界体素填空气（−1024 HU）；
3. 施加轻度高斯低通滤波（`--gauss-sigma`，默认 0.5 mm），抵消加锐核噪声；
4. 固定灰度离散化：**bin width = 25 HU**（`--bin-width`），以 −1024 HU 为定标下限（`--hu-floor`），每个体素映射为其 25-HU bin 的下沿值（`floor((HU+1024)/25)·25 − 1024`，int16）；下游用 `binWidth=25` 重离散化会得到完全相同的 bin；
5. 输出 `<源>_normalized.nii.gz` 与源文件同目录（默认 gz 压缩；`--no-compress --out-suffix _normalized.nii` 输出纯 `.nii`）；
6. 把 `Normalization` 记录写回 DICOM-info JSON（源序列、归一化路径、间距、shape、高斯参数、bin width），并给选中序列打 `SelectedForNormalization: true` 标记。

脚本支持**断点续传**（已归一化自动跳过）、串行处理控制内存，并输出 `normalize_run.log` 与 `normalize_results.csv`。用法：

```bash
python normalize_ct_batch.py -i E:/DICOM/2026-05-nifti
```

### 1. 影像分割（CT Segmentation）

对每位患者的胸部 CT 进行全自动多结构分割，采用 **TotalSegmentator** 三引擎级联，输出 16 个「黄金靶区」：

- **肺部宏观结构（5）**：左肺上/下叶、右肺上/中/下叶
- **肺部微观结构（2）**：肺血管网、气管-支气管树
- **大血管与气管干（3）**：主动脉、肺动脉、气管
- **心脏（6）**：整体心脏、心肌、左/右心房、左/右心室

分割结果经统一命名与校验（`<患者>_masks/`），并记录分割信息 JSON（含选中序列、层数、体素间距等），支持**断点续传**与失败重跑。

### 2. 影像组学特征（PyRadiomics）

对每个靶区使用标准化后处理流程（**PyRadiomics** 平台）提取多维定量特征：

- **一阶灰度统计**（first order）：强度分布统计量
- **形状特征**（shape）：体积、表面积、最大径、致密性等几何形态
- **纹理特征**（texture）：灰度共生矩阵（GLCM）、灰度游程矩阵（GLRLM）、灰度大小区域矩阵（GLSZM）、灰度依赖矩阵（GLDM）、邻域灰度差分矩阵（NGTDM）
- **滤波特征**：小波（wavelet）、拉普拉斯高斯（LoG）等

同时进行特征标准化、归一化与重复性筛选，保证输入特征的高稳定性与可解释性。

### 3. COPD 结构-功能表型指标

在影像组学之外，针对 COPD 临床表型构建四类可解释的结构-功能指标：

| 类别 | 指标 | 临床意义 |
|---|---|---|
| 肺叶气肿 | 各肺叶 LAA-950%、Perc15、气肿容积 | 肺气肿负荷与分布 |
| 气道-肺叶耦合 | 各肺叶内气道容积占比 | 小气道病变与气流受限 |
| 心肺结构 | 肺动脉/主动脉直径比、右室/左室容积比、CAC 冠脉钙化容积 | 肺心病与冠脉负荷 |
| 膈肌形态 | 底部层面膈肌扁平化填充比 | 过度充气与膈肌功能 |

### 4. 气道量化（AirQuant / MATLAB）

基于分割出的气管-支气管树进行三维建模与逐代量化。该步骤由**两个 MATLAB 脚本**构成——底层定量引擎与特征聚合层：

#### 4.1 `batch_airway_quant.m` — 逐分支定量（AirQuant 引擎）

扫描 CT 与气道掩膜目录、按文件夹名匹配患者，由自愈合 PTK 骨架（kernel 0/3/5/7）构建 `ClinicalAirways` 网络，对**每个气道分支**做 FWHM 几何测量。每患者输出于 `<OUTPUT_DIR>/<患者>_airquant/`：

| 输出 | 说明 |
|---|---|
| `<患者>_full_metrics.csv` | **逐分支测量表**（20 列，核心输出） |
| `<患者>_airway_PTKskel.nii.gz` | 自愈合骨架（`skel_output`） |
| `<患者>_airway_OuterWall.nii.gz` | 多标签外壁掩膜（1=内腔，2=外壁） |
| `<患者>_pi10.png/.pdf` | Pi10 线性回归图 |
| `<患者>_tree2d/_tree3d/_spline/_plot3d.png/.pdf` | 分支可视化图（2D/3D 树状图、样条图、3D 表面图） |
| `<患者>_airquant_info.json` | 每患者元信息（路径、状态、Pi10、num_branches 等） |
| `airquant_summary.json` | 全部患者清单 + 汇总计数 |

`_full_metrics.csv`（20 列，每分支一行）：

- **拓扑**：`ID`、`children_1`、`children_2`、`generation`、`method`、`parent`、`stats_arclength`、`stats_change_deg`、`stats_euclength`、`stats_parent_deg`、`stats_sibling_deg`、`stats_tortuosity`
- **几何（FWHM）**：`LumenArea_mm2`、`WallArea_mm2`、`WA_pct`、`Inner_Diameter_mm`、`Outer_Diameter_mm`、`Wall_Thickness_mm`、`Pi_Perimeter_mm`、`Sqrt_WallArea`

#### 4.2 `compute_airway_features.m` — 每患者聚合特征（69 列）

读取 `_full_metrics.csv`（并重读 CT/掩膜做管壁密度测定），把逐分支数据聚合成**每患者一行**的特征。特征分组：

- **形态学与 T/D**：`n_branches`、`Pi10`、`Din_mean_all/gen3/4/5`、`Dout_mean_all`、`WA_pct_gen3/4/5/3to6/all`、`TD_ratio_all/gen3/4/5`；T/D 急剧变化指标 `TD_ratio_std_all`、`TD_ratio_cv_all`、`TD_ratio_std_gen5plus`、`TD_slope_vs_gen`、`TD_outlier_ratio_z2`、`TD_distal_minus_proximal`、`LA_mean_all`、`WA_mean_all`、`Pi_mean_all`
- **拓扑网络**：`max_generation`、`mean/std_tortuosity`、`mean_parent_angle`、`mean_sibling_angle`、`mean_parent_angle_gen3/4`、`n_terminal_total/gen5plus/gen6plus`、`pruning_ratio_gen5/6`、`mean_WA_pct_terminal`
- **管壁密度/纹理**（重读 CT + FWHM 管壁 HU）：`wall_hu_mean/std/skew/kurt`、`wall_hu_mean_gen3/4/5`、`pca_explained_1/2/3`、`pca_first_pc_std`
- **FWHM 边界模糊度**：`blur_peak_hu_mean/std`、`blur_lung_hu_mean`、`blur_contrast_mean/std`、`blur_trans_width_mean/std`（mm）、`blur_edge_sharp_mean/std`（HU/mm）；≥5 代聚合 `blur_contrast/_trans_width/_edge_sharp/_peak_hu_gen5plus`；**FWHM 版 T/D**：`TD_fwhm_all/std/cv`、`TD_fwhm_gen5plus`、`TD_fwhm_std_gen5plus`、`TD_fwhm_slope_vs_gen`

> **注意**：`batch_airway_quant.m` 需要完整的 AirQuant 路径（`AirQuantAddPath`，即 `addpath(genpath('AirQuant'))`）——否则 `ClinicalAirways` 未定义，管壁密度/FWHM 特征会被跳过。构建网络时优先使用已保存的 PTK 骨架（`skel_output`）而非重新 `bwskel`（后者在部分掩膜上会产生无效 BFS 边拓扑）。

### 5. 肺血管高级特征（Vessel_*）

为替代高耗时、低特异性的血管 shape 特征，设计了一组极速、可解释的肺血管网络特征：

| 特征 | 含义 |
|---|---|
| `Vessel_Fractal_Dim` | 3D 计盒分形维度（血管网复杂度） |
| `Vessel_BV5_pct` / `Vessel_BV10_pct` | 截面积 <5/10 mm² 小血管血容量占比（基于距离变换半径阈值） |
| `Vessel_Skeleton_Voxels` / `_Length_mm` | 血管树中心线体素数 / 长度 |
| `Vessel_Branch / Junction / Endpoint_Count` | 分支数 / 分叉点数 / 端点数 |
| `Vessel_Branching_Density_per_mm` | 分支点密度 |
| `Vessel_Tortuosity_Mean / _Max` | 迂曲度（弧长 / 直线距离） |

### 5.1 申报清单补算特征（钙化 / 脂肪 / FAI / 心胸比 / 主动脉 / 血管 CSA）

基于已有 16 个靶区掩膜与原始 HU CT，由共享模块 [`declared_features_lib.py`](declared_features_lib.py) 内联在 PyRadiomics 脚本（[`compute_patient_radiomics.py`](compute_patient_radiomics.py) / `_lite` / `_fast`）中一并输出，并同步封装至 `mac_pyradiomics/`、`docker-radiomics-full/` 与 `docker-radiomics-seg/`。批处理补算与合并见 [`compute_declared_features.py`](compute_declared_features.py) 和 [`merge_declared_features.py`](merge_declared_features.py)；`BronchoArtery_Ratio` 则在 MATLAB [`compute_airway_features.m`](AirQuant/compute_airway_features.m) 中基于 `Din_mean_all` 与主肺动脉等效直径计算。

| 特征 | 含义 | 口径说明 |
|---|---|---|
| `Vessel_Volume_mm3` / `Vessel_CSA_mean_mm2` | 肺血管总容积 / 平均轴向截面积（`V / (n_slices * dz)`） | 按真实轴向物理长度 `n_slices * dz` 归一，消除层厚差异 |
| `PA_Equivalent_Diameter_mm` | 主肺动脉等效直径（`2*sqrt(V / (π * n_slices * dz))`） | 来自 `pulmonary_artery` 掩膜，跨层厚不变 |
| `BronchoArtery_Ratio` | 支气管-动脉比（代理值） | 由 AirQuant MATLAB 计算 |
| `CAC_Agatston` / `CAC_Mass_mg` | 整心掩膜钙化 Agatston / 质量积分（`HU≥130`、连通斑块面积 `≥1.0 mm²` 并乘 `dz/3.0`） | 含瓣膜/主动脉根钙化，须在连续 HU 图（未做 `25-HU` 向下取整）上提取 |
| `EpiFat_Volume_mm3` / `EpiFat_Mean_HU` / `FAI_pericoronary_HU` | 心包/冠周脂肪体积与衰减代理（HU∈[-190,-30]） | 基于心脏膨胀区域代理，非冠脉中心线追踪 |
| `Aorta_Outer_Mean_Diameter_mm` / `Aorta_Wall_Fraction` / `Aorta_Wall_Thickness_mm_approx` | 主动脉外径 / 壁占比 / 形态学壁厚代理 | 平扫无管腔分割的形态学代理 |
| `CardioThoracic_Ratio` | 心胸比（有效胸腔层最大心脏横径 / 肺横径，保护范围 `[0.15, 1.00]`） | 自动屏蔽肺底极窄残余肺尖伪影层（要求该层肺宽 `>= max(80 mm, 0.5*最大肺宽)`） |

### 5.2 临床检查文本量化（`extract_exam_quantified_csv.py`）

针对心电图、心脏超声和支气管镜非结构化检查文本，[`extract_exam_quantified_csv.py`](extract_exam_quantified_csv.py) 使用分句与局部否定词过滤（`is_negated()`）以及正则提取生成结构化量化表，并由 [`make_compact_exam_features.py`](make_compact_exam_features.py) 依 [`quantified_exam_scoring_standards.md`](quantified_exam_scoring_standards.md) 输出精简分析表：

- 明确阳性记 `1`，明确否定记 `0`，未提及留空（不与正常混淆）；
- 提取瓣膜反流 1–6 级有序严重度、QRS 时限（含比较符）、PASP、支气管镜生命体征、灌洗回收率与活检次数。

### 6. 建模与评估

- **特征筛选**：单变量分析（AUC / 效应量）+ LASSO 正则化 + 相关性去冗余（r > 0.9）
- **模型**：以 **Logistic 回归** 融合模型为主干，可扩展至 XGBoost / 随机森林等；按临床任务分层
- **验证**：分层 **K 折交叉验证**，报告 AUC / 灵敏度 / 特异度 / 校准
- **稳健性**：**bootstrap** 重采样评估特征与模型的一致性（森林图）
- **可解释性**：特征系数、单变量贡献与 SHAP 分析

## 分析任务

当前管线已用于以下临床判别任务：

| 任务 | 说明 |
|---|---|
| 三队列 COPD 跨序列验证 | `2026-05` 训练 → `2026-01` / `2026-02` 外验（`AECOPD`、`COPD_BCOS`、`J44.0 vs J44.9`） |
| 四序列阶梯风险与 Strategy A/B | 合并四队列（n=1536）做嵌套 LASSO/SVM/XGBoost（`0 vs 1+2`、`0 vs 2` 与灰区 `Label 1`）及申报特征保护区工程 |
| `2026-04` 哮喘队列探索 | 493 例 J45/J46 患者单变量 AUC 分析（`asthma_acute_text` 等） |
| `cohort848` 纵向心肺事件增量研究 | 848 例 COPD（`2026-05` + `2026-02`）对比 `Clinical`（10 维）、预设 `CT_all`（17 维）与 `Clinical+CT` 在 1 年及全期呼吸/心血管/并集事件上的增量价值 |
| `2026-05` 单队列专项任务 | BCOS 表型、支扩咯血、急慢性气道炎症、急性加重诱因 |

各任务统一输出 Markdown / HTML 报告（ROC 曲线、单变量表、bootstrap 一致性森林图等）。

## 目录结构

```
.
├── Analysis/                          # 正式分析与报告脚本（三队列外验 / Ordinal & Strategy A-B / cohort848 纵向 / 2026-04 哮喘 / 2026-05 专项）
├── Rscripts/                          # R 统计检验、校准曲线与 DCA 脚本（glmnet / SVM / HLtest / dca）
├── docs/                              # 研究说明（docs/README.md）与核心模块深度剖析（ARCHITECTURE_AND_DEEP_DIVE.md）
├── archive/                           # 归档目录（早期实验 MATLAB、一次性排查脚本、本地备份与样例 PDF）
├── normalize_ct_batch.py              # 1×1×1 mm 各向同性 CT 重采样、高斯平滑与 25-HU 离散化
├── batch_segment_*.py                 # TotalSegmentator 三引擎分割（含归一化版与对比剂版）
├── resample_masks_to_normalized.py    # 已有 16 掩膜最近邻重采样至归一化 CT 网格
├── compute_patient_radiomics*.py      # PyRadiomics 特征提取（Full / Fast / Lite + 补算特征）
├── declared_features_lib.py           # 12 项申报清单补算特征共享库（Windows / Mac / Docker 同步）
├── extract_exam_quantified_csv.py     # 心电图 / 心超 / 支气管镜文本规则量化（+ make_compact_exam_features.py）
├── AirQuant/                          # 气道量化库（MATLAB，含自定义 batch_airway_quant.m / compute_airway_features.m）
├── Connectivity-Aware-Airway-Segmentaion/  # 气道分割模型（含批量推理）
├── pulmonary-tree-labeling/           # 支气管树与肺血管解剖标注（IPGN）
├── AirMorph/                          # 气道形态分析
├── MurineAirwaySegmentation/          # 气道 nnU-Net 增强训练参考实现
├── mac_airway_seg/ & mac_pyradiomics/ # Apple Silicon (MPS/CPU) 气道分割与组学流水线包
├── docker-airway-seg/                 # 容器化部署：气道分割
├── docker-radiomics-seg/              # 容器化部署：分割 + 影像组学（快速版）
├── docker-radiomics-full/             # 容器化部署：分割 + 影像组学（全量版）
├── tests/                             # 测试用例与小型匿名测试数据
└── README.md
```

> 数据、模型权重与第三方子仓库不随本仓库分发，请根据实际部署环境另行准备。

## 环境依赖

- **Python 3.10**：pyRadiomics 3.0.1、SimpleITK、scikit-image、scipy、numpy、pandas、scikit-learn、matplotlib、edt、nibabel、TotalSegmentator
- **MATLAB**：AirQuant 气道量化（可选）
- **PyTorch + CUDA**：气道 / 心脏深度学习分割模型（可选，GPU 加速）

## 工程要点（经验）

- 大容积 3D 计算注意内存：距离变换用 `edt`（float32）而非 scipy float64；分形 boxcount 用 int32；避免 scipy `ndi.convolve` 3D 大缓冲分配。
- 特征筛选需防止**标签泄漏**：标签列须大小写不敏感地排除出特征集。
- nibabel / PyRadiomics 输出的 numpy 类型需先转换为 Python 原生类型再序列化 JSON。

## 引用与致谢

本工作受北京市自然科学基金-大兴创新联合基金重点项目 **L256014（融合心肺影像与多维临床特征的慢性气道疾病患者心肺事件智能预测模型研究）** 支持。

---

**免责声明**：本仓库仅包含算法与代码实现，不含患者隐私数据；医学影像数据需在符合伦理与数据安全要求的条件下使用。
