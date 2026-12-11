# 核心模块深度剖析与代码审计指南

本文档对仓库中四条核心技术链路的实现细节、特征口径、方法学设计以及代码质量与重构建议做逐模块拆解，便于团队成员二次开发、防泄漏审计与跨端同步维护。

---

## 一、CT 标准化、分割与掩膜复用链路

### 1.1 各向同性归一化（[`normalize_ct_batch.py`](../normalize_ct_batch.py)）
- **序列选择（`find_largest_slice_nifti()`）**：优先读取 `<patient>_dicom_info.json` 的 `Series[].Instances` 选择层数最多的序列；JSON 缺失或找不到对应文件时，兜底用 `nibabel` 检查所有 `.nii*` 的 z 轴维度。
- **重采样与滤波（`resample_isotropic()`）**：使用 SimpleITK 保持原图 `origin` 与 `direction`，默认线性插值（`--interp bspline` 可选）重采样至 `1×1×1 mm`，越界体素填充空气 `-1024 HU`；再施加物理尺度高斯平滑（默认 `--gauss-sigma 0.5 mm`）抑制尖锐重建核噪声。
- **固定灰度离散化**：默认 `--bin-width 25.0`、`--hu-floor -1024.0`，映射为 `floor((HU + 1024) / 25) * 25 - 1024`（`int16`），使下游 PyRadiomics `binWidth=25` 得到完全一致的灰度箱。
- **工程注意**：`find_largest_slice_nifti()` 在兜底 `glob("*.nii*")` 时若同一目录已有 `*_normalized.nii.gz` 且重跑（`--force`）且 JSON 缺失，可能把已有产物纳入扫描；建议兜底筛选显式排除 `*_normalized.nii*` 和 `*_airway.nii*`。

### 1.2 分割与掩膜最近邻重采样（[`batch_segment_normalized.py`](../batch_segment_normalized.py) / [`resample_masks_to_normalized.py`](../resample_masks_to_normalized.py)）
- **黄金 16 靶区（`KEEP_FILES`）**：5 肺叶 + `lung_vessels` + `lung_trachea_bronchia` + `aorta` + `pulmonary_artery` + `trachea` + `heart` + `heart_myocardium` + 4 个心腔。
- **复用已有分割节省算力**：TotalSegmentator 三引擎级联耗时极长；`resample_masks_to_normalized.py` 以 `*_normalized.nii*` 为 `SetReferenceImage`、严格使用 `sitkNearestNeighbor` 对原始空间 16 个离散掩膜做重采样，并校验输出 `spacing == (1,1,1)`、`size` 一致与标签值集合无插值污染。
- **代码重复点**：`KEEP_FILES` 列表在 `batch_segment*.py`、`resample_masks_to_normalized.py`、`docker-radiomics-*`、`mac_pyradiomics` 等 8+ 处重复定义；可抽入统一常量模块（或保留同步测试覆盖）。

---

## 二、跨端申报清单特征引擎（[`declared_features_lib.py`](../declared_features_lib.py)）

### 2.1 口径与算法逻辑（`declared_features(ct_img, masks, din_mean_all=np.nan)`）
基于原始 HU CT 与 9 个靶区掩膜计算 12 项特征（实际字典返回 11 项数值特征，`BronchoArtery_Ratio` 在 MATLAB [`AirQuant/compute_airway_features.m`](../AirQuant/compute_airway_features.m) 中基于 `Din_mean_all / PA_Equivalent_Diameter_mm` 产出）：

1. **肺血管体积与平均截面积**：`Vessel_Volume_mm3`、`Vessel_CSA_mean_mm2 = vvol / slices_with`（按有血管像素的轴位层数平均）。
2. **主肺动脉等效直径**：`PA_Equivalent_Diameter_mm = 2 * sqrt(pa_vol / (pi * pa_slices))`。
3. **冠脉钙化代理（`CAC_Agatston` / `CAC_Mass_mg` / `CAC_Volume_mm3`）**：
   - 将 `heart` 掩膜外体素置为 `-2000.0`，在 `HU >= 130.0` 下逐层 `scipy.ndimage.label` 连通域分析；
   - 按病灶峰值 HU 加权（`<200: 1`, `<300: 2`, `<400: 3`, `>=400: 4`）累加 `area_mm2 * w` 得 `CAC_Agatston`。
   - **重要局限**：掩膜为**整心（`heart`）**而非纯冠脉 ROI，因此会包含心脏瓣膜与主动脉根部钙化，数值系统性高于临床冠脉 Agatston。
4. **心包脂肪与冠周脂肪衰减代理（`EpiFat_Volume_mm3` / `EpiFat_Mean_HU` / `FAI_pericoronary_HU`）**：
   - 以 `HU ∈ [-190.0, -30.0]` 识别脂肪，用 `heart` 膨胀核 `H8 = ones((max(1, round(8/dz)), 3, 3))` 和 `H3 = ones((1, 3, 3))` 截取心包及近心表面脂肪层。
   - **代码审计发现**：`H8` 与 `H3` 在 x/y 平面固定用 `3×3`（各向膨胀 1 个体素），在 `1×1×1 mm` 归一化 CT 上等效 `1 mm`，但在未归一化的 `0.6–0.8 mm` 层内分辨率 CT 上物理膨胀半径会随患者扫描 FOV 波动；后续可改为基于 `dx, dy` 换算像素核半径或使用距离变换（如 `edt`）。
5. **主动脉外径与壁厚代理（`Aorta_Outer_Mean_Diameter_mm` / `Aorta_Wall_Fraction` / `Aorta_Wall_Thickness_mm_approx`）**：通过 `ones((max(1, round(2/dz)), 3, 3))` 腐蚀计算壁体积占比再乘外半径，属于平扫 CT 无管腔增强分割时的形态学代理指标。
6. **心胸比（`CardioThoracic_Ratio`）**：逐层取 `heart` 水平投影宽度与 5 肺叶并集水平投影宽度比值的全胸最大层值。

### 2.2 代码质量与维护风险
- **多端拷贝漂移风险**：`declared_features_lib.py` 当前在根目录、`mac_pyradiomics/`、`docker-radiomics-full/`、`docker-radiomics-seg/` 存在 **4 份完全相同的拷贝**（为保证各自镜像/打包构建上下文自包含）。建议后续在 `tests/` 中增加文件哈希一致性断言测试，防止单端修改后忘记同步。
- **未使用参数**：`din_mean_all=np.nan` 在 `declared_features()` 函数体中未被使用（历史遗留接口），可保留兼容性并在 docstring 中标注已迁移至 MATLAB。

---

## 三、临床检查文本规则量化管线（[`extract_exam_quantified_csv.py`](../extract_exam_quantified_csv.py)）

### 3.1 核心设计优点
- **零外部大模型依赖、可完全审计**：纯标准库（`csv`、`re`、`pathlib`），保留原文 `*_evidence` 片段与 `*_source_text`，严格区分 `1`（明确存在）、`0`（明确否定）和空值（未提及）。
- **局部否定窗口设计（`is_negated()`）**：在提取目标词前先按 `rsplit(",", 1)[-1]` 截断至最后一个逗号，并仅向前回看 `18` 个字符是否命中 `NEGATIVE`（如“未见”“未发现”“无”）。这一细节成功避免了将 `"各瓣膜未见异常，二尖瓣轻度反流"` 误判为阴性。
- **两层输出结构**：[`extract_exam_quantified_csv.py`](../extract_exam_quantified_csv.py) 生成含证据与原始字段的宽表；[`make_compact_exam_features.py`](../make_compact_exam_features.py) 将 `*_flag` 重命名为 `*_score`，将反流程度编码为 `1–6` 级（微量/少量=1 → 重度=6），并按 [`quantified_exam_scoring_standards.md`](../quantified_exam_scoring_standards.md) 删除零有效数值的占位列（如无定量值时只保留 `*_mentioned` / `*_normal`）。

### 3.2 代码审计发现的边界问题
1. **`severity()` 未经过 `is_negated()` 过滤**（`extract_exam_quantified_csv.py:146-156`）：`status()` 会扫描所有正则命中并过滤掉被否定命中的片段；但 `severity()` 仅取 `re.search()` 的首次命中并在前后 `[-12, +16]` 字符窗口检索程度词。如果某份心超报告先出现 `"未见明显主动脉瓣反流，二尖瓣少量反流"` 且匹配窗口或顺序特殊，可能导致程度匹配不够稳健。**建议**：`severity()` 复用 `occurrences()` 先过滤掉 `is_negated()` 的命中，再对阳性命中提取邻近程度词。
2. **`first_number()` 同样取首个正则匹配**（`122-131` 行）：对于同时出现否定或历史对比数值的文本，未来可补充句子级排除逻辑，并与 `quantified_exam_scoring_standards.md` 第 6 节建议的人工抽样核查流程配合使用。

---

## 四、四序列 Ordinal / Strategy A-B 嵌套建模链路

涉及文件：[`build_ordinal_risk_cohort.py`](../Analysis/build_ordinal_risk_cohort.py)、[`lasso_svm_nested.py`](../Analysis/lasso_svm_nested.py)、[`lasso_svm_binary.py`](../Analysis/lasso_svm_binary.py)、[`optimize_lasso_svm_binary.py`](../Analysis/optimize_lasso_svm_binary.py)、[`declared_eng.py`](../Analysis/declared_eng.py)、[`report_declared_protected.py`](../Analysis/report_declared_protected.py)、[`report_final.py`](../Analysis/report_final.py)。

### 4.1 协议混杂排查与嵌套筛选设计
- **强度特征混杂（[`intensity_confounder_check.py`](../Analysis/intensity_confounder_check.py) / [`optimize_lasso_svm_binary.py`](../Analysis/optimize_lasso_svm_binary.py)）**：直接对全局做 top-25 特征选择时，模型被 `firstorder_Energy`、`TotalEnergy` 主导，受四队列扫描协议/层厚/重建核差异污染（做队列内 z-score 标准化后 AUC 塌缩到 `~0.55`）。
- **防泄漏嵌套流程**：
  1. 严格通过 `is_feature()`（要求含 `::` 或命中临床影像/AirQuant/申报特征前缀白名单）排除元信息与标签列；
  2. 在**每个外层留一队列（LOCO）训练折内部**执行单变量 Mann-Whitney U / Kruskal-Wallis + BH-FDR（`<0.05`）筛选，取前 250 名按 Spearman `|r| < 0.90` 贪心去冗余至 30 个候选（保护区特征 `PROTECTED` 强制保留）；
  3. 折内 `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler`/`RobustScaler` + `LogisticRegressionCV(penalty="l1" / "elasticnet")` 选出非零系数特征（注意 `fit_lasso_cfg()` 正确地切片 `[:, :len(names)]`，避免把缺失指示器误当成选中的组学特征）；
  4. 再拟合 RBF/Linear SVM 做网格调参，并在 `Strategy B`（仅用 Label 0 vs 2 训练）中评估 held-out `Label 1` 在 `[0.4, 0.6]` 灰区的连续风险分布。

### 4.2 代码审计发现的轻微预处理泄漏
- 在 [`Analysis/declared_eng.py`](../Analysis/declared_eng.py)（46–56 行）中，`build_eng(work)` 对 `RAW_DECLARED` 9 项声明特征使用**整张合并表 `work`** 计算均值 `m` 和标准差 `s` 构造 5 项等权 z-score 复合分（如 `PAH_vascular = z(Vessel_CSA_mean_mm2) + z(PA_Equivalent_Diameter_mm)`），然后才进入外层 LOCO 划分。
- 虽然该复合分采用固定等权求和（非数据驱动权重），但使用全表均值/方差会向测试队列引入轻微的分布信息泄漏（尤其在评估跨队列均值偏移时）。**重构建议**：将 `build_eng` 封装为兼容 sklearn `BaseEstimator` / `TransformerMixin` 的自定义转换器放入每折 `Pipeline` 内（仅用 `X_train` 拟合各原始列的 `mean/std` 后再加和），即可彻底消除跨折统计量泄漏。

---

## 五、`cohort848` 纵向心肺事件与增量价值研究链路

涉及文件：[`cohort848_ct_phenotype_incremental.py`](../Analysis/cohort848_ct_phenotype_incremental.py)、[`cohort848_one_year_incremental.py`](../Analysis/cohort848_one_year_incremental.py)、[`cohort848_all_event_incremental.py`](../Analysis/cohort848_all_event_incremental.py)、[`cohort848_may_train_feb_validate.py`](../Analysis/cohort848_may_train_feb_validate.py)、[`build_cohort848_longitudinal_summary_report.py`](../Analysis/build_cohort848_longitudinal_summary_report.py)。

### 5.1 核心方法学架构（为何有效）
1. **严格的身份与结局一致性校验**：`load_data()` 对齐医师整理工作簿 `cohort848.xlsx` 与 2089 行特征总表，强制检验 1 对 1 匹配（848/848），并校验 `y_resp`、`y_cardio` 与 `time_to_first_* <= 365` 完全一致，且显式设置 `"patient_id_exported": false` 防止患者 ID 泄漏到结果报表。
2. **预设生物轴特征块替代暴力高维筛选**：针对高维 2280 维组学直接预测 1 年事件泛化弱的问题（[`analyze_cohort848_events.py`](../Analysis/analyze_cohort848_events.py) 中 1 年并集 AUC 仅 `0.541–0.557`），改为预设 **10 项临床特征（`Clinical`）** 与 **17 项 CT 结构-功能表型（`CT_all`）**（肺实质破坏 4 项 + 气道重塑 4 项 + 肺血管修剪/肺动脉负荷 5 项 + 心腔负荷/冠脉钙化 4 项），极大压缩了模型方差。
3. **完整的增量统计评估体系**：
   - 分层维度同时按 `(cohort, y)` 组合分层（`make_splits()`），保证外层 5 折 × 内层 3 折 `GridSearchCV` 在两队列中事件比例均衡；
   - 除单模型 AUC / AP / Brier 外，进一步计算配对 **DeLong 检验**、2000 次分层 Bootstrap 置信区间、**连续 NRI**、**IDI**、校准曲线与 **决策曲线分析（DCA）**，并叠加 `2026-05` 全量训练 → `2026-02` 独立外验。

### 5.2 方法学限制与代码重构建议
- **事件/删失口径限制（已知且已记录）**：工作簿中分别有 `400` 例呼吸对照和 `721` 例心血管对照缺失精确事件时间，当前按“未发生事件（0）”编码；若部分患者实际失访未满 365 天，会轻度低估真实事件率与模型校准度。这正是 [`cohort848_longitudinal_collection_plan.md`](../Analysis/cohort848_longitudinal_collection_plan.md) 提出补充 `followup_end_date`、区分死亡竞争风险并升级为 Andersen–Gill / PWP 重复住院模型的直接依据。
- **模块内代码重复审计**：
  - `cohort848_ct_phenotype_incremental.py`（896 行）与 `cohort848_may_train_feb_validate.py`（529 行）各自重复定义了 `CT_17` / `FEATURE_SETS`、`normalize_id()`、`delong_paired()`、`bootstrap_auc()` 与 `decision_curve()`；而 `cohort848_one_year_incremental.py` 则是直接 `import cohort848_ct_phenotype_incremental as source` 复用。
  - **重构建议**：可新增轻量的 `Analysis/cohort848_common.py` 抽取共享常量（`CLINICAL`、`PHENOTYPES`、`CT_17`）及统计评估函数（`normalize_id`、`make_splits`、`delong_paired`、`incremental_stats`、`decision_curve`），由上述四个脚本统一导入，在不改变任何输出文件名与数学口径的前提下消除千行级重复代码。
- **本地硬编码路径**：`cohort848_*.py` 与 `Analysis/README.md` 均默认指向 `C:\Users\Administrator\Documents\cohort848.xlsx` 与 `E:\DICOM\results\ordinal_risk_all_patients_feature_label.csv`，跨机协作时建议增加环境变量或 CLI `--workbook` / `--feature-table` 默认兜底（`analyze_cohort848_events.py` 等可统一支持）。
