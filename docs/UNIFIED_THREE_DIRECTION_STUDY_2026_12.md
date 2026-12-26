# Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Radiomics (2026 Standalone Submission Package)

> **单次平扫胸部 CT「一扫三维」定量影像组学表型评估慢性气道疾病谱系与心肺合并症 — 独立顶刊投稿打包目录**  
> **Funding**: Beijing Natural Science Foundation – Daxing Joint Innovation Key Grant (**L256014**)  
> **Reporting Standards**: **TRIPOD+AI** (*BMJ* 2024) & **IBSI** (*Radiology* 2020)

---

## 目录结构总览（Standalone Directory Layout）

```text
SingleScan_TriDim_CT_Submission_2026/
├── README.md                                                        # 本独立投稿包总索引与一键复现说明（100% 由实算 CSV/JSON 自动渲染）
├── 01_data/                                                         # 18 份脱敏统计数据、数据字典、CONSORT QC 明细与本地实名主大表
│   ├── MASTER_1589_Column_Dictionary.csv                            # 全量主大表 2,387 字段结构说明与覆盖率数据字典（可公开随仓库同步）
│   ├── MASTER_1589_PatientID_DICOM_AllFeatures_Clinical.csv         # [本地院内专用，.gitignore防泄露] 1,589×2,387 实名PatientID+全量DICOM+全特征+临床大表
│   ├── MASTER_1589_PatientID_DICOM_CleanBio129_Clinical.xlsx        # [本地院内专用，.gitignore防泄露] 4-Sheet 临床/PI 阅览版 Excel (1,589×332)
│   ├── consort_qc_flow_summary.json                                 # 四级自动化影像/分割 QC 门禁汇总 (1,589 → 1,534 例清洁平扫 CT)
│   ├── table_s1_consort_qc_exclusions.csv                           # 附表 S1：55 例自动化 QC 剔除扫描的 SHA-256 脱敏原因明细
│   ├── clean_anatomical_and_continuous_hu_1589_anonymized.csv       # 1,589 例 SHA-256 脱敏连续 HU 与三维解剖指标
│   ├── v2_taskbook_biomarkers_1589_anonymized.csv                   # 1,589 例 SHA-256 脱敏六大物理精确标志物域（含零心表内缩心外膜下 CAC）
│   ├── j44_961_anonymized_scores_and_v2_biomarkers.csv              # QC 后 923 例 J44 慢阻肺双轴校准概率、四象限与共病脱敏表
│   ├── master_statistical_summary.json                              # 全研究统计总表 (QC流程/特征数/S1/J47跨病种/双留出批次/BNP/敏感性)
│   ├── quadrant_etiology_and_representative_cases.json              # 四象限病因对比、cohort848 合并与留出 0-Hit BNP (含每格 n) 与代表病例
│   ├── lasso_4endpoints_top_signatures.json                         # 四大核心终点 L1-LASSO 标准化系数与跨模块强耦合特征对
│   ├── table1_cohort_baseline_and_v2_biomarkers.csv                 # 表 1：QC 后三批次 (1,534 例) 分病种基线临床与定量 CT 参数
│   ├── table2a_v2_six_domain_physical_biomarkers_validation.csv     # 表 2：六大物理精确生物标志物域留出单变量验证
│   ├── table2b_allcomer_primary_and_secondary_endpoints.csv         # 表 3A：主内部留出批次 1 (2026-02, n=357) 全人群主/次要终点
│   ├── table2c_holdout2026_01_full_validation.csv                   # 表 3B：第二内部留出批次 2 (2026-01, n=94) 全人群 P1–P9 完整透明披露表
│   ├── table3_2d_phenotype_quadrants_and_0hit.csv                   # 表 4：双留出批次及合并/留出 0-Hit 四象限分布（含精确 NT-proBNP 有效例数）
│   ├── table4_firth_longitudinal_outcomes_cohort848.csv             # 表 5：cohort848 (n=814) 随访结局 Firth 惩罚回归（已剔除有偏随访时长筛选子集）
│   ├── table5_cohort848_1yr_prognostic_incremental.csv              # 表 6：1 年固定窗口再住院临床 vs 联合增量 AUC
│   ├── table6_15feature_bedside_nomogram_equations.csv              # 表 7：三轴 15 特征极简床旁列线图在双留出批次上的判别与校准
│   └── table6_15feature_bedside_nomogram_equations.json             # 附录 A：3 条锁定闭式线性对数几率方程精确权重
├── 02_code/                                                         # 端到端完整可复现 Python 管线与单元测试
│   ├── normalize_ct_batch.py                                        # 纹理分支预处理（1mm³ 线性重采样 + σ=0.5mm 高斯去噪 + 25-HU 离散化）
│   ├── batch_segment_normalized.py                                  # TotalSegmentator 三引擎 16 靶区分割（如实对应心脏视野主动脉掩膜边界）
│   ├── declared_features_lib.py                                     # 六大物理精确算子核心库
│   ├── compute_clean_anatomical_and_hu_metrics_1589.py              # 连续 HU 肺密度、分叉层 Wells PA/AscAo 与隆突上气管 TI 批算
│   ├── compute_v2_taskbook_biomarkers_1589.py                       # 球开运算 BV5、同束内腔 BAR、零心表内缩心外膜下 CAC 与 3D 膈穹窿批算
│   ├── run_icd_high_auc_phenotyping.py                              # L1-LASSO 与软秩校准集成器（严格折内填补/截尾/标化）
│   ├── run_forensic_reanalysis_p0_to_p3.py                          # 四级自动化 QC 门禁、双留出批次全终点、BNP 偏相关与 Firth 回归主控
│   ├── build_topjournal_radiomics_figures.py                        # 9 幅 300-DPI 出版级图件 (Fig 0 CONSORT 至 Fig 8，标准放射学正置 CT)
│   ├── build_topjournal_manuscript_and_docx.py                      # 纯顶刊投稿版论文 (MD + 9 图 Word .docx，33 篇 PubMed 核销文献 1:1 校验)
│   ├── build_topjournal_presentation_ppt.py                         # 18 页纯顶刊投稿版宽屏汇报 PPTX 自动构建
│   ├── build_topjournal_explainer_video.py                          # 双场景 1080p 视频生成 (9 幕零错读中文汇报版 + 6 幕英文顶刊 Video Abstract)
│   ├── build_master_patient_dicom_feature_clinical_table.py         # 全量 1,589 例 PatientID ↔ DICOM ↔ 计算特征 ↔ 临床指标主大表与字典生成器
│   └── tests/test_declared_features_and_cohort848_loader.py         # 34 项核心物理算子、零内缩冠脉沟 CAC、否定词解析与数据一致性单元测试
├── 03_figures/                                                      # 11 幅 300-DPI 顶刊出版级影像组学核心图件（含中英双版列线图与气道图谱）
│   ├── Fig0_CONSORT_Cohort_and_QC_Flowchart.png                     # 图 0：四级自动化影像/分割 QC 门禁与多批次内部验证 CONSORT 流程图
│   ├── Fig1_ROC_Curves_AllComer_and_AirwaySpectrum.png              # 图 1：多模型留出 ROC 曲线与 95% Bootstrap 置信带
│   ├── Fig2_2D_Risk_Quadrants_BCOS_Continuum_and_DCA.png            # 图 2：二维四象限散点、患病率阶梯、BCOS 密度与 DCA 净获益
│   ├── Fig3_ThreeAxis_Bedside_Nomograms_and_Calibration.png         # 图 3：三轴 15 特征 0–100 分床旁列线图与留出校准曲线
│   ├── Fig3_EN_ThreeAxis_Bedside_Nomograms_and_Calibration.png      # 图 3 (EN)：纯英文三轴 15 特征床旁列线图与校准曲线（供国际期刊与英文 Video Abstract）
│   ├── Fig4_Feature_Correlation_Heatmap_and_DomainMatrix.png        # 图 4：QC 后全队列 23 项核心特征聚类热图、六模块矩阵与跨模态耦合
│   ├── Fig5_L1_LASSO_Nonzero_Coefficients_Forest.png                # 图 5：四大核心终点 L1-LASSO 标准化系数森林图（含 5 折稳定度）
│   ├── Fig6_Real_CT_FourQuadrant_Cardiac_PA_Atlas.png               # 图 6：留出四象限真实平扫 CT 四心腔与肺动脉分叉图谱（胸骨在上、脊柱在下正置）
│   ├── Fig7_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png             # 图 7：气道连续谱正置肺窗 CT、1.0 mm LoG 滤波响应热图与六维雷达
│   ├── Fig7_EN_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png          # 图 7 (EN)：纯英文气道连续谱正置肺窗 CT、1.0 mm LoG 热图与六维雷达
│   └── Fig8_Construct_Validity_NTproBNP_and_Firth_Longitudinal.png  # 图 8：六域留出验证、共病机制、cohort848 合并 0-Hit BNP (标注每柱 n) 与 Firth 森林图
├── 04_manuscript/                                                   # 纯顶刊投稿版中英双语摘要与完整原创论著
│   ├── MANUSCRIPT_SingleScan_TriDim_CT_TopJournal_2026.md           # Markdown 完整论著（含表 1–表 7 [含表 3B]、33 篇核销文献与附录 A）
│   └── 单次平扫胸部CT_一扫三维_顶刊投稿版论文_2026.docx                 # 嵌入全部 9 幅 300-DPI 出版图件的 Word 排版投稿稿
├── 05_presentation/                                                 # 纯顶刊投稿/国际学术汇报版宽屏幻灯片
│   └── 单次平扫胸部CT_一扫三维_顶刊投稿版研究汇报_2026.pptx              # 18 页 16:9 宽屏 PPTX（完整嵌入 9 图 + 表 3B + 中文演讲者备注）
├── 06_videos/                                                       # 双场景 1080p 动态视频 (9 幕中文项目汇报版 + ~2.8 分钟英文顶刊 Video Abstract)
│   ├── 一扫三维_平扫CT定量表型_顶刊投稿版讲解_无声版_2026.mp4           # 1080p @ 24fps 九幕无声循环展播版 MP4
│   ├── 一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.mp4        # 1080p @ 24fps 九幕零拉丁字母缩写错读纯中文配音汇报版 MP4
│   ├── 一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.srt        # 九幕中文版帧级精确同步学术字幕文件
│   ├── SingleScan_TriDim_CT_VideoAbstract_English_2026.mp4          # 1080p @ 24fps 国际顶刊投稿精简版英文 Video Abstract (~2.7–2.9 分钟，6 幕)
│   └── SingleScan_TriDim_CT_VideoAbstract_English_2026.srt          # 英文 Video Abstract 帧级精确同步英文字幕文件
└── legacy/                                                          # 历史演进与两版内部审稿回应完整归档（独立隔离）
    ├── README_LEGACY_ARCHIVE.md                                     # 历史版本演进与差异总说明
    ├── v0_original_pre_audit_inspirational/                         # 早期 V0 初版稿件、PPT 与视频归档 (a0647c6)
    ├── v1_internal_review_P0_stripped_ccafa73/                      # 内部审稿回应第一版：P0 剥离 107D 版论文、补数清单与脚本
    └── v2_internal_review_V2_taskbook_response_b1b4848/             # 内部审稿回应第二版：任务书 V2 校准回应版论文、PPT 与视频
```

---

## 核心实测结果速览（Key Verified Results After 4-Stage Automated QC: `1,589 → 1,534` Clean CTs）

| 评估维度 | 代表模型 / 指标 | 主留出批次 1 (`2026-02`) / 晚半程验证 | 第二留出批次 2 (`2026-01`) 及关键校准/样本量说明 |
|---|---|---|---|
| **全人群房颤 (`P1_I48`, `28/357`)** | `CleanBio_129` (L1 / 集成) / `Nomogram-AF5` | **AUC `0.879` (`0.904`) / `0.907`** `[0.837, 0.960]` | 留出 2 (`19/94`) L1/集成 **`0.852` / `0.850`**；`AF5` Brier `0.051` |
| **全人群编码呼衰 (`P4_J96`, `63/357`)** | `CleanBio_129` (CV选定) / `Nomogram-RH5` | **AUC `0.817` / `0.790`** `[0.726, 0.854]` | 较 Wells (`0.682`) $\Delta = +0.135$ ($P = 5.96e-05$)，单 `BV5` `0.751`，`RH5` 斜率 **`0.95`**；留出 2 仅 `11/94` 阳性为 `0.666` `[0.496, 0.813]` |
| **继发肺心病 (`P3_I27_clean`, `74/348`)** | `CleanBio_129` (CV选定) / 跨病种 `J47` (`n=598`) | **AUC `0.759` / `J47 = 0.903`** | 较 Wells (`0.635`) $\Delta = +0.124$ ($P = 3.29e-04$)；留出 2 (`22/92`) 为 **`0.684`** `[0.572, 0.795]` |
| **多器官/任一失代偿 (`P6`/`P5`)** | `CleanBio_129` (CV选定) | **`P6 = 0.801` / `P5 = 0.774`** | `P9` 冠心病较 107D 提升 (`0.626 → 0.687`, $P = 0.0003$)；DCA 在 `0.05–0.70` 正净获益 |
| **早半程锁定气道谱系 (`S1`, `n=498`)** | 物理 5 → 物理 10 → `+1mm LoG` → `+Age/Sex` | **`0.741 → 0.831 → 0.906 → 0.930`** | `Nomogram-Air5 = 0.879`；**留出 `BCOS` (`n=75`) 居中于 `0.494`** |
| **协变量校正 `NT-proBNP` 构念验证** | 纯平扫 CT $P_{	ext{AF}}$（校正年龄/性别/eGFR/AF/HF） | **全集偏 $ho = +0.341$** ($P = 8.78e-19$) | 留出 `2026-02` `0-Hit` (`n=143`) 连续偏 $ho = +0.269$ ($P = 0.0010$)；`cohort848` 合并 `0-Hit` 中位数 `120` (`n=270`)、`187` (`n=54`)、`755` (`n=10`)、`640 pg/mL` (`n=6`) |
| **`cohort848` (`n=814`) Firth 纵向边界** | 校正年龄/性别/CCI/既往住院/基线 ICD | `Q2 vs Q0` 全期心血管 `OR = 1.69` ($P = 0.1266$) | 1 年固定窗口叠加 CT 无显著增量 ($P \ge 0.45$)；`Q3` 偏低 (`OR = 0.77`) 提示死亡竞争风险 |

---

## 一键复现命令（Reproducibility Guide）

请在配置好 `copd-radiomics` Conda 环境后，在仓库根目录 `D:\copd-radiomics` 下按顺序执行：

```powershell
# 1. 运行 34 项核心物理算子、零心表内缩冠脉沟 CAC 与数据一致性单元测试
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" -m pytest tests/ -q

# 2. 运行四级自动化 QC 门禁与全量统计重算 + 脱敏数据打包 -> 01_data/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/run_forensic_reanalysis_p0_to_p3.py
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/compile_forensic_manuscript_and_figures.py
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/export_forensic_patient_scores_and_docx.py
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/package_standalone_submission_scaffold.py

# 3. 重新生成 9 幅 300-DPI 出版级核心图件 (Fig 0 CONSORT 至 Fig 8) -> 03_figures/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_radiomics_figures.py

# 4. 编译纯顶刊投稿版论文 (Markdown + 9 图 Word .docx，33 篇文献 1:1 核销) -> 04_manuscript/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_manuscript_and_docx.py

# 5. 生成 18 页纯顶刊宽屏研究汇报 PPTX -> 05_presentation/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_presentation_ppt.py

# 6. 生成双场景 1080p 视频 (9 幕零错读中文无声版/配音版 + ~2.8 分钟英文顶刊 Video Abstract + SRT) -> 06_videos/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_explainer_video.py
```

> **隐私与伦理声明**：`01_data/` 中全部患者级表格均已执行不可逆 `SHA-256` 脱敏编码，不包含姓名、住院号或原始医院 ID；所有正式期刊投稿前须由医院医学伦理委员会补填 IRB 批件编号。
