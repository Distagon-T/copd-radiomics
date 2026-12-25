# Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Radiomics (2026 Standalone Submission Package)

> **单次平扫胸部 CT「一扫三维」定量影像组学表型评估慢性气道疾病谱系与心肺合并症 — 独立顶刊投稿打包目录**  
> **Funding**: Beijing Natural Science Foundation – Daxing Joint Innovation Key Grant (**L256014**)  
> **Reporting Standards**: **TRIPOD+AI** (*BMJ* 2024) & **IBSI** (*Radiology* 2020)

---

## 目录结构总览（Standalone Directory Layout）

```text
SingleScan_TriDim_CT_Submission_2026/
├── README.md                                                        # 本独立投稿包总索引与一键复现说明
├── 01_data/                                                         # 13 份脱敏统计数据与全部出版汇总表 (CSV/JSON)
│   ├── clean_anatomical_and_continuous_hu_1589_anonymized.csv       # 1,589 例 SHA-256 脱敏连续 HU 与三维解剖指标
│   ├── v2_taskbook_biomarkers_1589_anonymized.csv                   # 1,589 例 SHA-256 脱敏六大物理精确标志物域
│   ├── j44_961_anonymized_scores_and_v2_biomarkers.csv              # 961 例 J44 慢阻肺双轴校准概率、四象限与共病脱敏表
│   ├── master_statistical_summary.json                              # 全研究统计总表 (特征数/S1/J47跨病种/BNP/敏感性)
│   ├── quadrant_etiology_and_representative_cases.json              # 四象限病因对比、0-Hit BNP 与代表病例参数
│   ├── table1_cohort_baseline_and_v2_biomarkers.csv                 # 表 1：三批次分病种基线临床与定量 CT 参数
│   ├── table2a_v2_six_domain_physical_biomarkers_validation.csv     # 表 2：六大物理精确生物标志物域留出单变量验证
│   ├── table2b_allcomer_primary_and_secondary_endpoints.csv         # 表 3：全人群主终点 (P1–P9) 与次要终点 (S1–S4)
│   ├── table3_2d_phenotype_quadrants_and_0hit.csv                   # 表 4：留出 2026-02 与基线 0-Hit 二维四象限分布
│   ├── table4_firth_longitudinal_outcomes_cohort848.csv             # 表 5：cohort848 全部随访结局 Firth 惩罚回归
│   ├── table5_cohort848_1yr_prognostic_incremental.csv              # 表 6：1 年固定窗口再住院临床 vs 联合增量 AUC
│   ├── table6_15feature_bedside_nomogram_equations.csv              # 表 7：三轴 15 特征极简床旁列线图性能与校准
│   └── table6_15feature_bedside_nomogram_equations.json             # 附录 A：3 条锁定闭式线性对数几率方程精确权重
├── 02_code/                                                         # 端到端完整可复现 Python 管线与单元测试
│   ├── normalize_ct_batch.py                                        # 双分支预处理（抗混叠平滑+重采样+原始连续HU保护）
│   ├── batch_segment_normalized.py                                  # TotalSegmentator 三引擎 16 靶区分割（含完整主动脉保护）
│   ├── declared_features_lib.py                                     # 六大物理精确算子核心库（球开运算BV5/伴行BAR/核平滑CAC等）
│   ├── compute_clean_anatomical_and_hu_metrics_1589.py              # 1,589 例连续 HU、Wells PA/AscAo 与隆突上气管 TI 批算
│   ├── compute_v2_taskbook_biomarkers_1589.py                       # 1,589 例六大物理校准生物标志物向量化批算
│   ├── run_icd_high_auc_phenotyping.py                              # L1-LASSO 与软秩校准集成器（严格折内填补/截尾/标化）
│   ├── run_forensic_reanalysis_p0_to_p3.py                          # 全人群 P1–P9/S1–S4、早→晚半程、BNP 偏相关与 Firth 回归主控
│   ├── build_topjournal_radiomics_figures.py                        # 8 幅 300-DPI 出版级影像组学核心图件一键生成
│   ├── build_topjournal_manuscript_and_docx.py                      # 纯顶刊投稿版论文 (MD + 8 图 Word .docx) 全自动编译
│   ├── build_topjournal_presentation_ppt.py                         # 16 页纯顶刊投稿版宽屏汇报 PPTX 自动构建
│   ├── build_topjournal_explainer_video.py                          # 双场景 1080p 视频生成 (9 幕零错读中文汇报版 + 6 幕英文顶刊 Video Abstract)
│   └── tests/test_declared_features_and_cohort848_loader.py         # 34 项核心物理算子、否定词解析与数据一致性单元测试
├── 03_figures/                                                      # 8 幅 300-DPI 顶刊出版级影像组学核心图件
│   ├── Fig1_ROC_Curves_AllComer_and_AirwaySpectrum.png              # 图 1：多模型留出 ROC 曲线与 95% Bootstrap 置信带
│   ├── Fig2_2D_Risk_Quadrants_BCOS_Continuum_and_DCA.png            # 图 2：二维四象限散点、患病率阶梯、BCOS 密度与 DCA 净获益
│   ├── Fig3_ThreeAxis_Bedside_Nomograms_and_Calibration.png         # 图 3：三轴 15 特征 0–100 分床旁列线图与留出校准曲线
│   ├── Fig4_Feature_Correlation_Heatmap_and_DomainMatrix.png        # 图 4：23 项核心特征聚类热图、六模块矩阵与跨模态耦合 Top 12
│   ├── Fig5_L1_LASSO_Nonzero_Coefficients_Forest.png                # 图 5：四大核心终点 L1-LASSO 标准化系数森林图（含 5 折稳定度）
│   ├── Fig6_Real_CT_FourQuadrant_Cardiac_PA_Atlas.png               # 图 6：留出四象限代表患者真实平扫 CT 四心腔与肺动脉分叉图谱
│   ├── Fig7_Real_CT_AirwayContinuum_LoG_Radar_Atlas.png             # 图 7：气道连续谱真实 CT、1.0 mm LoG 滤波响应热图与六维雷达
│   └── Fig8_Construct_Validity_NTproBNP_and_Firth_Longitudinal.png  # 图 8：六域留出验证、961 例共病机制、0-Hit BNP 与 Firth 森林图
├── 04_manuscript/                                                   # 纯顶刊投稿版中英双语摘要与完整原创论著
│   ├── MANUSCRIPT_SingleScan_TriDim_CT_TopJournal_2026.md           # Markdown 完整论著（含 7 张三线表与附录 A 闭式方程）
│   └── 单次平扫胸部CT_一扫三维_顶刊投稿版论文_2026.docx                 # 嵌入全部 8 幅 300-DPI 出版图件的 Word 排版投稿稿
├── 05_presentation/                                                 # 纯顶刊投稿/国际学术汇报版宽屏幻灯片
│   └── 单次平扫胸部CT_一扫三维_顶刊投稿版研究汇报_2026.pptx              # 16 页 16:9 宽屏 PPTX（完整嵌入 8 图 + 中文演讲者备注）
├── 06_videos/                                                       # 双场景 1080p 动态视频 (9 幕中文项目汇报版 + ~2.8 分钟英文顶刊 Video Abstract)
│   ├── 一扫三维_平扫CT定量表型_顶刊投稿版讲解_无声版_2026.mp4           # 1080p @ 24fps 九幕无声循环展播版 MP4（聚类热图与 LASSO 森林独立全屏分幕）
│   ├── 一扫三维_平扫CT定量表型_顶刊投稿版讲解_配音解说版_2026.mp4        # 1080p @ 24fps 九幕零英文缩写错读纯中文配音汇报版 MP4 (loudnorm AAC)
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

## 核心实测结果速览（Key Verified Results）

| 评估维度 | 代表模型 / 指标 | 独立留出验证结果 | 关键统计与校准指标 |
|---|---|---|---|
| **全人群房颤 (`P1_I48`, `29/370`)** | `CleanBio_129` (L1 / 集成) / `Nomogram-AF5` | **AUC `0.886` (`0.905`) / `0.912`** `[0.845–0.962]` | 单一 LA 容积 `0.886`；`Age+Sex` `0.582`；Brier `0.050`，截距 `-0.07` |
| **全人群编码呼衰 (`P4_J96`, `69/370`)** | `CleanBio_129` (CV集成 / L1) / `Nomogram-RH5` | **AUC `0.827` (`0.832`) / `0.798`** `[0.735–0.855]` | 显著优于 Wells `PA/AscAo` (`0.689`, $\Delta = +0.138, P = 1.76 \times 10^{-5}$)；单指标 `BV5` `0.754`；校准斜率 **`0.99`** |
| **继发肺心病 (`P3_I27_clean`, `78/360`)** | `CleanBio_129` (CV集成) / 跨病种 `J47` (`n=604`) | **AUC `0.772` / `J47 = 0.906`** | 剔除 `I27.0`/`I26`；留出 `J44` 显著优于 Wells (`0.633`, $\Delta = +0.138, P = 3.31 \times 10^{-5}$)，且较 107D 显著提升 ($P = 0.0445$) |
| **多器官/任一失代偿 (`P6`/`P5`, `n=360`)** | `CleanBio_129` (`SoftRank` / `L1`) | **`P6 = 0.804` / `P5 = 0.768`** | `P9` 冠心病较 107D 显著提升 (`0.649 → 0.683`, $P = 0.0139$)；DCA 在 `0.05–0.70` 全区间正净获益 |
| **早半程锁定气道谱系 (`S1`, `n=510`)** | 物理 5 → 物理 10 → `+1mm LoG` → `+Age/Sex` | **`0.741 → 0.830 → 0.903 → 0.929`** | 同束内腔 `BAR>1.0%` 支扩显著高于慢阻肺 (`1.28%` vs `0.61%`, $q = 2.75 \times 10^{-6}$)；`Nomogram-Air5 = 0.875`；**留出 `BCOS` (`n=77`) = `0.499`** |
| **亚临床 `NT-proBNP` 构念验证** | 纯平扫 CT $P_{\text{AF}}$（校正年龄/性别/eGFR/AF/HF） | **全集偏 $\rho = +0.282$** ($P = 2.75 \times 10^{-13}$) | **留出 `0-Hit` (`n=148`) 偏 $\rho = +0.162$** ($P = 0.0497$)，中位 BNP **`125 → 223 → 414 → 1,199 pg/mL`** |
| **`cohort848` 纵向 Firth 回归边界** | 校正年龄/性别/CCI/既往住院/基线 ICD | `Q2 vs Q0` 全期心血管 `OR = 2.25` ($P = 0.0325$) | 1 年固定窗口叠加 CT 无显著增量 ($P \ge 0.47$)；`Q3` 偏低 (`OR = 0.75`) 提示死亡竞争风险 |

---

## 一键复现命令（Reproducibility Guide）

请在配置好 `copd-radiomics` Conda 环境后，在仓库根目录 `D:\copd-radiomics` 下按顺序执行：

```powershell
# 1. 运行 34 项核心物理算子与数据一致性单元测试
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" -m pytest tests/ -q

# 2. 重新生成 8 幅 300-DPI 出版级影像组学核心图件 -> 03_figures/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_radiomics_figures.py

# 3. 编译纯顶刊投稿版论文 (Markdown + 8 图 Word .docx) -> 04_manuscript/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_manuscript_and_docx.py

# 4. 生成 16 页纯顶刊宽屏研究汇报 PPTX -> 05_presentation/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_presentation_ppt.py

# 5. 生成双场景 1080p 视频 (9 幕零错读中文无声版/配音版 + ~2.8 分钟英文顶刊 Video Abstract + SRT) -> 06_videos/
& "C:\ProgramData\miniconda3\envs\copd-radiomics\python.exe" Analysis/build_topjournal_explainer_video.py
```

> **隐私与伦理声明**：`01_data/` 中全部患者级表格均已执行不可逆 `SHA-256` 脱敏编码，不包含姓名、住院号或原始医院 ID；所有正式期刊投稿前须由医院医学伦理委员会补填 IRB 批件编号。
