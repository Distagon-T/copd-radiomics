# 「一扫三维」平扫胸部 CT 内在效度重构与全自动可复现结果总结（2026-12 法医级审计修订版）

> 📄 **完整修订版学术论文（100% 由脚本自 JSON/CSV 确定性渲染，零手工抄数）**：**[MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md](MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md)**

本总结文档同步记录针对审稿意见 P0–P3 全部本地可闭环整改项的代码重构与重算结果：

## 1. 核心整改与复现脚本清单
- **抗混叠高斯平滑前置与连续 HU 双分支保存修复**：`normalize_ct_batch.py`（先按物理空间执行 `σ = 0.5 mm` 抗混叠高斯平滑再重采样，新增 `--save-continuous-hu`）
- **TotalSegmentator 完整主动脉掩膜备份保护修复（Bug A7）**：`batch_segment_normalized.py`、`batch_segment_largest_slice.py`、`docker-airway-seg/scripts/batch_segment_largest_slice.py`、`batch_segment_contrast_ct.py`、`batch_segment.py`、`batch_segment2.py`、`batch_segment3.py`
- **主肺动脉分叉横断面 Wells `PA/AscAo`、隆突上 `15–25 mm` 横断面气管指数、原始连续 HU `Perc15/LAA-950%` 回填与原始 `.dcm` 头关联审计构建器**：`Analysis/compute_clean_anatomical_and_hu_metrics_1589.py`
- **P0 有毒特征硬断言剥离 + P1 标签/否定词清洗 + P2 全人群主终点/简单基线/早半程锁定纹理/多协变量校正 `NT-proBNP`/Firth 惩罚纵向回归主脚本**：`Analysis/run_forensic_reanalysis_p0_to_p3.py`
- **P3 零手工抄数表格、无截断图件与论文全自动编译器**：`Analysis/compile_forensic_manuscript_and_figures.py`
- **输出目录**：`E:\DICOM\reports\feature_selection_ordinal_ae\forensic_reanalysis_2026_12\`
  - `table1_honest_j47_and_j44_by_batch.csv`
  - `table2_allcomer_and_secondary_endpoints_clean.csv`
  - `table3_2d_phenotype_all_and_0hit.csv`
  - `table4_firth_longitudinal_all6_outcomes.csv`
  - `table5_cohort848_1yr_prognostic_incremental.csv`
  - `table6_clean_15feature_bedside_equations.csv` & `.json`
  - `forensic_reanalysis_master_summary.json`
  - `fig_forensic1_allcomer_benchmarks_and_spectrum.png` & `fig_forensic2_2d_quadrants_bnp_and_firth_prognosis.png`

## 2. 关键修订结果速览（均由代码实算输出）
1. **清洁特征空间**：永久剔除整心平扫伪钙化、伪 `BV5/BV10`、伪 `BAR`、伪“扩张气道%”、伪膈肌指标、受长度混杂的三维气管球形度、`25-HU` 离散图 `Perc15/LAA950` 及全部 `AirQuant` 分代指标后，`CleanBio` 为 **`107` 维**，`CleanFull` 为 **`2162` 维**（其中纯高阶纹理 `1425` 维来自五肺叶 `original+LoG1mm` 与左室心肌 `original+Wavelet`）。
2. **留出批次 `2026-02` 全人群 `J44` 主终点（零灰区剔除）**：
   - 心房颤动 `P1_I48`：单一左房容积 `AUC = 0.886`，`CleanBio`（`L1-LASSO` / 集成）`AUC = 0.886 / 0.905`（校准截距 `-0.27`、斜率 `0.78`）；
   - 肺心病/继发肺高压 `P3_I27clean`（剔除 `I27.0/I26`）：单一 Wells `PA/AscAo` `0.633`，`CleanBio` **`0.748 / 0.749`**（$P = 0.0011$）；
   - 编码呼吸衰竭 `P4_J96`：单一 Wells `PA/AscAo` `0.689`，`CleanBio` **`0.821 / 0.820`**（$P = 1.75e-05$）；
   - 弱信号主终点如实公开：编码心衰 `P2_I50` `0.641 / 0.630`、`J44` 内合并支扩 `P7_BCOS` `0.546 / 0.569`、编码肺气肿 `P8_J43` `0.605 / 0.617`。
3. **100% 早半程锁定（`n = 510`）→ 未接触晚半程（`n = 510`）气道谱系鉴别**：`Age+Sex` `0.825`，清洁物理 5 指标 `0.741`，叠加早半程锁定纹理得分升至 **`0.891`**（$P = 8.07e-12$），合并 `Age+Sex` 后由 `0.870` 升至 **`0.922`**（$P = 2.16e-06$）。
4. **双轴相关性、多协变量校正 `NT-proBNP` 与 Firth 惩罚随访回归**：
   - $P_{	ext{RH}}$ 与 $P_{	ext{AF}}$ 实测 Spearman $ho = 0.322$（留出 `2026-02`），废除 noisy-OR 公式；
   - 同时校正年龄、性别、`CKD-EPI 2021 eGFR` 与基线 `I48/I50` 后，$P_{	ext{AF}}$ 与 `NT-proBNP` 偏相关 $ho = 0.318$（$P = 6.76e-17$；留出 `0-Hit` 无编码亚组 `n = 148` 偏 $ho = 0.210, P = 0.0101$）；
   - `cohort848` Firth 惩罚回归（同时校正年龄、性别、`CCI`、既往 1 年住院次数及基线四项 ICD 编码）：消除稀疏单元格分离膨胀后，`Q2 vs Q0` 仅在全期心血管再住院呈名义正关联（`Firth OR = 2.11 [95% CI: 1.17–3.81], P = 0.0135, FDR q = 0.2438`），1 年心血管（`Firth OR = 1.89 [95% CI: 0.67–5.35], P = 0.2288, FDR q = 0.4243`）、1 年呼吸（`Q1 vs Q0` `Firth OR = 1.27 [95% CI: 0.84–1.93], P = 0.2520, FDR q = 0.4243`）及全期呼吸（`Firth OR = 0.86 [95% CI: 0.58–1.26], P = 0.4404, FDR q = 0.6098`）均无独立显著性，叠加 12 项清洁 CT 宏观指标对 10 变量临床+基线编码模型的 1 年再住院 5 折 CV AUC（`0.577–0.614`）无显著增量（DeLong $P \ge 0.47$），且 `Q3` 呈现未记录死亡竞争风险导致的再住院耗竭现象，明确指出了院内补齐生存右删失日与全因死亡登记的核心方向。
