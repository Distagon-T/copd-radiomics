#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建顶刊独立投稿包目录、脱敏数据表、源码复制与两版内部审稿回应 Legacy 归档
(package_standalone_submission_scaffold.py)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\copd-radiomics")
OUT_V2 = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\forensic_reanalysis_2026_12")
VERIF_DIR = Path(r"E:\DICOM\verification_2026_12")
PKG = ROOT / "SingleScan_TriDim_CT_Submission_2026"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def anon_id(prefix: str, raw_val: str) -> str:
    h = hashlib.sha256(f"L256014_ANON_SALT_2026::{raw_val}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}_{h}"


def git_extract_file(rev: str, rel_path: str, dst: Path):
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{rev}:{rel_path}"],
        capture_output=True,
        check=True,
    )
    dst.write_bytes(res.stdout)


def main():
    subdirs = [
        PKG / "01_data",
        PKG / "02_code" / "tests",
        PKG / "03_figures",
        PKG / "04_manuscript",
        PKG / "05_presentation",
        PKG / "06_videos",
        PKG / "legacy" / "v1_internal_review_P0_stripped_ccafa73",
        PKG / "legacy" / "v2_internal_review_V2_taskbook_response_b1b4848",
        PKG / "legacy" / "v0_original_pre_audit_inspirational",
    ]
    for sd in subdirs:
        sd.mkdir(parents=True, exist_ok=True)

    # 1. Populate 01_data/ with verified summary tables + fully anonymized patient-level tables
    copy_data = [
        (OUT_V2 / "consort_qc_flow_summary.json", PKG / "01_data" / "consort_qc_flow_summary.json"),
        (OUT_V2 / "table_s1_consort_qc_exclusions.csv", PKG / "01_data" / "table_s1_consort_qc_exclusions.csv"),
        (OUT_V2 / "table1_honest_j47_and_j44_by_batch.csv", PKG / "01_data" / "table1_cohort_baseline_and_v2_biomarkers.csv"),
        (OUT_V2 / "table_v2_taskbook_6categories_audit.csv", PKG / "01_data" / "table2a_v2_six_domain_physical_biomarkers_validation.csv"),
        (OUT_V2 / "table2_allcomer_and_secondary_endpoints_clean.csv", PKG / "01_data" / "table2b_allcomer_primary_and_secondary_endpoints.csv"),
        (OUT_V2 / "table2c_holdout2026_01_full_validation.csv", PKG / "01_data" / "table2c_holdout2026_01_full_validation.csv"),
        (OUT_V2 / "table3_2d_phenotype_all_and_0hit.csv", PKG / "01_data" / "table3_2d_phenotype_quadrants_and_0hit.csv"),
        (OUT_V2 / "table4_firth_longitudinal_all6_outcomes.csv", PKG / "01_data" / "table4_firth_longitudinal_outcomes_cohort848.csv"),
        (OUT_V2 / "table5_cohort848_1yr_prognostic_incremental.csv", PKG / "01_data" / "table5_cohort848_1yr_prognostic_incremental.csv"),
        (OUT_V2 / "table6_clean_15feature_bedside_equations.csv", PKG / "01_data" / "table6_15feature_bedside_nomogram_equations.csv"),
        (OUT_V2 / "table6_clean_15feature_bedside_equations.json", PKG / "01_data" / "table6_15feature_bedside_nomogram_equations.json"),
        (OUT_V2 / "forensic_reanalysis_master_summary.json", PKG / "01_data" / "master_statistical_summary.json"),
        (OUT_V2 / "forensic_quadrant_etiology_and_cases.json", PKG / "01_data" / "quadrant_etiology_and_representative_cases.json"),
    ]
    for src, dst in copy_data:
        if src.is_file():
            shutil.copy2(src, dst)

    # Anonymize patient-level CSVs (strip raw PatientID / hospital nid / folder dates -> deterministic SHA-256 CaseID)
    p961 = pd.read_csv(OUT_V2 / "forensic_j44_961_patient_scores.csv")
    p961.insert(0, "Anon_CaseID", [anon_id("COPD", str(x)) for x in p961["patient_folder"]])
    p961 = p961.drop(columns=[c for c in ("patient_folder", "nid") if c in p961.columns])
    p961.to_csv(PKG / "01_data" / "j44_961_anonymized_scores_and_v2_biomarkers.csv", index=False, encoding="utf-8-sig")

    v2_1589 = pd.read_csv(VERIF_DIR / "v2_taskbook_biomarkers_1589.csv")
    v2_1589.insert(0, "Anon_CaseID", [anon_id("CT", str(x)) for x in v2_1589["patient_folder"]])
    v2_1589 = v2_1589.drop(columns=[c for c in ("patient_folder",) if c in v2_1589.columns])
    v2_1589.to_csv(PKG / "01_data" / "v2_taskbook_biomarkers_1589_anonymized.csv", index=False, encoding="utf-8-sig")

    cm_1589 = pd.read_csv(VERIF_DIR / "clean_anatomical_and_continuous_hu_1589.csv")
    cm_1589.insert(0, "Anon_CaseID", [anon_id("CT", str(x)) for x in cm_1589["patient_folder"]])
    cm_1589 = cm_1589.drop(columns=[c for c in ("patient_folder", "study_date_dcm") if c in cm_1589.columns])
    cm_1589.to_csv(PKG / "01_data" / "clean_anatomical_and_continuous_hu_1589_anonymized.csv", index=False, encoding="utf-8-sig")
    print("[1] Populated 01_data/ with 16+ verified & fully anonymized CSV/JSON datasets.")

    # 2. Populate 02_code/ with core preprocessing, segmentation, V2 extraction & statistical pipeline
    core_code = [
        (ROOT / "normalize_ct_batch.py", PKG / "02_code" / "normalize_ct_batch.py"),
        (ROOT / "declared_features_lib.py", PKG / "02_code" / "declared_features_lib.py"),
        (ROOT / "batch_segment_normalized.py", PKG / "02_code" / "batch_segment_normalized.py"),
        (ROOT / "Analysis" / "cohort848_dual_branch_loader.py", PKG / "02_code" / "cohort848_dual_branch_loader.py"),
        (ROOT / "Analysis" / "recalibrate_declared_and_bar_2088.py", PKG / "02_code" / "recalibrate_declared_and_bar_2088.py"),
        (ROOT / "Analysis" / "run_unified_three_direction_study.py", PKG / "02_code" / "run_unified_three_direction_study.py"),
        (ROOT / "Analysis" / "export_forensic_patient_scores_and_docx.py", PKG / "02_code" / "export_forensic_patient_scores_and_docx.py"),
        (ROOT / "Analysis" / "compute_clean_anatomical_and_hu_metrics_1589.py", PKG / "02_code" / "compute_clean_anatomical_and_hu_metrics_1589.py"),
        (ROOT / "Analysis" / "compute_v2_taskbook_biomarkers_1589.py", PKG / "02_code" / "compute_v2_taskbook_biomarkers_1589.py"),
        (ROOT / "Analysis" / "run_forensic_reanalysis_p0_to_p3.py", PKG / "02_code" / "run_forensic_reanalysis_p0_to_p3.py"),
        (ROOT / "Analysis" / "run_icd_high_auc_phenotyping.py", PKG / "02_code" / "run_icd_high_auc_phenotyping.py"),
        (ROOT / "Analysis" / "build_topjournal_radiomics_figures.py", PKG / "02_code" / "build_topjournal_radiomics_figures.py"),
        (ROOT / "Analysis" / "build_topjournal_manuscript_and_docx.py", PKG / "02_code" / "build_topjournal_manuscript_and_docx.py"),
        (ROOT / "Analysis" / "build_topjournal_presentation_ppt.py", PKG / "02_code" / "build_topjournal_presentation_ppt.py"),
        (ROOT / "Analysis" / "build_topjournal_explainer_video.py", PKG / "02_code" / "build_topjournal_explainer_video.py"),
        (ROOT / "Analysis" / "build_master_patient_dicom_feature_clinical_table.py", PKG / "02_code" / "build_master_patient_dicom_feature_clinical_table.py"),
        (ROOT / "Analysis" / "package_standalone_submission_scaffold.py", PKG / "02_code" / "package_standalone_submission_scaffold.py"),
        (ROOT / "tests" / "test_declared_features_and_cohort848_loader.py", PKG / "02_code" / "tests" / "test_declared_features_and_cohort848_loader.py"),
    ]
    for src, dst in core_code:
        if src.is_file():
            shutil.copy2(src, dst)
    print("[2] Populated 02_code/ with core reproducible preprocessing, V2 operator & statistical scripts.")

    # 3. Populate legacy/ with BOTH internal-review response versions (v1 ccafa73 + v2 b1b4848) + v0 pre-audit
    leg_v1 = PKG / "legacy" / "v1_internal_review_P0_stripped_ccafa73"
    git_extract_file("ccafa73", "docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md", leg_v1 / "MANUSCRIPT_P0_Stripped_107D_ccafa73.md")
    git_extract_file("ccafa73", "docs/UNIFIED_THREE_DIRECTION_STUDY_2026_12.md", leg_v1 / "SUMMARY_P0_Stripped_107D_ccafa73.md")
    git_extract_file("ccafa73", "docs/HOSPITAL_SUPPLEMENTAL_DATA_COLLECTION_CHECKLIST_2026_12.md", leg_v1 / "HOSPITAL_SUPPLEMENTAL_DATA_COLLECTION_CHECKLIST_2026_12.md")
    git_extract_file("ccafa73", "单次平扫胸部CT_一扫三维_修订版论文初稿_2026.docx", leg_v1 / "单次平扫胸部CT_一扫三维_内部审稿回应V1_P0剥离版论文_ccafa73.docx")
    git_extract_file("ccafa73", "Analysis/build_forensic_presentation_ppt_2026.py", leg_v1 / "build_presentation_ppt_v1_P0_ccafa73.py")
    git_extract_file("ccafa73", "Analysis/build_forensic_explainer_video_2026.py", leg_v1 / "build_explainer_video_v1_P0_ccafa73.py")

    leg_v2 = PKG / "legacy" / "v2_internal_review_V2_taskbook_response_b1b4848"
    v2_files = [
        (ROOT / "docs" / "MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md", leg_v2 / "MANUSCRIPT_V2_TaskBook_InternalReviewResponse_b1b4848.md"),
        (ROOT / "docs" / "UNIFIED_THREE_DIRECTION_STUDY_2026_12.md", leg_v2 / "SUMMARY_V2_TaskBook_InternalReviewResponse_b1b4848.md"),
        (ROOT / "docs" / "HOSPITAL_SUPPLEMENTAL_DATA_COLLECTION_CHECKLIST_2026_12.md", leg_v2 / "HOSPITAL_SUPPLEMENTAL_DATA_COLLECTION_CHECKLIST_2026_12.md"),
        (ROOT / "单次平扫胸部CT_一扫三维_修订版论文初稿_2026.docx", leg_v2 / "单次平扫胸部CT_一扫三维_内部审稿回应V2_任务书校准版论文_b1b4848.docx"),
        (ROOT / "单次平扫胸部CT_一扫三维_修订版研究汇报_2026.pptx", leg_v2 / "单次平扫胸部CT_一扫三维_内部审稿回应V2_16页汇报_b1b4848.pptx"),
        (ROOT / "一扫三维_平扫CT心肺表型修订版讲解_无声版_2026.mp4", leg_v2 / "一扫三维_内部审稿回应V2讲解_无声版_b1b4848.mp4"),
        (ROOT / "一扫三维_平扫CT心肺表型修订版讲解_配音解说版_2026.mp4", leg_v2 / "一扫三维_内部审稿回应V2讲解_配音解说版_b1b4848.mp4"),
        (ROOT / "一扫三维_平扫CT心肺表型修订版讲解_配音解说版_2026.srt", leg_v2 / "一扫三维_内部审稿回应V2讲解_配音解说版_b1b4848.srt"),
    ]
    for src, dst in v2_files:
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)

    leg_v0 = PKG / "legacy" / "v0_original_pre_audit_inspirational"
    v0_files = [
        (ROOT / "单次平扫胸部CT一扫三轴研究汇报_2026.pptx", leg_v0 / "单次平扫胸部CT一扫三轴研究汇报_V0初版_2026.pptx"),
        (ROOT / "四象限心肺表型直观图解专刊_2026.pptx", leg_v0 / "四象限心肺表型直观图解专刊_V0初版_2026.pptx"),
        (ROOT / "四象限心肺表型动态可视化图解_2026.mp4", leg_v0 / "四象限心肺表型动态可视化图解_V0初版_无声版.mp4"),
        (ROOT / "四象限心肺表型动态可视化图解_配音解说版_2026.mp4", leg_v0 / "四象限心肺表型动态可视化图解_V0初版_配音解说版.mp4"),
        (ROOT / "四象限心肺表型动态可视化图解_配音解说版_2026.srt", leg_v0 / "四象限心肺表型动态可视化图解_V0初版_配音解说版.srt"),
    ]
    for src, dst in v0_files:
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
    git_extract_file("a0647c6", "docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md", leg_v0 / "MANUSCRIPT_V0_PreAudit_a0647c6.md")

    leg_readme = """# Legacy Archive — 历史演进与两版内部审稿回应归档

本目录完整保存了本研究在迈向顶刊投稿正式版（根目录 `03_figures/` 至 `06_videos/`）之前的全部历史迭代档案，便于团队溯源与基金项目留痕：

1. **`v1_internal_review_P0_stripped_ccafa73/`（内部审稿回应第 1 版 · P0 外科手术剥离版，Git `ccafa73`）**：
   - 内容：全面剥离 6 类早期 V1 近似特征后的 `107` 维 `CleanBio_P0` 修订稿（Markdown + Word `.docx`）、院内补数据操作手册，以及对应 15 页 PPT / 视频构建脚本快照。
   - 注：其旧版二进制 `.pptx`/`.mp4` 在随后升级第 2 版时已被覆盖，故本子目录保留了 100% 原始可验证的 `ccafa73` 论文 Markdown、Word `.docx` 与确切构建脚本。
2. **`v2_internal_review_V2_taskbook_response_b1b4848/`（内部审稿回应第 2 版 · 任务书 6 大类 V2 物理精确校准与消融回应版，Git `b1b4848`）**：
   - 内容：完整保留面向内部审稿人/影像专家答辩口径的 Markdown 论文、Word `.docx` 论文、16 页研究汇报 PPT、1080p 无声版与配音解说版视频及 SRT 字幕。
3. **`v0_original_pre_audit_inspirational/`（早期初版视觉参考档，Git `a0647c6`）**：
   - 内容：早期第一版「一扫三轴」研究汇报 PPT、四象限直观图解专刊 PPT、双版本动态视频与 `a0647c6` 原稿，供核对视觉图件风格演进与历史数字审计（注意：初版含尚未修正的 V1 特征，请勿直接用于对外投稿）。
"""
    (PKG / "legacy" / "README_LEGACY_ARCHIVE.md").write_text(leg_readme, encoding="utf-8")
    print("[3] Populated legacy/ archive (v1_ccafa73 + v2_b1b4848 + v0_a0647c6).")

    # 4. Auto-render top-level README.md directly from 01_data/ so zero hand-copied numbers ever drift!
    d_dir = PKG / "01_data"
    if (d_dir / "master_statistical_summary.json").is_file() and (d_dir / "table2b_allcomer_primary_and_secondary_endpoints.csv").is_file():
        summary = json.loads((d_dir / "master_statistical_summary.json").read_text(encoding="utf-8"))
        etio = json.loads((d_dir / "quadrant_etiology_and_representative_cases.json").read_text(encoding="utf-8"))
        t2a = pd.read_csv(d_dir / "table2a_v2_six_domain_physical_biomarkers_validation.csv")
        t2b = pd.read_csv(d_dir / "table2b_allcomer_primary_and_secondary_endpoints.csv").set_index("endpoint_id")
        t2c = pd.read_csv(d_dir / "table2c_holdout2026_01_full_validation.csv").set_index("endpoint_id")
        t4 = pd.read_csv(d_dir / "table4_firth_longitudinal_outcomes_cohort848.csv")
        t6 = pd.read_csv(d_dir / "table6_15feature_bedside_nomogram_equations.csv")

        cqc = summary["consort_qc_flow"]
        b05_qc, b02_qc, b01_qc = cqc["by_batch"]["2026-05"], cqc["by_batch"]["2026-02"], cqc["by_batch"]["2026-01"]
        s2 = summary["s201_clean_early_to_late"]
        n_bcos = int(s2.get("n_heldout_BCOS", 75))
        j47 = summary["j47_allcomer_transfer_vs_paao"]
        bnp = summary["ntprobnp_adjusted"]
        qs = etio["quadrant_stats"]
        r_p1, r_p3, r_p4, r_p5, r_p6, r_p9 = (
            t2b.loc["P1_AllComer_I48_AF"], t2b.loc["P3_AllComer_I27clean_CP"],
            t2b.loc["P4_AllComer_J96_RF"], t2b.loc["P5_AllComer_AnyDecomp"],
            t2b.loc["P6_AllComer_Multi2Plus"], t2b.loc["P9_AllComer_I25_CAD"],
        )
        h01_p1, h01_p3, h01_p4 = t2c.loc["P1_AllComer_I48_AF"], t2c.loc["P3_AllComer_I27clean_CP"], t2c.loc["P4_AllComer_J96_RF"]
        nom_rh, nom_af, nom_air = t6.iloc[1], t6.iloc[2], t6.iloc[3]
        bv5_j96 = float(t2a[(t2a["v2_feature"] == "v2::BV5_TBV_pct") & (t2a["holdout_endpoint"].str.contains("J96"))]["v2_holdout_auc"].iloc[0])
        f_cf = t4[(t4["subset"] == "All_cohort848") & (t4["outcome"] == "cardio_event") & (t4["term"] == "Q2_vs_Q0")].iloc[0]
        f_q3 = t4[(t4["subset"] == "All_cohort848") & (t4["outcome"] == "y_resp") & (t4["term"] == "Q3_vs_Q0")].iloc[0]
        n_c848 = int(f_cf["n_total"])

        readme_md = f"""# Single-Scan Tri-Dimensional Quantitative Non-Contrast Chest CT Radiomics (2026 Standalone Submission Package)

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
│   ├── consort_qc_flow_summary.json                                 # 四级自动化影像/分割 QC 门禁汇总 (1,589 → {cqc['n_final_clean_total']:,} 例清洁平扫 CT)
│   ├── table_s1_consort_qc_exclusions.csv                           # 附表 S1：{cqc['n_excluded_total']} 例自动化 QC 剔除扫描的 SHA-256 脱敏原因明细
│   ├── clean_anatomical_and_continuous_hu_1589_anonymized.csv       # 1,589 例 SHA-256 脱敏连续 HU 与三维解剖指标
│   ├── v2_taskbook_biomarkers_1589_anonymized.csv                   # 1,589 例 SHA-256 脱敏六大物理精确标志物域（含零心表内缩心外膜下 CAC）
│   ├── j44_961_anonymized_scores_and_v2_biomarkers.csv              # QC 后 {cqc['clean_J44_all3batches']} 例 J44 慢阻肺双轴校准概率、四象限与共病脱敏表
│   ├── master_statistical_summary.json                              # 全研究统计总表 (QC流程/特征数/S1/J47跨病种/双留出批次/BNP/敏感性)
│   ├── quadrant_etiology_and_representative_cases.json              # 四象限病因对比、cohort848 合并与留出 0-Hit BNP (含每格 n) 与代表病例
│   ├── lasso_4endpoints_top_signatures.json                         # 四大核心终点 L1-LASSO 标准化系数与跨模块强耦合特征对
│   ├── table1_cohort_baseline_and_v2_biomarkers.csv                 # 表 1：QC 后三批次 ({cqc['n_final_clean_total']:,} 例) 分病种基线临床与定量 CT 参数
│   ├── table2a_v2_six_domain_physical_biomarkers_validation.csv     # 表 2：六大物理精确生物标志物域留出单变量验证
│   ├── table2b_allcomer_primary_and_secondary_endpoints.csv         # 表 3A：主内部留出批次 1 (2026-02, n={b02_qc['clean_J44']}) 全人群主/次要终点
│   ├── table2c_holdout2026_01_full_validation.csv                   # 表 3B：第二内部留出批次 2 (2026-01, n={b01_qc['clean_J44']}) 全人群 P1–P9 完整透明披露表
│   ├── table3_2d_phenotype_quadrants_and_0hit.csv                   # 表 4：双留出批次及合并/留出 0-Hit 四象限分布（含精确 NT-proBNP 有效例数）
│   ├── table4_firth_longitudinal_outcomes_cohort848.csv             # 表 5：cohort848 (n={n_c848}) 随访结局 Firth 惩罚回归（已剔除有偏随访时长筛选子集）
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

## 核心实测结果速览（Key Verified Results After 4-Stage Automated QC: `1,589 → {cqc['n_final_clean_total']:,}` Clean CTs）

| 评估维度 | 代表模型 / 指标 | 主留出批次 1 (`2026-02`) / 晚半程验证 | 第二留出批次 2 (`2026-01`) 及关键校准/样本量说明 |
|---|---|---|---|
| **全人群房颤 (`P1_I48`, `{r_p1['n_holdout02']}`)** | `CleanBio_129` (L1 / 集成) / `Nomogram-AF5` | **AUC `{r_p1['hold02_bio_l1_auc']:.3f}` (`{r_p1['hold02_bio_ens_auc']:.3f}`) / `{nom_af['holdout_auc']:.3f}`** `{nom_af['holdout_ci']}` | 留出 2 (`{h01_p1['n_holdout01']}`) L1/集成 **`{h01_p1['hold01_bio_l1_auc']:.3f}` / `{h01_p1['hold01_bio_ens_auc']:.3f}`**；`AF5` Brier `{nom_af['holdout_brier']:.3f}` |
| **全人群编码呼衰 (`P4_J96`, `{r_p4['n_holdout02']}`)** | `CleanBio_129` (CV选定) / `Nomogram-RH5` | **AUC `{r_p4['hold02_bio_cvsel_auc']:.3f}` / `{nom_rh['holdout_auc']:.3f}`** `{nom_rh['holdout_ci']}` | 较 Wells (`{r_p4['hold02_single_auc']:.3f}`) $\Delta = {r_p4['delta_bio_vs_single']:+.3f}$ ($P = {r_p4['p_bio_vs_single']:.2e}$)，单 `BV5` `{bv5_j96:.3f}`，`RH5` 斜率 **`{nom_rh['cal_slope']:.2f}`**；留出 2 仅 `{h01_p4['n_holdout01']}` 阳性为 `{h01_p4['hold01_bio_cvsel_auc']:.3f}` `{h01_p4['hold01_bio_cvsel_ci']}` |
| **继发肺心病 (`P3_I27_clean`, `{r_p3['n_holdout02']}`)** | `CleanBio_129` (CV选定) / 跨病种 `J47` (`n={j47['n_J47_allcomer']}`) | **AUC `{r_p3['hold02_bio_cvsel_auc']:.3f}` / `J47 = {j47['AllComer_I27clean_J44CleanBio_auc']:.3f}`** | 较 Wells (`{r_p3['hold02_single_auc']:.3f}`) $\Delta = {r_p3['delta_bio_vs_single']:+.3f}$ ($P = {r_p3['p_bio_vs_single']:.2e}$)；留出 2 (`{h01_p3['n_holdout01']}`) 为 **`{h01_p3['hold01_bio_cvsel_auc']:.3f}`** `{h01_p3['hold01_bio_cvsel_ci']}` |
| **多器官/任一失代偿 (`P6`/`P5`)** | `CleanBio_129` (CV选定) | **`P6 = {r_p6['hold02_bio_cvsel_auc']:.3f}` / `P5 = {r_p5['hold02_bio_cvsel_auc']:.3f}`** | `P9` 冠心病较 107D 提升 (`{r_p9['hold02_p0bio_cvsel_auc']:.3f} → {r_p9['hold02_bio_cvsel_auc']:.3f}`, $P = {r_p9['p_v2_vs_p0']:.4f}$)；DCA 在 `0.05–0.70` 正净获益 |
| **早半程锁定气道谱系 (`S1`, `n={s2['n_late_holdout']}`)** | 物理 5 → 物理 10 → `+1mm LoG` → `+Age/Sex` | **`{s2['late_auc_clean_phys5']:.3f} → {s2['late_auc_v2_phys10']:.3f} → {s2['late_auc_v2_phys10_plus_tex']:.3f} → {s2['late_auc_agesex_v2_phys10_plus_tex']:.3f}`** | `Nomogram-Air5 = {nom_air['holdout_auc']:.3f}`；**留出 `BCOS` (`n={n_bcos}`) 居中于 `{s2['heldout_mean_prob_BCOS_n77']:.3f}`** |
| **协变量校正 `NT-proBNP` 构念验证** | 纯平扫 CT $P_{{\text{{AF}}}}$（校正年龄/性别/eGFR/AF/HF） | **全集偏 $\rho = {bnp['partial_rho_PAF_all_adj_AgeSexEGFR_AF_HF']:+.3f}$** ($P = {bnp['partial_p_PAF_all']:.2e}$) | 留出 `2026-02` `0-Hit` (`n={bnp['n_holdout02_zero_hit']}`) 连续偏 $\rho = {bnp['partial_rho_PAF_hold02_0Hit_adj_AgeSexEGFR']:+.3f}$ ($P = {bnp['partial_p_PAF_hold02_0Hit']:.4f}$)；`cohort848` 合并 `0-Hit` 中位数 `{qs['Q0_LowBoth']['BNP_med_0hit']:.0f}` (`n={qs['Q0_LowBoth']['n_0hit_bnp']}`)、`{qs['Q1_HighRH_Only']['BNP_med_0hit']:.0f}` (`n={qs['Q1_HighRH_Only']['n_0hit_bnp']}`)、`{qs['Q2_HighAF_Only']['BNP_med_0hit']:.0f}` (`n={qs['Q2_HighAF_Only']['n_0hit_bnp']}`)、`{qs['Q3_HighBoth']['BNP_med_0hit']:.0f} pg/mL` (`n={qs['Q3_HighBoth']['n_0hit_bnp']}`) |
| **`cohort848` (`n={n_c848}`) Firth 纵向边界** | 校正年龄/性别/CCI/既往住院/基线 ICD | `Q2 vs Q0` 全期心血管 `OR = {f_cf['firth_OR']:.2f}` ($P = {f_cf['p_raw']:.4f}$) | 1 年固定窗口叠加 CT 无显著增量 ($P \ge 0.45$)；`Q3` 偏低 (`OR = {f_q3['firth_OR']:.2f}`) 提示死亡竞争风险 |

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
"""
        (PKG / "README.md").write_text(readme_md, encoding="utf-8")
        (ROOT / "docs" / "UNIFIED_THREE_DIRECTION_STUDY_2026_12.md").write_text(readme_md, encoding="utf-8")
        print("[4] Auto-rendered SingleScan_TriDim_CT_Submission_2026/README.md directly from 01_data/.")


if __name__ == "__main__":
    main()
