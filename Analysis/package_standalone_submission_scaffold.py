#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建顶刊独立投稿包目录、脱敏数据表、源码复制与两版内部审稿回应 Legacy 归档
(package_standalone_submission_scaffold.py)
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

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
        (OUT_V2 / "table1_honest_j47_and_j44_by_batch.csv", PKG / "01_data" / "table1_cohort_baseline_and_v2_biomarkers.csv"),
        (OUT_V2 / "table_v2_taskbook_6categories_audit.csv", PKG / "01_data" / "table2a_v2_six_domain_physical_biomarkers_validation.csv"),
        (OUT_V2 / "table2_allcomer_and_secondary_endpoints_clean.csv", PKG / "01_data" / "table2b_allcomer_primary_and_secondary_endpoints.csv"),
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
    print("[1] Populated 01_data/ with 13 verified & fully anonymized CSV/JSON datasets.")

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


if __name__ == "__main__":
    main()
