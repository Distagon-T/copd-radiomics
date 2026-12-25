# -*- coding: utf-8 -*-
"""Shared dual-branch normalized + 100% cycle-rescued AirQuant loader for cohort848 pipelines.

Provides a non-destructive bridge between the legacy cohort848 inputs
(`cohort848.xlsx` + `ordinal_risk_all_patients_feature_label.csv`) and the unified
2026-12 algorithm:
  1) 100% isotropically normalized (1x1x1 mm^3 + sigma=0.5 mm Gaussian + 25-HU)
     chest CT radiomics, parenchymal, vascular, and 3D cardiac geometry features
     across 2026-05 (n=482) and 2026-02 (n=366) -> 848/848 matched;
  2) Dual-branch continuous-HU preservation for density-threshold biomarkers
     (`CAC_Volume_mm3`, `CAC_Agatston`, `CAC_Mass_mg`, `EpiFat_*`, `FAI_*`) so
     `25-HU` floor binning never truncates [130, 151) HU micro-calcifications;
  3) 100% cycle-rescued (`kernel = 0` trunk-priority maximum spanning forest)
     `AirQuant` 3D airway tree features + `BronchoArtery_Ratio` (`BAR`);
  4) Physiological [0.15, 1.00] guard on `CardioThoracic_Ratio` and strict
     exclusion of organ-volume-confounded `Energy / TotalEnergy` features.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

FEATURE_SOURCE_CHOICES = ("legacy", "dual-branch-normalized")

DEFAULT_VERIF_DIR = Path(os.environ.get("COPD_VERIF_2026_12_DIR", r"E:\DICOM\verification_2026_12"))
DEFAULT_NORM_05 = DEFAULT_VERIF_DIR / "normalized_radiomics" / "2026-05_normalized_radiomics.csv"
DEFAULT_NORM_02 = DEFAULT_VERIF_DIR / "normalized_radiomics" / "2026-02_normalized_radiomics.csv"
DEFAULT_AQ_05 = DEFAULT_VERIF_DIR / "airquant_rescued" / "2026-05_airway_features_rescued.csv"
DEFAULT_AQ_02 = DEFAULT_VERIF_DIR / "airquant_rescued" / "2026-02_airway_features_rescued.csv"
DEFAULT_CALIB_DECLARED = DEFAULT_VERIF_DIR / "calibrated_declared_2088.csv"

# Prespecified cohort848 CT_17 columns -> normalized radiomics column names.
# NOTE: IMG_CAC_Volume_mm3 is intentionally NOT overwritten from 25-HU quantized CT
# (dual-branch continuous-HU protection).
PHENOTYPE_NORM_MAP: dict[str, str] = {
    "IMG_Lung_LAA950_pct": "Lung_LAA950_pct",
    "IMG_Lung_Perc15_HU": "Lung_Perc15_HU",
    "IMG_Lung_Total_Volume_mm3": "Lung_Total_Volume_mm3",
    "Lobe_RUL_LAA950_pct": "Lobe_RUL_LAA950_pct",
    "IMG_PA_Ao_Diameter_Ratio": "PA_Ao_Diameter_Ratio",
    "IMG_Vessel_BV5_pct": "Vessel_BV5_pct",
    "IMG_Vessel_Fractal_Dim": "Vessel_Fractal_Dim",
    "IMG_Vessel_Branching_Density_per_mm": "Vessel_Branching_Density_per_mm",
    "IMG_RV_LV_Volume_Ratio": "RV_LV_Volume_Ratio",
    "IMG_heart_ventricle_right__original_shape_Sphericity": "heart_ventricle_right::original_shape_Sphericity",
    "IMG_heart_atrium_left__original_shape_MeshVolume": "heart_atrium_left::original_shape_MeshVolume",
}

# Prespecified cohort848 AirQuant columns -> 100% cycle-rescued AirQuant column names.
PHENOTYPE_AQ_MAP: dict[str, str] = {
    "IMG_Pi10": "Pi10",
    "IMG_WA_pct_gen3to6": "WA_pct_gen3to6",
    "TD_slope_vs_gen": "TD_slope_vs_gen",
    "mean_sibling_angle": "mean_sibling_angle",
    "IMG_pruning_ratio_gen5": "pruning_ratio_gen5",
    "BronchoArtery_Ratio": "BronchoArtery_Ratio",
}

# Continuous-HU physical threshold features protected from 25-HU floor discretization.
CONTINUOUS_HU_PROTECTED_COLS: tuple[str, ...] = (
    "CAC_Volume_mm3",
    "CAC_Agatston",
    "CAC_Mass_mg",
    "EpiFat_Volume_mm3",
    "EpiFat_Mean_HU",
    "FAI_pericoronary_HU",
)


def is_energy_confounded(col_name: str) -> bool:
    """Return True if a feature name is an organ-volume-confounded Energy/TotalEnergy term."""
    cl = str(col_name).lower()
    return ("_energy" in cl) or ("totalenergy" in cl) or cl.endswith("energy")


def sanitize_ctr_series(s: pd.Series, lo: float = 0.15, hi: float = 1.00) -> pd.Series:
    """Guard CardioThoracic_Ratio against basal narrow-lung-tip division spikes (>1.05 -> NaN, clip [0.15, 1.0])."""
    v = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    v = v.where((v >= lo) & (v <= 1.05), np.nan)
    return v.clip(lower=lo, upper=hi)


def _load_default_norm_and_aq_frames(
    norm_05_csv: Path = DEFAULT_NORM_05,
    norm_02_csv: Path = DEFAULT_NORM_02,
    aq_05_csv: Path = DEFAULT_AQ_05,
    aq_02_csv: Path = DEFAULT_AQ_02,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    for p in (norm_05_csv, norm_02_csv, aq_05_csv, aq_02_csv):
        if not Path(p).is_file():
            raise FileNotFoundError(f"Required dual-branch normalized/rescued feature table not found: {p}")
    norm_df = pd.concat(
        [pd.read_csv(norm_05_csv, low_memory=False), pd.read_csv(norm_02_csv, low_memory=False)],
        ignore_index=True,
    )
    aq_df = pd.concat(
        [pd.read_csv(aq_05_csv, low_memory=False), pd.read_csv(aq_02_csv, low_memory=False)],
        ignore_index=True,
    )
    return norm_df, aq_df


def apply_dual_branch_normalized_To_phenotypes(
    data: pd.DataFrame,
    pid_to_folder: dict[str, str],
    pid_key_col: str = "__pid_key",
    norm_df: pd.DataFrame | None = None,
    aq_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Replace cohort848 CT_17 (+ BAR) columns in `data` with dual-branch normalized + rescued values."""
    if norm_df is None or aq_df is None:
        norm_df, aq_df = _load_default_norm_and_aq_frames()

    out = data.copy()
    folders = out[pid_key_col].astype(str).map(pid_to_folder)
    if folders.isna().any() or (folders == "").any():
        missing_n = int((folders.isna() | (folders == "")).sum())
        raise ValueError(f"Failed to map {missing_n} cohort848 PatientIDs to source_Patient_ID folders.")

    norm_pcol = "Patient_ID" if "Patient_ID" in norm_df.columns else norm_df.columns[0]
    norm_idx = norm_df.drop_duplicates(norm_pcol).set_index(norm_pcol)
    aq_pcol = "patient_folder" if "patient_folder" in aq_df.columns else aq_df.columns[0]
    aq_idx = aq_df.drop_duplicates(aq_pcol).set_index(aq_pcol)

    matched_norm = int(folders.isin(norm_idx.index).sum())
    matched_aq = int(folders.isin(aq_idx.index).sum())

    replaced_norm_cols = []
    for dst_col, src_col in PHENOTYPE_NORM_MAP.items():
        if src_col in norm_idx.columns:
            mapped = pd.to_numeric(folders.map(norm_idx[src_col]), errors="coerce").replace([np.inf, -np.inf], np.nan)
            out[dst_col] = mapped
            replaced_norm_cols.append(dst_col)

    replaced_aq_cols = []
    for dst_col, src_col in PHENOTYPE_AQ_MAP.items():
        if src_col in aq_idx.columns:
            mapped = pd.to_numeric(folders.map(aq_idx[src_col]), errors="coerce").replace([np.inf, -np.inf], np.nan)
            out[dst_col] = mapped
            replaced_aq_cols.append(dst_col)

    # Apply calibrated continuous-HU CAC_Volume_mm3 when calibrated_declared_2088.csv exists
    if DEFAULT_CALIB_DECLARED.is_file() and "IMG_CAC_Volume_mm3" in out.columns:
        cdf = pd.read_csv(DEFAULT_CALIB_DECLARED, usecols=["Patient_ID", "orig_hu::CAC_Volume_mm3"], low_memory=False)
        c_idx = cdf.drop_duplicates("Patient_ID").set_index("Patient_ID")["orig_hu::CAC_Volume_mm3"]
        mapped_cac = pd.to_numeric(folders.map(c_idx), errors="coerce")
        out["IMG_CAC_Volume_mm3"] = mapped_cac.combine_first(pd.to_numeric(out["IMG_CAC_Volume_mm3"], errors="coerce"))

    info = {
        "feature_source": "dual-branch-normalized",
        "matched_normalized_ct_patients": matched_norm,
        "matched_rescued_airquant_patients": matched_aq,
        "total_patients": int(len(out)),
        "replaced_normalized_phenotype_cols": replaced_norm_cols,
        "replaced_rescued_airquant_cols": replaced_aq_cols,
        "continuous_hu_protected_cols": ["IMG_CAC_Volume_mm3"],
    }
    return out, info


def build_dual_branch_full_radiomics_for_matched(
    matched_legacy_df: pd.DataFrame,
    folder_col: str = "source_Patient_ID",
    norm_df: pd.DataFrame | None = None,
    aq_df: pd.DataFrame | None = None,
    ban_energy: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Upgrade a matched legacy radiomics DataFrame (`848 x ~2,280`) to 100%-normalized dual-branch features."""
    if norm_df is None or aq_df is None:
        norm_df, aq_df = _load_default_norm_and_aq_frames()

    if folder_col not in matched_legacy_df.columns:
        raise KeyError(f"Column '{folder_col}' is required to align normalized & rescued tables.")

    out = matched_legacy_df.copy().reset_index(drop=True)
    folders = out[folder_col].astype(str)

    norm_pcol = "Patient_ID" if "Patient_ID" in norm_df.columns else norm_df.columns[0]
    norm_aligned = norm_df.drop_duplicates(norm_pcol).set_index(norm_pcol).reindex(folders).reset_index()
    aq_pcol = "patient_folder" if "patient_folder" in aq_df.columns else aq_df.columns[0]
    aq_aligned = aq_df.drop_duplicates(aq_pcol).set_index(aq_pcol).reindex(folders).reset_index()

    protected_set = set(CONTINUOUS_HU_PROTECTED_COLS)
    meta_skip = {norm_pcol, aq_pcol, "PatientID", "cohort", "index"}

    norm_cols_to_apply = [c for c in norm_aligned.columns if c not in meta_skip and c not in protected_set]
    aq_cols_to_apply = [c for c in aq_aligned.columns if c not in meta_skip and c not in {"status", "error_msg"}]

    norm_num = norm_aligned[norm_cols_to_apply].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    aq_num = aq_aligned[aq_cols_to_apply].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Vectorized non-fragmenting replacement + concatenation of any new normalized/AirQuant columns
    combined_updates = aq_num.combine_first(norm_num)
    keep_base_cols = [c for c in out.columns if c not in combined_updates.columns]
    out = pd.concat([out[keep_base_cols], combined_updates], axis=1).copy()
    n_norm_updated = len(norm_cols_to_apply)
    n_aq_updated = len(aq_cols_to_apply)

    # Apply calibrated continuous-HU declared columns (CAC_Agatston dz/3 + >=1mm^2, CAC_Volume_mm3, EpiFat, FAI)
    if DEFAULT_CALIB_DECLARED.is_file():
        cdf = pd.read_csv(DEFAULT_CALIB_DECLARED, low_memory=False).drop_duplicates("Patient_ID").set_index("Patient_ID")
        for c in CONTINUOUS_HU_PROTECTED_COLS:
            ck = f"orig_hu::{c}"
            if c in out.columns and ck in cdf.columns:
                mapped = pd.to_numeric(folders.map(cdf[ck]), errors="coerce")
                out[c] = mapped.combine_first(pd.to_numeric(out[c], errors="coerce"))

    if "CardioThoracic_Ratio" in out.columns:
        out["CardioThoracic_Ratio"] = sanitize_ctr_series(out["CardioThoracic_Ratio"])

    dropped_energy = []
    if ban_energy:
        dropped_energy = [c for c in out.columns if is_energy_confounded(c)]
        if dropped_energy:
            out = out.drop(columns=dropped_energy)

    # Apply calibrated continuous-HU CAC_Volume_mm3 when calibrated_declared_2088.csv exists
    if DEFAULT_CALIB_DECLARED.is_file() and "IMG_CAC_Volume_mm3" in out.columns:
        cdf = pd.read_csv(DEFAULT_CALIB_DECLARED, usecols=["Patient_ID", "orig_hu::CAC_Volume_mm3"], low_memory=False)
        c_idx = cdf.drop_duplicates("Patient_ID").set_index("Patient_ID")["orig_hu::CAC_Volume_mm3"]
        mapped_cac = pd.to_numeric(folders.map(c_idx), errors="coerce")
        out["IMG_CAC_Volume_mm3"] = mapped_cac.combine_first(pd.to_numeric(out["IMG_CAC_Volume_mm3"], errors="coerce"))

    info = {
        "feature_source": "dual-branch-normalized",
        "matched_normalized_ct_patients": int(folders.isin(set(norm_df[norm_pcol].astype(str))).sum()),
        "matched_rescued_airquant_patients": int(folders.isin(set(aq_df[aq_pcol].astype(str))).sum()),
        "normalized_columns_applied": n_norm_updated,
        "rescued_airquant_columns_applied": n_aq_updated,
        "continuous_hu_protected_columns": [c for c in CONTINUOUS_HU_PROTECTED_COLS if c in out.columns],
        "dropped_energy_confounded_columns": len(dropped_energy),
    }
    return out, info
