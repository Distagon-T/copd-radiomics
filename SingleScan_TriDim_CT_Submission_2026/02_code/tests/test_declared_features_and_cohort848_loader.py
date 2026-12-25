# -*- coding: utf-8 -*-
"""Unit tests for `declared_features_lib.py` physical fixes and `cohort848_dual_branch_loader.py`."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Analysis"))

import declared_features_lib as dfl
import cohort848_dual_branch_loader as c848_loader


def _make_sitk(arr_zyx: np.ndarray, spacing_xyz: tuple[float, float, float]) -> sitk.Image:
    img = sitk.GetImageFromArray(arr_zyx)
    img.SetSpacing(tuple(float(x) for x in spacing_xyz))
    return img


def test_vendored_declared_features_lib_copies_stay_identical():
    """All present platform copies (root, Mac, Docker-full, Docker-seg) must remain byte-for-byte synced."""
    paths = [
        PROJECT_ROOT / "declared_features_lib.py",
        PROJECT_ROOT / "mac_pyradiomics" / "declared_features_lib.py",
        PROJECT_ROOT / "docker-radiomics-full" / "declared_features_lib.py",
        PROJECT_ROOT / "docker-radiomics-seg" / "declared_features_lib.py",
    ]
    present = [p for p in paths if p.is_file()]
    assert (PROJECT_ROOT / "declared_features_lib.py").is_file()
    if (PROJECT_ROOT / "mac_pyradiomics").is_dir():
        assert len(present) == 4
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in present}
    assert len(set(hashes.values())) == 1, f"Vendored copies drifted out of sync: {hashes}"


@pytest.mark.parametrize("dz", [0.625, 1.0, 2.5, 5.0])
def test_slice_thickness_invariance_for_vessel_csa_and_pa_diameter(dz: float):
    """Vessel_CSA_mean_mm2 and PA/Aorta equivalent diameters must be invariant to axial slice spacing dz."""
    dx = dy = 1.0
    nz = 20
    shape = (nz, 80, 80)
    ct = np.full(shape, -800, dtype=np.int16)

    # Vessel mask: constant 10x12 mm = 120 mm^2 cross-section across 12 slices
    vessels = np.zeros(shape, dtype=np.uint8)
    vessels[4:16, 20:30, 20:32] = 1

    # PA mask: cylinder of radius R = 14.0 mm (diameter = 28.0 mm) across 10 slices
    yy, xx = np.ogrid[:80, :80]
    disk_r14 = ((yy - 40.0) ** 2 + (xx - 40.0) ** 2) <= (14.0 ** 2)
    pa = np.zeros(shape, dtype=np.uint8)
    pa[5:15, disk_r14] = 1
    expected_pa_diam = 2.0 * np.sqrt(float(disk_r14.sum()) / np.pi)

    masks = {
        "lung_vessels": _make_sitk(vessels, (dx, dy, dz)),
        "pulmonary_artery": _make_sitk(pa, (dx, dy, dz)),
    }
    res = dfl.declared_features(_make_sitk(ct, (dx, dy, dz)), masks)

    assert np.isclose(res["Vessel_CSA_mean_mm2"], 120.0, rtol=1e-6)
    assert np.isclose(res["PA_Equivalent_Diameter_mm"], expected_pa_diam, rtol=1e-6)


def test_agatston_filters_submillimeter_noise_and_scales_by_dz():
    """Single-voxel 0.625 mm speckles (<1.0 mm^2) must yield Agatston=0; >=1 mm^2 plaques scale by dz/3."""
    shape = (30, 64, 64)
    heart = np.zeros(shape, dtype=np.uint8)
    heart[8:22, 16:48, 16:48] = 1

    # Case A: single-voxel quantum noise spike (0.625 x 0.625 = 0.390625 mm^2 < 1.0 mm^2) at 350 HU
    ct_noise = np.full(shape, 40, dtype=np.int16)
    ct_noise[15, 30, 30] = 350
    res_noise = dfl.declared_features(
        _make_sitk(ct_noise, (0.625, 0.625, 0.625)),
        {"heart": _make_sitk(heart, (0.625, 0.625, 0.625))},
    )
    assert res_noise["CAC_Agatston"] == 0.0

    # Case B: 4x4 mm = 16 mm^2 plaque of physical thickness 3.0 mm at 250 HU (weight=2 -> Agatston = 32.0)
    # Compare 3 slices of dz=1.0 mm vs 1 slice of dz=3.0 mm
    ct_1mm = np.full(shape, 40, dtype=np.int16)
    ct_1mm[14:17, 28:32, 28:32] = 250
    res_1mm = dfl.declared_features(
        _make_sitk(ct_1mm, (1.0, 1.0, 1.0)),
        {"heart": _make_sitk(heart, (1.0, 1.0, 1.0))},
    )

    ct_3mm = np.full(shape, 40, dtype=np.int16)
    ct_3mm[15:16, 28:32, 28:32] = 250
    res_3mm = dfl.declared_features(
        _make_sitk(ct_3mm, (1.0, 1.0, 3.0)),
        {"heart": _make_sitk(heart, (1.0, 1.0, 3.0))},
    )
    assert np.isclose(res_1mm["CAC_Agatston"], 32.0, rtol=1e-6)
    assert np.isclose(res_3mm["CAC_Agatston"], 32.0, rtol=1e-6)


def test_cardiothoracic_ratio_ignores_basal_lung_tip_spike_and_truncated_masks():
    """A 1-voxel basal lung tip overlapping an 90-mm heart base must not explode CTR above 1.0."""
    shape = (20, 260, 260)
    ct = np.full(shape, -700, dtype=np.int16)
    heart = np.zeros(shape, dtype=np.uint8)
    lung_l = np.zeros(shape, dtype=np.uint8)
    lung_r = np.zeros(shape, dtype=np.uint8)

    # Mid-thoracic slices z=5..14: heart width = 100 mm, projected lung width = 90 + 110 = 200 mm -> CTR = 0.50
    heart[5:15, 80:160, 80:180] = 1
    lung_l[5:15, 40:200, 30:120] = 1
    lung_r[5:15, 40:200, 120:230] = 1

    # Basal artifact slice z=4: heart width still 90 mm, but lung has only a 1-mm tip!
    heart[4, 90:150, 85:175] = 1
    lung_l[4, 120:122, 100:101] = 1

    res = dfl.declared_features(
        _make_sitk(ct, (1.0, 1.0, 1.0)),
        {
            "heart": _make_sitk(heart, (1.0, 1.0, 1.0)),
            "lung_lower_lobe_left": _make_sitk(lung_l, (1.0, 1.0, 1.0)),
            "lung_lower_lobe_right": _make_sitk(lung_r, (1.0, 1.0, 1.0)),
        },
    )
    assert np.isclose(res["CardioThoracic_Ratio"], 0.50, atol=1e-6)

    # Severely truncated lung mask (<80 mm span) -> NaN
    tiny_lung = np.zeros(shape, dtype=np.uint8)
    tiny_lung[5:15, 100:120, 100:130] = 1  # only 30 mm wide
    res_bad = dfl.declared_features(
        _make_sitk(ct, (1.0, 1.0, 1.0)),
        {
            "heart": _make_sitk(heart, (1.0, 1.0, 1.0)),
            "lung_lower_lobe_left": _make_sitk(tiny_lung, (1.0, 1.0, 1.0)),
        },
    )
    assert np.isnan(res_bad["CardioThoracic_Ratio"])


def test_cohort848_dual_branch_loader_protects_continuous_hu_and_bans_energy():
    """Dual-branch loader must replace normalized/AirQuant cols, protect CAC continuous HU, and ban Energy."""
    legacy_pheno = pd.DataFrame({
        "__pid_key": ["1001", "1002"],
        "IMG_Lung_LAA950_pct": [18.0, 22.0],
        "IMG_CAC_Volume_mm3": [42000.0, 15000.0],
        "IMG_Pi10": [np.nan, 6.1],
        "IMG_pruning_ratio_gen5": [np.nan, 0.2],
    })
    pid_to_folder = {"1001": "PAT_A", "1002": "PAT_B"}
    norm_mock = pd.DataFrame({
        "Patient_ID": ["PAT_A", "PAT_B"],
        "Lung_LAA950_pct": [4.5, 6.2],
        "CAC_Volume_mm3": [180.0, 50.0],  # 25-HU truncated value that MUST NOT overwrite IMG_CAC_Volume_mm3
        "CardioThoracic_Ratio": [133.0, 0.54],
        "heart::original_firstorder_TotalEnergy": [9.9e9, 8.8e9],
    })
    aq_mock = pd.DataFrame({
        "patient_folder": ["PAT_A", "PAT_B"],
        "Pi10": [7.2, 6.1],
        "pruning_ratio_gen5": [0.35, 0.2],
        "BronchoArtery_Ratio": [0.19, 0.26],
    })

    upgraded, info = c848_loader.apply_dual_branch_normalized_To_phenotypes(
        legacy_pheno, pid_to_folder, norm_df=norm_mock, aq_df=aq_mock
    )
    assert np.allclose(upgraded["IMG_Lung_LAA950_pct"], [4.5, 6.2])
    assert np.allclose(upgraded["IMG_CAC_Volume_mm3"], [42000.0, 15000.0])
    assert np.allclose(upgraded["IMG_Pi10"], [7.2, 6.1])
    assert np.allclose(upgraded["BronchoArtery_Ratio"], [0.19, 0.26])
    assert info["matched_normalized_ct_patients"] == 2

    legacy_full = pd.DataFrame({
        "__pid_key": ["1001", "1002"],
        "source_Patient_ID": ["PAT_A", "PAT_B"],
        "Lung_LAA950_pct": [18.0, 22.0],
        "CAC_Volume_mm3": [42000.0, 15000.0],
        "CardioThoracic_Ratio": [133.0, 0.54],
        "Pi10": [np.nan, 6.1],
        "heart::original_firstorder_Energy": [1.0e8, 2.0e8],
    })
    full_up, full_info = c848_loader.build_dual_branch_full_radiomics_for_matched(
        legacy_full, norm_df=norm_mock, aq_df=aq_mock, ban_energy=True
    )
    assert np.allclose(full_up["CAC_Volume_mm3"], [42000.0, 15000.0])
    assert np.isnan(full_up.loc[0, "CardioThoracic_Ratio"])
    assert np.isclose(full_up.loc[1, "CardioThoracic_Ratio"], 0.54)
    assert not any("energy" in c.lower() for c in full_up.columns)
    assert full_info["dropped_energy_confounded_columns"] == 2


def test_p0_toxic_feature_ban_and_negation_aware_nlp_and_firth():
    """Verify P0 toxic feature filter, Chinese negation-aware radiology NLP, CKD-EPI 2021 eGFR, and Firth penalty."""
    import run_forensic_reanalysis_p0_to_p3 as fr

    # 1. P0 toxic / misnamed / generation / discretized-emphysema features must be strictly banned
    for bad in [
        "orig_hu::CAC_Agatston",
        "norm::Vessel_BV5_pct",
        "aq::BronchoArtery_Ratio",
        "norm::Airway_Lobe_RUL_Volume_pct",
        "norm::Airway_Total_Volume_mm3",
        "norm::Diaphragm_R_Fill_Ratio_bottom",
        "norm_rad::trachea::original_shape_Sphericity",
        "norm::PA_Ao_Diameter_Ratio",
        "norm::Lung_Perc15_HU",
        "norm::Lung_LAA950_pct",
        "aq::WA_pct_gen4",
        "aq::max_generation",
        "aq::n_branches",
    ]:
        assert fr.is_toxic_or_banned_feature(bad), f"Expected banned: {bad}"

    for good in [
        "clean::PA_AscAo_Diam_Ratio",
        "clean::Trachea_CrossSec_Index",
        "orig_hu::Lung_Perc15_HU",
        "orig_hu::Lung_LAA950_pct",
        "norm_rad::heart_atrium_left::original_shape_MeshVolume",
        "aq::Pi10",
        "aq::WA_pct_all",
        "v2::BV5_TBV_pct",
        "v2::Local_Companion_BAR_gt1_pct",
        "v2::Log1p_Denoised_CAC_Agatston",
        "v2::AQ_NativeTopology_WA_pct_gen3to6",
        "v2::Diaphragm_3D_DomeHeight_Mean_mm",
    ]:
        assert not fr.is_toxic_or_banned_feature(good), f"Expected allowed: {good}"

    # 2. Negation-aware Chinese radiology NLP
    assert fr.negation_aware_flag("主肺动脉及左右肺动脉未见增宽，心影未见明显增大。", fr.POS_PA_RE) == 0
    assert fr.negation_aware_flag("主肺动脉及左右肺动脉未见增宽，心影未见明显增大。", fr.POS_CM_RE) == 0
    assert fr.negation_aware_flag("心影未见明显增大，但主肺动脉干明显增宽提示肺动脉高压。", fr.POS_PA_RE) == 1
    assert fr.negation_aware_flag("心影明显增大，双侧少量胸腔积液。", fr.POS_CM_RE) == 1

    # 3. CKD-EPI 2021 race-free creatinine eGFR sanity check (88.4 umol/L = 1.0 mg/dL, 70y male -> ~81.7)
    egfr = fr.ckd_epi_2021_egfr(np.array([88.4]), np.array([70.0]), np.array([1.0]))
    assert 75.0 < float(egfr[0]) < 88.0

    # 4. Firth Jeffreys-prior penalized logistic regression stays finite under quasi-complete separation
    y_sep = np.array([0] * 40 + [1, 1, 1, 0])
    x_sep = np.array([[0.0]] * 40 + [[1.0], [1.0], [1.0], [1.0]])
    res = fr.firth_logistic_or(y_sep, x_sep, ["Q2_sparse"])
    or_val = float(res.loc[res["term"] == "Q2_sparse", "OR"].iloc[0])
    assert np.isfinite(or_val) and 5.0 < or_val < 500.0


def test_v2_taskbook_physical_operators_bv5_diaphragm_and_local_bar():
    """Verify V2 3D Euclidean spherical opening BV5/TBV, 3D diaphragm dome height, and local companion BAR."""
    import compute_v2_taskbook_biomarkers_1589 as v2b

    # 1. V2 BV5/TBV must NOT misclassify the outer shell of a large R=6 mm artery as <5 mm²!
    vol = np.zeros((50, 70, 70), dtype=bool)
    yy, xx = np.ogrid[:70, :70]
    # Thin peripheral vessel: 1-voxel line (CSA = 1 mm² < 5 mm²): 30 voxels
    vol[10:40, 15, 15] = True
    # Large central pulmonary artery: radius 6.0 mm (CSA = 113 mm² >> 10 mm²): 30 * 113 = 3390 voxels
    vol[10:40, (yy - 45) ** 2 + (xx - 45) ** 2 <= 6.0 ** 2] = True
    true_pct = 30.0 / float(vol.sum()) * 100.0
    out_bv = v2b.compute_euclidean_spherical_opening_bv5_bv10(vol, (1.0, 1.0, 1.0))
    # V1 shell bug would report >30%; V2 spherical opening stays within ~2% of true_pct (~0.9%)!
    assert out_bv["v2::BV5_TBV_pct"] < 5.0
    assert abs(out_bv["v2::BV5_TBV_pct"] - true_pct) < 3.0

    # 2. V2 3D Diaphragmatic Dome Height: curved dome vs flat hyperinflated base
    yy2, xx2 = np.ogrid[:60, :60]
    in_lung = ((yy2 - 30) ** 2 + (xx2 - 30) ** 2) <= 22 ** 2
    # Curved dome: center rises 24 mm higher than rim
    curved = np.zeros((60, 60, 60), dtype=np.uint8)
    flat = np.zeros((60, 60, 60), dtype=np.uint8)
    for y in range(60):
        for x in range(60):
            if not in_lung[y, x]:
                continue
            r2 = ((y - 30) ** 2 + (x - 30) ** 2) / (22.0 ** 2)
            z_base_curved = int(round(5 + 24.0 * max(0.0, 1.0 - r2)))
            curved[z_base_curved:52, y, x] = 1
            flat[8:52, y, x] = 1
    res_curv = v2b.compute_3d_diaphragm_dome_metrics(_make_sitk(curved, (1.0, 1.0, 1.0)), "Right")
    res_flat = v2b.compute_3d_diaphragm_dome_metrics(_make_sitk(flat, (1.0, 1.0, 1.0)), "Right")
    assert res_curv["v2::Diaphragm_3D_DomeHeight_Right_mm"] >= 12.0
    assert res_flat["v2::Diaphragm_3D_DomeHeight_Right_mm"] == 0.0

    # 3a. Ectatic bronchus (R=3.5 mm) next to companion artery (R=2.0 mm, center dist=7.0 mm -> gap=1.5 mm) -> BAR > 1.3
    lobe = np.zeros((50, 70, 70), dtype=bool)
    lobe[4:46, 4:66, 4:66] = True
    aw = np.zeros((50, 70, 70), dtype=bool)
    ves = np.zeros((50, 70, 70), dtype=bool)
    aw[12:38, (yy - 30) ** 2 + (xx - 28) ** 2 <= 3.5 ** 2] = True
    ves[12:38, (yy - 30) ** 2 + (xx - 35) ** 2 <= 2.0 ** 2] = True
    res_bar = v2b.compute_intraparenchymal_airway_and_local_bar(aw, ves, {"RLL": lobe}, (1.0, 1.0, 1.0))
    assert res_bar["v2::Local_Companion_BAR_mean"] > 1.3
    assert res_bar["v2::Local_Companion_BAR_gt1_pct"] > 80.0

    # 3b. Regression guard against tiny-twig denominator bug:
    # Normal bronchus (R=2.0 mm) with BOTH a tiny 1-voxel twig (x=24.5, gap ~1 mm) AND its true homologous
    # companion artery (R=2.8 mm at x=34, center dist=6.0 mm -> sheath gap=1.2 mm) MUST yield BAR < 1.0 & gt1_pct == 0!
    aw_norm = np.zeros((50, 70, 70), dtype=bool)
    ves_norm = np.zeros((50, 70, 70), dtype=bool)
    aw_norm[12:38, (yy - 30) ** 2 + (xx - 28) ** 2 <= 2.0 ** 2] = True
    ves_norm[12:38, 30, 24] = True  # tiny 1-voxel peribronchial twig right next to wall
    ves_norm[12:38, (yy - 30) ** 2 + (xx - 34) ** 2 <= 2.8 ** 2] = True  # true homologous pulmonary artery
    res_norm = v2b.compute_intraparenchymal_airway_and_local_bar(aw_norm, ves_norm, {"RLL": lobe}, (1.0, 1.0, 1.0))
    assert res_norm["v2::Local_Companion_BAR_mean"] < 0.95
    assert res_norm["v2::Local_Companion_BAR_gt1_pct"] == 0.0

    # 4. Zero-surface-erosion epicardial CAC guard:
    # An epicardial coronary plaque sitting right on/1 mm outside the heart surface in epicardial fat (-80 HU)
    # MUST be preserved (never stripped by inward erosion!), whereas an exterior sternal/rib bone protruding from
    # outside the 4 mm pericardial collar MUST be rejected!
    ct_cac = np.full((30, 60, 60), -80.0, dtype=np.float32)  # epicardial fat background
    h_cac = np.zeros((30, 60, 60), dtype=bool)
    h_cac[6:24, 18:44, 18:44] = True
    ct_cac[h_cac] = 42.0  # myocardium / blood pool
    # True epicardial LAD plaque right at the anterior epicardial groove (y=17..19, x=29..32, z=12..15)
    ct_cac[12:16, 17:20, 29:33] = 420.0
    ag_lad, vol_lad = v2b.score_epicardial_cac_from_arrays(ct_cac, h_cac, None, (1.0, 1.0, 1.0))
    assert ag_lad > 15.0 and vol_lad > 8.0

    # Exterior sternum/rib bone (y=8..17, x=26..36, z=10..20) originating outside heart and merely grazing y=17
    ct_rib = np.full((30, 60, 60), -80.0, dtype=np.float32)
    ct_rib[h_cac] = 42.0
    ct_rib[10:20, 8:18, 26:36] = 650.0
    ag_rib, _ = v2b.score_epicardial_cac_from_arrays(ct_rib, h_cac, None, (1.0, 1.0, 1.0))
    assert ag_rib == 0.0



