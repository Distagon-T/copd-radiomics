# -*- coding: utf-8 -*-
"""Create a compact analysis table from quantified_exam_features.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


ECG_FLAGS = {
    "ecg_bradycardia_score": "ecg_sinus_bradycardia_flag",
    "ecg_tachycardia_score": "ecg_sinus_tachycardia_flag",
    "ecg_complete_rbbb_score": "ecg_complete_rbbb_flag",
    "ecg_lvh_score": "ecg_lvh_high_voltage_flag",
    "ecg_st_t_change_score": "ecg_st_t_change_flag",
    "ecg_abnormal_q_wave_score": "ecg_abnormal_q_wave_flag",
    "ecg_ptfv1_score": "ecg_ptfv1_abnormal_flag",
    "ecg_preexcitation_score": "ecg_preexcitation_flag",
    "ecg_pac_score": "ecg_premature_atrial_beats_flag",
    "ecg_pvc_score": "ecg_premature_ventricular_beats_flag",
    "ecg_limb_low_voltage_score": "ecg_limb_lead_low_voltage_flag",
    "ecg_chest_low_voltage_score": "ecg_chest_lead_low_voltage_flag",
    "ecg_clockwise_rotation_score": "ecg_clockwise_rotation_flag",
    "ecg_counterclockwise_rotation_score": "ecg_counterclockwise_rotation_flag",
    "ecg_poor_r_wave_progression_score": "ecg_poor_r_wave_progression_flag",
}

ECHO_FLAGS = {
    "echo_lv_hypertrophy_score": "echo_lv_hypertrophy_flag",
    "echo_la_enlargement_score": "echo_la_enlargement_flag",
    "echo_right_or_biatrial_enlargement_score": "echo_right_or_biatrial_enlargement_flag",
    "echo_aortic_dilation_score": "echo_aortic_root_or_ascending_aorta_dilation_flag",
    "echo_pericardial_effusion_score": "echo_pericardial_effusion_flag",
    "echo_aortic_stenosis_score": "echo_aortic_stenosis_flag",
    "echo_diastolic_dysfunction_score": "echo_diastolic_dysfunction_flag",
    "echo_left_function_reduced_score": "echo_left_function_reduced_flag",
    "echo_right_function_reduced_score": "echo_right_function_reduced_flag",
    "echo_pulmonary_hypertension_score": "echo_pulmonary_hypertension_flag",
    "echo_segmental_wall_motion_score": "echo_segmental_wall_motion_abnormality_flag",
}

BRONCH_FLAGS = {
    "bronch_new_growth_or_mass_score": "bronch_new_growth_or_mass_flag",
    "bronch_airway_stenosis_or_obstruction_score": "bronch_airway_stenosis_or_obstruction_flag",
    "bronch_sheath_like_trachea_score": "bronch_sheath_like_trachea_flag",
    "bronch_abnormal_mucosa_score": "bronch_abnormal_mucosa_flag",
    "bronch_inflammatory_change_score": "bronch_inflammatory_change_flag",
    "bronch_secretions_score": "bronch_secretions_flag",
    "bronch_bleeding_score": "bronch_bleeding_flag",
    "bronch_abnormal_lavage_score": "bronch_abnormal_lavage_flag",
    "bronch_dynamic_airway_collapse_score": "bronch_dynamic_airway_collapse_flag",
    "bronch_scope_passage_abnormal_score": "bronch_scope_passage_abnormal_flag",
}


def binary(value: str) -> str:
    return value if value in {"0", "1"} else ""


def severity(value: str) -> str:
    return {
        "微量": "1",
        "少量": "1",
        "轻度": "2",
        "轻-中度": "3",
        "轻中度": "3",
        "中度": "4",
        "中重度": "5",
        "重度": "6",
    }.get(value, "")


def severity_columns(row: Dict[str, str], prefix: str) -> Dict[str, str]:
    flag = binary(row.get(f"echo_{prefix}_regurgitation_flag", ""))
    level = severity(row.get(f"echo_{prefix}_regurgitation_severity", ""))
    return {
        f"echo_{prefix}_regurgitation_score": flag,
        f"echo_{prefix}_regurgitation_severity_score": level,
    }


def normal_reduced_score(row: Dict[str, str], normal_col: str, reduced_col: str) -> str:
    if row.get(reduced_col) == "1":
        return "1"
    if row.get(normal_col) == "1":
        return "0"
    return ""


def available_numeric(rows: List[Dict[str, str]], fields: List[str]) -> List[str]:
    return [field for field in fields if any(row.get(field, "") not in {"", None} for row in rows)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    echo_numeric = available_numeric(rows, [
        "echo_lvef_value", "echo_pasp_value", "echo_lavi_value", "echo_lv_gls_value",
        "echo_ra_area_value", "echo_trv_value", "echo_tapse_value", "echo_rv_fac_value",
        "echo_rv_free_wall_strain_value", "echo_tapse_pasp_value", "echo_rvfwls_pasp_value",
        "echo_rv_pa_coupling_value", "echo_rv_gwi_value", "echo_rv_gcw_value",
        "echo_rv_gww_value", "echo_rv_gwe_value",
    ])
    bronch_numeric = [
        "bronch_heart_rate_min", "bronch_heart_rate_max", "bronch_respiratory_rate_min",
        "bronch_respiratory_rate_max", "bronch_systolic_bp", "bronch_diastolic_bp",
        "bronch_spo2_min", "bronch_spo2_max", "bronch_lavage_injected_volume_value",
        "bronch_lavage_recovered_volume_value", "bronch_lavage_recovery_ratio",
        "bronch_brush_biopsy_count_value", "bronch_mucosal_biopsy_count_value",
        "bronch_transbronchial_biopsy_count_value", "bronch_total_biopsy_count_value",
        "bronch_scope_outer_diameter_value",
    ]
    ecg_numeric = ["ecg_qrs_duration_value", "ecg_qrs_duration_operator", "ecg_heart_rate_value"]
    compact_rows: List[Dict[str, str]] = []
    for row in rows:
        out: Dict[str, str] = {"patient_id": row.get("patient_id", "")}
        out["ecg_exam_available"] = "1" if row.get("ecg_source_text", "") else "0"
        out["echo_exam_available"] = "1" if row.get("echo_source_text", "") else "0"
        out["bronch_exam_available"] = "1" if row.get("bronchoscopy_source_text", "") else "0"
        for compact, source in {**ECG_FLAGS, **ECHO_FLAGS, **BRONCH_FLAGS}.items():
            out[compact] = binary(row.get(source, ""))
        out.update(severity_columns(row, "aortic"))
        out.update(severity_columns(row, "mitral"))
        out.update(severity_columns(row, "tricuspid"))
        # The source usually says only “LVEF normal”; a reduced left-heart
        # function statement is not automatically converted into reduced LVEF.
        out["echo_lvef_score"] = "0" if row.get("echo_lvef_normal") == "1" else ""
        out["echo_left_function_score"] = normal_reduced_score(row, "echo_left_function_normal", "echo_left_function_reduced_flag")
        out["echo_right_function_score"] = normal_reduced_score(row, "echo_right_function_normal", "echo_right_function_reduced_flag")

        numeric_fields = ecg_numeric + bronch_numeric + echo_numeric
        for field in numeric_fields:
            out[field] = row.get(field, "")
        compact_rows.append(out)

    fieldnames = [
        "patient_id", "ecg_exam_available", *ECG_FLAGS.keys(), *ecg_numeric,
        "echo_exam_available", *ECHO_FLAGS.keys(),
        "echo_aortic_regurgitation_score", "echo_aortic_regurgitation_severity_score",
        "echo_mitral_regurgitation_score", "echo_mitral_regurgitation_severity_score",
        "echo_tricuspid_regurgitation_score", "echo_tricuspid_regurgitation_severity_score",
        "echo_lvef_score", "echo_left_function_score", "echo_right_function_score", *echo_numeric,
        "bronch_exam_available", *BRONCH_FLAGS.keys(), *bronch_numeric,
    ] if compact_rows else ["patient_id"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(compact_rows)
    print(f"input_rows={len(rows)}")
    print(f"output_rows={len(compact_rows)}")
    print(f"output_columns={len(fieldnames)}")
    print(f"echo_numeric_columns={','.join(echo_numeric) or 'none'}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
