# -*- coding: utf-8 -*-
"""Extract quantified ECG, echocardiography and bronchoscopy features.

The input is the UTF-8 CSV exported from the clinical system.  The output is
UTF-8 with BOM so that it opens correctly in Excel.  Every feature has a
status/flag where possible; an empty value means that the report did not
mention the feature, while 0 means an explicit negative finding.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


NEGATIVE = (
    "未见",
    "未发现",
    "未探及",
    "未查见",
    "无",
    "没有",
    "否认",
    "未提示",
    "未显示",
    "未发现明显",
)


def clean(value: object) -> str:
    text = "" if value is None else str(value)
    replacements = {
        "\u3000": " ",
        "，": ",",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "～": "-",
        "—": "-",
        "–": "-",
        "lt;": "<",
        "gt;": ">",
        "≤": "<=",
        "≥": ">=",
        "㎜": "mm",
        "％": "%",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


def joined(row: Dict[str, str], impression_col: str, finding_col: str) -> str:
    impression = clean(row.get(impression_col, ""))
    finding = clean(row.get(finding_col, ""))
    parts = []
    if impression:
        parts.append("[印象] " + impression)
    if finding:
        parts.append("[所见] " + finding)
    return " ".join(parts)


def clauses(text: str) -> Iterable[str]:
    return re.split(r"[。.;；\n]", text)


def occurrences(text: str, patterns: Sequence[str]) -> List[Tuple[re.Match, str, int]]:
    result: List[Tuple[re.Match, str, int]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            left_boundaries = [m.end() for m in re.finditer(r"[。.;；\n]", text[: match.start()])]
            clause_start = max(left_boundaries, default=0)
            right_match = re.search(r"[。.;；\n]", text[match.end():])
            clause_end = match.end() + (right_match.start() if right_match else len(text[match.end():]))
            clause = text[clause_start:clause_end]
            result.append((match, clause, match.start() - clause_start))
    return result


def is_negated(clause: str, relative_start: int) -> bool:
    before = clause[:relative_start]
    # A preceding comma often starts a new finding, e.g. “瓣膜未见异常，
    # 收缩期二尖瓣探及微量反流”.  Do not let the first finding negate the
    # second one.
    before = before.rsplit(",", 1)[-1]
    # Only inspect the short local scope.  This avoids treating
    # “各瓣膜未见异常，二尖瓣轻度反流” as a negative mitral regurgitation.
    before = before[-18:]
    return any(token in before for token in NEGATIVE)


def status(text: str, patterns: Sequence[str]) -> Tuple[str, str]:
    """Return present/absent/not_mentioned and one evidence snippet."""
    hits = occurrences(text, patterns)
    if not hits:
        return "not_mentioned", ""
    positive = [
        (m, c)
        for m, c, rel_start in hits
        if not is_negated(c, rel_start)
        and not any(token in m.group(0) for token in NEGATIVE)
    ]
    selected = positive or hits
    evidence = selected[0][1].strip()
    if positive:
        return "present", evidence[:240]
    return "absent", evidence[:240]


def add_status(out: Dict[str, str], prefix: str, text: str, patterns: Sequence[str]) -> None:
    value, evidence = status(text, patterns)
    out[f"{prefix}_status"] = value
    out[f"{prefix}_flag"] = "1" if value == "present" else ("0" if value == "absent" else "")
    out[f"{prefix}_evidence"] = evidence


def first_number(text: str, patterns: Sequence[str]) -> Tuple[str, str, str]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            value = match.groupdict().get("value", "")
            unit = match.groupdict().get("unit", "")
            operator = match.groupdict().get("operator", "")
            if value:
                return value, unit, operator
    return "", "", ""


def add_numeric(
    out: Dict[str, str],
    prefix: str,
    text: str,
    patterns: Sequence[str],
) -> None:
    value, unit, operator = first_number(text, patterns)
    out[f"{prefix}_value"] = value
    out[f"{prefix}_unit"] = unit
    out[f"{prefix}_operator"] = operator


def severity(text: str, patterns: Sequence[str]) -> str:
    """Get the nearest severity wording for a finding."""
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if not match:
            continue
        scope = text[max(0, match.start() - 12): min(len(text), match.end() + 16)]
        for level in ("重度", "中重度", "中度", "轻-中度", "轻中度", "轻度", "微量", "少量"):
            if level in scope:
                return level
    return ""


def extract_ecg(row: Dict[str, str], out: Dict[str, str]) -> None:
    text = joined(row, "检查信息-心电图-检查印象", "检查信息-心电图-检查所见")
    out["ecg_source_text"] = text
    feature_patterns = {
        "ecg_sinus_bradycardia": [r"窦性心动过缓"],
        "ecg_sinus_tachycardia": [r"窦性心动过速"],
        "ecg_complete_rbbb": [r"完全性右束支传导阻滞"],
        "ecg_lvh_high_voltage": [r"左心室高电压", r"左室高电压"],
        "ecg_st_t_change": [r"ST\s*[- ]?T改变", r"ST段.{0,15}(?:压低|抬高)", r"T波改变"],
        "ecg_abnormal_q_wave": [r"异常.{0,5}Q[”\"]?波?", r"异常[“\"]?Q[”\"]?波", r"\bQS\b"],
        "ecg_ptfv1_abnormal": [r"Ptfv1异常", r"Ptfv1"],
        "ecg_preexcitation": [r"心室预激", r"预激波"],
        "ecg_premature_atrial_beats": [r"频发房性早搏", r"房性早搏", r"房性期前收缩"],
        "ecg_premature_ventricular_beats": [r"室性早搏", r"室性期前收缩"],
        "ecg_limb_lead_low_voltage": [r"肢体导联低电压"],
        "ecg_chest_lead_low_voltage": [r"胸导(?:联)?低电压"],
        "ecg_clockwise_rotation": [r"心脏呈顺钟向转位", r"顺钟向转位"],
        "ecg_counterclockwise_rotation": [r"心脏呈逆钟向转位", r"逆钟向转位"],
        "ecg_poor_r_wave_progression": [r"R波递增不良", r"rV1V2V3递增不良"],
    }
    for prefix, patterns in feature_patterns.items():
        add_status(out, prefix, text, patterns)
    add_numeric(
        out,
        "ecg_qrs_duration",
        text,
        [r"QRS.{0,50}?(?:时限|时间)[^0-9<>=]{0,8}(?P<operator><=|>=|<|>|)?\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>秒|s)"],
    )
    add_numeric(
        out,
        "ecg_heart_rate",
        text,
        [r"心率[^0-9]{0,8}(?P<value>\d+(?:-\d+)?)\s*(?P<unit>次/分|bpm)?"],
    )


def extract_echo(row: Dict[str, str], out: Dict[str, str]) -> None:
    text = joined(row, "检查信息-心脏超声检查-检查印象", "检查信息-心脏超声检查-检查所见")
    out["echo_source_text"] = text
    feature_patterns = {
        "echo_lv_hypertrophy": [r"左心室肥厚", r"左室肥厚", r"左室壁增厚", r"左心室壁增厚"],
        "echo_la_enlargement": [r"左房增大", r"左心房增大"],
        "echo_right_or_biatrial_enlargement": [r"右心增大", r"右房增大", r"双房增大"],
        "echo_aortic_root_or_ascending_aorta_dilation": [r"主动脉窦增宽", r"主动脉窦.{0,8}增宽", r"升主动脉增宽", r"主动脉增宽"],
        "echo_pericardial_effusion": [r"心包积液"],
        "echo_aortic_stenosis": [r"主动脉瓣狭窄"],
        "echo_aortic_regurgitation": [r"主动脉瓣[^。;]{0,20}反流"],
        "echo_mitral_regurgitation": [r"二尖瓣[^。;]{0,20}反流"],
        "echo_tricuspid_regurgitation": [r"三尖瓣[^。;]{0,20}反流"],
        "echo_diastolic_dysfunction": [r"左心室舒张功能减低", r"左室舒张功能减低", r"舒张功能减低", r"舒张功能障碍"],
        "echo_left_function_reduced": [r"左心室收缩功能.{0,5}(?:减低|降低|明显减低)", r"左室收缩功能.{0,5}(?:减低|降低|明显减低)"],
        "echo_right_function_reduced": [r"右心室收缩功能.{0,5}(?:减低|降低|明显减低)", r"右室收缩功能.{0,5}(?:减低|降低|明显减低)"],
        "echo_pulmonary_hypertension": [r"肺动脉高压", r"肺高压"],
        "echo_segmental_wall_motion_abnormality": [r"节段性室壁运动异常", r"节段性室壁运动减弱", r"室壁运动异常"],
    }
    for prefix, patterns in feature_patterns.items():
        add_status(out, prefix, text, patterns)
        if prefix.endswith("regurgitation"):
            out[f"{prefix}_severity"] = severity(text, patterns)

    # “正常” is retained as a categorical observation; it is never converted
    # into an invented numerical LVEF/TAPSE value.
    lvef_status, lvef_evidence = status(text, [r"LVEF", r"左室射血分数", r"左心室射血分数", r"射血分数"])
    out["echo_lvef_status"] = lvef_status
    out["echo_lvef_evidence"] = lvef_evidence
    out["echo_lvef_normal"] = "1" if re.search(r"(?:LVEF|射血分数|左室射血分数|左心室射血分数).{0,12}正常", text, re.I) else ""
    add_numeric(out, "echo_lvef", text, [r"(?:LVEF|左室射血分数|左心室射血分数|射血分数)[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%)"])
    add_numeric(out, "echo_pasp", text, [r"(?:肺动脉收缩压|PASP|sPAP).{0,25}?(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mmHg|毫米汞柱)"])
    add_numeric(out, "echo_tapse", text, [r"TAPSE[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mm|cm)"])
    add_numeric(out, "echo_rv_fac", text, [r"RV[- ]?FAC[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%)?"])
    add_numeric(out, "echo_lavi", text, [r"LAVI[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>ml/m2|mL/m2)?"])
    add_numeric(out, "echo_trv", text, [r"(?:TRV|三尖瓣反流峰值速度)[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>m/s|米/秒)?"])
    add_numeric(out, "echo_ra_area", text, [r"(?:右心房面积|RA面积)[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>cm2|平方厘米)?"])
    add_numeric(out, "echo_lv_gls", text, [r"(?:LV[- ]?GLS|左室整体纵向应变)[^0-9-]{0,10}(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>%)?"])
    add_numeric(out, "echo_rv_free_wall_strain", text, [r"(?:RV\s*free[- ]?wall\s*strain|RVFWLS|右室游离壁应变)[^0-9-]{0,10}(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>%)?"])
    add_numeric(out, "echo_tapse_pasp", text, [r"TAPSE\s*/\s*PASP[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>)"])
    add_numeric(out, "echo_rvfwls_pasp", text, [r"RVFWLS\s*/\s*PASP[^0-9-]{0,10}(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>)"])
    add_numeric(out, "echo_rv_pa_coupling", text, [r"RV[- ]?PA[^0-9-]{0,10}(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>)"])
    for prefix, patterns in {
        "echo_tapse_mentioned": [r"TAPSE"],
        "echo_rv_fac_mentioned": [r"RV[- ]?FAC"],
        "echo_rv_free_wall_strain_mentioned": [r"RV\s*free[- ]?wall\s*strain", r"RVFWLS", r"右室游离壁应变"],
        "echo_tapse_pasp_mentioned": [r"TAPSE\s*/\s*PASP"],
        "echo_rvfwls_pasp_mentioned": [r"RVFWLS\s*/\s*PASP"],
        "echo_rv_pa_coupling_mentioned": [r"RV[- ]?PA"],
    }.items():
        add_status(out, prefix, text, patterns)
    for prefix, patterns in {
        "echo_rv_gwi": [r"RV[- ]?GWI[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mmHg%|mmHg)?"],
        "echo_rv_gcw": [r"RV[- ]?GCW[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mmHg%|mmHg)?"],
        "echo_rv_gww": [r"RV[- ]?GWW[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mmHg%|mmHg)?"],
        "echo_rv_gwe": [r"RV[- ]?GWE[^0-9]{0,10}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%)?"],
    }.items():
        add_numeric(out, prefix, text, patterns)
    for prefix, patterns in {
        "echo_lavi_mentioned": [r"LAVI", r"左心房容积指数"],
        "echo_lv_gls_mentioned": [r"LV[- ]?GLS", r"左室整体纵向应变"],
        "echo_rv_myocardial_work_mentioned": [r"RV-GWI", r"RV-GCW", r"RV-GWW", r"RV-GWE", r"右室心肌功"],
    }.items():
        add_status(out, prefix, text, patterns)
    out["echo_left_function_normal"] = "1" if re.search(r"(?:左心室|左室).{0,8}(?:收缩功能|舒张功能).{0,5}正常", text, re.I) else ""
    out["echo_right_function_normal"] = "1" if re.search(r"(?:右心室|右室).{0,8}收缩功能.{0,5}正常", text, re.I) else ""


def range_values(value: str) -> Tuple[str, str]:
    value = value.replace("～", "-").replace("至", "-")
    pieces = re.split(r"\s*[-~]\s*", value)
    if len(pieces) == 2:
        return pieces[0], pieces[1]
    return value, value


def extract_bronchoscopy(row: Dict[str, str], out: Dict[str, str]) -> None:
    text = joined(row, "检查信息-支气管镜-检查印象", "检查信息-支气管镜-检查所见")
    out["bronchoscopy_source_text"] = text
    feature_patterns = {
        "bronch_new_growth_or_mass": [r"新生物", r"占位性病变", r"占位"],
        "bronch_airway_stenosis_or_obstruction": [r"气道狭窄", r"支气管狭窄", r"闭塞"],
        "bronch_sheath_like_trachea": [r"气管呈鞘状", r"鞘状气管"],
        "bronch_abnormal_mucosa": [r"粘膜.{0,8}(?:结节|黑斑|病变|肥厚|充血|水肿)", r"黏膜.{0,8}(?:结节|黑斑|病变|肥厚|充血|水肿)"],
        "bronch_inflammatory_change": [r"支气管镜下炎性改变", r"炎性改变"],
        "bronch_secretions": [r"痰液", r"分泌物", r"吸痰"],
        "bronch_bleeding": [r"出血", r"咯血"],
        "bronch_abnormal_lavage": [r"灌洗液.{0,10}(?:浑浊|混浊)", r"回收量减少"],
        "bronch_dynamic_airway_collapse": [r"动态气道塌陷", r"气道塌陷"],
        "bronch_scope_passage_abnormal": [r"通过性异常", r"进镜困难", r"不能通过"],
        "bronch_eosinophil_ratio_mentioned": [r"嗜酸性粒细胞比例"],
        "bronch_neutrophil_ratio_mentioned": [r"中性粒细胞比例"],
        "bronch_inflammatory_factor_mentioned": [r"炎症因子"],
    }
    for prefix, patterns in feature_patterns.items():
        add_status(out, prefix, text, patterns)

    add_numeric(out, "bronch_heart_rate", text, [r"心率[^0-9]{0,6}(?P<value>\d+(?:-\d+)?)\s*(?P<unit>次/分|bpm)?"])
    add_numeric(out, "bronch_respiratory_rate", text, [r"呼吸[^0-9]{0,6}(?P<value>\d+(?:-\d+)?)\s*(?P<unit>次/分)?"])
    for source_prefix, target_prefix in (("bronch_heart_rate", "bronch_heart_rate"), ("bronch_respiratory_rate", "bronch_respiratory_rate")):
        raw = out.get(f"{source_prefix}_value", "")
        low, high = range_values(raw) if raw else ("", "")
        out[f"{target_prefix}_min"] = low
        out[f"{target_prefix}_max"] = high
    bp = re.search(r"血压[^0-9]{0,6}(?P<value>\d+\s*/\s*\d+)\s*(?P<unit>mmHg)?", text, re.I)
    out["bronch_blood_pressure_value"] = bp.group("value") if bp else ""
    out["bronch_blood_pressure_unit"] = "mmHg" if bp and bp.group("unit") else ""
    if bp:
        systolic, diastolic = [part.strip() for part in bp.group("value").split("/", 1)]
        out["bronch_systolic_bp"] = systolic
        out["bronch_diastolic_bp"] = diastolic
    else:
        out["bronch_systolic_bp"] = ""
        out["bronch_diastolic_bp"] = ""
    spo2 = re.search(r"SpO2?[^0-9]{0,6}(?P<value>\d+(?:\s*[-]\s*\d+)?)\s*(?P<unit>%)", text, re.I)
    spo2_min, spo2_max = range_values(spo2.group("value")) if spo2 else ("", "")
    out["bronch_spo2_min"] = spo2_min
    out["bronch_spo2_max"] = spo2_max
    out["bronch_spo2_unit"] = spo2.group("unit") if spo2 else ""

    add_numeric(out, "bronch_lavage_injected_volume", text, [r"注入量[^0-9]{0,8}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>ml|mL|毫升)"])
    add_numeric(out, "bronch_lavage_recovered_volume", text, [r"回收量[^0-9]{0,8}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>ml|mL|毫升)"])
    add_numeric(out, "bronch_scope_outer_diameter", text, [r"(?:支气管镜|镜)外径[^0-9]{0,8}(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mm|毫米)"])
    try:
        injected = float(out["bronch_lavage_injected_volume_value"])
        recovered = float(out["bronch_lavage_recovered_volume_value"])
        out["bronch_lavage_recovery_ratio"] = f"{recovered / injected:.6g}" if injected else ""
    except ValueError:
        out["bronch_lavage_recovery_ratio"] = ""

    for prefix, patterns in {
        "bronch_brush_biopsy_count": [r"毛刷.{0,40}?次数[^0-9]{0,5}(?P<value>\d+)", r"毛刷[^。;]{0,40}(?P<value>\d+)次"],
        "bronch_mucosal_biopsy_count": [r"支气管(?:粘|黏)膜活检.{0,40}?次数[^0-9]{0,5}(?P<value>\d+)", r"支气管(?:粘|黏)膜活检[^。;]{0,40}(?P<value>\d+)次"],
        "bronch_transbronchial_biopsy_count": [r"透壁肺活检.{0,40}?次数[^0-9]{0,5}(?P<value>\d+)", r"透壁肺活检[^。;]{0,40}(?P<value>\d+)次"],
    }.items():
        value, _, _ = first_number(text, patterns)
        out[f"{prefix}_value"] = value
        out[f"{prefix}_unit"] = "次" if value else ""
    counts = [out.get(k, "") for k in ("bronch_brush_biopsy_count_value", "bronch_mucosal_biopsy_count_value", "bronch_transbronchial_biopsy_count_value")]
    if any(counts):
        out["bronch_total_biopsy_count_value"] = str(sum(int(x) for x in counts if x.isdigit()))
    else:
        out["bronch_total_biopsy_count_value"] = ""


def build_output_row(row: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {
        "patient_id": clean(row.get("患者id", "")),
        "ecg_exam_name": clean(row.get("检查信息-心电图-检查名称", "")),
        "echo_exam_name": clean(row.get("检查信息-心脏超声检查-检查名称", "")),
        "echo_exam_request_time": clean(row.get("检查信息-心脏超声检查-检查申请时间", "")),
        "echo_exam_report_time": clean(row.get("检查信息-心脏超声检查-检查报告时间", "")),
        "bronchoscopy_exam_name": clean(row.get("检查信息-支气管镜-检查名称", "")),
        "bronchoscopy_exam_request_time": clean(row.get("检查信息-支气管镜-检查申请时间", "")),
        "bronchoscopy_exam_report_time": clean(row.get("检查信息-支气管镜-检查报告时间", "")),
    }
    extract_ecg(row, out)
    extract_echo(row, out)
    extract_bronchoscopy(row, out)
    out["extraction_version"] = "word_targets_rule_v1"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output_rows = [build_output_row(row) for row in rows]
    fieldnames: List[str] = []
    for row in output_rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"input_rows={len(rows)}")
    print(f"output_columns={len(fieldnames)}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
