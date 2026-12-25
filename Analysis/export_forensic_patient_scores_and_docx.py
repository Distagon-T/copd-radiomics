#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新版论文初稿（Word .docx + Markdown 升级）与 961 例清洁四象限实测得分/真实 CT 图谱生成器
(export_forensic_patient_scores_and_docx.py)
=========================================================================================
1. 从 P0–P2 清洁特征空间重新导出 961 例 J44 患者的逐例清洁 P_RH / P_AF / Quadrant / 物理指标 /
   共病病因学（高血压、冠心病、慢性肾病、糖尿病、机械通气、否定词感知放射科报告与 cohort848 指标）表
   (`forensic_j44_961_patient_scores.csv`) 及汇总 JSON (`forensic_quadrant_etiology_and_cases.json`)；
2. 从内部留出批次 2026-02 (n=370) 遴选 Q0 / Q1 / Q2 / Q3 各 1 例典型脱敏患者，加载其真实 1×1×1 mm³
   平扫胸部 CT 与 TotalSegmentator 掩膜，渲染 300-DPI 出版级 **图 3**
   (`fig_forensic3_representative_4quadrant_ct_atlas.png`，仅标注 100% 清洁物理指标：LA/RA 容积、
   RV/LV、横断面 Wells PA/AscAo、隆突上横断面气管指数 TI、原始连续 HU LAA-950%)；
3. 自动升级 `docs/MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md`（补充 Figure 3 图注、研究流程图及伦理/代码声明），
   并直接编译生成排版精美的 **Microsoft Word (.docx) 学术论文初稿**（三线表、中英文双语摘要、IMRaD 全文、
   Tables 1–6、嵌入式 300-DPI Figures 1–3、附录 A 与 34 条核实文献），保存于：
   - `D:\\copd-radiomics\\单次平扫胸部CT_一扫三维_修订版论文初稿_2026.docx`
   - `D:\\copd-radiomics\\docs\\单次平扫胸部CT_一扫三维_修订版论文初稿_2026.docx`
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from scipy.stats import chi2_contingency, kruskal
import SimpleITK as sitk
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_forensic_reanalysis_p0_to_p3 import (  # noqa: E402
    COHORT848_XLSX,
    OUT_DIR,
    POS_CM_RE,
    POS_EF_RE,
    POS_PA_RE,
    SEED,
    build_clean_1589_dataset,
    ckd_epi_2021_egfr,
    negation_aware_flag,
    nid,
)
from run_icd_high_auc_phenotyping import (  # noqa: E402
    fit_calibrated_phenotyper,
    predict_calibrated_phenotyper,
    safe_auc,
)

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

for _fp, _fn in [
    (r"C:\Windows\Fonts\msyh.ttc", "Microsoft YaHei"),
    (r"C:\Windows\Fonts\simhei.ttf", "SimHei"),
]:
    if Path(_fp).exists():
        matplotlib.rcParams["font.sans-serif"] = [_fn, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break


def _window_rgb(slice_2d: np.ndarray, wl: float, ww: float) -> np.ndarray:
    lo, hi = wl - ww / 2.0, wl + ww / 2.0
    g = np.clip((slice_2d - lo) / max(1.0, hi - lo), 0.0, 1.0)
    return np.stack([g, g, g], axis=-1)


def _overlay_mask(rgb: np.ndarray, mask_2d: np.ndarray, hex_color: str, alpha_fill: float = 0.42) -> np.ndarray:
    if not np.any(mask_2d):
        return rgb
    h = hex_color.lstrip("#")
    col = np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0
    out = rgb.copy()
    out[mask_2d] = (1.0 - alpha_fill) * out[mask_2d] + alpha_fill * col
    edge = mask_2d & (~binary_erosion(mask_2d, iterations=2))
    out[edge] = 0.08 * out[edge] + 0.92 * col
    return out


def _crop_square(mask_ref: np.ndarray, pad: int = 36) -> tuple[slice, slice]:
    yy, xx = np.nonzero(mask_ref)
    if len(yy) < 10:
        return slice(0, mask_ref.shape[0]), slice(0, mask_ref.shape[1])
    y0, y1 = max(0, int(yy.min()) - pad), min(mask_ref.shape[0], int(yy.max()) + pad)
    x0, x1 = max(0, int(xx.min()) - pad), min(mask_ref.shape[1], int(xx.max()) + pad)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    half = max(y1 - y0, x1 - x0) // 2
    y0, y1 = max(0, cy - half), min(mask_ref.shape[0], cy + half)
    x0, x1 = max(0, cx - half), min(mask_ref.shape[1], cx + half)
    return slice(y0, y1), slice(x0, x1)


def render_ct_pair_for_patient(cohort: str, folder: str) -> tuple[np.ndarray, np.ndarray]:
    """Load real 1x1x1mm normalized CT + TotalSegmentator masks and render 4-chamber heart & PA-bifurcation views."""
    ndir = Path(r"E:\DICOM") / f"{cohort}-nifti" / folder
    sdir = Path(r"E:\DICOM") / f"{cohort}-seg-normalized" / f"{folder}_masks"
    cts = sorted(glob.glob(str(ndir / "*_normalized.nii.gz")))
    ct_arr = sitk.GetArrayFromImage(sitk.ReadImage(cts[0])).astype(np.float32)

    rois = [
        "heart_atrium_left", "heart_atrium_right", "heart_ventricle_right", "heart_ventricle_left",
        "pulmonary_artery", "aorta", "trachea",
    ]
    masks = {m: sitk.GetArrayFromImage(sitk.ReadImage(str(sdir / f"{m}.nii.gz"))) > 0 for m in rois}

    # Best 4-chamber heart axial slice
    score_h = (
        masks["heart_atrium_left"].sum(axis=(1, 2)) * 1.4
        + masks["heart_atrium_right"].sum(axis=(1, 2)) * 1.2
        + masks["heart_ventricle_right"].sum(axis=(1, 2))
        + masks["heart_ventricle_left"].sum(axis=(1, 2))
    )
    zh = int(np.argmax(score_h))
    rgb_h = _window_rgb(ct_arr[zh], wl=40, ww=380)
    rgb_h = _overlay_mask(rgb_h, masks["heart_ventricle_left"][zh], "#22C55E", 0.34)
    rgb_h = _overlay_mask(rgb_h, masks["heart_ventricle_right"][zh], "#F59E0B", 0.42)
    rgb_h = _overlay_mask(rgb_h, masks["heart_atrium_right"][zh], "#06B6D4", 0.44)
    rgb_h = _overlay_mask(rgb_h, masks["heart_atrium_left"][zh], "#A855F7", 0.48)
    ref_h = (
        masks["heart_atrium_left"][zh] | masks["heart_atrium_right"][zh]
        | masks["heart_ventricle_right"][zh] | masks["heart_ventricle_left"][zh]
    )
    sy, sx = _crop_square(ref_h, pad=36)
    heart_img = (np.clip(np.flipud(rgb_h[sy, sx]), 0, 1) * 255).astype(np.uint8)

    # Best main PA bifurcation axial slice
    score_pa = masks["pulmonary_artery"].sum(axis=(1, 2)) * 1.6 + masks["aorta"].sum(axis=(1, 2)) * 0.6
    zp = int(np.argmax(score_pa))
    rgb_p = _window_rgb(ct_arr[zp], wl=40, ww=380)
    rgb_p = _overlay_mask(rgb_p, masks["aorta"][zp], "#EF4444", 0.42)
    rgb_p = _overlay_mask(rgb_p, masks["pulmonary_artery"][zp], "#FACC15", 0.48)
    rgb_p = _overlay_mask(rgb_p, masks["trachea"][zp], "#38BDF8", 0.45)
    ref_p = masks["pulmonary_artery"][zp] | masks["aorta"][zp] | masks["trachea"][zp]
    sy2, sx2 = _crop_square(ref_p, pad=44)
    pa_img = (np.clip(np.flipud(rgb_p[sy2, sx2]), 0, 1) * 255).astype(np.uint8)
    return heart_img, pa_img


def export_patient_scores_and_ct_atlas() -> tuple[pd.DataFrame, dict, Path]:
    ds = build_clean_1589_dataset()
    meta = ds["meta"]
    Xc = ds["X_clean"]
    coh = meta["cohort"].to_numpy(str)
    is_j44 = meta["main_icd3"].to_numpy(str) == "J44"
    idx_j44 = np.flatnonzero(is_j44)

    all_icds = meta["all_icds"].tolist()
    has_p = lambda prefs: np.array([any(any(c.startswith(p) for p in prefs) for c in xs) for xs in all_icds], dtype=bool)
    h_J96 = has_p(("J96",))
    h_I27_clean = has_p(("I27",)) & (~has_p(("I27.0", "I26")))
    h_I50 = has_p(("I50",))
    h_I48 = has_p(("I48",))
    h_HTN = has_p(("I10", "I11", "I12", "I13"))
    h_CAD = has_p(("I20", "I21", "I22", "I24", "I25"))
    h_CKD = has_p(("N18", "N19"))
    h_DM = has_p(("E10", "E11", "E14"))

    y_rh_all = (h_J96 | h_I27_clean).astype(int)
    y_af_all = h_I48.astype(int)

    X_bio = Xc[ds["clean_bio_cols"]].to_numpy(float)
    tr05_j44 = np.flatnonzero((coh == "2026-05") & is_j44)
    ext_j44 = np.flatnonzero(np.isin(coh, ["2026-02", "2026-01"]) & is_j44)

    def _fit_axis(y_tgt: np.ndarray):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_l1, oof_ens = np.zeros(len(tr05_j44)), np.zeros(len(tr05_j44))
        for itr, iva in skf.split(X_bio[tr05_j44], y_tgt[tr05_j44]):
            b = fit_calibrated_phenotyper(X_bio[tr05_j44][itr], y_tgt[tr05_j44][itr], screen_top80=False, seed=SEED)
            pr = predict_calibrated_phenotyper(b, X_bio[tr05_j44][iva])
            oof_l1[iva], oof_ens[iva] = pr["L1_LASSO"], pr["SoftRank_Ensemble"]
        msel = "SoftRank_Ensemble" if safe_auc(y_tgt[tr05_j44], oof_ens) >= safe_auc(y_tgt[tr05_j44], oof_l1) else "L1_LASSO"
        oof_s = oof_ens if msel == "SoftRank_Ensemble" else oof_l1
        fpr, tpr, thr = roc_curve(y_tgt[tr05_j44], oof_s)
        tau = float(thr[int(np.nanargmax(tpr - fpr))])
        fb = fit_calibrated_phenotyper(X_bio[tr05_j44], y_tgt[tr05_j44], screen_top80=False, seed=SEED)
        sc = np.full(len(meta), np.nan)
        sc[tr05_j44] = oof_s
        sc[ext_j44] = predict_calibrated_phenotyper(fb, X_bio[ext_j44])[msel]
        return sc, tau, msel

    p_rh, tau_rh, m_rh = _fit_axis(y_rh_all)
    p_af, tau_af, m_af = _fit_axis(y_af_all)

    df = pd.DataFrame({
        "cohort": meta.iloc[idx_j44]["cohort"].to_numpy(str),
        "patient_folder": meta.iloc[idx_j44]["patient_folder"].to_numpy(str),
        "nid": meta.iloc[idx_j44]["nid"].to_numpy(str),
        "Age": pd.to_numeric(meta.iloc[idx_j44]["Age"], errors="coerce").to_numpy(float),
        "Sex_Male": pd.to_numeric(meta.iloc[idx_j44]["Sex_Male"], errors="coerce").to_numpy(float),
        "main_icd5": meta.iloc[idx_j44]["main_icd5"].to_numpy(str),
        "P_RH": p_rh[idx_j44],
        "P_AF": p_af[idx_j44],
        "has_J96": h_J96[idx_j44].astype(int),
        "has_I27_clean": h_I27_clean[idx_j44].astype(int),
        "has_I50": h_I50[idx_j44].astype(int),
        "has_I48": h_I48[idx_j44].astype(int),
        "has_HTN": h_HTN[idx_j44].astype(int),
        "has_CAD": h_CAD[idx_j44].astype(int),
        "has_CKD": h_CKD[idx_j44].astype(int),
        "has_DM": h_DM[idx_j44].astype(int),
        "LA_mL": Xc.iloc[idx_j44]["norm_rad::heart_atrium_left::original_shape_MeshVolume"].to_numpy(float) / 1000.0,
        "RA_mL": Xc.iloc[idx_j44]["norm_rad::heart_atrium_right::original_shape_MeshVolume"].to_numpy(float) / 1000.0,
        "RV_LV": Xc.iloc[idx_j44]["norm::RV_LV_Volume_Ratio"].to_numpy(float),
        "CTR": Xc.iloc[idx_j44]["norm::CardioThoracic_Ratio"].to_numpy(float),
        "PA_AscAo": Xc.iloc[idx_j44]["clean::PA_AscAo_Diam_Ratio"].to_numpy(float),
        "PA_Ao_Vol": Xc.iloc[idx_j44]["norm::PA_Ao_Volume_Ratio"].to_numpy(float),
        "Trachea_TI": Xc.iloc[idx_j44]["clean::Trachea_CrossSec_Index"].to_numpy(float),
        "LAA950_pct": Xc.iloc[idx_j44]["orig_hu::Lung_LAA950_pct"].to_numpy(float),
        "Perc15_HU": Xc.iloc[idx_j44]["orig_hu::Lung_Perc15_HU"].to_numpy(float),
        "Pi10_mm": Xc.iloc[idx_j44]["aq::Pi10"].to_numpy(float),
        "Vent_any": (pd.to_numeric(meta.iloc[idx_j44]["Vent_hours"], errors="coerce").fillna(0) > 0).astype(int).to_numpy(),
        "ICU_any": (pd.to_numeric(meta.iloc[idx_j44]["ICU_days"], errors="coerce").fillna(0) > 0).astype(int).to_numpy(),
    })
    df["hit_count"] = df["has_J96"] + df["has_I27_clean"] + df["has_I50"] + df["has_I48"]
    df["zero_hit"] = (df["hit_count"] == 0).astype(int)

    full_rep = meta.iloc[idx_j44]["CT_Impression_Text"].fillna("").to_numpy(str)
    full_fnd = meta.iloc[idx_j44]["CT_Findings_Text"].fillna("").to_numpy(str)
    comb_txt = [f"{a}。{b}" for a, b in zip(full_rep, full_fnd)]
    df["rad_pa"] = [negation_aware_flag(s, POS_PA_RE) for s in comb_txt]
    df["rad_cm"] = [negation_aware_flag(s, POS_CM_RE) for s in comb_txt]
    df["rad_ef"] = [negation_aware_flag(s, POS_EF_RE) for s in comb_txt]

    quads = []
    for rv, av in zip(df["P_RH"], df["P_AF"]):
        hr, ha = rv >= tau_rh, av >= tau_af
        quads.append("Q0_LowBoth" if (not hr and not ha) else ("Q1_HighRH_Only" if (hr and not ha) else ("Q2_HighAF_Only" if (not hr and ha) else "Q3_HighBoth")))
    df["Quadrant"] = quads

    # Merge cohort848 NT-proBNP, eGFR, comorbidities, and outcomes
    c848 = pd.read_excel(COHORT848_XLSX)
    c848["nid"] = c848["pid"].map(nid)
    c848 = c848[c848["nid"] != ""].drop_duplicates("nid").set_index("nid")
    for col_src, col_dst in [
        ("NTproBNP", "NTproBNP"), ("肌酐", "Creatinine"), ("CCI", "CCI"),
        ("y_resp", "y_resp"), ("y_cardio", "y_cardio"), ("y_cp", "y_cp"),
        ("cardio_event", "cardio_event"), ("resp_event", "resp_event"),
    ]:
        df[col_dst] = pd.to_numeric(df["nid"].map(c848[col_src]), errors="coerce")
    df["eGFR"] = ckd_epi_2021_egfr(df["Creatinine"].to_numpy(float), df["Age"].to_numpy(float), df["Sex_Male"].to_numpy(float))

    csv_out = OUT_DIR / "forensic_j44_961_patient_scores.csv"
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # Compute exact etiology & clinical stats per quadrant (Pooled 961 & Holdout 2026-02 n=370)
    q_order = ["Q0_LowBoth", "Q1_HighRH_Only", "Q2_HighAF_Only", "Q3_HighBoth"]
    q_stats = {}
    d02 = df[df["cohort"] == "2026-02"].copy()
    for qk in q_order:
        sq_all = df[df["Quadrant"] == qk]
        sq_02 = d02[d02["Quadrant"] == qk]
        sq_0h = df[(df["Quadrant"] == qk) & (df["zero_hit"] == 1)]
        q_stats[qk] = {
            "n_961": int(len(sq_all)),
            "pct_961": float(len(sq_all) / len(df) * 100.0),
            "n_02": int(len(sq_02)),
            "pct_02": float(len(sq_02) / len(d02) * 100.0),
            "J96_02_pct": float(sq_02["has_J96"].mean() * 100.0),
            "I27_02_pct": float(sq_02["has_I27_clean"].mean() * 100.0),
            "I50_02_pct": float(sq_02["has_I50"].mean() * 100.0),
            "I48_02_pct": float(sq_02["has_I48"].mean() * 100.0),
            "AnyHit_02_pct": float((sq_02["hit_count"] >= 1).mean() * 100.0),
            "Multi2_02_pct": float((sq_02["hit_count"] >= 2).mean() * 100.0),
            "LAA950_med_961": float(sq_all["LAA950_pct"].median()),
            "LA_mL_med_961": float(sq_all["LA_mL"].median()),
            "RA_mL_med_961": float(sq_all["RA_mL"].median()),
            "PA_AscAo_med_961": float(sq_all["PA_AscAo"].median()),
            "Trachea_TI_med_961": float(sq_all["Trachea_TI"].median()),
            "HTN_961_pct": float(sq_all["has_HTN"].mean() * 100.0),
            "CAD_961_pct": float(sq_all["has_CAD"].mean() * 100.0),
            "CKD_961_pct": float(sq_all["has_CKD"].mean() * 100.0),
            "DM_961_pct": float(sq_all["has_DM"].mean() * 100.0),
            "Vent_961_pct": float(sq_all["Vent_any"].mean() * 100.0),
            "rad_PA_961_pct": float(sq_all["rad_pa"].mean() * 100.0),
            "rad_CM_961_pct": float(sq_all["rad_cm"].mean() * 100.0),
            "rad_EF_961_pct": float(sq_all["rad_ef"].mean() * 100.0),
            "BNP_med_all": float(sq_all["NTproBNP"].median()),
            "BNP_med_0hit": float(sq_0h["NTproBNP"].median()),
            "n_0hit_bnp": int(sq_0h["NTproBNP"].notna().sum()),
        }

    # Pick 4 clean, prototypical Holdout 2026-02 representative patients (with complete masks & clean values)
    rep_cases = {}
    d02_ok = d02.dropna(subset=["LA_mL", "RA_mL", "RV_LV", "PA_AscAo", "Trachea_TI", "LAA950_pct"]).copy()
    selectors = {
        "Q0_LowBoth": lambda s: s[(s["Quadrant"] == "Q0_LowBoth") & (s["hit_count"] == 0)].assign(
            score=-s["P_RH"] - s["P_AF"] - np.abs(s["LA_mL"] - 48.0) / 50.0
        ),
        "Q1_HighRH_Only": lambda s: s[(s["Quadrant"] == "Q1_HighRH_Only") & (s["has_J96"] == 1) & (s["has_I27_clean"] == 1) & (s["has_I48"] == 0)].assign(
            score=s["P_RH"] - 0.5 * s["P_AF"] + (s["PA_AscAo"] - 1.0) + (s["LAA950_pct"] / 40.0)
        ),
        "Q2_HighAF_Only": lambda s: s[(s["Quadrant"] == "Q2_HighAF_Only") & (s["has_I48"] == 1) & (s["has_J96"] == 0)].assign(
            score=s["P_AF"] - 0.8 * s["P_RH"] + (s["LA_mL"] / 100.0)
        ),
        "Q3_HighBoth": lambda s: s[(s["Quadrant"] == "Q3_HighBoth") & (s["hit_count"] >= 2) & (s["has_I48"] == 1)].assign(
            score=s["P_RH"] + s["P_AF"] + (s["LA_mL"] + s["RA_mL"]) / 300.0
        ),
    }

    ct_imgs = {}
    for qk in q_order:
        cand = selectors[qk](d02_ok)
        if cand.empty:
            cand = d02_ok[d02_ok["Quadrant"] == qk].assign(score=d02_ok["P_RH"] + d02_ok["P_AF"])
        best = cand.sort_values("score", ascending=False).iloc[0]
        h_img, p_img = render_ct_pair_for_patient("2026-02", str(best["patient_folder"]))
        ct_imgs[qk] = (h_img, p_img)
        icds_lbl = []
        if best["has_J96"]:
            icds_lbl.append("J96呼衰")
        if best["has_I27_clean"]:
            icds_lbl.append("I27肺心")
        if best["has_I50"]:
            icds_lbl.append("I50心衰")
        if best["has_I48"]:
            icds_lbl.append("I48房颤")
        if not icds_lbl:
            icds_lbl.append("0-Hit单纯J44")
        rep_cases[qk] = {
            "cohort": "2026-02",
            "patient_folder": str(best["patient_folder"]),
            "age": int(round(float(best["Age"]))),
            "sex": "男" if float(best["Sex_Male"]) == 1.0 else "女",
            "icd_tags": " + ".join(icds_lbl),
            "P_RH": float(best["P_RH"]),
            "P_AF": float(best["P_AF"]),
            "LA_mL": float(best["LA_mL"]),
            "RA_mL": float(best["RA_mL"]),
            "RV_LV": float(best["RV_LV"]),
            "PA_AscAo": float(best["PA_AscAo"]),
            "PA_Ao_Vol": float(best["PA_Ao_Vol"]),
            "Trachea_TI": float(best["Trachea_TI"]),
            "LAA950_pct": float(best["LAA950_pct"]),
            "NTproBNP": float(best["NTproBNP"]) if pd.notna(best["NTproBNP"]) else None,
        }

    # Render clean 300-DPI Figure 3: 4 Representative Holdout 2026-02 Patients with Clean Physical Metrics ONLY
    fig3 = plt.figure(figsize=(16.5, 9.4), facecolor="white")
    gs3 = GridSpec(2, 4, figure=fig3, hspace=0.38, wspace=0.14)
    fig3.suptitle(
        "图 3：内部留出批次 2026-02 四象限代表患者真实三维平扫 CT 切面与清洁解剖测量对照\n"
        "（上排：心腔四腔切面 [紫=LA, 青=RA, 橙=RV, 绿=LV]；下排：主肺动脉分叉切面 [黄=PA, 红=Ao, 蓝=Trachea]；全部标注清洁指标）",
        fontsize=12.4, fontweight="bold", color="#1a365d", y=0.97,
    )
    q_titles = {
        "Q0_LowBoth": ("Case-Q0 双低代偿型", "#2b6cb0"),
        "Q1_HighRH_Only": ("Case-Q1 右心-呼衰主导型", "#d97706"),
        "Q2_HighAF_Only": ("Case-Q2 左房-房颤主导型", "#7c3aed"),
        "Q3_HighBoth": ("Case-Q3 双高危共病型", "#dc2626"),
    }
    for col_i, qk in enumerate(q_order):
        cinfo = rep_cases[qk]
        h_img, p_img = ct_imgs[qk]
        t_lbl, t_col = q_titles[qk]

        ax_h = fig3.add_subplot(gs3[0, col_i])
        ax_h.imshow(h_img)
        ax_h.set_xticks([]); ax_h.set_yticks([])
        for sp in ax_h.spines.values():
            sp.set_edgecolor(t_col); sp.set_linewidth(2.0)
        bnp_s = f" | BNP={cinfo['NTproBNP']:.0f}" if cinfo["NTproBNP"] is not None else ""
        ax_h.set_title(
            f"{t_lbl}\n{cinfo['age']}岁{cinfo['sex']} · {cinfo['icd_tags']}\nP_RH={cinfo['P_RH']:.2f} · P_AF={cinfo['P_AF']:.2f}{bnp_s}",
            fontsize=9.2, fontweight="bold", color=t_col, pad=6,
        )
        ax_h.set_xlabel(
            f"LA={cinfo['LA_mL']:.0f} mL | RA={cinfo['RA_mL']:.0f} mL | RV/LV={cinfo['RV_LV']:.2f}",
            fontsize=8.6, fontweight="bold", color="#1e293b", labelpad=4,
        )

        ax_p = fig3.add_subplot(gs3[1, col_i])
        ax_p.imshow(p_img)
        ax_p.set_xticks([]); ax_p.set_yticks([])
        for sp in ax_p.spines.values():
            sp.set_edgecolor("#64748b"); sp.set_linewidth(1.4)
        ax_p.set_xlabel(
            f"Wells PA/AscAo={cinfo['PA_AscAo']:.2f} | 3D PA/Ao={cinfo['PA_Ao_Vol']:.2f}\n"
            f"隆突上气管TI={cinfo['Trachea_TI']:.2f} | 连续HU LAA950={cinfo['LAA950_pct']:.1f}%",
            fontsize=8.3, color="#334155", labelpad=5,
        )

    fig3_path = OUT_DIR / "fig_forensic3_representative_4quadrant_ct_atlas.png"
    fig3.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig3)

    payload = {
        "tau_RH": tau_rh,
        "tau_AF": tau_af,
        "model_RH": m_rh,
        "model_AF": m_af,
        "quadrant_stats": q_stats,
        "representative_cases_2026_02": rep_cases,
        "fig3_path": str(fig3_path),
    }
    with open(OUT_DIR / "forensic_quadrant_etiology_and_cases.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("[1] Exported clean 961-patient scores, comorbidity etiology stats & Figure 3 CT Atlas ->", fig3_path)
    for qk in q_order:
        qs = q_stats[qk]
        print(
            f"    {qk:15s}: n02={qs['n_02']:3d} ({qs['pct_02']:4.1f}%) | J96={qs['J96_02_pct']:4.1f}% I27={qs['I27_02_pct']:4.1f}% I48={qs['I48_02_pct']:4.1f}% "
            f"| LAA950={qs['LAA950_med_961']:4.1f}% LA={qs['LA_mL_med_961']:5.1f}mL | HTN={qs['HTN_961_pct']:4.1f}% CAD={qs['CAD_961_pct']:4.1f}% CKD={qs['CKD_961_pct']:4.1f}% "
            f"| Vent={qs['Vent_961_pct']:4.1f}% | BNP(all/0Hit)={qs['BNP_med_all']:.0f}/{qs['BNP_med_0hit']:.0f}"
        )
    return df, payload, fig3_path


# =========================================================================== #
# Word (.docx) Academic Manuscript Compiler (Three-Line Tables + 300-DPI Figs)
# =========================================================================== #
def _set_cell_shading(cell, fill_hex: str):
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def _set_three_line_table_borders(table):
    """Apply clean Lancet/Radiology academic three-line table (三线表) borders."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="1A365D"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1A365D"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def _add_formatted_runs(p, text: str, base_size: float = 10.5, base_color=RGBColor(0x1E, 0x29, 0x3B), base_bold: bool = False):
    """Parse **bold**, `code`, and *italic* inline Markdown spans cleanly into Word runs."""
    # Clean inline LaTeX math symbols to crisp Unicode for native Word readability
    clean = text.replace(r"$\Delta\text{AUC}", "ΔAUC").replace(r"\Delta\text{AUC}", "ΔAUC")
    clean = clean.replace(r"$P", "P").replace(r"\rho", "ρ").replace(r"\kappa", "κ").replace(r"\tau", "τ")
    clean = clean.replace(r"\text{RH}", "RH").replace(r"\text{AF}", "AF").replace(r"\text{Air}", "Air")
    clean = clean.replace(r"\text{OR}", "OR").replace(r"\text{mL/min/1.73 m}^2", "mL/min/1.73 m²")
    clean = clean.replace(r"\times 10^{-", "×10⁻").replace(r"\times 10^{", "×10^")
    clean = clean.replace(r"\ge", "≥").replace(r"\le", "≤").replace(r"\approx", "≈").replace(r"\beta", "β").replace(r"\pi", "π")
    clean = clean.replace("_{\\text{RH}}", "_RH").replace("_{\\text{AF}}", "_AF").replace("_{RH}", "_RH").replace("_{AF}", "_AF")
    clean = clean.replace("$", "").replace("\\ ", " ").replace("\\", "")
    # Tidy residual brace pairs
    clean = re.sub(r"\{([^{}]+)\}", r"\1", clean)

    token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
    parts = token_re.split(clean)
    for part in parts:
        if not part:
            continue
        bold = base_bold
        italic = False
        txt = part
        font_name = "微软雅黑"
        if part.startswith("**") and part.endswith("**"):
            bold = True
            txt = part[2:-2]
        elif part.startswith("`") and part.endswith("`"):
            txt = part[1:-1]
            font_name = "Consolas"
        elif part.startswith("*") and part.endswith("*"):
            italic = True
            txt = part[1:-1]
        run = p.add_run(txt)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(base_size)
        run.font.color.rgb = base_color
        run.font.name = font_name
        rPr = run._element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.append(rFonts)
        rFonts.set(qn("w:eastAsia"), "微软雅黑")


def add_md_table_to_doc(doc: Document, md_lines: list[str]):
    rows = []
    for ln in md_lines:
        s = ln.strip().strip("|")
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", s)]
        rows.append(cells)
    # Remove separator row (---)
    if len(rows) >= 2 and all(re.match(r"^:?-{2,}:?$", c.strip()) for c in rows[1]):
        header = rows[0]
        body = rows[2:]
    else:
        header = rows[0]
        body = rows[1:]

    ncols = len(header)
    tbl = doc.add_table(rows=1 + len(body), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_three_line_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    # Repeat header row on page breaks
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, htxt in enumerate(header):
        cell = hdr_cells[j]
        _set_cell_shading(cell, "EAF1F8")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        _add_formatted_runs(p, htxt, base_size=8.2, base_color=RGBColor(0x0F, 0x29, 0x4A), base_bold=True)

    # Data rows
    for i, rdata in enumerate(body):
        rcells = tbl.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j in range(ncols):
            val = rdata[j] if j < len(rdata) else ""
            cell = rcells[j]
            _set_cell_shading(cell, bg)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            _add_formatted_runs(p, val, base_size=7.8, base_color=RGBColor(0x1E, 0x29, 0x3B), base_bold=(j == 0 and i == 0))

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def upgrade_md_and_build_docx(etiology_payload: dict, fig3_path: Path):
    ms_md_path = ROOT / "docs" / "MANUSCRIPT_SINGLE_SCAN_THREE_AXIS_CT_2026.md"
    md_text = ms_md_path.read_text(encoding="utf-8")

    # Add Figure 3 legend & Ethics/Code Availability into Markdown manuscript if not yet present
    if "fig_forensic3_representative_4quadrant_ct_atlas.png" not in md_text:
        fig3_legend = (
            "- **图 3（`fig_forensic3_representative_4quadrant_ct_atlas.png`，由 `Analysis/export_forensic_patient_scores_and_docx.py` 自动渲染）**："
            "内部留出批次 `2026-02` 中 `Q0 / Q1 / Q2 / Q3` 四象限典型脱敏患者的真实 `1×1×1 mm³` 平扫胸部 CT 切面叠加图"
            "（上排：四心腔切面；下排：主肺动脉分叉切面），全部标注经物理核验的清洁解剖与连续 HU 测量值"
            "（左/右心房容积、`RV/LV`、横断面 Wells `PA/AscAo`、三维 `PA/Ao`、隆突上气管指数与连续 HU `LAA-950%`）。\n"
            "\n---\n\n"
            "## 伦理声明、利益冲突与代码可及性（Declarations & Code Availability）\n\n"
            "- **伦理审批（Ethics Approval）**：本研究为回顾性脱敏数据分析（对应北京市自然科学基金重点项目 `L256014`）；正式投稿前须在院内补齐医院医学伦理委员会批件编号（IRB Approval No. `[待医院伦理办补填]`）及豁免知情同意说明。\n"
            "- **代码可复现性（Code Availability）**：全部预处理修复（`normalize_ct_batch.py`）、主动脉掩膜保护（`batch_segment_*.py`）、清洁解剖/连续 HU 指标重算（`Analysis/compute_clean_anatomical_and_hu_metrics_1589.py`）、P0–P2 重构分析（`Analysis/run_forensic_reanalysis_p0_to_p3.py`）、P3 自动论文编译（`Analysis/compile_forensic_manuscript_and_figures.py`）及 33 项 `pytest` 单元测试均已开源归档于 `https://github.com/Distagon-T/copd-radiomics`。\n"
        )
        md_text = md_text.replace("\n---\n\n## 附录 A：", "\n" + fig3_legend + "\n---\n\n## 附录 A：")
        ms_md_path.write_text(md_text, encoding="utf-8")

    # Build publication-formatted Word .docx directly from the verified Markdown + 300-DPI Figures 1-3!
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        # Header & Footer
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_h = hdr.add_run("单次平扫胸部 CT「一扫三维」定量影像表型研究（修订版论文初稿 · 2026）")
        r_h.font.size = Pt(8.5)
        r_h.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        r_h.font.name = "微软雅黑"

        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_f = ftr.add_run("北京市自然科学基金-大兴创新联合基金重点项目（L256014）  |  TRIPOD+AI & IBSI 合规修订版")
        r_f.font.size = Pt(8.5)
        r_f.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        r_f.font.name = "微软雅黑"

    # Base Normal style
    st_norm = doc.styles["Normal"]
    st_norm.font.name = "微软雅黑"
    st_norm.font.size = Pt(10.5)
    st_norm.paragraph_format.line_spacing = 1.25
    st_norm.paragraph_format.space_after = Pt(5)

    fig_files = {
        "fig1": (OUT_DIR / "fig_forensic1_allcomer_benchmarks_and_spectrum.png", "图 1. 留出批次 2026-02 全人群零剔除主终点（P1–P8）模型对照与早→晚半程气道谱系纹理消融"),
        "fig2": (OUT_DIR / "fig_forensic2_2d_quadrants_bnp_and_firth_prognosis.png", "图 2. 双轴相关心肺表型四象限、基线 0-Hit NT-proBNP、否定词感知报告一致性与 Firth 惩罚纵向回归"),
        "fig3": (fig3_path, "图 3. 留出批次 2026-02 四象限典型脱敏患者真实三维平扫 CT 四心腔与主肺动脉分叉切面图谱"),
    }

    lines = md_text.splitlines()
    i = 0
    inserted_figs = set()
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.strip() == "---":
            # Subtle divider rule via bottom border on empty paragraph
            p_div = doc.add_paragraph()
            p_div.paragraph_format.space_before = Pt(2)
            p_div.paragraph_format.space_after = Pt(4)
            i += 1
            continue
        # Markdown Table block
        if ln.lstrip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            add_md_table_to_doc(doc, tbl_lines)
            continue
        # Headings
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            _add_formatted_runs(p, ln[2:].strip(), base_size=16.0, base_color=RGBColor(0x0F, 0x29, 0x4A), base_bold=True)
            i += 1
            continue
        if ln.startswith("## "):
            title_txt = ln[3:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, title_txt, base_size=13.0, base_color=RGBColor(0x0F, 0x29, 0x4A), base_bold=True)
            # Embed Figures 1-3 right under Figure Legends section so the Word draft is 100% self-contained!
            if "图件说明" in title_txt:
                for fk in ("fig1", "fig2", "fig3"):
                    fp, cap = fig_files[fk]
                    if fp.is_file() and fk not in inserted_figs:
                        p_img = doc.add_paragraph()
                        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p_img.paragraph_format.space_before = Pt(4)
                        p_img.paragraph_format.space_after = Pt(2)
                        p_img.add_run().add_picture(str(fp), width=Inches(6.45))
                        p_cap = doc.add_paragraph()
                        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p_cap.paragraph_format.space_after = Pt(8)
                        _add_formatted_runs(p_cap, cap, base_size=9.0, base_color=RGBColor(0x47, 0x55, 0x69), base_bold=True)
                        inserted_figs.add(fk)
            i += 1
            continue
        if ln.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, ln[4:].strip(), base_size=11.5, base_color=RGBColor(0x1E, 0x5B, 0x94), base_bold=True)
            i += 1
            continue
        if ln.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, ln[5:].strip(), base_size=10.0, base_color=RGBColor(0x0F, 0x29, 0x4A), base_bold=True)
            i += 1
            continue
        # Bullet or numbered list
        m_bul = re.match(r"^(\s*)[-*]\s+(.*)$", ln)
        m_num = re.match(r"^(\s*)(\d+\.)\s+(.*)$", ln)
        if m_bul:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.55)
            p.paragraph_format.first_line_indent = Cm(-0.30)
            p.paragraph_format.space_after = Pt(3.5)
            _add_formatted_runs(p, "• " + m_bul.group(2).strip(), base_size=10.0)
            i += 1
            continue
        if m_num:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.55)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_after = Pt(3.5)
            _add_formatted_runs(p, m_num.group(2) + " " + m_num.group(3).strip(), base_size=9.6 if int(m_num.group(2)[:-1]) >= 10 else 10.0)
            i += 1
            continue

        # Standard paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ln.startswith("**Single-Scan Tri-Dimensional") else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(5)
        _add_formatted_runs(p, ln.strip(), base_size=10.5)
        i += 1

    docx_root = ROOT / "单次平扫胸部CT_一扫三维_修订版论文初稿_2026.docx"
    docx_docs = ROOT / "docs" / "单次平扫胸部CT_一扫三维_修订版论文初稿_2026.docx"
    doc.save(str(docx_root))
    shutil.copy2(docx_root, docx_docs)
    print(f"[2] Compiled publication Word manuscript (.docx) ->\n    - {docx_root}\n    - {docx_docs}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx-only", action="store_true", help="Reuse freshly exported JSON & Figure 3 to rebuild Word docx")
    args = ap.parse_args()
    jpath = OUT_DIR / "forensic_quadrant_etiology_and_cases.json"
    f3 = OUT_DIR / "fig_forensic3_representative_4quadrant_ct_atlas.png"
    if args.docx_only and jpath.is_file() and f3.is_file():
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        fig3_path = f3
    else:
        _, payload, fig3_path = export_patient_scores_and_ct_atlas()
    upgrade_md_and_build_docx(payload, fig3_path)


if __name__ == "__main__":
    main()
