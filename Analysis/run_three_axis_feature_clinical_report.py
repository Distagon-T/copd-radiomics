#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
「一扫三轴」模型入选气道特征与影像组学特征全景解析、单变量分类 AUC、特征相关性与临床意义报告管线
====================================================================================================
针对统一三方向研究（Axis A 右心-肺血管-呼衰轴、Axis B 左房重构-房颤轴、Axis C 慢性结构性气道连续谱与支扩失代偿轴），
延续课题组既有组学汇报标准（`report_final.py` / `feature_selection_ordinal_ae_report.md`），系统输出：
  1. 各轴代表模型入选的【气道特征（AirQuant 三维气道树 + 气管/支气管组学）】与【影像组学特征（16 靶区 3D 形态、
     肺血管修剪、一阶密度及 100% 归一化 LoG/Wavelet 高阶纹理）】清单、5 折 LASSO 入选频率、标准化回归权重 β 与集成贡献度；
  2. 全特征（156 维 Set_Bio + 2,212 维 Set_Full_100pctNorm）单变量分类 AUC 统计（原始 AUC、方向无关判别 AUC_disc、
     Bootstrap 95% CI、Mann-Whitney U P 值、BH-FDR q 值、阳性/阴性组中位数 [IQR] 及盲态外部队列 2026-02 / 2026-01 /
     时间外推集单变量复现稳定性），并单列【气道特征专项排行榜】与【影像组学特征专项排行榜】；
  3. 特征之间相关性分析：三轴核心气道+组学特征 Spearman (ρ) 与 Pearson (r) 相关矩阵、模块内共线性去冗余解析、
     轴间正交性（为何左房轴与右心呼衰轴解耦）及【气道特征 ↔ 肺实质/血管/心腔组学跨模态耦合网络】；
  4. 核心气道与影像组学特征临床意义与病理生理机制总结表 + 高清组图 + 自包含 HTML/MD 双格式完整报告。

输出目录：
  E:\\DICOM\\reports\\feature_selection_ordinal_ae\\unified_three_direction_study\\feature_clinical_report\\
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_icd_high_auc_phenotyping import (  # noqa: E402
    SEED,
    fit_calibrated_phenotyper,
    load_or_build_dataset,
    safe_auc,
)
from run_unified_three_direction_study import (  # noqa: E402
    load_100pct_normalized_full_matrix,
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

OUT_DIR = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\unified_three_direction_study\feature_clinical_report")
FIG_DIR = OUT_DIR / "figs"


# --------------------------------------------------------------------------- #
# 1. 全覆盖中文解剖-模态-临床病理生理语义解析词典 (覆盖全部 2,212 维特征)
# --------------------------------------------------------------------------- #
ROI_CN = {
    "heart": "全心脏",
    "heart_myocardium": "左室心肌",
    "heart_atrium_left": "左心房(LA)",
    "heart_atrium_right": "右心房(RA)",
    "heart_ventricle_left": "左心室(LV)",
    "heart_ventricle_right": "右心室(RV)",
    "pulmonary_artery": "主肺动脉(PA)",
    "aorta": "胸主动脉(Ao)",
    "trachea": "主气管(Trachea)",
    "lung_trachea_bronchia": "气管-支气管树",
    "lung_vessels": "肺内血管床",
    "lung_upper_lobe_right": "右上肺叶(RUL)",
    "lung_middle_lobe_right": "右中肺叶(RML)",
    "lung_lower_lobe_right": "右下肺叶(RLL)",
    "lung_upper_lobe_left": "左上肺叶(LUL)",
    "lung_lower_lobe_left": "左下肺叶(LLL)",
}

EXACT_BIO_DICT: dict[str, tuple[str, str, str, str]] = {
    # AirQuant 40 physical airway features
    "aq::Pi10": ("AirQuant气道树", "标准内周长10mm气道壁厚 (Pi10)", "内周长10mm处回归气道壁等效厚度(mm)", "反映中型导电气道慢性黏膜炎症、平滑肌肥厚与管壁重塑；气流受限与急性加重核心指标"),
    "aq::BronchoArtery_Ratio": ("AirQuant气道树", "支气管-伴行肺动脉管径比 (BAR)", "节段/亚节段气道外径与伴行肺动脉直径比值", "BAR>1.0 为支气管扩张“印戒征”定量金标准；在支扩中显著升高，而在肺心病伴PA扩张时相对下降"),
    "aq::Din_mean_all": ("AirQuant气道树", "全气道树平均内径 (Din_all)", "3D骨架正交截面气道平均管腔内径(mm)", "支扩因管壁弹力层破坏呈病理性管腔扩张(↑)，COPD小气道塌陷/黏液狭窄则相对偏小(↓)"),
    "aq::Din_mean_gen3": ("AirQuant气道树", "第3代(段级)支气管平均内径", "段支气管管腔平均内径(mm)", "近端段支气管扩张或外压性狭窄指标"),
    "aq::Din_mean_gen4": ("AirQuant气道树", "第4代(亚段)支气管平均内径", "亚段支气管管腔平均内径(mm)", "支扩好发于第4-6代中等气道，管腔不规则柱状/囊状扩张"),
    "aq::Din_mean_gen5": ("AirQuant气道树", "第5代远端支气管平均内径", "第5代支气管管腔平均内径(mm)", "远端传导气道扩张(J47↑)或早发闭塞塌陷(J44↓)敏感指标"),
    "aq::Dout_mean_all": ("AirQuant气道树", "全气道树平均外径 (Dout_all)", "包含管壁在内的支气管总外径(mm)", "综合反映支气管管腔扩张与管壁外向增厚负荷"),
    "aq::LA_mean_all": ("AirQuant气道树", "全气道树平均管腔截面积 (LA)", "正交截面气道内腔面积均值(mm²)", "决定气道传导阻力(Poiseuille定律 R∝1/LA²)；支扩异常增大，慢阻肺通气受限下降"),
    "aq::WA_mean_all": ("AirQuant气道树", "全气道树平均管壁截面积 (WA)", "正交截面支气管管壁绝对面积(mm²)", "气道慢性化脓性或嗜中性炎症导致的管壁组织增生总量"),
    "aq::Pi_mean_all": ("AirQuant气道树", "全气道树平均内周长 (Pi)", "气道管腔内缘周长均值(mm)", "管腔几何扩张度直接度量，与支扩严重度正相关"),
    "aq::WA_pct_all": ("AirQuant气道树", "全气道管壁面积百分比 (WA%)", "管壁面积占支气管总截面积百分比 WA/(WA+LA)", "经典气道重塑指标：慢阻肺管壁增厚伴管腔狭窄致 WA% 升高，囊柱状支扩因管腔剧烈扩张致 WA% 反而降低"),
    "aq::WA_pct_gen3": ("AirQuant气道树", "第3代段支气管管壁占比 (WA%_G3)", "段级支气管 WA/(WA+LA) (%)", "中央段级气道壁重塑与相对管腔狭窄程度"),
    "aq::WA_pct_gen4": ("AirQuant气道树", "第4代亚段支气管管壁占比 (WA%_G4)", "亚段级支气管 WA/(WA+LA) (%)", "亚段气道炎症增厚与阻塞负荷"),
    "aq::WA_pct_gen5": ("AirQuant气道树", "第5代支气管管壁占比 (WA%_G5)", "第5代远端可见支气管 WA% (%)", "接近小气道病变起始区，对通气功能障碍与高碳酸潴留高度敏感"),
    "aq::WA_pct_gen3to6": ("AirQuant气道树", "第3-6代导电气道管壁占比 (WA%_G3-6)", "第3至6代传导气道平均管壁面积占比(%)", "中远端传导气道结构性阻力核心指标"),
    "aq::mean_WA_pct_terminal": ("AirQuant气道树", "CT可见末梢气道管壁占比 (WA%_term)", "CT可分辨最远端分支管壁面积百分比(%)", "反映外周小气道重塑与黏液嵌塞前沿负荷"),
    "aq::TD_ratio_all": ("AirQuant气道树", "全气道壁厚-管径比 (T/D_all)", "气道壁厚度与外径之比", "消除体型差异的相对管壁增厚指标"),
    "aq::TD_ratio_gen3": ("AirQuant气道树", "第3代气道壁厚-管径比 (T/D_G3)", "段支气管壁厚/外径比", "近端气道重塑比值"),
    "aq::TD_ratio_gen4": ("AirQuant气道树", "第4代气道壁厚-管径比 (T/D_G4)", "亚段支气管壁厚/外径比", "亚段气道相对壁厚"),
    "aq::TD_ratio_gen5": ("AirQuant气道树", "第5代气道壁厚-管径比 (T/D_G5)", "第5代支气管壁厚/外径比", "远端传导气道相对壁厚"),
    "aq::TD_ratio_std_all": ("AirQuant气道树", "气道壁厚-管径比空间标准差", "不同分支 T/D 比值的空间离散度", "反映支气管病变分布的空间异质性（局灶支扩或斑片状重塑↑）"),
    "aq::TD_ratio_cv_all": ("AirQuant气道树", "气道壁厚-管径比变异系数 (T/D_CV)", "全肺气道 T/D 变异系数", "支扩“正常气道与扩张增厚气道并存”导致空间变异系数显著升高"),
    "aq::TD_fwhm_all": ("AirQuant气道树", "半高宽法气道壁厚-管径比 (FWHM T/D)", "基于灰度剖面半高全宽(FWHM)的壁厚/管径比", "亚体素级连续灰度边缘测量，减少二值化分割部分容积伪影"),
    "aq::TD_fwhm_std": ("AirQuant气道树", "FWHM壁厚比空间标准差", "FWHM T/D 跨分支标准差", "管壁增厚与扩张不均一性"),
    "aq::TD_fwhm_cv": ("AirQuant气道树", "FWHM壁厚比变异系数", "FWHM T/D 跨分支变异系数", "结构性气道重构空间异质性"),
    "aq::TD_fwhm_gen5plus": ("AirQuant气道树", "第5代以上远端FWHM壁厚比", "≥5代远端气道半高宽壁厚/管径比", "远端小气道壁重塑精密指标"),
    "aq::wall_hu_mean": ("AirQuant气道树", "全气道管壁平均CT密度 (Wall_HU)", "支气管壁体素平均衰减值(HU)", "管壁纤维化、软骨钙化及管周炎性浸润使管壁密度显著升高(J47>J44)"),
    "aq::wall_hu_std": ("AirQuant气道树", "气道管壁CT密度标准差", "支气管壁衰减值空间波动(HU)", "管壁钙化斑块、黏液附壁及局灶炎症异质性"),
    "aq::wall_hu_mean_gen3": ("AirQuant气道树", "第3代段支气管壁平均密度 (HU)", "段级支气管壁平均CT值(HU)", "中央气道软骨重塑/钙化与慢性炎症密度"),
    "aq::wall_hu_mean_gen4": ("AirQuant气道树", "第4代亚段支气管壁平均密度 (HU)", "亚段支气管壁平均CT值(HU)", "亚段气道壁纤维化与管周渗出密度"),
    "aq::blur_peak_hu_mean": ("AirQuant气道树", "气道壁径向剖面峰值密度 (Peak_HU)", "跨越气道壁径向射线峰值CT值(HU)", "直接反映支气管壁致密纤维化增厚程度（无部分容积稀释）"),
    "aq::blur_lung_hu_mean": ("AirQuant气道树", "气道周围毗邻肺实质密度 (Peribronch_HU)", "支气管外壁紧邻肺实质背景CT值(HU)", "核心跨结构指标！COPD因管周肺气肿破坏呈极低密度(↓-900HU)，支扩因管周炎性浸润/树芽征/实变呈高密度(↑)"),
    "aq::blur_contrast_mean": ("AirQuant气道树", "气道壁-毗邻肺实质密度反差", "管壁峰值HU与管周肺实质HU差值", "耦合反映管壁增厚与管周肺气肿/渗出背景对比度"),
    "aq::blur_trans_width_mean": ("AirQuant气道树", "气道外壁-肺实质过渡带宽度", "管壁外缘至肺实质灰度衰减过渡距离(mm)", "管周炎性渗出、间质增厚或黏液外溢使边界模糊过渡带展宽(↑)"),
    "aq::blur_edge_sharp_mean": ("AirQuant气道树", "气道壁边缘锐利度梯度", "径向灰度剖面最大一阶导数(HU/mm)", "管壁边缘清晰锐利度；管周渗出模糊时下降，壁致密伴周围气肿时升高"),
    "aq::mean_tortuosity": ("AirQuant气道树", "气道树三维分支平均迂曲度", "分支曲线实际长度与两端直线距离之比", "支扩瘢痕牵拉、肺不张体积缩小导致支气管走形扭曲变形(↑)；重度肺气肿过度充气牵拉使支气管变直(↓)"),
    "aq::std_tortuosity": ("AirQuant气道树", "气道树分支迂曲度标准差", "全肺各支气管迂曲度离散程度", "局灶性牵拉性支气管扩张与肺叶毁损变形标志"),
    "aq::mean_parent_angle": ("AirQuant气道树", "支气管父-子分叉角均值 (°)", "子支偏离父支主轴角度", "肺过度充气(肺容积扩张)或下叶肺纤维化牵拉改变支气管树三维张开角"),
    "aq::mean_sibling_angle": ("AirQuant气道树", "同级双子支分叉夹角均值 (°)", "同代左右子支气管分叉张角", "肺叶局部膨胀(肺气肿张角变大)或肺不张塌陷(张角聚拢变小)的生物力学几何投影"),
    "aq::pruning_ratio_gen5": ("AirQuant气道树", "第5代远端气道树修剪率 (Pruning_G5)", "第5代存活终端分支与近端基数比值", "小气道黏液栓完全闭塞导致CT可见远端分支“截断消失(Airway Pruning)”，与FEV1下降及II型呼衰相关"),
    "aq::pruning_ratio_gen6": ("AirQuant气道树", "第6代远端气道树修剪率 (Pruning_G6)", "第6代远端可见气道保留比例", "支扩因远端气道异常扩张在CT上反常“过度显影(↑)”，纯COPD因远端塌陷闭塞而显著修剪减少(↓)"),
    # Macro Airway Volumes
    "norm::Airway_Total_Volume_mm3": ("中央/分叶气道组学", "全气道树总管腔容积 (Airway_Vol)", "分割气道树三维总体积(mm³)", "全肺传导气道总扩张负荷，支扩及巨气管症显著升高"),
    "norm::Airway_Lobe_LLU_Volume_pct": ("中央/分叶气道组学", "左上叶气道容积占比 (%)", "左上叶气道体积占全气道树比例", "反映上叶主导型(如结核后牵拉性支扩)或下叶塌陷代偿分布"),
    "norm::Airway_Lobe_LLL_Volume_pct": ("中央/分叶气道组学", "左下叶气道容积占比 (%)", "左下叶气道体积占全气道树比例", "经典支气管扩张好发于重力依赖区(左下叶最常见)，下叶气道容积占比异常升高"),
    "norm::Airway_Lobe_RUL_Volume_pct": ("中央/分叶气道组学", "右上叶气道容积占比 (%)", "右上叶气道体积占全气道树比例", "上叶肺气肿牵拉或陈旧感染后上叶气道分布比例"),
    "norm::Airway_Lobe_RML_Volume_pct": ("中央/分叶气道组学", "右中叶气道容积占比 (%)", "右中叶气道体积占全气道树比例", "右中叶综合征/非结核分枝杆菌(NTM)与支扩典型好发部位定量指标"),
    "norm::Airway_Lobe_RLL_Volume_pct": ("中央/分叶气道组学", "右下叶气道容积占比 (%)", "右下叶气道体积占全气道树比例", "下叶重力依赖区黏液潴留与支气管扩张分布比例"),
    # Pulmonary Vascular & PA
    "norm::PA_Ao_Diameter_Ratio": ("肺血管与肺动脉", "主肺动脉/升主动脉直径比 (PA/Ao)", "分叉平面主肺动脉与同层升主动脉等效直径比", "PA/Ao>1.0 为CT诊断肺动脉高压与COPD严重急性加重(NEJM Wells经典指标)的核心标志"),
    "norm::PA_Ao_Volume_Ratio": ("肺血管与肺动脉", "全肺动脉/胸主动脉三维容积比", "3D分割主肺动脉与胸主动脉总体积比值", "比单层2D直径更稳健的三维右心后负荷/体循环血管容积耦合指标"),
    "norm::PA_Equivalent_Diameter_mm": ("肺血管与肺动脉", "主肺动脉等效截面直径 (PA_Diam)", "主肺动脉三维主干正交等效直径(mm)", "PA直径>29mm强烈提示肺动脉高压(I27)及右心室压力负荷增高"),
    "norm::Vessel_BV5_pct": ("肺血管与肺动脉", "肺微血管血容量占比 (BV5%)", "截面积<5mm²外周小血管占全肺血管总体积比例(%)", "低氧性肺血管收缩(HPV)与毛细血管床肺气肿破坏导致外周微血管“修剪(Pruning, BV5%↓)”，血液淤积于中央大肺动脉"),
    "norm::Vessel_BV10_pct": ("肺血管与肺动脉", "肺中小血管血容量占比 (BV10%)", "截面积<10mm²肺血管体积占比(%)", "反映亚段及外周阻力肺血管床保留度；降低提示肺血管阻力(PVR)升高"),
    "norm::Vessel_Fractal_Dim": ("肺血管与肺动脉", "肺血管树三维分形维数 (Fractal_Dim)", "3D盒计数法肺血管空间填充复杂度", "健康血管树分形维数高；微血管稀疏化与肺泡毛细血管床破坏使分形维数显著下降(↓)"),
    "norm::Vessel_Branching_Density_per_mm": ("肺血管与肺动脉", "肺血管树单位长度分支密度", "血管骨架每毫米分叉节点数(个/mm)", "度量肺血管床精细分支丰度，肺气肿血管修剪与肺动脉高压重塑时异常改变"),
    "norm::Vessel_Skeleton_Length_mm": ("肺血管与肺动脉", "全肺血管树三维骨架总长 (mm)", "肺内可见血管中心线累计物理长度", "全肺有效灌注血管床总延伸规模"),
    "norm::Vessel_Skeleton_Voxels": ("肺血管与肺动脉", "肺血管骨架体素总数", "1mm各向同性肺血管中心线体素数", "灌注血管网络总长度指标"),
    "norm::Vessel_Junction_Count": ("肺血管与肺动脉", "肺血管树分叉节点总数", "3D血管骨架三级以上分叉点数", "血管树分支复杂度，微血管丢失时显著减少"),
    "norm::Vessel_Endpoint_Count": ("肺血管与肺动脉", "肺血管树末梢终端总数", "CT可分辨外周小血管末梢数量", "小血管修剪程度直接计数指标"),
    "norm::Vessel_Branch_Count": ("肺血管与肺动脉", "肺血管树总分支段数", "全肺血管骨架独立血管段总数", "肺血管网络拓扑丰度"),
    "norm::Vessel_Tortuosity_Mean": ("肺血管与肺动脉", "肺内血管平均三维迂曲度", "肺血管段实际走形长度/直线距离均值", "慢性肺动脉高压血管重塑及肺纤维化牵拉导致肺血管蛇行迂曲(↑)"),
    "norm::Vessel_Tortuosity_Max": ("肺血管与肺动脉", "肺内血管最大迂曲度", "最扭曲肺血管段迂曲比值", "局灶性血管畸形、肺毁损牵拉或重度高压重构"),
    "norm::Vessel_Volume_mm3": ("肺血管与肺动脉", "肺内血管床总容积 (TBV)", "全肺实质内血管总体积(mm³)", "反映肺循环总血容量储备"),
    "norm::Vessel_CSA_mean_mm2": ("肺血管与肺动脉", "肺血管平均横截面积 (CSA)", "全肺血管正交平均截面积(mm²)", "外周小血管丢失伴近端肺动脉扩张时，留存血管平均截面积反常增大(↑)"),
    "norm::Aorta_Outer_Mean_Diameter_mm": ("肺血管与肺动脉", "胸主动脉平均外径 (mm)", "胸主动脉平均等效外径", "反映年龄相关动脉硬化扩张与体循环压力负荷"),
    "norm::Aorta_Wall_Fraction": ("肺血管与肺动脉", "主动脉管壁体积分数", "主动脉外周壁层体积占比", "大动脉粥样硬化重塑指标"),
    "norm::Aorta_Wall_Thickness_mm_approx": ("肺血管与肺动脉", "主动脉近似壁厚 (mm)", "主动脉等效环状壁厚", "系统性血管硬化共病标志"),
    # Cardiac Chambers, CAC & Pericardial Fat
    "norm::RV_LV_Volume_Ratio": ("心腔与心血管组学", "右心室/左心室三维容积比 (RV/LV)", "3D分割右心室与左心室体积之比", "RV/LV>1.0 标志右心室扩张失代偿及室间隔向左室移位(“D字征”)，肺心病与急性肺循环衰竭强指标"),
    "norm::RV_Volume_mm3": ("心腔与心血管组学", "右心室三维容积 (RV_Vol)", "右心室三维腔体总体积(mm³)", "慢性肺动脉高压致右室向心性肥厚转为离心性扩张失代偿"),
    "norm::LV_Volume_mm3": ("心腔与心血管组学", "左心室三维容积 (LV_Vol)", "左心室三维腔体总体积(mm³)", "左心衰(I50)时左室显著扩大；而重度COPD过度充气伴右心高压挤压时可呈“小左心综合征(LV受压减小)”"),
    "norm::CardioThoracic_Ratio": ("心腔与心血管组学", "三维CT心胸横径比 (CTR)", "心脏最大横径与胸廓内径之比", "CTR>0.50 反映全心扩大、心力衰竭或双心室失代偿负荷；单纯肺气肿悬垂心时偏小"),
    "norm::CAC_Volume_mm3": ("心腔与心血管组学", "冠脉钙化体积(归一化空间)", "1mm重采样冠脉钙化灶体积(mm³)", "冠状动脉粥样硬化斑块总负荷，COPD缺血性心脏病共病基础"),
    "norm::CAC_Agatston": ("心腔与心血管组学", "冠脉钙化Agatston积分(归一化)", "密度加权冠脉钙化积分", "心血管不良事件(MACE)经典独立预测因子"),
    "norm::CAC_Mass_mg": ("心腔与心血管组学", "冠脉钙化等效质量(归一化)", "冠脉钙化矿物质量估计(mg)", "冠脉硬化钙化负荷"),
    "orig_hu::CAC_Volume_mm3": ("心腔与心血管组学", "冠脉钙化物理体积 (CAC_Vol)", "原始物理HU(>130HU)冠脉钙化总体积(mm³)", "精准量化COPD合并冠脉硬化负荷"),
    "orig_hu::CAC_Agatston": ("心腔与心血管组学", "标准冠脉钙化Agatston积分", "原始CT层厚校准标准Agatston积分", "心源性猝死、缺血性心衰与房颤共病危险分层指标"),
    "orig_hu::CAC_Mass_mg": ("心腔与心血管组学", "冠脉钙化物理矿物质量 (mg)", "原始HU校准冠脉钙化质量", "对扫描层厚更稳健的冠脉钙化定量指标"),
    "norm::EpiFat_Volume_mm3": ("心腔与心血管组学", "心外膜脂肪总体积(归一化)", "心包脏层内心外膜脂肪组织(EAT)总体积(mm³)", "EAT通过旁分泌促炎细胞因子(IL-6/TNF-α)直接浸润心房肌，诱发心房纤维化与房颤(I48)"),
    "orig_hu::EpiFat_Volume_mm3": ("心腔与心血管组学", "心外膜脂肪物理体积 (EAT_Vol)", "原始HU[-190,-30]心外膜脂肪体积(mm³)", "代谢性心血管炎症与心房重构基质指标"),
    "norm::EpiFat_Mean_HU": ("心腔与心血管组学", "心外膜脂肪平均衰减(归一化)", "心外膜脂肪平均灰度值", "脂肪组织水肿炎症时密度向水偏移(升高)"),
    "orig_hu::EpiFat_Mean_HU": ("心腔与心血管组学", "心外膜脂肪平均CT密度 (EAT_HU)", "原始物理HU心外膜脂肪平均衰减", "密度升高(更接近-70HU而非-100HU)提示脂肪血管周围活跃炎症与水肿"),
    "norm::FAI_pericoronary_HU": ("心腔与心血管组学", "冠周脂肪衰减指数(归一化)", "冠状动脉周围脂肪衰减均值", "冠脉血管炎症旁分泌指标"),
    "orig_hu::FAI_pericoronary_HU": ("心腔与心血管组学", "冠周脂肪炎症衰减指数 (FAI)", "原始物理HU冠脉周围脂肪衰减指数(HU)", "Lancet经典无创血管炎症标志物：FAI升高反映冠脉及心肌微循环活跃炎症"),
    # Parenchymal Emphysema, Hyperinflation & Diaphragm
    "norm::Lung_Total_Volume_mm3": ("肺叶通气与肺气肿", "全肺三维总容积 (TLC_CT)", "双肺五叶三维分割总体积(mm³)", "COPD静态肺过度充气(Hyperinflation)直接定量指标；支扩伴肺纤维化/毁损肺时总容积显著缩小"),
    "norm::Lung_LAA950_pct": ("肺叶通气与肺气肿", "全肺低衰减肺气肿占比(归一化LAA950)", "归一化CT<-950HU低密度体素占全肺比例(%)", "定量肺泡壁破坏与全小叶/小叶中心型肺气肿严重程度，导致V/Q失调与肺毛细血管床丢失"),
    "orig_hu::Lung_LAA950_pct": ("肺叶通气与肺气肿", "全肺标准肺气肿指数 (LAA-950%)", "原始物理HU<-950HU肺气肿体素占比(%)", "国际公认CT肺气肿定量金标准；纯J44 COPD显著高于纯J47支扩，重度升高直接损害气体交换致呼吸衰竭"),
    "norm::Lung_Perc15_HU": ("肺叶通气与肺气肿", "全肺第15百分位密度(归一化Perc15)", "全肺体素CT值分布第15百分位点", "对吸气深度更稳健的肺实质密度耗损指标(越低提示肺气肿越重)"),
    "orig_hu::Lung_Perc15_HU": ("肺叶通气与肺气肿", "全肺标准Perc15肺密度 (HU)", "原始物理HU全肺第15百分位CT值(HU)", "ALPHA/COPDGene推荐肺气肿进展终点：Perc15越负，肺实质毁损越严重"),
    "norm::Diaphragm_Left_Fill_Ratio_bottom": ("肺叶通气与肺气肿", "左侧膈肌穹窿低平填充率", "左肺底截面肺组织填充比(膈肌变平指数)", "重度肺过度充气将膈肌向下压平(填充率↑)，导致膈肌收缩曲率半径增大(Laplace定律)、吸气肌机械效率崩溃而诱发II型高碳酸呼衰(J96.1)！"),
    "norm::Diaphragm_Right_Fill_Ratio_bottom": ("肺叶通气与肺气肿", "右侧膈肌穹窿低平填充率", "右肺底截面肺组织填充比(膈肌变平指数)", "反映右侧膈肌低平与通气泵机械负荷衰竭，与PaCO2潴留密切相关"),
}


def parse_feature_clinical_info(feat: str) -> dict[str, str]:
    """将任意特征名（含 156 维 Set_Bio 与 2,212 维 Set_Full_100pctNorm）解析为精确中文解剖+模态+临床生理释义。"""
    if feat in EXACT_BIO_DICT:
        grp, short_cn, meaning, physio = EXACT_BIO_DICT[feat]
        is_airway = grp in ("AirQuant气道树", "中央/分叶气道组学")
        return {
            "feature": feat,
            "is_airway": is_airway,
            "modality_group": grp,
            "cn_short": short_cn,
            "clinical_meaning": meaning,
            "pathophysiology": physio,
        }

    # Lobe LAA950 / Perc15 / Volume / Vol_pct in norm:: or orig_hu::
    lobe_map = {
        "RUL": "右上叶(RUL)",
        "RML": "右中叶(RML)",
        "RLL": "右下叶(RLL)",
        "LLU": "左上叶(LUL)",
        "LUL": "左上叶(LUL)",
        "LLL": "左下叶(LLL)",
    }
    m_lobe = re.match(r"^(norm|orig_hu)::Lobe_([A-Z]+)_(LAA950_pct|Perc15_HU|Volume_mm3|Vol_pct_of_lung)$", feat)
    if m_lobe:
        src, lb, metric = m_lobe.groups()
        lb_cn = lobe_map.get(lb, lb)
        tag = "标准HU" if src == "orig_hu" else "归一化"
        if metric == "LAA950_pct":
            return {
                "feature": feat,
                "is_airway": False,
                "modality_group": "肺叶通气与肺气肿",
                "cn_short": f"{lb_cn}肺气肿占比 ({tag} LAA-950%)",
                "clinical_meaning": f"{lb_cn}低于-950HU低衰减肺气肿体积百分比(%)",
                "pathophysiology": f"量化{lb_cn}肺泡毁损与气体陷闭；烟草相关COPD典型呈双上叶(RUL/LUL)优势型肺气肿，而支扩多为下叶炎性实变(LAA950极低)",
            }
        if metric == "Perc15_HU":
            return {
                "feature": feat,
                "is_airway": False,
                "modality_group": "肺叶通气与肺气肿",
                "cn_short": f"{lb_cn}第15百分位肺密度 (Perc15)",
                "clinical_meaning": f"{lb_cn}体素衰减第15百分位密度值",
                "pathophysiology": f"越低代表{lb_cn}肺气肿空腔化越重；越高提示肺不张、管周渗出或纤维化实变",
            }
        if metric == "Volume_mm3":
            return {
                "feature": feat,
                "is_airway": False,
                "modality_group": "肺叶通气与肺气肿",
                "cn_short": f"{lb_cn}三维绝对容积 (Vol)",
                "clinical_meaning": f"{lb_cn}三维解剖体积(mm³)",
                "pathophysiology": f"反映{lb_cn}局部过度充气膨胀(COPD↑)或慢性感染后瘢痕收缩/肺不张塌陷(支扩↓)",
            }
        return {
            "feature": feat,
            "is_airway": False,
            "modality_group": "肺叶通气与肺气肿",
            "cn_short": f"{lb_cn}占全肺容积比 (%)",
            "clinical_meaning": f"{lb_cn}体积占全肺总体积比例(%)",
            "pathophysiology": f"度量上下肺叶通气容积再分布：上叶肺气肿膨胀使上叶占比升高，下叶支扩毁损收缩使下叶占比下降",
        }

    # PyRadiomics columns: norm_rad::<roi>::<fn> or norm_full::<roi>::<fn>
    m_rad = re.match(r"^(norm_rad|norm_full|pyrad)::([a-z0-9_]+)::(.+)$", feat)
    if m_rad:
        prefix, roi, fn = m_rad.groups()
        roi_cn = ROI_CN.get(roi, roi)
        is_airway = roi in ("trachea", "lung_trachea_bronchia")

        # Filter type
        if fn.startswith("original_"):
            filt_cn = "原始归一化"
            rest = fn[len("original_"):]
        elif fn.startswith("log-sigma-"):
            ms = re.match(r"^log-sigma-(\d+-\d+)-mm-3D_(.+)$", fn)
            sig = ms.group(1).replace("-", ".") if ms else "1.0"
            rest = ms.group(2) if ms else fn
            filt_cn = f"LoG({sig}mm边缘增强)"
        elif fn.startswith("wavelet-"):
            mw = re.match(r"^wavelet-([HL]{3})_(.+)$", fn)
            wband = mw.group(1) if mw else "三维小波"
            rest = mw.group(2) if mw else fn
            filt_cn = f"小波({wband}频带)"
        else:
            filt_cn = "组学"
            rest = fn

        parts = rest.split("_", 1)
        fclass = parts[0] if len(parts) > 1 else "feature"
        fmetric = parts[1] if len(parts) > 1 else rest

        metric_cn_map = {
            "MeshVolume": ("三维网格容积", "靶器官三维表面网格包围真实物理容积(mm³)"),
            "VoxelVolume": ("三维体素容积", "靶器官体素累计物理容积(mm³)"),
            "SurfaceArea": ("三维表面积", "靶器官三维包络表面积(mm²)"),
            "SurfaceVolumeRatio": ("表面积-体积比 (SVR)", "表面积与体积之比，越小提示腔体越球形膨大"),
            "Sphericity": ("三维球形度", "靶器官接近理想球体的程度(0-1)；心腔压力/容量负荷重构或气管刀鞘样变形时发生特征性改变"),
            "Maximum3DDiameter": ("三维最大跨度长径", "靶器官三维空间任意两点最大欧氏距离(mm)"),
            "Maximum2DDiameterSlice": ("轴位最大横径", "横断面二维最大直径(mm)"),
            "Maximum2DDiameterColumn": ("冠状向最大跨径", "前后方向二维最大直径(mm)"),
            "Maximum2DDiameterRow": ("矢状向最大跨径", "左右方向二维最大直径(mm)"),
            "MajorAxisLength": ("三维主轴长径", "主成分椭球长轴长度(mm)"),
            "MinorAxisLength": ("三维次轴短径", "主成分椭球次短轴长度(mm)"),
            "LeastAxisLength": ("三维最小短轴", "主成分椭球最小厚度轴(mm)"),
            "Elongation": ("三维伸长率", "次轴与主轴之比(越接近1越浑圆扩张，越小越细长扁平)"),
            "Flatness": ("三维扁平度", "最小轴与主轴之比"),
            "Mean": ("灰度均值", "靶区内归一化体素衰减平均值"),
            "Median": ("灰度中位数", "靶区内归一化体素衰减中位数"),
            "InterquartileRange": ("灰度四分位距 (IQR)", "体素衰减第75与25百分位差值，反映组织密度异质性"),
            "RobustMeanAbsoluteDeviation": ("稳健平均绝对偏差 (rMAD)", "10%-90%分位区间灰度离散度"),
            "MeanAbsoluteDeviation": ("平均绝对偏差 (MAD)", "体素灰度偏离均值的平均幅度"),
            "Skewness": ("灰度偏度", "密度分布不对称性（正偏提示高密度炎性/钙化/实变尾，负偏提示低密度气肿空腔尾）"),
            "Kurtosis": ("灰度峰度", "密度分布尖峰或重尾极端值集中程度"),
            "90Percentile": ("第90百分位高密度值", "靶区内高衰减组分(渗出/血管/纤维化/钙化)上限水平"),
            "10Percentile": ("第10百分位低密度值", "靶区内低衰减组分(肺气肿空腔/空气陷闭)下限水平"),
            "Entropy": ("灰度信息熵", "局部体素密度分布随机性与微观异质性"),
            "Uniformity": ("灰度均匀度", "组织密度均一性(异质性病变时下降)"),
            "Variance": ("灰度方差", "密度空间波动幅度"),
            "Range": ("灰度极差", "最高与最低衰减跨度"),
            "RootMeanSquared": ("均方根衰减 (RMS)", "组织总体密度幅值"),
            "GrayLevelNonUniformity": ("灰度非均匀性 (GLNU)", "同质区域间灰度分布的不均衡负荷"),
            "GrayLevelNonUniformityNormalized": ("归一化灰度非均匀性", "消除体积影响后的灰度纹理不均一性"),
            "SizeZoneNonUniformity": ("区域大小非均匀性 (SZNU)", "连通同质纹理斑块尺度大小异质性(斑片渗出/马赛克灌注↑)"),
            "SizeZoneNonUniformityNormalized": ("归一化区域大小非均匀性", "精细纹理斑块尺寸异质性"),
            "SmallAreaEmphasis": ("微细斑块强调 (SAE)", "微小结节/树芽征/细碎网格纹理富集度"),
            "LargeAreaEmphasis": ("大尺度均质区强调 (LAE)", "大范围均质肺气肿空腔或大片实变区富集度"),
            "LargeAreaLowGrayLevelEmphasis": ("大片低密度区强调 (LALGLE)", "大面积低密度肺气肿毁损泡或空气陷闭区直接纹理特征！"),
            "LargeAreaHighGrayLevelEmphasis": ("大片高密度区强调 (LAHGLE)", "大片炎性实变、黏液嵌塞或致密重构斑块特征"),
            "SmallAreaHighGrayLevelEmphasis": ("微细高密度灶强调 (SAHGLE)", "细支气管树芽征、微小结节或管周点状炎性浸润特征"),
            "SmallAreaLowGrayLevelEmphasis": ("微细低密度灶强调 (SALGLE)", "小叶中心型微气肿泡点状分布特征"),
            "ZoneEntropy": ("区域纹理熵 (ZoneEntropy)", "多尺度同质斑块大小与灰度联合复杂度"),
            "ZonePercentage": ("纹理分片密集度 (Zone%)", "单位体素内破碎纹理区域密度(组织越碎裂异质越高)"),
            "GrayLevelVariance": ("纹理灰度方差", "空间共生/游程灰度波动方差"),
            "RunEntropy": ("游程纹理熵", "连续线性纹理结构无序度"),
            "LongRunLowGrayLevelEmphasis": ("长游程低密度强调", "连续低密度气肿带或扩张充气腔特征"),
            "ShortRunLowGrayLevelEmphasis": ("短游程低密度微气肿强调", "细小点状小叶中心微气肿空腔特征"),
            "ShortRunHighGrayLevelEmphasis": ("短游程高密度强调", "断续点状管周增厚/炎性树芽纹理"),
            "LongRunHighGrayLevelEmphasis": ("长游程高密度条索强调", "连续纤维条索或增厚支气管血管束纹理"),
            "DependenceEntropy": ("空间依赖熵", "邻域体素灰度空间耦合复杂度"),
            "DependenceNonUniformity": ("空间依赖非均匀性 (DNU)", "局部邻域依赖结构异质性负荷"),
            "DependenceNonUniformityNormalized": ("归一化空间依赖非均匀性", "局部微结构空间依赖异质性"),
            "ClusterProminence": ("共生簇突显度", "灰度共生分布峰态不对称与高反差病灶突显度"),
            "ClusterShade": ("共生簇偏斜度", "局部共生灰度偏态分布特征"),
            "JointEntropy": ("共生联合熵", "空间相邻体素对灰度随机性"),
            "Contrast": ("局部灰度对比度", "相邻体素陡峭密度跳变(管壁-气腔边界或网格纤维化↑)"),
            "Idmn": ("归一化逆差矩(局部同质度)", "局部邻域纹理平滑同质程度"),
            "Idn": ("归一化逆差(局部平滑度)", "邻域纹理一致性"),
            "Imc1": ("共生互信息相关性1 (IMC1)", "纹理方向性与空间结构规律度"),
            "Imc2": ("共生互信息相关性2 (IMC2)", "空间共生结构耦合强度"),
            "Correlation": ("共生空间相关性", "线性纹理走向连续性"),
            "Coarseness": ("邻域纹理粗糙度", "宏观大斑块相对于细微纹理的粗糙程度"),
            "Busyness": ("邻域纹理繁忙度", "高密度与低密度快速交替(如支扩印戒征/马赛克征)频率"),
            "Complexity": ("邻域结构复杂度", "多边界快速密度变化复杂程度"),
            "Strength": ("邻域纹理结构强度", "显著边缘与结节条索结构清晰度"),
        }
        m_short, m_desc = metric_cn_map.get(fmetric, (fmetric, f"{fclass}类组学定量指标 {fmetric}"))

        # Assign modality group
        if is_airway:
            grp = "中央/分叶气道组学"
        elif prefix == "norm_full" and (not fn.startswith("original_shape_")):
            grp = "归一化高阶滤波纹理组学"
        elif roi in ("pulmonary_artery", "aorta", "lung_vessels"):
            grp = "肺血管与肺动脉"
        elif roi.startswith("heart"):
            grp = "心腔与心血管组学"
        else:
            grp = "肺叶通气与肺气肿" if fclass in ("shape", "firstorder") else "归一化高阶滤波纹理组学"

        # Specific pathophysiology by ROI + class
        if roi == "heart_atrium_left":
            phys = "慢性心房压力/容量负荷增高、二尖瓣反流或低氧心肌重构导致左心房三维腔体球形扩张与肌壁纤维化，构成心房颤动(I48)折返电活动最核心的解剖基质"
        elif roi == "heart_atrium_right":
            phys = "三尖瓣反流与右室舒张末压升高传导至右心房，引起右房扩张重构；既是肺心病右心失代偿标志，也是COPD右房源性房颤/房扑的重要基质"
        elif roi == "heart_ventricle_right":
            phys = "肺血管阻力(PVR)持续升高迫使右心室由代偿性肥厚转向失代偿腔体扩张与球形化，直接标志肺源性心脏病(I27)与右心排血衰竭"
        elif roi in ("heart_ventricle_left", "heart_myocardium", "heart"):
            phys = "反映左心衰竭(I50)全心重构扩大、心肌密度异质性(水肿/纤维化)，或重度肺气肿+右室高压下的左右心室跨室间隔机械偶联"
        elif roi == "pulmonary_artery":
            phys = "低氧性肺血管收缩与外周毛细血管床毁损导致主肺动脉三维容积与管径显著扩张，是平扫CT识别肺动脉高压与心肺双重失代偿的基石"
        elif roi == "lung_vessels":
            phys = "定量肺实质内血管床总体积与血管内血液衰减分布，反映肺循环灌注储备与淤血/修剪状态"
        elif roi == "aorta":
            phys = "反映胸主动脉硬化扩张与体循环弹性储器重塑，是高龄COPD合并系统性心血管疾病的共同退行性标志"
        elif is_airway:
            phys = "重度COPD胸内压剧烈波动导致主气管冠状面塌陷呈“刀鞘状气管(Saber-sheath trachea，球形度显著改变)”，而支气管扩张则表现为气管支气管树管腔扩张及黏液潴留密度异常"
        else:
            if "log-sigma" in fn or "wavelet" in fn or fclass in ("glcm", "glrlm", "glszm", "gldm", "ngtdm"):
                phys = f"1×1×1mm+25HU归一化后，{filt_cn}精准增强1-3mm空间尺度的细支气管壁增厚、树芽征黏液栓、管周炎性浸润(J47支扩显著升高)与小叶中心肺气肿低密度空腔/马赛克灌注异质性(J44慢阻肺特征)"
            else:
                phys = f"反映{roi_cn}局部肺过度充气容积扩张(COPD)或慢性化脓性炎症后肺叶体积收缩与实变(支扩)"

        short_prefix = "" if filt_cn == "原始归一化" and fclass == "shape" else f" {filt_cn}"
        return {
            "feature": feat,
            "is_airway": is_airway,
            "modality_group": grp,
            "cn_short": f"{roi_cn}{short_prefix} {m_short}",
            "clinical_meaning": f"{roi_cn}在1mm归一化CT上的{filt_cn} {fclass} 特征：{m_desc}",
            "pathophysiology": phys,
        }

    return {
        "feature": feat,
        "is_airway": ("aq::" in feat or "airway" in feat.lower() or "trachea" in feat.lower()),
        "modality_group": "其他定量表型",
        "cn_short": feat,
        "clinical_meaning": f"定量CT指标 {feat}",
        "pathophysiology": "反映慢性气道与心肺结构重塑",
    }


# --------------------------------------------------------------------------- #
# 2. 统计辅助函数：BH-FDR、单变量 AUC、模型特征频率与标准化权重提取
# --------------------------------------------------------------------------- #
def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    if not np.any(ok):
        return q
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(ranked, 0.0, 1.0)
    q[ok] = out
    return q


def fast_univariate_table(
    X_mat: np.ndarray,
    feat_cols: list[str],
    y_disc: np.ndarray,
    X_ext02: np.ndarray | None = None,
    y_ext02: np.ndarray | None = None,
    X_ext01: np.ndarray | None = None,
    y_ext01: np.ndarray | None = None,
    pos_label_cn: str = "阳性组",
    neg_label_cn: str = "对照组",
) -> pd.DataFrame:
    """向量化+精确 Mann-Whitney U 计算全特征单变量 AUC、BH-FDR、中位数[IQR]与外部验证一致性。"""
    rows = []
    pos_m = y_disc == 1
    neg_m = y_disc == 0
    for j, col in enumerate(feat_cols):
        xj = X_mat[:, j]
        ok = np.isfinite(xj) & np.isin(y_disc, [0, 1])
        xp = xj[ok & pos_m]
        xn = xj[ok & neg_m]
        if len(xp) < 3 or len(xn) < 3 or np.nanstd(xj[ok]) < 1e-10:
            continue
        yv = y_disc[ok]
        xv = xj[ok]
        auc_raw = float(roc_auc_score(yv, xv))
        auc_disc = max(auc_raw, 1.0 - auc_raw)
        direction = f"↑ {pos_label_cn}更高" if auc_raw >= 0.5 else f"↓ {pos_label_cn}更低"
        try:
            pval = float(mannwhitneyu(xp, xn, alternative="two-sided").pvalue)
        except Exception:
            pval = np.nan

        # Cohen's d (robust Winsorized 1-99% for extreme outliers like CAC)
        lo, hi = np.percentile(xv, [1, 99])
        xvc = np.clip(xv, lo, hi)
        xpc, xnc = xvc[yv == 1], xvc[yv == 0]
        sp = np.sqrt(((len(xpc) - 1) * np.var(xpc, ddof=1) + (len(xnc) - 1) * np.var(xnc, ddof=1)) / max(1, len(xpc) + len(xnc) - 2))
        cohen_d = float((np.mean(xpc) - np.mean(xnc)) / sp) if sp > 1e-10 else 0.0

        # External 02 / Temporal holdout univariate AUC
        auc_ext02, auc_ext02_disc, dir_match_02 = np.nan, np.nan, np.nan
        if X_ext02 is not None and y_ext02 is not None:
            xe = X_ext02[:, j]
            oke = np.isfinite(xe) & np.isin(y_ext02, [0, 1])
            if np.sum(oke & (y_ext02 == 1)) >= 2 and np.sum(oke & (y_ext02 == 0)) >= 2 and np.nanstd(xe[oke]) > 1e-10:
                auc_ext02 = float(roc_auc_score(y_ext02[oke], xe[oke]))
                auc_ext02_disc = auc_ext02 if auc_raw >= 0.5 else (1.0 - auc_ext02)
                dir_match_02 = int((auc_ext02 >= 0.5) == (auc_raw >= 0.5))

        auc_ext01, auc_ext01_disc = np.nan, np.nan
        if X_ext01 is not None and y_ext01 is not None:
            xe1 = X_ext01[:, j]
            oke1 = np.isfinite(xe1) & np.isin(y_ext01, [0, 1])
            if np.sum(oke1 & (y_ext01 == 1)) >= 2 and np.sum(oke1 & (y_ext01 == 0)) >= 2 and np.nanstd(xe1[oke1]) > 1e-10:
                auc_ext01 = float(roc_auc_score(y_ext01[oke1], xe1[oke1]))
                auc_ext01_disc = auc_ext01 if auc_raw >= 0.5 else (1.0 - auc_ext01)

        info = parse_feature_clinical_info(col)
        p50_p, p25_p, p75_p = np.percentile(xp, [50, 25, 75])
        p50_n, p25_n, p75_n = np.percentile(xn, [50, 25, 75])

        rows.append({
            "feature": col,
            "cn_short": info["cn_short"],
            "modality_group": info["modality_group"],
            "is_airway": info["is_airway"],
            "auc_raw_05": auc_raw,
            "auc_disc_05": auc_disc,
            "direction": direction,
            "cohen_d": cohen_d,
            "mwu_p_05": pval,
            "pos_median_iqr": f"{p50_p:.3g} [{p25_p:.3g}, {p75_p:.3g}]",
            "neg_median_iqr": f"{p50_n:.3g} [{p25_n:.3g}, {p75_n:.3g}]",
            "auc_raw_ext02": auc_ext02,
            "auc_aligned_ext02": auc_ext02_disc,
            "dir_consistent_ext02": dir_match_02,
            "auc_raw_ext01": auc_ext01,
            "auc_aligned_ext01": auc_ext01_disc,
            "clinical_meaning": info["clinical_meaning"],
            "pathophysiology": info["pathophysiology"],
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["bh_fdr_05"] = bh_fdr(df["mwu_p_05"].to_numpy(float))
        df = df.sort_values("auc_disc_05", ascending=False).reset_index(drop=True)
    return df


def extract_model_feature_weights(
    X_disc: np.ndarray,
    y_disc: np.ndarray,
    feat_cols: list[str],
    do_screen: bool,
    selected_model_key: str,
) -> pd.DataFrame:
    """
    提取模型在 2026-05 上的：
      • 5 折外层交叉验证 LASSO 非零入选频次 (0..5) 与 ElasticNet 入选频次
      • 全训练集拟合后的标准化 L1_LASSO 系数 β_LASSO、ElasticNet 系数 β_EN、LinearSVC 权重、GBDT 增益重要度
      • 综合标准化模型贡献度 (Composite Importance Score)
    """
    n_feat = len(feat_cols)
    lasso_fold_cnt = np.zeros(n_feat, dtype=int)
    en_fold_cnt = np.zeros(n_feat, dtype=int)
    lasso_coef_folds = np.zeros((5, n_feat), dtype=float)
    en_coef_folds = np.zeros((5, n_feat), dtype=float)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fi, (tr, _va) in enumerate(skf.split(X_disc, y_disc)):
        b = fit_calibrated_phenotyper(X_disc[tr], y_disc[tr], screen_top80=do_screen, seed=SEED)
        sel = b["sel"]
        c_l1 = np.ravel(b["m_l1"].coef_)
        c_en = np.ravel(b["m_en"].coef_)
        lasso_coef_folds[fi, sel] = c_l1
        en_coef_folds[fi, sel] = c_en
        lasso_fold_cnt[sel[np.abs(c_l1) > 1e-6]] += 1
        en_fold_cnt[sel[np.abs(c_en) > 1e-6]] += 1

    fb = fit_calibrated_phenotyper(X_disc, y_disc, screen_top80=do_screen, seed=SEED)
    sel_full = fb["sel"]
    full_l1 = np.zeros(n_feat, dtype=float)
    full_en = np.zeros(n_feat, dtype=float)
    full_sv = np.zeros(n_feat, dtype=float)
    full_gb = np.zeros(n_feat, dtype=float)

    full_l1[sel_full] = np.ravel(fb["m_l1"].coef_)
    full_en[sel_full] = np.ravel(fb["m_en"].coef_)
    if hasattr(fb["m_sv"], "coef_"):
        full_sv[sel_full] = np.ravel(fb["m_sv"].coef_)
    if hasattr(fb["m_gb"], "feature_importances_"):
        full_gb[sel_full] = np.ravel(fb["m_gb"].feature_importances_)

    # Normalized composite importance aligned with selected_model_key
    def _norm_abs(v):
        av = np.abs(v)
        s = np.max(av)
        return av / s if s > 1e-12 else av

    w_en, w_sv, w_gb = fb["w"]
    if selected_model_key == "L1_LASSO":
        comp_imp = 0.70 * _norm_abs(full_l1) + 0.30 * (lasso_fold_cnt / 5.0)
        primary_beta = full_l1
    else:
        if np.max(np.abs(full_sv)) > 1e-12:
            comp_imp = w_en * _norm_abs(full_en) + w_sv * _norm_abs(full_sv) + w_gb * _norm_abs(full_gb)
        else:
            comp_imp = (w_en + 0.5 * w_sv) * _norm_abs(full_en) + (w_gb + 0.5 * w_sv) * _norm_abs(full_gb)
        # Signed direction from ElasticNet (or LASSO fallback)
        primary_beta = np.where(np.abs(full_en) > 1e-8, full_en, full_l1)

    in_screen = np.zeros(n_feat, dtype=bool)
    in_screen[sel_full] = True

    rows = []
    for j, col in enumerate(feat_cols):
        if (not in_screen[j]) and lasso_fold_cnt[j] == 0 and en_fold_cnt[j] == 0:
            continue
        info = parse_feature_clinical_info(col)
        rows.append({
            "feature": col,
            "cn_short": info["cn_short"],
            "modality_group": info["modality_group"],
            "is_airway": info["is_airway"],
            "in_full_screen": int(in_screen[j]),
            "lasso_cv_freq_5fold": int(lasso_fold_cnt[j]),
            "en_cv_freq_5fold": int(en_fold_cnt[j]),
            "beta_L1_LASSO": float(full_l1[j]),
            "beta_ElasticNet": float(full_en[j]),
            "weight_LinearSVC": float(full_sv[j]),
            "gain_XGBoost": float(full_gb[j]),
            "mean_fold_beta_EN": float(np.mean(en_coef_folds[:, j])),
            "signed_model_weight": float(primary_beta[j]),
            "composite_importance": float(comp_imp[j]),
            "clinical_meaning": info["clinical_meaning"],
            "pathophysiology": info["pathophysiology"],
        })

    df = pd.DataFrame(rows).sort_values(
        ["composite_importance", "lasso_cv_freq_5fold", "en_cv_freq_5fold"], ascending=False
    ).reset_index(drop=True)
    return df


def bootstrap_ci_single(y: np.ndarray, x: np.ndarray, n_boot: int = 600) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isin(y, [0, 1])
    yv, xv = y[ok].astype(int), x[ok].astype(float)
    pos = np.flatnonzero(yv == 1)
    neg = np.flatnonzero(yv == 0)
    if len(pos) < 3 or len(neg) < 3:
        return np.nan, np.nan
    raw = roc_auc_score(yv, xv)
    flip = raw < 0.5
    rng = np.random.default_rng(SEED)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ix = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        a = roc_auc_score(yv[ix], xv[ix])
        vals[b] = (1.0 - a) if flip else a
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


# --------------------------------------------------------------------------- #
# 3. 出版级多面板可视化组图 (3 张大图覆盖：模型入选特征权重/组成、单变量AUC、相关性矩阵)
# --------------------------------------------------------------------------- #
MODALITY_COLORS = {
    "AirQuant气道树": "#0d9488",        # Teal
    "中央/分叶气道组学": "#14b8a6",      # Light Teal
    "肺血管与肺动脉": "#dc2626",         # Crimson
    "心腔与心血管组学": "#7c3aed",       # Violet
    "肺叶通气与肺气肿": "#2563eb",       # Royal Blue
    "归一化高阶滤波纹理组学": "#ea580c",  # Burnt Orange
    "其他定量表型": "#64748b",
}


def _clean_short_label(s: str, max_len: int = 30) -> str:
    s = s.replace("LoG(1.0mm边缘增强)", "LoG(1mm)").replace("LoG(2.0mm边缘增强)", "LoG(2mm)").replace("LoG(3.0mm边缘增强)", "LoG(3mm)")
    s = s.replace("原始归一化 ", "").replace("(归一化 ", "(").replace("(标准HU ", "(")
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def plot_fig1_model_weights_and_composition(
    w_axis_a: pd.DataFrame,
    w_axis_b: pd.DataFrame,
    w_axis_c_full: pd.DataFrame,
    comp_df: pd.DataFrame,
    out_path: Path,
):
    fig = plt.figure(figsize=(21.0, 13.4), dpi=240)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.62, width_ratios=[1.12, 1.08])

    panels = [
        (gs[0, 0], w_axis_a, "A. 轴A模型入选核心特征与权重 (右心-肺血管-呼衰 S1_20/S1_19, Set_Bio)", "标准化回归系数 / 方向化贡献"),
        (gs[0, 1], w_axis_b, "B. 轴B模型入选核心特征与权重 (左房重构-心房颤动 S1_08, Set_Bio)", "标准化回归系数 / 方向化贡献"),
        (gs[1, 0], w_axis_c_full, "C. 轴C模型入选核心气道+归一化纹理特征 (纯J44 vs 纯J47 S2_01, 100%Norm)", "标准化回归系数 (+指向J44 / -指向J47支扩)"),
    ]

    for spec, df_w, title, xlab in panels:
        ax = fig.add_subplot(spec)
        sub = df_w[df_w["composite_importance"] > 0.02].head(14).copy()
        if sub.empty:
            sub = df_w.head(14).copy()
        sub = sub.iloc[::-1]
        signs = np.where(sub["signed_model_weight"].to_numpy(float) >= 0, 1.0, -1.0)
        vals = signs * sub["composite_importance"].to_numpy(float)
        cols = [MODALITY_COLORS.get(g, "#64748b") for g in sub["modality_group"]]
        labels = [
            f"{'★气道 ' if ia else ''}{_clean_short_label(parse_feature_clinical_info(ft)['cn_short'], 27)} ({fr}/5折)"
            for ft, ia, fr in zip(sub["feature"], sub["is_airway"], np.maximum(sub["lasso_cv_freq_5fold"], sub["en_cv_freq_5fold"]))
        ]
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, vals, color=cols, alpha=0.88, edgecolor="#1e293b", linewidth=0.5, height=0.72)
        ax.axvline(0, color="#0f172a", lw=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.0)
        ax.set_xlabel(xlab, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left", pad=8)
        lim = max(0.35, float(np.max(np.abs(vals))) * 1.25)
        ax.set_xlim(-lim, lim)
        for yi, v in zip(y_pos, vals):
            off = 0.022 * lim if v >= 0 else -0.022 * lim
            ha = "left" if v >= 0 else "right"
            ax.text(v + off, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8.3, fontweight="bold", color="#1e293b")
        ax.grid(axis="x", linestyle="--", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel D: Modality contribution stacked horizontal bar across all flagship tasks
    axd = fig.add_subplot(gs[1, 1])
    mod_order = ["AirQuant气道树", "中央/分叶气道组学", "肺血管与肺动脉", "心腔与心血管组学", "肺叶通气与肺气肿", "归一化高阶滤波纹理组学"]
    short_task_map = {
        "AxisA_S1_20_Bio": "轴A-1: 多器官失代偿 (Set_Bio)",
        "AxisA_S1_19_Bio": "轴A-3: 呼衰+肺心病 (Set_Bio)",
        "AxisA_S1_14_Full": "轴A-4: 慢性II型呼衰 (100%Norm)",
        "AxisB_S1_08_Bio": "轴B-2: 慢阻肺合并房颤 (Set_Bio)",
        "AxisB_S1_09_Bio": "轴B-1: 房颤合并心衰 (Set_Bio)",
        "AxisC_S2_01_Bio": "轴C-1: 纯J44 vs 纯J47 (Set_Bio)",
        "AxisC_S2_01_Full": "轴C-1: 纯J44 vs 纯J47 (100%Norm)",
        "AxisC_S2_04_Full": "轴C-3: 支扩合并呼衰 (100%Norm)",
        "AxisC_S2_06_Bio": "轴C-2: 支扩+肺心&呼衰 (Set_Bio)",
    }
    y_idx = np.arange(len(comp_df))
    left = np.zeros(len(comp_df), dtype=float)
    for m in mod_order:
        v = comp_df[m].to_numpy(float) * 100.0
        axd.barh(y_idx, v, left=left, label=m, color=MODALITY_COLORS[m], height=0.62, edgecolor="white", linewidth=0.8)
        for i, val in enumerate(v):
            if val >= 8.5:
                axd.text(left[i] + val / 2.0, y_idx[i], f"{val:.0f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        left += v
    axd.set_yticks(y_idx)
    axd.set_yticklabels([short_task_map.get(t, l) for t, l in zip(comp_df["model_tag"], comp_df["model_label"])], fontsize=9.2, fontweight="bold")
    axd.set_xlim(0, 100)
    axd.set_xlabel("模型入选有效权重模态构成占比 (%)", fontsize=9.5, fontweight="bold")
    axd.set_title("D. 三轴代表模型特征模态权重构成对比 (气道/血管/心腔/肺气肿/归一化纹理)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    axd.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=8.8, frameon=True)
    axd.grid(axis="x", linestyle="--", alpha=0.25)
    axd.spines["top"].set_visible(False)
    axd.spines["right"].set_visible(False)

    fig.suptitle("「一扫三轴」模型入选气道特征与影像组学特征标准化权重、5折稳定性及模态构成解析", fontsize=14.2, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_univariate_airway_and_radiomics_auc(
    airway_matrix_df: pd.DataFrame,
    top_rad_a: pd.DataFrame,
    top_rad_b: pd.DataFrame,
    top_rad_c: pd.DataFrame,
    out_path: Path,
):
    fig = plt.figure(figsize=(21.0, 13.4), dpi=240)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.56, width_ratios=[1.12, 1.12])

    # Panel A: Dedicated Top 15 Airway Features across Axis A / Axis B / Axis C (Univariate AUC_disc)
    axa = fig.add_subplot(gs[0, 0])
    sub_aq = airway_matrix_df.head(15).iloc[::-1].copy()
    y = np.arange(len(sub_aq))
    h = 0.25
    axa.barh(y + h, sub_aq["AxisC_J44vsJ47_AUC"], height=h, color="#0d9488", label="轴C: 纯J44 vs 纯J47 (气道谱系)")
    axa.barh(y, sub_aq["AxisA_MultiHit_AUC"], height=h, color="#dc2626", label="轴A: 多器官失代偿/呼衰 (S1_20)")
    axa.barh(y - h, sub_aq["AxisC_J47_J96_AUC"], height=h, color="#f59e0b", label="轴C: 支扩合并呼吸衰竭 (S2_04)")
    axa.axvline(0.5, color="#0f172a", ls="--", lw=0.9)
    axa.set_yticks(y)
    axa.set_yticklabels([_clean_short_label(parse_feature_clinical_info(f)["cn_short"], 28) for f in sub_aq["feature"]], fontsize=8.9)
    axa.set_xlim(0.45, 0.88)
    axa.set_xlabel("单变量判别 AUC_disc = max(AUC, 1-AUC)", fontsize=9.5, fontweight="bold")
    axa.set_title("A. 气道特征专项单变量分类 AUC 排行榜 (AirQuant三维气道树 + 气管/分叶气道)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    axa.legend(loc="lower right", fontsize=8.6, frameon=True)
    axa.grid(axis="x", linestyle="--", alpha=0.28)
    ax_s = axa.spines
    ax_s["top"].set_visible(False)
    ax_s["right"].set_visible(False)

    # Panels B, C, D: Discovery vs External Holdout Univariate AUC for Top Radiomics + Airway features in Axes A, B, C
    panel_specs = [
        (gs[0, 1], top_rad_a, "B. 轴A 心肺多器官失代偿 (S1_19 J96&I27) 单变量 AUC Top 12 (05训练 vs 02外部)", "2026-05 发现集", "2026-02 盲态外部"),
        (gs[1, 0], top_rad_b, "C. 轴B 慢阻肺合并房颤 (S1_08 I48) 单变量 AUC Top 12 (05训练 vs 02外部)", "2026-05 发现集", "2026-02 盲态外部"),
        (gs[1, 1], top_rad_c, "D. 轴C 纯J44 vs 纯J47 (S2_01 100%归一化全集) 代表特征单变量 AUC Top 12", "2026-05 全集", "时间后半程验证"),
    ]
    for spec, df_u, title, lab1, lab2 in panel_specs:
        ax = fig.add_subplot(spec)
        sub = df_u.head(12).iloc[::-1].copy()
        yi = np.arange(len(sub))
        ax.barh(yi + 0.17, sub["auc_disc_05"], height=0.32, color="#1d4ed8", alpha=0.90, label=lab1)
        ax.barh(yi - 0.17, sub["auc_aligned_ext02"].fillna(0.5), height=0.32, color="#f97316", alpha=0.88, label=lab2)
        ax.axvline(0.5, color="#0f172a", ls="--", lw=0.9)
        ax.set_yticks(yi)
        ylabs = [
            f"{'↑' if '更高' in d else '↓'} {_clean_short_label(parse_feature_clinical_info(ft)['cn_short'], 29)}"
            for ft, d in zip(sub["feature"], sub["direction"])
        ]
        ax.set_yticklabels(ylabs, fontsize=8.8)
        xmax = min(1.03, max(0.87, float(np.nanmax(sub[["auc_disc_05", "auc_aligned_ext02"]].to_numpy())) + 0.075))
        ax.set_xlim(0.45, xmax)
        for idx_r, (v1, v2) in enumerate(zip(sub["auc_disc_05"], sub["auc_aligned_ext02"])):
            ax.text(v1 + 0.005, idx_r + 0.17, f"{v1:.3f}", va="center", fontsize=8.0, color="#1e3a8a", fontweight="bold")
            if np.isfinite(v2):
                ax.text(v2 + 0.005, idx_r - 0.17, f"{v2:.3f}", va="center", fontsize=8.0, color="#9a3412")
        ax.set_xlabel("单变量判别 AUC (外部集严格锁定发现集同一方向)", fontsize=9.3, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left", pad=8)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        ax.grid(axis="x", linestyle="--", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("气道特征与100%归一化影像组学特征单变量分类 AUC 排行榜及盲态跨队列复现稳定性", fontsize=14.2, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_feature_correlation_and_cross_modality(
    corr_spearman: pd.DataFrame,
    meta_feat_info: list[dict],
    block_summary_df: pd.DataFrame,
    top_airway_rad_pairs: pd.DataFrame,
    out_path: Path,
):
    fig = plt.figure(figsize=(21.5, 13.0), dpi=240)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.50)

    # Panel A: Hierarchical clustered Spearman correlation matrix of Top 26 Tri-Axis Airway + Radiomics features
    axa = fig.add_subplot(gs[0, 0])
    mat = corr_spearman.to_numpy(float)
    im = axa.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    n = len(corr_spearman)
    short_labels = [f"[{d['axis_tag']}] {_clean_short_label(d['cn_short'], 21)}" for d in meta_feat_info]
    axa.set_xticks(np.arange(n))
    axa.set_yticks(np.arange(n))
    axa.set_xticklabels(short_labels, rotation=90, fontsize=8.1)
    axa.set_yticklabels(short_labels, fontsize=8.1)

    for tick_x, tick_y, d in zip(axa.get_xticklabels(), axa.get_yticklabels(), meta_feat_info):
        c = MODALITY_COLORS.get(d["modality_group"], "#1e293b")
        tick_x.set_color(c)
        tick_y.set_color(c)

    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if i != j and abs(v) >= 0.42:
                txt_c = "white" if abs(v) >= 0.65 else "#0f172a"
                axa.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.4, color=txt_c, fontweight="bold")

    cbar = fig.colorbar(im, ax=axa, orientation="horizontal", fraction=0.042, pad=0.22)
    cbar.set_label("Spearman 秩相关系数 (ρ)", fontsize=9.5, fontweight="bold")
    axa.set_title("A. 三轴核心气道特征(AirQuant+气管)与影像组学特征 Spearman 相关性聚类热图 (N=1,589)", fontsize=11.0, fontweight="bold", loc="left", pad=10)

    # Right column split into two sub-panels
    gs_r = gs[0, 1].subgridspec(2, 1, hspace=0.38, height_ratios=[0.95, 1.18])

    axb1 = fig.add_subplot(gs_r[0, 0])
    bmat = block_summary_df.to_numpy(float)
    imb = axb1.imshow(bmat, cmap="YlOrRd", vmin=0.0, vmax=0.60, aspect="auto")
    bnames = list(block_summary_df.index)
    axb1.set_xticks(np.arange(len(bnames)))
    axb1.set_yticks(np.arange(len(bnames)))
    axb1.set_xticklabels(bnames, rotation=22, ha="right", fontsize=8.6, fontweight="bold")
    axb1.set_yticklabels(bnames, fontsize=8.6, fontweight="bold")
    for i in range(len(bnames)):
        for j in range(len(bnames)):
            val = bmat[i, j]
            axb1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold",
                      color="white" if val >= 0.36 else "#1e293b")
    cbar2 = fig.colorbar(imb, ax=axb1, fraction=0.045, pad=0.03)
    cbar2.set_label("模块间平均 |Spearman ρ|", fontsize=8.8)
    axb1.set_title("B. 六大解剖-组学特征模块内部共线性与跨模块正交性矩阵 (平均 |ρ|)", fontsize=10.8, fontweight="bold", loc="left", pad=8)

    axb2 = fig.add_subplot(gs_r[1, 0])
    sub_p = top_airway_rad_pairs.head(12).iloc[::-1].copy()
    yp = np.arange(len(sub_p))
    rhos = sub_p["spearman_rho"].to_numpy(float)
    pcols = ["#dc2626" if r > 0 else "#2563eb" for r in rhos]
    axb2.barh(yp, rhos, color=pcols, alpha=0.88, height=0.68, edgecolor="#1e293b", linewidth=0.5)
    axb2.axvline(0, color="#0f172a", lw=1.0)
    axb2.set_yticks(yp)
    pair_labels = [
        f"{_clean_short_label(parse_feature_clinical_info(af)['cn_short'], 15)} × {_clean_short_label(parse_feature_clinical_info(rf)['cn_short'], 17)}"
        for af, rf in zip(sub_p["airway_feature"], sub_p["radiomics_feature"])
    ]
    axb2.set_yticklabels(pair_labels, fontsize=8.4)
    axb2.set_xlim(-0.82, 0.82)
    for yi, rv in zip(yp, rhos):
        off = 0.02 if rv >= 0 else -0.02
        axb2.text(rv + off, yi, f"ρ={rv:+.2f}", va="center", ha="left" if rv >= 0 else "right", fontsize=8.2, fontweight="bold")
    axb2.set_xlabel("跨模态 Spearman 相关系数 ρ (红: 正向协同 / 蓝: 负向拮抗)", fontsize=9.2, fontweight="bold")
    axb2.set_title("C. 气道特征 × 肺实质/肺血管/心腔组学特征最强跨模态病理生理耦合对 Top 12", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    axb2.grid(axis="x", linestyle="--", alpha=0.28)
    axb2.spines["top"].set_visible(False)
    axb2.spines["right"].set_visible(False)

    fig.suptitle("三轴特征相关性结构：模块内共线性去冗余、心肺双轴正交解耦与气道-实质-血管跨模态耦合", fontsize=14.2, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. 主执行管线
# --------------------------------------------------------------------------- #
def _data_uri(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="Reload saved CSVs and re-render figures/HTML/MD fast")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading 1,589 closed-loop 100%-normalized CT dataset (Set_Bio 156 + Set_Full_100pctNorm 2,212)...", flush=True)
    raw = load_or_build_dataset(rebuild=False)
    meta_all = raw["meta"]
    X_df_all = raw["X_df"]
    set_bio_cols = raw["set_bio_cols"]

    keep_mask = meta_all["cohort"].isin(["2026-05", "2026-02", "2026-01"]).to_numpy()
    meta = meta_all.loc[keep_mask].reset_index(drop=True)
    X_sub = X_df_all.loc[keep_mask].reset_index(drop=True)
    tasks_by_id = {}
    for t in raw["tasks"]:
        tc = dict(t)
        tc["y"] = t["y"][keep_mask]
        tasks_by_id[tc["task_id"]] = tc

    X_full_df, full_norm_cols = load_100pct_normalized_full_matrix(meta, X_sub, set_bio_cols)
    X_bio = X_full_df[set_bio_cols].to_numpy(float)
    X_full = X_full_df[full_norm_cols].to_numpy(float)
    coh = meta["cohort"].to_numpy(str)

    all_parsed = [parse_feature_clinical_info(c) for c in full_norm_cols]
    n_fallback = sum(1 for d in all_parsed if d["modality_group"] == "其他定量表型")
    n_airway_bio = sum(1 for c in set_bio_cols if parse_feature_clinical_info(c)["is_airway"])
    n_airway_full = sum(1 for d in all_parsed if d["is_airway"])
    print(f"      Set_Bio={len(set_bio_cols)} (Airway={n_airway_bio}, Radiomics/Organ={len(set_bio_cols)-n_airway_bio}) | "
          f"Set_Full_100pctNorm={len(full_norm_cols)} (Airway={n_airway_full}, Radiomics={len(full_norm_cols)-n_airway_full}) | "
          f"Uncategorized={n_fallback}", flush=True)

    mod_order = ["AirQuant气道树", "中央/分叶气道组学", "肺血管与肺动脉", "心腔与心血管组学", "肺叶通气与肺气肿", "归一化高阶滤波纹理组学"]

    if args.plot_only and (OUT_DIR / "model_selected_features_weights_all_axes.csv").exists():
        print("[2-3/5] --plot-only: Reloading precomputed weights & univariate AUC CSVs...", flush=True)
        all_weights_df = pd.read_csv(OUT_DIR / "model_selected_features_weights_all_axes.csv")
        weights_dict = {k: g.reset_index(drop=True) for k, g in all_weights_df.groupby("model_tag", sort=False)}
        comp_df = pd.read_csv(OUT_DIR / "model_modality_weight_composition.csv")
        airway_matrix_df = pd.read_csv(OUT_DIR / "airway_features_univariate_auc_across_3axes.csv")
        uni_tables = {}
        for utag in [
            "AxisA_MultiHit_S1_20", "AxisA_DualHit_S1_19", "AxisA_RespFail_S1_14",
            "AxisB_AF_S1_08", "AxisB_AF_HF_S1_09",
            "AxisC_Spectrum_S2_01", "AxisC_Bronch_J96_S2_04", "AxisC_Bronch_Dual_S2_06",
        ]:
            uni_tables[utag] = pd.read_csv(OUT_DIR / f"univariate_auc_full2212_{utag}.csv")
    else:
        audit_models = [
            ("AxisA_S1_20_Bio", "轴A-1: 多器官失代偿 S1_20 (Set_Bio)", "S1_20_COPD_MultiHit_2plus_CP_vs_Clean", "Set_Bio", "SoftRank_Ensemble", "多器官失代偿", "代偿期"),
            ("AxisA_S1_19_Bio", "轴A-3: 呼衰+肺心病 S1_19 (四象限A轴, LASSO)", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", "Set_Bio", "L1_LASSO", "呼衰+肺心病", "代偿期"),
            ("AxisA_S1_14_Full", "轴A-4: 慢性II型呼衰 S1_14 (100%Norm)", "S1_14_COPD_J96_1_ChronicRespFail_vs_Clean", "Set_Full", "SoftRank_Ensemble", "J96.1呼衰", "代偿期"),
            ("AxisB_S1_08_Bio", "轴B-2: 慢阻肺合并房颤 S1_08 (四象限B轴, Set_Bio)", "S1_08_COPD_I48_vs_CleanCardio", "Set_Bio", "SoftRank_Ensemble", "I48房颤", "无心脏病"),
            ("AxisB_S1_09_Bio", "轴B-1: 房颤合并心衰 S1_09 (Set_Bio)", "S1_09_COPD_I48_and_I50_AF_HF_vs_CleanCardio", "Set_Bio", "SoftRank_Ensemble", "房颤+心衰", "无心脏病"),
            ("AxisC_S2_01_Bio", "轴C-1: 纯J44 vs 纯J47 S2_01 (Set_Bio)", "S2_01_PureCOPD_vs_PureBronchiectasis_05", "Set_Bio", "SoftRank_Ensemble", "纯J44慢阻肺", "纯J47支扩"),
            ("AxisC_S2_01_Full", "轴C-1: 纯J44 vs 纯J47 S2_01 (100%Norm显著增益)", "S2_01_PureCOPD_vs_PureBronchiectasis_05", "Set_Full", "SoftRank_Ensemble", "纯J44慢阻肺", "纯J47支扩"),
            ("AxisC_S2_04_Full", "轴C-3: 支扩合并呼衰 S2_04 (100%Norm显著增益)", "S2_04_J47_with_J96_RespFailure_vs_CleanJ47", "Set_Full", "SoftRank_Ensemble", "支扩+呼衰", "单纯支扩"),
            ("AxisC_S2_06_Bio", "轴C-2: 支扩+肺心病&呼衰 S2_06 (Set_Bio)", "S2_06_J47_DualHit_I27_and_J96_vs_CleanJ47", "Set_Bio", "SoftRank_Ensemble", "支扩+肺心呼衰", "单纯支扩"),
        ]

        print("[2/5] Extracting 5-fold CV selection frequencies, LASSO/ElasticNet weights & modality compositions...", flush=True)
        weights_dict: dict[str, pd.DataFrame] = {}
        all_weight_rows = []
        comp_rows = []

        for tag, label_cn, tid, fset, mkey, _pos_cn, _neg_cn in audit_models:
            task = tasks_by_id[tid]
            y_all = task["y"]
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            Xm = X_bio if fset == "Set_Bio" else X_full
            fcols = set_bio_cols if fset == "Set_Bio" else full_norm_cols
            df_w = extract_model_feature_weights(Xm[idx05], y_all[idx05], fcols, do_screen=(fset == "Set_Full"), selected_model_key=mkey)
            df_w.insert(0, "model_tag", tag)
            df_w.insert(1, "model_label", label_cn)
            weights_dict[tag] = df_w
            all_weight_rows.append(df_w.head(40))

            tot_imp = float(df_w["composite_importance"].sum()) or 1.0
            crow = {"model_tag": tag, "model_label": label_cn, "n_lasso_nonzero_anyfold": int((df_w["lasso_cv_freq_5fold"] > 0).sum())}
            for m in mod_order:
                crow[m] = float(df_w.loc[df_w["modality_group"] == m, "composite_importance"].sum() / tot_imp)
            comp_rows.append(crow)
            top3 = ", ".join(f"{r['cn_short']}({r['composite_importance']:.2f})" for _, r in df_w.head(3).iterrows())
            print(f"      [{tag}] LASSO>=1fold={crow['n_lasso_nonzero_anyfold']} | Airway share={(crow['AirQuant气道树']+crow['中央/分叶气道组学'])*100:.1f}% | Top3: {top3}", flush=True)

        all_weights_df = pd.concat(all_weight_rows, ignore_index=True)
        all_weights_df.to_csv(OUT_DIR / "model_selected_features_weights_all_axes.csv", index=False, encoding="utf-8-sig")
        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(OUT_DIR / "model_modality_weight_composition.csv", index=False, encoding="utf-8-sig")

        print("[3/5] Computing full univariate classification AUCs, BH-FDR, 95% CIs & cross-cohort stability...", flush=True)
        uni_tasks = [
            ("AxisA_MultiHit_S1_20", "S1_20_COPD_MultiHit_2plus_CP_vs_Clean", "Set_Full", "多器官失代偿(>=2)", "代偿期(0 Hit)"),
            ("AxisA_DualHit_S1_19", "S1_19_COPD_DualHit_J96_and_I27_vs_Clean", "Set_Full", "呼衰+肺心病", "代偿期"),
            ("AxisA_RespFail_S1_14", "S1_14_COPD_J96_1_ChronicRespFail_vs_Clean", "Set_Full", "J96.1慢性II型呼衰", "代偿期"),
            ("AxisB_AF_S1_08", "S1_08_COPD_I48_vs_CleanCardio", "Set_Full", "I48心房颤动", "无心脏病"),
            ("AxisB_AF_HF_S1_09", "S1_09_COPD_I48_and_I50_AF_HF_vs_CleanCardio", "Set_Full", "I48房颤+I50心衰", "无心脏病"),
            ("AxisC_Spectrum_S2_01", "S2_01_PureCOPD_vs_PureBronchiectasis_05", "Set_Full", "纯J44慢阻肺", "纯J47支扩"),
            ("AxisC_Bronch_J96_S2_04", "S2_04_J47_with_J96_RespFailure_vs_CleanJ47", "Set_Full", "支扩+J96呼衰", "单纯支扩"),
            ("AxisC_Bronch_Dual_S2_06", "S2_06_J47_DualHit_I27_and_J96_vs_CleanJ47", "Set_Full", "支扩+肺心&呼衰", "单纯支扩"),
        ]
        uni_tables = {}
        for utag, tid, _fs, p_cn, n_cn in uni_tasks:
            task = tasks_by_id[tid]
            y_all = task["y"]
            idx05 = np.flatnonzero((coh == "2026-05") & np.isin(y_all, [0, 1]))
            if task["scope"] == "Scope1_COPD":
                idx02 = np.flatnonzero((coh == "2026-02") & np.isin(y_all, [0, 1]))
                idx01 = np.flatnonzero((coh == "2026-01") & np.isin(y_all, [0, 1]))
                udf = fast_univariate_table(
                    X_full[idx05], full_norm_cols, y_all[idx05],
                    X_ext02=X_full[idx02], y_ext02=y_all[idx02],
                    X_ext01=X_full[idx01], y_ext01=y_all[idx01],
                    pos_label_cn=p_cn, neg_label_cn=n_cn,
                )
            else:
                order = np.argsort(meta.iloc[idx05]["patient_folder"].astype(str).to_numpy())
                half = len(order) // 2
                te_t = idx05[order[half:]]
                udf = fast_univariate_table(
                    X_full[idx05], full_norm_cols, y_all[idx05],
                    X_ext02=X_full[te_t], y_ext02=y_all[te_t],
                    pos_label_cn=p_cn, neg_label_cn=n_cn,
                )
            top_ix = set(udf.head(35).index.tolist()) | set(udf[udf["is_airway"]].head(25).index.tolist())
            ci_strs = []
            col_to_j = {c: j for j, c in enumerate(full_norm_cols)}
            for r_i, row in udf.iterrows():
                if r_i in top_ix:
                    lo, hi = bootstrap_ci_single(y_all[idx05], X_full[idx05, col_to_j[row["feature"]]], n_boot=500)
                    ci_strs.append(f"[{lo:.3f}, {hi:.3f}]")
                else:
                    ci_strs.append("")
            udf.insert(6, "auc_disc_05_ci95", ci_strs)
            uni_tables[utag] = udf
            udf.to_csv(OUT_DIR / f"univariate_auc_full2212_{utag}.csv", index=False, encoding="utf-8-sig")
            n_fdr = int((udf["bh_fdr_05"] < 0.05).sum())
            best_r = udf.iloc[0]
            best_aq = udf[udf["is_airway"]].iloc[0]
            print(f"      [{utag}] FDR<0.05: {n_fdr}/{len(udf)} | Best Overall: {best_r['cn_short']} (AUC={best_r['auc_disc_05']:.3f}, Ext={best_r['auc_aligned_ext02']:.3f}) | "
                  f"Best Airway: {best_aq['cn_short']} (AUC={best_aq['auc_disc_05']:.3f})", flush=True)

        airway_cols = [c for c in set_bio_cols if parse_feature_clinical_info(c)["is_airway"]]
        extra_norm_airway = (
            uni_tables["AxisC_Spectrum_S2_01"]
            .query("is_airway == True and feature not in @airway_cols")
            .head(10)["feature"]
            .tolist()
        )
        all_airway_focus = airway_cols + extra_norm_airway

        map_c1 = uni_tables["AxisC_Spectrum_S2_01"].set_index("feature")
        map_a1 = uni_tables["AxisA_MultiHit_S1_20"].set_index("feature")
        map_a4 = uni_tables["AxisA_RespFail_S1_14"].set_index("feature")
        map_b2 = uni_tables["AxisB_AF_S1_08"].set_index("feature")
        map_c3 = uni_tables["AxisC_Bronch_J96_S2_04"].set_index("feature")

        aq_rows = []
        for c in all_airway_focus:
            if c not in map_c1.index:
                continue
            inf = parse_feature_clinical_info(c)
            a_c1 = float(map_c1.loc[c, "auc_disc_05"])
            a_a1 = float(map_a1.loc[c, "auc_disc_05"]) if c in map_a1.index else np.nan
            a_a4 = float(map_a4.loc[c, "auc_disc_05"]) if c in map_a4.index else np.nan
            a_b2 = float(map_b2.loc[c, "auc_disc_05"]) if c in map_b2.index else np.nan
            a_c3 = float(map_c3.loc[c, "auc_disc_05"]) if c in map_c3.index else np.nan
            aq_rows.append({
                "feature": c,
                "cn_short": inf["cn_short"],
                "modality_group": inf["modality_group"],
                "AxisC_J44vsJ47_AUC": a_c1,
                "AxisC_J44vsJ47_Dir": map_c1.loc[c, "direction"],
                "AxisC_J44vsJ47_FDR": float(map_c1.loc[c, "bh_fdr_05"]),
                "AxisC_J47_J96_AUC": a_c3,
                "AxisA_MultiHit_AUC": a_a1,
                "AxisA_J96_1_RespFail_AUC": a_a4,
                "AxisB_I48_AF_AUC": a_b2,
                "max_3axis_auc": float(np.nanmax([a_c1, a_a1, a_a4, a_b2, a_c3])),
                "J44_median_iqr": map_c1.loc[c, "pos_median_iqr"],
                "J47_median_iqr": map_c1.loc[c, "neg_median_iqr"],
                "clinical_meaning": inf["clinical_meaning"],
                "pathophysiology": inf["pathophysiology"],
            })
        airway_matrix_df = pd.DataFrame(aq_rows).sort_values("max_3axis_auc", ascending=False).reset_index(drop=True)
        airway_matrix_df.to_csv(OUT_DIR / "airway_features_univariate_auc_across_3axes.csv", index=False, encoding="utf-8-sig")

    print("[4/5] Running inter-feature Spearman & Pearson correlation, block orthogonality & Airway-Radiomics coupling...", flush=True)
    # Assemble 26 signature features representing all 3 axes & all 6 biological modalities (non-duplicate physical concepts)
    def _pick_distinct(df_src: pd.DataFrame, k: int, axis_tag: str, chosen_dict: dict, air_only: bool | None = None):
        cnt = 0
        for _, r in df_src.iterrows():
            f = r["feature"]
            if air_only is not None and bool(r["is_airway"]) != air_only:
                continue
            if f in chosen_dict:
                continue
            # Avoid picking both orig_hu::X and norm::X for the exact same metric
            base_key = re.sub(r"^(orig_hu|norm|norm_rad|norm_full)::", "", f)
            if any(re.sub(r"^(orig_hu|norm|norm_rad|norm_full)::", "", old) == base_key for old in chosen_dict):
                continue
            chosen_dict[f] = axis_tag
            cnt += 1
            if cnt >= k:
                break

    chosen_sig: dict[str, str] = {}
    # 1) Explicit AirQuant 3D bronchial tree features (4) + Central/Lobar Airway features (4) = 8 Airway features
    for aq_f in ["aq::TD_fwhm_gen5plus", "aq::WA_pct_gen3to6", "aq::Pi10", "aq::wall_hu_mean_gen3", "aq::BronchoArtery_Ratio"]:
        if aq_f in X_full_df.columns and len(chosen_sig) < 5:
            chosen_sig[aq_f] = "AirQuant"
    for tr_f in ["norm_rad::trachea::original_shape_Sphericity", "norm::Airway_Lobe_RUL_Volume_pct", "norm::Airway_Lobe_RLL_Volume_pct"]:
        if tr_f in X_full_df.columns:
            chosen_sig[tr_f] = "中央气道"
    # 2) Axis A Right-Heart / PA / Microvascular features (6)
    _pick_distinct(weights_dict["AxisA_S1_19_Bio"], 4, "轴A心肺", chosen_sig, air_only=False)
    _pick_distinct(weights_dict["AxisA_S1_20_Bio"], 2, "轴A多器官", chosen_sig, air_only=False)
    # 3) Axis B Left-Atrial / Cardiac Remodeling features (5)
    _pick_distinct(weights_dict["AxisB_S1_08_Bio"], 5, "轴B左房", chosen_sig, air_only=False)
    # 4) Axis C Normalized LoG / Emphysema Parenchymal features (7)
    _pick_distinct(weights_dict["AxisC_S2_01_Full"], 7, "轴C纹理", chosen_sig, air_only=False)

    sig_cols = list(chosen_sig.keys())[:26]
    sig_df = X_full_df[sig_cols].copy()
    corr_sp = sig_df.corr(method="spearman").fillna(0.0)
    corr_pe = sig_df.corr(method="pearson").fillna(0.0)

    # Hierarchical clustering order on 1 - |rho| so correlated biological modules group cleanly
    dist = np.clip(1.0 - np.abs(corr_sp.to_numpy(float)), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    order_ix = leaves_list(linkage(squareform(dist), method="average"))
    ordered_cols = [sig_cols[i] for i in order_ix]
    corr_sp_ord = corr_sp.loc[ordered_cols, ordered_cols]
    corr_pe_ord = corr_pe.loc[ordered_cols, ordered_cols]

    meta_feat_info = []
    for c in ordered_cols:
        inf = parse_feature_clinical_info(c)
        inf["axis_tag"] = chosen_sig[c]
        meta_feat_info.append(inf)

    corr_sp_ord.to_csv(OUT_DIR / "top26_signature_spearman_correlation.csv", encoding="utf-8-sig")
    corr_pe_ord.to_csv(OUT_DIR / "top26_signature_pearson_correlation.csv", encoding="utf-8-sig")

    # Module-by-Module Mean |Spearman rho| Across Representative Features of All 6 Modalities
    rep_per_mod: dict[str, list[str]] = {}
    pool_union = pd.concat([
        uni_tables["AxisA_MultiHit_S1_20"].head(120),
        uni_tables["AxisB_AF_S1_08"].head(120),
        uni_tables["AxisC_Spectrum_S2_01"].head(150),
        airway_matrix_df.head(40),
    ], ignore_index=True).drop_duplicates("feature")
    for m in mod_order:
        cands = pool_union[pool_union["modality_group"] == m]["feature"].tolist()
        if len(cands) < 5:
            cands = [c for c in full_norm_cols if parse_feature_clinical_info(c)["modality_group"] == m][:10]
        rep_per_mod[m] = cands[:10]

    rep_all_cols = [c for cols in rep_per_mod.values() for c in cols]
    rep_corr = X_full_df[rep_all_cols].corr(method="spearman").abs().fillna(0.0)
    block_mat = np.zeros((len(mod_order), len(mod_order)), dtype=float)
    for i, mi in enumerate(mod_order):
        ci = rep_per_mod[mi]
        for j, mj in enumerate(mod_order):
            cj = rep_per_mod[mj]
            sub_m = rep_corr.loc[ci, cj].to_numpy(float)
            if i == j and len(ci) > 1:
                vals = sub_m[np.triu_indices(len(ci), k=1)]
                block_mat[i, j] = float(np.mean(vals)) if len(vals) else 1.0
            else:
                block_mat[i, j] = float(np.mean(sub_m))
    short_mod_names = ["AirQuant气道树", "中央/分叶气道", "肺血管/肺动脉", "心腔/心血管", "肺气肿/过度充气", "归一化LoG纹理"]
    block_summary_df = pd.DataFrame(block_mat, index=short_mod_names, columns=short_mod_names)
    block_summary_df.to_csv(OUT_DIR / "six_modality_block_abs_spearman.csv", encoding="utf-8-sig")

    # Cross-Modality Airway <-> Non-Airway Radiomics Strongest Coupling Pairs + Independent Airway Check
    air_focus_30 = airway_matrix_df.head(25)["feature"].tolist()
    non_air_pool = list(dict.fromkeys(
        weights_dict["AxisA_S1_20_Bio"].query("is_airway == False").head(15)["feature"].tolist()
        + weights_dict["AxisB_S1_08_Bio"].query("is_airway == False").head(10)["feature"].tolist()
        + weights_dict["AxisC_S2_01_Full"].query("is_airway == False").head(20)["feature"].tolist()
        + uni_tables["AxisC_Spectrum_S2_01"].query("is_airway == False").head(25)["feature"].tolist()
    ))
    cross_corr_sp = X_full_df[air_focus_30 + non_air_pool].corr(method="spearman")
    cross_corr_pe = X_full_df[air_focus_30 + non_air_pool].corr(method="pearson")

    pair_rows = []
    indep_air_rows = []
    for ac in air_focus_30:
        a_inf = parse_feature_clinical_info(ac)
        best_rc = None
        best_abs = -1.0
        for rc in non_air_pool:
            rv = float(cross_corr_sp.loc[ac, rc])
            if np.isfinite(rv) and abs(rv) > best_abs:
                best_abs = abs(rv)
                best_rc = rc
            if np.isfinite(rv) and abs(rv) >= 0.25:
                r_inf = parse_feature_clinical_info(rc)
                pair_rows.append({
                    "airway_feature": ac,
                    "airway_cn": a_inf["cn_short"],
                    "radiomics_feature": rc,
                    "radiomics_cn": r_inf["cn_short"],
                    "radiomics_modality": r_inf["modality_group"],
                    "spearman_rho": rv,
                    "abs_rho": abs(rv),
                    "pearson_r": float(cross_corr_pe.loc[ac, rc]),
                })
        if best_rc is not None:
            indep_air_rows.append({
                "airway_feature": ac,
                "airway_cn": a_inf["cn_short"],
                "max_abs_rho_with_non_airway_radiomics": best_abs,
                "closest_radiomics_cn": parse_feature_clinical_info(best_rc)["cn_short"],
                "closest_spearman_rho": float(cross_corr_sp.loc[ac, best_rc]),
                "is_orthogonal_independent_lt035": int(best_abs < 0.35),
            })

    pairs_df = pd.DataFrame(pair_rows).sort_values("abs_rho", ascending=False).reset_index(drop=True)
    # Deduplicate so each airway feature and each radiomics feature appears at most twice in top display
    dedup_pairs = []
    ac_cnt: dict[str, int] = {}
    rc_cnt: dict[str, int] = {}
    for _, r in pairs_df.iterrows():
        af, rf = r["airway_feature"], r["radiomics_feature"]
        if ac_cnt.get(af, 0) < 2 and rc_cnt.get(rf, 0) < 2:
            dedup_pairs.append(r)
            ac_cnt[af] = ac_cnt.get(af, 0) + 1
            rc_cnt[rf] = rc_cnt.get(rf, 0) + 1
    top_airway_rad_pairs = pd.DataFrame(dedup_pairs)
    pairs_df.to_csv(OUT_DIR / "airway_vs_radiomics_cross_modality_correlations.csv", index=False, encoding="utf-8-sig")
    indep_air_df = pd.DataFrame(indep_air_rows).sort_values("max_abs_rho_with_non_airway_radiomics").reset_index(drop=True)
    indep_air_df.to_csv(OUT_DIR / "airway_orthogonality_independence_audit.csv", index=False, encoding="utf-8-sig")

    print("[5/5] Rendering 3 master figures + standalone report.md / report.html...", flush=True)
    fig1_path = FIG_DIR / "fig1_model_airway_radiomics_weights_and_composition.png"
    fig2_path = FIG_DIR / "fig2_univariate_airway_and_radiomics_auc.png"
    fig3_path = FIG_DIR / "fig3_feature_correlation_and_cross_modality.png"

    # Merge S1_20 & S1_19 top weights nicely for Axis A display, or pass S1_20 directly
    plot_fig1_model_weights_and_composition(
        weights_dict["AxisA_S1_20_Bio"],
        weights_dict["AxisB_S1_08_Bio"],
        weights_dict["AxisC_S2_01_Full"],
        comp_df,
        fig1_path,
    )

    # Deduplicate orig_hu vs norm twins, VoxelVolume vs MeshVolume, and cap max 2 texture metrics per (ROI, filter)
    def _dedup_uni(df_u: pd.DataFrame) -> pd.DataFrame:
        seen = set()
        roi_filt_cnt: dict[str, int] = {}
        kept_rows = []
        for _, r in df_u.iterrows():
            ft = str(r["feature"])
            if "original_shape_VoxelVolume" in ft:
                continue
            bk = re.sub(r"^(orig_hu|norm|norm_rad|norm_full)::", "", ft)
            if bk in seen:
                continue
            m_rf = re.match(r"^(?:norm_rad|norm_full|pyrad)::([a-z0-9_]+)::((?:log-sigma-\d+-\d+-mm-3D|wavelet-[HL]{3}|original)_[a-z]+)_", ft)
            if m_rf:
                rf_key = f"{m_rf.group(1)}::{m_rf.group(2)}"
                if roi_filt_cnt.get(rf_key, 0) >= 1 and "shape" not in m_rf.group(2):
                    continue
                roi_filt_cnt[rf_key] = roi_filt_cnt.get(rf_key, 0) + 1
            seen.add(bk)
            kept_rows.append(r)
        return pd.DataFrame(kept_rows)

    plot_fig2_univariate_airway_and_radiomics_auc(
        airway_matrix_df,
        _dedup_uni(uni_tables["AxisA_DualHit_S1_19"]),
        _dedup_uni(uni_tables["AxisB_AF_S1_08"]),
        _dedup_uni(uni_tables["AxisC_Spectrum_S2_01"]),
        fig2_path,
    )

    plot_fig3_feature_correlation_and_cross_modality(
        corr_sp_ord,
        meta_feat_info,
        block_summary_df,
        top_airway_rad_pairs,
        fig3_path,
    )

    # Save concise machine-readable JSON summary for artifact verification
    summary_payload = {
        "n_patients_closed_loop": int(len(meta)),
        "n_set_bio": int(len(set_bio_cols)),
        "n_set_bio_airway": int(n_airway_bio),
        "n_set_full_100pct_norm": int(len(full_norm_cols)),
        "n_set_full_airway": int(n_airway_full),
        "modality_composition": comp_df.to_dict(orient="records"),
        "top12_airway_univariate": airway_matrix_df.head(12).to_dict(orient="records"),
        "top10_axisA_S1_20_weights": weights_dict["AxisA_S1_20_Bio"].head(10).to_dict(orient="records"),
        "top10_axisA_S1_19_weights": weights_dict["AxisA_S1_19_Bio"].head(10).to_dict(orient="records"),
        "top10_axisB_S1_08_weights": weights_dict["AxisB_S1_08_Bio"].head(10).to_dict(orient="records"),
        "top12_axisC_S2_01_full_weights": weights_dict["AxisC_S2_01_Full"].head(12).to_dict(orient="records"),
        "top10_axisC_S2_04_full_weights": weights_dict["AxisC_S2_04_Full"].head(10).to_dict(orient="records"),
        "six_modality_block_abs_spearman": block_summary_df.to_dict(),
        "top12_airway_radiomics_couplings": top_airway_rad_pairs.head(12).to_dict(orient="records"),
        "orthogonal_independent_airway_features": indep_air_df.head(12).to_dict(orient="records"),
    }
    (OUT_DIR / "feature_clinical_audit_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Generate standalone HTML & MD report matching report_final.py style
    _write_standalone_md_and_html(
        comp_df, weights_dict, airway_matrix_df, uni_tables,
        block_summary_df, top_airway_rad_pairs, indep_air_df,
        fig1_path, fig2_path, fig3_path,
    )
    print(f"\nDONE! All CSVs, figures, MD & HTML written to: {OUT_DIR}", flush=True)


def _write_standalone_md_and_html(
    comp_df: pd.DataFrame,
    weights_dict: dict[str, pd.DataFrame],
    airway_matrix_df: pd.DataFrame,
    uni_tables: dict[str, pd.DataFrame],
    block_summary_df: pd.DataFrame,
    top_airway_rad_pairs: pd.DataFrame,
    indep_air_df: pd.DataFrame,
    fig1_path: Path,
    fig2_path: Path,
    fig3_path: Path,
):
    md = [
        "# 「一扫三轴」模型气道特征与影像组学特征解析、单变量 AUC、相关性与临床意义完整报告\n",
        "## 1. 特征体系总览\n",
        "- **样本范围**：三队列 100% 归一化闭环样本 `N = 1,589` 例（`2026-05` `1,106` 例 + `2026-02` `383` 例 + `2026-01` `100` 例；严格 `0` 个 `Energy/TotalEnergy`）。",
        "- **物理可解释集 `Set_Bio`（156 维）**：含 **52 维气道特征**（`40` 维 100% 环路修复物理 `AirQuant` 三维气道树特征 + `6` 维分叶气道容积占比 + `6` 维气管/支气管树 3D 形态与密度组学）+ **104 维心肺血管与肺叶形态密度组学特征**。",
        "- **全量归一化组学集 `Set_Full_100pctNorm`（2,212 维）**：在 `Set_Bio` 基础上融合 16 解剖靶区 `1×1×1 mm + σ=0.5mm + 25-HU` 归一化 `LoG(σ=1/2/3mm)`、`Wavelet` 及 `GLCM/GLRLM/GLSZM/GLDM/NGTDM` 高阶纹理组学（其中气道/气管-支气管树相关组学增至 **321 维**）。\n",
        "![图1 模型权重与模态构成](figs/fig1_model_airway_radiomics_weights_and_composition.png)\n",
        "## 2. 气道特征专项单变量分类 AUC 统计（Top 20）\n",
        "![图2 单变量分类AUC](figs/fig2_univariate_airway_and_radiomics_auc.png)\n",
        airway_matrix_df.head(20)[
            ["feature", "cn_short", "AxisC_J44vsJ47_AUC", "AxisC_J44vsJ47_Dir", "AxisC_J47_J96_AUC", "AxisA_MultiHit_AUC", "AxisB_I48_AF_AUC", "clinical_meaning"]
        ].to_markdown(index=False, floatfmt=".3f"),
        "\n## 3. 特征之间相关性与跨模态耦合分析\n",
        "![图3 相关性与耦合](figs/fig3_feature_correlation_and_cross_modality.png)\n",
        block_summary_df.reset_index().rename(columns={"index": "特征模块"}).to_markdown(index=False, floatfmt=".3f"),
        "\n### 气道特征 ↔ 肺实质/血管/心腔组学最强跨模态耦合 Top 15\n",
        top_airway_rad_pairs.head(15)[
            ["airway_cn", "radiomics_cn", "radiomics_modality", "spearman_rho", "pearson_r"]
        ].to_markdown(index=False, floatfmt=".3f"),
    ]
    (OUT_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")

    css = """<style>body{font-family:'Microsoft YaHei',Arial,sans-serif;max-width:1520px;margin:28px auto;padding:0 24px;color:#1e293b;line-height:1.58}
    h1{font-size:23px;color:#0f172a}h2{font-size:18px;border-bottom:2px solid #17365d;padding-bottom:5px;margin-top:32px;color:#17365d}
    table{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0 20px}th,td{border:1px solid #cbd5e1;padding:5px 8px;text-align:left}
    th{background:#eaf2f8}tr:nth-child(even){background:#f8fafc}img{max-width:100%;border:1px solid #cbd5e1;border-radius:4px;margin:10px 0}</style>"""
    html_parts = [
        f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>一扫三轴气道与影像组学特征全景解析报告</title>{css}</head><body>",
        "<h1>「一扫三轴」模型入选气道特征与影像组学特征解析、单变量分类 AUC、相关性与临床意义报告</h1>",
        f"<img src='{_data_uri(fig1_path)}'>",
        "<h2>一、各轴模型模态构成占比</h2>",
        comp_df.to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}"),
        "<h2>二、气道特征专项单变量分类 AUC 与病理生理意义 (Top 25)</h2>",
        f"<img src='{_data_uri(fig2_path)}'>",
        airway_matrix_df.head(25).to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}" if abs(x) >= 1e-3 else f"{x:.2e}"),
        "<h2>三、特征相关性矩阵与跨模态耦合分析</h2>",
        f"<img src='{_data_uri(fig3_path)}'>",
        block_summary_df.reset_index().to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}"),
        top_airway_rad_pairs.head(15).to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}"),
        "</body></html>",
    ]
    (OUT_DIR / "report.html").write_text("\n".join(html_parts), encoding="utf-8")


if __name__ == "__main__":
    main()
