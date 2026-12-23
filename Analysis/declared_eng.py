# -*- coding: utf-8 -*-
"""
申报清单补算特征 —— 保护区特征工程降维（无泄露折内拟合共享实现）
================================================================
把 9 个原始声明特征压缩成 5 个临床域 z-score 复合分，作为保护区进入建模，
解决「一次性强制塞入 9 个原始特征 → 冗余(CAC 对) + 噪声(FAI/EpiFat_Mean_HU)
稀释线性 SVM 判别信号」的问题。

复合分 = 等权 z-score 和（固定权重，非数据驱动）：
  PAH_vascular    = z(Vessel_CSA_mean_mm2) + z(PA_Equivalent_Diameter_mm)
  CAC_score       = z(CAC_Agatston)                 # Mass 与 Agatston r≈0.99，去掉
  FatInflam_score = z(EpiFat_Volume_mm3) + z(FAI_pericoronary_HU) + z(EpiFat_Mean_HU)
  CTR_score       = z(CardioThoracic_Ratio)         # 先做生理合理域 [0.20, 1.00] 截断防分割伪影离群值
  BAR_score       = z(BronchoArtery_Ratio)          # 先做生理合理域 [0.10, 5.00] 截断

保护区（强制进模型）= 5 复合分 + Pi10 + Vessel_BV5_pct + Vessel_BV10_pct = 8 项
（原始 9 项从特征池移除，避免重复计数）。

重要防泄露规范（2026-12 修复）：
  - 交叉验证或外部验证时，必须使用 `fit_eng_stats(train_df)` / `apply_eng_stats(df, stats)`
    或 `fit_apply_eng_matrix(X_tr, X_te, raw_feature_names)` / `DeclaredCompositeTransformer`，
    严格仅在训练折上估计 mean/std！
  - 旧版 `build_eng(work)` 仅保留向后兼容（支持传入 `fit_mask` 指定训练行；不传时发出警告）。
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_DECLARED = [
    "CAC_Agatston",
    "CAC_Mass_mg",
    "EpiFat_Volume_mm3",
    "EpiFat_Mean_HU",
    "FAI_pericoronary_HU",
    "CardioThoracic_Ratio",
    "BronchoArtery_Ratio",
    "Vessel_CSA_mean_mm2",
    "PA_Equivalent_Diameter_mm",
]

# 生理合理域截断：防止极个别分割边界溢出（如 CardioThoracic_Ratio=133.0）破坏均值/标准差与 SVM 收敛
RAW_CLIP_BOUNDS: dict[str, tuple[float, float]] = {
    "CardioThoracic_Ratio": (0.20, 1.00),
    "BronchoArtery_Ratio": (0.10, 5.00),
}

# 复合分名 -> 组成（原始声明特征）
ENG_SPEC: dict[str, list[str]] = {
    "PAH_vascular": ["Vessel_CSA_mean_mm2", "PA_Equivalent_Diameter_mm"],
    "CAC_score": ["CAC_Agatston"],
    "FatInflam_score": ["EpiFat_Volume_mm3", "FAI_pericoronary_HU", "EpiFat_Mean_HU"],
    "CTR_score": ["CardioThoracic_Ratio"],
    "BAR_score": ["BronchoArtery_Ratio"],
}

# 工程化后的保护区（8 项）
PROTECTED_ENG = [
    "PAH_vascular",
    "CAC_score",
    "FatInflam_score",
    "CTR_score",
    "BAR_score",
    "Pi10",
    "Vessel_BV5_pct",
    "Vessel_BV10_pct",
]


def _clean_raw_series(s: pd.Series, raw_name: str) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").astype(float)
    x = x.where(np.isfinite(x), np.nan)
    if raw_name in RAW_CLIP_BOUNDS:
        lo, hi = RAW_CLIP_BOUNDS[raw_name]
        x = x.clip(lower=lo, upper=hi)
    return x


def _clean_raw_array(arr: np.ndarray, raw_name: str) -> np.ndarray:
    x = np.asarray(arr, dtype=float).copy()
    x[~np.isfinite(x)] = np.nan
    if raw_name in RAW_CLIP_BOUNDS:
        lo, hi = RAW_CLIP_BOUNDS[raw_name]
        valid = np.isfinite(x)
        x[valid] = np.clip(x[valid], lo, hi)
    return x


def fit_eng_stats(train_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """严格仅在训练折 DataFrame 上拟合 RAW_DECLARED 的 (mean, std)。"""
    stats_map: dict[str, tuple[float, float]] = {}
    for raw in RAW_DECLARED:
        if raw not in train_df.columns:
            stats_map[raw] = (np.nan, np.nan)
            continue
        x = _clean_raw_series(train_df[raw], raw)
        m = float(x.mean()) if x.notna().any() else np.nan
        s = float(x.std(ddof=1)) if x.notna().sum() >= 2 else np.nan
        stats_map[raw] = (m, s)
    return stats_map


def apply_eng_stats(
    df: pd.DataFrame,
    stats_map: dict[str, tuple[float, float]],
    copy: bool = True,
) -> pd.DataFrame:
    """使用训练折拟合好的 stats_map 对任意折（训练/验证/测试）生成 *_z 与 5 个复合分列。"""
    work = df.copy() if copy else df
    for raw in RAW_DECLARED:
        if raw not in work.columns:
            work[raw + "_z"] = np.nan
            continue
        x = _clean_raw_series(work[raw], raw)
        m, s = stats_map.get(raw, (np.nan, np.nan))
        if np.isfinite(m) and np.isfinite(s) and s > 0:
            work[raw + "_z"] = (x - m) / s
        else:
            work[raw + "_z"] = np.nan
    for name, raws in ENG_SPEC.items():
        cols = [r + "_z" for r in raws]
        work[name] = work[cols].sum(axis=1, min_count=1)
    return work


def engineered_feature_names(raw_feature_names: list[str]) -> list[str]:
    """从原始特征名列表移除被复合分替代的 9 项，加入 5 个复合分列名。"""
    return [f for f in raw_feature_names if f not in RAW_DECLARED] + list(ENG_SPEC.keys())


class DeclaredCompositeTransformer(BaseEstimator, TransformerMixin):
    """Sklearn 兼容的折内无泄露声明特征复合分转换器（输入 raw_feature_names 对应的二维矩阵 X）。"""

    def __init__(self, raw_feature_names: list[str]):
        self.raw_feature_names = list(raw_feature_names)

    def fit(self, X: np.ndarray, y=None):
        X = np.asarray(X, dtype=float)
        name_to_idx = {f: i for i, f in enumerate(self.raw_feature_names)}
        self.stats_map_: dict[str, tuple[float, float]] = {}
        for raw in RAW_DECLARED:
            idx = name_to_idx.get(raw)
            if idx is None:
                self.stats_map_[raw] = (np.nan, np.nan)
                continue
            col = _clean_raw_array(X[:, idx], raw)
            ok = np.isfinite(col)
            if ok.sum() >= 2:
                self.stats_map_[raw] = (float(np.mean(col[ok])), float(np.std(col[ok], ddof=1)))
            else:
                self.stats_map_[raw] = (np.nan, np.nan)
        self.keep_indices_ = [i for i, f in enumerate(self.raw_feature_names) if f not in RAW_DECLARED]
        self.feature_names_out_ = engineered_feature_names(self.raw_feature_names)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        name_to_idx = {f: i for i, f in enumerate(self.raw_feature_names)}
        z_cols: dict[str, np.ndarray] = {}
        n_rows = X.shape[0]
        for raw in RAW_DECLARED:
            idx = name_to_idx.get(raw)
            if idx is None:
                z_cols[raw] = np.full(n_rows, np.nan, dtype=float)
                continue
            col = _clean_raw_array(X[:, idx], raw)
            m, s = self.stats_map_.get(raw, (np.nan, np.nan))
            if np.isfinite(m) and np.isfinite(s) and s > 0:
                z_cols[raw] = (col - m) / s
            else:
                z_cols[raw] = np.full(n_rows, np.nan, dtype=float)

        comp_list = []
        for _, raws in ENG_SPEC.items():
            stack = np.column_stack([z_cols[r] for r in raws])
            all_nan = np.all(~np.isfinite(stack), axis=1)
            comp = np.nansum(stack, axis=1)
            comp[all_nan] = np.nan
            comp_list.append(comp)
        X_keep = X[:, self.keep_indices_]
        return np.column_stack([X_keep] + comp_list)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return list(self.feature_names_out_)


def fit_apply_eng_matrix(
    X_train: np.ndarray,
    X_eval: np.ndarray,
    raw_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """在训练矩阵 X_train 上拟合复合分并在 X_train 与 X_eval 上无泄露转换。"""
    tfm = DeclaredCompositeTransformer(raw_feature_names)
    X_tr_eng = tfm.fit_transform(X_train)
    X_ev_eng = tfm.transform(X_eval)
    return X_tr_eng, X_ev_eng, tfm.get_feature_names_out()


def build_eng(work: pd.DataFrame, fit_mask: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
    """向后兼容入口：若提供 fit_mask 则仅在训练子集拟合；否则发出全表拟合警告。"""
    if fit_mask is None:
        warnings.warn(
            "build_eng(work) without fit_mask standardizes across the full table; "
            "inside CV/LOCO loops use fit_eng_stats()/apply_eng_stats() or DeclaredCompositeTransformer instead.",
            UserWarning,
            stacklevel=2,
        )
        stats_map = fit_eng_stats(work)
    else:
        stats_map = fit_eng_stats(work.loc[fit_mask])
    return apply_eng_stats(work, stats_map, copy=False)
