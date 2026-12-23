# -*- coding: utf-8 -*-
"""
保护区特征工程降维版（无泄露折内拟合 + 纯 COPD 按队列校准）：L1 LASSO + Linear SVM
==================================================================================
2026-12 方法学修复：
  1) 彻底消除旧版在 CV 切分前对全表调用 `build_eng(work)` 造成的跨折 mean/std 信息泄露；
     改用 `declared_eng.fit_apply_eng_matrix` 在每个外层训练折及每个内层调参训练折内部
     独立做生理域截断（如 CardioThoracic_Ratio ∈ [0.20, 1.00]）与 z-score 复合分拟合；
  2) 默认人群限定为纯 COPD 队列（2026-01 / 2026-02 / 2026-05），剔除 2026-04 哮喘队列，
     默认排除 firstorder_Energy / TotalEnergy 器官体积混杂项；
  3) 主评价指标改为按队列独立计算的 `macro_cohort_auc` / `weighted_cohort_auc` 与校准概率 Brier。

用法：
  python Analysis/optimize_declared_eng.py --configs old_std_l1 --strategies A,B
输出：E:\DICOM\reports\feature_selection_ordinal_ae\pi10bv_declared_eng_pure_copd\old_std_l1\*.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from declared_eng import (  # noqa: E402
    ENG_SPEC,
    PROTECTED_ENG,
    RAW_CLIP_BOUNDS,
    RAW_DECLARED,
    fit_apply_eng_matrix,
)
from lasso_svm_binary import load_frame  # noqa: E402
from optimize_lasso_svm_binary import (  # noqa: E402
    BASE_OUT,
    CONFIGS,
    feature_composition,
    nested_loco_cfg,
    summarize_oof_by_cohort,
)

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def run_one_eng(cfg_name, cfg, strategy, protected, pure_copd: bool = True, exclude_energy: bool = True):
    work, raw_feats, _, _ = load_frame(pure_copd=pure_copd, exclude_energy=exclude_energy)
    # 确保 RAW_DECLARED 原始列都在矩阵中，以便在每个训练折内部无泄露拟合复合分
    all_raw_feats = list(raw_feats)
    for r_col in RAW_DECLARED:
        if r_col in work.columns and r_col not in all_raw_feats:
            all_raw_feats.append(r_col)

    X_raw = work[all_raw_feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    groups = work["cohort"].to_numpy(str)
    label = work["Label"].to_numpy(int)
    if strategy == "A":
        y_bin = (label >= 1).astype(int)
        train_idx = np.arange(len(work))
    else:
        train_idx = np.flatnonzero(np.isin(label, [0, 2]))
        y_bin = (label[train_idx] == 2).astype(int)

    oof, fold_df, sf = nested_loco_cfg(
        work,
        all_raw_feats,
        X_raw,
        groups,
        y_bin,
        train_idx,
        cfg,
        strategy,
        protected,
        fold_transform_fn=fit_apply_eng_matrix,
    )
    pooled, per_cohort = summarize_oof_by_cohort(oof, strategy)
    sel_final = sf[sf["frequency"] > 0]["feature"].tolist()
    comp = feature_composition(sel_final)
    return {
        "config": cfg_name,
        "strategy": strategy,
        "pooled": pooled,
        "per_cohort": per_cohort,
        "fold_df": fold_df,
        "sf": sf,
        "sel_final": sel_final,
        "comp": comp,
        "oof": oof,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="old_std_l1")
    ap.add_argument("--strategies", default="A,B")
    ap.add_argument(
        "--protected",
        default=",".join(PROTECTED_ENG),
        help="保护区子集（逗号分隔，须在 PROTECTED_ENG 内），默认全部 8 项",
    )
    ap.add_argument("--tag", default="pi10bv_declared_eng_pure_copd", help="输出子目录名")
    ap.add_argument("--include-asthma", action="store_true", help="Include 2026-04 asthma cohort (per-cohort comparison only)")
    ap.add_argument("--keep-energy", action="store_true", help="Keep firstorder_Energy / TotalEnergy features (legacy audit only)")
    args = ap.parse_args()

    pure_copd = not args.include_asthma
    exclude_energy = not args.keep_energy
    protected = tuple(p.strip() for p in args.protected.split(",") if p.strip() and p.strip() in PROTECTED_ENG)
    if not protected:
        protected = tuple(PROTECTED_ENG)

    out_dir = BASE_OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_list = [c.strip() for c in args.configs.split(",") if c.strip() in CONFIGS]
    strat_list = [s.strip().upper() for s in args.strategies.split(",") if s.strip().upper() in ("A", "B")]

    rows = []
    for cn in cfg_list:
        for st in strat_list:
            print(f"=== config={cn} strategy={st} pure_copd={pure_copd} leak_free_fold_eng=True ===", flush=True)
            r = run_one_eng(cn, CONFIGS[cn], st, protected, pure_copd=pure_copd, exclude_energy=exclude_energy)
            sub = out_dir / cn
            sub.mkdir(exist_ok=True)
            r["pooled"].assign(config=cn, strategy=st).to_csv(sub / f"pooled_{st}.csv", index=False)
            r["per_cohort"].assign(config=cn, strategy=st).to_csv(sub / f"per_cohort_{st}.csv", index=False)
            r["fold_df"].assign(config=cn, strategy=st).to_csv(sub / f"fold_{st}.csv", index=False)
            r["sf"].assign(config=cn, strategy=st).to_csv(sub / f"selection_{st}.csv", index=False)
            r["oof"].assign(config=cn, strategy=st).to_csv(sub / f"oof_{st}.csv", index=False)

            row = {"config": cn, "strategy": st, "pure_copd": pure_copd, "leak_free_fold_eng": True}
            for _, m in r["pooled"].iterrows():
                row[f"{m['model']}_macro_cohort_auc"] = m["macro_cohort_auc"]
                row[f"{m['model']}_weighted_cohort_auc"] = m["weighted_cohort_auc"]
                row[f"{m['model']}_calibrated_oof_auc"] = m["calibrated_oof_auc"]
                row[f"{m['model']}_brier"] = m["brier_calibrated"]
                row[f"{m['model']}_balacc"] = m["balanced_accuracy"]
                row[f"{m['model']}_legacy_pooled_auc"] = m["legacy_uncalibrated_pooled_auc"]
            row.update({f"n_sel_{k}": v for k, v in r["comp"].items()})
            row["n_selected"] = len(r["sel_final"])
            rows.append(row)
            print(
                f"  done: LASSO macro_cohort_auc={row.get('LASSO_macro_cohort_auc', float('nan')):.4f} "
                f"SVM macro_cohort_auc={row.get('SVM_macro_cohort_auc', float('nan')):.4f} "
                f"n_selected={row['n_selected']} comp={r['comp']}",
                flush=True,
            )

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "config_results.csv", index=False)
    (out_dir / "protected_eng.json").write_text(
        json.dumps(
            {
                "tag": args.tag,
                "pure_copd": pure_copd,
                "exclude_energy": exclude_energy,
                "leak_free_fold_fit": True,
                "clip_bounds": {k: list(v) for k, v in RAW_CLIP_BOUNDS.items()},
                "protected_used": list(protected),
                "eng_spec": ENG_SPEC,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("saved ->", out_dir)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
