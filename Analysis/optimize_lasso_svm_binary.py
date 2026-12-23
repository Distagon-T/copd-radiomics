# -*- coding: utf-8 -*-
"""
特征选择与正则化优化版（基座 = 纯 COPD / 按队列校准 lasso_svm_binary.py）
==========================================================================
2026-12 方法学修复：
  1) 默认建模人群严格限定为纯 COPD 队列（2026-01 / 2026-02 / 2026-05），彻底剔除
     2026-04 哮喘队列，停止跨疾病未校准分数拼接；
  2) 默认排除 firstorder_Energy / TotalEnergy 器官体积-协议混杂特征；
  3) 主评价指标改为按队列独立计算的 `macro_cohort_auc` / `weighted_cohort_auc` 与
     折内校准概率 `brier_calibrated`（保留 `legacy_uncalibrated_pooled_auc` 仅作审计列）；
  4) 支持可选的 `fold_transform_fn` 钩子，以便 `optimize_declared_eng.py` 在每个外层
     及内层训练折内部无泄露拟合声明特征复合分。

用法：
  python Analysis/optimize_lasso_svm_binary.py --configs old_std_l1,robust_l1,robust_enet_auc --strategies A,B
输出目录：E:\DICOM\reports\feature_selection_ordinal_ae\optimize_lasso_svm_pure_copd\
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from lasso_svm_binary import (
    binary_metrics,
    calibrate_balanced_proba,
    cohort_aware_oof_metrics,
    load_frame,
    positive_proba,
    screen_features_binary,
)
from lasso_svm_nested import SEED

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_OUT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae")
OUT = BASE_OUT / "optimize_lasso_svm_pure_copd"

CONFIGS = {
    "old_std_l1": dict(scaler="standard", penalty="l1", scoring="neg_log_loss"),
    "robust_l1": dict(scaler="robust", penalty="l1", scoring="neg_log_loss"),
    "robust_enet_auc": dict(scaler="robust", penalty="elasticnet", scoring="roc_auc"),
}

PROTECTED: list[str] = []


def get_scaler(name: str):
    return RobustScaler() if name == "robust" else StandardScaler()


def screen_protected(X, y, names, protected):
    """包装 screen_features_binary，把保护区特征强制加入候选列表。"""
    selected, stats_df = screen_features_binary(X, y, names)
    if protected:
        for nm in protected:
            if nm in names and nm not in selected:
                selected.append(nm)
    return selected, stats_df


def fit_lasso_cfg(X, y, names, cfg, protected=()):
    """L1 或 elastic-net logistic 回归，可配置 scaler 与折内评分准则。"""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    if cfg["penalty"] == "elasticnet":
        lr = LogisticRegressionCV(
            Cs=12,
            cv=inner,
            penalty="elasticnet",
            l1_ratios=[0.5, 0.8, 1.0],
            solver="saga",
            class_weight="balanced",
            scoring=cfg["scoring"],
            tol=1e-3,
            max_iter=3000,
            n_jobs=1,
            random_state=SEED,
            refit=True,
        )
    else:
        lr = LogisticRegressionCV(
            Cs=12,
            cv=inner,
            penalty="l1",
            solver="liblinear",
            class_weight="balanced",
            scoring=cfg["scoring"],
            max_iter=2000,
            random_state=SEED,
            refit=True,
        )
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", get_scaler(cfg["scaler"])),
            ("lasso", lr),
        ]
    )
    pipe.fit(X, y)
    coef = pipe.named_steps["lasso"].coef_[:, : len(names)]
    keep = np.flatnonzero(np.max(np.abs(coef), axis=0) > 1e-7)
    if len(keep) == 0:
        keep = np.argsort(np.max(np.abs(coef), axis=0))[::-1][: min(3, len(names))]
    keep = list(keep)
    if protected:
        for i, nm in enumerate(names):
            if nm in protected and i not in keep:
                keep.append(i)
    keep = sorted(set(keep))
    return pipe, [names[i] for i in keep]


C_GRID_LINEAR = [0.01, 0.1, 1, 10, 100]
SVM_KERNEL = "linear"


def make_svm_cfg(C, cfg, probability=False):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", get_scaler(cfg["scaler"])),
            ("svm", SVC(kernel=SVM_KERNEL, C=C, probability=probability, class_weight="balanced", random_state=SEED)),
        ]
    )


def tune_svm_cfg(X, y, feature_names, cfg, protected=(), fold_transform_fn=None):
    """折内 3-fold balanced accuracy 选 C（linear SVM）；支持折内无泄露特征工程回调。"""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = {C: [] for C in C_GRID_LINEAR}
    for tr, va in inner.split(X, y):
        if fold_transform_fn is not None:
            X_tr_f, X_va_f, f_names = fold_transform_fn(X[tr], X[va], feature_names)
        else:
            X_tr_f, X_va_f, f_names = X[tr], X[va], feature_names
        sel, _ = screen_protected(X_tr_f, y[tr], f_names, protected)
        if not sel:
            sel = f_names[:3]
        idx = [f_names.index(f) for f in sel]
        _, lasso_sel = fit_lasso_cfg(X_tr_f[:, idx], y[tr], sel, cfg, protected)
        if not lasso_sel:
            lasso_sel = sel[:3]
        sv_idx = [sel.index(f) for f in lasso_sel]
        for C in C_GRID_LINEAR:
            m = make_svm_cfg(C, cfg)
            m.fit(X_tr_f[:, idx][:, sv_idx], y[tr])
            scores[C].append(balanced_accuracy_score(y[va], m.predict(X_va_f[:, idx][:, sv_idx])))
    means = {C: float(np.mean(v)) if v else -np.inf for C, v in scores.items()}
    best_C = max(means, key=means.get)
    return {"C": float(best_C)}, means


def feature_composition(features):
    """把特征分为 强度(Energy/TotalEnergy)/其他firstorder/形态学shape/纹理/结构指标。"""
    n_intensity = n_shape = n_texture = n_fo_other = n_struct = 0
    for f in features:
        if re.search(r"firstorder_(TotalEnergy|Energy)(?:_|$)", f):
            n_intensity += 1
        elif "shape_" in f:
            n_shape += 1
        elif re.search(r"_(glcm|glrlm|glszm|gldm|ngtdm)_", f):
            n_texture += 1
        elif "firstorder_" in f:
            n_fo_other += 1
        else:
            n_struct += 1
    return {
        "intensity": n_intensity,
        "shape": n_shape,
        "texture": n_texture,
        "firstorder_other": n_fo_other,
        "structural": n_struct,
    }


def nested_loco_cfg(
    work,
    feature_names,
    X,
    groups,
    y_bin,
    train_idx,
    cfg,
    strategy,
    protected=(),
    fold_transform_fn=None,
):
    """留一队列嵌套 LASSO/elastic-net -> Linear SVM（含折内先验概率校准与可选折内复合分拟合）。"""
    train_groups = groups[train_idx]
    n_splits = len(np.unique(train_groups))
    outer = GroupKFold(n_splits=n_splits)
    oof_rows, fold_rows, sel_rows = [], [], []
    label = work["Label"].to_numpy(int)
    train_set = set(int(i) for i in train_idx)
    out_feature_names = list(feature_names)

    for fold, (tr, te) in enumerate(outer.split(X[train_idx], y_bin, train_groups), 1):
        trr, ter = train_idx[tr], train_idx[te]
        y_tr = y_bin[tr]
        pi_tr = float(np.mean(y_tr == 1))

        best, _ = tune_svm_cfg(X[trr], y_tr, feature_names, cfg, protected, fold_transform_fn=fold_transform_fn)

        test_cohorts = set(groups[ter])
        pred_idx = list(ter)
        if strategy == "B":
            extra = [i for i in range(len(work)) if i not in train_set and groups[i] in test_cohorts]
            pred_idx = pred_idx + extra
        pred_idx = np.array(pred_idx, dtype=int)

        if fold_transform_fn is not None:
            X_tr_f, X_pred_f, f_names = fold_transform_fn(X[trr], X[pred_idx], feature_names)
            out_feature_names = f_names
        else:
            X_tr_f, X_pred_f, f_names = X[trr], X[pred_idx], feature_names

        sel, screen_df = screen_protected(X_tr_f, y_tr, f_names, protected)
        screen_df["outer_fold"] = fold
        idx = [f_names.index(f) for f in sel]
        lasso, lasso_sel = fit_lasso_cfg(X_tr_f[:, idx], y_tr, sel, cfg, protected)
        if not lasso_sel:
            lasso_sel = sel[:3]
        sv_idx = [sel.index(f) for f in lasso_sel]
        sel_rows.extend({"fold": fold, "feature": f} for f in lasso_sel)

        lasso_pred = lasso.predict(X_pred_f[:, idx]).astype(int)
        lasso_score = lasso.decision_function(X_pred_f[:, idx])
        lasso_cal_proba = calibrate_balanced_proba(positive_proba(lasso, X_pred_f[:, idx]), pi_tr)

        svm = make_svm_cfg(best["C"], cfg).fit(X_tr_f[:, idx][:, sv_idx], y_tr)
        svm_pred = svm.predict(X_pred_f[:, idx][:, sv_idx]).astype(int)
        svm_score = svm.decision_function(X_pred_f[:, idx][:, sv_idx])
        svm_bal_p = 1.0 / (1.0 + np.exp(-np.clip(svm_score, -30.0, 30.0)))
        svm_cal_proba = calibrate_balanced_proba(svm_bal_p, pi_tr)

        pos_of = {int(r): i for i, r in enumerate(pred_idx)}
        te_pos = np.array([pos_of[int(r)] for r in ter])
        y_te = y_bin[te]
        lm = binary_metrics(y_te, lasso_pred[te_pos], lasso_score[te_pos], lasso_cal_proba[te_pos])
        sm = binary_metrics(y_te, svm_pred[te_pos], svm_score[te_pos], svm_cal_proba[te_pos])
        for model, met in [("LASSO", lm), ("SVM", sm)]:
            fold_rows.append(
                {
                    "fold": fold,
                    "test_cohort": ";".join(sorted(test_cohorts)),
                    "model": model,
                    "train_prevalence": pi_tr,
                    "best_params": json.dumps(best),
                    "n_screened": len(sel),
                    "n_lasso_selected": len(lasso_sel),
                    "comp": json.dumps(feature_composition(lasso_sel)),
                    **met,
                }
            )
        for i, row_i in enumerate(pred_idx):
            oof_rows.append(
                {
                    "row_index": int(row_i),
                    "PatientID": str(work.iloc[row_i]["PatientID"]),
                    "cohort": groups[row_i],
                    "Label": int(label[row_i]),
                    "in_train": bool(int(row_i) in train_set),
                    "lasso_pred": int(lasso_pred[i]),
                    "svm_pred": int(svm_pred[i]),
                    "lasso_score": float(lasso_score[i]),
                    "svm_score": float(svm_score[i]),
                    "lasso_proba": float(lasso_cal_proba[i]),
                    "svm_proba": float(svm_cal_proba[i]),
                }
            )

    oof = pd.DataFrame(oof_rows).sort_values("row_index").reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows)
    sf = pd.DataFrame({"feature": out_feature_names})
    counts = Counter(r["feature"] for r in sel_rows)
    sf["frequency"] = sf["feature"].map(counts).fillna(0).astype(int)
    sf["selection_rate"] = sf["frequency"] / n_splits
    sf.sort_values(["frequency", "feature"], ascending=[False, True], inplace=True)
    return oof, fold_df, sf


def summarize_oof_by_cohort(oof: pd.DataFrame, strategy: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if strategy == "A":
        oof_use = oof
        y_eval = (oof_use["Label"].to_numpy(int) >= 1).astype(int)
    else:
        oof_use = oof[oof["in_train"]].reset_index(drop=True)
        y_eval = (oof_use["Label"].to_numpy(int) == 2).astype(int)
    cohs = oof_use["cohort"].to_numpy(str)
    l_sum, l_per = cohort_aware_oof_metrics(
        y_eval, cohs, oof_use["lasso_pred"].to_numpy(int), oof_use["lasso_score"].to_numpy(float), oof_use["lasso_proba"].to_numpy(float), "LASSO"
    )
    s_sum, s_per = cohort_aware_oof_metrics(
        y_eval, cohs, oof_use["svm_pred"].to_numpy(int), oof_use["svm_score"].to_numpy(float), oof_use["svm_proba"].to_numpy(float), "SVM"
    )
    return pd.DataFrame([l_sum, s_sum]), pd.concat([l_per, s_per], ignore_index=True)


def run_one(cfg_name, cfg, strategy, protected=(), pure_copd: bool = True, exclude_energy: bool = True):
    work, feature_names, _, _ = load_frame(pure_copd=pure_copd, exclude_energy=exclude_energy)
    X = work[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    groups = work["cohort"].to_numpy(str)
    label = work["Label"].to_numpy(int)
    if strategy == "A":
        y_bin = (label >= 1).astype(int)
        train_idx = np.arange(len(work))
    else:
        train_idx = np.flatnonzero(np.isin(label, [0, 2]))
        y_bin = (label[train_idx] == 2).astype(int)
    oof, fold_df, sf = nested_loco_cfg(work, feature_names, X, groups, y_bin, train_idx, cfg, strategy, protected)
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
    ap.add_argument("--configs", default="old_std_l1,robust_l1,robust_enet_auc")
    ap.add_argument("--strategies", default="A,B")
    ap.add_argument("--protected", default="", help="逗号分隔的保护区特征名（如 Pi10），强制进候选并保留")
    ap.add_argument("--tag", default="", help="输出子目录名")
    ap.add_argument("--include-asthma", action="store_true", help="Include 2026-04 asthma cohort (per-cohort comparison only)")
    ap.add_argument("--keep-energy", action="store_true", help="Keep firstorder_Energy / TotalEnergy features (legacy audit only)")
    args = ap.parse_args()

    pure_copd = not args.include_asthma
    exclude_energy = not args.keep_energy
    protected = tuple(p.strip() for p in args.protected.split(",") if p.strip())
    global PROTECTED, OUT
    PROTECTED = list(protected)
    suffix = "_pure_copd" if pure_copd else "_all_cohorts_cal"
    if args.tag:
        OUT = BASE_OUT / args.tag
    elif protected:
        OUT = BASE_OUT / f"optimize_lasso_svm_{'_'.join(protected)}{suffix}"
    else:
        OUT = BASE_OUT / f"optimize_lasso_svm{suffix}"

    cfg_list = [c.strip() for c in args.configs.split(",") if c.strip() in CONFIGS]
    strat_list = [s.strip().upper() for s in args.strategies.split(",") if s.strip().upper() in ("A", "B")]
    OUT.mkdir(parents=True, exist_ok=True)
    res_csv = OUT / "config_results.csv"
    done = set()
    if res_csv.exists():
        try:
            done = set((str(r["config"]), str(r["strategy"])) for _, r in pd.read_csv(res_csv).iterrows())
            print("[cache] done:", done)
        except Exception:
            pass

    for cn in cfg_list:
        for st in strat_list:
            if (cn, st) in done:
                continue
            print(f"=== config={cn} strategy={st} pure_copd={pure_copd} protected={protected} ===", flush=True)
            r = run_one(cn, CONFIGS[cn], st, protected, pure_copd=pure_copd, exclude_energy=exclude_energy)
            sub = OUT / f"{cn}"
            sub.mkdir(exist_ok=True)
            r["pooled"].assign(config=cn, strategy=st).to_csv(sub / f"pooled_{st}.csv", index=False)
            r["per_cohort"].assign(config=cn, strategy=st).to_csv(sub / f"per_cohort_{st}.csv", index=False)
            r["fold_df"].assign(config=cn, strategy=st).to_csv(sub / f"fold_{st}.csv", index=False)
            r["sf"].assign(config=cn, strategy=st).to_csv(sub / f"selection_{st}.csv", index=False)
            r["oof"].assign(config=cn, strategy=st).to_csv(sub / f"oof_{st}.csv", index=False)

            row = {"config": cn, "strategy": st, "pure_copd": pure_copd}
            for _, m in r["pooled"].iterrows():
                row[f"{m['model']}_macro_cohort_auc"] = m["macro_cohort_auc"]
                row[f"{m['model']}_weighted_cohort_auc"] = m["weighted_cohort_auc"]
                row[f"{m['model']}_calibrated_oof_auc"] = m["calibrated_oof_auc"]
                row[f"{m['model']}_brier"] = m["brier_calibrated"]
                row[f"{m['model']}_balacc"] = m["balanced_accuracy"]
                row[f"{m['model']}_legacy_pooled_auc"] = m["legacy_uncalibrated_pooled_auc"]
            row.update({f"n_sel_{k}": v for k, v in r["comp"].items()})
            row["n_selected"] = len(r["sel_final"])
            pr = pd.DataFrame([row])
            if res_csv.exists():
                pr.to_csv(res_csv, mode="a", header=False, index=False)
            else:
                pr.to_csv(res_csv, index=False)
            print(
                f"  done: LASSO macro_cohort_auc={row.get('LASSO_macro_cohort_auc', float('nan')):.4f} "
                f"SVM macro_cohort_auc={row.get('SVM_macro_cohort_auc', float('nan')):.4f} "
                f"n_selected={row['n_selected']} comp={r['comp']}",
                flush=True,
            )
    if res_csv.exists():
        build_report(res_csv)


def build_report(res_csv: Path):
    df = pd.read_csv(res_csv)
    html_lines = [
        "<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'>",
        "<title>纯 COPD / 按队列校准特征选择优化对比</title>",
        "<style>body{font-family:'Microsoft YaHei',Arial;margin:24px;color:#222}h1{font-size:22px}"
        "h2{font-size:17px;border-bottom:2px solid #bbb;padding-bottom:4px;margin-top:30px}"
        "table{border-collapse:collapse;font-size:13px;margin:10px 0}th,td{border:1px solid #ccc;padding:5px 8px}"
        "th{background:#f0f0f0}.note{color:#555;font-size:13px}</style></head><body>",
        "<h1>LASSO / Elastic-Net 特征选择优化对比（纯 COPD 队列 & 按队列校准评估）</h1>",
        "<p class='note'>主指标为各测试队列独立计算后平均的 <code>macro_cohort_auc</code> 与 <code>weighted_cohort_auc</code>，已剔除 2026-04 哮喘混杂与 Energy 体积混杂。</p>",
    ]
    for st in ["A", "B"]:
        sub = df[df["strategy"] == st]
        if sub.empty:
            continue
        html_lines.append(f"<h2>Strategy {st}</h2>")
        html_lines.append(sub.to_html(index=False, border=0, classes="", float_format=lambda x: f"{x:.4f}"))
    html_lines.append("</body></html>")
    out_html = OUT / "optimize_lasso_svm_report.html"
    out_html.write_text("\n".join(html_lines), encoding="utf-8")
    print("report =", out_html)


if __name__ == "__main__":
    main()
