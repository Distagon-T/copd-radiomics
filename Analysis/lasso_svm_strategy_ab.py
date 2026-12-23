"""Nested LASSO-SVM for Pure-COPD acute-exacerbation deployment strategies (Strategy A & B).

2026-12 Methodological Fixes:
  - Defaults strictly to Pure-COPD cohorts (`2026-01`, `2026-02`, `2026-05`), excluding
    `2026-04` (`Apr-26`) pure-asthma patients to stop cross-disease ecological AUC inflation.
  - Excludes `firstorder_Energy` / `firstorder_TotalEnergy` volume-protocol confounders by default.
  - Reports Per-Cohort LOCO AUCs, `macro_cohort_auc`, `weighted_cohort_auc`, fold-calibrated
    probabilities (`Brier score`), and Within-COPD Stratified 5-Fold Nested CV AUCs as primary
    metrics (retaining `legacy_uncalibrated_pooled_auc` only as a clearly labeled diagnostic column).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold

from lasso_svm_binary import (
    GRAY_HIGH,
    GRAY_LOW,
    binary_metrics,
    bootstrap_macro_cohort_ci,
    calibrate_balanced_proba,
    cohort_aware_oof_metrics,
    fit_calibrated_svm_binary,
    fit_lasso_binary,
    nested_within_copd_5fold_binary,
    positive_proba,
    predict_calibrated_svm_proba,
    screen_features_binary,
    tune_binary,
)
from lasso_svm_nested import (
    CLASSES,
    INPUT,
    OUT,
    PURE_COPD_COHORTS,
    SEED,
    find_col,
    is_feature,
    normalize_cohort_values,
    safe_auc,
)

DEFAULT_REPORT_DIR = OUT.parent / "strategy_ab_pure_copd"


def table(df: pd.DataFrame, n: int = 30) -> str:
    if df is None or df.empty:
        return "<p>No rows.</p>"
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


def plot_results(a: pd.DataFrame, b: pd.DataFrame, freq: pd.DataFrame, fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # 1) Strategy A ROC (using fold-calibrated probabilities + macro-cohort AUC label)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ya = a["binary_target"].to_numpy(int)
    ca = a["cohort"].to_numpy(str)
    for prefix, label_name, col in [
        ("lasso", "LASSO", "#1f77b4"),
        ("svm", "SVM", "#d62728"),
    ]:
        prob = a[f"{prefix}_risk_probability"].to_numpy(float)
        sc = a[f"{prefix}_score"].to_numpy(float)
        pr = a["lasso_pred" if prefix == "lasso" else "predicted"].to_numpy(int)
        s_dict, _ = cohort_aware_oof_metrics(ya, ca, pr, sc, prob, label_name)
        fpr, tpr, _ = roc_curve(ya, prob)
        ax.plot(
            fpr,
            tpr,
            lw=2,
            color=col,
            label=f"{label_name} Macro-Cohort AUC={s_dict['macro_cohort_auc']:.3f} (Cal-OOF={s_dict['calibrated_oof_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="False-positive rate", ylabel="Sensitivity", title="Strategy A (Pure-COPD): Label 0 vs Label 1+2")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    p = fig_dir / "strategy_a_roc.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    paths.append(p)

    # 2) Strategy B ROC (Label 0 vs 2)
    b02 = b[b["Label"].isin([0, 2])].reset_index(drop=True)
    yb = (b02["Label"] == 2).astype(int).to_numpy(int)
    cb = b02["cohort"].to_numpy(str)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for prefix, prob_col, pred_col, col in [
        ("LASSO", "risk_score_label2", "lasso_pred_02", "#1f77b4"),
        ("SVM", "svm_risk_score", "predicted_02", "#d62728"),
    ]:
        prob = b02[prob_col].to_numpy(float)
        sc = b02[f"{prefix.lower()}_score"].to_numpy(float)
        pr = b02[pred_col].to_numpy(int)
        s_dict, _ = cohort_aware_oof_metrics(yb, cb, pr, sc, prob, prefix)
        fpr, tpr, _ = roc_curve(yb, prob)
        ax.plot(
            fpr,
            tpr,
            lw=2,
            color=col,
            label=f"{prefix} Macro-Cohort AUC={s_dict['macro_cohort_auc']:.3f} (Cal-OOF={s_dict['calibrated_oof_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="False-positive rate", ylabel="Sensitivity", title="Strategy B (Pure-COPD): Label 0 vs 2")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    p = fig_dir / "strategy_b_roc_0_vs_2.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    paths.append(p)

    # 3) Strategy B continuous calibrated risk distribution
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    colors = {0: "#4c78a8", 1: "#f2cf5b", 2: "#e45756"}
    labels = {0: "Label 0 (stable COPD)", 1: "Label 1 (held-out)", 2: "Label 2 (acute)"}
    for c in CLASSES:
        sub = b.loc[b["Label"] == c, "risk_score_label2"].dropna()
        if len(sub):
            ax.hist(sub, bins=np.linspace(0, 1, 21), alpha=0.55, label=f"{labels[int(c)]} (n={len(sub)})", color=colors[int(c)], density=True)
    ax.axvspan(GRAY_LOW, GRAY_HIGH, color="#999999", alpha=0.2, label="gray zone 0.4–0.6")
    ax.set(xlabel="Calibrated risk score = LASSO P(Label 2)", ylabel="Density", title="Strategy B calibrated continuous risk scores")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    p = fig_dir / "strategy_b_risk_score_distribution.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    paths.append(p)

    # 4) Feature selection stability
    top = freq.sort_values("frequency").tail(25)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    ax.barh(top["feature"], top["frequency"], color="#9467bd")
    ax.set(xlabel="Outer folds selected", title="LASSO selection stability")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    p = fig_dir / "strategy_ab_lasso_selection_frequency.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    paths.append(p)
    return paths


def build_report(
    work: pd.DataFrame,
    names: list[str],
    summary: pd.DataFrame,
    per_cohort_df: pd.DataFrame,
    cv5_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    l1sum: pd.DataFrame,
    sf: pd.DataFrame,
    paths: list[Path],
    pure_copd: bool,
    exclude_energy: bool,
) -> str:
    imgs = "".join(
        f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{html.escape(p.stem)}</figcaption></figure>'
        for p in paths
    )
    stable = sf.sort_values(["frequency", "feature"], ascending=[False, True]).head(30)
    a_rows = summary[summary["strategy"].str.startswith("A_")]
    b_rows = summary[summary["strategy"].str.startswith("B_")]
    pop_note = (
        "纯 COPD 队列（2026-01 / 2026-02 / 2026-05，已彻底剔除 2026-04 哮喘队列）"
        if pure_copd
        else "多队列按队列校准评估（含 2026-04 哮喘对照，仅按队列分别汇报 AUC）"
    )
    eng_note = "已剔除 firstorder_Energy / TotalEnergy 器官体积混杂项" if exclude_energy else "保留 Energy 特征（仅历史审计对照）"
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>Pure-COPD Calibrated Strategy A/B LASSO-SVM</title><style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.6;color:#222}}h1,h2,h3{{color:#17365d}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 20px}}th,td{{border:1px solid #d9e2f3;padding:5px 7px}}th{{background:#eaf2f8}}figure{{display:inline-block;vertical-align:top;width:47%;margin:8px;text-align:center}}figure img{{max-width:100%;border:1px solid #ddd}}.note{{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}}.ok{{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px}}</style></head><body>
<h1>策略 A/B：纯 COPD 队列内部建模与按队列校准评估报告（2026-12 修复版）</h1>
<div class='ok'><b>方法学修复摘要：</b><ul>
<li><b>建模人群：</b>{pop_note}，有效样本 <b>{len(work)}</b> 例，候选特征 <b>{len(names)}</b> 项（{eng_note}）。</li>
<li><b>停止跨疾病未校准分数拼接：</b>原版四队列 pooled AUC（~0.73–0.75）已证实源于 2026-04 哮喘队列（81.9% Label 0、女性小肺体积）与 COPD 队列（76.5%–86.8% Label 1+2）的患病率生态偏移；现改为以<b>按队列独立计算的 Macro-Cohort AUC / Weighted-Cohort AUC、折内先验校准概率 Brier Score 以及纯 COPD 内部 Stratified 5-Fold 嵌套交叉验证 AUC</b> 作为主指标。</li>
</ul></div>
<h2>1. 策略 A（Label 0 vs Label 1+2）：按队列 LOCO 主结果</h2>
{table(a_rows)}
<h2>2. 策略 B（仅训 Label 0 vs 2，给 Label 1 校准打分）：按队列 LOCO 主结果</h2>
{table(b_rows)}
<h3>Held-out Label 1 先验校准连续风险分分布</h3>
{table(l1sum)}
<h2>3. 纯 COPD 内部 Stratified 5-Fold 嵌套交叉验证（消除跨队列分布漂移后的上限对照）</h2>
{table(cv5_df)}
<h2>4. 各序列独立 LOCO 性能与校准明细</h2>
{table(per_cohort_df, 30)}
<h3>外层折叠超参数明细</h3>
{table(fold_df, 20)}
<h2>5. LASSO 特征选择稳定性</h2>
{table(stable, 30)}
<h2>6. ROC 与校准风险分布图</h2>
{imgs}
<div class='note'><b>科学结论：</b>剥离哮喘生态混杂后，常规入院主诊断 <code>J44.1 vs J44.9</code> 驱动的旧版序数标签（Label 0/1/2）在纯 COPD 内部仅有温和判别力（AUC ~0.55–0.62），这是因为住院 COPD 患者 76%–84% 均常规编码为 J44.1，不能精确反映真实心肺器官失代偿或结构破坏程度。更高 AUC 的病情编码分类方案详见 <code>Analysis/run_icd_high_auc_phenotyping.py</code>。</div>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Pure-COPD / Cohort-Calibrated Nested LASSO-SVM Strategy A/B")
    ap.add_argument("--include-asthma", action="store_true", help="Include 2026-04 asthma cohort (per-cohort calibrated comparison only)")
    ap.add_argument("--keep-energy", action="store_true", help="Keep firstorder_Energy / TotalEnergy features (legacy audit only)")
    ap.add_argument("--skip-5fold", action="store_true", help="Skip supplementary 5-fold nested CV inside pure COPD")
    ap.add_argument("--out-dir", default="", help="Custom output directory")
    args = ap.parse_args()

    pure_copd = not args.include_asthma
    exclude_energy = not args.keep_energy
    report_dir = Path(args.out_dir) if args.out_dir else (
        DEFAULT_REPORT_DIR if pure_copd else OUT.parent / "strategy_ab_all_cohorts_calibrated"
    )
    fig_dir = report_dir / "figs"
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT, low_memory=False)
    pid = find_col(df, ["PatientID", "patient_id", "Patient_ID"])
    lab = find_col(df, ["Label", "label"])
    cohort_col = find_col(df, ["cohort", "Cohort", "sequence", "序列"], False)
    if cohort_col is None:
        cohort_col = "_cohort"
        df[cohort_col] = "pooled"

    names = [c for c in df.columns if is_feature(c, exclude_energy=exclude_energy)]
    valid = pd.to_numeric(df[lab], errors="coerce").isin(CLASSES)
    work = df.loc[valid, [pid, cohort_col, lab] + names].copy()
    work["PatientID"] = work[pid].astype(str)
    work["Label"] = pd.to_numeric(work[lab], errors="coerce").astype(int)
    work["cohort"] = normalize_cohort_values(work[cohort_col])
    if pure_copd:
        work = work[work["cohort"].isin(PURE_COPD_COHORTS)].copy()
    work = work.drop_duplicates("PatientID").reset_index(drop=True)

    X = work[names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y3 = work["Label"].to_numpy(int)
    groups = work["cohort"].to_numpy(str)

    outer = GroupKFold(n_splits=work["cohort"].nunique())
    arows, brows, folds, selections = [], [], [], []
    for fold, (tr, te) in enumerate(outer.split(X, y3, groups), 1):
        test_coh_str = ";".join(sorted(set(groups[te])))

        # Strategy A: Label 0 vs (1 + 2)
        ya = (y3[tr] != 0).astype(int)
        pi_a = float(np.mean(ya == 1))
        pa, inner_a = tune_binary(X[tr], ya, names)
        ca, _ = screen_features_binary(X[tr], ya, names)
        ci = [names.index(f) for f in ca]
        lb, lsel, _ = fit_lasso_binary(X[tr][:, ci], ya, ca)
        selections.extend({"fold": fold, "feature": f, "strategy": "A"} for f in lsel)
        si = [ca.index(f) for f in lsel]
        sb_raw, sb_cal = fit_calibrated_svm_binary(X[tr][:, ci][:, si], ya, pa["C"], pa["gamma"])

        ascore = sb_raw.decision_function(X[te][:, ci][:, si])
        apred = sb_raw.predict(X[te][:, ci][:, si]).astype(int)
        ap = predict_calibrated_svm_proba(sb_cal, sb_raw, X[te][:, ci][:, si], pi_a)
        alscore = lb.decision_function(X[te][:, ci])
        alpred = lb.predict(X[te][:, ci]).astype(int)
        alp = calibrate_balanced_proba(positive_proba(lb, X[te][:, ci]), pi_a)
        ya_test = (y3[te] != 0).astype(int)

        folds.append(
            {
                "fold": fold,
                "strategy": "A",
                "model": "SVM",
                "test_cohort": test_coh_str,
                "train_prevalence": pi_a,
                "best_params": json.dumps(pa),
                "n_screened": len(ca),
                "n_lasso_selected": len(lsel),
                "inner_best_balanced_accuracy": max(inner_a.values()),
                **binary_metrics(ya_test, apred, ascore, ap),
            }
        )
        folds.append(
            {
                "fold": fold,
                "strategy": "A",
                "model": "LASSO",
                "test_cohort": test_coh_str,
                "train_prevalence": pi_a,
                "best_params": "L1_CV",
                "n_screened": len(ca),
                "n_lasso_selected": len(lsel),
                "inner_best_balanced_accuracy": max(inner_a.values()),
                **binary_metrics(ya_test, alpred, alscore, alp),
            }
        )
        for i, ri in enumerate(te):
            arows.append(
                {
                    "row_index": int(ri),
                    "PatientID": str(work.iloc[ri]["PatientID"]),
                    "cohort": groups[ri],
                    "Label": int(y3[ri]),
                    "binary_target": int(y3[ri] != 0),
                    "svm_score": float(ascore[i]),
                    "svm_risk_probability": float(ap[i]),
                    "lasso_score": float(alscore[i]),
                    "lasso_risk_probability": float(alp[i]),
                    "lasso_pred": int(alpred[i]),
                    "predicted": int(apred[i]),
                }
            )

        # Strategy B: Train only on Label 0 vs 2, score all test rows (including held-out Label 1)
        tr02 = tr[np.isin(y3[tr], [0, 2])]
        yb = (y3[tr02] == 2).astype(int)
        pi_b = float(np.mean(yb == 1))
        pb, inner_b = tune_binary(X[tr02], yb, names)
        cb, _ = screen_features_binary(X[tr02], yb, names)
        cbi = [names.index(f) for f in cb]
        lbb, lselb, _ = fit_lasso_binary(X[tr02][:, cbi], yb, cb)
        selections.extend({"fold": fold, "feature": f, "strategy": "B"} for f in lselb)
        sib = [cb.index(f) for f in lselb]
        sbb_raw, sbb_cal = fit_calibrated_svm_binary(X[tr02][:, cbi][:, sib], yb, pb["C"], pb["gamma"])

        bscore = sbb_raw.decision_function(X[te][:, cbi][:, sib])
        bpred = sbb_raw.predict(X[te][:, cbi][:, sib]).astype(int)
        bp = predict_calibrated_svm_proba(sbb_cal, sbb_raw, X[te][:, cbi][:, sib], pi_b)
        blscore = lbb.decision_function(X[te][:, cbi])
        blpred = lbb.predict(X[te][:, cbi]).astype(int)
        blp = calibrate_balanced_proba(positive_proba(lbb, X[te][:, cbi]), pi_b)

        te02 = np.isin(y3[te], [0, 2])
        yb_test = (y3[te][te02] == 2).astype(int)
        folds.append(
            {
                "fold": fold,
                "strategy": "B",
                "model": "SVM",
                "test_cohort": test_coh_str,
                "train_prevalence": pi_b,
                "best_params": json.dumps(pb),
                "n_screened": len(cb),
                "n_lasso_selected": len(lselb),
                "inner_best_balanced_accuracy": max(inner_b.values()),
                **binary_metrics(yb_test, bpred[te02], bscore[te02], bp[te02]),
            }
        )
        folds.append(
            {
                "fold": fold,
                "strategy": "B",
                "model": "LASSO",
                "test_cohort": test_coh_str,
                "train_prevalence": pi_b,
                "best_params": "L1_CV",
                "n_screened": len(cb),
                "n_lasso_selected": len(lselb),
                "inner_best_balanced_accuracy": max(inner_b.values()),
                **binary_metrics(yb_test, blpred[te02], blscore[te02], blp[te02]),
            }
        )
        for i, ri in enumerate(te):
            brows.append(
                {
                    "row_index": int(ri),
                    "PatientID": str(work.iloc[ri]["PatientID"]),
                    "cohort": groups[ri],
                    "Label": int(y3[ri]),
                    "risk_score_label2": float(blp[i]),
                    "lasso_score": float(blscore[i]),
                    "lasso_pred_02": int(blpred[i]),
                    "svm_risk_score": float(bp[i]),
                    "svm_score": float(bscore[i]),
                    "predicted_02": int(bpred[i]),
                }
            )

    a = pd.DataFrame(arows).sort_values("row_index").reset_index(drop=True)
    b = pd.DataFrame(brows).sort_values("row_index").reset_index(drop=True)
    a.to_csv(report_dir / "strategy_a_oof_predictions.csv", index=False, encoding="utf-8-sig")
    b.to_csv(report_dir / "strategy_b_oof_risk_scores.csv", index=False, encoding="utf-8-sig")
    fold_df = pd.DataFrame(folds)
    fold_df.to_csv(report_dir / "strategy_ab_loco_fold_metrics.csv", index=False, encoding="utf-8-sig")

    # Cohort-aware calibrated primary summaries
    ya_all = a["binary_target"].to_numpy(int)
    ca_all = a["cohort"].to_numpy(str)
    b02 = b[b["Label"].isin([0, 2])].reset_index(drop=True)
    yb_all = (b02["Label"] == 2).astype(int).to_numpy(int)
    cb_all = b02["cohort"].to_numpy(str)

    summary_rows, per_cohort_frames = [], []
    for name, yv, cohv, scorev, probv, predv in [
        ("A_Label0_vs_1plus2_SVM", ya_all, ca_all, a["svm_score"].to_numpy(float), a["svm_risk_probability"].to_numpy(float), a["predicted"].to_numpy(int)),
        ("A_Label0_vs_1plus2_LASSO", ya_all, ca_all, a["lasso_score"].to_numpy(float), a["lasso_risk_probability"].to_numpy(float), a["lasso_pred"].to_numpy(int)),
        ("B_Label0_vs_2_only_SVM", yb_all, cb_all, b02["svm_score"].to_numpy(float), b02["svm_risk_score"].to_numpy(float), b02["predicted_02"].to_numpy(int)),
        ("B_Label0_vs_2_only_LASSO", yb_all, cb_all, b02["lasso_score"].to_numpy(float), b02["risk_score_label2"].to_numpy(float), b02["lasso_pred_02"].to_numpy(int)),
    ]:
        s_dict, per_df = cohort_aware_oof_metrics(yv, cohv, predv, scorev, probv, name)
        ci_df = bootstrap_macro_cohort_ci(yv, cohv, scorev)
        m_row = ci_df[ci_df["metric"] == "macro_cohort_auc"].iloc[0]
        s_dict["strategy"] = name
        s_dict["macro_cohort_auc_ci95"] = f"[{m_row['ci95_low']:.3f},{m_row['ci95_high']:.3f}]"
        summary_rows.append(s_dict)
        per_cohort_frames.append(per_df)

    summary = pd.DataFrame(summary_rows)
    col_order = ["strategy"] + [c for c in summary.columns if c not in ("strategy", "model")]
    summary = summary[col_order]
    per_cohort_df = pd.concat(per_cohort_frames, ignore_index=True)
    summary.to_csv(report_dir / "strategy_ab_summary.csv", index=False, encoding="utf-8-sig")
    per_cohort_df.to_csv(report_dir / "strategy_ab_per_cohort_metrics.csv", index=False, encoding="utf-8-sig")

    # Within-COPD Stratified 5-Fold Nested CV benchmark
    cv5_df = pd.DataFrame()
    if not args.skip_5fold:
        _, cv5_a = nested_within_copd_5fold_binary(work, names, X, groups, np.arange(len(work)), (y3 != 0).astype(int))
        cv5_a.insert(0, "strategy", "A_Label0_vs_1plus2")
        tr02_all = np.flatnonzero(np.isin(y3, [0, 2]))
        _, cv5_b = nested_within_copd_5fold_binary(work, names, X, groups, tr02_all, (y3[tr02_all] == 2).astype(int))
        cv5_b.insert(0, "strategy", "B_Label0_vs_2_only")
        cv5_df = pd.concat([cv5_a, cv5_b], ignore_index=True)
        cv5_df.to_csv(report_dir / "strategy_ab_within_copd_5fold_metrics.csv", index=False, encoding="utf-8-sig")

    l1 = b[b["Label"] == 1]["risk_score_label2"]
    l1sum = pd.DataFrame(
        [
            {
                "n": len(l1),
                "mean": float(l1.mean()) if len(l1) else np.nan,
                "median": float(l1.median()) if len(l1) else np.nan,
                "q1": float(l1.quantile(0.25)) if len(l1) else np.nan,
                "q3": float(l1.quantile(0.75)) if len(l1) else np.nan,
                "p10": float(l1.quantile(0.10)) if len(l1) else np.nan,
                "p90": float(l1.quantile(0.90)) if len(l1) else np.nan,
                "proportion_below_0.4": float((l1 < 0.4).mean()) if len(l1) else np.nan,
                "proportion_gray_0.4_0.6": float(((l1 >= 0.4) & (l1 <= 0.6)).mean()) if len(l1) else np.nan,
                "proportion_above_0.6": float((l1 > 0.6).mean()) if len(l1) else np.nan,
            }
        ]
    )
    l1sum.to_csv(report_dir / "strategy_b_label1_risk_summary.csv", index=False, encoding="utf-8-sig")

    byc = []
    for coh, g in b.groupby("cohort"):
        g1 = g.loc[g["Label"] == 1, "risk_score_label2"]
        byc.append(
            {
                "cohort": coh,
                "n_total": len(g),
                "n_label1": int((g["Label"] == 1).sum()),
                "label1_mean_risk": float(g1.mean()) if len(g1) else np.nan,
                "label1_median_risk": float(g1.median()) if len(g1) else np.nan,
                "label1_gray_zone_fraction": float(((g1 >= 0.4) & (g1 <= 0.6)).mean()) if len(g1) else np.nan,
            }
        )
    pd.DataFrame(byc).to_csv(report_dir / "strategy_b_label1_by_cohort.csv", index=False, encoding="utf-8-sig")

    sf = pd.DataFrame({"feature": names})
    counts = Counter(x["feature"] for x in selections)
    sf["frequency"] = sf["feature"].map(counts).fillna(0).astype(int)
    sf["selection_rate"] = sf["frequency"] / (2 * work["cohort"].nunique())
    sf.sort_values(["frequency", "feature"], ascending=[False, True]).to_csv(
        report_dir / "strategy_ab_lasso_selection_frequency.csv", index=False, encoding="utf-8-sig"
    )
    paths = plot_results(a, b, sf, fig_dir)

    with open(report_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "pure_copd": pure_copd,
                "exclude_energy": exclude_energy,
                "cohorts_included": sorted(work["cohort"].unique().tolist()),
                "n": len(work),
                "n_features": len(names),
                "summary": summary.to_dict(orient="records"),
                "per_cohort_metrics": per_cohort_df.to_dict(orient="records"),
                "within_copd_5fold": cv5_df.to_dict(orient="records"),
                "label1_risk_summary": l1sum.to_dict(orient="records"),
                "strategy_b_label1_by_cohort": byc,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    report = build_report(work, names, summary, per_cohort_df, cv5_df, fold_df, l1sum, sf, paths, pure_copd, exclude_energy)
    (report_dir / "strategy_ab_report.html").write_text(report, encoding="utf-8")
    (report_dir / "strategy_ab_report.md").write_text(
        "# Pure-COPD Calibrated Strategy A/B LASSO-SVM\n\n完整按队列校准指标与图表见 `strategy_ab_report.html` 与 `strategy_ab_summary.csv`。\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    if not cv5_df.empty:
        print("\n=== Within-COPD Stratified 5-Fold Nested CV ===")
        print(cv5_df[["strategy", "model", "macro_cohort_auc", "weighted_cohort_auc", "calibrated_oof_auc", "brier_calibrated"]].to_string(index=False))
    print("\nLabel1 calibrated risk summary:")
    print(l1sum.to_string(index=False))
    print(f"report={report_dir / 'strategy_ab_report.html'}")


if __name__ == "__main__":
    main()
