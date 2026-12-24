"""Paired nested-CV incremental-value analysis for cohort848 one-year events.

Uses the prespecified clinical and CT phenotype blocks from
cohort848_ct_phenotype_incremental.py. Outcomes are y_resp, y_cardio, and their
one-year union. Writes a standalone report and machine-readable artifacts.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV

import cohort848_ct_phenotype_incremental as source
import cohort848_dual_branch_loader as db_loader


OUT = Path(__file__).resolve().parent / "cohort848_one_year_incremental"
SEED = 848202612
N_BOOT = 2000
TARGET_LABELS = {
    "y_resp": "1年呼吸事件",
    "y_cardio": "1年心血管事件",
    "cp_365": "1年心肺事件并集",
}
FEATURE_BLOCKS = {
    "Clinical": source.FEATURE_SETS["Clinical"],
    "CT_all": source.FEATURE_SETS["CT_all"],
    "Clinical+CT": source.FEATURE_SETS["Clinical+CT"],
}
MODEL_KEYS = ["lasso_logistic", "linear_svm"]


def paired_auc(y, reference, candidate, seed):
    y = np.asarray(y, dtype=int)
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    delta, p = source.delong_paired(y, reference, candidate)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    vals = np.empty(N_BOOT)
    for b in range(N_BOOT):
        ix = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        vals[b] = roc_auc_score(y[ix], candidate[ix]) - roc_auc_score(y[ix], reference[ix])
    return {
        "delta_auc_candidate_minus_reference": float(delta),
        "delta_auc_low": float(np.quantile(vals, .025)),
        "delta_auc_high": float(np.quantile(vals, .975)),
        "delong_p_unadjusted": float(p),
    }


def run_nested(data, targets, groups):
    oof_rows, fold_rows = [], []
    feature_names = list(FEATURE_BLOCKS)
    for target_i, (target, y) in enumerate(targets.items()):
        y = np.asarray(y, dtype=int)
        outer = source.make_splits(y, groups, source.N_OUTER, SEED + target_i * 101)
        print(f"[nested CV] {TARGET_LABELS[target]}: {int(y.sum())}/{len(y)} events", flush=True)
        for fold, (train, test) in enumerate(outer, start=1):
            inner = source.make_splits(y[train], groups[train], source.N_INNER,
                                       SEED + target_i * 101 + fold * 31)
            for model_i, model_key in enumerate(MODEL_KEYS):
                for set_i, set_name in enumerate(feature_names):
                    estimator, grid = source.pipeline_and_grid(model_key)
                    search = GridSearchCV(estimator, grid, scoring="roc_auc", cv=inner,
                                          refit=True, n_jobs=1, error_score="raise")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        search.fit(data.iloc[train][FEATURE_BLOCKS[set_name]], y[train])
                    score = source.model_score(search.best_estimator_, model_key,
                                               data.iloc[test][FEATURE_BLOCKS[set_name]])
                    fold_auc = float(roc_auc_score(y[test], score))
                    fold_rows.append({
                        "target": target, "target_name": TARGET_LABELS[target], "fold": fold,
                        "model": model_key, "feature_set": set_name,
                        "n_train": int(len(train)), "n_test": int(len(test)),
                        "events_test": int(y[test].sum()), "auc_test": fold_auc,
                        "inner_best_auc": float(search.best_score_),
                        "best_params": json.dumps(search.best_params_),
                    })
                    for row_i, value in zip(test, score):
                        oof_rows.append({
                            "patient_index": int(row_i + 1), "cohort": str(groups[row_i]),
                            "target": target, "target_name": TARGET_LABELS[target],
                            "y": int(y[row_i]), "model": model_key,
                            "feature_set": set_name, "score": float(value),
                            "is_probability": model_key == "lasso_logistic",
                        })
    return pd.DataFrame(oof_rows), pd.DataFrame(fold_rows)


def run_may_feb(data, targets, groups):
    train = np.flatnonzero(groups == "2026-05")
    test = np.flatnonzero(groups == "2026-02")
    if not len(train) or not len(test):
        raise ValueError(f"Expected 2026-05/2026-02 source groups, got {pd.Series(groups).value_counts().to_dict()}")
    rows, pred_rows = [], []
    for target_i, (target, y) in enumerate(targets.items()):
        y = np.asarray(y, dtype=int)
        inner = source.make_splits(y[train], None, source.N_INNER, SEED + 9000 + target_i)
        for model_i, model_key in enumerate(MODEL_KEYS):
            for set_i, (set_name, features) in enumerate(FEATURE_BLOCKS.items()):
                estimator, grid = source.pipeline_and_grid(model_key)
                search = GridSearchCV(estimator, grid, scoring="roc_auc", cv=inner,
                                      refit=True, n_jobs=1, error_score="raise")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    search.fit(data.iloc[train][features], y[train])
                score = source.model_score(search.best_estimator_, model_key,
                                           data.iloc[test][features])
                result = source.basic_metrics(y[test], score, model_key == "lasso_logistic",
                                              SEED + 9500 + target_i * 71 + model_i * 13 + set_i)
                rows.append({
                    "target": target, "target_name": TARGET_LABELS[target],
                    "train_source": "2026-05", "test_source": "2026-02",
                    "model": model_key, "feature_set": set_name,
                    "feature_count": len(features), "inner_best_auc": float(search.best_score_),
                    "best_params": json.dumps(search.best_params_), **result,
                })
                for row_i, value in zip(test, score):
                    pred_rows.append({
                        "patient_index": int(row_i + 1), "cohort": str(groups[row_i]),
                        "target": target, "y": int(y[row_i]), "model": model_key,
                        "feature_set": set_name, "score": float(value),
                    })
    return pd.DataFrame(rows), pd.DataFrame(pred_rows)


def summarize(oof, external_pred, targets):
    metric_rows, increment_rows, external_increment_rows = [], [], []
    for target, y in targets.items():
        for model_key in MODEL_KEYS:
            for set_name in FEATURE_BLOCKS:
                part = oof[(oof.target == target) & (oof.model == model_key) &
                           (oof.feature_set == set_name)].sort_values("patient_index")
                result = source.basic_metrics(np.asarray(y, int), part.score.to_numpy(float),
                                              model_key == "lasso_logistic",
                                              SEED + sum(map(ord, target + model_key + set_name)))
                metric_rows.append({"target": target, "target_name": TARGET_LABELS[target],
                                    "model": model_key, "feature_set": set_name,
                                    "feature_count": len(FEATURE_BLOCKS[set_name]), **result})

        # Compare CT-only and combined models with the clinical baseline on identical OOF patients.
        base = oof[(oof.target == target) & (oof.model == "lasso_logistic") &
                   (oof.feature_set == "Clinical")].sort_values("patient_index")
        ct = oof[(oof.target == target) & (oof.model == "lasso_logistic") &
                 (oof.feature_set == "CT_all")].sort_values("patient_index")
        full = oof[(oof.target == target) & (oof.model == "lasso_logistic") &
                   (oof.feature_set == "Clinical+CT")].sort_values("patient_index")
        yvec = base.y.to_numpy(int)
        for name, part in [("CT_all", ct), ("Clinical+CT", full)]:
            stat = paired_auc(yvec, base.score.to_numpy(float), part.score.to_numpy(float),
                              SEED + sum(map(ord, target + name)))
            increment_rows.append({"target": target, "target_name": TARGET_LABELS[target],
                                   "comparison": f"{name} vs Clinical", **stat})
        stat = source.incremental_stats(yvec, base.score.to_numpy(float), full.score.to_numpy(float),
                                        SEED + 123 + sum(map(ord, target)))
        increment_rows.append({"target": target, "target_name": TARGET_LABELS[target],
                               "comparison": "Clinical+CT vs Clinical; probability metrics", **stat})

        eb = external_pred[(external_pred.target == target) & (external_pred.model == "lasso_logistic") &
                           (external_pred.feature_set == "Clinical")].sort_values("patient_index")
        for set_name in ["CT_all", "Clinical+CT"]:
            ef = external_pred[(external_pred.target == target) &
                               (external_pred.model == "lasso_logistic") &
                               (external_pred.feature_set == set_name)].sort_values("patient_index")
            stat = paired_auc(eb.y.to_numpy(int), eb.score.to_numpy(float), ef.score.to_numpy(float),
                              SEED + 500 + sum(map(ord, target + set_name)))
            external_increment_rows.append({"target": target, "target_name": TARGET_LABELS[target],
                                            "comparison": f"{set_name} vs Clinical", **stat})
    return pd.DataFrame(metric_rows), pd.DataFrame(increment_rows), pd.DataFrame(external_increment_rows)


def save_figures(oof, metrics, dca_rows, out):
    targets = list(TARGET_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, target in zip(axes, targets):
        part = oof[(oof.target == target) & (oof.model == "lasso_logistic")]
        for set_name, label in [("Clinical", "Clinical"), ("CT_all", "CT features"),
                                ("Clinical+CT", "Clinical + CT")]:
            row = part[part.feature_set == set_name].sort_values("patient_index")
            fpr, tpr, _ = roc_curve(row.y, row.score)
            auc = roc_auc_score(row.y, row.score)
            ax.plot(fpr, tpr, lw=2, label=f"{label} AUC={auc:.3f}")
        ax.plot([0, 1], [0, 1], color="gray", ls=":")
        ax.set(title=TARGET_LABELS[target], xlabel="1 - Specificity", ylabel="Sensitivity",
               xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "nested_oof_roc.png", dpi=170)
    plt.close(fig)

    primary = metrics[(metrics.target == "cp_365") & (metrics.model == "lasso_logistic")]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = ["Clinical", "CT features", "Clinical + CT"]
    x = np.arange(3)
    vals = [float(primary.loc[primary.feature_set == s, "auc"].iloc[0])
            for s in ["Clinical", "CT_all", "Clinical+CT"]]
    lows = [float(primary.loc[primary.feature_set == s, "auc_low"].iloc[0]) for s in ["Clinical", "CT_all", "Clinical+CT"]]
    highs = [float(primary.loc[primary.feature_set == s, "auc_high"].iloc[0]) for s in ["Clinical", "CT_all", "Clinical+CT"]]
    ax.errorbar(x, vals, yerr=[np.array(vals) - lows, np.array(highs) - vals], fmt="o", capsize=5, lw=2)
    ax.axhline(.5, color="gray", ls=":")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Nested-CV out-of-fold AUC (95% bootstrap CI)")
    ax.set_title("One-year cardiopulmonary event union")
    ax.set_ylim(.35, .85)
    fig.tight_layout()
    fig.savefig(out / "cp365_auc_comparison.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for set_name, label in [("Clinical", "Clinical"), ("Clinical+CT", "Clinical + CT")]:
        rows = [r for r in dca_rows if r["feature_set"] == set_name and r["strategy"] == "Model"]
        ax.plot([r["threshold"] for r in rows], [r["net_benefit"] for r in rows],
                lw=2, label=label)
    rows = [r for r in dca_rows if r["feature_set"] == "Treat all" and r["strategy"] == "Treat all"]
    ax.plot([r["threshold"] for r in rows], [r["net_benefit"] for r in rows], ls="--", label="Treat all")
    ax.axhline(0, color="gray", ls=":", label="Treat none")
    ax.set(xlabel="Risk threshold", ylabel="Net benefit", title="Decision curve: 1-year CP union",
           xlim=(.02, .5))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cp365_decision_curve.png", dpi=170)
    plt.close(fig)


def html_table(frame, digits=3):
    if frame.empty:
        return "<p>没有可展示的记录。</p>"
    return frame.to_html(index=False, escape=True, border=0, classes="data",
                         float_format=lambda x: f"{x:.{digits}f}")


def build_report(out, audit, metrics, increments, external, external_increments, availability, dca):
    clinical_names = [source.CLINICAL.get(f, f) for f in FEATURE_BLOCKS["Clinical"]]
    clinical_text = "、".join(clinical_names)
    feature_table = availability[availability.feature_set.isin(["Clinical", "CT_all", "Clinical+CT"])].copy()
    cp = metrics[(metrics.target == "cp_365") & (metrics.model == "lasso_logistic")].set_index("feature_set")
    inc = increments[(increments.target == "cp_365") & increments.comparison.str.startswith("Clinical+CT vs Clinical; probability")].iloc[0]
    cp_delta = increments[(increments.target == "cp_365") & increments.comparison.eq("Clinical+CT vs Clinical")].iloc[0]
    cp_ext = external[(external.target == "cp_365") & (external.model == "lasso_logistic")].set_index("feature_set")
    ext_inc = external_increments[(external_increments.target == "cp_365") &
                                  external_increments.comparison.eq("Clinical+CT vs Clinical")].iloc[0]
    event_table = pd.DataFrame([{"结局": TARGET_LABELS[k], "样本数": v["n"], "事件数": v["events"],
                                 "未事件数": v["non_events"], "事件率": v["events"] / v["n"]}
                                for k, v in audit["target_counts"].items() if k in TARGET_LABELS])
    source_table = html_table(pd.DataFrame([{"序列": k, "人数": v} for k, v in audit["source_n"].items()]))
    html = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>cohort848一年心肺结局影像增量价值</title>
    <style>body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1250px;margin:30px auto;padding:0 24px;color:#202a34;line-height:1.55}}h1,h2{{color:#173b5e}}.note{{background:#fff3d6;border-left:5px solid #d69b18;padding:12px 16px;margin:14px 0}}.blue{{background:#eef6fc;border-left:5px solid #3973ac;padding:12px 16px;margin:14px 0}}table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0 22px}}table.data th,table.data td{{border:1px solid #d9e1e8;padding:5px 7px;text-align:left}}table.data th{{background:#edf3f8}}img{{max-width:100%;height:auto;border:1px solid #e5e9ed;margin:8px 0 20px}}.small{{color:#536474;font-size:13px}}</style></head><body>
    <h1>cohort848：一年心肺结局的 CT 增量价值</h1>
    <p>采用 PatientID 匹配的 848 人队列。主要结局为 <code>y_resp OR y_cardio</code> 的一年心肺事件并集；呼吸和心血管事件分别作为次要结局。数据来源：{source_table}</p>
    <div class="note"><b>结局与随访限制：</b>现有标签与“事件时间≤365天、缺失时间记为无事件”一致。呼吸/心血管/心肺并集的样本数分别为 230、31、254。事件时间在无事件者中缺失，且没有末次随访或删失日期，因此不能确认每位对照均完整观察满一年；本报告是现有标签下的探索性分类分析。</div>
    <h2>1. 比较设计</h2><p>主模型使用 LASSO Logistic；Linear SVM 作判别敏感性分析。所有模型共享按数据来源×结局分层的 5 折外层划分；每个外层训练折内用 3 折 CV 调参，缺失填补和标准化都在训练折内拟合。三个特征集为临床变量（{len(FEATURE_BLOCKS['Clinical'])}项）、预选 CT 表型/影像组学指标（{len(FEATURE_BLOCKS['CT_all'])}项）以及临床+CT（{len(FEATURE_BLOCKS['Clinical+CT'])}项）。</p>
    <p>临床变量：{clinical_text}。CT 特征为之前预选的四轴17项，见可用性表。该主分析不纳入主诊断代码；因此回答的是影像在这组临床变量之上的增量，而非影像超越临床诊断代码的增量。</p>
    <h2>2. 结局样本量</h2>{html_table(event_table)}
    <h2>3. 全队列内部嵌套交叉验证</h2><p>以下为 pooled out-of-fold (OOF) AUC、分层 bootstrap 95% CI、平均精确率与 Brier 分数。OOF CI 以固定 OOF 预测重抽样，没有完整传播重新训练模型带来的不确定性。</p>
    {html_table(metrics[metrics.model.eq('lasso_logistic')])}<img src="nested_oof_roc.png" alt="三种结局的嵌套交叉验证ROC"><h2>4. CT 增量比较</h2><p>核心比较是临床+CT 对比临床基线；同时给出 CT 单独模型。ΔAUC 为候选模型减临床模型，CI 为配对分层 bootstrap；DeLong p 未做多重比较校正，且 pooled OOF 的检验只作探索。</p>
    {html_table(increments)}<p class="blue"><b>心肺并集重点：</b>LASSO Logistic 的临床基线 AUC {cp.loc['Clinical','auc']:.3f}（95%CI {cp.loc['Clinical','auc_low']:.3f}–{cp.loc['Clinical','auc_high']:.3f}）；CT 单独 {cp.loc['CT_all','auc']:.3f}；临床+CT {cp.loc['Clinical+CT','auc']:.3f}（95%CI {cp.loc['Clinical+CT','auc_low']:.3f}–{cp.loc['Clinical+CT','auc_high']:.3f}）。加入 CT 的 ΔAUC={cp_delta.delta_auc_candidate_minus_reference:.3f}（bootstrap 95%CI {cp_delta.delta_auc_low:.3f}–{cp_delta.delta_auc_high:.3f}）；连续 NRI={inc.continuous_nri:.3f}，IDI={inc.idi:.3f}。这些是内部 OOF 探索结果，不等同于独立验证的临床获益。</p>
    <img src="cp365_auc_comparison.png" alt="一年心肺并集模型AUC比较"><img src="cp365_decision_curve.png" alt="一年心肺并集决策曲线">
    <h2>5. 2026-05训练、2026-02验证</h2><p>此留出验证与此前设置一致。因训练来源是5月而验证来源是2月，它是跨来源回溯验证，不是预测未来月份的前瞻性验证。心血管事件数尤其少，区间可能很宽。</p>{html_table(external[external.model.eq('lasso_logistic')])}{html_table(external_increments)}
    <p>心肺并集二月验证：临床 AUC {cp_ext.loc['Clinical','auc']:.3f}（95%CI {cp_ext.loc['Clinical','auc_low']:.3f}–{cp_ext.loc['Clinical','auc_high']:.3f}），临床+CT AUC {cp_ext.loc['Clinical+CT','auc']:.3f}（95%CI {cp_ext.loc['Clinical+CT','auc_low']:.3f}–{cp_ext.loc['Clinical+CT','auc_high']:.3f}）；ΔAUC={ext_inc.delta_auc_candidate_minus_reference:.3f}（bootstrap 95%CI {ext_inc.delta_auc_low:.3f}–{ext_inc.delta_auc_high:.3f}）。</p>
    <h2>6. 特征可用性</h2>{html_table(feature_table)}
    <h2>7. 解释边界</h2><ul><li>一年呼吸结局、心血管结局和总心肺并集是不同建模目标；并集的性能不能替代分轴结果。心肺并集可能混合相反 CT 表型。</li><li>此前筛选/讨论过的影像指标已作为先验特征集合固定；若其中部分筛选曾使用过这848人的结局或验证集信息，当前性能会有选择偏倚，外部独立队列才可验证。</li><li>若临床化验在 CT/预测起点之后采集，会产生时间泄漏。正式风险预测还需确认 index date、化验日期、事件日期和随访截止日期。</li><li>AUC 表示排序区分能力；需要同时看校准、事件率、敏感度/特异度和临床阈值下的净获益。当前结果不足以支持部署或临床决策。</li></ul>
    <p class="small">脚本：cohort848_one_year_incremental.py。输出含 OOF 预测、外部验证预测、折内参数、指标和增量比较 CSV。</p></body></html>'''
    (out / "cohort848_one_year_incremental_report.html").write_text(html, encoding="utf-8")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Rebuild plots and HTML from saved model outputs.")
    parser.add_argument("--feature-source", choices=db_loader.FEATURE_SOURCE_CHOICES, default="legacy",
                        help="CT feature backend: 'legacy' or 'dual-branch-normalized'.")
    parser.add_argument("--include-bar", action="store_true", help="Include rescued BronchoArtery_Ratio (CT_18) in dual-branch-normalized mode.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom output directory.")
    args = parser.parse_args()
    if args.out_dir is not None:
        OUT = args.out_dir
    elif args.feature_source != "legacy":
        suffix = "_dual_branch_normalized_bar" if args.include_bar else "_dual_branch_normalized"
        OUT = OUT.with_name(OUT.name + suffix)
    OUT.mkdir(parents=True, exist_ok=True)
    data, loaded = source.load_data(feature_source=args.feature_source, include_bar=args.include_bar)
    FEATURE_BLOCKS["Clinical"] = source.FEATURE_SETS["Clinical"]
    FEATURE_BLOCKS["CT_all"] = source.FEATURE_SETS["CT_all"]
    FEATURE_BLOCKS["Clinical+CT"] = source.FEATURE_SETS["Clinical+CT"]
    targets = {
        "y_resp": loaded["targets"]["resp_365"],
        "y_cardio": loaded["targets"]["cardio_365"],
        "cp_365": loaded["targets"]["cp_365"],
    }
    groups = data["cohort"].astype(str).to_numpy()
    audit = loaded["audit"]
    audit["target_counts"] = {
        key: {"n": int(len(y)), "events": int(np.sum(y)), "non_events": int(len(y) - np.sum(y))}
        for key, y in targets.items()
    }
    if args.report_only:
        oof = pd.read_csv(OUT / "nested_oof_predictions.csv")
        folds = pd.read_csv(OUT / "nested_fold_metrics_and_params.csv")
        metrics = pd.read_csv(OUT / "nested_cv_metrics.csv")
        increments = pd.read_csv(OUT / "nested_cv_incremental_statistics.csv")
        external_metrics = pd.read_csv(OUT / "may_train_feb_validate_metrics.csv")
        external_increments = pd.read_csv(OUT / "may_train_feb_validate_incremental_statistics.csv")
        y_cp = targets["cp_365"]
        thresholds = np.linspace(.02, .50, 60)
        dca_rows = []
        for set_name in ["Clinical", "Clinical+CT"]:
            part = oof[(oof.target == "cp_365") & (oof.model == "lasso_logistic") &
                       (oof.feature_set == set_name)].sort_values("patient_index")
            for row in source.decision_curve(y_cp, part.score.to_numpy(float), thresholds):
                if row["strategy"] == "Model":
                    row["feature_set"] = set_name
                    dca_rows.append(row)
        for row in source.decision_curve(y_cp, np.zeros_like(y_cp, dtype=float), thresholds):
            if row["strategy"] in {"Treat all", "Treat none"}:
                row["feature_set"] = row["strategy"]
                dca_rows.append(row)
        pd.DataFrame(dca_rows).to_csv(OUT / "cp365_decision_curve_data.csv", index=False, encoding="utf-8-sig")
        save_figures(oof, metrics, dca_rows, OUT)
        build_report(OUT, audit, metrics, increments, external_metrics, external_increments,
                     loaded["availability"], dca_rows)
        print(f"Report regenerated: {OUT / 'cohort848_one_year_incremental_report.html'}")
        return
    (OUT / "analysis_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded["availability"].to_csv(OUT / "predictor_availability.csv", index=False, encoding="utf-8-sig")

    oof, folds = run_nested(data, targets, groups)
    external_metrics, external_pred = run_may_feb(data, targets, groups)
    metrics, increments, external_increments = summarize(oof, external_pred, targets)

    dca_rows = []
    cp_oof = oof[(oof.target == "cp_365") & (oof.model == "lasso_logistic")]
    y_cp = targets["cp_365"]
    prevalence = float(np.mean(y_cp))
    thresholds = np.linspace(.02, .50, 60)
    for set_name in ["Clinical", "Clinical+CT"]:
        part = cp_oof[cp_oof.feature_set == set_name].sort_values("patient_index")
        for row in source.decision_curve(y_cp, part.score.to_numpy(float), thresholds):
            if row["strategy"] == "Model":
                row["feature_set"] = set_name
                dca_rows.append(row)
    for row in source.decision_curve(y_cp, np.zeros_like(y_cp, dtype=float), thresholds):
        if row["strategy"] in {"Treat all", "Treat none"}:
            row["feature_set"] = row["strategy"]
            dca_rows.append(row)

    oof.to_csv(OUT / "nested_oof_predictions.csv", index=False, encoding="utf-8-sig")
    folds.to_csv(OUT / "nested_fold_metrics_and_params.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "nested_cv_metrics.csv", index=False, encoding="utf-8-sig")
    increments.to_csv(OUT / "nested_cv_incremental_statistics.csv", index=False, encoding="utf-8-sig")
    external_metrics.to_csv(OUT / "may_train_feb_validate_metrics.csv", index=False, encoding="utf-8-sig")
    external_pred.to_csv(OUT / "may_train_feb_validate_predictions.csv", index=False, encoding="utf-8-sig")
    external_increments.to_csv(OUT / "may_train_feb_validate_incremental_statistics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dca_rows).to_csv(OUT / "cp365_decision_curve_data.csv", index=False, encoding="utf-8-sig")
    save_figures(oof, metrics, dca_rows, OUT)
    build_report(OUT, audit, metrics, increments, external_metrics, external_increments,
                 loaded["availability"], dca_rows)
    print(json.dumps({
        "report": str(OUT / "cohort848_one_year_incremental_report.html"),
        "patients": len(data), "events": audit["target_counts"],
        "one_year_cp_lasso_auc": metrics[(metrics.target == "cp_365") &
            (metrics.model == "lasso_logistic")][["feature_set", "auc", "auc_low", "auc_high"]].round(3).to_dict("records"),
        "one_year_cp_delta": increments[(increments.target == "cp_365")][["comparison", "delta_auc_candidate_minus_reference", "delta_auc_low", "delta_auc_high", "delong_p_unadjusted"]].round(3).to_dict("records"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
