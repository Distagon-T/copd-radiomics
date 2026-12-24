"""Incremental-value analysis for full-history event labels in cohort848."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import cohort848_ct_phenotype_incremental as source
import cohort848_one_year_incremental as models
import cohort848_dual_branch_loader as db_loader


OUT = Path(__file__).resolve().parent / "cohort848_all_event_incremental"
SEED = 848202613
TARGET_LABELS = {
    "y_resp": "全期呼吸事件",
    "y_cardio": "全期心血管事件",
    "cp_365": "全期心肺事件并集",
}


def html_table(frame, digits=3):
    if frame.empty:
        return "<p>无可展示记录。</p>"
    return frame.to_html(index=False, escape=True, border=0, classes="data",
                         float_format=lambda x: f"{x:.{digits}f}")


def make_dca(oof, y_cp):
    thresholds = np.linspace(.02, .60, 65)
    rows = []
    for feature_set in ["Clinical", "Clinical+CT"]:
        part = oof[(oof.target == "cp_365") & (oof.model == "lasso_logistic") &
                   (oof.feature_set == feature_set)].sort_values("patient_index")
        for row in source.decision_curve(y_cp, part.score.to_numpy(float), thresholds):
            if row["strategy"] == "Model":
                row["feature_set"] = feature_set
                rows.append(row)
    for row in source.decision_curve(y_cp, np.zeros_like(y_cp, dtype=float), thresholds):
        if row["strategy"] in {"Treat all", "Treat none"}:
            row["feature_set"] = row["strategy"]
            rows.append(row)
    return pd.DataFrame(rows)


def save_plots(oof, metrics, dca, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    target_keys = list(TARGET_LABELS)
    for ax, target in zip(axes, target_keys):
        part = oof[(oof.target == target) & (oof.model == "lasso_logistic")]
        for key, label in [("Clinical", "Clinical"), ("CT_all", "CT features"),
                           ("Clinical+CT", "Clinical + CT")]:
            pred = part[part.feature_set == key].sort_values("patient_index")
            fpr, tpr, _ = roc_curve(pred.y, pred.score)
            ax.plot(fpr, tpr, lw=2, label=f"{label} AUC={roc_auc_score(pred.y, pred.score):.3f}")
        ax.plot([0, 1], [0, 1], color="gray", ls=":")
        ax.set(title=TARGET_LABELS[target], xlabel="1 - Specificity", ylabel="Sensitivity",
               xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "nested_oof_roc.png", dpi=170)
    plt.close(fig)

    primary = metrics[(metrics.target == "cp_365") & (metrics.model == "lasso_logistic")].set_index("feature_set")
    sets = ["Clinical", "CT_all", "Clinical+CT"]
    vals = [float(primary.loc[s, "auc"]) for s in sets]
    lows = [float(primary.loc[s, "auc_low"]) for s in sets]
    highs = [float(primary.loc[s, "auc_high"]) for s in sets]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(3)
    ax.errorbar(x, vals, yerr=[np.array(vals)-lows, np.array(highs)-vals], fmt="o", capsize=5, lw=2)
    ax.axhline(.5, color="gray", ls=":")
    ax.set_xticks(x, ["Clinical", "CT features", "Clinical + CT"])
    ax.set_ylabel("Nested-CV out-of-fold AUC (95% bootstrap CI)")
    ax.set_title("Full-history cardiopulmonary event union")
    ax.set_ylim(.35, .85)
    fig.tight_layout()
    fig.savefig(out / "cp_all_auc_comparison.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for feature_set, label in [("Clinical", "Clinical"), ("Clinical+CT", "Clinical + CT")]:
        part = dca[(dca.feature_set == feature_set) & (dca.strategy == "Model")]
        ax.plot(part.threshold, part.net_benefit, lw=2, label=label)
    for feature_set, label in [("Treat all", "Treat all")]:
        part = dca[dca.feature_set == feature_set]
        ax.plot(part.threshold, part.net_benefit, ls="--", label=label)
    ax.axhline(0, color="gray", ls=":", label="Treat none")
    ax.set(xlabel="Risk threshold", ylabel="Net benefit", title="Decision curve: full-history CP union",
           xlim=(.02, .60))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cp_all_decision_curve.png", dpi=170)
    plt.close(fig)


def build_report(data, audit, targets, group_counts, metrics, increments, external,
                 external_increments, availability, dca, out):
    event_rows = [{"结局": TARGET_LABELS[k], "总样本": len(y), "事件": int(np.sum(y)),
                   "非事件": int(len(y) - np.sum(y)), "事件率": float(np.mean(y))}
                  for k, y in targets.items()]
    event_table = pd.DataFrame(event_rows)
    source_table = pd.DataFrame([{"序列": k, "人数": v} for k, v in audit["source_n"].items()])
    avail = availability[availability.feature_set.isin(["Clinical", "CT_all", "Clinical+CT"])].copy()
    cp = metrics[(metrics.target == "cp_365") & (metrics.model == "lasso_logistic")].set_index("feature_set")
    cp_delta = increments[(increments.target == "cp_365") &
                          increments.comparison.eq("Clinical+CT vs Clinical")].iloc[0]
    cp_ext = external[(external.target == "cp_365") & (external.model == "lasso_logistic")].set_index("feature_set")
    ext_delta = external_increments[(external_increments.target == "cp_365") &
                                    external_increments.comparison.eq("Clinical+CT vs Clinical")].iloc[0]
    clinical_names = "、".join(source.CLINICAL.get(f, f) for f in source.FEATURE_SETS["Clinical"])
    html = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>cohort848全期事件影像增量价值</title>
    <style>body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1250px;margin:30px auto;padding:0 24px;color:#202a34;line-height:1.55}}h1,h2{{color:#173b5e}}.note{{background:#fff3d6;border-left:5px solid #d69b18;padding:12px 16px;margin:14px 0}}.blue{{background:#eef6fc;border-left:5px solid #3973ac;padding:12px 16px;margin:14px 0}}table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0 22px}}table.data th,table.data td{{border:1px solid #d9e1e8;padding:5px 7px;text-align:left}}table.data th{{background:#edf3f8}}img{{max-width:100%;height:auto;border:1px solid #e5e9ed;margin:8px 0 20px}}.small{{color:#536474;font-size:13px}}</style></head><body>
    <h1>cohort848：全期心肺事件的 CT 增量价值</h1>
    <p>本分析使用 PatientID 匹配的848人队列。标签取工作簿全期事件字段，不限一年：呼吸事件、心血管事件、心肺事件并集。序列来源如下：{html_table(source_table)}</p>
    <div class="note"><b>全期标签说明：</b>全期呼吸事件包含双事件患者；全期心血管事件也包含双事件患者；心肺事件为两者并集。四组人数为：{html_table(group_counts)}。全期结果受个体随访时长影响，不能解释为统一时间窗风险，也不能和一年结局 AUC 直接当作同一任务比较。</div>
    <h2>1. 结局样本量</h2>{html_table(event_table)}
    <h2>2. 模型与验证设计</h2><p>比较临床变量（10项）、预选 CT 表型/影像组学指标（17项）、两者联合（27项）。临床变量为：{clinical_names}。主模型为 LASSO Logistic，Linear SVM 作敏感性分析。采用按来源×结局分层的5折外层嵌套交叉验证，内层3折调参；所有特征集共用外层划分，预处理在训练折内拟合。</p>
    <p>临床基线沿用此前定义，没有纳入主诊断代码。因此评估的是 CT 超越这组临床指标的增量，不代表 CT 超越临床诊断代码的增量。</p>
    <h2>3. 全队列内部嵌套交叉验证</h2><p>指标为 pooled OOF AUC 与分层 bootstrap 95% CI。该 bootstrap 固定 OOF 预测，未完全传播模型重新训练带来的不确定性。</p>{html_table(metrics[metrics.model.eq('lasso_logistic')])}
    <img src="nested_oof_roc.png" alt="全期事件ROC曲线">
    <h2>4. CT 相对临床基线的增量</h2><p>ΔAUC 为候选特征集减临床基线；ΔAUC CI 为配对 bootstrap。DeLong p 值未做多重比较校正，均作探索性解释。</p>{html_table(increments)}
    <p class="blue"><b>心肺并集：</b>临床 AUC {cp.loc['Clinical','auc']:.3f}（95%CI {cp.loc['Clinical','auc_low']:.3f}–{cp.loc['Clinical','auc_high']:.3f}）；CT 单独 {cp.loc['CT_all','auc']:.3f}；临床+CT {cp.loc['Clinical+CT','auc']:.3f}（95%CI {cp.loc['Clinical+CT','auc_low']:.3f}–{cp.loc['Clinical+CT','auc_high']:.3f}）。联合模型 ΔAUC={cp_delta.delta_auc_candidate_minus_reference:.3f}（95%CI {cp_delta.delta_auc_low:.3f}–{cp_delta.delta_auc_high:.3f}）。</p>
    <img src="cp_all_auc_comparison.png" alt="全期心肺并集AUC比较"><img src="cp_all_decision_curve.png" alt="全期心肺并集决策曲线">
    <h2>5. 2026-05训练、2026-02验证</h2><p>这是跨来源留出检查，模型只在5月训练数据中调参。它检验来源迁移，不是独立医院或前瞻性验证。</p>{html_table(external[external.model.eq('lasso_logistic')])}{html_table(external_increments)}
    <p>心肺并集留出验证：临床 AUC {cp_ext.loc['Clinical','auc']:.3f}，临床+CT AUC {cp_ext.loc['Clinical+CT','auc']:.3f}；ΔAUC={ext_delta.delta_auc_candidate_minus_reference:.3f}（95%CI {ext_delta.delta_auc_low:.3f}–{ext_delta.delta_auc_high:.3f}）。</p>
    <h2>6. 解释边界</h2><ul><li>全期标签未固定预测时间窗，病例随访机会不同会影响是否记录到事件；需补足 index date、事件日期、末次随访/删失日期后再做 time-to-event 分析。</li><li>若 CT 特征曾基于这848人的事件结局筛选，内部性能可能偏乐观；外部独立数据验证更关键。</li><li>临床实验室采样时点若晚于 CT/预测起点，存在时间泄漏风险。</li><li>AUC反映排序区分能力。还需关注校准、决策阈值和净获益；全期分类结果本身不能支持个体化临床风险解释。</li></ul>
    <p class="small">分析脚本：cohort848_all_event_incremental.py。输出目录包含OOF预测、折内参数、指标和增量统计CSV。</p></body></html>'''
    (out / "cohort848_all_event_incremental_report.html").write_text(html, encoding="utf-8")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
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
    models.FEATURE_BLOCKS["Clinical"] = source.FEATURE_SETS["Clinical"]
    models.FEATURE_BLOCKS["CT_all"] = source.FEATURE_SETS["CT_all"]
    models.FEATURE_BLOCKS["Clinical+CT"] = source.FEATURE_SETS["Clinical+CT"]
    targets = {}
    for key, column in [("y_resp", "resp_event"), ("y_cardio", "cardio_event"),
                        ("cp_365", "any_cp_event")]:
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any() or not set(values.unique()).issubset({0, 1}):
            raise ValueError(f"{column} has missing or nonbinary values")
        targets[key] = values.astype(int).to_numpy()
    if not np.array_equal(targets["cp_365"], np.maximum(targets["y_resp"], targets["y_cardio"])):
        raise ValueError("any_cp_event does not match resp_event OR cardio_event")

    groups = data["cohort"].astype(str).to_numpy()
    audit = loaded["audit"]
    audit["full_history_target_counts"] = {
        key: {"n": int(len(y)), "events": int(y.sum()), "non_events": int(len(y)-y.sum())}
        for key, y in targets.items()
    }
    both = (targets["y_resp"] == 1) & (targets["y_cardio"] == 1)
    none = (targets["y_resp"] == 0) & (targets["y_cardio"] == 0)
    resp_only = (targets["y_resp"] == 1) & (targets["y_cardio"] == 0)
    cardio_only = (targets["y_resp"] == 0) & (targets["y_cardio"] == 1)
    group_counts = pd.DataFrame([
        {"全期事件组": "无心肺事件", "人数": int(none.sum())},
        {"全期事件组": "仅呼吸事件", "人数": int(resp_only.sum())},
        {"全期事件组": "仅心血管事件", "人数": int(cardio_only.sum())},
        {"全期事件组": "心肺双事件", "人数": int(both.sum())},
    ])
    models.TARGET_LABELS = TARGET_LABELS
    (OUT / "analysis_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded["availability"].to_csv(OUT / "predictor_availability.csv", index=False, encoding="utf-8-sig")

    oof, folds = models.run_nested(data, targets, groups)
    external, external_pred = models.run_may_feb(data, targets, groups)
    metrics, increments, external_increments = models.summarize(oof, external_pred, targets)
    dca = make_dca(oof, targets["cp_365"])

    oof.to_csv(OUT / "nested_oof_predictions.csv", index=False, encoding="utf-8-sig")
    folds.to_csv(OUT / "nested_fold_metrics_and_params.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "nested_cv_metrics.csv", index=False, encoding="utf-8-sig")
    increments.to_csv(OUT / "nested_cv_incremental_statistics.csv", index=False, encoding="utf-8-sig")
    external.to_csv(OUT / "may_train_feb_validate_metrics.csv", index=False, encoding="utf-8-sig")
    external_pred.to_csv(OUT / "may_train_feb_validate_predictions.csv", index=False, encoding="utf-8-sig")
    external_increments.to_csv(OUT / "may_train_feb_validate_incremental_statistics.csv", index=False, encoding="utf-8-sig")
    dca.to_csv(OUT / "cp_all_decision_curve_data.csv", index=False, encoding="utf-8-sig")
    save_plots(oof, metrics, dca, OUT)
    build_report(data, audit, targets, group_counts, metrics, increments, external,
                 external_increments, loaded["availability"], dca, OUT)
    print(json.dumps({
        "report": str(OUT / "cohort848_all_event_incremental_report.html"),
        "full_history_counts": audit["full_history_target_counts"],
        "group_counts": group_counts.to_dict("records"),
        "cp_auc": metrics[(metrics.target == "cp_365") & (metrics.model == "lasso_logistic")]
            [["feature_set", "auc", "auc_low", "auc_high"]].round(3).to_dict("records"),
        "cp_increment": increments[(increments.target == "cp_365")]
            [["comparison", "delta_auc_candidate_minus_reference", "delta_auc_low", "delta_auc_high", "delong_p_unadjusted"]]
            .round(3).to_dict("records"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
