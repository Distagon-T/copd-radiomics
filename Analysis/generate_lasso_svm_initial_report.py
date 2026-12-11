"""Regenerate a standalone report for the original class-weight LASSO-SVM.

The original OOF files are preserved in the lasso_svm directory. This script
does not refit or overwrite the nested/SMOTE reports; it copies the original
artifacts to a dedicated directory and adds an integrated methodological and
clinical interpretation report.
"""

from __future__ import annotations

import base64
import html
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae")
SRC = ROOT / "lasso_svm"
OUT = ROOT / "lasso_svm_initial"
CLASSES = np.array([0, 1, 2])
SEED = 20260830


def safe_auc(y, score):
    try:
        return float(roc_auc_score(y, score))
    except ValueError:
        return float("nan")


def metrics_from_oof(oof, prefix, pred_col):
    y = oof["Label"].to_numpy(int)
    scores = oof[[f"{prefix}_s{c}" for c in CLASSES]].to_numpy(float)
    prob = oof[[f"{prefix}_p{c}" for c in CLASSES]].to_numpy(float)
    pred = oof[pred_col].to_numpy(int)
    cm = confusion_matrix(y, pred, labels=CLASSES)
    rows = []
    n = len(y)
    for c in CLASSES:
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = n - tp - fn - fp
        rows.append({
            "model": prefix.upper(), "class": int(c), "n": n,
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "PPV": tp / (tp + fp) if tp + fp else np.nan,
            "NPV": tn / (tn + fn) if tn + fn else np.nan,
            "auc_ovr": safe_auc((y == c).astype(int), scores[:, c]),
            "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        })
    out = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    boot = []
    for c in CLASSES:
        sens, spec, aucs = [], [], []
        for _ in range(1000):
            idx = rng.integers(0, n, n)
            yy, pp, ss = y[idx], pred[idx], scores[idx]
            cm_b = confusion_matrix(yy, pp, labels=CLASSES)
            tp = cm_b[c, c]; fn = cm_b[c, :].sum() - tp; fp = cm_b[:, c].sum() - tp; tn = len(yy) - tp - fn - fp
            if tp + fn and tn + fp:
                sens.append(tp / (tp + fn)); spec.append(tn / (tn + fp))
            aucs.append(safe_auc((yy == c).astype(int), ss[:, c]))
        out.loc[out["class"] == c, "sensitivity_ci95"] = f"[{np.nanquantile(sens,.025):.3f}, {np.nanquantile(sens,.975):.3f}]"
        out.loc[out["class"] == c, "specificity_ci95"] = f"[{np.nanquantile(spec,.025):.3f}, {np.nanquantile(spec,.975):.3f}]"
        out.loc[out["class"] == c, "auc_ci95"] = f"[{np.nanquantile(aucs,.025):.3f}, {np.nanquantile(aucs,.975):.3f}]"
    return out, cm


def data_uri(path):
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def table(df, n=30):
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(SRC / "oof_predictions_loco.csv")
    old_metrics = pd.read_csv(SRC / "pooled_oof_metrics.csv")
    old_fold = pd.read_csv(SRC / "loco_fold_metrics.csv")
    old_boot = pd.read_csv(SRC / "pooled_oof_auc_bootstrap_ci.csv")
    candidate = pd.read_csv(ROOT / "selected_nonredundant_features.csv")
    final_selected = pd.read_csv(SRC / "final_lasso_selected_features.csv")
    frequency = pd.read_csv(SRC / "lasso_selection_frequency.csv")
    operating, cm = metrics_from_oof(oof, "svm", "svm_pred")
    _, lasso_cm = metrics_from_oof(oof, "lasso", "lasso_pred")
    operating.to_csv(OUT / "initial_svm_operating_points.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm, index=["true_0", "true_1", "true_2"], columns=["pred_0", "pred_1", "pred_2"]).to_csv(OUT / "initial_svm_confusion_matrix.csv", encoding="utf-8-sig")
    old_metrics.to_csv(OUT / "initial_pooled_oof_metrics.csv", index=False, encoding="utf-8-sig")
    old_fold.to_csv(OUT / "initial_loco_fold_metrics.csv", index=False, encoding="utf-8-sig")
    old_boot.to_csv(OUT / "initial_auc_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(SRC / "oof_predictions_loco.csv", OUT / "initial_oof_predictions_loco.csv")
    shutil.copy2(SRC / "final_lasso_coefficients.csv", OUT / "initial_lasso_coefficients.csv")
    final_selected.to_csv(OUT / "initial_lasso_selected_features.csv", index=False, encoding="utf-8-sig")
    frequency.to_csv(OUT / "initial_lasso_selection_frequency.csv", index=False, encoding="utf-8-sig")
    for name in ["oof_roc_lasso_vs_svm.png", "oof_confusion_matrix.png", "lasso_selection_frequency.png", "final_lasso_coefficients.png"]:
        src = SRC / "figs" / name
        if src.exists(): shutil.copy2(src, OUT / "figs" / name)

    nested = pd.read_csv(SRC / "nested_pooled_oof_metrics.csv")
    smote = pd.read_csv(SRC / "smote_nested_pooled_metrics.csv")
    xgb = pd.read_csv(ROOT / "xgboost" / "xgb_pooled_oof_metrics.csv")
    compare = pd.concat([
        old_metrics.assign(validation="Original fixed-30 class-weight OOF"),
        nested.assign(validation="Full nested class-weight OOF"),
        smote.assign(validation="Training-fold SMOTE OOF"),
        xgb.assign(validation="XGBoost class-weight OOF"),
    ], ignore_index=True)
    compare.to_csv(OUT / "model_validation_comparison.csv", index=False, encoding="utf-8-sig")

    stable = frequency.sort_values(["frequency", "feature"], ascending=[False, True]).head(30)
    selected_list = ", ".join(f"<code>{html.escape(str(x))}</code>" for x in final_selected["feature"])
    img_html = "".join(f'<figure><img src="{data_uri(OUT / "figs" / name)}"><figcaption>{html.escape(Path(name).stem)}</figcaption></figure>' for name in ["oof_roc_lasso_vs_svm.png", "oof_confusion_matrix.png", "lasso_selection_frequency.png", "final_lasso_coefficients.png"] if (OUT / "figs" / name).exists())
    report = f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>Original LASSO SVM report</title><style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.6;color:#222}}h1,h2{{color:#17365d}}table.data{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 22px}}table.data th,table.data td{{border:1px solid #d9e2f3;padding:5px 7px;text-align:left}}table.data th{{background:#eaf2f8}}figure{{display:inline-block;vertical-align:top;margin:8px;width:47%;text-align:center}}figure img{{max-width:100%;border:1px solid #ddd}}figcaption{{font-size:12px;color:#555}}.note{{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}}code{{background:#f2f2f2;padding:2px 4px}}</style></head><body>
<h1>最初 LASSO → SVM 三分类分析报告</h1>
<div class='note'>本报告重现的是最初的固定30特征、class-weighted LASSO-SVM流程。它与后续完整 nested 和 SMOTE 结果并存，不覆盖后续报告。</div>
<h2>一、三类 Label 的临床/任务意义</h2>
<ul><li><b>Label 0：稳定代偿期</b>。主要包括稳定 COPD（J44.9、无支扩表现）和无急性文本记录的常规哮喘（J45）。它代表结构相对稳定的基线状态。</li><li><b>Label 1：结构易损期</b>。主要包括稳定期 ACO 和 COPD 合并支气管扩张（BCOS）。它不是一次急性发作，而是解剖结构已经脆弱、未来更易失代偿的过渡状态。</li><li><b>Label 2：急性失代偿期</b>。包括 AECOPD/J44.0、哮喘持续状态/J46，以及文本明确提示急性发作或呼吸衰竭的 J45。它代表当前临床急性应激状态。</li></ul>
<p>因此模型不是单纯鉴别 COPD 与哮喘，而是学习从稳定、结构易损到急性失代偿的风险梯度。需要注意，这些标签是由 ICD 和临床文本构造的代理终点，不等同于前瞻性随访中真正发生的未来急性加重。</p>
<h2>二、最初纳入的影像特征</h2>
<p>合并表中约 2267 个可识别的影像组学/AirQuant 特征作为初始特征池，覆盖：</p><ul><li>一阶强度：Maximum、TotalEnergy、Skewness、Kurtosis 等，用于描述 CT 密度和能量分布；</li><li>形态学：MajorAxisLength、MinorAxisLength、SurfaceArea、MeshVolume、Sphericity 等，用于描述主动脉、肺动脉、心脏、气管和肺叶形态；</li><li>纹理：LoG 滤波后的 GLSZM、GLDM 等，用于捕捉肺实质异质性、局部低衰减和纹理复杂度；</li><li>显式气道/血管指标：<code>Vessel_Tortuosity_Mean</code>、<code>Vessel_Skeleton_Length_mm</code> 及气道、肺动脉相关 AirQuant 指标。</li></ul>
<p>这些指标之所以纳入，是因为急性失代偿风险可能同时反映气道阻力、肺实质破坏和心肺血管重塑，而不仅仅是单一肺部纹理。</p>
<h2>三、特征筛选与降维</h2><ol><li>对每个特征计算 Label 0/1/2 的 one-vs-rest AUC、两两 AUC、Kruskal-Wallis 检验和相应 FDR；</li><li>优先保留两两宏平均 AUC 较高且 Kruskal FDR &lt; 0.05 的特征；</li><li>在候选池内按绝对 Spearman 相关系数 &lt; 0.90 做贪心去冗余，得到 30 个非冗余候选特征；</li><li>多分类 LASSO 使用 L1 惩罚 Logistic 回归进一步稀疏选择，最终保留 23 个特征。它不是 PCA，不会把特征变成不可解释的主成分；</li><li>最初流程中有 18 个特征在 4 个外层序列折叠中均被 LASSO 保留，说明它们具有一定选择稳定性，但稳定性不等同于独立因果作用。</li></ol>
<p>最终 LASSO 保留特征：{selected_list}</p>{table(stable,30)}
<h2>四、模型建立与验证</h2><ul><li>LASSO：多分类 multinomial L1 Logistic 回归，使用 <code>class_weight='balanced'</code>；</li><li>SVM：RBF kernel，网格搜索 C 和 gamma，最初最终参数为 <code>C=10</code>、<code>gamma=0.01</code>；C 控制拟合复杂度，gamma 控制 RBF 影响范围；</li><li>内部调参：训练折内 3 折 Stratified CV，用于选择 LASSO 惩罚强度和 SVM 参数；</li><li>外层验证：按 2026-01/02/04/05 序列进行 leave-one-cohort-out，测试序列不参与模型拟合；</li><li>数据平衡：最初使用类别权重，不生成合成病例。后续 SMOTE 作为敏感性分析，并且只在训练折内执行。</li></ul>
<div class='note'><b>重要边界：</b>最初结果的30个候选特征是在全体样本上预先筛出的，所以它是“固定候选集上的 OOF”，还不是完整的 nested 特征发现。后续 nested 报告已经在每个训练折内重新从约2267个特征开始筛选，因此数值更保守。</div>
<h2>五、最初结果</h2>{table(old_metrics,10)}<h3>最初 SVM 的每类 operating point</h3>{table(operating,10)}<p>最初 SVM apparent macro OVR-AUC = 0.833；这是全队列拟合后在同一队列内评估的表观结果，不能作为泛化性能。</p>
<h2>六、不同验证策略与模型对照</h2>{table(compare,30)}<p>从结果看，最初固定候选集的 SVM OOF macro AUC 约为 0.670；完整 nested 后约为 0.601；训练折内 SMOTE 后约为 0.664。这个下降说明固定候选集预筛选和训练集拟合造成了乐观偏倚，而 SMOTE 对 SVM 的改善需要在真正独立队列中继续确认。</p>
<h2>七、AUC、敏感度、特异度、ROC 和 95% CI 的解读</h2><ul><li><b>AUC：</b>衡量模型把一个目标类别病例排在非目标病例前面的概率。0.5 接近随机，0.6–0.7 通常是有限到中等区分，不能脱离 CI、外部验证和临床阈值使用。Macro OVR-AUC 是三个类别 one-vs-rest AUC 的平均。</li><li><b>敏感度：</b>真实属于该 Label 的病例被识别出来的比例，适合评估漏诊风险；对预警任务通常优先关注 Label 2 的敏感度。</li><li><b>特异度：</b>真实不属于该 Label 的病例被正确排除的比例，关系到误报负担和随访资源消耗。</li><li><b>ROC：</b>展示阈值变化时敏感度与 1−特异度的权衡。曲线越靠左上越好，但最终阈值应依据漏诊和误报的临床代价选择。</li><li><b>95% CI：</b>反映抽样不确定性，不是模型“有95%概率正确”。如果 AUC CI 跨过 0.5，不能认为该类别在当前样本中有稳定区分能力。</li></ul>{table(operating,10)}
<h2>八、为什么内部效果好、外部验证会下降</h2><ol><li>内部 apparent 评估使用了模型已经看过的病例，天然偏乐观；</li><li>单变量筛选、相关性去冗余、LASSO 和参数调优如果在全体数据完成，测试数据的信息会间接影响特征集合；</li><li>不同序列可能存在扫描协议、重建核、设备、分割质量和病例构成差异，模型学到的可能是 cohort fingerprint；</li><li>Label 1 只有 104 例，且是临床过渡态，标签噪声和边界模糊会显著降低外部稳定性；</li><li>外部序列中的疾病谱、急性状态比例和缺失模式可能不同，导致模型校准和分类阈值失效。</li></ol>
<h2>九、不同特征组合和模型如何比较</h2><p>应优先比较相同外层拆分、相同患者集合和相同预处理下的 nested OOF 结果，而不是比较 apparent AUC。建议同时观察 Macro-AUC、每类 AUC、Label 1/2 敏感度、特异度、balanced accuracy、Macro-F1、校准和决策曲线；对模型差异使用 bootstrap CI 或成对比较，而不是只看点估计。</p><p>当前结果中，LASSO→SVM 的区分能力总体优于 XGBoost，但 Label 1 仍不稳定。SMOTE 提升了 SVM 的 Label 1 点估计，却没有让 CI 明确脱离 0.5，因此暂时更适合作为敏感性结果，而不是最终临床模型。</p>
<h2>十、临床应用价值的判断标准</h2><ul><li>必须有独立医院/独立时间段/独立扫描协议的外部验证；</li><li>不能只看 AUC，还要报告预先确定阈值下的敏感度、特异度、PPV、NPV、校准和误报量；</li><li>要证明模型在临床决策上减少漏诊或改善资源分配，例如决策曲线净获益高于“全部干预/全部不干预”；</li><li>需要比较模型带来的新增价值，而不是仅凭血管或心脏特征的统计关联宣称病理机制；</li><li>Label 1 需要扩大样本、重复标注或前瞻性随访验证，否则不宜作为稳定的临床预警类别。</li></ul>
<h2>十一、图表</h2>{img_html}<p>机器可读结果包括 OOF 预测、折叠指标、AUC bootstrap CI、混淆矩阵、LASSO 系数和选择频率，均位于本目录。</p></body></html>"""
    (OUT / "lasso_svm_initial_report.html").write_text(report, encoding="utf-8")
    md = """# 最初 LASSO-SVM 三分类报告\n\n最初 class-weight LASSO-SVM 的 pooled OOF 结果和 nested/SMOTE 对照见 HTML 报告。主结论：apparent AUC=0.833 不能替代外部验证；最初固定30候选集 OOF macro AUC约0.670；完整 nested 后约0.601；SMOTE SVM约0.664。Label 1 仍是主要瓶颈。\n"""
    (OUT / "lasso_svm_initial_report.md").write_text(md, encoding="utf-8")
    print(f"initial report written to {OUT / 'lasso_svm_initial_report.html'}")


if __name__ == "__main__":
    main()
