"""Build a standalone HTML summary of cohort848 results and longitudinal plan."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ONE = ROOT / "cohort848_one_year_incremental"
ALL = ROOT / "cohort848_all_event_incremental"
OUT = ROOT / "cohort848_longitudinal_summary_report.html"

TARGETS = [
    ("y_resp", "呼吸事件"),
    ("y_cardio", "心血管事件"),
    ("cp_365", "心肺事件并集"),
]
SETS = [("Clinical", "临床"), ("CT_all", "CT影像"), ("Clinical+CT", "临床+CT")]


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def auc_string(row):
    return f"{row.auc:.3f} ({row.auc_low:.3f}–{row.auc_high:.3f})"


def build_comparison_table(folder: Path):
    metrics = read_csv(folder / "nested_cv_metrics.csv")
    inc = read_csv(folder / "nested_cv_incremental_statistics.csv")
    ext = read_csv(folder / "may_train_feb_validate_metrics.csv")
    ext_inc = read_csv(folder / "may_train_feb_validate_incremental_statistics.csv")
    rows = []
    for target, label in TARGETS:
        internal = metrics[(metrics.target == target) & (metrics.model == "lasso_logistic")]
        external = ext[(ext.target == target) & (ext.model == "lasso_logistic")]
        lookup = {r.feature_set: r for r in internal.itertuples()}
        ext_lookup = {r.feature_set: r for r in external.itertuples()}
        di = inc[(inc.target == target) & inc.comparison.eq("Clinical+CT vs Clinical")].iloc[0]
        de = ext_inc[(ext_inc.target == target) & ext_inc.comparison.eq("Clinical+CT vs Clinical")].iloc[0]
        n_events = int(lookup["Clinical"].events)
        n_total = int(lookup["Clinical"].n)
        rows.append({
            "结局": label,
            "事件/总人数": f"{n_events}/{n_total}",
            "内部临床 AUC": auc_string(lookup["Clinical"]),
            "内部 CT AUC": auc_string(lookup["CT_all"]),
            "内部临床+CT AUC": auc_string(lookup["Clinical+CT"]),
            "内部 ΔAUC（95% CI）": f"{di.delta_auc_candidate_minus_reference:+.3f} ({di.delta_auc_low:.3f}–{di.delta_auc_high:.3f})",
            "内部 DeLong p": f"{di.delong_p_unadjusted:.3f}",
            "2月临床 AUC": auc_string(ext_lookup["Clinical"]),
            "2月临床+CT AUC": auc_string(ext_lookup["Clinical+CT"]),
            "2月 ΔAUC（95% CI）": f"{de.delta_auc_candidate_minus_reference:+.3f} ({de.delta_auc_low:.3f}–{de.delta_auc_high:.3f})",
            "2月 DeLong p": f"{de.delong_p_unadjusted:.3f}",
        })
    return pd.DataFrame(rows)


def probability_metrics(folder: Path, section: str):
    inc = read_csv(folder / "nested_cv_incremental_statistics.csv")
    metrics = read_csv(folder / "nested_cv_metrics.csv")
    rows = []
    for target, label in TARGETS:
        row = inc[(inc.target == target) & inc.comparison.eq("Clinical+CT vs Clinical; probability metrics")].iloc[0]
        block = metrics[(metrics.target == target) & (metrics.model == "lasso_logistic")].set_index("feature_set")
        delta_brier = float(block.loc["Clinical+CT", "brier"] - block.loc["Clinical", "brier"])
        rows.append({
            "结局": label,
            "连续 NRI（95% CI）": f"{row.continuous_nri:.3f} ({row.nri_low:.3f}–{row.nri_high:.3f})",
            "IDI（95% CI）": f"{row.idi:.3f} ({row.idi_low:.3f}–{row.idi_high:.3f})",
            "ΔBrier（临床+CT减临床）": f"{delta_brier:+.3f}",
        })
    return pd.DataFrame(rows)


def html_table(frame):
    return frame.to_html(index=False, escape=True, border=0, classes="data")


def image_data(path: Path, alt: str):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{alt}"><figcaption>{alt}</figcaption></figure>'


def link(path: str, label: str):
    return f'<a href="{path}">{label}</a>'


def main():
    one_table = build_comparison_table(ONE)
    all_table = build_comparison_table(ALL)
    one_prob = probability_metrics(ONE, "一年")
    all_prob = probability_metrics(ALL, "全期")
    one_metrics = read_csv(ONE / "nested_cv_metrics.csv")
    all_metrics = read_csv(ALL / "nested_cv_metrics.csv")
    one_counts = one_metrics[(one_metrics.model == "lasso_logistic") & (one_metrics.feature_set == "Clinical")]
    all_counts = all_metrics[(all_metrics.model == "lasso_logistic") & (all_metrics.feature_set == "Clinical")]
    cardio_1y = int(one_counts.loc[one_counts.target == "y_cardio", "events"].iloc[0])
    total_n = int(one_counts.loc[one_counts.target == "y_cardio", "n"].iloc[0])
    cardio_rate = cardio_1y / total_n
    n100 = math.ceil(100 / cardio_rate)
    n200 = math.ceil(200 / cardio_rate)
    n100_loss = math.ceil(n100 / .9)
    n200_loss = math.ceil(n200 / .9)

    one_auc = ONE / "nested_oof_roc.png"
    all_auc = ALL / "nested_oof_roc.png"
    one_cp_auc = ONE / "cp365_auc_comparison.png"
    all_cp_auc = ALL / "cp_all_auc_comparison.png"
    one_dca = ONE / "cp365_decision_curve.png"
    all_dca = ALL / "cp_all_decision_curve.png"

    html = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>cohort848纵向研究：影像增量价值与收集方案</title>
    <style>
    :root{{--ink:#1e2936;--blue:#174b70;--muted:#586b7c;--line:#d9e2ea;--wash:#f4f8fb;--accent:#247ba0;--gold:#fff4d6}}
    *{{box-sizing:border-box}}body{{margin:0;background:#f3f6f8;color:var(--ink);font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}}
    header{{background:linear-gradient(115deg,#123b5b,#277a9e);color:white;padding:42px max(24px,calc((100vw - 1220px)/2)) 36px}}
    header h1{{margin:0 0 8px;font-size:30px}}header p{{margin:5px 0;color:#e8f4fa;max-width:950px}}
    main{{max-width:1220px;margin:24px auto;padding:0 20px}}section,.card{{background:white;border:1px solid var(--line);border-radius:12px;padding:22px 24px;margin:18px 0;box-shadow:0 2px 8px #193c5510}}
    h2{{color:var(--blue);margin:0 0 14px;font-size:22px}}h3{{color:#255d7d;margin:20px 0 8px}}p{{margin:8px 0 13px}}.lead{{font-size:17px}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:18px 0}}.kpi{{background:var(--wash);border-left:4px solid var(--accent);padding:14px 16px;border-radius:6px}}.kpi b{{display:block;font-size:23px;color:var(--blue)}}
    .note{{background:var(--gold);border-left:5px solid #d69b18;padding:13px 16px;margin:14px 0;border-radius:4px}}.info{{background:#eaf4f9;border-left:5px solid var(--accent);padding:13px 16px;margin:14px 0;border-radius:4px}}
    .table-wrap{{overflow-x:auto}}table.data{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0 20px;min-width:850px}}table.data th,table.data td{{border:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}}table.data th{{background:#eaf1f6;color:#1c4967;position:sticky;top:0}}
    figure{{margin:18px 0}}figure img{{width:100%;height:auto;border:1px solid var(--line);border-radius:8px}}figcaption{{font-size:13px;color:var(--muted);margin-top:4px}}
    .cols{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}}.small{{font-size:13px;color:var(--muted)}}ul,ol{{padding-left:24px}}li{{margin:6px 0}}a{{color:#126b94}}.tag{{display:inline-block;background:#e8f2f7;color:#205c7a;padding:3px 8px;border-radius:99px;font-size:12px;margin-right:5px}}footer{{text-align:center;color:var(--muted);font-size:13px;padding:25px}}
    @media print{{body{{background:white}}section,.card{{box-shadow:none;break-inside:avoid}}header{{padding:22px}}}}
    </style></head><body>
    <header><h1>cohort848：影像增量价值与纵向研究收集方案</h1><p>汇总一年结局、全期事件结局的临床/CT/联合模型比较，并整合重复住院纵向队列的收集目标，供临床合作团队讨论。</p><p><span class="tag">848名患者</span><span class="tag">LASSO Logistic主分析</span><span class="tag">5折嵌套交叉验证</span><span class="tag">5月训练→2月验证</span></p></header>
    <main>
    <section><h2>摘要结论</h2><p class="lead">CT在全期呼吸事件和全期心肺并集上显示内部增量信号；一年心肺并集的增量较小，一年心血管事件的联合模型点估计较高但事件数少。跨来源留出验证的置信区间仍跨过无增益，因此当前结论应定位为<strong>值得前瞻验证的研究假设</strong>，尚不能称为已证实的临床增益。</p>
    <div class="grid"><div class="kpi"><b>+0.045</b>全期心肺并集内部 ΔAUC<br>95% CI 0.006–0.084</div><div class="kpi"><b>+0.057</b>全期呼吸事件内部 ΔAUC<br>95% CI 0.019–0.096</div><div class="kpi"><b>+0.013</b>一年心肺并集内部 ΔAUC<br>95% CI −0.026–0.051</div><div class="kpi"><b>31例</b>一年心血管事件<br>联合模型增益不确定</div></div>
    <div class="note"><b>口径：</b>全期心血管/呼吸事件包括双事件患者；全期心肺结局为两者并集。一年结局以 <code>y_resp</code>、<code>y_cardio</code> 及其并集定义。全期事件没有统一随访窗口，不能与一年风险模型直接当作同一目标比较。</div></section>

    <section><h2>1. 一年事件：临床、CT与联合模型</h2><p>临床基线为既往方案中的10项临床变量；CT模型为17项预选四轴特征；联合模型共27项。表中AUC为内部嵌套交叉验证的OOF AUC和95% bootstrap区间，外部列为5月训练、2月留出验证结果。</p>
    <div class="table-wrap">{html_table(one_table)}</div>{image_data(one_auc,"一年呼吸、心血管与心肺并集的内部OOF ROC")}
    <div class="cols">{image_data(one_cp_auc,"一年心肺并集AUC比较")}{image_data(one_dca,"一年心肺并集决策曲线")}</div>
    <div class="info"><b>解读：</b>一年心肺并集的联合模型内部AUC为0.584，临床基线为0.571；2月留出验证两者约为0.595和0.595，未显示可复现的增益。一年心血管结局联合模型内部AUC最高，但只有31个全队列事件；5月训练/2月验证的ΔAUC为+0.018，95% CI −0.050–0.079。</div>
    <h3>概率增量辅助指标（内部OOF）</h3><div class="table-wrap">{html_table(one_prob)}</div><p class="small">NRI/IDI为固定OOF预测的探索性比较；单独为正不等于临床净获益，需结合AUC、校准、决策曲线和独立验证。</p></section>

    <section><h2>2. 全期事件：临床、CT与联合模型</h2><p>全期事件分布为：无心肺事件347例、仅呼吸374例、仅心血管53例、双事件74例；因此总呼吸448例、总心血管127例、心肺并集501例。</p>
    <div class="table-wrap">{html_table(all_table)}</div>{image_data(all_auc,"全期呼吸、心血管与心肺并集的内部OOF ROC")}
    <div class="cols">{image_data(all_cp_auc,"全期心肺并集AUC比较")}{image_data(all_dca,"全期心肺并集决策曲线")}</div>
    <div class="info"><b>解读：</b>全期呼吸事件内部联合模型相对临床基线ΔAUC为+0.057；全期心肺并集为+0.045，均有内部信号。5月→2月验证中对应ΔAUC分别为+0.049和+0.055，但区间跨0。全期心血管事件联合模型未显示稳定增益：内部ΔAUC +0.025（95% CI −0.017–0.068），留出验证ΔAUC −0.013（−0.072–0.048）。</div>
    <h3>概率增量辅助指标（内部OOF）</h3><div class="table-wrap">{html_table(all_prob)}</div>
    <p>全期复合标签看起来比一年标签更容易观察到 CT 增量，但全期事件受随访时长、事件发现机会和队列来源影响。不能据此断言影像对长期风险预测更好；应优先完善事件日期和删失日期，再做生存/复发事件分析。</p></section>

    <section><h2>3. 建模与解释边界</h2><ul><li>三个模型块：临床变量10项、预选CT表型/影像组学特征17项、临床+CT共27项。CT特征沿用既往四轴筛选方案。</li><li>内部验证为按来源×结局分层的5折外层嵌套交叉验证，内层3折调参；三个特征块使用相同外层划分。留出验证固定为2026-05训练、2026-02测试。</li><li>临床基线不含主诊断代码，因此本报告回答的是CT相对既定临床变量的增量，不是相对临床变量+诊断代码的增量。</li><li>5月训练、2月验证是跨来源回溯验证，并非前瞻性或独立医院验证。心血管事件数较少，置信区间和模型排序都不稳定。</li><li>对照组是否完整观察满一年尚未确认；临床化验是否早于预测起点也需核查。此前用全队列结局挑选过的CT特征可能带来选择偏倚。</li></ul>
    <p class="small">DeLong p值为未校正的探索性比较；OOF bootstrap区间基于已生成的OOF预测，未完全计入重训模型的不确定性。AUC评估排序区分能力，不单独代表校准或临床价值。</p></section>

    <section><h2>4. 建议的纵向收集目标</h2><p class="lead">建立连续入组、以患者为单位的COPD CT队列，所有符合条件者都纳入，包括之后住院和未住院者。不要只选重复住院患者；这会丢失分母和无事件对照。</p>
    <div class="cols"><div><h3>预测起点与队列</h3><ul><li>稳定期主队列：基线CT日作为index date；急性住院期间CT另建出院后预测队列，以出院日为预测起点。</li><li>每位患者主分析使用一个基线CT；后续CT保留日期和扫描参数，作为动态影像分析数据。</li><li>所有基线临床变量和化验需记录采集日期，确保在预测起点之前。</li></ul></div><div><h3>结局和随访</h3><ul><li>主要：基线后365天首次非计划心肺住院。</li><li>次要：首次呼吸/心血管住院、30/90天再入院、365/730天重复住院次数及每人年住院率。</li><li>记录每次入院/出院日期、诊断码、计划性、转院/连续住院、事件类别和复核结果。</li><li>记录死亡日期、最后确认存活日期、随访截止日期和失访原因；目标随访24个月。</li></ul></div></div>
    <h3>推荐的数据表</h3><div class="table-wrap"><table class="data"><thead><tr><th>数据表</th><th>核心字段</th></tr></thead><tbody>
    <tr><td>患者主表</td><td>研究ID、年龄/性别、吸烟/包年、医院、COPD诊断与肺功能日期</td></tr>
    <tr><td>基线临床表</td><td>index日期、稳定/急性状态、既往1/2年住院、CCI、心衰/冠心病等共病、用药、肺功能、实验室值及测量日期</td></tr>
    <tr><td>CT表</td><td>扫描仪、kVp、层厚、重建核、剂量、增强/呼吸相、质控、分割软件版本、特征值</td></tr>
    <tr><td>住院事件表</td><td>每次episode一行：入院/出院日、主次诊断码、事件类别、计划性、转院/重复记录标志、医生复核</td></tr>
    <tr><td>随访表</td><td>核实日期、是否住院、院外覆盖范围、死亡/末次随访日期、失访和截止原因</td></tr>
    </tbody></table></div>
    <h3>分阶段招募规模</h3><ul><li><b>可行性阶段：</b>约1,000名连续入组患者，重点评估事件抽取、CT质控、随访完整率和变量缺失；先完成至少12个月随访，争取24个月。</li><li><b>心肺并集/呼吸：</b>按现有一年发生率粗算，约700–800名完整随访患者可积累约200个事件；须以新队列实际发生率更新。</li><li><b>心血管模型：</b>按现有31/848的一年事件率，100个首发事件约需{n100:,}名完整随访者，200个约需{n200:,}名；若预留10%失访，约需{n100_loss:,}或{n200_loss:,}名入组者。此为粗略事件数换算，不是正式最低样本量。</li><li>多次住院可用于复发事件率/事件间隔模型，但不能把多个事件当成独立患者。样本量应基于候选参数、发生率、预期模型表现和目标收缩程度正式计算；不只依赖“每变量10个事件”的经验法则。</li></ul>
    <p>复发住院分析可按研究问题评估计数过程或有序复发模型；验证时同一患者的所有记录必须留在同一侧。<a href="https://doi.org/10.1214/aos/1176345976">Andersen–Gill</a> 和 <a href="https://doi.org/10.1093/biomet/68.2.373">PWP</a> 是经典复发事件方法。样本量规划可参考 <a href="https://www.bmj.com/content/368/bmj.m441.full">Riley 等的预测模型样本量方法</a>，研究报告可参考 <a href="https://www.bmj.com/content/385/bmj-2023-078378">TRIPOD+AI</a>。</p>
    <h3>请合作团队确认</h3><ol><li>COPD纳入标准和稳定期CT规则；</li><li>呼吸/心血管事件诊断清单与住院episode去重规则；</li><li>主要结局是否定为365天首次非计划心肺住院；</li><li>是否能获取院外住院、死亡和末次随访日期；</li><li>单中心每年预计入组数及一年心血管事件发生率。</li></ol>
    <p>{link("cohort848_longitudinal_collection_plan.md", "打开纵向收集方案 Markdown 原文")}</p></section>

    <section><h2>5. 文件与复现材料</h2><ul>
    <li>{link("cohort848_one_year_incremental/cohort848_one_year_incremental_report.html", "一年事件增量分析详细报告")}</li>
    <li>{link("cohort848_all_event_incremental/cohort848_all_event_incremental_report.html", "全期事件增量分析详细报告")}</li>
    <li>{link("cohort848_one_year_incremental/nested_cv_metrics.csv", "一年内部验证指标 CSV")}</li>
    <li>{link("cohort848_one_year_incremental/may_train_feb_validate_metrics.csv", "一年跨来源验证指标 CSV")}</li>
    <li>{link("cohort848_all_event_incremental/nested_cv_metrics.csv", "全期内部验证指标 CSV")}</li>
    <li>{link("cohort848_all_event_incremental/may_train_feb_validate_metrics.csv", "全期跨来源验证指标 CSV")}</li>
    <li>{link("build_cohort848_longitudinal_summary_report.py", "本汇总网页生成脚本")}</li>
    </ul><p class="small">开发报告遵循透明报告原则；本报告用于研究设计和讨论，不用于患者级临床决策。TRIPOD+AI 提供回归与机器学习预测模型的报告清单建议。</p></section>
    <footer>cohort848 longitudinal summary · 自动汇总分析产物与讨论稿</footer></main></body></html>'''
    OUT.write_text(html, encoding="utf-8")
    print(f"Report written: {OUT}")


if __name__ == "__main__":
    main()
