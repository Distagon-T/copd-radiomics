"""Nested LASSO-SVM for two acute-exacerbation deployment strategies.

Strategy A: Label 0 versus (Label 1 + Label 2), an aggressive screening pool.
Strategy B: train only on Label 0 versus Label 2 and score held-out Label 1
patients with P(Label 2), creating a continuous risk score.
"""

from __future__ import annotations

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
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from lasso_svm_nested import CLASSES, INPUT, OUT, find_col, is_feature, safe_auc

SEED = 20260830
REPORT_DIR = OUT.parent / "strategy_ab"
FIG = REPORT_DIR / "figs"
SVM_PARAMS = list(ParameterGrid({"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}))


def bh_fdr(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p)
    if not ok.any(): return q
    ix = np.flatnonzero(ok); order = ix[np.argsort(p[ix])]; r = p[order] * len(order) / np.arange(1, len(order) + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q[order] = np.minimum(r, 1); return q


def screen_binary(X, y, names, max_candidates=30):
    rows=[]
    for j,name in enumerate(names):
        x=X[:,j]; ok=np.isfinite(x)
        if ok.sum()<max(20,int(.5*len(y))) or np.unique(x[ok]).size<2: continue
        try: auc=roc_auc_score(y[ok],x[ok]); p=stats.mannwhitneyu(x[ok & (y==0)],x[ok & (y==1)],alternative="two-sided").pvalue
        except Exception: continue
        rows.append({"feature":name,"auc":float(auc),"auc_best":max(float(auc),1-float(auc)),"p":float(p),"observed_fraction":float(ok.mean())})
    out=pd.DataFrame(rows)
    if out.empty: raise RuntimeError("No feature passed binary screening")
    out["fdr"]=bh_fdr(out.p.to_numpy()); ranked=out[out.fdr.fillna(1)<.05].sort_values(["auc_best","fdr"],ascending=[False,True])
    if ranked.empty: ranked=out.sort_values("auc_best",ascending=False)
    pool=ranked.head(250).feature.tolist(); mat=pd.DataFrame(X[:,[names.index(f) for f in pool]],columns=pool); mat=mat.apply(lambda c: c.fillna(c.median())); mat=mat.fillna(0); corr=mat.corr(method="spearman").abs().fillna(0); selected=[]
    for f in pool:
        if not selected or max(float(corr.loc[f,s]) for s in selected)<.90: selected.append(f)
        if len(selected)>=max_candidates: break
    if len(selected)<5: selected=pool[:min(max_candidates,len(pool))]
    out["selected_candidate"]=out.feature.isin(selected); out["selection_order"]=out.feature.map({f:i+1 for i,f in enumerate(selected)}); return selected,out.sort_values(["selected_candidate","selection_order","auc_best"],ascending=[False,True,False])


def fit_lasso(X,y,names):
    imp=SimpleImputer(strategy="median"); scale=StandardScaler(); z=scale.fit_transform(imp.fit_transform(X)); cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED); model=LogisticRegressionCV(Cs=12,cv=cv,penalty="l1",solver="saga",class_weight="balanced",scoring="neg_log_loss",max_iter=5000,n_jobs=-1,random_state=SEED); model.fit(z,y); coef=model.coef_[0]; keep=np.flatnonzero(np.abs(coef)>1e-7); keep=keep if len(keep) else np.argsort(np.abs(coef))[::-1][:min(3,len(names))]; return {"imp":imp,"scale":scale,"model":model,"selected":[names[i] for i in keep]}


def predict_lasso(b,X):
    z=b["scale"].transform(b["imp"].transform(X)); return b["model"].predict_proba(z)[:,1],b["model"].decision_function(z),b["model"].predict(z).astype(int)


def fit_svm(X,y,p,probability):
    imp=SimpleImputer(strategy="median"); scale=StandardScaler(); z=scale.fit_transform(imp.fit_transform(X)); model=SVC(kernel="rbf",C=p["C"],gamma=p["gamma"],probability=probability,class_weight="balanced",random_state=SEED); model.fit(z,y); return {"imp":imp,"scale":scale,"model":model}


def predict_svm(b,X):
    z=b["scale"].transform(b["imp"].transform(X)); proba=b["model"].predict_proba(z)[:,1] if b["model"].probability else None; return proba,b["model"].decision_function(z),b["model"].predict(z).astype(int)


def tune(X,y,names):
    scores={(p["C"],str(p["gamma"])):[] for p in SVM_PARAMS}; cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    for tr,va in cv.split(X,y):
        cand,_=screen_binary(X[tr],y[tr],names); ci=[names.index(f) for f in cand]; lb=fit_lasso(X[tr][:,ci],y[tr],cand); sel=lb["selected"]; si=[cand.index(f) for f in sel]
        for p in SVM_PARAMS:
            sb=fit_svm(X[tr][:,ci][:,si],y[tr],p,False); _,_,pred=predict_svm(sb,X[va][:,ci][:,si]); scores[(p["C"],str(p["gamma"]))].append(float(balanced_accuracy_score(y[va],pred)))
    means={k:float(np.mean(v)) for k,v in scores.items()}; key=max(means,key=means.get); return {"C":float(key[0]),"gamma":key[1] if key[1]=="scale" else float(key[1])},means


def binary_metrics(y, score, pred, threshold=.5):
    auc=safe_auc(y,score); cm=confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel(); sens=tp/(tp+fn) if tp+fn else np.nan; spec=tn/(tn+fp) if tn+fp else np.nan; fpr,tpr,thr=roc_curve(y,score); j=np.nanargmax(tpr-fpr); yt=float(thr[j]) if np.isfinite(thr[j]) else .5; yp=(score>=yt).astype(int); cmj=confusion_matrix(y,yp,labels=[0,1]); tn,fp,fn,tp=cmj.ravel(); return {"n":len(y),"auc":auc,"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro")),"sensitivity_at_.5":sens,"specificity_at_.5":spec,"youden_threshold":yt,"sensitivity_at_youden":tp/(tp+fn) if tp+fn else np.nan,"specificity_at_youden":tn/(tn+fp) if tn+fp else np.nan}


def auc_ci(y,score,n=1000):
    rng=np.random.default_rng(SEED); vals=[]
    for _ in range(n):
        ix=rng.integers(0,len(y),len(y)); v=safe_auc(y[ix],score[ix]);
        if np.isfinite(v): vals.append(v)
    return safe_auc(y,score),float(np.quantile(vals,.025)),float(np.quantile(vals,.975))


def plot_results(a,b,freq):
    FIG.mkdir(parents=True,exist_ok=True); paths=[]
    fig,ax=plt.subplots(figsize=(6,5)); y=a.binary_target.to_numpy(int); s=a.svm_score.to_numpy(float); fpr,tpr,_=roc_curve(y,s); ax.plot(fpr,tpr,lw=2,label=f"Strategy A AUC={safe_auc(y,s):.3f}"); ax.plot([0,1],[0,1],"k--"); ax.set(xlabel="False-positive rate",ylabel="Sensitivity",title="Strategy A: Label 0 vs Label 1+2 ROC"); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); p=FIG/"strategy_a_roc.png"; fig.savefig(p,dpi=180); plt.close(fig); paths.append(p)
    b02=b[b.Label.isin([0,2])]; yy=(b02.Label==2).astype(int).to_numpy(); ss=b02.svm_score.to_numpy(float); fig,ax=plt.subplots(figsize=(6,5)); fpr,tpr,_=roc_curve(yy,ss); ax.plot(fpr,tpr,lw=2,label=f"Label 0 vs 2 AUC={safe_auc(yy,ss):.3f}"); ax.plot([0,1],[0,1],"k--"); ax.set(xlabel="False-positive rate",ylabel="Sensitivity",title="Strategy B: pure Label 0 vs 2 ROC"); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); p=FIG/"strategy_b_roc_0_vs_2.png"; fig.savefig(p,dpi=180); plt.close(fig); paths.append(p)
    fig,ax=plt.subplots(figsize=(7,5)); colors={0:"#4c78a8",1:"#f2cf5b",2:"#e45756"}; labels={0:"Label 0",1:"Label 1 (not trained)",2:"Label 2"};
    for c in CLASSES: ax.hist(b.loc[b.Label==c,"risk_score_label2"],bins=np.linspace(0,1,21),alpha=.55,label=labels[c],color=colors[c],density=True)
    ax.axvspan(.4,.6,color="#999999",alpha=.2,label="gray zone 0.4–0.6"); ax.set(xlabel="Risk score = LASSO P(Label 2)",ylabel="Density",title="Strategy B continuous risk scores"); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout(); p=FIG/"strategy_b_risk_score_distribution.png"; fig.savefig(p,dpi=180); plt.close(fig); paths.append(p)
    top=freq.sort_values("frequency").tail(25); fig,ax=plt.subplots(figsize=(8,7)); ax.barh(top.feature,top.frequency,color="#9467bd"); ax.set(xlabel="Outer folds selected",title="LASSO selection stability"); ax.grid(axis="x",alpha=.2); fig.tight_layout(); p=FIG/"strategy_ab_lasso_selection_frequency.png"; fig.savefig(p,dpi=180); plt.close(fig); paths.append(p); return paths


def table(df, n=30):
    return df.head(n).to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}")


def main():
    REPORT_DIR.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True); df=pd.read_csv(INPUT,low_memory=False); pid=find_col(df,["PatientID","patient_id","Patient_ID"]); lab=find_col(df,["Label","label"]); cohort=find_col(df,["cohort","Cohort","sequence","序列"],False)
    if cohort is None: cohort="_cohort"; df[cohort]="pooled"
    names=[c for c in df.columns if is_feature(c)]; valid=pd.to_numeric(df[lab],errors="coerce").isin(CLASSES); work=df.loc[valid,[pid,cohort,lab]+names].copy(); work["Label"]=pd.to_numeric(work[lab],errors="coerce").astype(int); work["cohort"]=work[cohort].astype(str); work=work.drop_duplicates(pid).reset_index(drop=True); X=work[names].apply(pd.to_numeric,errors="coerce").to_numpy(float); y3=work.Label.to_numpy(int); groups=work.cohort.to_numpy(str)
    outer=GroupKFold(n_splits=work.cohort.nunique()); arows=[]; brows=[]; folds=[]; selections=[]
    for fold,(tr,te) in enumerate(outer.split(X,y3,groups),1):
        ya=(y3[tr]!=0).astype(int); pa,inner_a=tune(X[tr],ya,names); ca,_=screen_binary(X[tr],ya,names); ci=[names.index(f) for f in ca]; lb=fit_lasso(X[tr][:,ci],ya,ca); lsel=lb["selected"]; selections.extend({"fold":fold,"feature":f,"strategy":"A"} for f in lsel); si=[ca.index(f) for f in lsel]; sb=fit_svm(X[tr][:,ci][:,si],ya,pa,True); ap,ascore,apred=predict_svm(sb,X[te][:,ci][:,si]); alp,alscore,alpred=predict_lasso(lb,X[te][:,ci]); ya_test=(y3[te]!=0).astype(int); folds.append({"fold":fold,"strategy":"A","test_cohort":";".join(sorted(set(groups[te]))),"best_params":json.dumps(pa),"n_screened":len(ca),"n_lasso_selected":len(lsel),"inner_best_balanced_accuracy":max(inner_a.values()),**binary_metrics(ya_test,ascore,apred)});
        for i,ri in enumerate(te): arows.append({"row_index":int(ri),"PatientID":str(work.iloc[ri][pid]),"cohort":groups[ri],"Label":int(y3[ri]),"binary_target":int(y3[ri]!=0),"svm_score":float(ascore[i]),"svm_risk_probability":float(ap[i]),"lasso_score":float(alscore[i]),"lasso_risk_probability":float(alp[i]),"lasso_pred":int(alpred[i]),"predicted":int(apred[i])})
        tr02=tr[np.isin(y3[tr],[0,2])]; yb=(y3[tr02]==2).astype(int); pb,inner_b=tune(X[tr02],yb,names); cb,_=screen_binary(X[tr02],yb,names); cbi=[names.index(f) for f in cb]; lbb=fit_lasso(X[tr02][:,cbi],yb,cb); lselb=lbb["selected"]; selections.extend({"fold":fold,"feature":f,"strategy":"B"} for f in lselb); sib=[cb.index(f) for f in lselb]; sbb=fit_svm(X[tr02][:,cbi][:,sib],yb,pb,True); bp,bscore,bpred=predict_svm(sbb,X[te][:,cbi][:,sib]); blp,blscore,blpred=predict_lasso(lbb,X[te][:,cbi]); te02=np.isin(y3[te],[0,2]); yb_test=(y3[te][te02]==2).astype(int); folds.append({"fold":fold,"strategy":"B","test_cohort":";".join(sorted(set(groups[te]))),"best_params":json.dumps(pb),"n_screened":len(cb),"n_lasso_selected":len(lselb),"inner_best_balanced_accuracy":max(inner_b.values()),**binary_metrics(yb_test,bscore[te02],bpred[te02])});
        for i,ri in enumerate(te): brows.append({"row_index":int(ri),"PatientID":str(work.iloc[ri][pid]),"cohort":groups[ri],"Label":int(y3[ri]),"risk_score_label2":float(blp[i]),"lasso_score":float(blscore[i]),"lasso_pred_02":int(blpred[i]),"svm_risk_score":float(bp[i]),"svm_score":float(bscore[i]),"predicted_02":int(bpred[i])})
    a=pd.DataFrame(arows).sort_values("row_index").reset_index(drop=True); b=pd.DataFrame(brows).sort_values("row_index").reset_index(drop=True); a.to_csv(REPORT_DIR/"strategy_a_oof_predictions.csv",index=False,encoding="utf-8-sig"); b.to_csv(REPORT_DIR/"strategy_b_oof_risk_scores.csv",index=False,encoding="utf-8-sig"); fold_df=pd.DataFrame(folds); fold_df.to_csv(REPORT_DIR/"strategy_ab_loco_fold_metrics.csv",index=False,encoding="utf-8-sig")
    ya_all=a.binary_target.to_numpy(); b02=b[b.Label.isin([0,2])]; yb_all=(b02.Label==2).astype(int).to_numpy(); rows=[]
    for name,yv,scorev,predv in [("A_Label0_vs_1plus2_SVM",ya_all,a.svm_score.to_numpy(),a.predicted.to_numpy()),("A_Label0_vs_1plus2_LASSO",ya_all,a.lasso_score.to_numpy(),a.lasso_pred.to_numpy()),("B_Label0_vs_2_only_SVM",yb_all,b02.svm_score.to_numpy(),b02.predicted_02.to_numpy()),("B_Label0_vs_2_only_LASSO",yb_all,b02.lasso_score.to_numpy(),b02.lasso_pred_02.to_numpy())]:
        ci=auc_ci(yv,scorev); rows.append({**{"strategy":name,"auc_ci95":f"[{ci[1]:.3f},{ci[2]:.3f}]"},**binary_metrics(yv,scorev,predv)})
    summary=pd.DataFrame(rows); summary.to_csv(REPORT_DIR/"strategy_ab_summary.csv",index=False,encoding="utf-8-sig")
    l1=b[b.Label==1].risk_score_label2; l1sum=pd.DataFrame([{"n":len(l1),"mean":l1.mean(),"median":l1.median(),"q1":l1.quantile(.25),"q3":l1.quantile(.75),"p10":l1.quantile(.10),"p90":l1.quantile(.90),"proportion_below_0.4":float((l1<.4).mean()),"proportion_gray_0.4_0.6":float(((l1>=.4)&(l1<=.6)).mean()),"proportion_above_0.6":float((l1>.6).mean())}]); l1sum.to_csv(REPORT_DIR/"strategy_b_label1_risk_summary.csv",index=False,encoding="utf-8-sig"); byc=[]
    for coh,g in b.groupby("cohort"):
        g1=g.loc[g.Label==1,"risk_score_label2"]; byc.append({"cohort":coh,"n_total":len(g),"n_label1":int((g.Label==1).sum()),"label1_mean_risk":float(g1.mean()) if len(g1) else np.nan,"label1_median_risk":float(g1.median()) if len(g1) else np.nan,"label1_gray_zone_fraction":float(((g1>=.4)&(g1<=.6)).mean()) if len(g1) else np.nan})
    pd.DataFrame(byc).to_csv(REPORT_DIR/"strategy_b_label1_by_cohort.csv",index=False,encoding="utf-8-sig")
    sf=pd.DataFrame({"feature":names}); counts=Counter(x["feature"] for x in selections); sf["frequency"]=sf.feature.map(counts).fillna(0).astype(int); sf["selection_rate"]=sf.frequency/work.cohort.nunique(); sf.sort_values(["frequency","feature"],ascending=[False,True]).to_csv(REPORT_DIR/"strategy_ab_lasso_selection_frequency.csv",index=False,encoding="utf-8-sig"); paths=plot_results(a,b,sf); json.dump({"n":len(work),"n_features":len(names),"summary":summary.to_dict(orient="records"),"label1_risk_summary":l1sum.to_dict(orient="records"),"strategy_b_label1_by_cohort":byc},open(REPORT_DIR/"summary.json","w",encoding="utf-8"),ensure_ascii=False,indent=2); report=build_report(work,names,summary,fold_df,l1sum,sf,paths); (REPORT_DIR/"strategy_ab_report.html").write_text(report,encoding="utf-8"); (REPORT_DIR/"strategy_ab_report.md").write_text("# Strategy A/B LASSO-SVM\n\n完整解释和图表见 `strategy_ab_report.html`。",encoding="utf-8"); print(summary.to_string(index=False)); print("Label1 risk summary:"); print(l1sum.to_string(index=False)); print(f"report={REPORT_DIR/'strategy_ab_report.html'}")


def build_report(work,names,summary,fold_df,l1sum,sf,paths):
    imgs="".join(f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in paths); stable=sf.sort_values(["frequency","feature"],ascending=[False,True]).head(30); a_rows=summary[summary.strategy.str.startswith("A_")]; b_rows=summary[summary.strategy.str.startswith("B_")]
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>Strategy A/B LASSO SVM</title><style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;line-height:1.6;color:#222}}h1,h2{{color:#17365d}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 20px}}th,td{{border:1px solid #d9e2f3;padding:5px 7px}}th{{background:#eaf2f8}}figure{{display:inline-block;vertical-align:top;width:47%;margin:8px;text-align:center}}figure img{{max-width:100%;border:1px solid #ddd}}.note{{background:#fff7e6;border-left:4px solid #f0ad4e;padding:10px 14px}}.ok{{background:#e8f6e8;border-left:4px solid #2e9e5b;padding:10px 14px}}</style></head><body><h1>策略 A/B：LASSO → SVM 风险预警报告</h1><p>有效病例 {len(work)}，初始特征 {len(names)}。外层采用 2026-01/02/04/05 留一序列验证；内层重新筛选特征、LASSO 和 SVM 调参。</p><h2>1. 策略 A：Label 0 vs (Label 1 + Label 2)</h2><p>将任何结构易损或急性失代偿病例统一放入风险池，适合作为第一道高敏感度筛查。AUC 使用 decision score 计算。</p>{table(a_rows)}<p>当前默认 0.5 阈值和 Youden 阈值的敏感度/特异度见上表。Youden 阈值用于平衡敏感度与特异度，不一定是临床首选。</p><h2>2. 策略 B：只用 Label 0/2 训练，给 Label 1 连续打分</h2><p>训练集完全剔除 Label 1，仅学习稳定基线到急性失代偿的二元边界。推理时输出 <b>P(Label 2)</b>，Label 1 不参与训练，仅用于观察是否处于中间风险。</p>{table(b_rows)}{table(l1sum)}<div class='ok'>0.4–0.6 灰度区间是当前策略提出的探索性区间，不是经临床结局校准的阈值。若 Label 1 分数没有集中在中间区间，说明该连续映射假设尚未得到支持。</div><div class='note'>风险分（<code>risk_score_label2</code>）采用 <b>LASSO（L1 logistic）概率</b>：它是严格单调、数值稳定的 0–1 连续量，适合做连续风险定位。RBF-SVM 的 Platt 概率在 <code>class_weight='balanced'</code> 下会失校准（可能把稳定组概率整体推向高位），因此只用其 decision score 计算 AUC，不用于灰度区间判定。</div><h2>3. 各序列外层结果</h2>{table(fold_df,20)}<h2>4. LASSO选择稳定性</h2>{table(stable,30)}<h2>5. ROC和风险分布</h2>{imgs}<h2>6. 结果解读</h2><ul><li>策略 A 的 AUC 衡量识别“非稳定代偿期”的能力，实际应用应优先看高敏感度阈值下的特异度和误报量。</li><li>策略 B 的 AUC 只在未参与训练的 Label 0/2 测试病例上计算；Label 1 的核心指标不是 AUC，而是风险分数的中位数、IQR 和落入 0.4–0.6 的比例。</li><li>如果 Label 1 集中在灰度区，支持其作为过渡态的假设；如果分数偏向 0 或 1，可能说明 Label 1 更接近某一端、标签定义存在异质性，或影像特征不能表达该过渡态。</li><li>当前结果是跨序列验证，不等同于独立医院外部验证；扫描协议、疾病谱和标签来源变化仍可能导致性能下降。</li></ul><h2>7. 下一步临床验证</h2><p>策略 A 应以“可接受的漏诊率/敏感度”确定阈值，并报告每100例产生多少误报。策略 B 应以前瞻性随访的急性加重、住院或呼吸衰竭作为连续风险验证终点，并用校准曲线、决策曲线和外部队列检验 0.4–0.6 区间是否有实际意义。</p><p>机器可读结果包括两个策略的患者级 OOF 分数、各序列指标、Label 1 风险摘要、LASSO选择频率、bootstrap AUC CI 和 summary.json。</p></body></html>"""


if __name__ == "__main__": main()
