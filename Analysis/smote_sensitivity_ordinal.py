"""SMOTE sensitivity analysis for nested LASSO-SVM and XGBoost.

SMOTE is applied only after each training fold's feature screening and only to
that fold's training observations. The outer test cohort remains untouched.
Results are written beside the existing SVM/XGBoost reports and appended to
those reports as a sensitivity-analysis section.
"""

from __future__ import annotations

import base64
import html
import json
import warnings
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_curve
from sklearn.model_selection import GroupKFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from lasso_svm_nested import (
    CLASSES, INPUT, OUT, bh_fdr, find_col, is_feature, multiclass_metrics,
    safe_auc, safe_macro_ovr_auc, screen_features,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 20260830
FIG = OUT / "figs_smote"
CANDIDATE_FILE = Path(r"E:\DICOM\reports\feature_selection_ordinal_ae\selected_nonredundant_features.csv")
SVM_PARAMS = list(ParameterGrid({"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}))
XGB_PARAMS = list(ParameterGrid({"n_estimators": [100, 250], "max_depth": [2, 3], "learning_rate": [0.03, 0.1], "min_child_weight": [1]}))


def smote_resample(X, y):
    counts = np.bincount(y.astype(int), minlength=3)
    minority = int(counts[counts > 0].min())
    if minority < 2:
        return X, y
    sm = SMOTE(random_state=SEED, k_neighbors=min(5, minority - 1))
    return sm.fit_resample(X, y)


def preprocessing(X):
    imp = SimpleImputer(strategy="median")
    scale = StandardScaler()
    return imp, scale, scale.fit_transform(imp.fit_transform(X))


def fit_lasso_smote(X, y, names):
    imp = SimpleImputer(strategy="median")
    scale = StandardScaler()
    Xs = scale.fit_transform(imp.fit_transform(X))
    Xsm, ysm = smote_resample(Xs, y)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    model = LogisticRegressionCV(Cs=12, cv=inner, penalty="l1", solver="saga", multi_class="multinomial", scoring="neg_log_loss", max_iter=5000, n_jobs=-1, random_state=SEED)
    model.fit(Xsm, ysm)
    coef = model.coef_[:, :len(names)]
    keep = np.flatnonzero(np.max(np.abs(coef), axis=0) > 1e-7)
    if len(keep) == 0:
        keep = np.argsort(np.max(np.abs(coef), axis=0))[::-1][:min(3, len(names))]
    return {"imputer": imp, "scale": scale, "model": model, "selected": [names[i] for i in keep], "coef": coef}


def predict_lasso(bundle, X):
    z = bundle["scale"].transform(bundle["imputer"].transform(X))
    return bundle["model"].predict_proba(z), bundle["model"].decision_function(z), bundle["model"].predict(z).astype(int)


def fit_svc_smote(X, y, params, probability):
    imp = SimpleImputer(strategy="median")
    scale = StandardScaler()
    z = scale.fit_transform(imp.fit_transform(X))
    zsm, ysm = smote_resample(z, y)
    model = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], probability=probability, class_weight=None, random_state=SEED)
    model.fit(zsm, ysm)
    return {"imputer": imp, "scale": scale, "model": model}


def predict_svc(bundle, X):
    z = bundle["scale"].transform(bundle["imputer"].transform(X))
    return bundle["model"].predict_proba(z), bundle["model"].decision_function(z), bundle["model"].predict(z).astype(int)


def tune_svm(X, y, names):
    scores = {(p["C"], str(p["gamma"])): [] for p in SVM_PARAMS}
    inner_selected = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for train, val in cv.split(X, y):
        candidates, _ = screen_features(X[train], y[train], names)
        ci = [names.index(f) for f in candidates]
        lb = fit_lasso_smote(X[train][:, ci], y[train], candidates)
        selected = lb["selected"]
        si = [candidates.index(f) for f in selected]
        inner_selected.append(selected)
        for p in SVM_PARAMS:
            sb = fit_svc_smote(X[train][:, ci][:, si], y[train], p, False)
            z = sb["scale"].transform(sb["imputer"].transform(X[val][:, ci][:, si]))
            pred = sb["model"].predict(z)
            scores[(p["C"], str(p["gamma"]))].append(float(balanced_accuracy_score(y[val], pred)))
    means = {k: float(np.mean(v)) for k, v in scores.items()}
    key = max(means, key=means.get)
    best = {"C": float(key[0]), "gamma": key[1] if key[1] == "scale" else float(key[1])}
    return best, means


def fit_xgb_direct(X, y, params, probability=True):
    imp = SimpleImputer(strategy="median")
    z = imp.fit_transform(X)
    zsm, ysm = smote_resample(z, y)
    model = xgb.XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", tree_method="hist", device="cpu", n_jobs=1, random_state=SEED, verbosity=0, **params)
    model.fit(zsm, ysm)
    return {"imputer": imp, "model": model}


def predict_xgb(bundle, X):
    z = bundle["imputer"].transform(X)
    proba = bundle["model"].predict_proba(z)
    scores = bundle["model"].predict(z, output_margin=True)
    if np.asarray(scores).ndim == 1:
        scores = np.asarray(scores).reshape(-1, 3)
    classes = list(bundle["model"].classes_)
    order = [classes.index(c) for c in CLASSES]
    return proba[:, order], np.asarray(scores)[:, order], bundle["model"].predict(z).astype(int)


def tune_xgb(X, y, names):
    scores = {tuple(sorted(p.items())): [] for p in XGB_PARAMS}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for train, val in cv.split(X, y):
        candidates, _ = screen_features(X[train], y[train], names)
        ci = [names.index(f) for f in candidates]
        for p in XGB_PARAMS:
            bundle = fit_xgb_direct(X[train][:, ci], y[train], p)
            z = bundle["imputer"].transform(X[val][:, ci])
            pred = bundle["model"].predict(z).astype(int)
            scores[tuple(sorted(p.items()))].append(float(balanced_accuracy_score(y[val], pred)))
    means = {k: float(np.mean(v)) for k, v in scores.items()}
    key = max(means, key=means.get)
    return dict(key), means


def bootstrap(y, scores, model, n=1000):
    if isinstance(scores, pd.DataFrame):
        scores = scores.to_numpy(float)
    rng = np.random.default_rng(SEED); point=[safe_auc((y==c).astype(int),scores[:,c]) for c in CLASSES]; point.append(safe_macro_ovr_auc(y,scores)); vals=[[] for _ in range(4)]
    for _ in range(n):
        idx=rng.integers(0,len(y),len(y)); yy=y[idx]; ss=scores[idx]; vv=[safe_auc((yy==c).astype(int),ss[:,c]) for c in CLASSES]; vv.append(safe_macro_ovr_auc(yy,ss))
        for i,v in enumerate(vv):
            if np.isfinite(v): vals[i].append(v)
    names=["auc_ovr_0","auc_ovr_1","auc_ovr_2","auc_macro_ovr"]
    return pd.DataFrame([{ "model":model,"metric":m,"estimate":v,"ci95_low":np.quantile(s,.025),"ci95_high":np.quantile(s,.975),"n_boot":len(s)} for m,v,s in zip(names,point,vals)])


def plot_results(svm_oof, xgb_oof, freq):
    FIG.mkdir(parents=True,exist_ok=True); paths=[]; y=svm_oof.Label.to_numpy(int)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for c,ax in zip(CLASSES,axes):
        yy=(y==c).astype(int)
        for name,prefix,df,color in [("SVM","svm",svm_oof,"#d62728"),("XGBoost","xgb",xgb_oof,"#2ca02c")]:
            sc=df[f"{prefix}_s{c}"].to_numpy(float); fpr,tpr,_=roc_curve(yy,sc); ax.plot(fpr,tpr,lw=2,color=color,label=f"{name} AUC={safe_auc(yy,sc):.3f}")
        ax.plot([0,1],[0,1],"k--",lw=.8); ax.set(title=f"Label {c} vs rest",xlabel="False-positive rate",ylabel="True-positive rate"); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("Nested SMOTE OOF ROC"); fig.tight_layout(); p=FIG/"smote_nested_roc_svm_xgb.png"; fig.savefig(p,dpi=180,bbox_inches="tight"); plt.close(fig); paths.append(p)
    cm=confusion_matrix(y,svm_oof.svm_pred,labels=CLASSES); cmn=cm/cm.sum(axis=1,keepdims=True); fig,ax=plt.subplots(figsize=(5.2,4.4)); im=ax.imshow(cmn,cmap="Oranges",vmin=0,vmax=1)
    for i in range(3):
        for j in range(3): ax.text(j,i,f"{cm[i,j]}\n({cmn[i,j]:.1%})",ha="center",va="center",color="white" if cmn[i,j]>.5 else "black")
    ax.set(xticks=range(3),yticks=range(3),xlabel="Predicted label",ylabel="True label",title="SMOTE SVM confusion matrix"); fig.colorbar(im,ax=ax,label="Row proportion"); fig.tight_layout(); p=FIG/"smote_svm_confusion_matrix.png"; fig.savefig(p,dpi=180,bbox_inches="tight"); plt.close(fig); paths.append(p)
    top=freq.sort_values("frequency").tail(25); fig,ax=plt.subplots(figsize=(8.5,7)); ax.barh(top.feature,top.frequency,color="#9467bd"); ax.set(xlabel="Outer folds selected by LASSO",title="SMOTE LASSO selection stability"); ax.grid(axis="x",alpha=.2); fig.tight_layout(); p=FIG/"smote_lasso_selection_frequency.png"; fig.savefig(p,dpi=180,bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths


def append_to_report(path: Path, section: str):
    old=path.read_text(encoding="utf-8",errors="ignore") if path.exists() else "<!doctype html><html><body>"
    marker="<hr><h2>SMOTE sensitivity analysis</h2>"
    if marker in old:
        old=old.split(marker,1)[0]
    else:
        body="</body>" if "</body>" in old else "</html>"
        if body in old: old=old.rsplit(body,1)[0]
    path.write_text(old+section+"</body></html>",encoding="utf-8")


def main():
    OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(INPUT,low_memory=False); pid=find_col(df,["PatientID","patient_id","Patient_ID"]); label_col=find_col(df,["Label","label"]); cohort_col=find_col(df,["cohort","Cohort","sequence","序列"],False)
    if cohort_col is None: cohort_col="_cohort"; df[cohort_col]="pooled"
    cand_df=pd.read_csv(CANDIDATE_FILE); cand_col=find_col(cand_df,["feature","Feature","feature_name"]); names=[str(x) for x in cand_df[cand_col].dropna() if str(x) in df.columns and is_feature(str(x))]; valid=pd.to_numeric(df[label_col],errors="coerce").isin(CLASSES); work=df.loc[valid,[pid,cohort_col,label_col]+names].copy(); work["Label"]=pd.to_numeric(work[label_col],errors="coerce").astype(int); work["cohort"]=work[cohort_col].astype(str); work=work.drop_duplicates(pid).reset_index(drop=True)
    X=work[names].apply(pd.to_numeric,errors="coerce").to_numpy(float); y=work["Label"].to_numpy(int); groups=work["cohort"].to_numpy(str)
    outer=GroupKFold(n_splits=work.cohort.nunique()); svm_rows=[]; xgb_rows=[]; fold_rows=[]; selected=[]; xgb_imp=[]
    for fold,(train,test) in enumerate(outer.split(X,y,groups),1):
        best_svm,svm_inner=tune_svm(X[train],y[train],names); cand,_=screen_features(X[train],y[train],names); ci=[names.index(f) for f in cand]; lb=fit_lasso_smote(X[train][:,ci],y[train],cand); lsel=lb["selected"]; selected.extend({"fold":fold,"feature":f} for f in lsel); si=[cand.index(f) for f in lsel]; sb=fit_svc_smote(X[train][:,ci][:,si],y[train],best_svm,True); lp,ld,lpred=predict_lasso(lb,X[test][:,ci]); sp,sd,spred=predict_svc(sb,X[test][:,ci][:,si]); lp=lp[:,list(lb["model"].classes_)]; ld=ld[:,list(lb["model"].classes_)]; sp=sp[:,list(sb["model"].classes_)]; sd=sd[:,list(sb["model"].classes_)]
        lm=multiclass_metrics(y[test],lp,pred=lpred,scores=ld); sm=multiclass_metrics(y[test],sp,pred=spred,scores=sd); fold_rows.extend([{ "fold":fold,"test_cohort":";".join(sorted(set(groups[test]))),"model":"LASSO_SMOTE","best_params":json.dumps(best_svm),"n_screened":len(cand),"n_lasso_selected":len(lsel),"inner_best_balanced_accuracy":max(svm_inner.values()),**lm},{"fold":fold,"test_cohort":";".join(sorted(set(groups[test]))),"model":"SVM_SMOTE","best_params":json.dumps(best_svm),"n_screened":len(cand),"n_lasso_selected":len(lsel),"inner_best_balanced_accuracy":max(svm_inner.values()),**sm}])
        for i,row_i in enumerate(test): svm_rows.append({"row_index":int(row_i),"PatientID":str(work.iloc[row_i][pid]),"cohort":groups[row_i],"Label":int(y[row_i]),"lasso_pred":int(lpred[i]),"svm_pred":int(spred[i]),**{f"lasso_p{c}":float(lp[i,c]) for c in CLASSES},**{f"svm_p{c}":float(sp[i,c]) for c in CLASSES},**{f"lasso_s{c}":float(ld[i,c]) for c in CLASSES},**{f"svm_s{c}":float(sd[i,c]) for c in CLASSES}})
        best_xgb,xgb_inner=tune_xgb(X[train],y[train],names); xcand,_=screen_features(X[train],y[train],names); xi=[names.index(f) for f in xcand]; xb=fit_xgb_direct(X[train][:,xi],y[train],best_xgb); xp,xs,xpred=predict_xgb(xb,X[test][:,xi]); xm=multiclass_metrics(y[test],xp,pred=xpred,scores=xs); fold_rows.append({"fold":fold,"test_cohort":";".join(sorted(set(groups[test]))),"model":"XGBoost_SMOTE","best_params":json.dumps(best_xgb),"n_screened":len(xcand),"n_lasso_selected":0,"inner_best_balanced_accuracy":max(xgb_inner.values()),**xm})
        gain=np.asarray(xb["model"].feature_importances_,float); xgb_imp.extend({"fold":fold,"feature":f,"gain":float(v)} for f,v in zip(xcand,gain))
        for i,row_i in enumerate(test): xgb_rows.append({"row_index":int(row_i),"PatientID":str(work.iloc[row_i][pid]),"cohort":groups[row_i],"Label":int(y[row_i]),"xgb_pred":int(xpred[i]),**{f"xgb_p{c}":float(xp[i,c]) for c in CLASSES},**{f"xgb_s{c}":float(xs[i,c]) for c in CLASSES}})
    svm_oof=pd.DataFrame(svm_rows).sort_values("row_index").reset_index(drop=True); xgb_oof=pd.DataFrame(xgb_rows).sort_values("row_index").reset_index(drop=True); svm_oof.to_csv(OUT/"smote_nested_oof_predictions_loco.csv",index=False,encoding="utf-8-sig"); xgb_oof.to_csv(OUT/"smote_nested_xgb_oof_predictions_loco.csv",index=False,encoding="utf-8-sig")
    nested_metrics=pd.DataFrame([{ "model":"LASSO_SMOTE",**multiclass_metrics(y,svm_oof[[f"lasso_p{c}" for c in CLASSES]].to_numpy(),pred=svm_oof.lasso_pred.to_numpy(int),scores=svm_oof[[f"lasso_s{c}" for c in CLASSES]].to_numpy())},{"model":"SVM_SMOTE",**multiclass_metrics(y,svm_oof[[f"svm_p{c}" for c in CLASSES]].to_numpy(),pred=svm_oof.svm_pred.to_numpy(int),scores=svm_oof[[f"svm_s{c}" for c in CLASSES]].to_numpy())},{"model":"XGBoost_SMOTE",**multiclass_metrics(y,xgb_oof[[f"xgb_p{c}" for c in CLASSES]].to_numpy(),pred=xgb_oof.xgb_pred.to_numpy(int),scores=xgb_oof[[f"xgb_s{c}" for c in CLASSES]].to_numpy())}]); nested_metrics.to_csv(OUT/"smote_nested_pooled_metrics.csv",index=False,encoding="utf-8-sig")
    boot=pd.concat([bootstrap(y,svm_oof[[f"lasso_s{c}" for c in CLASSES]],"LASSO_SMOTE"),bootstrap(y,svm_oof[[f"svm_s{c}" for c in CLASSES]],"SVM_SMOTE"),bootstrap(y,xgb_oof[[f"xgb_s{c}" for c in CLASSES]],"XGBoost_SMOTE")],ignore_index=True); boot.to_csv(OUT/"smote_nested_auc_bootstrap_ci.csv",index=False,encoding="utf-8-sig")
    sf=pd.DataFrame({"feature":names}); ct=Counter(x["feature"] for x in selected); sf["frequency"]=sf.feature.map(ct).fillna(0).astype(int); sf["selection_rate"]=sf.frequency/work.cohort.nunique(); sf.sort_values(["frequency","feature"],ascending=[False,True]).to_csv(OUT/"smote_lasso_selection_frequency.csv",index=False,encoding="utf-8-sig"); pd.DataFrame(fold_rows).to_csv(OUT/"smote_nested_loco_fold_metrics.csv",index=False,encoding="utf-8-sig"); pd.DataFrame(xgb_imp).groupby("feature",as_index=False).agg(mean_gain=("gain","mean"),sd_gain=("gain","std"),folds_present=("fold","nunique")).fillna(0).sort_values("mean_gain",ascending=False).to_csv(OUT/"smote_xgb_feature_importance.csv",index=False,encoding="utf-8-sig")
    plots=plot_results(svm_oof,xgb_oof,sf); section="<hr><h2>SMOTE sensitivity analysis</h2><p>SMOTE nested sensitivity analysis: SMOTE was applied only within training folds after fold-specific feature selection and preprocessing; validation/test folds were untouched. Primary class-weight results remain above.</p>"+table_html(nested_metrics)+"<h3>SMOTE nested AUC bootstrap 95% CI</h3>"+table_html(boot)+"<h3>Plots</h3>"+"".join(f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in plots)
    append_to_report(OUT/"lasso_svm_report.html",section); append_to_report(OUT/"xgboost"/"xgboost_report.html",section); (OUT/"smote_sensitivity_report.html").write_text("<!doctype html><html><head><meta charset='utf-8'><style>body{font-family:Arial,'Microsoft YaHei';max-width:1400px;margin:30px auto;line-height:1.5}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd;padding:5px}th{background:#eef3f8}figure{display:inline-block;width:47%;vertical-align:top}figure img{max-width:100%}</style></head><body><h1>SMOTE nested sensitivity analysis</h1><p>本报告同时评估 SMOTE 后的 LASSO-SVM 和 XGBoost。SMOTE 只在每个训练折内部执行。</p>"+section+"</body></html>",encoding="utf-8")
    print(json.dumps({"n":len(work),"n_all_features":len(names),"metrics":nested_metrics.to_dict(orient="records"),"output":str(OUT)},ensure_ascii=False,indent=2))


def table_html(df):
    return df.to_html(index=False,border=0,classes="data",float_format=lambda x:f"{x:.4f}")


if __name__=="__main__": main()
