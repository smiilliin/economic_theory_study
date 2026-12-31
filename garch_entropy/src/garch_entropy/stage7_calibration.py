"""Stage7 Exp81–88 risk variance calibration on fixed historical cohort.

Every learned response and every standardization observation must satisfy
expiry < evaluation date. Missing Q never equals measured zero information.
Research-only local data, no trading/network. V_P and RV2 are same-horizon
log-return path variances, neither terminal distribution variance nor vol.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.special import logsumexp

EPS=1e-12
ALPHAS=(-2.,-1.,-.5,-.25,0.,.25,.5,1.,2.)
RHOS=(0.,.25,.5,.75,1.)
CLIPS=((.8,1.25),(.5,2.),(.25,4.),None)
SMOOTHS=(.25,.5,.75,1.)
OPTION_FEATURES={"down":"down_prob_diff","cvar":"fusion_cvar_delta","raw":"raw_kl","cg":"cg_kl_quantile",
                 "js":"js","w1":"wasserstein_std","downkl":"down_kl","kernel":"macro_kernel_down",
                 "vargap":"terminal_variance_gap","varratio":"terminal_variance_ratio","tailprem":"lower_tail_premium",
                 "esprem":"lower_tail_es_premium"}
OPTIONS=("down_prob_diff","fusion_cvar_delta")
CONTROLS=("garch_vol","garch_cvar","realized_vol","past_garch_error","recent_downside_vol","volatility_change")
REP=("R0","R1","R2_down","R2_cvar","R3_down","R3_cvar","R4_down","R5","R6","R6_matched","R7",
     "R1_qlike","R3_down_qlike","R3_cvar_qlike","R4_down_qlike","R5_qlike","R6_qlike","R6_matched_qlike","R7_qlike")
LEARN_COMMON=("R1","R3_down","R3_cvar","R4_down","R5","R6_matched","R7",
              "R1_qlike","R3_down_qlike","R3_cvar_qlike","R4_down_qlike","R5_qlike","R6_matched_qlike","R7_qlike")
MIN_DATES=3;MIN_OBS=8;INTERCEPT_DATES=2

def _alpha_name(a):return format(float(a),"+g")
def _number(a):return format(float(a),"g")

def prepare_panel(panel,epsilon=EPS):
    d=pd.DataFrame(panel).copy()
    for c in ("date","expiry"):
        d[c]=pd.to_datetime(d[c]).dt.normalize()
    if d.duplicated(["date","ticker"]).any():raise ValueError("duplicate date/ticker")
    if not ((d.expiry>d.date).all()):raise ValueError("expiry must be later than observation")
    if not (np.isfinite(d[["V_P","RV2"]]).all().all() and (d.V_P>0).all() and (d.RV2>=0).all()):
        raise ValueError("path variance forecasts/realizations must be finite and nonnegative")
    d["q_available"]=d.q_available.astype(str).str.lower().isin(["true","1"])
    d["y"]=np.log((d.RV2+epsilon)/(d.V_P+epsilon))
    # Retain audited earlier-error timing if available; assert strictly matured.
    if "past_garch_error_expiry" in d:
        exp=pd.to_datetime(d.past_garch_error_expiry,errors="coerce")
        if (d.past_garch_error.notna()&((exp>=d.date)|exp.isna())).any():raise ValueError("past error outcome not strictly matured")
    for c in set(OPTION_FEATURES.values())&set(d.columns):
        # Q-ineligible raw features must remain missing, not zero.
        d.loc[~d.q_available,c]=np.nan
    return d.sort_values(["date","ticker"]).reset_index(drop=True)

def mature_train(panel,date):
    """Strict label availability, including expiry==date EXCLUDED."""
    date=pd.Timestamp(date).normalize()
    return panel[(panel.expiry<date)&(panel.date<date)].copy()

def _complete_option(d,features):
    if not features:return np.ones(len(d),dtype=bool)
    return d.q_available.to_numpy(bool)&np.isfinite(d[list(features)].to_numpy(float)).all(axis=1)

def standardize_matched(panel,date,feature):
    """Fixed calibration scaler fitted on matured hard-Q raw observations."""
    train=mature_train(panel,date)
    train=train[_complete_option(train,[feature])]
    x=train[feature].to_numpy(float)
    out=dict(n_train=len(x),n_train_dates=int(train.date.nunique()),
             max_train_expiry=train.expiry.max() if len(train) else pd.NaT,
             mean=float(np.mean(x)) if len(x) else np.nan,
             std=float(np.std(x,ddof=0)) if len(x) else np.nan)
    out["ready"]=bool(out["n_train"]>=MIN_OBS and out["n_train_dates"]>=MIN_DATES and out["std"]>1e-12)
    return out

def _ridge_log(X,y,ridge):
    """Sum squared loss + ridge*||slopes||², no intercept penalty."""
    X,y=np.asarray(X,float),np.asarray(y,float)
    penalty=np.eye(X.shape[1])*ridge;penalty[0,0]=0.
    A=X.T@X+penalty
    b=np.linalg.lstsq(A,X.T@y,rcond=None)[0]
    residual=y-X@b
    return b,dict(success=bool(np.isfinite(b).all()),iterations=1,
                  gradient_norm=float(np.max(np.abs(X.T@(X@b-y)+penalty@b))),
                  condition_number=float(np.linalg.cond(A)),train_loss=float(np.mean(residual**2)),
                  log_smear=float(logsumexp(residual)-np.log(len(residual))))

def _fit_qlike(X,y,ridge,maxiter=100):
    """Convex log-link QLIKE. Damped Newton with analytical gradient/Hessian."""
    X,y=np.asarray(X,float),np.asarray(y,float);n=len(y)
    beta=np.zeros(X.shape[1]);beta[0]=logsumexp(y)-np.log(n)
    penal=np.r_[0.,np.full(X.shape[1]-1,float(ridge))]/n
    def obj(b):
        g=X@b; u=y-g
        if np.max(u)>500:return np.inf,None,None
        z=np.exp(u)
        val=float(np.mean(z-u-1)+.5*np.sum(penal*b*b))
        grad=X.T@(1-z)/n+penal*b
        H=(X*z[:,None]).T@X/n+np.diag(penal)
        return val,grad,H
    success=False;it=0
    for it in range(1,maxiter+1):
        value,gradient,H=obj(beta)
        if gradient is None:break
        if np.max(np.abs(gradient))<1e-9:success=True;break
        step=np.linalg.lstsq(H,gradient,rcond=None)[0]
        descent=float(gradient@step)
        if not np.isfinite(descent) or descent<=0:break
        scale=1.
        for _ in range(60):
            trial=beta-scale*step; new,_,_=obj(trial)
            if np.isfinite(new) and new<=value-1e-4*scale*descent:
                beta=trial;break
            scale*=.5
        else:
            if np.max(np.abs(gradient))<1e-7:success=True
            break
    value,gradient,H=obj(beta)
    if gradient is not None and np.max(np.abs(gradient))<1e-7:success=True
    return beta,dict(success=bool(success and np.isfinite(beta).all()),iterations=it,
                     gradient_norm=float(np.max(np.abs(gradient))) if gradient is not None else np.nan,
                     condition_number=float(np.linalg.cond(H)) if H is not None else np.nan,train_loss=value,log_smear=0.)

def fit_log(X,y,ridge=1.):return _ridge_log(X,y,ridge)
def fit_qlike(X,y,ridge=1.):return _fit_qlike(X,y,ridge)

def _spec(model,features=(),opt=(),family="learned",baseline="R0",ridge=1.,loss="log",smear=False,asym=False,
          train_mask=(),indicator=False,alpha=np.nan):
    return dict(model=model,features=list(features),opt=list(opt),family=family,baseline=baseline,ridge=ridge,loss=loss,
                smear=smear,asym=asym,train_mask=list(train_mask),indicator=indicator,alpha=alpha)

def model_specs(panel,include_intercept_matched=False):
    specs=[_spec("R0",family="original"),_spec("R1",family="intercept",ridge=0.),
           _spec("R1_smear",family="intercept",ridge=0.,smear=True),
           _spec("R1_qlike",family="intercept",ridge=0.,loss="qlike")]
    # Supplemental matched intercept gives the same hard-Q training sample as R3.
    # It uses only a shared scalar, not an option feature.
    if include_intercept_matched:
        specs.extend([_spec("R1_matched",family="intercept",ridge=0.,baseline="R1",train_mask=OPTIONS),
                      _spec("R1_matched_qlike",family="intercept",ridge=0.,baseline="R1_qlike",train_mask=OPTIONS,loss="qlike")])
    # Fixed grid, every signed alpha and available metric; aliases canonical +.5.
    for short,feature in OPTION_FEATURES.items():
        if feature not in panel:continue
        for a in ALPHAS:
            name=f"R2_{short}" if a==.5 and short in ("down","cvar") else f"R2_{short}_a{_alpha_name(a)}"
            specs.append(_spec(name,[feature],[feature],family="fixed",alpha=a))
    # Non-option comparator first, then matched and combined.
    specs.extend([_spec("R6",CONTROLS,baseline="R1"),
                  _spec("R6_smear",CONTROLS,baseline="R1",smear=True),
                  _spec("R6_qlike",CONTROLS,baseline="R1_qlike",loss="qlike"),
                  _spec("R6_matched",CONTROLS,baseline="R6",train_mask=OPTIONS),
                  _spec("R6_matched_qlike",CONTROLS,baseline="R6_qlike",train_mask=OPTIONS,loss="qlike")])
    for short,feature in OPTION_FEATURES.items():
        if feature not in panel:continue
        specs.append(_spec(f"R3_{short}",[feature],[feature],baseline="R1"))
        if short in ("down","cvar"):
            specs.append(_spec(f"R3_{short}_smear",[feature],[feature],baseline="R1_smear",smear=True))
            specs.append(_spec(f"R3_{short}_qlike",[feature],[feature],baseline="R1_qlike",loss="qlike"))
    specs.extend([_spec("R4_down",[OPTIONS[0]],[OPTIONS[0]],baseline="R1",asym=True),
                  _spec("R4_down_qlike",[OPTIONS[0]],[OPTIONS[0]],baseline="R1_qlike",asym=True,loss="qlike"),
                  _spec("R5",OPTIONS,OPTIONS,baseline="R1"),
                  _spec("R5_qlike",OPTIONS,OPTIONS,baseline="R1_qlike",loss="qlike"),
                  _spec("R5_smear",OPTIONS,OPTIONS,baseline="R1_smear",smear=True),
                  _spec("R7",CONTROLS+OPTIONS,OPTIONS,baseline="R6",train_mask=OPTIONS),
                  _spec("R7_qlike",CONTROLS+OPTIONS,OPTIONS,baseline="R6_qlike",train_mask=OPTIONS,loss="qlike"),
                  _spec("R7_smear",CONTROLS+OPTIONS,OPTIONS,baseline="R6_smear",train_mask=OPTIONS,smear=True),
                  _spec("R3_down_indicator",[OPTIONS[0]],[OPTIONS[0]],baseline="R1",indicator=True),
                  _spec("R7_indicator",CONTROLS+OPTIONS,OPTIONS,baseline="R6",indicator=True)])
    for model in ["R3_down","R3_cvar","R4_down","R5","R6","R7"]:
        base=next(s for s in specs if s["model"]==model)
        for lam in (.1,10.):
            specs.append(dict(base,model=model+"_ridge"+_number(lam),ridge=lam))
    return specs

def _raw_design(d,spec):
    if spec["asym"]:
        x=d[spec["features"][0]].to_numpy(float)
        a=np.column_stack([np.maximum(x,0.),np.maximum(-x,0.)])
        names=[spec["features"][0]+"_positive_raw",spec["features"][0]+"_negative_raw"]
    elif spec["features"]:
        a=d[spec["features"]].to_numpy(float).copy();names=list(spec["features"])
    else:
        a=np.empty((len(d),0));names=[]
    if spec["indicator"]:
        missing=~_complete_option(d,spec["opt"])
        a=np.column_stack([a,missing.astype(float)]);names+=["Q_missing_indicator"]
    return a,names

def _design(train,test,spec):
    raw,names=_raw_design(train,spec);pred,_=_raw_design(test,spec)
    if raw.shape[1]:
        center=[];scale=[];fill=[];inactive=[]
        for j,name in enumerate(names):
            f=raw[:,j];valid=f[np.isfinite(f)]
            # Indicator option basis uses training mean imputation plus explicit
            # Q-missing indicator, never source data zero imputation.
            is_option=name in spec["opt"] or (spec["asym"] and "raw" in name)
            v=float(np.mean(valid)) if len(valid) and spec["indicator"] and is_option else (float(np.median(valid)) if len(valid) else 0.)
            raw[:,j]=np.where(np.isfinite(f),f,v);pred[:,j]=np.where(np.isfinite(pred[:,j]),pred[:,j],v)
            mu=float(np.mean(raw[:,j]));sd=float(np.std(raw[:,j],ddof=0))
            active=bool(len(valid)>0 and sd>1e-12)
            center.append(mu);scale.append(sd);fill.append(v);inactive.append(not active)
            raw[:,j]=(raw[:,j]-mu)/sd if active else 0.
            pred[:,j]=(pred[:,j]-mu)/sd if active else 0.
    else:center=[];scale=[];fill=[];inactive=[]
    return np.column_stack([np.ones(len(raw)),raw]),np.column_stack([np.ones(len(pred)),pred]),names,center,scale,fill,inactive

def _date_rows(test,spec,base,coefrows,train):
    m=spec["model"];n=len(test);f=spec["family"]
    g=np.zeros(n);eligible=np.ones(n,dtype=bool);ready=False;success=False
    opt=spec["opt"];mask=spec["train_mask"] or opt
    train0=train.loc[np.isfinite(train.y)].copy()
    if mask and not spec["indicator"]:tr=train0[_complete_option(train0,mask)].copy()
    else:tr=train0
    if (opt or spec["train_mask"]) and not spec["indicator"]:eligible=_complete_option(test,mask)
    date=test.date.iloc[0]
    ntrain=len(tr);ndates=int(tr.date.nunique());mx=tr.expiry.max() if len(tr) else pd.NaT
    base_log=base.loc[test.index,"raw_log"].to_numpy(float) if base is not None else np.zeros(n)
    reason="";fitdiag={};xn=[]
    if f=="original":
        ready=True;success=True;g=np.zeros(n)
    elif f=="fixed":
        if ntrain:
            raw=tr[opt[0]].to_numpy(float);mu=float(np.mean(raw));sd=float(np.std(raw,ddof=0))
        else:mu=np.nan;sd=np.nan
        ready=ntrain>=MIN_OBS and ndates>=MIN_DATES and sd>1e-12
        if spec["alpha"]==0.:
            ready=True;success=True;g=np.zeros(n)
        elif ready:
            success=True;g[eligible]=spec["alpha"]*(test.loc[eligible,opt[0]].to_numpy(float)-mu)/sd
        else:reason="fixed_scaler_warmup_or_constant"
        coefrows.append(dict(date=date,model=m,coefficient=opt[0],beta=spec["alpha"],train_mean=mu,train_std=sd,
                             train_impute=np.nan,active=bool(ready),n_train=ntrain,n_train_dates=ndates,max_train_expiry=mx,
                             train_loss=np.nan,fit_success=bool(success),log_smearing=0.))
    else:
        required_dates=INTERCEPT_DATES if f=="intercept" else MIN_DATES
        ready=ntrain>=MIN_OBS and ndates>=required_dates
        if not ready:reason="maturity_warmup"
        else:
            X,Z,names,center,scale,fill,inactive=_design(tr,test,spec)
            if spec["loss"]=="qlike":beta,fitdiag=_fit_qlike(X,tr.y.to_numpy(),spec["ridge"])
            else:beta,fitdiag=_ridge_log(X,tr.y.to_numpy(),spec["ridge"])
            success=bool(fitdiag["success"])
            smear=fitdiag["log_smear"] if spec["smear"] else 0.
            if success:
                g=Z@beta+smear
                # Reject impossible numerical exponent, never hidden calibration clipping.
                if not np.isfinite(g).all() or np.max(np.abs(g))>650:success=False;reason="nonfinite_or_overflow_log_forecast"
            if not success and not reason:reason="solver_failure"
            for j,name in enumerate(["intercept"]+names):
                coefrows.append(dict(date=date,model=m,coefficient=name,beta=float(beta[j]),train_mean=0. if j==0 else center[j-1],
                    train_std=1. if j==0 else scale[j-1],train_impute=np.nan if j==0 else fill[j-1],active=True if j==0 else not inactive[j-1],
                    n_train=ntrain,n_train_dates=ndates,max_train_expiry=mx,train_loss=fitdiag["train_loss"],fit_success=success,
                    gradient_norm=fitdiag["gradient_norm"],condition_number=fitdiag["condition_number"],iterations=fitdiag["iterations"],
                    log_smearing=smear))
        if not ready:
            coefrows.append(dict(date=date,model=m,coefficient="warmup",beta=np.nan,n_train=ntrain,n_train_dates=ndates,
                                 max_train_expiry=mx,fit_success=False,active=False,log_smearing=np.nan))
    valid=np.asarray(eligible)&bool(ready and success)
    if f=="original":valid[:]=True
    # alpha=0 is definitionally R0 on every asset, regardless signal availability.
    if f=="fixed" and spec["alpha"]==0.:valid[:]=True
    fallback=~valid;g=np.where(valid,g,base_log)
    if f=="original":base_log=np.zeros(n)
    # Distinguish option-induced increments from common non-option calibrations.
    if opt or spec["train_mask"]:common=base_log.copy();increment=g-common
    else:common=g.copy();increment=np.zeros(n)
    out=pd.DataFrame({"date":test.date.to_numpy(),"ticker":test.ticker.to_numpy(),"expiry":test.expiry.to_numpy(),
                      "D":test.D.to_numpy(),"V_P":test.V_P.to_numpy(),"RV2":test.RV2.to_numpy(),"q_available":test.q_available.to_numpy(),
                      "model":m,"base_model":m,"family":f,"loss_fit":spec["loss"],"alpha":spec["alpha"],"ridge":spec["ridge"],
                      "smearing":spec["smear"],"fallback":fallback,"fallback_reason":np.where(valid,"",np.where(~eligible,"missing_Q_or_required_feature",reason or "training_not_ready")),
                      "model_ready":bool(ready and success),"learned_ready":valid,"n_train":ntrain,"n_train_dates":ndates,
                      "max_train_expiry":mx,"raw_log":g,"baseline_log":common,"option_increment":increment,
                      "option_model":bool(opt or spec["train_mask"]),"missing_policy":"indicator" if spec["indicator"] else "neutral",
                      "rho":1.,"clip_low":np.nan,"clip_high":np.nan,"smoothing":1.},index=test.index)
    return out

def _decorate(frame):
    x=frame.copy();v=np.exp(x.raw_log.to_numpy(float))
    if not np.isfinite(v).all() or np.any(v<=0):raise ValueError("invalid calibration multiplier")
    x["multiplier"]=v;x["variance_ratio"]=v;x["V_tilde"]=x.V_P*v
    return x

def _variant(base,name,rho=1.,clip=None,smoothing=1.,missing="neutral"):
    """Causal log-EWMA, separate common/increment terms. No outcome used."""
    x=base.copy();x["model"]=name;x["base_model"]=base.model.iloc[0]
    x["rho"]=rho;x["smoothing"]=smoothing;x["missing_policy"]=missing
    x["clip_low"]=np.nan if clip is None else clip[0];x["clip_high"]=np.nan if clip is None else clip[1]
    for ticker,sub in x.sort_values(["date","ticker"]).groupby("ticker"):
        prev_base=None;prev_inc=None;last_inc=0.;last_known=None
        for j,(i,r) in enumerate(sub.iterrows()):
            common=float(r.baseline_log);inc=float(r.option_increment)
            missing_q=bool(r.option_model and not r.q_available)
            if not missing_q and bool(r.option_model) and bool(r.learned_ready):
                last_inc=inc;last_known=j
            if missing_q:
                if missing=="zero":common=0.;inc=0.
                elif missing=="decay":inc=0. if last_known is None else last_inc*.5**(j-last_known)
                else:inc=0.
            c=common if prev_base is None else smoothing*common+(1-smoothing)*prev_base
            u=inc if prev_inc is None else smoothing*inc+(1-smoothing)*prev_inc
            if bool(r.option_model) and bool(r.fallback) and missing=="neutral":u=0.
            if missing_q and missing=="zero":c=0.;u=0.
            prev_base,prev_inc=c,u
            val=rho*(c+u)
            if clip is not None:val=float(np.clip(val,np.log(clip[0]),np.log(clip[1])))
            x.loc[i,"raw_log"]=val
            x.loc[i,"baseline_log"]=c;x.loc[i,"option_increment"]=u
    return _decorate(x)

def build_predictions(panel,epsilon=EPS,include_variants=True,return_coefficients=False,model_ids=None):
    """Full long forecast table; return_coefficients=True returns (pred,coef).
    All fit/preprocessing uses maturity-strict panel; no outcomes from test rows.
    """
    d=prepare_panel(panel,epsilon);models={};coefs=[]
    specs=model_specs(d,include_intercept_matched=model_ids is not None and any(m in ("R1_matched","R1_matched_qlike") for m in model_ids))
    if model_ids is not None:
        selected=set(model_ids);by={s["model"]:s for s in specs}
        if not selected<=set(by):raise ValueError("unknown base model IDs")
        while True:
            previous=len(selected)
            selected|={by[m]["baseline"] for m in selected}
            if len(selected)==previous:break
        specs=[s for s in specs if s["model"] in selected]
    for spec in specs:
        pieces=[]
        for date,test in d.groupby("date",sort=True):
            train=mature_train(d,date)
            base=models.get(spec["baseline"]) if spec["model"]!="R0" else None
            part=_date_rows(test,spec,base,coefs,train)
            pieces.append(part)
        models[spec["model"]]=_decorate(pd.concat(pieces).sort_index())
    # Nonoption information-missing matched policy; no correction when Q absent.
    if model_ids is None:
        x=models["R6"].copy();x["option_model"]=True;x["baseline_log"]=0.;x["option_increment"]=x.raw_log
        models["R6_Qmask"]=_variant(x,"R6_Qmask",missing="zero")
    if include_variants:
        reps=("R1","R2_down","R2_cvar","R3_down","R3_cvar","R4_down","R5","R6","R7","R7_qlike")
        for name in reps:
            if name not in models:continue
            base=models[name]
            for rho in RHOS[:-1]:
                models[name+"__rho"+_number(rho)]=_variant(base,name+"__rho"+_number(rho),rho=rho)
            for clip in CLIPS[:-1]:
                nm=name+"__clip"+_number(clip[0])+"_"+_number(clip[1])
                models[nm]=_variant(base,nm,clip=clip)
            for lam in SMOOTHS[:-1]:
                nm=name+"__smooth"+_number(lam);models[nm]=_variant(base,nm,smoothing=lam)
            if base.option_model.any():
                for policy,suffix in [("zero","Zero"),("decay","Decay")]:
                    nm=name+"__missing"+suffix;models[nm]=_variant(base,nm,missing=policy)
        # Small predeclared interaction grid: shrink + clipping for down fixed
        # and combined; not an ex-post selected full factorial.
        for name in ("R2_down","R7"):
            if name not in models:continue
            for rho in (.25,.5,.75):
                for clip in CLIPS[:-1]:
                    nm=name+"__rho"+_number(rho)+"_clip"+_number(clip[0])+"_"+_number(clip[1])
                    models[nm]=_variant(models[name],nm,rho=rho,clip=clip)
    pred=pd.concat(models.values(),ignore_index=True)
    pred["epsilon"]=epsilon
    # Outcomes used here ONLY for downstream scoring, after all predictions frozen.
    q=(pred.RV2+epsilon)/(pred.V_tilde+epsilon)
    pred["qlike"]=q-np.log(q)-1.
    pred["variance_sq_error"]=(pred.RV2-pred.V_tilde)**2
    pred["vol_sq_error"]=(np.sqrt(pred.RV2)-np.sqrt(pred.V_tilde))**2
    pred["ann_vol_sq_error"]=pred.vol_sq_error*252./pred.D
    pred["log_variance_sq_error"]=(np.log(pred.RV2+epsilon)-np.log(pred.V_tilde+epsilon))**2
    pred["variance_abs_error"]=np.abs(pred.RV2-pred.V_tilde)
    pred["variance_bias"]=pred.V_tilde-pred.RV2
    pred["realized_forecast_ratio"]=q
    if not (pd.to_datetime(pred.max_train_expiry).fillna(pd.Timestamp("1900-01-01"))<pd.to_datetime(pred.date)).all():
        raise AssertionError("future or same-date matured outcome used")
    if pred.duplicated(["model","date","ticker"]).any():raise AssertionError("duplicate model-date-ticker")
    if return_coefficients:return pred,pd.DataFrame(coefs)
    return pred



def _samples(pred):
    unique=pred[pred.model=="R0"][["date","ticker","q_available"]]
    ready=pred[pred.model.isin(LEARN_COMMON)]
    pivot=ready.pivot(index=["date","ticker"],columns="model",values="learned_ready")
    common=pivot.dropna().all(axis=1)
    common_keys=set(common[common].index)
    return {"all66":set(zip(unique.date,unique.ticker)),
            "hardQ44":set(zip(unique[unique.q_available].date,unique[unique.q_available].ticker)),
            "common_learned":common_keys}

def _subset(df,keys):
    return df[pd.MultiIndex.from_frame(df[["date","ticker"]]).isin(pd.MultiIndex.from_tuples(sorted(keys),names=["date","ticker"]))]

def score_summary(pred):
    rows=[];samples=_samples(pred)
    for name,keys in samples.items():
        if not keys:continue
        f=_subset(pred,keys)
        for model,g in f.groupby("model"):
            rows.append(dict(sample=name,model=model,n=len(g),dates=g.date.nunique(),q_count=int(g.q_available.sum()),
                  fallback_count=int(g.fallback.sum()),active_estimates=int(g.learned_ready.sum()),
                  mean_multiplier=float(g.multiplier.mean()),median_multiplier=float(g.multiplier.median()),
                  multiplier_min=float(g.multiplier.min()),multiplier_max=float(g.multiplier.max()),
                  QLIKE=float(g.qlike.mean()),variance_RMSE=float(np.sqrt(g.variance_sq_error.mean())),
                  volatility_RMSE=float(np.sqrt(g.vol_sq_error.mean())),
                  annualized_volatility_RMSE=float(np.sqrt(g.ann_vol_sq_error.mean())),
                  log_variance_RMSE=float(np.sqrt(g.log_variance_sq_error.mean())),
                  variance_MAE=float(g.variance_abs_error.mean()),mean_variance_bias=float(g.variance_bias.mean()),
                  mean_realized_forecast_ratio=float(g.realized_forecast_ratio.mean()),
                  family=g.family.iloc[0],loss_fit=g.loss_fit.iloc[0],rho=float(g.rho.iloc[0]),smoothing=float(g.smoothing.iloc[0]),
                  missing_policy=g.missing_policy.iloc[0],ridge=float(g.ridge.iloc[0]),alpha=float(g.alpha.iloc[0])))
    return pd.DataFrame(rows)

def paired_loss_bootstrap(a,b,loss,block=3,n_boot=4000,seed=7100):
    """Paired date-level circular moving blocks, preserving entire cross section."""
    m=a[["date","ticker",loss]].merge(b[["date","ticker",loss]],on=["date","ticker"],suffixes=("_new","_ref"),validate="one_to_one")
    m=m.replace([np.inf,-np.inf],np.nan).dropna()
    m["diff"]=m[loss+"_new"]-m[loss+"_ref"]
    daily=m.groupby("date").agg(total=("diff","sum"),count=("diff","size"))
    n=len(daily)
    if n<2:return dict(n=len(m),dates=n,delta=np.nan,ci_low=np.nan,ci_high=np.nan,p_boot_centered=np.nan,effective_block=0)
    B=min(block,n);rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(n_boot,int(np.ceil(n/B))))
    idx=((starts[:,:,None]+np.arange(B))%n).reshape(n_boot,-1)[:,:n]
    t=daily.total.to_numpy();c=daily["count"].to_numpy()
    sims=t[idx].sum(axis=1)/c[idx].sum(axis=1)
    obs=float(t.sum()/c.sum())
    p=float((1+np.count_nonzero(np.abs(sims-obs)>=abs(obs)))/(n_boot+1))
    return dict(n=len(m),dates=n,delta=obs,ci_low=float(np.quantile(sims,.025)),ci_high=float(np.quantile(sims,.975)),
                p_boot_centered=p,effective_block=B)

def holm(df,groups):
    out=df.copy();out["p_holm"]=np.nan
    for _,g in out.groupby(groups,dropna=False):
        x=g[g.p_boot_centered.notna()].p_boot_centered.sort_values()
        if len(x):out.loc[x.index,"p_holm"]=np.minimum(1.,np.maximum.accumulate((len(x)-np.arange(len(x)))*x.to_numpy()))
    return out

def paired_analysis(pred,samples=None):
    if samples is None:samples=_samples(pred)
    models={m:g for m,g in pred[pred.model.isin(REP)].groupby("model")}
    boot=[];inc=[]
    for sample,keys in samples.items():
        if not keys:continue
        reference=_subset(models["R0"],keys)
        for model,g in models.items():
            if model=="R0":continue
            a=_subset(g,keys)
            for loss in ("qlike","ann_vol_sq_error","variance_sq_error","log_variance_sq_error"):
                for block in (1,2,3,4):
                    boot.append(dict(family="representative_vs_R0",sample=sample,model=model,reference="R0",
                        loss=loss,block=block,n_boot=4000,seed=7100,**paired_loss_bootstrap(a,reference,loss,block)))
    for loss_model in ("log","qlike"):
        mnew="R7" if loss_model=="log" else "R7_qlike"
        mref="R6_matched" if loss_model=="log" else "R6_matched_qlike"
        a=models[mnew];b=models[mref]
        aa=a[a.learned_ready&a.q_available];bb=b[b.learned_ready&b.q_available]
        key=set(zip(aa.date,aa.ticker))&set(zip(bb.date,bb.ticker))
        aa=_subset(aa,key);bb=_subset(bb,key)
        chk=aa[["date","ticker","n_train","n_train_dates","max_train_expiry"]].merge(bb[["date","ticker","n_train","n_train_dates","max_train_expiry"]],on=["date","ticker"],suffixes=("_7","_6"))
        matched=bool((chk.n_train_7==chk.n_train_6).all() and (chk.n_train_dates_7==chk.n_train_dates_6).all() and
                     (chk.max_train_expiry_7==chk.max_train_expiry_6).all())
        if not matched:raise AssertionError("R6/R7 matched training cohort counts differ")
        for loss in ("qlike","ann_vol_sq_error","variance_sq_error","log_variance_sq_error"):
            for block in (1,2,3,4):
                res=paired_loss_bootstrap(aa,bb,loss,block)
                row=dict(family="incremental_option_vs_matched_nonoption",sample="paired_ready_Q",model=mnew,reference=mref,
                         loss=loss,block=block,n_boot=4000,seed=7100,identical_train_counts_and_dates=matched,
                         combined_loss_mean=float(aa[loss].mean()),nonoption_loss_mean=float(bb[loss].mean()),**res)
                inc.append(row);boot.append(row)
    boot=holm(pd.DataFrame(boot),["family","sample","loss","block"])
    # Development sample only; R7 matched vs R6 direct compare, same predictors except Q.
    inc=boot[boot.family=="incremental_option_vs_matched_nonoption"].copy()
    return boot,inc

def qlike_comparison(pred):
    samples=_samples(pred);rows=[]
    for log in ("R1","R3_down","R3_cvar","R4_down","R5","R6","R6_matched","R7"):
        a=pred[pred.model==log];b=pred[pred.model==log+"_qlike"]
        for sample,keys in samples.items():
            aa=_subset(a,keys);bb=_subset(b,keys)
            if not len(aa):continue
            rows.append(dict(sample=sample,log_model=log,qlike_model=log+"_qlike",n=len(aa),
                             log_QLIKE=float(aa.qlike.mean()),direct_QLIKE=float(bb.qlike.mean()),
                             delta_QLIKE=float(bb.qlike.mean()-aa.qlike.mean()),
                             log_annualized_vol_RMSE=float(np.sqrt(aa.ann_vol_sq_error.mean())),
                             direct_annualized_vol_RMSE=float(np.sqrt(bb.ann_vol_sq_error.mean())),
                             log_fallback=int(aa.fallback.sum()),direct_fallback=int(bb.fallback.sum())))
    return pd.DataFrame(rows)

def _plots(pred,coefs,summary,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs=summary[summary["sample"]=="hardQ44"]
    g=pred[(pred.model.isin(["R0","R1","R2_down","R3_down","R3_down_qlike","R7"]))&pred.q_available]
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,(name,d) in zip(axes.flat,g.groupby("model")):
        x=np.sqrt(d.V_tilde*252/d.D);y=np.sqrt(d.RV2*252/d.D)
        ax.scatter(x,y,s=12,alpha=.65);hi=max(x.max(),y.max());ax.plot([0,hi],[0,hi],"k--",lw=.8)
        ax.set(title=name,xlabel="Forecast vol (annualized)",ylabel="Realized vol")
    fig.tight_layout();fig.savefig(out/"risk_calibration_scatter.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for name,d in pred[pred.model.isin(REP[:11])].groupby("model"):
        z=d.groupby("date").multiplier.mean()
        ax.plot(z.index,z.values,"o-",label=name,lw=1.)
    ax.set(ylabel="Cross-section mean variance multiplier",xlabel="Observation date");ax.legend(ncol=3,fontsize=7)
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/"variance_multiplier_time_series.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for name in ["R3_down","R7"]:
        ax=axes[0 if name=="R3_down" else 1]
        for coef,d in coefs[(coefs.model==name)&(coefs.coefficient!="warmup")].groupby("coefficient"):
            ax.plot(d.date,d.beta,"o-",label=coef,lw=1.)
        ax.set(title=name,xlabel="Observation date",ylabel="Standardized coefficient");ax.legend(fontsize=6)
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/"calibration_coefficient_paths.png",dpi=140);plt.close(fig)
    f=rs[rs.model.isin(REP)].sort_values("QLIKE",ascending=False)
    fig,axes=plt.subplots(1,2,figsize=(11,6))
    axes[0].barh(f.model,f.QLIKE);axes[0].set(title="44 hard-Q cohort",xlabel="QLIKE")
    axes[1].barh(f.model,f.annualized_volatility_RMSE);axes[1].set(title="44 hard-Q cohort",xlabel="Annualized volatility RMSE")
    fig.tight_layout();fig.savefig(out/"calibration_model_scores.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for name in ["R3_down","R7","R2_down"]:
        names=[name]+[name+"__rho"+_number(r) for r in RHOS[:-1]]
        f=rs[rs.model.isin(names)].sort_values("rho")
        axes[0].plot(f.rho,f.QLIKE,"o-",label=name);axes[1].plot(f.rho,f.annualized_volatility_RMSE,"o-",label=name)
    axes[0].set(xlabel="rho",ylabel="QLIKE");axes[1].set(xlabel="rho",ylabel="Annualized volatility RMSE")
    for ax in axes:ax.legend()
    fig.tight_layout();fig.savefig(out/"calibration_shrinkage_scores.png",dpi=140);plt.close(fig)

def export(panel,output="research_results_stage7"):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    pred,coefs=build_predictions(panel,return_coefficients=True)
    pred.to_csv(out/"variance_calibration_history.csv",index=False)
    coefs.to_csv(out/"calibration_coefficients_history.csv",index=False)
    print("Calibration factors saved",len(pred),"rows",pred.model.nunique(),"models",flush=True)
    summary=score_summary(pred)
    summary.to_csv(out/"calibration_model_summary.csv",index=False)
    summary.to_csv(out/"risk_forecast_comparison.csv",index=False)
    qc=qlike_comparison(pred);qc.to_csv(out/"qlike_comparison.csv",index=False)
    boot,inc=paired_analysis(pred)
    boot.to_csv(out/"risk_forecast_paired_bootstrap.csv",index=False)
    inc.to_csv(out/"incremental_information_scores.csv",index=False)
    for i in range(81,89):(out/f"Exp{i}").mkdir(parents=True,exist_ok=True)
    boot.to_csv(out/"Exp87"/"paired_bootstrap_results.csv",index=False)
    _plots(pred,coefs,summary,out)
    cfg=dict(epsilon=EPS,strict_maturity="expiry < observation date",minimum_dates=MIN_DATES,
             minimum_observations=MIN_OBS,intercept_minimum_dates=INTERCEPT_DATES,
             alpha_grid=ALPHAS,rho_grid=RHOS,clip_multipliers=CLIPS,ewma_new_weight=SMOOTHS,
             ridge_base=1.,ridge_sensitivity=[.1,10.],option_features=OPTION_FEATURES,nonoption_controls=CONTROLS,
             representative=REP,common_learned=LEARN_COMMON,bootstrap_seed=7100,bootstrap_replicates=4000,block_lengths=[1,2,3,4])
    (out/"Exp81"/"calibration_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    sample_counts={k:len(v) for k,v in _samples(pred).items()}
    summary_text=summary[(summary["sample"]=="common_learned")&summary.model.isin(REP)][["model","n","QLIKE","annualized_volatility_RMSE","fallback_count"]].to_string(index=False)
    note=f"""# Exp81–88 Risk calibration — actual Stage4 pilot, no independent holdout

P is path expected cumulative conditional log-return variance, RV2 realized
sum of squared future daily log returns, same horizon D. Unit of variance
multipliers is variance, NOT standard deviation. EPS 1e-12 used in log ratio
and metric numerical stabilization. Annualized vol RMSE reported separately
from horizon-vol RMSE (annualization sqrt(252/D)).

All model training AND feature scaling strictly uses expiry < current
observation date, even if prior observed feature available earlier. Same-date
expiry excluded. P-only intercept min 2 mature dates and >=8 rows, all other
learned and fixed scaling min 3 mature dates and >=8 rows. Ridge λ=1 on sum
squared loss slopes, intercept unpenalized, λ=.1 and 10 sensitivity. Fit scaler
current date only on its matured training sample, population standard deviation,
no z clipping. Constant feature dropped. Nonoption missing feature imputed by
mature training median; explicit Q-missing indicator model uses train mean for
missing option features and distinct binary indicator. Raw Q data never
imputed as measured zero. Missing Q baseline: fixed R2→R0; single/asymmetric/
multi-option model→R1 common intercept; combined R7→R6 full non-option.
Before readiness or optimizer failure fallbacks marked. R6_matched trains only
same complete hard-Q feature cohorts as R7 and uses R6 full on missing Q.
R6_Qmask nonoption matched missingness diagnostic. Learned models not ready
not represented as fitted; all66 operational fallback comparison distinct
from common learned evaluation. Asymmetric split positive/negative raw signed
I before training column scaling, respecting raw zero threshold.

Log variance calibration via analytical ridge. Smearing log mean exp of
in-sample matured training residuals as separate variant. QLIKE direct log-link
uses analytic convex gradient/Hessian with damped Newton, fixed ridge penalty.
No performance-selected parameters. Exp88 tests one-factor shrink, bounded
variance multipliers, causal EWMA of common and incremental log correction
separately, missing-zero and past-decayed increment (half per observation),
plus limited predeclared shrink×clip interactions R2_down/R7. Missing neutral
forces incremental correction off, not zero measured divergence. Indicator
models estimated from all mature rows with explicit Q-missing indicator.
Unbounded means no output economic clip; nonfinite forecasts fall back.

Primary evaluations: {sample_counts}. Full operational 66, Q44 and common
learned rows. Descriptive grid results all preserved. Paired moving circular
date blocks preserve date cross section, 4,000 resamples, block lengths 1–4
(3 representative), centered approximate two-sided p, Holm family of
predeclared representative comparisons; separate incremental R7 vs identical
Q-matched R6 training/development rows. Exploratory, low temporal sample
size, already-reused pilot. No claim of independent external validity.

## Common learned sample
```
{summary_text}
```
"""
    for i in range(81,89):
        (out/f"Exp{i}"/"calibration_methodology.md").write_text(note,encoding="utf-8")
    print("Samples",sample_counts,flush=True)
    print(summary_text,flush=True)
    print(inc[(inc.block==3)&(inc.loss=="qlike")][["model","reference","n","dates","delta","ci_low","ci_high","p_holm"]].to_string(index=False),flush=True)
    return pred,summary

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--panel",type=Path,default=Path("research_results_stage7/garch_risk_forecast_errors.csv"))
    ap.add_argument("--output",type=Path,default=Path("research_results_stage7"))
    a=ap.parse_args();export(pd.read_csv(a.panel),a.output)




