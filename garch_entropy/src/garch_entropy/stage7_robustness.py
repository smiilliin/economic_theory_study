"""Exp97 placebo and operator perturbation: local cached data only.

Predeclared seeds, matching masks, strictly maturity-complete training.
"""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
from pathlib import Path
import numpy as np
import pandas as pd
from .stage6_sensitivity import contexts,covariance,covariance_perturb,safe

OUT=Path("research_results_stage7")
SEEDS=tuple(range(9700,9800))
MIN_PRIOR_DATES=3
MIN_TRAIN_ROWS=8
RIDGE=1.
FIXED_ALPHA=.5
EQ=np.full(6,1/6)
EPS=1e-12

def panel():
    df=pd.read_csv(OUT/"garch_risk_forecast_errors.csv").rename(columns={"V_P":"vp","RV2":"rv","q_available":"hard_q"})
    df=df.sort_values(["date","ticker"]).reset_index(drop=True)
    assert len(df)==66 and df.hard_q.sum()==44 and df.date.nunique()==11
    return df
def standardize(raw,dates,expiry,min_dates=MIN_PRIOR_DATES):
    """Current mature-date training scaler; all normalization strictly maturity-safe."""
    raw=np.asarray(raw,float);dates=np.asarray(dates);expiry=np.asarray(expiry)
    z=np.full(len(raw),np.nan)
    for d in sorted(set(dates)):
        train=(expiry<d)&(dates<d)&np.isfinite(raw)
        past=raw[train]
        cur=(dates==d)&np.isfinite(raw)
        if len(np.unique(dates[train]))<min_dates or len(past)<MIN_TRAIN_ROWS or np.std(past)<EPS:continue
        z[cur]=(raw[cur]-np.mean(past))/np.std(past)
    return z

def shock(raw,dates,tickers,kind,seed):
    """Same current raw option mask, except lag and strictly-past first date.
    Training-scale transform applied independently after generating pseudo-signals.
    """
    raw=np.asarray(raw,float);dates=np.asarray(dates);tickers=np.asarray(tickers)
    rng=np.random.default_rng(seed)
    out=np.full(len(raw),np.nan);ds=sorted(set(dates))
    for i,d in enumerate(ds):
        ix=np.flatnonzero((dates==d)&np.isfinite(raw));current=raw[ix]
        if not len(ix):continue
        if kind=="permutation":
            out[ix]=rng.permutation(current)
        elif kind=="past_random":
            hist=raw[(dates<d)&np.isfinite(raw)]
            if len(hist):out[ix]=rng.choice(hist,len(ix),replace=True)
        elif kind=="matched_noise":
            # Exact observed date-wise mean/sd; asset-specific mapping is random.
            u=rng.normal(size=len(ix))
            out[ix]=current.mean() if len(ix)<2 or current.std()<EPS else current.mean()+current.std()*(u-u.mean())/u.std()
        elif kind=="lag":
            if i==0:continue
            for j in ix:
                k=np.flatnonzero((dates==ds[i-1])&(tickers==tickers[j]))
                if len(k)==1 and np.isfinite(raw[k[0]]):out[j]=raw[k[0]]
        else:raise ValueError(kind)
    return out

def fit_predict(df,raw,model):
    """Replicate representative Stage7 R1/R2/R3, with matched raw masks.
    Mature label cutoff strict expiry < observation. R3 current-date pooled complete
    train scaler, ridge sum-loss lambda 1, unpenalized intercept; R1 fallback.
    """
    dates=df.date.to_numpy();expiry=df.expiry.to_numpy();vp=df.vp.to_numpy(float);rv=df.rv.to_numpy(float)
    y=np.log((rv+EPS)/(vp+EPS));pred=np.ones(len(df));mature_n=np.zeros(len(df),int)
    eligible=np.zeros(len(df),bool);beta=np.full(len(df),np.nan)
    raw=np.asarray(raw,float)
    for d in sorted(set(dates)):
        ix=np.flatnonzero(dates==d)
        train=(expiry<d)&(dates<d)&np.isfinite(y)
        n=int(train.sum());mature_n[ix]=n
        warm=(n>=MIN_TRAIN_ROWS and np.unique(dates[train]).size>=2)
        intercept=float(y[train].mean()) if warm else 0.
        if model=="R0":continue
        if model=="R1":
            pred[ix]=np.exp(intercept);eligible[ix]=warm;continue
        if model not in ("R2_fixed","R3_learned","R6_masked"):raise ValueError(model)
        m=train&np.isfinite(raw)
        ready=(m.sum()>=MIN_TRAIN_ROWS and np.unique(dates[m]).size>=MIN_PRIOR_DATES)
        if model!="R2_fixed":pred[ix]=np.exp(intercept)
        if not ready or np.std(raw[m])<EPS:continue
        x=(raw[m]-np.mean(raw[m]))/np.std(raw[m])
        xx=ix[np.isfinite(raw[ix])]
        z=(raw[xx]-np.mean(raw[m]))/np.std(raw[m])
        if model=="R2_fixed":
            pred[xx]=np.exp(FIXED_ALPHA*z);eligible[xx]=True
        else:
            yy=y[m];xc=x-x.mean();slope=float(xc@(yy-yy.mean())/(xc@xc+RIDGE))
            b=float(yy.mean()-slope*x.mean())
            pred[xx]=np.exp(b+slope*z);beta[xx]=slope;eligible[xx]=True
    if np.any(~np.isfinite(pred)) or np.any(pred<=0):raise ValueError("invalid ratio")
    return pred,eligible,mature_n,beta

def loss_metrics(df,mult,mask):
    y=df.rv.to_numpy(float)[mask];p=df.vp.to_numpy(float)[mask]*mult[mask]
    annual=np.sqrt(252/df.horizon.to_numpy(float)[mask])
    if not len(y):return dict(n=0,qlike=np.nan,variance_rmse=np.nan,volatility_rmse=np.nan,annual_volatility_rmse=np.nan,log_variance_rmse=np.nan)
    ratio=(y+EPS)/(p+EPS)
    return dict(n=len(y),qlike=float(np.mean(ratio-np.log(ratio)-1)),
                variance_rmse=float(np.sqrt(np.mean((y-p)**2))),
                volatility_rmse=float(np.sqrt(np.mean((np.sqrt(y)-np.sqrt(p))**2))),
                annual_volatility_rmse=float(np.sqrt(np.mean(((np.sqrt(y)-np.sqrt(p))*annual)**2))),
                log_variance_rmse=float(np.sqrt(np.mean(np.log(ratio)**2))),
                variance_mae=float(np.mean(abs(y-p))),
                mean_variance_bias=float(np.mean(p-y)),
                mean_realized_predicted_ratio=float(np.mean(ratio)))

def run_placebo(df):
    dates=df.date.to_numpy();expiry=df.expiry.to_numpy();tickers=df.ticker.to_numpy()
    full=np.ones(len(df),bool);hard=df.hard_q.to_numpy(bool)
    result=[]
    for signal in ("down_prob_diff","fusion_cvar_delta"):
        raw=df[signal].to_numpy(float);z=standardize(raw,dates,expiry)
        active=np.isfinite(z)
        # Nonoption GARCH forecast variance feature on same raw option mask.
        nz=np.log(df.vp.to_numpy(float)*252/df.horizon.to_numpy(float))
        nz[~np.isfinite(raw)]=np.nan
        actual={m:fit_predict(df,raw,m) for m in ("R0","R1","R2_fixed","R3_learned")}
        control=fit_predict(df,nz,"R6_masked")
        lag=shock(raw,dates,tickers,"lag",0)
        lagmask=np.isfinite(lag)
        lagactual=raw.copy();lagactual[~lagmask]=np.nan
        sub={"all66":full,"hardQ44":hard,"signal_active":active}
        def append(model,kind,seed,pred,maskdict,ready,baseline_id="actual"):
            for sample,mask in maskdict.items():
                result.append(dict(signal=signal,model=model,placebo=kind,seed=seed,
                    sample=sample,baseline_id=baseline_id,active_count=int(active.sum()),
                    learned_ready_count=int(ready.sum()),**loss_metrics(df,pred,mask)))
        for model,(pred,ready,_,_) in actual.items():
            samples=dict(sub)
            if model=="R3_learned":samples["learned_active"]=ready
            append(model,"actual",-1,pred,samples,ready)
        common=control[1]&actual["R3_learned"][1]
        append("R6_masked","nonoption_GARCH_masked",-1,control[0],dict(sub,learned_active=common),control[1])
        append("R3_learned","actual_nonoption_matched",-1,actual["R3_learned"][0],{"learned_active":common},actual["R3_learned"][1])
        for m in ("R0","R1"):
            append(m,"learned_matched",-1,actual[m][0],{"learned_active":actual["R3_learned"][1]},actual[m][1])
        for m in ("R2_fixed","R3_learned"):
            a=fit_predict(df,lagactual,m);p=fit_predict(df,lag,m)
            common=lagmask&a[1]&p[1]
            append(m,"actual_lag_matched",-1,a[0],{"lag_matched":common},a[1])
            append(m,"exact_previous_date",-1,p[0],{"lag_matched":common},p[1])
        # Strict-past random cannot generate first observation-date raw signals.
        # Drop exactly those rows from both actual and pseudo train/evaluation masks;
        # actual comparison after refitting on matched raw availability.
        pre=shock(raw,dates,tickers,"past_random",SEEDS[0])
        common_raw=np.isfinite(pre);pastactual=raw.copy();pastactual[~common_raw]=np.nan
        past_base={m:fit_predict(df,pastactual,m) for m in ("R2_fixed","R3_learned")}
        for m,(pred,ready,_,_) in past_base.items():
            samples={"past_matched_all66":full,"past_matched_hardQ":hard&common_raw,"past_matched_active":ready}
            append(m,"actual_past_matched",-1,pred,samples,ready,baseline_id="actual_past_matched")
        for seed in SEEDS:
            for kind in ("permutation","past_random","matched_noise"):
                rr=shock(raw,dates,tickers,kind,seed)
                expected=common_raw if kind=="past_random" else np.isfinite(raw)
                if not np.array_equal(np.isfinite(rr),expected):raise ValueError("placebo changed raw availability")
                for model in ("R2_fixed","R3_learned"):
                    pred,ready,_,_=fit_predict(df,rr,model)
                    if kind=="past_random":
                        baseline=past_base[model][1]
                        # Data availability same; possible constant prior draws lead to slope/scale fallback.
                        samples={"past_matched_all66":full,"past_matched_hardQ":hard&common_raw,
                                 "past_matched_active":baseline}
                        append(model,kind,seed,pred,samples,ready,baseline_id="actual_past_matched")
                    else:
                        samples=dict(sub)
                        if model=="R3_learned":samples["learned_active"]=actual[model][1]
                        append(model,kind,seed,pred,samples,ready)
        print("placebo",signal,"complete",flush=True)
    out=pd.DataFrame(result)
    out.to_csv(OUT/"placebo_results.csv",index=False)
    # Descriptive rank, not a p-value.
    summ=[]
    for key,g in out[out.seed.ge(0)].groupby(["signal","model","sample","placebo"]):
        sig,model,sample,pl=key
        orig=out[(out.signal==sig)&(out.model==model)&(out["sample"]==sample)&(out.placebo==g.baseline_id.iloc[0])]
        if len(orig)!=1:continue
        for metric in ("qlike","variance_rmse","annual_volatility_rmse","log_variance_rmse"):
            observed=orig[metric].iloc[0];arr=g[metric].dropna()
            summ.append(dict(signal=sig,model=model,sample=sample,placebo=pl,metric=metric,
                actual=observed,placebo_median=arr.median(),placebo_q05=arr.quantile(.05),placebo_q95=arr.quantile(.95),
                fraction_placebo_strictly_better=float((arr<observed).mean()),seeds=len(arr)))
    pd.DataFrame(summ).to_csv(OUT/"placebo_rank_summary.csv",index=False)

def input_perturbation(df):
    from .stage7_allocate import covariance_calibrate
    z=standardize(df.down_prob_diff.to_numpy(float),df.date.to_numpy(),df.expiry.to_numpy())
    records=[]
    for date,H,R,marg,copula,cash,qmask in contexts():
        C=covariance(R)
        q=df[df.date==date]
        idx=q.set_index("ticker").loc[["MSFT","JPM","XOM","KO","JNJ","CAT"]].index
        order=[q[q.ticker==t].index[0] for t in idx]
        score=z[order];active=np.isfinite(score)
        mult=np.exp(FIXED_ALPHA*np.nan_to_num(score,nan=0.))
        Ccal=covariance_calibrate(C,mult)
        for a in (6/7,1.):
            for op in ("MinVar","UniformRP"):
                current=np.r_[a*EQ,1-a]
                base=safe(Ccal,EQ,op,a,current)
                base0=safe(C,EQ,op,a,current)
                def pair(kind,size,CC,multipliers,cap=.3,mean=None):
                    w,d,e=safe(CC,EQ,op,a,current,cap=cap,mean=mean)
                    wb,db,eb=base
                    rec=dict(date=date,horizon=H,operator=op,exposure=a,perturbation=kind,magnitude=size,
                         cap=cap,success=wb is not None and w is not None,base_error=eb,perturbed_error=e,
                         Q_coverage=int(qmask.sum()),active_signal=int(active.sum()),
                         covariance_rel_fro=float(np.linalg.norm(CC-Ccal)/max(np.linalg.norm(Ccal),EPS)),
                         min_cov_eigenvalue=float(np.linalg.eigvalsh(CC).min()),condition_number=float(np.linalg.cond(CC)),
                         symmetry_error=float(np.max(abs(CC-CC.T))),
                         multiplier_min=float(np.min(multipliers)),multiplier_max=float(np.max(multipliers)))
                    if rec["success"]:
                        dw=w-wb
                        rec.update(weight_L1=float(np.abs(dw).sum()),max_weight_change=float(np.abs(dw).max()),
                            weight_L2=float(np.linalg.norm(dw)),base_tracking_l1=db["tracking_l1"],perturbed_tracking_l1=d["tracking_l1"],
                            kkt_residual=d.get("kkt_residual"),active_caps=d["active_caps"],
                            base_active_caps=db["active_caps"],original_cov_vol=float(np.sqrt(w[:-1]@C@w[:-1])),
                            perturbed_cov_vol=float(np.sqrt(w[:-1]@CC@w[:-1])))
                        if base0[0] is not None:rec["L1_from_original"]=float(np.abs(w-base0[0]).sum())
                    records.append(rec)
                pair("calibrated_baseline",0.,Ccal,mult)
                for size in (.005,.01):
                    pair("mean_shift",size,Ccal,mult,mean=R[:,:6].mean(0)+size*np.array([1,-1]*3))
                for size in (.8,1.2):
                    pair("common_multiplier",size,covariance_calibrate(C,mult*size),mult*size)
                for size in (.1,.3):
                    mm=mult*np.array([1+size,1-size]*3)
                    pair("cross_multiplier",size,covariance_calibrate(C,mm),mm)
                for size in (-.2,.2):
                    pair("correlation_mix",size,covariance_calibrate(covariance_perturb(C,"correlation_mix",size),mult),mult)
                for size in (.25,1.):
                    mm=mult*np.exp(FIXED_ALPHA*size*np.array([1,-1]*3)*active)
                    pair("signal_shift",size,covariance_calibrate(C,mm),mm)
                for c in (.2,1.):
                    pair("cap",c,Ccal,mult,cap=c)
        print("input perturbation",date,"complete",flush=True)
    pd.DataFrame(records).to_csv(OUT/"input_perturbation.csv",index=False)

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p=pd.read_csv(OUT/"placebo_results.csv")
    g=p[(p["sample"].isin(["hardQ44","past_matched_hardQ"]))&p.model.isin(["R2_fixed","R3_learned"])]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,((sig,model),h) in zip(axes.flat,g.groupby(["signal","model"])):
        groups=[h[h.placebo==k].qlike.dropna() for k in ("permutation","past_random","matched_noise")]
        ax.boxplot(groups,tick_labels=["permute","past random","matched noise"])
        orig=h[h.placebo=="actual"].qlike
        ax.axhline(orig.iloc[0],color="darkred",label="actual signal")
        past=h[h.placebo=="actual_past_matched"].qlike
        ax.axhline(past.iloc[0],color="darkorange",linestyle="--",label="past matched actual")
        ax.set_title(sig+" "+model);ax.set_ylabel("Mean QLIKE");ax.legend()
    fig.tight_layout();fig.savefig(OUT/"stage7_placebo_qlike.png",dpi=150);plt.close(fig)
    q=pd.read_csv(OUT/"input_perturbation.csv")
    q=q[q.success.eq(True)&q.exposure.lt(.99)]
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,key in zip(axes.flat,["common_multiplier","cross_multiplier","correlation_mix","signal_shift","cap","mean_shift"]):
        for op,h in q[q.perturbation==key].groupby("operator"):
            y=h.groupby("magnitude").weight_L1.median();ax.plot(y.index,y.values,marker="o",label=op)
        ax.set_title(key);ax.set_ylabel("Median portfolio weight L1")
    axes[0,0].legend();fig.tight_layout();fig.savefig(OUT/"stage7_input_perturbation.png",dpi=150);plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    df=panel()
    run_placebo(df);input_perturbation(df);plot()
if __name__=="__main__":main()
