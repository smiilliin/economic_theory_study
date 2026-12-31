"""Stage7 Exp89/90: variance-ratio calibrated physical scenarios and covariance.

The supplied factors are VARIANCE ratios, not standard-deviation ratios.
Using a GARCH expected path-variance ratio to scale terminal return variance is
an explicit proxy (the two variance targets are not identified as equal).
No transformed distribution is represented as option-price constrained Q.
"""
import numpy as np
from scipy.special import logsumexp

def weighted_covariance(R,p):
    R=np.asarray(R,float);p=np.asarray(p,float)
    mu=p@R;X=R-mu
    return mu,(X*p[:,None]).T@X

def _relative_factors(n,multipliers,*,cash_required=False):
    f=np.asarray(multipliers,float)
    if f.shape==(n-1,):f=np.r_[f,1.]
    elif f.shape!=(n,):raise ValueError("variance multipliers must match covariance dimension (or omit final SGOV)")
    if cash_required and f[-1]!=1:
        raise ValueError("SGOV multiplier must be 1")
    if not np.isfinite(f).all() or np.any(f<=0):
        raise ValueError("Positive finite variance ratios required")
    return f

def _psd(S):
    eig=np.linalg.eigvalsh((S+S.T)/2)
    scale=max(float(abs(eig).max()),1e-30)
    tol=scale*1e-10
    pos=eig[eig>tol]
    return dict(min_eigenvalue=float(eig.min()),max_eigenvalue=float(eig.max()),
                psd=bool(eig.min()>=-tol),rank=int(len(pos)),
                condition_number=float(eig.max()/eig.min()) if eig.min()>tol else np.inf,
                condition_positive=float(pos.max()/pos.min()) if len(pos) else np.inf),tol

def _correlation(S):
    v=np.diag(S);scale=max(np.max(v),1e-30)
    mask=v>scale*1e-12
    out=np.full_like(S,np.nan)
    sub=S[np.ix_(mask,mask)]/np.sqrt(np.outer(v[mask],v[mask]))
    out[np.ix_(mask,mask)]=sub
    return out,mask

def covariance_calibration(Sigma,multipliers,corr_shrink=0.):
    """Calibrate covariance by D Sigma D, D=diag(sqrt(variance ratios)).

    A shorter input factor vector is interpreted as omitting fixed final cash.
    If all factors supplied explicitly, covariance_calibration is also valid on
    a risky-only matrix. Positive variance submatrices define correlation.
    corr_shrink=eta is a separately named ablation toward diagonal covariance.
    """
    S=np.asarray(Sigma,float)
    if S.ndim!=2 or S.shape[0]!=S.shape[1] or len(S)<1 or not np.isfinite(S).all():
        raise ValueError("Finite square covariance matrix required")
    if not 0<=corr_shrink<=1:raise ValueError("corr_shrink in [0,1]")
    n=len(S);f=_relative_factors(n,multipliers)
    scale=max(float(np.max(abs(S))),1e-30)
    asym=float(np.max(abs(S-S.T)))
    if asym>1e-10*scale:raise ValueError("Input covariance not symmetric")
    before,tol=_psd(S)
    if not before["psd"]:raise ValueError("Input covariance not PSD")
    S0=(S+S.T)/2
    target_diag=np.diag(S0)*f
    target=(1-corr_shrink)*S0+corr_shrink*np.diag(np.diag(S0))
    d=np.sqrt(f);out=d[:,None]*target*d[None,:]
    if np.all(f==1) and corr_shrink==0:out=S.copy()
    after,_=_psd(out)
    if not after["psd"]:raise RuntimeError("Calibrated covariance not PSD")
    C0,m0=_correlation(S0);C1,m1=_correlation(out)
    common=m0&m1
    if common.any():
        original=C0[np.ix_(common,common)]
        got=C1[np.ix_(common,common)]
        expected=(1-corr_shrink)*original+corr_shrink*np.eye(sum(common))
        corr_error=float(np.max(abs(got-expected)))
        correlation_change=float(np.max(abs(got-original)))
    else:corr_error=0.;correlation_change=0.
    diag_error=float(np.max(abs(np.diag(out)-target_diag)))
    dx=dict(feasible=True,corr_shrink=float(corr_shrink),variance_multipliers=f.tolist(),
            std_multipliers=d.tolist(),input_symmetry_error=asym,
            symmetry_error=float(np.max(abs(out-out.T))),diag_variance_error=diag_error,
            corr_target_error=corr_error,correlation_change=correlation_change,
            positive_variance_count=int(common.sum()),input_min_eig=before["min_eigenvalue"],
            input_condition_number=before["condition_number"],alpha0_identity=bool(np.all(f==1) and corr_shrink==0),
            identity_error=float(np.max(abs(out-S))) if np.all(f==1) and corr_shrink==0 else None,
            **after)
    return out,dx

def _map_cov(X,p,target):
    """Linear whitening/recolouring (deterministic, no new random draws)."""
    S=(X*p[:,None]).T@X;S=(S+S.T)/2
    target=(target+target.T)/2
    vals,U=np.linalg.eigh(S);tvals,V=np.linalg.eigh(target)
    tiny=max(float(abs(vals).max()),float(abs(tvals).max()),1e-30)*1e-10
    if min(vals.min(),tvals.min()) < -tiny:
        raise ValueError("Residual covariance not PSD")
    k=int(np.sum(tvals>tiny));j=int(np.sum(vals>tiny))
    if k>j:raise RuntimeError("Scenario covariance rank cannot support requested correlation shrink")
    if not k:return np.zeros_like(X)
    # Select largest source modes. Target PSD reconstructed exactly up to the
    # declared relative eigentolerance. No generation of new draws.
    A=U[:,-k:]/np.sqrt(vals[-k:])[None,:]
    B=(np.sqrt(tvals[-k:])[:,None]*V[:,-k:].T)
    return X@A@B

def _cash_preserving_recolour(X,p,target):
    """Recolour risky residuals orthogonal to fixed cash path; preserve cash exactly."""
    S=(X*p[:,None]).T@X
    c=X[:,-1]
    cash_var=S[-1,-1]
    # Cash is constant in Stage4; distinguish only truly degenerate cash.
    if cash_var <= max(float(np.max(np.diag(S))),1e-30)*1e-15:
        risky=_map_cov(X[:,:-1],p,target[:-1,:-1])
        if np.max(abs(target[:-1,-1]),initial=0.)>max(float(np.max(abs(target))),1e-30)*1e-8:
            raise RuntimeError("Cash cross covariance incompatible with constant path")
    else:
        beta=S[:-1,-1]/cash_var
        desired=target[:-1,-1]/cash_var
        residual=X[:,:-1]-c[:,None]*beta
        T=target[:-1,:-1]-cash_var*np.outer(desired,desired)
        risky=_map_cov(residual,p,T)+c[:,None]*desired
    return np.column_stack((risky,c))

def calibrate(R,p,multipliers,mode="linear",corr_shrink=0.):
    """Return (transformed scenarios,diagnostics), or (None,diagnostics) when
    requested scenario support/covariance impossible. Last column SGOV fixed.
    Shape and probabilities unchanged; input never mutated.
    """
    R=np.asarray(R,float);p=np.asarray(p,float)
    if R.ndim!=2 or R.shape[1]<2 or p.shape!=(len(R),) or not np.isfinite(R).all() or np.any(R<=-1):
        raise ValueError("Finite simple returns >-1 with SGOV final required")
    if not np.isfinite(p).all() or np.any(p<0) or abs(p.sum()-1)>1e-9:
        raise ValueError("Valid normalized scenario probabilities required")
    if mode not in ("linear","log"):raise ValueError(mode)
    p=p/p.sum()
    f=_relative_factors(R.shape[1],multipliers,cash_required=True)
    old_mu,S=weighted_covariance(R,p)
    target,covdx=covariance_calibration(S,f,corr_shrink)
    d=np.sqrt(f)
    dx=dict(covdx,mode=mode,mean_preserving=True,
            variance_ratio_interpretation="path variance ratio used as terminal simple-return variance scaling proxy",
            option_constraint_claim=False,log_space_covariance_approximation=bool(mode=="log"))
    try:
        if np.all(f==1) and corr_shrink==0:
            new=R.copy()
        elif mode=="linear":
            X=R-old_mu
            if corr_shrink==0:Xnew=X*d
            else:Xnew=_cash_preserving_recolour(X,p,target)
            new=old_mu+Xnew
            new[:,-1]=R[:,-1]
        else:
            # Use log gross risky return and unchanged cash simple return.
            lg=np.log1p(R[:,:-1])
            mixed=np.column_stack((lg,R[:,-1]))
            log_mu,C=weighted_covariance(mixed,p)
            X=mixed-log_mu
            if corr_shrink==0:z=log_mu+X*d
            else:
                desired,_=covariance_calibration(C,f,corr_shrink)
                z=log_mu+_cash_preserving_recolour(X,p,desired)
            logp=np.full(len(p),-np.inf);logp[p>0]=np.log(p[p>0])
            # Multiplicative gross-return mean match. Logsumexp avoids overflow.
            lmean=logsumexp(logp[:,None]+z[:,:-1],axis=0)
            log_target=np.log1p(old_mu[:-1])
            lnew=z[:,:-1]+log_target-lmean
            with np.errstate(over="ignore",under="ignore",invalid="ignore"):
                risky=np.expm1(lnew)
            new=np.column_stack((risky,R[:,-1]))
    except (ValueError,RuntimeError,FloatingPointError) as e:
        dx.update(feasible=False,error=str(e),support_violation_count=None)
        return None,dx
    invalid=(new<=-1)|~np.isfinite(new)
    risky_invalid=invalid[:,:-1]
    bad_rows=np.any(risky_invalid,axis=1)
    dx.update(support_violation_count=int(np.sum(risky_invalid)),
              support_violation_scenarios=int(bad_rows.sum()),
              support_violation_probability=float(p[bad_rows].sum()),
              min_candidate_return=float(np.min(new[:,:-1])),
              cash_unchanged=bool(np.array_equal(new[:,-1],R[:,-1])))
    if invalid.any():
        dx.update(feasible=False,error="Economic support violation (simple return <= -100% or nonfinite)")
        return None,dx
    mu1,S1=weighted_covariance(new,p)
    var=np.diag(target)
    good=var>max(float(var.max()),1e-30)*1e-12
    relvar=np.abs(np.diag(S1)[good]-var[good])/var[good]
    C1,m1=_correlation(S1);Ct,mt=_correlation(target);common=m1&mt
    corr_gap=float(np.max(abs(C1[np.ix_(common,common)]-Ct[np.ix_(common,common)]))) if common.any() else 0.
    scale=max(float(np.max(abs(target))),1e-30)
    gap=float(np.max(abs(S1-target)))
    mean_gap=float(np.max(abs(mu1-old_mu)))
    p1,_=_psd(S1)
    dx.update(feasible=True,mean_error=mean_gap,
              covariance_error=gap,covariance_relative_frobenius=float(np.linalg.norm(S1-target)/max(np.linalg.norm(target),1e-30)),
              relative_variance_error=float(np.max(relvar,initial=0.)),scenario_corr_target_error=corr_gap,
              scenario_min_eig=p1["min_eigenvalue"],scenario_psd=p1["psd"],
              achieved_variance_multipliers=np.divide(np.diag(S1),np.diag(S),where=np.diag(S)>1e-30,out=np.full(len(S),np.nan)).tolist())
    if mean_gap>1e-10*max(1.,float(np.max(abs(old_mu)))) or not p1["psd"] or not dx["cash_unchanged"]:
        dx.update(feasible=False,error="Numerical mean, PSD or fixed-cash validation failed");return None,dx
    if mode=="linear" and gap>1e-7*scale:
        dx.update(feasible=False,error="Requested exact scenario covariance mismatch");return None,dx
    return new,dx

def empirical_forecast_scores(returns,p,actual,alpha=.05,threshold=-.05,fz_scale=.1):
    """Proper weighted empirical CRPS, pinball and joint VaR-ES loss.

    Lower-tail returns (not positive loss units). FZ exponential G2(e)
    uses fixed scale 0.10 return units and is defined for all finite ES.
    FZ0 also reported when e<0, otherwise undefined (not clipped).
    """
    x=np.asarray(returns,float);p=np.asarray(p,float)
    if x.ndim!=1 or p.shape!=x.shape or not np.isfinite(x).all() or np.any(p<0) or abs(p.sum()-1)>1e-8 or not 0<alpha<1 or fz_scale<=0:
        raise ValueError("Invalid weighted forecast")
    if not np.isfinite(actual):raise ValueError("Invalid realized return")
    order=np.argsort(x)
    x=x[order];p=p[order]/p.sum()
    F=np.cumsum(p)
    qidx=min(np.searchsorted(F,alpha),len(x)-1)
    q=float(x[qidx])
    tail=np.minimum(p,np.maximum(alpha-(F-p),0.))
    es=float(tail@x/tail.sum())
    prob=float(p[x<threshold].sum())
    crps=float(p@np.abs(x-actual)-np.sum(p*x*(2*F-p-1)))
    # Numerical floating error only may cause a tiny negative CRPS.
    if crps< -1e-10:raise RuntimeError("Negative CRPS")
    hit=float(actual<=q)
    pinball=float((alpha-float(actual<q))*(actual-q))
    g=es-q+hit*(q-actual)/alpha
    # Fissler–Ziegel: G1=0, G2(e)=exp(e/k)/k, H(e)=exp(e/k).
    # S=G2(e)[e-v+I(y<=v)(v-y)/alpha]-H(e).
    fz=float(np.exp(es/fz_scale)*(g/fz_scale-1))
    fz0=float(-hit*(q-actual)/(alpha*es)+q/es+np.log(-es)-1.) if es<0 else None
    mu=float(p@x)
    return dict(crps=max(0.,crps),brier=(prob-float(actual<threshold))**2,p_down=prob,
                observed_down=float(actual<threshold),var_return=q,es_return=es,
                var_breach=float(actual<q),quantile_loss=pinball,joint_var_es_fz_exp=fz,joint_var_es_fz0=fz0,
                fz0_defined=es<0,forecast_mean=mu,forecast_variance=float(p@((x-mu)**2)),
                support_breach=bool(actual<x.min() or actual>x.max()),actual=float(actual),alpha=alpha,
                threshold=threshold,fz_scale=fz_scale)



REPRESENTATIVE_MODELS=("R0","R1","R2_down","R2_cvar","R3_down","R3_cvar","R4_down","R5","R6","R7",
                       "R1_qlike","R3_down_qlike","R4_down_qlike","R5_qlike","R6_qlike","R7_qlike")

def run_cached(output="research_results_stage7",history=None):
    """Use only completed variance calibration table and immutable Stage4 cache."""
    from pathlib import Path
    import json
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .stage4_historical import load_prices,SYMS,OUT as OLD,scheduled_prices
    from .stage3_physical import joint_marginal_scenarios
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    histfile=Path(history) if history else out/"variance_calibration_history.csv"
    hist=pd.read_csv(histfile)
    required={"date","ticker","expiry","model","V_P","V_tilde"}
    if not required<=set(hist):raise ValueError("Missing variance calibration columns: "+str(required-set(hist)))
    ratio_col="multiplier" if "multiplier" in hist else "variance_ratio"
    if ratio_col not in hist:raise ValueError("Missing variance ratio")
    if hist.duplicated(["date","ticker","expiry","model"]).any():
        raise ValueError("Duplicate forecast keys; cannot silently select a ratio")
    models=[m for m in REPRESENTATIVE_MODELS if m in set(hist.model)]
    if not models:raise ValueError("No predeclared representative model")
    hist=hist[hist.model.isin(models)].copy()
    ratio_check=np.abs(hist[ratio_col]-hist.V_tilde/hist.V_P)
    valid=np.isfinite(ratio_check)
    if valid.any() and np.max(ratio_check[valid])>1e-7:
        raise ValueError("Variance ratio inconsistent with V_tilde/V_P")
    actual=pd.read_csv(OLD/"forecast_scores.csv").query("model=='P'")[["date","ticker","expiry","actual"]]
    if actual.duplicated(["date","ticker","expiry"]).any():raise ValueError("Duplicate actual expiry returns")
    diag4=pd.read_csv(OLD/"calibration.csv")
    available=diag4[["date","ticker","expiry","wide_feasible"]].rename(columns={"wide_feasible":"hard_q"})
    hist=hist.merge(actual,on=["date","ticker","expiry"],how="left",validate="many_to_one")
    hist=hist.merge(available,on=["date","ticker","expiry"],how="left",validate="many_to_one")
    scores=[];marg_cache={}
    for r in hist.to_dict("records"):
        key=(r["date"],r["ticker"],r["expiry"])
        row0={k:r.get(k) for k in ("date","ticker","expiry","D","model","V_P","V_tilde","fallback","learned_ready","n_train","n_train_dates","hard_q")}
        row0.update(variance_multiplier=r[ratio_col],actual_price_return=r.get("actual"),representation="weighted discrete empirical price-return states",
                    variance_proxy="expected conditional path variance ratio applied to terminal price variance")
        if key not in marg_cache:
            f=pd.read_csv(OLD/"distributions"/key[0]/f"{key[1]}.csv")
            marg_cache[key]=(np.c_[f.state.to_numpy()-1,np.zeros(len(f))],f.P.to_numpy())
        R,p=marg_cache[key]
        for mode in ("linear","log"):
            row=dict(row0,mode=mode)
            try:
                if not np.isfinite(r.get("actual",np.nan)):raise ValueError("Exact-expiry price outcome unavailable")
                new,dx=calibrate(R,p,[r[ratio_col]],mode)
                row.update({k:dx[k] for k in ("feasible","support_violation_count","support_violation_probability","min_candidate_return",
                        "mean_error","covariance_error","relative_variance_error","scenario_corr_target_error","error") if k in dx})
                if new is not None:
                    row.update(empirical_forecast_scores(new[:,0],p,r["actual"]))
                else:row["feasible"]=False
            except Exception as e:row.update(feasible=False,error=str(e))
            scores.append(row)
    score=pd.DataFrame(scores)
    score.to_csv(out/"scenario_calibration_scores.csv",index=False)
    lossnames=["crps","brier","quantile_loss","joint_var_es_fz_exp","joint_var_es_fz0"]
    baseline=score[(score.model=="R0")&score.feasible]
    if baseline.empty:raise RuntimeError("No feasible uncalibrated baseline")
    paired=score[score.feasible].merge(baseline[["date","ticker","expiry","mode"]+lossnames],
          on=["date","ticker","expiry","mode"],suffixes=("","_R0"),validate="many_to_one")
    for l in lossnames:paired["delta_"+l]=paired[l]-paired[l+"_R0"]
    paired.to_csv(out/"scenario_calibration_paired_scores.csv",index=False)
    summaries=[]
    groups=["all_available","hard_q","learned_ready","common_all_models"]
    for mode in ("linear","log"):
        pm=paired[paired["mode"]==mode]
        common=set(pm.groupby(["date","ticker","expiry"]).filter(lambda g:g.model.nunique()==len(models))[["date","ticker","expiry"]].itertuples(index=False,name=None))
        for model in models:
            d=pm[pm.model==model]
            for scope in groups:
                g=d
                if scope=="hard_q":g=g[g.hard_q==True]
                if scope=="learned_ready":g=g[g.learned_ready==True]
                if scope=="common_all_models":g=g[g[["date","ticker","expiry"]].apply(tuple,axis=1).isin(common)]
                row=dict(model=model,mode=mode,scope=scope,n_pairs=len(g),
                         expected_rows=int(((score.model==model)&(score["mode"]==mode)).sum()),
                         failed_rows=int(((score.model==model)&(score["mode"]==mode)&(~score.feasible)).sum()))
                for l in lossnames:
                    row[l]=g[l].mean();row["delta_"+l]=g["delta_"+l].mean()
                    row["n_"+l]=int(g["delta_"+l].notna().sum())
                row["var_breach_rate"]=g.var_breach.mean();row["support_breach_rate"]=g.support_breach.mean()
                summaries.append(row)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/"scenario_calibration_summary.csv",index=False)
    # Multiasset covariance diagnostics use the exact Stage4 portfolio scenario
    # procedure incl deterministic SGOV forecast and cash-preserving transform.
    prices=load_prices();close=pd.concat({t:prices[t].adj_close for t in SYMS+["SGOV"]},axis=1).dropna()
    covrows=[];pairs=[]
    for dt,gdate in hist.groupby("date",sort=True):
        date=pd.Timestamp(dt)
        g4=diag4[diag4.date==dt].set_index("ticker")
        if not set(SYMS)<=set(g4.index):continue
        if g4.loc[SYMS,"expiry"].nunique()!=1:raise ValueError("Joint expiry not common")
        D=int(g4.D.iloc[0]);expiry=str(g4.expiry.iloc[0])
        h=np.log(close.loc[:date,SYMS]).diff().dropna().tail(756).to_numpy()
        cash=float(np.expm1(np.log(close.loc[:date,"SGOV"]).diff().dropna().tail(63).mean()*D))
        f=[pd.read_csv(OLD/"distributions"/dt/f"{t}.csv") for t in SYMS]
        factor=[np.exp(float(g4.loc[t,"dividend_yield_proxy"])*float(g4.loc[t,"T"])) for t in SYMS]
        m=[(d.state.to_numpy()*a,d.P.to_numpy()) for d,a in zip(f,factor)]
        R,p,_=joint_marginal_scenarios(m,h,horizon=D,paths=4096,seed=702,cash_return=cash)
        mu,S=weighted_covariance(R,p)
        for model in models:
            g=gdate[(gdate.model==model)&(gdate.expiry.astype(str)==expiry)].set_index("ticker")
            if not set(SYMS)<=set(g.index):
                covrows.append(dict(date=dt,expiry=expiry,model=model,mode="matrix",corr_shrink=0.,feasible=False,error="Missing exact-expiry variance factor(s)"));continue
            ratios=g.loc[SYMS,ratio_col].to_numpy()
            for shrink in ([0.,.2] if model in ("R0","R2_down","R3_down","R7") else [0.]):
                row=dict(date=dt,expiry=expiry,model=model,D=D,corr_shrink=shrink,
                         min_multiplier=float(np.nanmin(ratios)),max_multiplier=float(np.nanmax(ratios)))
                try:
                    T,dx=covariance_calibration(S,ratios,shrink)
                    covrows.append(dict(row,mode="matrix",**{k:v for k,v in dx.items() if not isinstance(v,list) and k!="corr_shrink"}))
                    for mode in ("linear","log"):
                        transformed,sd=calibrate(R,p,ratios,mode,shrink)
                        covrows.append(dict(row,mode=mode,**{k:v for k,v in sd.items() if not isinstance(v,list) and k not in ("corr_shrink","mode")}))
                    # Save exact matrix comparison for every representative model.
                    for i,t1 in enumerate(SYMS+["SGOV"]):
                        for j,t2 in enumerate(SYMS+["SGOV"]):
                            pairs.append(dict(date=dt,expiry=expiry,model=model,corr_shrink=shrink,
                                              asset_i=t1,asset_j=t2,original=S[i,j],calibrated=T[i,j]))
                except Exception as e:covrows.append(dict(row,mode="matrix",feasible=False,error=str(e)))
    covdf=pd.DataFrame(covrows);covdf.to_csv(out/"covariance_calibration_diagnostics.csv",index=False)
    pairdf=pd.DataFrame(pairs);pairdf.to_csv(out/"covariance_calibration_matrices.csv",index=False)
    if not pairdf.empty:
        if "R2_down" in models:label="R2_down"
        else:label=models[-1]
        cohort=pairdf[(pairdf.model==label)&(pairdf.corr_shrink==0.)]
        if not cohort.empty:
            dt=sorted(cohort.date.unique())[-1];z=cohort[cohort.date==dt]
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            mats=[z.pivot(index="asset_i",columns="asset_j",values=c).loc[SYMS,SYMS] for c in ("original","calibrated")]
            scale=max(np.max(abs(m.to_numpy())) for m in mats)
            for a,m,title in zip(axes,mats,("Original P covariance",f"{label} calibrated covariance")):
                im=a.imshow(m,vmin=-scale,vmax=scale,cmap="RdBu_r")
                a.set_xticks(range(len(SYMS)),SYMS,rotation=45);a.set_yticks(range(len(SYMS)),SYMS);a.set_title(title)
            fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.8);fig.suptitle(f"Terminal simple return covariance, {dt}")
            fig.subplots_adjust(wspace=.30,bottom=.16,top=.82,right=.90);fig.savefig(out/"covariance_calibration_heatmap.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for m,a in zip(("linear","log"),axes):
        z=summary[(summary.scope=="common_all_models")&(summary["mode"]==m)]
        if not len(z) or z.n_pairs.max()==0:z=summary[(summary.scope=="all_available")&(summary["mode"]==m)]
        a.bar(z.model,z.delta_crps);a.axhline(0,color="black",lw=.8)
        a.tick_params(axis="x",rotation=70);a.set_ylabel("CRPS difference vs R0 (lower better)");a.set_title(m)
    fig.tight_layout();fig.savefig(out/"scenario_calibration_crps.png",dpi=160);plt.close(fig)
    (out/"exp89_90_transform_report.md").write_text(f"""# Exp89–90 — covariance and scenario risk calibration
Read only the representative model rows in {histfile.name}: {models}. No new
API, collection, or option re-estimation. Expected path variance ratio is used
as a terminal return variance scaling proxy: these quantities are NOT equated.
Matrix D=diag(sqrt(multiplier)), calibrated covariance D Sigma D; separately
named shrinkage ablation on correlations. SGOV path remains fixed. Exact
linear transform preserves mean and target covariance when support feasible.
Log gross return transform scales centered logs then multiplicatively matches
the original gross return expectation; preserves positive gross support but
simple return covariance is approximate, explicitly quantified. Linear
support failures are retained as failures (no clipping or automatic log fallback).
Matrix rows and scenario rows are separate; full condition number can be
infinite for deterministic SGOV. Positive-mode condition number also reported.
Price-relative individual scoring uses exact unchanged expiry and observed
price return (no adjusted-price-vs-price mismatch). Weighted empirical
point-mass interpretation for ALL candidates incl R0; this differs from Stage4
continuous-histogram CRPS, so compare paired scores against the identically
discretized R0 in this file only. Tail ES includes fractional quantile atoms.
Proper joint VaR–ES FZ exponential scoring (fixed 0.10 return unit scale)
defined for finite ES; FZ0 separately when ES negative. Lower score is better;
breach rates are diagnostics, not loss or proof of calibration.
{int(score.feasible.sum())}/{len(score)} marginal transform/score rows feasible;
{int(covdf.feasible.sum())}/{len(covdf)} joint transform or covariance rows feasible.
Failed rows recorded; summary includes matching same-KEY R0 baseline, hard-Q
scope, per-model learned-ready scope, and common-all-representative-model scope.
No learned model re-estimated here and no claim of option-price constraints
for transformed physical risk distributions.
""",encoding="utf8")
    print("Exp89/90",len(score),"marginal rows",int(score.feasible.sum()),"success",
          len(covdf),"joint/matrix rows",int(covdf.feasible.sum()),"success",flush=True)

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser();a.add_argument("--output",default="research_results_stage7");a.add_argument("--history")
    args=a.parse_args();run_cached(args.output,args.history)



