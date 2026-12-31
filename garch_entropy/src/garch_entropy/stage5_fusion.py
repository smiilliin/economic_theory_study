"""Stage 5 Exp39 and Exp42, cached Stage4 retrospective pilot, no API calls.

All distributions are marginal simple price returns (gross states s). Portfolio
total-return adjustment and copula are separate from this module. The original
pricing Q is not an observed return law and is never used as a target outcome.
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp
from .stage3_fusion import (_prob,_pair,_theta,_grid,distribution_summary,forecast_scores)

THETA=.2
KAPPAS=(.25,.5,.75,1.)
SYMS=("MSFT","JPM","XOM","KO","JNJ","CAT")


def mean_preserving(s,p,q,theta=.2,target=None,kind="geometric"):
    """KL I-projection onto a specified gross-mean target.

    Geometric base minimizes (1-theta)KL(R||P)+theta KL(R||Q); exponential tilt
    adds the equality. Arithmetic variant projects KL(R||((1-theta)P+theta Q)),
    NOT the constrained weighted forward-KL problem. No probability floors.
    Returns (mass or None, detailed diagnostics), with infeasible explicit.
    Missing Q keeps P unchanged including shrinkage candidates, as preregistered
    in Stage5. Endpoints of feasible support are degenerate limit solutions.
    """
    p=_prob(p)
    s=_grid(s,p.size)
    if np.any(s<=0):raise ValueError("s must be positive gross price relatives")
    t=_theta(theta)
    target=float(p@s if target is None else target)
    if not np.isfinite(target):raise ValueError("target must be finite")
    if kind not in ("geometric","arithmetic"):raise ValueError("unknown kind")
    diag=dict(kind=kind,theta=t,target_mean=target,p_mean=float(p@s),q_available=q is not None,
              status="pending",feasible=False,mean_error=np.nan,lambda_tilt=np.nan,
              iterations=0,kkt_inf=np.nan,kl_to_base=np.nan,base_mean=np.nan,
              support_min=np.nan,support_max=np.nan,support_n=0,positive_n=0)
    if q is None:
        diag.update(status="fallback_P_missing_Q",feasible=True,mean_preserved=bool(abs(p@s-target)<=1e-12),
                    achieved_mean=float(p@s),mean_error=float(p@s-target),base_mean=float(p@s),
                    support_n=int((p>0).sum()),positive_n=int((p>0).sum()),
                    support_min=float(s[p>0].min()),support_max=float(s[p>0].max()))
        return p.copy(),diag
    p,q=_pair(p,q)
    diag["q_mean"]=float(q@s)
    with np.errstate(divide="ignore"):
        lp,lq=np.log(p),np.log(q)
    if t==0:logb=lp.copy()
    elif t==1:logb=lq.copy()
    elif kind=="geometric":logb=(1-t)*lp+t*lq
    else:logb=np.logaddexp(np.log1p(-t)+lp,np.log(t)+lq)
    keep=np.isfinite(logb)
    if not keep.any():
        diag.update(status="infeasible_empty_support",mean_preserved=False)
        return None,diag
    x=s[keep]; lb=logb[keep]-logsumexp(logb[keep])
    diag.update(base_mean=float(np.exp(lb)@x),support_min=float(x[0]),support_max=float(x[-1]),support_n=len(x))
    tol=8e-13*max(1.,abs(target))
    if target<x[0] or target>x[-1]:
        diag.update(status="infeasible_target_outside_support",mean_preserved=False)
        return None,diag
    if len(x)==1 or target<=x[0] or target>=x[-1]:
        r=np.zeros_like(p); idx=np.flatnonzero(keep)
        j=0 if target<=x[0] else len(x)-1
        r[idx[j]]=1.
        diag.update(status="boundary_limit",feasible=bool(abs(x[j]-target)<=tol),
                    mean_preserved=bool(abs(x[j]-target)<=tol),achieved_mean=float(x[j]),
                    mean_error=float(x[j]-target),lambda_tilt=np.inf if j==0 else -np.inf,
                    kl_to_base=float(-lb[j]),positive_n=1)
        return r,diag
    scale=float(max(abs(x[0]-target),abs(x[-1]-target)))
    z=(x-target)/scale
    def tilted(beta):
        logm=lb+beta*z
        logm-=logsumexp(logm)
        return logm
    def fun(beta):
        return float(np.exp(tilted(beta))@z)
    f0=fun(0.)
    root=0.;iters=0
    if abs(f0)*scale>tol/8:
        left,right=-1.,1.
        for _ in range(100):
            if fun(left)<=0 and fun(right)>=0:break
            if fun(left)>0:left*=2
            if fun(right)<0:right*=2
        else:
            diag.update(status="numerical_bracket_failure",mean_preserved=False)
            return None,diag
        root,solver=brentq(fun,left,right,xtol=1e-13,rtol=1e-14,maxiter=1000,full_output=True)
        iters=int(solver.iterations)
    logm=tilted(root)
    mass=np.exp(logm);mass/=mass.sum()
    r=np.zeros_like(p);r[keep]=mass
    achieved=float(r@s);err=achieved-target
    # Stationarity: log(R/base) - beta*z is constant over positive masses.
    positive=mass>0
    residual=logm[positive]-lb[positive]-root*z[positive]
    kkt=float(np.ptp(residual))
    kl=float(mass[positive]@(logm[positive]-lb[positive]))
    feasible=bool(abs(err)<=tol and abs(r.sum()-1.)<=1e-12)
    diag.update(status="ok" if feasible else "numerical_mean_failure",feasible=feasible,
                mean_preserved=feasible,achieved_mean=achieved,mean_error=err,
                lambda_tilt=float(-root/scale),iterations=iters,kkt_inf=kkt,
                kl_to_base=kl,positive_n=int(positive.sum()))
    return (r if feasible else None),diag


def moments(s,p):
    p=_prob(p);r=np.asarray(s,dtype=float)-1
    a=distribution_summary(r,p)
    mu=a["mean"];v=float(p@((r-mu)**2))
    sd=np.sqrt(v)
    return dict(mean=mu,variance=v,vol=sd,skew=float(p@((r-mu)**3)/sd**3) if sd>0 else np.nan,
                excess_kurtosis=float(p@((r-mu)**4)/sd**4-3) if sd>0 else np.nan,
                p_down=a["p_down"],var_return=a["var_return"],es_return=a["es_return"],
                downside_semivariance=float(p@np.minimum(r,0.)**2))


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bool(v):
    return str(v).lower()=="true" or v is True


def run(source=Path("research_results_stage4"),destination=Path("research_results_stage5")):
    """Read only cached marginal distributions and actual expiry-price outcomes.

    Same 66 Stage4 forecasts, 44 Q eligible; no synthetic replacement.
    Output score summaries compare matched Q eligible and complete P-fallback
    cohorts separately. Hyperparameter variants are descriptive, not tuned.
    """
    source,destination=Path(source),Path(destination)
    if destination.resolve()==source.resolve():raise ValueError("distinct output directory required")
    destination.mkdir(exist_ok=True,parents=True)
    from .stage4_historical import load_prices
    prices=load_prices()
    cal=pd.read_csv(source/"calibration.csv")
    old=pd.read_csv(source/"forecast_scores.csv")
    oldp=old[old.model=="P"].set_index(["date","ticker","expiry"])
    if not oldp.index.is_unique:raise ValueError("duplicate cached P forecast score")
    base_rows=[];fuse_rows=[];scores=[];hashes=[];failure=[]
    for date,c in cal.groupby("date",sort=True):
        cache={}
        for row in c.itertuples(index=False):
            path=source/"distributions"/date/(row.ticker+".csv")
            if not path.exists():
                failure.append(dict(date=date,ticker=row.ticker,reason="missing_cached_distribution"));continue
            f=pd.read_csv(path);s=f.state.to_numpy(float);p=_prob(f.P.to_numpy())
            q=_prob(f.Q.to_numpy()) if "Q" in f and _bool(row.wide_feasible) else None
            if ("Q" in f)!=_bool(row.wide_feasible):raise ValueError("Q eligibility cache mismatch")
            cache[row.ticker]=(row,f,s,p,q,_hash(path))
        if set(cache)!=set(SYMS):
            failure.append(dict(date=date,ticker="ALL",reason="incomplete_cross_section"))
        reference=float(np.mean([s@p for _,_,s,p,_,_ in cache.values()])) if set(cache)==set(SYMS) else np.nan
        for ticker,(row,f,s,p,q,digest) in cache.items():
            key=(date,ticker,row.expiry)
            hashes.append(dict(date=date,ticker=ticker,expiry=row.expiry,sha256=digest,
                               n_grid=len(s),q_available=q is not None,observation_timestamp=row.quote_timestamp))
            # Independently verify exact expiry price from pre-existing local price cache.
            d=pd.Timestamp(date);e=pd.Timestamp(row.expiry);pr=prices[ticker]
            actual=None
            if e in pr.index and not (pr.loc[(pr.index>d)&(pr.index<=e),"stock_splits"]!=0).any() and key in oldp.index:
                actual=float(pr.loc[e,"close"]/float(row.spot)-1)
                if not np.isclose(actual,float(oldp.loc[key,"actual"]),atol=1e-12,rtol=0):
                    raise ValueError("cached actual differs from exact expiry price")
            price_adjust=float(np.exp(row.dividend_yield_proxy*row.T))
            pstats=moments(s,p)
            allm={"P":p}
            for model in ("Q","Geometric20","Arithmetic20","Macro20"):
                allm[model]=_prob(f[model]) if q is not None else p
            diagnostics={}
            for kind in ("geometric","arithmetic"):
                title="MeanPreserving"+kind.title()+"20"
                mass,diag=mean_preserving(s,p,q,kind=kind)
                diagnostics[title]=diag
                if mass is not None:allm[title]=mass
                fuse_rows.append(dict(date=date,ticker=ticker,expiry=row.expiry,model=title,kappa=0.,reference_mean=reference,**diag))
                if np.isfinite(reference):
                    for k in KAPPAS:
                        title=f"ShrinkPreserving{kind.title()}20_K{k:.2f}"
                        target=(1-k)*(s@p)+k*reference
                        mass,diag=mean_preserving(s,p,q,target=target,kind=kind)
                        diagnostics[title]=diag
                        if mass is not None:allm[title]=mass
                        fuse_rows.append(dict(date=date,ticker=ticker,expiry=row.expiry,model=title,kappa=k,reference_mean=reference,**diag))
            # Same-coverage P-only shrinkage controls: isolate the mean tilt
            # from Q shape information at each common target and sample.
            if np.isfinite(reference):
                for k in KAPPAS:
                    title=f"ShrinkPreservingP_K{k:.2f}"
                    target=(1-k)*(s@p)+k*reference
                    mass,diag=mean_preserving(s,p,p if q is not None else None,theta=0.,target=target)
                    diag["kind"]="P_only_same_coverage_control"
                    diagnostics[title]=diag
                    if mass is not None:allm[title]=mass
                    fuse_rows.append(dict(date=date,ticker=ticker,expiry=row.expiry,model=title,kappa=k,reference_mean=reference,**diag))
            for model,m in allm.items():
                met=moments(s,m)
                adjusted=moments(s*price_adjust,m)
                # Arithmetic mixture variance identity, identifiable within/between means.
                within=between=decomp_err=np.nan
                if q is not None and model=="Arithmetic20":
                    qs=moments(s,q)
                    within=(1-THETA)*pstats["variance"]+THETA*qs["variance"]
                    between=THETA*(1-THETA)*(pstats["mean"]-qs["mean"])**2
                    decomp_err=met["variance"]-within-between
                entry=dict(date=date,ticker=ticker,expiry=row.expiry,model=model,scope="marginal_price_return",
                           q_available=q is not None,fallback_P=q is None and model!="P",
                           **met,**{f"delta_{k}":v-pstats[k] for k,v in met.items()},
                           arithmetic_within_variance=within,arithmetic_between_variance=between,
                           arithmetic_decomposition_error=decomp_err,
                           dividend_adjusted_mean_proxy=adjusted["mean"],dividend_adjusted_vol_proxy=adjusted["vol"])
                base_rows.append(entry)
                if actual is not None:
                    score=forecast_scores(s-1,m,actual,bin_edges=np.r_[s[0],(s[:-1]+s[1:])/2,s[-1]]-1)
                    scores.append(dict(date=date,ticker=ticker,expiry=row.expiry,model=model,actual=actual,
                                       q_available=q is not None,fallback_P=q is None and model!="P",
                                       mean_error_vs_actual=met["mean"]-actual,**score))
            if actual is None:failure.append(dict(date=date,ticker=ticker,reason="no_verified_exact_expiry_outcome"))
    m=pd.DataFrame(base_rows);f=pd.DataFrame(fuse_rows);sc=pd.DataFrame(scores)
    m.to_csv(destination/"distribution_moment_decomposition.csv",index=False)
    # Attach matched realized scores where available; diagnostic rows preserved even if solver fails.
    # Loss values are retrospective, never used in the target calculation.
    f=f.merge(sc[["date","ticker","expiry","model","actual","crps","nlpd","brier","pit","var_exceedance"]],
              on=["date","ticker","expiry","model"],how="left",validate="one_to_one")
    f.to_csv(destination/"mean_preserving_fusion.csv",index=False)
    sc.to_csv(destination/"fusion_forecast_scores.csv",index=False)
    pd.DataFrame(hashes).to_csv(destination/"fusion_input_hashes.csv",index=False)
    pd.DataFrame(failure,columns=["date","ticker","reason"]).to_csv(destination/"fusion_missing.csv",index=False)
    summary=[];diffs=[]
    for tag,g in (("Q_eligible",sc[sc.q_available]),("all_with_P_fallback",sc)):
        p=g[g.model=="P"].set_index(["date","ticker","expiry"])
        if not p.index.is_unique:raise ValueError("duplicate P forecast score")
        for model,h in g.groupby("model",sort=False):
            h=h.set_index(["date","ticker","expiry"])
            if not h.index.is_unique:raise ValueError("duplicate model forecast score")
            ix=h.index.intersection(p.index)
            h=h.loc[ix];p0=p.loc[ix]
            # All models should cover identical records; enforce equality, not silent cherry-picking.
            complete=len(ix)==len(p)
            row=dict(sample=tag,model=model,n=len(ix),n_dates=h.index.get_level_values("date").nunique(),
                     complete_paired=complete,crps=h.crps.mean(),nlpd=h.nlpd.mean(),brier=h.brier.mean(),
                     var_breach=h.var_exceedance.mean(),pit_mean=h.pit.mean(),support_breach=h.support_breach.sum(),
                     mean_rmse=float(np.sqrt(np.mean(h.mean_error_vs_actual**2))),
                     delta_crps=(h.crps-p0.crps).mean(),delta_brier=(h.brier-p0.brier).mean())
            summary.append(row)
            if model!="P" and complete and len(ix):
                d=h.crps-p0.crps
                # Circular moving-block over dates; assets jointly retained in each sampled date.
                date_sums=d.groupby(level="date").agg(["sum","size"])
                L=len(date_sums);rng=np.random.default_rng(511)
                block=min(3,L);nblocks=int(np.ceil(L/block))
                starts=rng.integers(0,L,size=(3000,nblocks))
                indices=((starts[:,:,None]+np.arange(block))%L).reshape(3000,-1)[:,:L]
                totals=date_sums["sum"].to_numpy()[indices].sum(axis=1)
                counts=date_sums["size"].to_numpy()[indices].sum(axis=1)
                boot=totals/counts
                diffs.append(dict(sample=tag,model=model,n=len(ix),dates=L,block_dates=block,
                                  delta_crps=float(d.mean()),ci_low=float(np.quantile(boot,.025)),
                                  ci_high=float(np.quantile(boot,.975)),
                                  p_boot_centered=float((1+np.count_nonzero(np.abs(boot-float(d.mean()))>=abs(float(d.mean()))))/(len(boot)+1)),
                                  scope="exploratory_dependent_reused_sample_no_significance_claim"))
    summary=pd.DataFrame(summary)
    summary.to_csv(destination/"fusion_forecast_summary.csv",index=False)
    paired=pd.DataFrame(diffs)
    if len(paired):
        paired["p_holm"]=np.nan
        for _,g in paired.groupby("sample"):
            order=g.p_boot_centered.sort_values().index
            raw=paired.loc[order,"p_boot_centered"].to_numpy()
            adjusted=np.minimum(1.,np.maximum.accumulate((len(raw)-np.arange(len(raw)))*raw))
            paired.loc[order,"p_holm"]=adjusted
    paired.to_csv(destination/"fusion_forecast_paired_blocks.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected=["Q","Geometric20","Arithmetic20","Macro20","MeanPreservingGeometric20","MeanPreservingArithmetic20"]
    z=m[(m.q_available)&m.model.isin(selected)]
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for a,key,label in ((ax[0],"delta_mean","Delta mean (price-return %)"),
                        (ax[1],"delta_vol","Delta SD (price-return %)")):
        a.boxplot([100*z[z.model==k][key].to_numpy() for k in selected],tick_labels=selected)
        a.tick_params(axis="x",rotation=60);a.axhline(0,color="black",lw=.7);a.set_ylabel(label)
    fig.suptitle("Exp39/42: paired marginal distribution shifts, Q-eligible cached observations")
    fig.tight_layout();fig.savefig(destination/"fusion_moment_shifts.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6))
    z=summary[(summary["sample"]=="Q_eligible")&summary.model.isin(["P"]+selected)]
    ax.barh(z.model,z.crps,color=["#777777" if k=="P" else "#386b89" for k in z.model]);ax.invert_yaxis()
    ax.set_xlabel("Mean CRPS; lower is better");ax.set_title("Exp42 retrospective forecast scores (not independent holdout)")
    fig.tight_layout();fig.savefig(destination/"fusion_forecast_crps.png",dpi=150);plt.close(fig)
    text=(
        "# Exp39/42 Mean-preserving fusion and moments\n\n"
        "Retrospective Stage4 cached pilot; not independent OOS. No new data, no API, no orders. "
        "Marginal price returns; portfolio total-return proxies and dependence are separate. "
        "Geometric is the constrained reverse-KL barycenter. Arithmetic is the I-projection of the arithmetic mixture, "
        "not the constrained forward-KL barycenter. Positive common support matters; if target outside base support, infeasible. "
        "Boundary solutions are limiting tilts. Missing Q leaves P unchanged, even with shrinkage. "
        "Shrinkage uses fixed kappa values and contemporaneous equally weighted cross-sectional P means, not future returns. "
         "P or shrinkage mean preservation is not evidence that this mean is accurate. P-only shrinkage projection on the same Q coverage isolates mean tilt from Q shape. "
        "All losses use Stage4 exact expiry price return and identical finite histogram price grid, verified against local price cache. "
         "Block intervals retain all tickers within date and use circular 3-date blocks; centered-bootstrap p-values Holm-adjusted separately per comparison sample. They are approximate and descriptive only, not an independent significance claim. "
        "No policy superiority inferred from predictive scores.\n\n"
        f"Input records: {len(hashes)}, Q eligible: {sum(h['q_available'] for h in hashes)}; new fusion diagnostic rows: {len(f)}.\n"
    )
    (destination/"fusion_exp39_exp42_notes.md").write_text(text,encoding="utf-8")
    print(summary[["sample","model","n","crps","delta_crps","mean_rmse"]].to_string(index=False),flush=True)
    print("Status counts:",f.groupby(["status","q_available"]).size().to_dict(),flush=True)
    return m,f,summary


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,default=Path("research_results_stage4"))
    a.add_argument("--destination",type=Path,default=Path("research_results_stage5"))
    args=a.parse_args();run(args.source,args.destination)

if __name__=="__main__":
    main()

