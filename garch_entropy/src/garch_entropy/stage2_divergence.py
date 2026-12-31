"""Stage-2 information metrics and sensitivity tests (synthetic European quotes).

Masses are normalized discrete probabilities on a common grid of price relatives.
Zero Q mass contributes 0 to KL(Q||P); positive Q with zero P yields infinity.
No floor is injected by the metric functions. Floor effects are measured in the
prior construction; divergent metrics are reported, not silently clipped.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import rel_entr
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .pq_engine import fit_garch, simulate_terminal, Garch, project, tilted_q, payoffs
from .synthetic import market, RF, TRADING_DAYS, HORIZON

DEFAULT_EDGES=np.array([-.15,-.05,.05,.15])
ASYM_EDGES=np.array([-.25,-.15,-.10,-.05,-.025,.05,.15])
NAMES=["kl","reverse_kl","jeffreys","js","hellinger","wasserstein","wasserstein_std",
       "cg_kl","cg_js","micro_kl","down_kl","cg_share","cg_kl_quantile","cg_js_quantile","cg_kl_standardized","cg_js_standardized","cg_kl_asymmetric","cg_js_asymmetric"]
SEEDS=[391,472,853,1019,1249,1907,2029,2309,2459,2801]
MONTHS=[0,12,24,36]

def _validate(s,p,q):
    s,p,q=map(lambda a:np.asarray(a,dtype=float),(s,p,q))
    if s.ndim!=1 or p.shape!=s.shape or q.shape!=s.shape or len(s)<2:
        raise ValueError("same one-dimensional grid and masses required")
    if np.any(~np.isfinite(s)) or np.any(np.diff(s)<=0) or np.any(s<=0):
        raise ValueError("increasing positive finite price grid required")
    for a in (p,q):
        if np.any(~np.isfinite(a)) or np.any(a<0) or not np.isclose(a.sum(),1.,atol=1e-8,rtol=0):
            raise ValueError("probabilities must be nonnegative and normalized")
    return s,p/p.sum(),q/q.sum()

def divergence(q,p):
    return float(rel_entr(q,p).sum())

def jsd(p,q):
    m=(p+q)/2
    return (divergence(p,m)+divergence(q,m))/2

def weighted_quantile(values,p,levels):
    return values[np.minimum(np.searchsorted(np.cumsum(p),levels,side="left"),len(p)-1)]

def partition_edges(s,p,scheme="fixed",k=5):
    r=s-1
    if scheme=="fixed" and k==5: return DEFAULT_EDGES.copy()
    if scheme=="fixed": return np.linspace(-.2,.2,k-1)
    if scheme=="quantile": return np.unique(weighted_quantile(r,p,np.arange(1,k)/k))
    if scheme=="standardized":
        mu=p@r; sd=np.sqrt(p@((r-mu)**2))
        z=np.array([-1.5,-.5,.5,1.5]) if k==5 else np.linspace(-2.,2.,k-1)
        return mu+max(sd,1e-15)*z
    if scheme=="asymmetric": return ASYM_EDGES.copy()
    raise ValueError(scheme)

def decompose(s,p,q,edges):
    """KL chain rule for a partition. Conditional KL weighted by Q_k.
    If Q_k>0 but P_k=0, coarse KL is infinite and conditional KL is undefined.
    """
    s,p,q=_validate(s,p,q)
    edges=np.asarray(edges,float)
    idx=np.searchsorted(edges,s-1,side="right")
    pp=np.bincount(idx,weights=p,minlength=len(edges)+1)
    qq=np.bincount(idx,weights=q,minlength=len(edges)+1)
    micro=np.zeros(len(pp))
    for j,(pk,qk) in enumerate(zip(pp,qq)):
        if qk==0: continue
        if pk==0: micro[j]=np.nan; continue
        mask=idx==j
        micro[j]=qk*divergence(q[mask]/qk,p[mask]/pk)
    macro=divergence(qq,pp)
    full=divergence(q,p)
    return dict(p=pp,q=qq,micro=micro,macro=macro,cg_js=jsd(pp,qq),
                micro_total=float(micro.sum()),
                chain_error=float(full-macro-micro.sum()) if np.isfinite(full) else np.nan,
                bin_contribution=rel_entr(qq,pp))

def information(s,p,q):
    s,p,q=_validate(s,p,q)
    d=decompose(s,p,q,DEFAULT_EDGES)
    tail=decompose(s,p,q,np.array([-.05]))
    f=divergence(q,p); rev=divergence(p,q)
    r=s-1; sd=float(np.sqrt(p@((r-p@r)**2)))
    w=float(np.sum(np.abs(np.cumsum(p-q)[:-1])*np.diff(s)))
    pdown,qdown=tail["p"][0],tail["q"][0]
    return dict(kl=f,reverse_kl=rev,jeffreys=f+rev,js=jsd(p,q),
                hellinger=float(np.sqrt(.5*np.sum((np.sqrt(p)-np.sqrt(q))**2))),
                wasserstein=w,wasserstein_std=w/sd if sd>0 else np.nan,
                cg_kl=d["macro"],cg_js=d["cg_js"],micro_kl=d["micro_total"],
                down_kl=float(tail["macro"]+tail["micro"][0]),
                cg_share=d["macro"]/f if np.isfinite(f) and f>1e-14 else np.nan,
                down_ratio=float(qdown/pdown) if pdown>0 else (np.inf if qdown>0 else np.nan),
                p_down=float(pdown),q_down=float(qdown),
                down_micro=float(d["micro"][:2].sum()),up_micro=float(d["micro"][3:].sum()),
                chain_error=d["chain_error"],pred_vol=sd)

def prior(logs,bounds,grid=301,smooth=.8,floor=1e-6):
    lo,hi=bounds
    x=np.linspace(lo,hi,grid+1)
    counts,_=np.histogram(logs,bins=x)
    if counts.sum()==0: raise ValueError("no retained samples")
    p=(gaussian_filter1d(counts.astype(float),smooth) if smooth>0 else counts.astype(float))+floor
    return np.exp((x[1:]+x[:-1])/2),p/p.sum(),counts.sum()/len(logs)

def support(pred,truth,cutoff):
    a,b=np.quantile(pred,[cutoff,1-cutoff])
    c,d=np.quantile(truth,[cutoff,1-cutoff])
    return min(a,c,-.12),max(b,d,.12)

def chain(s,p0,fwd,discount,loading,gridname="reference"):
    q0=tilted_q(s,p0,fwd,loading)
    if gridname=="sparse": levels=[.22,.38,.60,.76]
    elif gridname=="dense": levels=np.linspace(.18,.82,15)
    elif gridname=="irregular": levels=[.18,.22,.31,.48,.51,.72,.79,.83]
    else: levels=[.22,.30,.38,.45,.52,.60,.68,.76]
    k=np.unique(np.quantile(s,levels).round(4))
    kind=np.where(k<fwd,"put","call")
    mid=discount*(payoffs(s,k,kind).T@q0)
    half=np.maximum(.04*mid,.00005)
    return k,kind,np.maximum(mid-half,0),mid+half,mid

def _scenarios(seed,months):
    x,v,mu,omega,alpha,beta,nu,warmup=market(seed,max(months)+1)
    for month in months:
        t=warmup+month*HORIZON
        hist=x[t-warmup:t]
        future=x[t:t+HORIZON]
        for j in range(x.shape[1]):
            try:
                model=fit_garch(hist[:,j])
            except RuntimeError as exc:
                yield seed,month,j,None,None,None,exc
                continue
            oracle=Garch(mu[j],omega[j],alpha[j],beta[j],nu,v[t,j])
            yield seed,month,j,model,oracle,future[:,j],None

def scenarios(seeds,months):
    for seed in seeds:
        yield from _scenarios(seed,months)

def _calc(seed,month,j,model,oracle,future,horizon,variants):
    # Separate streams, common random numbers within numerical variants.
    rng=np.random.default_rng(np.random.SeedSequence([seed,month,j,horizon,2201]))
    pred=simulate_terminal(model,horizon,60000,rng)
    truth=simulate_terminal(oracle,horizon,30000,rng)
    predref=pred[:20000]
    bounds=support(predref,truth,.001)
    sr,p0,_=prior(truth,bounds,801)
    discount=np.exp(-RF*horizon/TRADING_DAYS); f=1/discount
    loading=4.+2.*np.sin(month*.37+j+seed*.11)
    quotes=chain(sr,p0,f,discount,loading)
    records=[]; partition_rows=[]; sample=None
    for name,spec in variants.items():
        n=spec.get("mc",20000); logs=pred[:n]
        # Fix support for MC/floor/smooth/grid variations; only cutoff changes it.
        bnd=support(predref,truth,spec["cutoff"]) if "cutoff" in spec else bounds
        s,p,ret=prior(logs,bnd,spec.get("grid",301),spec.get("smooth",.8),spec.get("floor",1e-6))
        k,kind,bid,ask,mid=quotes if "strikes" not in spec else chain(sr,p0,f,discount,loading,spec["strikes"])
        if "noise" in spec:
            noise_rng=np.random.default_rng(np.random.SeedSequence([seed,month,j,horizon,339]))
            noisy=mid+noise_rng.normal(size=len(mid))*spec["noise"]*(ask-bid)/2
            width=(ask-bid)/2
            bid=np.maximum(noisy-width,0.); ask=np.maximum(noisy+width,bid+1e-9)
        row=dict(seed=seed,month=month,asset=j,horizon=horizon,variant=name,retained=ret,
                 n_states=len(s),n_paths=n,n_strikes=len(k),predicted_state_min=s.min(),predicted_state_max=s.max())
        try:
            pr=project(s,p,k,kind,bid,ask,f,discount)
            row.update(feasible=pr.diagnostics["feasible"],forward_error=pr.diagnostics["forward_error"],
                       spread_violation=pr.diagnostics["max_spread_violation"],iterations=pr.diagnostics["iterations"],
                       pricing_rmse=pr.diagnostics["rmse"],solver=pr.diagnostics["solver"])
            if not row["feasible"]:
                records.append(row);continue
            row.update(information(s,p,pr.q))
            # Future 21d associations only for common 21d maturity; no mismatched horizon.
            if horizon==HORIZON:
                row.update(future_return=float(np.expm1(future.sum())),
                           future_vol=float(np.std(future,ddof=1)*np.sqrt(252)),
                           future_min=float(np.min(np.expm1(np.cumsum(future)))))
            for scheme in ["fixed","quantile","standardized","asymmetric"]:
                for nbin in ([3,5,9,17] if scheme!="asymmetric" else [8]):
                    edges=partition_edges(s,p,scheme,nbin)
                    d=decompose(s,p,pr.q,edges)
                    if nbin==(8 if scheme=="asymmetric" else 5) and scheme!="fixed":
                        row["cg_kl_"+scheme]=d["macro"]
                        row["cg_js_"+scheme]=d["cg_js"]
                    partition_rows.append(dict(seed=seed,month=month,asset=j,horizon=horizon,variant=name,
                       scheme=scheme,requested_bins=nbin,actual_bins=len(d["p"]),
                       kl=row["kl"],cg_kl=d["macro"],cg_js=d["cg_js"],micro_kl=d["micro_total"],
                       cg_share=d["macro"]/row["kl"] if row["kl"]>1e-14 else np.nan,
                       chain_error=d["chain_error"],**{f"p_{i}":a for i,a in enumerate(d["p"])},**{f"q_{i}":a for i,a in enumerate(d["q"])},**{f"macro_{i}":a for i,a in enumerate(d["bin_contribution"])},**{f"micro_{i}":a for i,a in enumerate(d["micro"])}))
            if name=="reference" and horizon==HORIZON:
                sample=(s,p,pr.q)
        except (RuntimeError,ValueError,FloatingPointError) as exc:
            row.update(feasible=False,error=str(exc))
        records.append(row)
    return records,partition_rows,sample

VARIANTS={
"reference":{}, "cutoff_0.0001":{"cutoff":.0001},"cutoff_0.0005":{"cutoff":.0005},
"cutoff_0.005":{"cutoff":.005},"cutoff_0.01":{"cutoff":.01},
"grid_101":{"grid":101},"grid_801":{"grid":801},
"mc_5000":{"mc":5000},"mc_60000":{"mc":60000},
"smooth_0.25":{"smooth":.25},"smooth_2":{"smooth":2.},
"floor_1e-10":{"floor":1e-10},"floor_0.01":{"floor":.01},
"strikes_sparse":{"strikes":"sparse"},"strikes_dense":{"strikes":"dense"},
"strikes_irregular":{"strikes":"irregular"},"noise_0.5":{"noise":.5},"noise_1.5":{"noise":1.5},
}

def _rank(a,b):
    mask=np.isfinite(a)&np.isfinite(b)
    return float(spearmanr(a[mask],b[mask]).statistic) if mask.sum()>=3 and np.ptp(a[mask])>0 and np.ptp(b[mask])>0 else np.nan

def rank_stability(d):
    """Paired rankings: across assets at each date, and time within each asset."""
    valid=d[d.feasible & (d.horizon==21)]
    ref=valid[valid.variant=="reference"]
    rows=[]
    for variant,sub in valid[valid.variant!="reference"].groupby("variant"):
        m=sub.merge(ref,on=["seed","month","asset"],suffixes=("_alt","_ref"))
        for metric in NAMES:
            for dimension,groups in [("asset",["seed","month"]),("time",["seed","asset"])]:
                rs=[]
                for _,g in m.groupby(groups):
                    rs.append(_rank(g[metric+"_alt"].values,g[metric+"_ref"].values))
                finite=np.asarray(rs)[np.isfinite(rs)]
                rows.append(dict(variant=variant,metric=metric,dimension=dimension,
                             mean_rho=float(finite.mean()) if len(finite) else np.nan,
                             min_rho=float(finite.min()) if len(finite) else np.nan,
                             n_groups=len(finite),paired_obs=len(m)))
            a=m[metric+"_alt"].to_numpy(); b=m[metric+"_ref"].to_numpy()
            mask=np.isfinite(a)&np.isfinite(b)
            rel=np.abs(a[mask]-b[mask])/np.maximum(np.abs(b[mask]),1e-12)
            rows.append(dict(variant=variant,metric=metric,dimension="relative_change",
                        mean_rho=np.nan,min_rho=np.nan,n_groups=int(mask.sum()),paired_obs=len(m),
                        median_relative_change=float(np.median(rel)) if len(rel) else np.nan))
    return pd.DataFrame(rows)

def _plot(root,d,parts,sample):
    valid=d[d.feasible & (d.horizon==21)].copy()
    n=valid[valid.variant=="reference"]
    c=valid[valid.variant.str.startswith("cutoff") | (valid.variant=="reference")].copy()
    c["cutoff"]=c.variant.map({"reference":.001,"cutoff_0.0001":.0001,"cutoff_0.0005":.0005,"cutoff_0.005":.005,"cutoff_0.01":.01})
    fig,ax=plt.subplots(figsize=(8,5))
    for key in ["kl","cg_kl","js","wasserstein_std","cg_js"]:
        groups=c.groupby("cutoff")[key].median()
        ax.plot(groups.index,groups.values/max(float(groups.loc[.001]),1e-12),"o-",label=key)
    ax.set_xscale("log");ax.set_xlabel("Tail probability per side");ax.set_ylabel("Median / reference median");ax.legend();fig.tight_layout()
    fig.savefig(root/"Exp12"/"cutoff_sensitivity.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for scheme,g in parts[(parts.horizon==21)&(parts.variant=="reference")].groupby("scheme"):
        z=g.groupby("requested_bins").cg_share.mean()
        ax.plot(z.index,z.values,"o-",label=scheme)
    ax.set(xlabel="Requested bins",ylabel="Mean macro KL / full KL",ylim=(0,1));ax.legend();fig.tight_layout()
    fig.savefig(root/"Exp12"/"coarse_resolution.png",dpi=140);plt.close(fig)
    corr=n[NAMES].replace([np.inf,-np.inf],np.nan).corr(method="spearman")
    fig,ax=plt.subplots(figsize=(9,7))
    im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(len(corr)),corr.columns,rotation=90);ax.set_yticks(range(len(corr)),corr.index);fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(root/"Exp13"/"information_metric_correlation.png",dpi=140);plt.close(fig)
    if sample:
        s,p,q=sample; z=decompose(s,p,q,DEFAULT_EDGES)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].plot(s-1,p/np.gradient(s),label="P");axes[0].plot(s-1,q/np.gradient(s),label="Q")
        for e in DEFAULT_EDGES:axes[0].axvline(e,lw=.5,c="grey")
        axes[0].set(xlabel="Simple return",ylabel="Density");axes[0].legend()
        idx=np.arange(5);axes[1].bar(idx-.18,z["p"],.36,label="P");axes[1].bar(idx+.18,z["q"],.36,label="Q")
        axes[1].set_xticks(idx,["Crash","Bear","Neutral","Bull","Rally"],rotation=25);axes[1].legend()
        fig.tight_layout();fig.savefig(root/"Exp12"/"distribution_coarse.png",dpi=140);plt.close(fig)
    g=n[(n.seed==n.seed.min())&(n.asset==0)].sort_values("month")
    fig,ax=plt.subplots(figsize=(8,4));ax.stackplot(g.month,g.cg_kl,g.micro_kl,labels=["Macro KL","Micro KL"],alpha=.85)
    ax.set(xlabel="Month",ylabel="KL");ax.legend();fig.tight_layout();fig.savefig(root/"Exp14"/"macro_micro_series.png",dpi=140);plt.close(fig)

def run(out,seeds=SEEDS,months=MONTHS,maturities=True):
    out=Path(out)
    for i in [12,13,14]:
        dst=out/f"Exp{i}"
        dst.mkdir(parents=True,exist_ok=True)
        config={"synthetic_only":True,"seeds":seeds,"months":months,"horizons":[21,7,63] if maturities else [21],
                "warmup":756,"n_pred_paths_max":60000,"n_oracle_paths":30000,"reference_pred_paths":20000,
                "reference_grid":301,"oracle_grid":801,"reference_cutoff_per_tail":.001,"reference_smoothing_bins":.8,
                "reference_floor_pseudocount":1e-6,"bid_ask_half_width_relative":.04,"bid_ask_half_width_floor":.00005,
                "variants":VARIANTS,"risk_free":RF,"annual_trading_days":TRADING_DAYS,"tolerance":2e-7,
                "fixed_edges":DEFAULT_EDGES.tolist(),"asymmetric_edges":ASYM_EDGES.tolist(),
                "random_stream":[ "seed","month","asset","horizon",2201 ],
                "noise_stream":[ "seed","month","asset","horizon",339 ]}
        (dst/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    records=[];parts=[];sample=None;errors=[]
    for k,(seed,month,j,model,oracle,future,error) in enumerate(scenarios(seeds,months)):
        if error:
            errors.append(dict(seed=seed,month=month,asset=j,error=str(error)));continue
        r,pa,sa=_calc(seed,month,j,model,oracle,future,21,VARIANTS)
        records.extend(r);parts.extend(pa)
        if sa is not None and sample is None: sample=sa
        # Maturity comparison changes scenario distribution and option chain.
        if maturities:
            for horizon in [7,63]:
                r,pa,_=_calc(seed,month,j,model,oracle,future,horizon,{"reference":{}})
                records.extend(r);parts.extend(pa)
        if k%12==0: print(f"Exp12-14 contexts {k+1}/{len(seeds)*len(months)*3}",flush=True)
    d=pd.DataFrame(records);a=pd.DataFrame(parts);r=rank_stability(d)
    d.to_csv(out/"Exp12"/"divergence_sensitivity.csv",index=False)
    a.to_csv(out/"Exp12"/"coarse_resolution.csv",index=False)
    r.to_csv(out/"Exp13"/"divergence_rank_stability.csv",index=False)
    d[d.feasible&(d.variant=="reference")].to_csv(out/"Exp13"/"reference_metrics.csv",index=False)
    base=d[d.feasible&(d.variant=="reference")&(d.horizon==21)]
    decomp=base[["seed","month","asset","kl","cg_kl","micro_kl","cg_share","down_kl","down_micro","up_micro","chain_error"]]
    decomp.to_csv(out/"Exp14"/"kl_decomposition.csv",index=False)
    assoc=[]
    for name in NAMES+["down_ratio","pred_vol","down_micro","up_micro"]:
        for target in ["future_return","future_vol","future_min"]:
            for asset,g in base.groupby("asset"):
                assoc.append(dict(metric=name,asset=asset,target=target,spearman=_rank(g[name].values,g[target].values),observations=len(g)))
    pd.DataFrame(assoc).to_csv(out/"Exp13"/"signal_associations.csv",index=False)
    if errors:pd.DataFrame(errors).to_csv(out/"Exp12"/"garch_failures.csv",index=False)
    _plot(out,d,a,sample)
    cut=r[(r.dimension=="relative_change")&r.variant.str.startswith("cutoff")].groupby("metric").median_relative_change.mean()
    rs=r[r.dimension.isin(["asset","time"])].groupby(["metric","dimension"]).mean_rho.mean().unstack()
    feasibility=d.groupby("variant").feasible.agg(["sum","count"])
    summary={"requested_contexts":len(seeds)*len(months)*3,"garch_failures":len(errors),"records":len(d),
             "feasible":int(d.feasible.sum()),"base_feasible":len(base),"max_chain_error":float(a.chain_error.abs().max()),
             "mean_macro_share":float(base.cg_share.mean()),"cutoff_avg_median_rel_change":cut.to_dict(),
             "mean_rank_rho":rs.to_dict(),"feasible_by_variant":feasibility.to_dict()}
    (out/"Exp12"/"diagnostics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    for exp,desc in [
        (12,"Coarse fixed/quantile/P-vol standardized/asymmetric partitions; compare resolution and one-factor perturbations. Same chain except explicitly maturity, strike-grid, or noise variants."),
        (13,"Alternative divergence metrics; Spearman ranks paired across assets/date and dates/asset, descriptive 21-day future associations. Wasserstein in return units and divided by P forecast SD; JS in nats."),
        (14,"Exact KL chain decomposition; lower/upper weighted conditional contributions. Fixed bins for series. Microscopic term is Q_k-weighted conditional KL; macro bin contributions can individually be negative.")]:
        report=f"""# Exp{exp} — Synthetic data, not historical options
{desc}

Seeds: {seeds}; months: {months}. Reference contexts feasible: {len(base)} of {len(seeds)*len(months)*3}. All calibrations: {int(d.feasible.sum())}/{len(d)} feasible, failures excluded rather than forced. Forward and spread tolerances 2e-7. GARCH failures: {len(errors)}.
Maximum chain error: {a.chain_error.abs().max():.3g}; reference average macro KL share: {base.cg_share.mean():.3%}.
Cutoff sensitivity, average across variants of paired median relative change:
```
{cut.to_string()}
```
Rank stability across perturbations (mean within cross-section or asset-time ranking):
```
{rs.to_string()}
```
Finite-support conditional distributions; no inference of untruncated exponential moments. Exact zero handling (zero numerator contributes zero, unsupported positive mass means infinity). Floor used on prior histogram counts only, not during divergence measurement.
Maturity comparison changes quote chain, not a numerical sensitivity. Missing/failed calibrations are explicit. Future associations are descriptive, not causal or independent observations; 21-day matched maturity only. Q is a pricing measure and KL is not forecast error. No live trades.
"""
        (out/f"Exp{exp}"/"report.md").write_text(report,encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=True),flush=True)

def postprocess(out):
    """Additional reproducible distribution and per-state decomposition tables."""
    out=Path(out)
    d=pd.read_csv(out/"Exp12"/"divergence_sensitivity.csv")
    a=pd.read_csv(out/"Exp12"/"coarse_resolution.csv")
    v=d[d.feasible==True]
    metrics=[]
    for (horizon,variant),g in v.groupby(["horizon","variant"]):
        for k in NAMES:
            vals=g[k].to_numpy(float);f=vals[np.isfinite(vals)]
            metrics.append(dict(horizon=horizon,variant=variant,metric=k,observations=len(vals),
                finite=len(f),nonfinite=len(vals)-len(f),mean=float(f.mean()) if len(f) else np.nan,
                std=float(f.std(ddof=1)) if len(f)>1 else np.nan,
                median=float(np.median(f)) if len(f) else np.nan,
                p05=float(np.quantile(f,.05)) if len(f) else np.nan,p95=float(np.quantile(f,.95)) if len(f) else np.nan))
    pd.DataFrame(metrics).to_csv(out/"Exp13"/"divergence_distribution.csv",index=False)
    coarse=a[(a.horizon==21)&(a.scheme=="fixed")&(a.requested_bins==5)]
    bystate=[]
    for _,r in coarse.iterrows():
        for j,name in enumerate(["Crash","Bear","Neutral","Bull","Rally"]):
            bystate.append(dict(seed=r.seed,month=r.month,asset=r.asset,variant=r.variant,state=name,
                p=r[f"p_{j}"],q=r[f"q_{j}"],macro_term=r[f"macro_{j}"],weighted_micro=r[f"micro_{j}"],
                mean_kernel=(np.exp(-RF*21/TRADING_DAYS)*r[f"q_{j}"]/r[f"p_{j}"] if r[f"p_{j}"]>0 else np.nan)))
    bystate=pd.DataFrame(bystate)
    bystate.to_csv(out/"Exp14"/"state_information_contributions.csv",index=False)
    z=a[a.horizon==21].groupby(["variant","scheme","requested_bins"])[["kl","cg_kl","cg_js","micro_kl","cg_share"]].agg(["mean","median","std"])
    z.columns=["_".join(k) for k in z.columns]
    z.reset_index().to_csv(out/"Exp14"/"macro_micro_sensitivity.csv",index=False)
    # Check every finite row, not merely a sample, against chain and data processing.
    valid=a[np.isfinite(a.kl)]
    if not np.all(valid.cg_kl<=valid.kl+1e-10): raise AssertionError("data processing violated")
    if not np.all(valid.chain_error.abs()<=1e-10): raise AssertionError("chain rule violated")
    if not np.all((v.js>=-1e-12)&(v.js<=np.log(2)+1e-12)): raise AssertionError("JS bounds")
    plot=bystate[bystate.variant=="reference"].groupby("state")[["macro_term","weighted_micro"]].mean().reindex(["Crash","Bear","Neutral","Bull","Rally"])
    fig,ax=plt.subplots(figsize=(8,4))
    plot.plot.bar(ax=ax,rot=20)
    ax.set(ylabel="Mean KL contribution",title="State-level contributions (macro terms may be signed)")
    fig.tight_layout();fig.savefig(out/"Exp14"/"state_contributions.png",dpi=140);plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=Path("research_results_stage2"))
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    ap.add_argument("--months",type=int,nargs="+",default=MONTHS)
    ap.add_argument("--no-maturities",action="store_true")
    args=ap.parse_args()
    run(args.output,args.seeds,args.months,not args.no_maturities)
    postprocess(args.output)





