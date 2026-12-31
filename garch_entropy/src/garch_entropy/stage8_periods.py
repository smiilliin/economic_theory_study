"""Stage8 Exp107/111: frozen native period dependence and paired inference.

Read prior Stage6/7 cached daily returns and targets by manifest policy IDs.
Never re-estimate models, re-trade omitted periods, or link NAV across gaps.
Market regime labels use only past observation-close history except explicitly
descriptive ex-post market proxy sign. No network or orders.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TICKERS=("MSFT","JPM","XOM","KO","JNJ","CAT")
NATIVE_PAIRS=[("M1","B1"),("M2","B2"),("M3","B1"),("M4","B2"),("M2","C2")]
REF={"B0":None,"B1":"B0","B2":"B0","B3":"B2","M1":"B1","M2":"B2","M3":"B1","M4":"B2","C2":"B2"}
DAILY_COLUMNS=["policy","fee","date","cohort","nav","daily_return","daily_sgov","turnover","cost"]

def read_native(manifest_path,root="."):
    manifest=json.loads(Path(manifest_path).read_text(encoding="utf-8"));root=Path(root)
    models=manifest["models"];fee=float(manifest["representative_fee"])
    frames=[];targets=[]
    for st in sorted({v["stage"] for v in models.values()}):
        source=root/f"research_results_stage{st}"/"portfolio_daily_returns.csv"
        daily=pd.read_csv(source,usecols=DAILY_COLUMNS)
        targetsource=root/f"research_results_stage{st}"/"target_weights.csv"
        cols=["policy","date","execution","end","Q_coverage","risky_exposure",*TICKERS,"SGOV"]
        # Stage6 targets have target_design_fee. Stage7 targets fee-independent.
        header=pd.read_csv(targetsource,nrows=0).columns
        if "target_design_fee" in header:cols.append("target_design_fee")
        tab=pd.read_csv(targetsource,usecols=cols)
        for mid,spec in models.items():
            if spec["stage"]!=st:continue
            x=daily[(daily.policy==spec["policy"])&np.isclose(daily.fee,fee,rtol=0,atol=1e-12)].copy()
            x=x.sort_values("date").reset_index(drop=True)
            if len(x)!=231 or x.date.duplicated().any() or x.cohort.nunique()!=11 or x.cohort.value_counts().nunique()!=1:
                raise ValueError(f"frozen daily path incomplete {mid}")
            if not np.isfinite(x[["nav","daily_return","daily_sgov","turnover","cost"]].to_numpy(float)).all() or np.any(x.daily_return<=-1):
                raise ValueError(f"invalid frozen path {mid}")
            np.testing.assert_allclose(np.cumprod(1+x.daily_return),x.nav,rtol=1e-9,atol=1e-10)
            x.insert(0,"model_id",mid);x["source_stage"]=st;x["source_path"]=str(source)
            x["day_index"]=np.arange(len(x))
            frames.append(x)
            y=tab[tab.policy==spec["policy"]].copy()
            if "target_design_fee" in y:y=y[np.isclose(y.target_design_fee,fee,rtol=0,atol=1e-12)]
            if len(y)!=11 or y.date.duplicated().any() or set(y.date)!=set(x.cohort):raise ValueError(f"frozen target incomplete {mid}")
            y["max_risky_weight"]=y[list(TICKERS)].max(axis=1);y["model_id"]=mid
            y["source_stage"]=st
            targets.append(y)
    native=pd.concat(frames,ignore_index=True);target=pd.concat(targets,ignore_index=True)
    first=frames[0][["date","cohort","daily_sgov"]].reset_index(drop=True)
    for x in frames[1:]:
        assert x[["date","cohort"]].reset_index(drop=True).equals(first[["date","cohort"]])
        np.testing.assert_allclose(x.daily_sgov,first.daily_sgov,atol=1e-15,rtol=0)
    # Common actual target dates, risk-asset cap at initial portfolio targets.
    if (target.max_risky_weight>.3000001).any():raise ValueError("frozen cap violation")
    return manifest,native,target

def get_market_regimes(native,targets):
    """Pre-date market trend/vol using local Stage4 adjusted close only."""
    from .stage4_historical import load_prices
    prices=load_prices() # local file parser, no API
    close=pd.concat({t:prices[t].adj_close for t in TICKERS},axis=1).dropna()
    # Daily rebalanced equal-weight risky proxy: not a traded portfolio.
    ew=close.pct_change().dropna().mean(axis=1)
    first=native[native.model_id==native.model_id.iloc[0]]
    rows=[];earlier=[]
    for j,cohort in enumerate(sorted(first.cohort.unique())):
        date=pd.Timestamp(cohort)
        hist=ew.loc[:date].tail(63)
        hist_ok=len(hist)==63
        trend=float(np.log1p(hist).sum()) if hist_ok else np.nan
        trailing_vol=float(hist.std(ddof=1)*np.sqrt(252)) if hist_ok else np.nan
        median=float(np.median(earlier)) if earlier else np.nan
        # median uses strictly earlier observation dates, not current date.
        vol_regime=("high" if trailing_vol>median else "low_or_equal") if np.isfinite(trailing_vol) and np.isfinite(median) else "missing_warmup"
        trend_regime=("up" if trend>0 else "down_or_flat") if hist_ok else "missing_history"
        qvals=targets[targets.date==cohort].Q_coverage.unique()
        if len(qvals)!=1:raise ValueError(f"model-specific Q coverage inconsistent {cohort}")
        q=int(qvals[0])
        realized_dates=pd.to_datetime(first[first.cohort==cohort].date)
        realized=ew.reindex(realized_dates)
        if realized.isna().any():raise ValueError("missing realized proxy day")
        future_log=float(np.log1p(realized).sum())
        rows.append(dict(cohort=cohort,period_index=j+1,half="first5" if j<5 else "last6",
                         trailing_trend_log=trend,trailing_annual_vol=trailing_vol,prior_observation_vol_median=median,
                         prior_vol_observation_count=len(earlier),prior63_count=len(hist),
                         history_start=str(hist.index[0].date()) if len(hist) else None,
                         history_end=str(hist.index[-1].date()) if len(hist) else None,
                         trend_regime=trend_regime,volatility_regime=vol_regime,q_coverage=q,
                         q_regime="low_coverage_le3" if q<=3 else "high_coverage_gt3",
                         realized_proxy_log_return=future_log,realized_proxy_return=float(np.expm1(future_log)),
                         realized_proxy_regime="gain" if future_log>0 else "loss_or_flat",
                         realized_proxy_classification="ex_post_descriptive_only",
                         pre_observation_regime=True))
        if hist_ok:earlier.append(trailing_vol)
    return pd.DataFrame(rows)

def _mdd(r):
    if not len(r):return np.nan
    nav=np.r_[1.,np.cumprod(1+np.asarray(r,float))]
    return float(np.min(nav/np.maximum.accumulate(nav)-1))

def summarize_selected(d,allow_contiguous_drawdown=True):
    """Aggregate original daily contributions on selected dates.

    Noncontiguous subsets explicitly do not form replacement portfolio paths.
    Return aggregates sum original log increments; volatility/Sharpe describe
    the selected original daily observations, not a simulated investment.
    """
    x=d.sort_values("day_index")
    r=x.daily_return.to_numpy(float);cash=x.daily_sgov.to_numpy(float);ex=r-cash
    idx=x.day_index.to_numpy(int)
    if not len(r):return dict(days=0)
    logret=float(np.log1p(r).sum());logcash=float(np.log1p(cash).sum())
    std=float(np.std(ex,ddof=1)) if len(r)>1 else np.nan
    down=float(np.sqrt(np.mean(np.minimum(ex,0)**2)))
    contiguous=bool(len(idx)<=1 or np.all(np.diff(idx)==1))
    segments=np.split(r,np.where(np.diff(idx)!=1)[0]+1)
    return dict(days=len(r),periods=x.cohort.nunique(),log_return_contribution=logret,
                selected_return_aggregate=float(np.expm1(logret)),sgov_log_contribution=logcash,
                excess_log_contribution=logret-logcash,
                selected_daily_vol_ann=float(np.std(r,ddof=1)*np.sqrt(252)) if len(r)>1 else np.nan,
                selected_daily_excess_sharpe=float(np.mean(ex)/std*np.sqrt(252)) if std>1e-12 else np.nan,
                selected_daily_sortino=float(np.mean(ex)/down*np.sqrt(252)) if down>1e-12 else np.nan,
                selected_daily_CVaR95=float(np.mean(np.sort(r)[:max(1,int(np.ceil(.05*len(r))))])),
                turnover_sum=float(x.turnover.sum()),cost_fraction_sum=float(x.cost.sum()),
                contiguous_days=contiguous,mdd_contiguous_only=_mdd(r) if contiguous and allow_contiguous_drawdown else np.nan,
                worst_retained_contiguous_segment_mdd=float(min(_mdd(s) for s in segments)),
                continuous_cagr=np.nan,path_recomputed=False)

def period_contributions(native,targets,regimes):
    rows=[]
    for (mid,cohort),g in native.groupby(["model_id","cohort"]):
        y=targets[(targets.model_id==mid)&(targets.date==cohort)].iloc[0]
        row=dict(model_id=mid,cohort=cohort,execution=y.execution,period_end=y.end,
                 first_return_date=g.date.min(),last_return_date=g.date.max(),
                 target_risky_exposure=float(y.risky_exposure),max_risky_weight=float(y.max_risky_weight),
                 **summarize_selected(g))
        rows.append(row)
    out=pd.DataFrame(rows).merge(regimes,on="cohort",validate="many_to_one")
    ref=out[["model_id","cohort","log_return_contribution"]].copy()
    lookup=ref.set_index(["model_id","cohort"]).log_return_contribution
    out["reference_model"]=out.model_id.map(REF)
    out["log_diff_vs_reference"]=[r.log_return_contribution-lookup.loc[(r.reference_model,r.cohort)] if pd.notna(r.reference_model) else np.nan for r in out.itertuples()]
    out["log_diff_vs_B0"]=[r.log_return_contribution-lookup.loc[("B0",r.cohort)] for r in out.itertuples()]
    out["log_diff_vs_C2"]=np.where(out.model_id=="M2",[r.log_return_contribution-lookup.loc[("C2",r.cohort)] for r in out.itertuples()],np.nan)
    for col in ["log_return_contribution","log_diff_vs_reference"]:
        totals=out.groupby("model_id")[col].transform("sum")
        abs_total=out.groupby("model_id")[col].transform(lambda x:x.abs().sum())
        out[col+"_signed_share"]=out[col]/totals.where(totals.abs()>1e-12)
        out[col+"_absolute_share"]=out[col].abs()/abs_total.where(abs_total>1e-12)
    return out

def period_loo(native,period):
    rows=[];pidx=period.set_index(["model_id","cohort"])
    for mid,g in native.groupby("model_id"):
        refid=REF[mid];ref=native[native.model_id==refid] if refid else None
        original=float(np.log1p(g.daily_return).sum())
        for omit in sorted(g.cohort.unique()):
            d=g[g.cohort!=omit];stats=summarize_selected(d)
            removed=float(pidx.loc[(mid,omit),"log_return_contribution"])
            if abs(stats["log_return_contribution"]+removed-original)>1e-11:raise AssertionError("omission not additive")
            ref_log=float(np.log1p(ref[ref.cohort!=omit].daily_return).sum()) if ref is not None else np.nan
            rows.append(dict(model_id=mid,omitted_cohort=omit,reference_model=refid,
                  original_log_return=original,omitted_log_contribution=removed,
                  retained_log_diff_vs_reference=stats["log_return_contribution"]-ref_log,
                  omitted_excess_log_contribution=float(pidx.loc[(mid,omit),"excess_log_contribution"]),
                  retrained=False,subsample_is_not_fresh_backtest=True,**stats))
    out=pd.DataFrame(rows)
    out["return_rank_retained"]=out.groupby("omitted_cohort").selected_return_aggregate.rank(ascending=False,method="min")
    return out

def regime_performance(native,regimes):
    output=[]
    for column,status in [("half","predeclared_sample_split"),("trend_regime","asof_prior63_EW_trend"),
                          ("volatility_regime","asof_prior63_EW_vol_vs_strict_earlier_median"),
                          ("q_regime","asof_quality_filter"),("realized_proxy_regime","ex_post_descriptive_only")]:
        for label,g in regimes.groupby(column):
            cohorts=set(g.cohort)
            for model,d in native[native.cohort.isin(cohorts)].groupby("model_id"):
                stats=summarize_selected(d)
                output.append(dict(regime_type=column,regime=label,classification=status,model_id=model,
                                   selected_cohorts=";".join(sorted(cohorts)),**stats))
    out=pd.DataFrame(output)
    lookup=out.set_index(["regime_type","regime","model_id"]).log_return_contribution
    out["reference_model"]=out.model_id.map(REF)
    out["log_diff_vs_reference"]=[r.log_return_contribution-lookup.loc[(r.regime_type,r.regime,r.reference_model)] if pd.notna(r.reference_model) else np.nan for r in out.itertuples()]
    return out

def paired_period_bootstrap(a,b,blocks=(1,2,3,4),replicates=4000,seed=810112):
    """Paired circular blocks of complete observation cohorts, shared draw."""
    m=a[["date","cohort","daily_return"]].merge(b[["date","cohort","daily_return"]],on=["date","cohort"],suffixes=("_new","_ref"),validate="one_to_one")
    if len(m)!=len(a) or len(m)!=len(b):raise ValueError("paired paths differ in dates/cohorts")
    m["delta"]=np.log1p(m.daily_return_new)-np.log1p(m.daily_return_ref)
    per=m.groupby("cohort",sort=True).delta.sum().to_numpy()
    n=len(per)
    if n<2:raise ValueError("need at least two cohorts")
    estimate=float(per.mean())
    rows=[]
    for block in blocks:
        B=min(block,n);rng=np.random.default_rng(seed)
        starts=rng.integers(0,n,size=(replicates,int(np.ceil(n/B))))
        ids=((starts[:,:,None]+np.arange(B))%n).reshape(replicates,-1)[:,:n]
        bs=per[ids].mean(axis=1)
        lo,hi=np.quantile(bs,[.025,.975])
        p=float((1+np.count_nonzero(np.abs(bs-estimate)>=abs(estimate)))/(replicates+1))
        rows.append(dict(block=block,effective_block=B,replicates=replicates,seed=seed,periods=n,days=len(m),
                         estimate_mean_period_log_diff=estimate,ci_low=float(lo),ci_high=float(hi),
                         sample_total_log_diff=float(per.sum()),aggregate_ci_low=float(lo*n),aggregate_ci_high=float(hi*n),
                         p_boot_centered=p,positive_periods=int(np.count_nonzero(per>0)),
                         max_abs_period_log_diff=float(np.max(np.abs(per))),
                         max_abs_daily_log_diff=float(m.delta.abs().max()),
                         practical_equivalence_1e7=bool(np.max(np.abs(per))<1e-7)))
    return pd.DataFrame(rows)

def holm_table(rows,group=("family","block")):
    out=pd.DataFrame(rows).copy();out["p_holm"]=np.nan
    for _,g in out.groupby(list(group),dropna=False):
        p=g.p_boot_centered.dropna().sort_values()
        if len(p):out.loc[p.index,"p_holm"]=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p.to_numpy()))
    return out

def native_bootstrap(native,manifest):
    rows=[];settings=manifest["stats"]
    for mid,ref in NATIVE_PAIRS:
        a=native[native.model_id==mid];b=native[native.model_id==ref]
        q=paired_period_bootstrap(a,b,tuple(settings["block_dates"]),int(settings["replicates"]),int(settings["bootstrap_seed"]))
        q["family"]="native_representative_contrasts";q["model"]=mid;q["reference"]=ref
        q["contrast"]="M1_native_sizing_vs_fixed" if mid=="M1" else ("same_budget_numerical_equivalence" if ref=="C2" else "native_same_fixed_exposure")
        rows.extend(q.to_dict("records"))
    return holm_table(rows)

def _plots(period,loo,regimes,out):
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
    for ax,mid in zip(axes.flat,["M1","M2","M3","M4"]):
        d=period[period.model_id==mid].sort_values("period_index")
        v=100*d.log_diff_vs_reference.to_numpy()
        ax.bar(d.period_index,v,color=np.where(v>=0,"#397d80","#b15b5b"))
        ax.axhline(0,lw=.7,color="black")
        ax.set(title=f"{mid} vs {REF[mid]} (native)",ylabel="Period log-return diff (%)")
    for ax in axes[-1]:ax.set_xlabel("Observation cohort")
    fig.tight_layout();fig.savefig(out/"period_contribution.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for mid,g in loo[loo.model_id.isin(["M1","M2","M3","M4"])].groupby("model_id"):
        g=g.sort_values("omitted_cohort")
        ax.plot(np.arange(1,len(g)+1),100*g.retained_log_diff_vs_reference,"o-",label=f"{mid}−{REF[mid]}")
    ax.axhline(0,color="black",lw=.8);ax.set(xlabel="Omitted observation cohort",ylabel="Remaining paired log difference (%)",
                title="LOO contribution aggregate — not re-traded NAV");ax.legend();fig.tight_layout()
    fig.savefig(out/"period_loo_sensitivity.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,key in zip(axes.flat,["half","trend_regime","volatility_regime","q_regime"]):
        z=regimes[(regimes.regime_type==key)&regimes.model_id.isin(["M1","M2","M3","M4"])]
        f=z.pivot(index="regime",columns="model_id",values="log_diff_vs_reference")*100
        f.plot.bar(ax=ax,rot=20);ax.axhline(0,lw=.6,c="black")
        ax.set(title=key,ylabel="Selected log-return diff (%)",xlabel="")
        ax.legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(out/"regime_performance.png",dpi=150);plt.close(fig)

def run(manifest_path,output=None,root="."):
    output=Path(output or Path(manifest_path).parent);output.mkdir(parents=True,exist_ok=True)
    e107=output/"Exp107";e111=output/"Exp111";e107.mkdir(exist_ok=True);e111.mkdir(exist_ok=True)
    manifest,native,target=read_native(manifest_path,root)
    labels=get_market_regimes(native,target)
    period=period_contributions(native,target,labels);loo=period_loo(native,period);regime=regime_performance(native,labels)
    boot=native_bootstrap(native,manifest)
    for name,df in [("period_contribution.csv",period),("period_loo.csv",loo),("regime_performance.csv",regime),
                    ("period_regime_labels.csv",labels)]:
        df.to_csv(output/name,index=False);df.to_csv(e107/name,index=False)
    boot.to_csv(output/"paired_bootstrap_results.csv",index=False);boot.to_csv(e111/"paired_bootstrap_results.csv",index=False)
    _plots(period,loo,regime,e107)
    # Additive paired concentration / omitted-period directional stability.
    stability=[]
    for model,ref in NATIVE_PAIRS:
        a=period[period.model_id==model][["cohort","log_return_contribution"]]
        b=period[period.model_id==ref][["cohort","log_return_contribution"]]
        x=a.merge(b,on="cohort",suffixes=("_a","_b"))
        delta=x.log_return_contribution_a-x.log_return_contribution_b
        total=float(delta.sum())
        left=total-delta
        stability.append(dict(model=model,reference=ref,all_period_log_difference=total,
                              positive_periods=int((delta>0).sum()),largest_abs_period_share=float(delta.abs().max()/max(delta.abs().sum(),1e-15)),
                              loo_min=float(left.min()),loo_max=float(left.max()),
                              loo_positive_count=int((left>0).sum()),largest_absolute_cohort=x.loc[delta.abs().idxmax(),"cohort"]))
    st=pd.DataFrame(stability);st.to_csv(e107/"paired_period_dependence.csv",index=False)
    b3=boot[boot.block==manifest["stats"]["primary_block"]][["model","reference","estimate_mean_period_log_diff","ci_low","ci_high","p_holm","practical_equivalence_1e7"]]
    report=f"""# Exp107/111 — Frozen native period/regime dependence

No model re-fit or re-selection. Manifest exact policy identifiers, representative
fee 10bps each side, prior cached daily returns, all nine native B0–B3,M1–M4,C2
231 days in 11 cohorts ×21. Source NAV equals compounded original daily returns.
No API or execution. Current sample is reused exploratory data, not independent.

Period returns are sums of original net daily log contributions. Paired comparison
M1 vs B1 includes different outer exposure and is not an internal-allocation
effect; M2 vs B2 and M3/M4 vs B1/B2 fixed 6/7; M2 vs C2 same-budget numerical
equivalence. Leave-one-period-out omits that period's actual log contribution,
does NOT retrain, reinitialize, bridge asset holdings, or represent a fresh
counterfactual trading path. Subsample aggregate is exp(sum retained log returns)-1.
Selected-day Sharpe/volatility descriptive only; no contiguous MDD on gaps and
no subperiod CAGR. MDD inside a contiguous retained segment is reset within
that segment, not a new realized backtest. Cost fractions summed as originally
recorded, not dollar costs.

Predeclared market labels on six-risk-asset daily equal-weight proxy: cumulative
prior63 simple-return proxy trend >0 (up) vs down/flat; annualized prior63 daily
simple vol > median of strictly earlier observation-date vol estimates (high)
else low/equal; FIRST DATE unclassified warmup, not retroactively assigned.
Historical closes only through observation date. Q coverage <=3 low else high,
observed hard-Q counts. First five vs last six observation cohorts. Realized
future period proxy gain/loss is EX-POST descriptive classification, never a
predictive state input. See period_regime_labels.csv with dates, medians, counts.

## Paired concentration and omission diagnostics
```
{st.to_string(index=False)}
```
## Primary statistical contrast: block length 3, 4,000 resamples
```
{b3.to_string(index=False)}
```
Whole-date circular moving blocks on 11 paired cohort net log-return differences,
mean per 21-day cohort as estimand; optional aggregate CI is 11×mean CI.
Manifest seed {manifest["stats"]["bootstrap_seed"]}; blocks 1,2,3,4. Approximate
two-sided centered bootstrap p=(1+#|boot-estimate|>=|estimate|)/(4000+1);
Holm within same block length native five-contrast family. Numerical same-budget
equivalence flag checks maximum absolute period log difference <1e-7, not a
power claim or market evidence. Low effective temporal n, clustered asset
returns, reused sample, no definitive superiority claims.
"""
    (e107/"period_regime_methodology.md").write_text(report,encoding="utf-8")
    (e111/"paired_inference_methodology.md").write_text(report,encoding="utf-8")
    print(st.to_string(index=False),flush=True);print(b3.to_string(index=False),flush=True)
    print("period",len(period),"LOO",len(loo),"regime",len(regime),"bootstrap",len(boot),flush=True)
    return period,loo,regime,boot

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",type=Path,default=Path("research_results_stage8/frozen_model_manifest.json"))
    ap.add_argument("--output",type=Path)
    ap.add_argument("--root",default=".")
    a=ap.parse_args();run(a.manifest,a.output,a.root)


