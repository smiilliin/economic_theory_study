"""Stage6 Exp60–63/74 Gibbs risk budgets, read-only cached historical inputs.

No API, data mutation or trades. Information ranks/z-scores use strictly
earlier observed dates. Missing Q is not a zero raw divergence: it receives
a baseline multiplier 1, and its signal remains missing in audit outputs.
"""
from pathlib import Path
from functools import lru_cache
from copy import deepcopy
import hashlib
import numpy as np
import pandas as pd
from scipy.special import logsumexp,rel_entr
from scipy.optimize import minimize
from .stage5_budget import _signal_from_frame,_es,TICKERS
from .stage2_divergence import divergence

METRICS=("raw_kl","cg_kl_quantile","js","wasserstein_std","down_kl","macro_kernel_down","down_prob_diff","fusion_cvar_delta")
CONTROL_METRICS=("garch_vol","garch_cvar","realized_vol")
ALL_METRICS=METRICS+CONTROL_METRICS
ETA_GRID=(0.,.25,.5,1.,2.,4.)
DIRECTIONS=("defensive","reward")
TRANSFORMS=("rank","z")
PLACEBOS=("none","permute","delay","past_random","noise")
SEEDS=(6024,6025,6026)
MIN_PRIOR_DATES=3
METRIC_ALIASES={"kl":"raw_kl","cg_kl":"cg_kl_quantile","wasserstein":"wasserstein_std","downside_kl":"down_kl",
                "macro_kernel":"macro_kernel_down","downside_prob_diff":"down_prob_diff","cvar_delta":"fusion_cvar_delta",
                "garch_volatility":"garch_vol","realized_volatility":"realized_vol","past_vol":"realized_vol"}
PLACEBO_ALIASES={"shuffle":"permute","permutation":"permute","cross_asset":"permute","cross_sectional":"permute",
                 "lag":"delay","lagged":"delay","random":"past_random","random_past":"past_random","matched_noise":"noise",
                 "scale_matched_noise":"noise"}

def _metric(metric):return METRIC_ALIASES.get(metric,metric)
def _transform_alias(transform):return {"zscore":"z","standardized":"z","centered_rank":"rank"}.get(transform,transform)
def _placebo_alias(placebo):return PLACEBO_ALIASES.get(placebo,placebo)

def _date(value):return pd.Timestamp(value).strftime("%Y-%m-%d")

def _raw_inputs(root):
    folder=Path(root)
    dist=folder/"distributions" if (folder/"distributions").is_dir() else folder
    table=pd.read_csv(dist.parent/"calibration.csv")
    table["date"]=pd.to_datetime(table.date).dt.strftime("%Y-%m-%d")
    if table.duplicated(["date","ticker"]).any():raise ValueError("duplicate Stage4 calibration cohort")
    table=table.set_index(["date","ticker"])
    # Existing load_prices is a local CSV parser only. Common dates, no API.
    from .stage4_historical import load_prices
    prices=load_prices()
    close=pd.concat({t:prices[t].adj_close for t in TICKERS},axis=1).dropna()
    panel={}
    for key in sorted(set(table.index.get_level_values(0))):
        date=pd.Timestamp(key)
        h=np.diff(np.log(close.loc[:date].to_numpy(float)),axis=0)
        past=h[-63:] if len(h)>=63 else h
        realized=np.std(past,axis=0,ddof=1)*np.sqrt(252) if len(past)>=2 else np.full(len(TICKERS),np.nan)
        entries=[]
        for j,ticker in enumerate(TICKERS):
            f=pd.read_csv(dist/key/f"{ticker}.csv")
            c=table.loc[(key,ticker)]
            s=f.state.to_numpy(float);p=f.P.to_numpy(float)
            if np.any(~np.isfinite(s)) or np.any(s<=0) or np.any(np.diff(s)<=0) or np.any(p<0) or not np.isfinite(p).all() or not np.isclose(p.sum(),1.,atol=1e-7,rtol=0):
                raise ValueError(f"invalid prior {key} {ticker}")
            p=p/p.sum()
            accepted=str(c.status)=="hard_Q" and str(c.wide_feasible).lower() in ("true","1")
            if accepted != ("Q" in f):raise ValueError(f"Q cache/calibration inconsistent {key} {ticker}")
            D=int(c.D);T=float(c["T"]);y=float(c.dividend_yield_proxy);discount=float(np.exp(-float(c.rate_cc)*T))
            adjusted=s*np.exp(y*T)
            # P controls use the same total-return proxy as Stage4/5 scenarios.
            cvar,_=_es(1-adjusted,p,.05)
            r=dict(date=key,ticker=ticker,q_available=accepted,calibration_status=str(c.status),horizon=D,
                   prior_price_asof=key,realized_vol_lookback=len(past),
                   garch_vol=float(np.sqrt(p@((adjusted-p@adjusted)**2))*np.sqrt(252/D)),
                   garch_cvar=float(cvar),realized_vol=float(realized[j]))
            r.update({m:np.nan for m in METRICS})
            if accepted:
                q=f.Q.to_numpy(float)
                if np.any(q<0) or not np.isfinite(q).all() or not np.isclose(q.sum(),1.,atol=1e-7,rtol=0):
                    raise ValueError(f"invalid hard Q {key} {ticker}")
                q=q/q.sum()
                info=_signal_from_frame(f,discount)
                if info is None:raise ValueError(f"hard Q information unavailable {key} {ticker}")
                r.update({m:info[m] for m in METRICS if m!="raw_kl"},raw_kl=divergence(q,p))
            entries.append(r)
        panel[key]=entries
    return panel

def _prior_values(data,date,metric,mask_q=False):
    vals=[];dates=[]
    for dd,rows in sorted(data.items()):
        if dd>=date:break
        v=[float(r[metric]) for r in rows if (not mask_q or r["q_available"]) and r.get(metric) is not None and np.isfinite(r.get(metric,np.nan))]
        if v:vals.extend(v);dates.append(dd)
    return np.asarray(vals,float),dates

def _transformed(values,prior,transform):
    v=np.asarray(values,float)
    if transform=="rank":
        s=np.sort(prior)
        out=(np.searchsorted(s,v,side="left")+np.searchsorted(s,v,side="right"))/(2*len(s))-.5
        return out,out.copy()
    if transform=="z":
        mu=float(np.mean(prior));sd=float(np.std(prior,ddof=1)) if len(prior)>1 else 0.
        if sd<=1e-12:return np.zeros_like(v),np.zeros_like(v)
        raw=(v-mu)/sd
        return np.clip(raw,-3.,3.),raw
    raise ValueError("transform rank or z")

def _signal_vector(data,date,metric,transform,mask_q=False):
    rows=data.get(date)
    if rows is None:raise ValueError(f"no cached observation date: {date}")
    raw=np.array([float(r[metric]) if r.get(metric) is not None else np.nan for r in rows])
    q_mask=np.array([bool(r["q_available"]) for r in rows])
    eligible=np.isfinite(raw)
    if metric in METRICS or mask_q:eligible=eligible&q_mask
    prior,dates=_prior_values(data,date,metric,mask_q)
    v=np.full(len(rows),np.nan);raw_z=v.copy()
    ready=len(dates)>=MIN_PRIOR_DATES
    constant=bool(len(prior)>1 and np.std(prior,ddof=1)<=1e-12)
    if ready and eligible.any():
        v[eligible],raw_z[eligible]=_transformed(raw[eligible],prior,transform)
    past,_=_transformed(prior,prior,transform) if ready else (np.array([]),np.array([]))
    # Missing Q and warmup remain NaN in transformed vector.
    diag=dict(date=date,metric=metric,transform=transform,mask_q=bool(mask_q),q_available=int(q_mask.sum()),
              raw_available=int(eligible.sum()),rank_or_z_ready=int(np.isfinite(v).sum()),
              warmup_count=int(eligible.sum()) if not ready else 0,prior_dates=len(dates),prior_observations=len(prior),
              prior_last_date=dates[-1] if dates else None,prior_mean=float(prior.mean()) if len(prior) else np.nan,
              prior_std=float(np.std(prior,ddof=1)) if len(prior)>1 else np.nan,constant_history=constant,
              raw_values=raw.tolist(),q_available_mask=q_mask.tolist(),transformed_raw=raw_z.tolist(),
              score_before_placebo=v.tolist(),prior_transformed_rms=float(np.sqrt(np.mean(past**2))) if len(past) else np.nan)
    return v,diag,past

@lru_cache(maxsize=4)
def _cached_raw(path):return _raw_inputs(Path(path))

def build_signal_data(contexts=None,folder="research_results_stage4"):
    """Return all 11 observation dates, independent of 10 tradable intervals.

    Optional Stage5 contexts verify date/asset coverage; no future prices or
    realized target fields taken from contexts. Local source is immutable.
    """
    data=deepcopy(_cached_raw(str(Path(folder).resolve())))
    if contexts is not None:
        for c in contexts:
            d=_date(c["date"])
            if d not in data:raise ValueError(f"context date not in Stage4: {d}")
            if "coverage" in c and int(c["coverage"])!=sum(r["q_available"] for r in data[d]):
                raise ValueError(f"context Q coverage mismatch {d}")
            if "h" in c:
                h=np.asarray(c["h"])
                if len(h)>1 and h.shape[1]>=len(TICKERS):
                    v=np.std(h[-63:,:len(TICKERS)],axis=0,ddof=1)*np.sqrt(252)
                    for j,r in enumerate(data[d]):
                        if abs(v[j]-r["realized_vol"])>1e-8:
                            raise ValueError(f"context realized volatility mismatch {d} {r['ticker']}")
    return data

def signals_for_date(date,folder="research_results_stage4",data=None):
    date=_date(date)
    if data is None:data=_cached_raw(str(Path(folder).resolve()))
    rows=deepcopy(data[date])
    for m in ALL_METRICS:
        rk,rd,_=_signal_vector(data,date,m,"rank")
        z,zd,_=_signal_vector(data,date,m,"z")
        for i,r in enumerate(rows):
            r.setdefault("ranks",{})[m]=float(rk[i]) if np.isfinite(rk[i]) else None
            r.setdefault("z",{})[m]=float(z[i]) if np.isfinite(z[i]) else None
            r.setdefault("rank_prior_dates",{})[m]=rd["prior_dates"]
            r.setdefault("z_raw",{})[m]=zd["transformed_raw"][i]
    return rows

def _rng(seed,date,metric,placebo):
    # Independent of eta / direction / transform => common random draw across sweeps.
    token=int.from_bytes(hashlib.sha256(f"{metric}|{placebo}".encode()).digest()[:4],"little")
    return np.random.default_rng(np.random.SeedSequence([int(seed),int(date.replace("-","")),token]))

def _apply_placebo(v,data,date,metric,transform,mask_q,placebo,seed,past,delay_steps):
    active=np.flatnonzero(np.isfinite(v));out=v.copy()
    details=dict(placebo=placebo,seed=int(seed),original_active=len(active),delay_source_date=None,
                 permuted_count=0,scale_rms_before=np.nan,scale_rms_after=np.nan)
    if not len(active) or placebo=="none":return out,details
    rng=_rng(seed,date,metric,placebo)
    if placebo=="permute":
        perm=rng.permutation(active);out[active]=v[perm]
        details["permuted_count"]=int(np.count_nonzero(perm!=active))
    elif placebo=="delay":
        past_dates=[d for d in sorted(data) if d<date]
        out[:]=np.nan
        if len(past_dates)>=delay_steps:
            when=past_dates[-delay_steps]
            lag,_,_=_signal_vector(data,when,metric,transform,mask_q)
            out[active]=lag[active]
            details["delay_source_date"]=when
    elif placebo=="past_random":
        out[:]=np.nan
        if len(past):out[active]=rng.choice(past,size=len(active),replace=True)
    elif placebo=="noise":
        # Symmetric Rademacher noise: zero mean in distribution, exact RMS equal
        # to strictly historical transformed scores; no matching using target data.
        out[:]=np.nan
        if len(past):
            rms=float(np.sqrt(np.mean(past**2)))
            out[active]=rms*rng.choice(np.array([-1.,1.]),size=len(active))
            details["scale_rms_before"]=rms
            details["scale_rms_after"]=float(np.sqrt(np.mean(out[active]**2)))
    else:raise ValueError("unknown placebo")
    return out,details

def gibbs_budget(scores,eta,direction="defensive",b_ref=None):
    """Numerically stable Gibbs solution. NaN score = unchanged multiplier.
    The raw information is still missing; zero effective exponent is a policy,
    not a measurement. Variational objective for reward uses signed -I.
    """
    x=np.asarray(scores,float)
    if x.ndim!=1 or len(x)==0 or eta<0 or not np.isfinite(eta):raise ValueError("invalid scores/eta")
    if np.isinf(x).any():raise ValueError("infinite transformed score")
    if direction not in DIRECTIONS:raise ValueError("direction defensive/reward")
    ref=np.full(len(x),1/len(x)) if b_ref is None else np.asarray(b_ref,float)
    if ref.shape!=x.shape or np.any(ref<=0) or not np.isfinite(ref).all() or ref.sum()<=0:raise ValueError("positive baseline budget required")
    ref=ref/ref.sum()
    effective=np.where(np.isfinite(x),x,0.)
    signed=effective*(1 if direction=="defensive" else -1.)
    logits=np.log(ref)-eta*signed
    logz=float(logsumexp(logits))
    b=np.exp(logits-logz);b/=b.sum()
    if eta==0.:b=ref.copy();logz=0.
    kl=float(rel_entr(b,ref).sum())
    obj=float(b@signed+kl/eta) if eta>0 else np.nan
    opt=float(-logz/eta) if eta>0 else np.nan
    return b,dict(eta=float(eta),direction=direction,b_ref=ref.tolist(),risk_budget=b.tolist(),budget=b.tolist(),
                  effective_scores=effective.tolist(),signal_scores=x.tolist(),signed_scores=signed.tolist(),
                  multiplier=np.exp(np.clip(-eta*signed,-700,700)).tolist(),
                  budget_entropy=float(-np.sum(b*np.log(np.maximum(b,1e-300)))),
                  budget_kl_to_ref=kl,normalization_error=float(abs(b.sum()-1)),min_budget=float(b.min()),
                  available_scores=int(np.isfinite(x).sum()),gibbs_objective=obj,gibbs_optimum=opt,
                  gibbs_gap=obj-opt if eta>0 else np.nan)

def budget_for_date(date,metric="cg_kl_quantile",transform="rank",eta=1.,direction="defensive",placebo="none",seed=6024,
                    folder="research_results_stage4",data=None,b_ref=None,mask_q=False,delay_steps=1):
    date=_date(date);metric=_metric(metric);transform=_transform_alias(transform);placebo=_placebo_alias(placebo)
    if metric not in ALL_METRICS or transform not in TRANSFORMS or placebo not in PLACEBOS or int(delay_steps)<1:
        raise ValueError("invalid metric, transform, placebo or lag")
    if data is None:data=_cached_raw(str(Path(folder).resolve()))
    v,d,past=_signal_vector(data,date,metric,transform,mask_q)
    score,pl=_apply_placebo(v,data,date,metric,transform,mask_q,placebo,seed,past,int(delay_steps))
    b,g=gibbs_budget(score,eta,direction,b_ref)
    return b,dict(d,**pl,**g,q_missing=len(v)-d["q_available"],active_after_placebo=g["available_scores"],
                  missing_multiplier_policy="baseline_multiplier_1",prior_min_dates=MIN_PRIOR_DATES,
                  active_mask=np.isfinite(score).tolist(),original_active_mask=np.isfinite(v).tolist())

def verify_gibbs(seed=6000):
    """Independent direct constrained solve and variational identity challenger."""
    rng=np.random.default_rng(seed);rows=[]
    for direction in DIRECTIONS:
        for eta in ETA_GRID:
            I=rng.normal(0,1,6);I[2]=np.nan;ref=rng.uniform(.1,1,6);ref/=ref.sum()
            b,d=gibbs_budget(I,eta,direction,ref)
            if eta==0:
                rows.append(dict(direction=direction,eta=eta,gibbs_gap=0.,direct_l1_error=0.,identity_error=0.,gradient_error=0.,solver_success=True));continue
            s=np.asarray(d["signed_scores"])
            def fun(x):return float(x@s+rel_entr(x,ref).sum()/eta),s+(np.log(x/ref)+1)/eta
            opt=minimize(fun,ref,jac=True,method="SLSQP",bounds=[(1e-12,1.)]*len(ref),
                         constraints={"type":"eq","fun":lambda x:x.sum()-1.,"jac":lambda x:np.ones(len(x))},
                         options={"maxiter":400,"ftol":1e-13})
            challenger=rng.uniform(.1,1,6);challenger/=challenger.sum()
            identity=fun(challenger)[0]-d["gibbs_optimum"]-float(rel_entr(challenger,b).sum()/eta)
            h=1e-7;steps=np.eye(len(ref))*h
            grad=np.array([(fun(ref+a)[0]-fun(ref-a)[0])/(2*h) for a in steps])
            rows.append(dict(direction=direction,eta=eta,gibbs_gap=d["gibbs_gap"],direct_l1_error=float(np.abs(b-opt.x).sum()),
                             identity_error=abs(identity),gradient_error=float(np.max(np.abs(grad-fun(ref)[1]))),solver_success=bool(opt.success)))
    return pd.DataFrame(rows)


def export(output="research_results_stage6",folder="research_results_stage4",full_placebos=False):
    """Budget-only experiment audit/artifacts. Backtests are root evaluator's."""
    output=Path(output);out=output/"Exp60";out.mkdir(parents=True,exist_ok=True)
    data=build_signal_data(folder=folder);dates=sorted(data)
    verify=verify_gibbs()
    verify.to_csv(out/"gibbs_variational_validation.csv",index=False)
    audits=[];budgets=[]
    for date,rows in data.items():
        for metric in ALL_METRICS:
            for mask in ([False,True] if metric in CONTROL_METRICS else [False]):
                for transform in TRANSFORMS:
                    v,d,past=_signal_vector(data,date,metric,transform,mask)
                    for j,r in enumerate(rows):
                        audits.append(dict(date=date,ticker=r["ticker"],metric=metric,transform=transform,mask_q=mask,
                            q_available=r["q_available"],raw_value=r[metric],raw_signal_available=bool(np.isfinite(r[metric])),
                            usable_score=bool(np.isfinite(v[j])),transformed_score=v[j],
                            transformed_unclipped=d["transformed_raw"][j],prior_last_date=d["prior_last_date"],
                            prior_dates=d["prior_dates"],prior_count=d["prior_observations"],prior_mean=d["prior_mean"],
                            prior_std=d["prior_std"],constant_history=d["constant_history"],
                            prior_transformed_rms=d["prior_transformed_rms"],neutral_multiplier=(not np.isfinite(v[j])),
                            calibration_status=r["calibration_status"],horizon=r["horizon"],realized_vol_lookback=r["realized_vol_lookback"]))
                    for eta in ETA_GRID:
                        for direction in DIRECTIONS:
                            b,g=gibbs_budget(v,eta,direction)
                            budgets.append(dict(date=date,metric=metric,transform=transform,mask_q=mask,eta=eta,
                                direction=direction,placebo="none",seed=SEEDS[0],q_available=d["q_available"],
                                active=g["available_scores"],baseline_neutral=6-g["available_scores"],
                                budget_entropy=g["budget_entropy"],budget_kl_to_ref=g["budget_kl_to_ref"],
                                gibbs_gap=g["gibbs_gap"],min_budget=g["min_budget"],
                                **dict(zip(TICKERS,b)),**{f"{t}_multiplier":x for t,x in zip(TICKERS,g["multiplier"])}))
                    if metric not in (METRICS if full_placebos else ("cg_kl_quantile","macro_kernel_down")) or mask:
                        continue
                    for placebo in PLACEBOS[1:]:
                        for seed in SEEDS:
                            scores,pl=_apply_placebo(v,data,date,metric,transform,mask,placebo,seed,past,1)
                            for eta in ETA_GRID:
                                for direction in DIRECTIONS:
                                    b,g=gibbs_budget(scores,eta,direction)
                                    budgets.append(dict(date=date,metric=metric,transform=transform,mask_q=mask,eta=eta,
                                        direction=direction,placebo=placebo,seed=seed,q_available=d["q_available"],
                                        active=g["available_scores"],baseline_neutral=6-g["available_scores"],
                                        budget_entropy=g["budget_entropy"],budget_kl_to_ref=g["budget_kl_to_ref"],
                                        gibbs_gap=g["gibbs_gap"],min_budget=g["min_budget"],delay_source_date=pl["delay_source_date"],
                                        permuted_count=pl["permuted_count"],scale_rms_before=pl["scale_rms_before"],
                                        scale_rms_after=pl["scale_rms_after"],
                                        **dict(zip(TICKERS,b)),**{f"{t}_multiplier":x for t,x in zip(TICKERS,g["multiplier"])}))
    audit=pd.DataFrame(audits);bud=pd.DataFrame(budgets)
    audit.to_csv(out/"signal_audit.csv",index=False)
    bud.to_csv(out/"gibbs_risk_budgets.csv",index=False)
    groupkeys=["metric","transform","mask_q","eta","direction","placebo","seed"]
    changes=[]
    for keys,g in bud.groupby(groupkeys):
        a=g.sort_values("date")[list(TICKERS)].to_numpy()
        changes.append(dict(zip(groupkeys,keys),mean_budget_l1_change=float(np.abs(np.diff(a,axis=0)).sum(1).mean()),
                            max_budget_l1_change=float(np.abs(np.diff(a,axis=0)).sum(1).max()),
                            mean_budget_entropy=float(g.budget_entropy.mean()),avg_active=float(g.active.mean())))
    pd.DataFrame(changes).to_csv(out/"budget_stability_summary.csv",index=False)
    # Pre-trade eta sensitivity illustration, not a policy-return chart.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True)
    for ax,(transform,direction) in zip(axes.flat,[(a,b) for a in TRANSFORMS for b in DIRECTIONS]):
        g=bud[(bud.metric=="cg_kl_quantile")&(bud.date==dates[-1])&(bud.transform==transform)&
              (bud.direction==direction)&(bud.placebo=="none")].sort_values("eta")
        for t in TICKERS:ax.plot(g.eta,g[t],"o-",label=t)
        ax.set(title=f"Quantile CG-KL {transform}, {direction}",ylabel="Target risk budget",xlabel="eta")
    axes[0,0].legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(out/"gibbs_eta_budget.png",dpi=150);plt.close(fig)
    for exp in [61,62,63,74]:(output/f"Exp{exp}").mkdir(parents=True,exist_ok=True)
    placebo_report=bud[bud.placebo!="none"]
    placebo_report.to_csv(output/"Exp74"/"placebo_risk_budget_audit.csv",index=False)
    config={"data":"Stage4 local historical distribution and raw price CSV only","dates":dates,"assets":list(TICKERS),
            "option_metrics":list(METRICS),"controls":list(CONTROL_METRICS),"eta":list(ETA_GRID),"directions":list(DIRECTIONS),
            "transforms":list(TRANSFORMS),"warmup_prior_distinct_dates":MIN_PRIOR_DATES,"z_clip":3.,"realized_vol_window":63,
            "placebo_seeds":list(SEEDS),"placebos":["permute","delay","past_random","noise"],
            "placebo_export_metrics":list(METRICS if full_placebos else ("cg_kl_quantile","macro_kernel_down")),
            "delay_observation_steps":1,"missing_q_policy":"baseline multiplier 1, raw and transformed values missing"}
    import json
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    doc=f"""# Exp60–63/74 — Gibbs risk budgets and strict historical signal controls

**No market/API calls.** Read Stage4 cache and local completed adjusted-close
history only. Eleven actual observed dates; 66 asset/date pairs; 44 hard Q
accepted, remaining 22 remain missing. First three dates warmup; subsequent
prior-only rankings/z (at least 3 earlier distinct dates) on 33 hard-Q rows.
No independent out-of-sample assertion. No outcome or policy return is used
to construct any signal, transform or placebo.

Eight option metrics: raw KL(Q||P), quintile CG-KL (P-quantiles), JS, W1/P-SD,
downside binary KL plus Q-weighted downside micro KL, macro kernel
exp(-rT)Q(R<-5%)/P(R<-5%), Q_down-P_down and saved Geometric20 ES95-loss change
relative to P. All derived from the same terminal price-relative state grid.
Controls: cached Student-t GARCH terminal total-return proxy annualized
vol (sqrt(252/D)), same-distribution worst-5%-mass terminal loss with
fractional boundary mass, trailing 63 completed adjusted-close daily log-return
annualized realized vol. Controls use no-Q data and may be run either full
coverage or matched current+historical hard-Q masks. All as-of current close,
with next-close trading only in separate backtest.

Pooled prior observations across assets strictly earlier than each date
provide z=(value-prior mean)/prior sample SD, fixed clip ±3 (raw z audited),
or empirical midrank minus .5. Different transformed scales are explicit;
identical eta values do not imply identical risk budget distances. A constant
historical distribution gives a neutral z; insufficient earlier dates or
missing signal is NaN, never declared a measured information score of zero.
Gibbs budget b ∝ b_ref exp(sign*eta*I), sign - defensive / + reward.
Reference is positive uniform by default. Missing I has unchanged multiplier 1;
normalization can still change its allocation share. Eta zero returns normalized
reference exactly by separate branch. Variational objective E_b[signed I] +
KL(b||b_ref)/eta; optimum -logZ/eta, challenger objective gap equals
KL(challenger||b*)/eta. Independent SLSQP direct solution max L1 difference
{verify.direct_l1_error.max():.3g}, max variational identity error
{verify.identity_error.max():.3g}, max objective gradient difference
{verify.gradient_error.max():.3g}. These are numerical checks, not returns.

Placebo permutes current transformed values only on currently active Q slots;
delay uses one strictly earlier observation for same asset, AND current active
mask (missing lag stays neutral); past_random samples strictly prior raw
observations transformed with current past-only parameters; noise is symmetric
Rademacher ± prior-transformed RMS (zero mean in distribution, exact RMS
scale; no current/future outcome matching). Seeds {SEEDS}, fixed per
date+metric+placebo, independent of eta/direction/transform for paired sweeps.
Missing original slots remain missing in every placebo. Original Q availability
and post-placebo active count both recorded. The first valid rank date has
past_random/noise supported by its prior raw distribution, while delay may
remain warmup neutral. All output rows saved (no ex-post winner selection).

Budget audit {len(bud)} rows; signal audit {len(audit)} rows. Full option metric
and eta/transform/direction grid plus all non-option controls, matched missing
controls, and representative placebo grids. Optional --full-placebos exports
all eight option metrics under all four placebo types. The root evaluator
applies identical vectors to ERB and convex risk-budgeting solvers.
"""
    for exp in [60,61,62,63,74]:
        (output/f"Exp{exp}"/"gibbs_signal_methodology.md").write_text(doc,encoding="utf-8")
    print(f"Budget audit {len(bud)} rows; signal audit {len(audit)} rows; variational checks {len(verify)}")

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="research_results_stage6")
    ap.add_argument("--folder",default="research_results_stage4")
    ap.add_argument("--full-placebos",action="store_true")
    a=ap.parse_args();export(a.output,a.folder,a.full_placebos)

