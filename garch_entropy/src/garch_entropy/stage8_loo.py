"""Stage8 Exp106 LOO dependence diagnostic, frozen Stage6/7 model definitions.
No new data, API, broker or parameter search. Strict LOO excludes the held-out
asset from both maturity-strict risk calibration/scaler and strictly-prior
pooled CG-KL ranks. Retained training uses original six-asset fit outputs.
Original joint scenario rows are restricted, never resampled or re-coupled.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from .stage6_common import load_contexts,ASSETS,SYMS
from .stage6_signals import build_signal_data,budget_for_date
from .stage7_calibration import build_predictions,model_specs
from .stage7_allocate import allocate as risk_allocate
from .stage6_erb import allocate as erb
from .stage3_portfolio import trade
from .stage5_risk import covariance

OUT=Path("research_results_stage8")
FEES=(0.,.0005,.001,.003)
MODES=("strict_refit","retained_full_fit")
IDS=("B0","B1","B2","B3","M1","M1_fixed67","M2","M3","M4","C2")
DATEFMT="%Y-%m-%d"

def _iso(x):return pd.Timestamp(x).strftime(DATEFMT)

def restrict_inputs(panel,signal_data,excluded):
    """Exclude raw information before fit/scaler/rank. Original objects immutable."""
    if excluded not in SYMS:raise ValueError("excluded asset not in frozen universe")
    p=panel[panel.ticker!=excluded].copy()
    data={date:[dict(r) for r in rows if r["ticker"]!=excluded] for date,rows in signal_data.items()}
    assert excluded not in p.ticker.values
    assert all(excluded not in [r["ticker"] for r in rows] for rows in data.values())
    return p,data

def frozen_predictions(panel):
    """Exact Stage7 fitting and fallback implementation; model IDs immutable."""
    pred,coef=build_predictions(panel,include_variants=False,return_coefficients=True,
                              model_ids=["R3_down_qlike"])
    return pred,coef

def asof_inputs(excluded,panel,signal_data,retain_pred,retain_budgets,ctx):
    p,d=restrict_inputs(panel,signal_data,excluded)
    strict_pred,coefs=frozen_predictions(p)
    # No observations of held-out ticker can appear in predictor or training.
    assert excluded not in strict_pred.ticker.values
    keep=[t for t in SYMS if t!=excluded]
    factors={mode:{} for mode in MODES};budgets={mode:{} for mode in MODES}
    predrows=[];coefrows=[];budgetrows=[]
    for mode,source in ((MODES[0],strict_pred),(MODES[1],retain_pred)):
        source=source[source.model=="R3_down_qlike"].copy()
        source["date"]=pd.to_datetime(source.date).dt.strftime(DATEFMT)
        for c in ctx:
            date=_iso(c["date"])
            x=source[source.date==date].set_index("ticker").loc[keep]
            m=x.multiplier.to_numpy(float)
            assert m.shape==(5,) and np.isfinite(m).all() and (m>0).all()
            assert (pd.to_datetime(x.max_train_expiry).fillna(pd.Timestamp("1900-01-01"))<pd.Timestamp(date)).all()
            factors[mode][date]=m
            if mode==MODES[0]:
                b,z=budget_for_date(date,metric="cg_kl_quantile",transform="rank",eta=1.,direction="defensive",data=d)
                # Strict previous rank universe contains only retained raw assets.
                rank_pool=d
            else:
                full,z=retain_budgets[date]
                b=np.asarray(full,float)[[SYMS.index(k) for k in keep]]
                b=b/b.sum();rank_pool=signal_data
            b=np.asarray(b,float);assert b.shape==(5,) and np.all(b>0) and abs(b.sum()-1)<1e-10
            budgets[mode][date]=b
            past=[r for dd,rs in rank_pool.items() if dd<date for r in rs if r["q_available"] and np.isfinite(r.get("cg_kl_quantile",np.nan))]
            past_tickers=sorted({r["ticker"] for r in past})
            assert len(past)==z["prior_observations"]
            if mode==MODES[0]:assert excluded not in past_tickers
            budgetrows.append(dict(excluded_asset=excluded,training_mode=mode,date=date,
                rank_prior_observations=z["prior_observations"],rank_prior_dates=z["prior_dates"],
                rank_prior_last_date=z["prior_last_date"],rank_training_tickers=json.dumps(past_tickers),
                rank_training_contains_excluded=bool(excluded in past_tickers),
                q_available=int(sum(bool(r["q_available"]) for r in rank_pool[date] if r["ticker"] in keep)),
                rank_ready=z["rank_or_z_ready"],rank_warmup_count=z["warmup_count"],
                budget=json.dumps(dict(zip(keep,b.tolist()))),budget_sum=float(b.sum())))
            train_panel=p if mode==MODES[0] else panel
            mask=(pd.to_datetime(train_panel.expiry)<pd.Timestamp(date))&(pd.to_datetime(train_panel.date)<pd.Timestamp(date))
            maturity=train_panel[mask];qmask=maturity.q_available.astype(str).str.lower().isin(["true","1"])
            eligible=maturity[qmask & maturity.down_prob_diff.notna()]
            train_tickers=sorted(eligible.ticker.unique().tolist())
            if mode==MODES[0]:assert excluded not in train_tickers
            assert len(eligible)==int(x.n_train.iloc[0])
            for ticker,row in x.iterrows():
                predrows.append(dict(excluded_asset=excluded,training_mode=mode,date=date,ticker=ticker,
                    multiplier=float(row.multiplier),fallback=bool(row.fallback),fallback_reason=row.fallback_reason,
                    q_available=bool(row.q_available),model_ready=bool(row.model_ready),
                    n_train=int(row.n_train),n_train_dates=int(row.n_train_dates),max_train_expiry=row.max_train_expiry,
                    train_tickers=json.dumps(train_tickers),train_contains_excluded=bool(excluded in train_tickers),
                    baseline_log=float(row.baseline_log),option_increment=float(row.option_increment)))
    for row in coefs.to_dict("records"):
        coefrows.append(dict(excluded_asset=excluded,training_mode=MODES[0],**row))
    return factors,budgets,predrows,coefrows,budgetrows

def restrict_context(c,close,excluded):
    names=[t for t in ASSETS if t!=excluded]
    idx=[ASSETS.index(t) for t in names]
    R=np.asarray(c["R"])[:,idx];p=np.asarray(c["p"])
    # Same existing common random paths and probabilities, restricted exactly.
    return dict(c,R=R,p=p,Sigma=np.asarray(c["Sigma"])[np.ix_(idx[:-1],idx[:-1])],
                close=close[names],asset_names=names)

def _target(c,model,meta,m,b):
    n=len(b);kind=meta["kind"];outer=meta["outer"]
    if model=="M1_fixed67":outer="fixed67"
    if kind=="ERB":
        return erb(c["Sigma"],b,exposure=6/7,alpha=0.,beta=0.,gamma=0.,fee=.001,cap=.30,starts=3)
    return risk_allocate(c["R"],c["p"],m,kind,exposure=6/7,outer=outer,
                         outer_risk="original",horizon=c["D"],budget=b if kind in ("A7","A8") else None,
                         cap=.30,scenario_transform="linear")

def _rc(S,w):
    a=float(w[:-1].sum())
    if a<=1e-12:return np.full(len(w)-1,np.nan)
    v=w[:-1]/a;var=float(v@S@v)
    return v*(S@v)/var if var>1e-16 else np.full(len(v),np.nan)

def make_targets(ctx,close,excluded,mode,metadata,factors,budgets,reusable=None):
    rows=[];diags=[];reusable={} if reusable is None else reusable
    names=[t for t in ASSETS if t!=excluded];n=len(names)-1
    for i,c0 in enumerate(ctx):
        c=restrict_context(c0,close,excluded);date=_iso(c["date"])
        for model in IDS:
            meta=metadata["M1" if model=="M1_fixed67" else model]
            m=factors[mode][date] if meta["risk_model"]=="R3_down_qlike" else np.ones(n)
            b=budgets[mode][date] if meta["budget"]=="cg_kl_quantile" else np.full(n,1/n)
            independent=meta["risk_model"]=="R0" and meta["budget"]=="uniform"
            cachekey=(date,model)
            success=True;error="";fallback=""
            if independent and cachekey in reusable:
                w,z,success,error,fallback=reusable[cachekey]
            else:
                try:
                    w,z=_target(c,model,meta,m,b)
                    if not z.get("success",True):raise RuntimeError("solver unsuccessful")
                except Exception as exc:
                    # Same predeclared Stage6/7 fallback: uniform RP same external
                    # exposure, or equal risky sleeve if even fallback fails.
                    success=False;error=type(exc).__name__+": "+str(exc)
                    original_outer="fixed67" if model=="M1_fixed67" else meta["outer"]
                    try:
                        w,base=risk_allocate(c["R"],c["p"],np.ones(n),"A3",outer=original_outer,
                                             horizon=c["D"],cap=.30)
                        fallback="uniform_RP_same_outer";z=dict(base)
                    except Exception:
                        fallback="equal_weight_fixed67";a=6/7
                        w=np.r_[np.full(n,a/n),1-a];z=dict(success=False,outer_status="fallback_equal")
                    z.update(solver_fallback=fallback,original_error=error)
                if independent:reusable[cachekey]=(w,z,success,error,fallback)
            w=np.asarray(w,float)
            if not (np.isfinite(w).all() and w.shape==(n+1,) and w.min()>=-1e-8 and
                        w[:-1].max()<=.3+1e-8 and abs(w.sum()-1)<=1e-8):raise RuntimeError("LOO target constraint failure")
            # Remove roundoff, same Stage6 matrix convention.
            w=np.maximum(w,0.);w/=w.sum()
            S=c["Sigma"];St=np.sqrt(m)[:,None]*S*np.sqrt(m)[None,:]
            rc=_rc(S,w);rct=_rc(St,w)
            weights=dict(zip(names,w));weights[excluded]=0.
            row=dict(excluded_asset=excluded,training_mode=mode,model=model,policy=model,label=meta["label"],
                     date=date,execution=_iso(c["execution"]),end=_iso(c["end"]),
                     native_outer=meta["outer"],applied_outer="fixed67" if model=="M1_fixed67" else meta["outer"],
                     D=int(c["D"]),risk_model=meta["risk_model"],budget_model=meta["budget"],
                     success=success,error=error,fallback=fallback,risky_exposure=float(w[:-1].sum()),
                     concentration=float(w@w),cap_active=int((w[:-1]>=.3-1e-7).sum()),
                     max_target_risky_weight=float(w[:-1].max()),
                     risk_budget_l1_orig=float(abs(rc-b).sum()),risk_budget_l1_calib=float(abs(rct-b).sum()),
                     risk_concentration=float(rc@rc),negative_rc_count=int((rc<0).sum()),
                     outer_status=z.get("outer_status","fixed"),outer_matched=z.get("outer_matched",True),
                     outer_error=z.get("outer_error",0.),**weights)
            for ticker,value,mul,r0,r1 in zip(names[:-1],b,m,rc,rct):
                row["budget_"+ticker]=float(value);row["mult_"+ticker]=float(mul)
                row["RC_orig_"+ticker]=float(r0);row["RC_calib_"+ticker]=float(r1)
            row.update({"budget_"+excluded:np.nan,"mult_"+excluded:np.nan,
                        "RC_orig_"+excluded:np.nan,"RC_calib_"+excluded:np.nan})
            rows.append(row)
            diags.append(dict(excluded_asset=excluded,training_mode=mode,date=date,model=model,
                              success=success,error=error,fallback=fallback,
                              solver=z.get("solver"),kkt_residual=z.get("kkt_residual",np.nan),
                              outer_status=z.get("outer_status","fixed"),
                              diagnostics=json.dumps(z,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))))
    return pd.DataFrame(rows),pd.DataFrame(diags),reusable

def evaluate(rows,close,excluded,fee):
    """Exactly Stage7 close-to-close NAV/trade accounting on restricted universe."""
    names=[t for t in ASSETS if t!=excluded];n=len(names)-1
    close=close[names]
    sgov=close.SGOV.pct_change();daily=[];execute=[];nav=1.;wprev=np.r_[np.zeros(n),1.];max_drift=0.
    rows=rows.sort_values("date").reset_index(drop=True)
    for r in rows.to_dict("records"):
        w=np.array([r[a] for a in names],float)
        scale,turn=trade(wprev,w,fee)
        sf=float(abs(scale+fee*turn-1.))
        if sf>1e-8:raise RuntimeError("self-financing violation")
        cost=nav*(1-scale);holding=nav*scale*w
        ex=pd.Timestamp(r["execution"]);end=pd.Timestamp(r["end"])
        path=close.loc[ex:end]
        x=path.div(close.loc[ex]).to_numpy(float);vals=x@holding;prev=nav
        execute.append(dict(excluded_asset=excluded,training_mode=r["training_mode"],model=r["model"],fee=fee,date=r["date"],
                       execution=r["execution"],end=r["end"],turnover=turn,execution_cost_fraction=1-scale,cost=cost,
                       self_financing_error=sf,target_l1=float(abs(w-wprev).sum()),
                       **{"current_"+t:float(v) for t,v in zip(names,wprev)},**{"target_"+t:float(v) for t,v in zip(names,w)}))
        for k,(dt,xv) in enumerate(zip(path.index[1:],vals[1:])):
            dw=holding*x[k+1]/xv
            max_drift=max(max_drift,float(dw[:-1].max()))
            daily.append(dict(excluded_asset=excluded,training_mode=r["training_mode"],model=r["model"],policy=r["model"],
                              fee=fee,date=_iso(dt),cohort=r["date"],nav=float(xv),daily_return=float(xv/prev-1.),
                              daily_sgov=float(sgov.loc[dt]),turnover=turn if k==0 else 0.,cost=cost if k==0 else 0.,
                              risky_weight=float(dw[:-1].sum()),max_risky_weight=float(dw[:-1].max())))
            prev=float(xv)
        nav=float(vals[-1]);wprev=holding*x[-1]/nav
    d=pd.DataFrame(daily);e=pd.DataFrame(execute)
    if len(d)!=231 or d.date.nunique()!=231:raise RuntimeError(f"evaluation date mismatch {excluded}: {len(d)}")
    ret=d.daily_return.to_numpy();excess=ret-d.daily_sgov.to_numpy();nobs=len(ret)
    vals=np.r_[1.,d.nav.to_numpy()];nav=float(vals[-1]);mdd=float((vals/np.maximum.accumulate(vals)-1).min())
    down=float(np.mean(np.minimum(excess,0.)**2));vol=float(ret.std(ddof=1)*np.sqrt(252.))
    cagr=float(nav**(252./nobs)-1.)
    r=rows.iloc[0]
    result=dict(excluded_asset=excluded,training_mode=r.training_mode,model=r.model,policy=r.model,label=r.label,
                fee=fee,days=nobs,period_return=nav-1.,CAGR_extrapolated=cagr,CAGR=cagr,
                sharpe=float(excess.mean()/excess.std(ddof=1)*np.sqrt(252.)) if excess.std(ddof=1)>1e-12 else np.nan,
                sortino=float(excess.mean()/np.sqrt(down)*np.sqrt(252.)) if down>1e-20 else np.nan,
                mdd=mdd,annual_vol=vol,calmar=cagr/-mdd if mdd<0 else np.nan,
                daily_cvar=float(ret[ret<=np.quantile(ret,.05)].mean()),turnover=float(e.turnover.sum()),
                annualized_turnover=float(e.turnover.sum()*252/nobs),
                cumulative_cost_relative_initial=float(e.cost.sum()),mean_risky_exposure=float(rows.risky_exposure.mean()),
                mean_realized_risky_exposure=float(d.risky_weight.mean()),max_target_risky_weight=float(rows.max_target_risky_weight.max()),
                max_drift_risky_weight=max_drift,mean_concentration=float(rows.concentration.mean()),
                mean_risk_concentration=float(rows.risk_concentration.mean()),
                mean_risk_budget_l1_orig=float(rows.risk_budget_l1_orig.mean()),
                mean_risk_budget_l1_calib=float(rows.risk_budget_l1_calib.mean()),
                mean_target_l1=float(e.target_l1.mean()),fallback_count=int((~rows.success).sum()),
                target_success_rate=float(rows.success.mean()),max_self_financing_error=float(e.self_financing_error.max()),
                independent_holdout=False)
    return result,d,e

def run(out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest_path=OUT/"frozen_model_manifest.json"
    frozen_bytes=manifest_path.read_bytes();manifest=json.loads(frozen_bytes);sha=hashlib.sha256(frozen_bytes).hexdigest()
    models=manifest["models"]
    assert set(IDS)-{"M1_fixed67"}==set(models)
    assert manifest["cap"]==.30 and manifest["days"]==231 and manifest["observations"]==11
    # This config is explicitly stored before any LOO targets/realized outcomes.
    config=dict(frozen_manifest_sha256=sha,excluded=SYMS,training_modes=list(MODES),models=list(IDS),fees=list(FEES),
                risk_model_id="R3_down_qlike",strict_rank="stage6 prior pooled CG-KL excluding held-out ticker",
                retained_rank="six-asset original budget subset then normalized",common_scenarios="same 4096 path rows, retained columns",
                original_m1="vol8",m1_common="fixed67",dates=11,days=231,cap=.30,independent_holdout=False)
    (out/"loo_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    panel=pd.read_csv("research_results_stage7/garch_risk_forecast_errors.csv")
    # Check exact frozen calibration spec, not just label.
    specs={x["model"]:x for x in model_specs(panel,include_intercept_matched=True)}
    for s in manifest["calibration_specs"]:
        assert json.dumps(s,sort_keys=True)==json.dumps(specs[s["model"]],sort_keys=True)
    close,ctx=load_contexts();data=build_signal_data()
    assert sum(len(close.loc[c["execution"]:c["end"]])-1 for c in ctx)==231
    retain=pd.read_csv("research_results_stage7/variance_calibration_history.csv",low_memory=False)
    retain=retain[retain.model=="R3_down_qlike"].copy()
    actual,coef=frozen_predictions(panel);actual=actual[actual.model=="R3_down_qlike"]
    old=retain.copy();old["date"]=pd.to_datetime(old.date).dt.strftime(DATEFMT)
    actual=actual.copy();actual["date"]=pd.to_datetime(actual.date).dt.strftime(DATEFMT)
    paired=actual.merge(old,on=["date","ticker"],suffixes=("_refit","_cached"),validate="one_to_one")
    assert len(paired)==66
    ferror=float(abs(paired.multiplier_refit-paired.multiplier_cached).max())
    assert ferror<1e-10
    retain_budgets={};older=pd.read_csv("research_results_stage6/target_weights.csv",low_memory=False)
    berrors=[]
    for c in ctx:
        date=_iso(c["date"])
        b,z=budget_for_date(date,metric="cg_kl_quantile",transform="rank",eta=1.,direction="defensive",data=data)
        retain_budgets[date]=(b,z)
        row=older[(older.policy==models["M2"]["policy"])&(older.date==date)]
        assert len(row)==1
        old_b=row.iloc[0][["budget_"+t for t in SYMS]].to_numpy(float)
        berrors.append(float(abs(b-old_b).max()))
    assert max(berrors)<1e-10
    pd.DataFrame([dict(check="full_R3_down_qlike_multiplier",rows=66,max_abs_error=ferror),
                  dict(check="full_stage6_CGKL_rank_budget",rows=66,max_abs_error=max(berrors))]).to_csv(out/"loo_full_model_reproduction.csv",index=False)
    summary=[];daily=[];executions=[];weights=[];diag=[];predrows=[];coefrows=[];budgetrows=[]
    for excl in SYMS:
        factors,budgets,pr,cf,br=asof_inputs(excl,panel,data,retain,retain_budgets,ctx)
        predrows+=pr;coefrows+=cf;budgetrows+=br;cache={}
        for mode in MODES:
            t,z,cache=make_targets(ctx,close,excl,mode,models,factors,budgets,cache)
            weights.append(t);diag.append(z)
            for model,g in t.groupby("model",sort=False):
                assert len(g)==11
                for fee in FEES:
                    s,d,e=evaluate(g,close,excl,fee);summary.append(s);daily.append(d);executions.append(e)
        print("LOO complete",excl,flush=True)
    s=pd.DataFrame(summary);t=pd.concat(weights,ignore_index=True);d=pd.concat(daily,ignore_index=True)
    assert len(s)==6*2*len(IDS)*4 and len(t)==6*2*len(IDS)*11 and len(d)==len(s)*231
    assert t.apply(lambda row:row[row.excluded_asset]==0.,axis=1).all()
    for f,name in ((s,"leave_one_asset_out.csv"),(t,"loo_target_weights.csv"),(d,"loo_daily_returns.csv"),
                   (pd.concat(diag,ignore_index=True),"loo_optimization_diagnostics.csv"),
                   (pd.concat(executions,ignore_index=True),"loo_execution_diagnostics.csv"),
                   (pd.DataFrame(predrows),"loo_risk_calibration_history.csv"),(pd.DataFrame(coefrows),"loo_calibration_coefficients.csv"),
                   (pd.DataFrame(budgetrows),"loo_rank_budget_history.csv")):
        f.to_csv(out/name,index=False)
    contrasts=[]
    for (excl,mode,fee),g in s.groupby(["excluded_asset","training_mode","fee"]):
        indexed=g.set_index("model")
        for a,b in (("M1","B1"),("M1_fixed67","B1"),("M2","B2"),("M2","C2"),("M3","B1"),("M4","B2")):
            aa=indexed.loc[a];bb=indexed.loc[b]
            contrasts.append(dict(excluded_asset=excl,training_mode=mode,fee=fee,model=a,benchmark=b,
                delta_period_return=aa.period_return-bb.period_return,delta_sharpe=aa.sharpe-bb.sharpe,
                delta_mdd=aa.mdd-bb.mdd,delta_turnover=aa.turnover-bb.turnover))
    ctr=pd.DataFrame(contrasts);ctr.to_csv(out/"loo_paired_contrasts.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref=s[(s.fee==.001)]
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,metric,title in zip(axes,("period_return","sharpe"),("Cumulative return","SGOV excess Sharpe")):
        for j,mode in enumerate(MODES):
            data_=[ref[(ref.training_mode==mode)&(ref.model==m)][metric].to_numpy(float) for m in IDS]
            bp=ax.boxplot(data_,positions=np.arange(len(IDS))+(-.17 if j==0 else .17),widths=.27,patch_artist=True)
            for box in bp["boxes"]:box.set_facecolor("#597a9a" if j==0 else "#e2a55c")
        ax.set_xticks(np.arange(len(IDS)),IDS,rotation=45);ax.set_title(title)
        ax.grid(alpha=.2)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor="#597a9a",label="strict refit"),Patch(facecolor="#e2a55c",label="retained full fit")])
    fig.suptitle("Exp106 leave-one-asset-out (six overlapping subsets; fee 10 bp)")
    fig.tight_layout();fig.savefig(out/"loo_performance_distribution.png",dpi=160);plt.close(fig)
    # Separate observed subset pairs, not six independent samples or tests.
    ref2=ctr[(ctr.fee==.001)]
    print(ref2.groupby(["training_mode","model","benchmark"]).agg(
        mean_delta_sharpe=("delta_sharpe","mean"),min_delta_sharpe=("delta_sharpe","min"),
        positive_sharpe=("delta_sharpe",lambda x:int((x>0).sum()))).to_string(),flush=True)
    (out/"loo_report.md").write_text(
        "# Exp106 — leave-one-asset-out (dependence, not independent holdout)\n\n"
        f"Frozen manifest SHA256 {sha}. Reproduced all 66 original factors/budgets before LOO, errors {ferror:.3g}/{max(berrors):.3g}.\n"
        "Strict refit filters excluded ticker before mature R3_down_qlike fit and its fallback intercept, before standardization and Stage6 pooled rank. "
        "Retained training reuses full-universe frozen multipliers, and subsets+renormalizes frozen rank budgets. "
        "Every universe retains exact 4096 P scenario rows, only removes one risky column, and includes SGOV. "
        "Native M1 vol8 retained; also compare M1_fixed67 identical to B1. B0–B3, M2–M4, C2 fixed 6/7. "
        "30% final cap; next close to next close, 231 realized intervals, 0/5/10/30bps with actual self-financing costs. "
        "CAGR extrapolates 231 days and is not a realized one-year return. Each of the six subsets overlaps heavily; "
        "paired contrasts are descriptive, not independent p-values. No tuning or replacement after outcomes.\n\n"
        f"Targets {len(t)}, metrics {len(s)}, daily {len(d)}, fallback targets {int((~t.success).sum())}.\n",
        encoding="utf-8")
    assert manifest_path.read_bytes()==frozen_bytes
    return s

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=OUT)
    run(ap.parse_args().output)

