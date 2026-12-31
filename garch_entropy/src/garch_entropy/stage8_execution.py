"""Exp109 frozen-target transaction-cost and execution-delay stress.

Actual cached adjusted closing prices only; no execution fills are asserted.
Delay is counted in additional observed trading closes after the original
next-close target date. Start/end are fixed across all delays; pre-first-trade
holdings are SGOV and no observations are dropped or added.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .stage3_portfolio import trade

ASSETS=["MSFT","JPM","XOM","KO","JNJ","CAT","SGOV"]
FEES=(0.,.0005,.001,.003,.005)
DELAYS=(0,1,2)
NATIVE_IDS=("B0","B1","B2","B3","M1","M2","M3","M4","C2")

def _read_selected(path,ids,columns,fee=None,chunksize=100000):
    pieces=[]
    for c in pd.read_csv(path,usecols=columns,chunksize=chunksize,low_memory=False):
        keep=c.policy.isin(ids)
        if fee is not None:keep &= np.isclose(c.fee,fee,rtol=0,atol=1e-12)
        if keep.any():pieces.append(c[keep].copy())
    if not pieces:raise RuntimeError(f"No selected rows: {path}")
    return pd.concat(pieces,ignore_index=True)

def load_frozen_inputs(output="research_results_stage8"):
    """Only cached local prices and manifest-selected existing target rows."""
    from .stage4_historical import load_prices
    root=Path(output)
    manifest=json.loads((root/"frozen_model_manifest.json").read_text(encoding="utf-8-sig"))
    specs=manifest["models"]
    if set(NATIVE_IDS)-set(specs):raise ValueError("Frozen manifest missing native ID")
    prices=load_prices()
    close=pd.concat({t:prices[t].adj_close for t in ASSETS},axis=1).dropna()[ASSETS]
    close=close.sort_index()
    if close.index.has_duplicates or np.any(close.to_numpy()<=0) or not np.isfinite(close.to_numpy()).all():
        raise ValueError("Invalid cached price panel")
    records=[]
    for stage in (6,7):
        chosen={v["policy"]:k for k,v in specs.items() if k in NATIVE_IDS and int(v["stage"])==stage}
        path=Path(f"research_results_stage{stage}")/"target_weights.csv"
        available=pd.read_csv(path,nrows=0).columns
        risk_cols=["risk_concentration"] if stage==6 else [f"RC_orig_{t}" for t in ASSETS[:-1]]
        columns=["policy","date","execution","end","success","Q_coverage","risky_exposure",*ASSETS,*risk_cols]
        if not set(columns)<=set(available):raise ValueError("Missing target fields: "+str(set(columns)-set(available)))
        d=_read_selected(path,set(chosen),columns)
        d["frozen_model"]=d.policy.map(chosen)
        d["label"]=d.frozen_model.map(lambda k:specs[k]["label"])
        d["stage"]=stage
        if stage==7:d["risk_concentration"]=(d[risk_cols]**2).sum(axis=1)
        records.append(d)
    targets=pd.concat(records,ignore_index=True)
    if targets.duplicated(["frozen_model","date"]).any():
        raise RuntimeError("Duplicate frozen cohort row")
    reference=None
    for key in NATIVE_IDS:
        g=targets[targets.frozen_model==key].sort_values("execution")
        schedule=g[["date","execution","end"]].to_numpy().tolist()
        if not len(g):raise RuntimeError("Missing policy "+key)
        if reference is None:reference=schedule
        elif schedule!=reference:raise RuntimeError("Frozen models have distinct calendars")
    return close,targets,manifest

def _weights(row,assets,cap):
    w=np.array([row[t] for t in assets],float)
    err=max(abs(w.sum()-1),max(0.,-w.min()),max(0.,w[:-1].max()-cap))
    if err>1e-8 or not np.isfinite(w).all():raise ValueError(f"Target constraint invalid: {err}")
    if np.any(w<0):
        # Old stage3 trade validates then removes tiny numerical negatives.
        # Keep reported target exactly; accounting uses same tiny tolerance.
        w=np.maximum(w,0);w/=w.sum()
    return w,float(err)

def simulate(close,targets,fee=.001,delay=0,start=None,end=None,cap=.30):
    """Frozen one-policy replay. Returns daily, execution_event, summary.

    Initial NAV=1 and 100% final column SGOV at common original execution
    start close. Transactions are recorded at a close; their fee is reflected
    in the next close-to-close daily return, matching Stage6/7 convention.
    """
    if not 0<=fee<.1 or int(delay)!=delay or delay<0:raise ValueError("Invalid fee or delay")
    delay=int(delay)
    if close.index.has_duplicates or not close.index.is_monotonic_increasing:raise ValueError("Unique sorted actual close dates required")
    if close.shape[1]<2 or close.columns[-1]!="SGOV":raise ValueError("Final asset must be SGOV")
    if isinstance(targets,list):targets=pd.DataFrame(targets)
    t=targets.copy().sort_values("execution").reset_index(drop=True)
    for c in ["date","execution","end"]:t[c]=pd.to_datetime(t[c])
    if not len(t) or t.execution.duplicated().any():raise ValueError("Missing or duplicate target schedule")
    if not (t.execution<t.end).all():raise ValueError("Every original cohort needs positive holding time")
    if len(t)>1 and not np.array_equal(t.end.iloc[:-1].to_numpy(),t.execution.iloc[1:].to_numpy()):
        raise ValueError("Original target execution/end schedule must be continuous")
    original_start=t.execution.iloc[0];original_end=t.end.iloc[-1]
    start=original_start if start is None else pd.Timestamp(start)
    end=original_end if end is None else pd.Timestamp(end)
    if start!=original_start or end!=original_end:
        raise ValueError("Stress must retain original common endpoints")
    path=close.loc[start:end].copy()
    if len(path)<2 or path.index[0]!=start or path.index[-1]!=end:
        raise RuntimeError("Requested endpoints missing from actual close panel")
    if np.any(path.to_numpy()<=0) or not np.isfinite(path.to_numpy()).all():
        raise ValueError("Nonpositive/nonfinite actual close")
    assets=list(close.columns)
    model=str(t.iloc[0].get("frozen_model",t.iloc[0].get("policy","model")))
    source_policy=str(t.iloc[0].get("policy",model))
    if "frozen_model" in t and t.frozen_model.nunique()!=1:raise ValueError("One frozen model per simulation")
    events={};skipped=[]
    max_target_err=0.
    max_target_weight=0.
    for r in t.to_dict("records"):
        orig=pd.Timestamp(r["execution"])
        if orig not in path.index:raise RuntimeError("Frozen scheduled execution not an actual close")
        pos=int(path.index.get_loc(orig));j=pos+delay
        w,err=_weights(r,assets,cap)
        max_target_err=max(max_target_err,err);max_target_weight=max(max_target_weight,float(w[:-1].max()))
        # Event at terminal close has no post-execution holding interval in
        # evaluation. Record excluded instead of paying a horizon-only fee.
        if j>=len(path)-1:
            skipped.append(dict(frozen_model=model,source_policy=source_policy,fee=fee,delay=delay,
                  cohort=str(pd.Timestamp(r["date"]).date()),original_execution=str(orig.date()),
                  actual_execution="" if j>=len(path) else str(path.index[j].date()),
                  executed=False,skip_reason="delayed close at or beyond common evaluation end"))
            continue
        real=path.index[j]
        if real in events:raise ValueError("Shifted execution dates overlap")
        events[real]=(r,w,err)
    dollars=np.r_[np.zeros(len(assets)-1),1.]
    active="initial_SGOV"
    active_execution=None
    daily=[];audit=[];total_cost=total_turn=0.
    max_account=0.;max_self=0.
    max_realized_weight=0.
    for j,(prevdt,dt) in enumerate(zip(path.index[:-1],path.index[1:])):
        pre_nav=float(dollars.sum());cost=turn=0.;executed=False
        if prevdt in events:
            r,w,target_err=events[prevdt]
            before=dollars/pre_nav
            scale,turn=trade(before,w,fee)
            post_nav=pre_nav*scale
            cost=pre_nav*(1-scale)
            # Exact trade accounting including SGOV. Cost charged once.
            selferr=float(abs(scale+fee*turn-1.))
            account_err=float(abs(pre_nav-post_nav-cost))
            max_self=max(max_self,selferr);max_account=max(max_account,account_err)
            if max(selferr,account_err)>1e-8:raise RuntimeError("Self-financing failed")
            dollars=post_nav*w
            active=str(pd.Timestamp(r["date"]).date())
            active_execution=prevdt
            executed=True
            total_cost+=cost;total_turn+=turn
            event=dict(frozen_model=model,source_policy=source_policy,fee=fee,fee_bps=fee*10000,delay=delay,
                       cohort=active,original_execution=str(pd.Timestamp(r["execution"]).date()),
                       actual_execution=str(prevdt.date()),first_return_date=str(dt.date()),executed=True,
                       skipped=False,target_success=str(r.get("success",True)).lower()=="true",Q_coverage=r.get("Q_coverage",np.nan),
                       pre_nav=pre_nav,post_nav=post_nav,cost=cost,turnover=turn,scale=scale,
                       self_financing_error=selferr,dollar_accounting_error=account_err,
                       target_l1=float(abs(w-before).sum()),target_cap_residual=target_err,
                       pretrade_risky_exposure=float(before[:-1].sum()),target_risky_exposure=float(w[:-1].sum()))
            event.update({f"target_{t}":float(x) for t,x in zip(assets,w)})
            event.update({f"pretrade_{t}":float(x) for t,x in zip(assets,before)})
            audit.append(event)
        relatives=path.iloc[j+1].to_numpy()/path.iloc[j].to_numpy()
        dollars*=relatives
        nav=float(dollars.sum());w_end=dollars/nav
        if nav<=0 or not np.isfinite(nav):raise RuntimeError("Invalid positive NAV path")
        max_realized_weight=max(max_realized_weight,float(w_end[:-1].max()))
        row=dict(frozen_model=model,source_policy=source_policy,fee=fee,fee_bps=fee*10000,delay=delay,
                 date=str(dt.date()),cohort=active,active_execution="" if active_execution is None else str(active_execution.date()),
                 nav=nav,daily_return=nav/pre_nav-1.,daily_sgov=float(relatives[-1]-1.),
                 turnover=turn,cost=cost,executed=executed,
                 pre_first_trade=bool(active_execution is None),
                 realized_risky_exposure=float(w_end[:-1].sum()),realized_cash_weight=float(w_end[-1]),
                 realized_max_risky_weight=float(w_end[:-1].max()))
        row.update({f"held_{t}":float(x) for t,x in zip(assets,w_end)})
        daily.append(row)
    audit+=skipped
    d=pd.DataFrame(daily);ev=pd.DataFrame(audit)
    v=np.r_[1.,d.nav.to_numpy()];ret=d.daily_return.to_numpy();ex=ret-d.daily_sgov.to_numpy()
    down=np.mean(np.minimum(ex,0.)**2)
    mdd=float(np.min(v/np.maximum.accumulate(v)-1))
    cagr=float(v[-1]**(252/len(ret))-1)
    selected=ev[ev.executed==True]
    targets_w=t[assets].to_numpy(float)
    summary=dict(frozen_model=model,source_policy=source_policy,fee=fee,fee_bps=fee*10000,delay=delay,
             common_start=str(start.date()),common_end=str(end.date()),days=len(ret),period_return=float(v[-1]-1),
             cagr_annualized_extrapolation=cagr,annualized_extrapolation=bool(len(ret)<252),
             calmar_annualized_extrapolation=float(cagr/-mdd) if mdd< -1e-12 else np.nan,
             sharpe=float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)) if ex.std(ddof=1)>1e-12 else np.nan,
             sortino=float(ex.mean()/np.sqrt(down)*np.sqrt(252)) if down>1e-20 else np.nan,
             annual_vol=float(ret.std(ddof=1)*np.sqrt(252)),mdd=mdd,
             daily_cvar=float(ret[ret<=np.quantile(ret,.05)].mean()),
             turnover=total_turn,cumulative_cost_relative_initial=total_cost,
             mean_target_risky_exposure=float(targets_w[:,:-1].sum(axis=1).mean()),
             mean_realized_risky_exposure=float(d.realized_risky_exposure.mean()),
             max_target_risky_weight=max_target_weight,max_realized_risky_weight=max_realized_weight,
             mean_target_concentration=float(np.mean(np.sum(targets_w**2,axis=1))),
             mean_risk_contribution_concentration=float(t.risk_concentration.mean()) if "risk_concentration" in t else np.nan,
             attempted_events=len(t),executed_events=len(selected),skipped_events=len(skipped),
             initial_sgov_days=int(d.pre_first_trade.sum()),fallback_target_count=int(selected.target_success.eq(False).sum()) if len(selected) else 0,
             max_self_financing_error=max_self,max_dollar_accounting_error=max_account,max_target_weight_constraint_error=max_target_err)
    return d,ev,summary

def audit_reproduction(daily,summary,manifest):
    rows=[]
    for stage in (6,7):
        chosen={v["policy"]:k for k,v in manifest["models"].items() if k in NATIVE_IDS and int(v["stage"])==stage}
        root=Path(f"research_results_stage{stage}")
        cols=["policy","fee","date","cohort","nav","daily_return","daily_sgov","turnover","cost"]
        old=_read_selected(root/"portfolio_daily_returns.csv",set(chosen),cols,fee=.001)
        old["frozen_model"]=old.policy.map(chosen)
        new=daily[(daily.delay==0)&np.isclose(daily.fee,.001)&daily.frozen_model.isin(chosen.values())]
        for key in chosen.values():
            a=old[old.frozen_model==key];b=new[new.frozen_model==key]
            m=a.merge(b,on="date",how="outer",suffixes=("_old","_new"),indicator=True,validate="one_to_one")
            if (m._merge!="both").any():raise RuntimeError("Daily date mismatch for "+key)
            for field in ("nav","daily_return","daily_sgov","turnover","cost"):
                mx=float(np.max(np.abs(m[field+"_old"]-m[field+"_new"])))
                rows.append(dict(frozen_model=key,source_stage=stage,dataset="daily",metric=field,n=len(m),
                                 max_abs_error=mx,passed=mx<1e-8))
            mismatch=int((m.cohort_old!=m.cohort_new).sum())
            rows.append(dict(frozen_model=key,source_stage=stage,dataset="daily",metric="cohort",
                             n=len(m),max_abs_error=mismatch,passed=mismatch==0))
        # Old summary columns common to both stages.
        fields=["period_return","sharpe","sortino","annual_vol","mdd","daily_cvar","turnover","cumulative_cost_relative_initial","days"]
        oldsum=_read_selected(root/"portfolio_summary.csv",set(chosen),["policy","fee"]+fields,fee=.001)
        oldsum["frozen_model"]=oldsum.policy.map(chosen)
        newsum=summary[(summary.delay==0)&np.isclose(summary.fee,.001)&summary.frozen_model.isin(chosen.values())]
        for key in chosen.values():
            a=oldsum[oldsum.frozen_model==key].iloc[0];b=newsum[newsum.frozen_model==key].iloc[0]
            for field in fields:
                if pd.isna(a[field]) and pd.isna(b[field]):mx=0.
                else:mx=float(abs(a[field]-b[field]))
                rows.append(dict(frozen_model=key,source_stage=stage,dataset="summary",metric=field,n=1,max_abs_error=mx,passed=mx<1e-8))
    return pd.DataFrame(rows)

def run(output="research_results_stage8"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(output)
    close,targets,manifest=load_frozen_inputs(out)
    daily=[];events=[];summary=[]
    for key in NATIVE_IDS:
        t=targets[targets.frozen_model==key]
        for fee in FEES:
            for delay in DELAYS:
                d,e,s=simulate(close,t,fee,delay)
                daily.append(d);events.append(e);summary.append(s)
        print("Exp109",key,flush=True)
    d=pd.concat(daily,ignore_index=True);ev=pd.concat(events,ignore_index=True);s=pd.DataFrame(summary)
    if s[["common_start","common_end","days"]].drop_duplicates().shape[0]!=1:
        raise RuntimeError("Cross-model stress calendar mismatch")
    aud=audit_reproduction(d,s,manifest)
    aud.to_csv(out/"execution_reproduction_audit.csv",index=False)
    if not aud.passed.all():raise RuntimeError("Frozen native 10bp replay failed; see audit")
    # Same delay/fee comparator B0; same policy original delay comparator.
    b0=s[s.frozen_model=="B0"][["fee","delay","period_return","sharpe","mdd"]].rename(columns={
            "period_return":"B0_period_return","sharpe":"B0_sharpe","mdd":"B0_mdd"})
    zero=s[s.delay==0][["frozen_model","fee","period_return","sharpe","mdd"]].rename(columns={
            "period_return":"delay0_period_return","sharpe":"delay0_sharpe","mdd":"delay0_mdd"})
    fee0=s[s.fee==0][["frozen_model","delay","period_return","sharpe"]].rename(columns={
            "period_return":"fee0_period_return","sharpe":"fee0_sharpe"})
    b1=s[s.frozen_model=="B1"][["fee","delay","period_return","sharpe"]].rename(columns={
            "period_return":"B1_fixed67_minvar_return","sharpe":"B1_fixed67_minvar_sharpe"})
    s=s.merge(b0,on=["fee","delay"],validate="many_to_one").merge(zero,on=["frozen_model","fee"],validate="many_to_one").merge(fee0,on=["frozen_model","delay"],validate="many_to_one").merge(b1,on=["fee","delay"],validate="many_to_one")
    s["return_minus_B0"]=s.period_return-s.B0_period_return
    s["sharpe_minus_B0"]=s.sharpe-s.B0_sharpe
    s["log_return_minus_B0"]=np.log1p(s.period_return)-np.log1p(s.B0_period_return)
    s["return_change_vs_delay0"]=s.period_return-s.delay0_period_return
    s["sharpe_change_vs_delay0"]=s.sharpe-s.delay0_sharpe
    s["log_return_change_vs_delay0"]=np.log1p(s.period_return)-np.log1p(s.delay0_period_return)
    s["fee_drag_vs_zero"]=s.period_return-s.fee0_period_return
    s["return_minus_fixed67_minvar"]=s.period_return-s.B1_fixed67_minvar_return
    s["sharpe_minus_fixed67_minvar"]=s.sharpe-s.B1_fixed67_minvar_sharpe
    s[s.delay==0].to_csv(out/"transaction_cost_stress.csv",index=False)
    s.to_csv(out/"execution_delay_stress.csv",index=False)
    d.to_csv(out/"execution_stress_daily.csv",index=False)
    ev.to_csv(out/"execution_event_diagnostics.csv",index=False)
    # Separate visualizations to avoid mixing fee and delay axes.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for k,g in s[s.delay==0].groupby("frozen_model",sort=False):
        g=g.sort_values("fee_bps")
        axes[0].plot(g.fee_bps,g.period_return*100,marker="o",label=k)
        axes[1].plot(g.fee_bps,g.sharpe,marker="o",label=k)
    axes[0].set(xlabel="One-way costs (bp)",ylabel="Period return (%)",title="Frozen native targets, no added delay")
    axes[1].set(xlabel="One-way costs (bp)",ylabel="SGOV-excess Sharpe",title="Transaction cost stress")
    axes[1].legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(out/"transaction_cost_sensitivity.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for k,g in s[np.isclose(s.fee,.001)].groupby("frozen_model",sort=False):
        g=g.sort_values("delay")
        axes[0].plot(g.delay,g.period_return*100,marker="o",label=k)
        axes[1].plot(g.delay,g.sharpe,marker="o",label=k)
    axes[0].set(xlabel="Additional trading closes",ylabel="Period return (%)",title="Common endpoints; 10 bp")
    axes[1].set(xlabel="Additional trading closes",ylabel="SGOV-excess Sharpe",title="Execution delay stress")
    for a in axes:a.set_xticks(DELAYS)
    axes[1].legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(out/"execution_delay_sensitivity.png",dpi=160);plt.close(fig)
    native=s[(s.delay==0)&np.isclose(s.fee,.001)]
    endpoint=s.iloc[0]
    (out/"exp109_execution_notes.md").write_text(f"""# Exp109 — frozen-target execution stress
Model identifiers and target weights are copied from the frozen manifest and
legacy Stage6/7 outputs. No model/parameter adjustment, no data collection.
All {len(s)} paths retain identical actual trading close endpoints
{endpoint.common_start} to {endpoint.common_end} ({endpoint.days} close-to-close
returns). Delay 0 uses existing next close; delays 1/2 shift targets by actual
trading close count. Before the first delayed trade, hold initial SGOV. Between
delayed events, hold the previous portfolio. Target weights do not use delayed
future prices. No extension of the horizon. Target cap enforced at trade;
realized weights may drift beyond cap until next target.
Trades use actual adjusted-close total-return price ratios as hypothetical
execution marks, NOT confirmed fills or slippage estimates. Self-financing
scale solves scale + fee*L1(scale*target-current)=1, including SGOV both sides.
Fees are charged after execution close and recorded in the next daily NAV
return, reproducing prior Stage6/7 accounting. Daily CVaR uses legacy empirical
threshold-tail average. CAGR and Calmar are explicitly annualized extrapolations
using 252/{endpoint.days}; a <1 year period does not validate annual performance.
Mean target and realized exposures separate; max target vs drifted risk weight
separate. Fee/stress comparisons use the same frozen targets. M1 native vol8
MinVar versus B1 fixed67 MinVar columns separate outer exposure effects.
Legacy 10 bp no-delay audit {int(aud.passed.sum())}/{len(aud)} metric checks pass,
max absolute discrepancy {aud.max_abs_error.max():.3g}. Max execution
self-financing residual {s.max_self_financing_error.max():.3g}. No live orders.
```
{native[["frozen_model","period_return","sharpe","mdd","turnover","mean_target_risky_exposure"]].to_string(index=False)}
```
""",encoding="utf8")
    print("Exp109",len(s),"paths",len(d),"daily rows",len(ev),"events",len(aud),"audit checks pass",flush=True)
    return s,d,ev,aud

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser();a.add_argument("--output",default="research_results_stage8")
    run(a.parse_args().output)


