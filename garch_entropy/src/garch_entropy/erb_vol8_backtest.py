"""Offline CG-KL entropy risk budgeting with a fixed 8% annual volatility target.

Uses the frozen Stage8 allocation operators. The default CLI reconstructs the
existing 2026 pilot from local timestamped price and P/Q caches; never calls
a data API. run_backtest accepts separately prepared compatible new contexts.
"""
from __future__ import annotations
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(name,"1")
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .stage8_common import ASSETS, SYMS, FEES, load_contexts, OUT
from .stage8_interface import frozen_budgets, evaluate_observation
from .stage6_signals import build_signal_data
from .stage8_validate import simulate

POLICIES = (
    ("M2","vol8","CG-KL ERB + Vol 8%"),
    ("M1","vol8","MinVar + Vol 8%"),
    ("B2","vol8","Risk Parity + Vol 8%"),
    ("M2","fixed67","CG-KL ERB (fixed 6/7)"),
)
PRIMARY = "M2|vol8|original"
DEFAULT_OUT = Path("research_results_erb_vol8")

def targets(close, contexts, signal_panel):
    """Generate observation-time targets without future prices or outcomes."""
    rows=[]
    dates=[pd.Timestamp(c["date"]) for c in contexts]
    if not dates or dates != sorted(set(dates)):
        raise ValueError("Contexts require unique ascending observation dates")
    for model,outer,label in POLICIES:
        last=None; last_execution=None
        for c,date in zip(contexts,dates):
            day=str(date.date())
            if pd.Timestamp(c["execution"])<=date or pd.Timestamp(c["end"])<=pd.Timestamp(c["execution"]):
                raise ValueError("Require next-close execution and a subsequent valuation interval")
            if last_execution is None:
                current=np.r_[np.zeros(6),1.]
            else:
                if pd.Timestamp(last_execution)>date:
                    raise ValueError("Previous execution occurs after current observation")
                current=last*close.loc[date,ASSETS].to_numpy(float)/close.loc[last_execution,ASSETS].to_numpy(float)
                current/=current.sum()
            # The frozen budget uses only strictly earlier observed CG-KL values.
            past={k:v for k,v in signal_panel.items() if pd.Timestamp(k)<=date}
            if day not in past or [r["ticker"] for r in past[day]]!=list(SYMS):
                raise ValueError(f"Missing or incorrectly ordered signal panel: {day}")
            b,bd=frozen_budgets(day,past)
            z=evaluate_observation(c,model,info_budget=b,current=current,exposure_policy=outer,sizing="original")
            d=z["diagnostic"]
            if not bool(d.get("success",True)):
                raise RuntimeError(f"Allocation failed: {day} {label}")
            w=z["target_weights"]; S=z["original_covariance"]; risk=w[:-1]
            var=float(risk@S@risk); rc=risk*(S@risk)/var if var>0 else np.zeros(6)
            pred=float(np.sqrt(var*252/c["D"]))
            if outer=="vol8" and pred>.08001:
                raise RuntimeError(f"Volatility cap exceeded at {day}: {pred}")
            row=dict(model=model,policy=f"{model}|{outer}|original",label=label,exposure_policy=outer,
                     sizing="original",native=(model=="M1" or outer=="fixed67"),risk_model="R0",
                     date=day,execution=str(pd.Timestamp(c["execution"]).date()),end=str(pd.Timestamp(c["end"]).date()),
                     D=c["D"],success=True,Q_coverage=bd["q_available"],rank_ready=bd["rank_or_z_ready"],
                     prior_dates=bd["prior_dates"],risky_exposure=float(risk.sum()),predicted_vol_original=pred,
                     predicted_vol_calibrated=pred,target_concentration=float(w@w),
                     max_target_risky_weight=float(risk.max()),risk_contribution_concentration=float(rc@rc),
                     calibrated_risk_contribution_concentration=float(rc@rc),
                     outer_status=d.get("outer_status"),**dict(zip(ASSETS,w)))
            for j,ticker in enumerate(SYMS):
                row["budget_"+ticker]=z["risk_budget"][j]
                row["RC_"+ticker]=rc[j]
                row["cgkl_"+ticker]=bd["raw_values"][j]
                row["rank_"+ticker]=bd["score_before_placebo"][j]
            rows.append(row);last=w.copy();last_execution=c["execution"]
    return pd.DataFrame(rows)

def run_backtest(close,contexts,signal_panel,fees=FEES):
    t=targets(close,contexts,signal_panel)
    daily=[]; summary=[]
    labels=t.set_index("policy").label.to_dict()
    for policy,g in t.groupby("policy",sort=False):
        for fee in fees:
            if not 0<=fee<1:raise ValueError("Invalid proportional transaction fee")
            path,stats=simulate(g,close,contexts,fee)
            daily.extend(path);summary.append(dict(stats,label=labels[policy]))
    return t,pd.DataFrame(daily),pd.DataFrame(summary)

def verify_pilot(t,d,s):
    """Confirm that single-run CLI matches previously frozen Stage8 outputs."""
    ref=pd.read_csv(OUT/"target_weights.csv")
    m=t.merge(ref,on=["policy","date"],suffixes=("","_ref"),how="left",validate="one_to_one",indicator=True)
    if not (m._merge=="both").all():raise RuntimeError("Prior target comparison is incomplete")
    weight_error=max(float(abs(m[x]-m[x+"_ref"]).max()) for x in ASSETS)
    ref=pd.read_csv(OUT/"exposure_matched_comparison.csv")
    a=s.merge(ref,on=["policy","fee"],suffixes=("","_ref"),how="left",validate="one_to_one",indicator=True)
    if not (a._merge=="both").all():raise RuntimeError("Prior performance comparison incomplete")
    metrics=["period_return","sharpe","mdd","annual_vol","turnover","cumulative_cost_relative_initial"]
    summary_error=max(float(abs(a[x]-a[x+"_ref"]).max()) for x in metrics)
    ref=pd.read_csv(OUT/"exposure_daily_returns.csv",usecols=["policy","fee","date","nav"])
    x=d.merge(ref,on=["policy","fee","date"],suffixes=("","_ref"),how="left",validate="one_to_one",indicator=True)
    if not (x._merge=="both").all():raise RuntimeError("Prior daily NAV comparison incomplete")
    nav_error=float(abs(x.nav-x.nav_ref).max())
    if max(weight_error,summary_error,nav_error)>1e-8:raise RuntimeError("Frozen Stage8 replay mismatch")
    return dict(target_rows=len(m),summary_rows=len(a),daily_rows=len(x),max_weight_error=weight_error,
                max_summary_error=summary_error,max_nav_error=nav_error)

def plot(t,d,s,path,fee):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import PercentFormatter
    colors=["#123E51","#B66C3E","#727B86","#78977C"]
    fig,ax=plt.subplots(2,2,figsize=(11,8.2),layout="constrained",facecolor="#F7F6F2")
    for a in ax.flat:
        a.set_facecolor("#FFFFFF")
        a.grid(axis="y",color="#E6E7E4",linewidth=.8)
        a.spines[["right","top"]].set_visible(False)
        a.spines[["left","bottom"]].set_color("#D4D9D9")
        a.tick_params(colors="#37454B",labelsize=9)
        a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2,4,6,8,10,12]))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        a.set_xlim(pd.Timestamp(t.execution.min()),pd.Timestamp(t.end.max()))
    for i,(model,outer,label) in enumerate(POLICIES):
        key=f"{model}|{outer}|original"
        g=d[(d.policy==key)&np.isclose(d.fee,fee)].sort_values("date")
        initial=pd.Timestamp(t[t.policy==key].execution.min())
        dates=pd.DatetimeIndex([initial,*pd.to_datetime(g.date)])
        nav=np.r_[1.,g.nav.to_numpy(float)]
        lw=2.7 if i==0 else 1.55
        ax[0,0].plot(dates,nav-1,color=colors[i],lw=lw,label=label)
        ax[0,1].plot(dates,nav/np.maximum.accumulate(nav)-1,color=colors[i],lw=lw)
        w=t[t.policy==key].sort_values("date")
        ax[1,0].step(pd.DatetimeIndex([*pd.to_datetime(w.execution),pd.Timestamp(w.end.iloc[-1])]),np.r_[w.risky_exposure,w.risky_exposure.iloc[-1]],where="post",color=colors[i],lw=lw)
    g=t[t.policy==PRIMARY].sort_values("date")
    ax[1,1].stackplot(pd.DatetimeIndex([*pd.to_datetime(g.execution),pd.Timestamp(g.end.iloc[-1])]),*[np.r_[g[x].to_numpy(float),g[x].iloc[-1]] for x in ASSETS],
        step="post",labels=ASSETS,colors=["#284B63","#7091AB","#AB744A","#D5AE6B","#567B64","#A7B5A3","#E3E2DA"],alpha=.95)
    titles=["Cumulative net return","Drawdown","Risky allocation target","CG-KL ERB + Vol 8% target weights"]
    for a,title in zip(ax.flat,titles):
        a.set_title(title,loc="left",fontsize=12,fontweight="bold",color="#183745",pad=10)
        a.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax[1,0].set_ylim(0,1.04);ax[1,1].set_ylim(0,1)
    ax[0,0].legend(loc="upper left",fontsize=8,frameon=False)
    ax[1,1].legend(loc="upper center",bbox_to_anchor=(.5,-.10),ncol=4,fontsize=8,frameon=False)
    fig.suptitle(f"CG-KL ERB  /  volatility targeting\n2026 retrospective pilot  |  {fee*10000:g} bp per side  |  actual historical prices",fontweight="bold",fontsize=17,color="#183745")
    fig.savefig(path,dpi=165,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=DEFAULT_OUT,help="New result folder; existing Stage8 outputs are not modified")
    ap.add_argument("--fees-bps",nargs="+",type=float,default=[0,5,10,30,50],choices=[0,5,10,30,50])
    args=ap.parse_args()
    fees=tuple(sorted(set(x/10000 for x in args.fees_bps)))
    output=args.output.resolve()
    expected=DEFAULT_OUT.resolve()
    if output!=expected and not output.is_relative_to(expected):
        ap.error("Use a result folder within research_results_erb_vol8")
    close,contexts=load_contexts()
    signals=build_signal_data()
    t,d,s=run_backtest(close,contexts,signals,fees)
    audit=verify_pilot(t,d,s)
    output.mkdir(exist_ok=True,parents=True);(expected/".gitignore").write_text("*\n!.gitignore\n",encoding="utf8")
    t.to_csv(output/"target_weights.csv",index=False)
    d.to_csv(output/"daily_returns.csv",index=False)
    s.to_csv(output/"summary.csv",index=False)
    (output/"reproduction_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    plot(t,d,s,output/"erb_vol8_backtest.png",.001 if .001 in fees else fees[0])
    print(s[["label","fee","period_return","sharpe","mdd","annual_vol","mean_risky_target","turnover"]].round(6).to_string(index=False))
    print("REPLAY VERIFIED",audit)
    print("Offline 231-session exploratory pilot; no API calls; not independent validation.")

if __name__=="__main__":
    main()
