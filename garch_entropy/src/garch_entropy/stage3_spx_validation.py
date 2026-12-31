"""Actual European SPXW diagnostic. Not an equity signal, no historical backtest."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .pq_engine import fit_garch,simulate_terminal,payoffs
from .stage2_divergence import prior
from .stage3_q import corrected_quotes,parity_diagnostics,calibrate_corrected,truncation_sensitivity

def parity_forward(chain,spot,r,T):
    """Use matched nearest-money European quotes; robust median and overlap."""
    d=np.exp(-r*T)
    near=chain[(chain.strike/spot>=.97)&(chain.strike/spot<=1.03)]
    rows=[]
    for k,g in near.groupby("strike"):
        c=g[g.option_type=="call"];p=g[g.option_type=="put"]
        if len(c)!=1 or len(p)!=1:continue
        c,p=c.iloc[0],p.iloc[0]
        lo=k+(c.bid-p.ask)/d;hi=k+(c.ask-p.bid)/d
        rows.append(dict(strike=k,parity_forward_low=lo,parity_forward_high=hi,
                         parity_forward_mid=(lo+hi)/2,spread_width=hi-lo))
    table=pd.DataFrame(rows).sort_values("strike") if rows else pd.DataFrame()
    if len(table)<2: raise ValueError("insufficient paired near-money European quotes")
    # 25 closest paired strikes within 3%; do not select using Q fitting.
    table["distance"]=np.abs(table.strike-spot)
    table=table.sort_values("distance").head(25).sort_values("strike")
    lo=float(table.parity_forward_low.max());hi=float(table.parity_forward_high.min())
    median=float(table.parity_forward_mid.median())
    f=float(np.clip(median,lo,hi)) if lo<=hi else median
    table["selected_forward"]=f
    table["forward_inside_parity_interval"]=(table.parity_forward_low<=f)&(table.parity_forward_high>=f)
    return f,table,dict(parity_pair_count=len(table),parity_intersection_low=lo,parity_intersection_high=hi,
            parity_intersection_nonempty=lo<=hi,parity_forward_median=median,
            parity_interval_coverage=float(table.forward_inside_parity_interval.mean()))

def heldout_fit(s,q,chain,selected,spot,forward,r,T):
    d=np.exp(-r*T)
    o=chain[(((chain.option_type=="call")&(chain.strike>=forward))|
              ((chain.option_type=="put")&(chain.strike<forward)))&
            (chain.strike/forward>=.65)&(chain.strike/forward<=1.40)].copy()
    if o.empty:return o
    o["price_fit"]=spot*d*(payoffs(s,o.strike.to_numpy()/spot,o.option_type.to_numpy()).T@q)
    o["violation"]=np.maximum(0,np.maximum(o.bid-o.price_fit,o.price_fit-o.ask))
    o["inside_spread"]=o.violation<=2e-7*spot
    sel=set(zip(selected.strike,selected.kind))
    o["in_calibration_sample"]=[(k,t) in sel for k,t in zip(o.strike,o.option_type)]
    return o

def run(snapshot,output):
    snapshot,output=Path(snapshot),Path(output)
    for i in [24,25,26,27]:(output/f"Exp{i}").mkdir(parents=True,exist_ok=True)
    meta=json.loads((snapshot/"metadata.json").read_text(encoding="utf-8"))["tickers"]["^SPX"]
    quality=pd.read_csv(snapshot/"option_chain_quality.csv")
    chain=pd.read_csv(snapshot/"^SPX_chain_filtered.csv")
    prices=pd.read_csv(snapshot/"prices"/"^SPX.csv")
    prices=prices[prices.date<=meta["spot_date"]].sort_values("date")
    daily=np.diff(np.log(prices.close.to_numpy(float)))[-756:]
    if len(daily)<756:raise ValueError("insufficient historical price-index closes")
    model=fit_garch(daily)
    diag=[];quote_tables=[];parity_tables=[];info_rows=[];kernel_tables=[];macro_tables=[];sensitivity=[];heldout=[]
    for _,qr in quality.iterrows():
        expiry=qr.expiry
        g=chain[chain.expiry==expiry].copy()
        header=dict(snapshot_id=snapshot.name,ticker="^SPX",expiry=expiry,settlement="PM",exercise_style="European",
                    price_asof=meta["spot_date"],spot_timestamp_utc=meta["spot_timestamp_utc"],
                    quote_timestamp_available=False,observation_kind="actual_current_snapshot_index_validation",
                    raw_valid=int(qr.valid_count),raw_otm_puts=int(qr.otm_put_count),raw_otm_calls=int(qr.otm_call_count),
                    calendar_days=int(qr.calendar_days),trading_days=int(qr.trading_days))
        if not (int(qr.valid_count)>=10 and int(qr.otm_put_count)>=3 and int(qr.otm_call_count)>=3 and
                str(qr.calibration_candidate).lower() in ("true","1")):
            diag.append(dict(header,feasible=False,reason="collector_coverage_failure"));continue
        if g.empty or not (g.settlement=="PM").all() or not (g.exercise_style=="European").all() or not g.contract_symbol.str.startswith("SPXW").all():
            diag.append(dict(header,feasible=False,reason="settlement_or_style_mismatch"));continue
        spot=float(g.spot.iloc[0]); T=float(qr.calendar_days)/365.;r=float(np.log1p(g.rate.iloc[0]))
        try:forward,pt,pd0=parity_forward(g,spot,r,T)
        except ValueError as exc:
            diag.append(dict(header,feasible=False,reason=str(exc)));continue
        pt=pt.assign(**header);parity_tables.append(pt)
        inferred_yield=r-np.log(forward/spot)/T
        # Dividend yield is inferred solely from same chain parity; NOT historical cash-distribution yield.
        quotes,carry=corrected_quotes(g,spot,T,r,dividend_yield=inferred_yield,option_style="european",
                                     max_quotes=32,parity_pairs=5)
        carry.update(forward_source="near_money_european_parity_median_or_intersection",dividend_method="parity_implied_carry_not_observed_yield")
        pdiag=parity_diagnostics(quotes,spot,T,r,forward)
        qsel=quotes[quotes.selected.astype(bool)]
        nput=int((qsel.kind=="put").sum());ncall=int((qsel.kind=="call").sum())
        header.update(spot=spot,rate_continuous=r,rate_source="Treasury_par_log1p_proxy",forward=forward,forward_rel=forward/spot,
                      implied_dividend_yield=inferred_yield,yield_is_verified=False,q_selected=len(qsel),q_puts=nput,q_calls=ncall,**pd0)
        if len(qsel)<10 or min(nput,ncall)<3:
            diag.append(dict(header,feasible=False,reason="selected_coverage_failure"));continue
        logs=simulate_terminal(model,int(qr.trading_days),100000,np.random.default_rng(np.random.SeedSequence([302425,int(qr.trading_days)])))
        base=tuple(np.quantile(logs,[.001,.999]))
        # Quote-cover extension is separate, deliberate prior-floor regularization:
        # puts/calls outside empirical P support otherwise have zero payoff.
        wide=(min(base[0],np.log(qsel.strike_rel.min()*.98)),max(base[1],np.log(qsel.strike_rel.max()*1.02)))
        for name,bounds in [("empirical_0.001",base),("quote_cover_extended",wide)]:
            s,p,ret=prior(logs,bounds,401,floor=1e-6)
            row=dict(header,support=name,support_low=s.min(),support_high=s.max(),retained_mass=ret)
            try:
                fit=calibrate_corrected(s,p,quotes,carry,pdiag)
                h=fit.diagnostics["hard"];mx=fit.diagnostics["maxent"];soft=fit.diagnostics["soft"]
                row.update(feasible=fit.q is not None,reason="hard_fit_on_preselected_intervals" if fit.q is not None else ("linear_constraints_infeasible" if h.get("linear_feasible") is False else "hard_solver_not_feasible"),
                       hard_forward_error=h.get("forward_error"),hard_spread_violation=h.get("max_spread_violation"),
                       hard_inside_spread=h.get("inside_spread"),hard_rmse=h.get("rmse"),linear_feasible=h.get("linear_feasible"),linear_status=h.get("linear_status"),linear_message=h.get("linear_message"),
                       maxent_feasible=mx["feasible"],maxent_forward_error=mx.get("forward_error"),maxent_spread_violation=mx.get("max_spread_violation"),
                       soft_usable=soft.get("usable_soft",False),soft_forward_error=soft.get("forward_error"),soft_spread_violation=soft.get("max_spread_violation"))
                qout=fit.quotes.assign(**header,support=name)
                quote_tables.append(qout)
                if fit.q is not None:
                    full=heldout_fit(s,fit.q,g,qsel,spot,forward,r,T).assign(**header,support=name)
                    heldout.append(full)
                    o=full[~full.in_calibration_sample]
                    row.update(all_eligible_coverage=float(full.inside_spread.mean()),
                               all_eligible_feasible=bool(full.inside_spread.all()),
                               holdout_count=len(o),holdout_coverage=float(o.inside_spread.mean()) if len(o) else np.nan,
                               holdout_max_violation=float(o.violation.max()) if len(o) else np.nan,
                               q_mass_low_prior=float(fit.kernels.loc[fit.kernels.low_prior_mass,"q"].sum()))
                    # Explicitly qualify hard feasibility by calibration subset.
                    info_rows.append(dict(header,support=name,all_eligible_feasible=row["all_eligible_feasible"],
                                           holdout_coverage=row["holdout_coverage"],**fit.info))
                    kernel_tables.append(fit.kernels.assign(**header,support=name))
                    macro_tables.append(fit.macro_kernel.assign(**header,support=name))
                if name=="quote_cover_extended":
                    # Same selected chain retained even if baseline infeasible; do not drop tails for success.
                    ss=truncation_sensitivity(logs,fit,cutoffs=(.0001,.0005,.001,.005,.01),grids=(201,401))
                    sensitivity.append(ss.assign(**header))
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                row.update(feasible=False,reason=str(exc))
            diag.append(row)
        print(f"SPXW {expiry}: {[(r.get('support'),r.get('feasible'),r.get('reason')) for r in diag if r['expiry']==expiry]}",flush=True)
    diagnostics=pd.DataFrame(diag);diagnostics.to_csv(output/"Exp25"/"actual_spx_european_q_diagnostics.csv",index=False)
    def save(tables,exp,name):
        if tables:pd.concat(tables,ignore_index=True).to_csv(output/f"Exp{exp}"/name,index=False)
    save(parity_tables,24,"actual_spx_european_parity.csv")
    save(quote_tables,25,"actual_spx_european_option_fits.csv")
    save(heldout,25,"actual_spx_european_holdout_prices.csv")
    if info_rows:pd.DataFrame(info_rows).to_csv(output/"Exp26"/"actual_spx_european_information.csv",index=False)
    save(sensitivity,26,"actual_spx_european_truncation_sensitivity.csv")
    save(kernel_tables,27,"actual_spx_european_kernels.csv")
    save(macro_tables,27,"actual_spx_european_macro_kernel.csv")
    if kernel_tables:
        z=pd.concat(kernel_tables,ignore_index=True)
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for (expiry,support),g in z.groupby(["expiry","support"]):
            axes[0].plot(g.state,g.q/np.gradient(g.state),label=f"{expiry} {support}")
            mask=~g.unstable_local_ratio
            axes[1].plot(g.state[mask],g.pricing_kernel[mask],label=expiry+" "+support)
        axes[0].set(title="Actual quote-calibrated Q on selected intervals",xlabel="Price / spot",ylabel="Density")
        axes[1].set(title="Pricing kernel (low density masked)",xlabel="Price / spot",ylabel="Kernel",yscale="log")
        for ax in axes:ax.legend(fontsize=6)
        fig.tight_layout();fig.savefig(output/"Exp27"/"actual_spx_european_kernels.png",dpi=140);plt.close(fig)
    for exp in [24,25,26,27]:
        cols=["expiry","support","feasible","reason","hard_forward_error","hard_spread_violation","linear_feasible","holdout_coverage","all_eligible_feasible"]
        cols=[c for c in cols if c in diagnostics]
        (output/f"Exp{exp}"/"actual_spx_european_report.md").write_text(f"""# Actual SPXW European validation — {snapshot.name}

Actual provider-reported current European SPXW PM-settled options, not individual
stocks and not a historical backtest. Underlying is SPX price index (Yahoo Finance
history, 756 realized price-return observations through {meta['spot_date']}).
Spot {meta['spot']}, timestamp {meta['spot_timestamp_utc']}; option bid/ask time
unavailable, so as-of synchronization is unverified. Settlement is uniform PM.
Treasury par yield transformed by log1p is a continuous-rate proxy. Dividend
yield is not available and cash-distribution series is NOT the index yield;
forward estimated via median near-money paired European put-call parity interval
(midpoint clipped to full overlap if nonempty), with implied carry yield labeled
not verified. 25 nearest paired strikes within ±3% spot, no Q-based selection.

The predeclared gate is >=10 valid observations and >=3 OTM observations each
side; same after deterministic stratified selection (up to 32 OTM, strike/forward
0.65–1.40), allowing explicit holdout diagnostics on unfitted quotes. Hard
feasibility is only for selected constraints and must NOT be read as all quotes
fitted if holdout coverage is below 100%. Nonfeasible hard results are not
substituted with soft fits. Price units normalized by spot. Both prior supports
are deliberate finite approximations to Student-t log-return price distribution:
empirical 0.1% truncation and quote-cover extended support (prior histogram floor,
selected extreme strikes ±2% buffer). The latter can place probability in prior
floor cells; report low-prior mass and support sensitivity. Do not infer a unique
risk-neutral density or evidence of forecast improvement. This index validation
does not clear the equity universe's zero eligible groups.

```
{diagnostics[cols].to_string(index=False)}
```
""",encoding="utf-8")
    print(diagnostics.to_string(index=False),flush=True)
    return diagnostics

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--snapshot",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path("research_results_stage3"))
    a=ap.parse_args();run(a.snapshot,a.output)


