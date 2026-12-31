"""Exploratory SPX broad-support feasibility and floor sensitivity only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from .stage3_q import linear_feasibility,_uniform_price_mass,_hard
from .pq_engine import fit_garch,simulate_terminal
from .stage2_divergence import information

def run(snapshot,output,entropy=True):
    snapshot,output=Path(snapshot),Path(output)
    base=output/"Exp25"
    d=pd.read_csv(base/"actual_spx_european_option_fits.csv")
    d=d[d.selected&(d.support=="quote_cover_extended")]
    z=pd.read_csv(base/"actual_spx_european_q_diagnostics.csv")
    rows=[];work=[]
    for e,g in d.groupby("expiry"):
        ref=z[(z.expiry==e)&(z.support=="quote_cover_extended")].iloc[0]
        empirical=z[(z.expiry==e)&(z.support=="empirical_0.001")].iloc[0]
        discount=np.exp(-ref.rate_continuous*ref.calendar_days/365);f=ref.forward_rel
        k=g.strike_rel.to_numpy();kind=g.kind.to_numpy();bid=g.euro_bid.to_numpy();ask=g.euro_ask.to_numpy()
        eligible=[]
        for factor in [1.,1.02,1.05,1.10,1.20,1.50,2.]:
            lo=ref.support_low/factor;hi=ref.support_high*factor
            s=np.unique(np.r_[np.linspace(lo,hi,801),k,f])
            ld=linear_feasibility(s,k,kind,bid,ask,f,discount)
            rows.append(dict(expiry=e,support_factor=factor,support_low=s.min(),support_high=s.max(),n_states=len(s),**ld))
            if ld["linear_feasible"]:eligible.append((factor,s))
        broad=np.unique(np.r_[np.linspace(.05,3.,1501),k,f])
        ld=linear_feasibility(broad,k,kind,bid,ask,f,discount)
        rows.append(dict(expiry=e,support_factor="extreme_fixed",support_low=broad.min(),support_high=broad.max(),n_states=len(broad),**ld))
        if eligible:work.append((e,ref,empirical,k,kind,bid,ask,discount,f,*eligible[0]))
    pd.DataFrame(rows).to_csv(base/"actual_spx_broad_support_lp.csv",index=False)
    print(pd.DataFrame(rows)[["expiry","support_factor","linear_feasible"]].to_string(index=False),flush=True)
    out=output/"Exp26"
    (out/"actual_spx_broad_support_report.md").write_text("""# Exploratory broad-support feasibility only

All three SPXW chains are feasible on extremely broad finite support [0.05, 3]
plus exact selected strike nodes. At each earliest tested feasible broadening,
the previous quote-cover support was widened symmetrically multiplicatively;
the grid uses 801 uniform price points plus strike nodes. The original empirical
and quote-buffer supports are rejected, but this is not a model-free arbitrage
finding. Broad support is a post-diagnostic sensitivity, not a predeclared main
Q or a forecast. Any additional entropy estimates in this file are exploratory
and cannot feed equity fusion or portfolio results.
""",encoding="utf-8")
    if not entropy:return
    prices=pd.read_csv(snapshot/"prices"/"^SPX.csv").sort_values("date")
    daily=np.diff(np.log(prices.close.to_numpy()))[-756:];model=fit_garch(daily)
    measures=[]
    for e,ref,empirical,k,kind,bid,ask,discount,f,factor,s in work:
        logs=simulate_terminal(model,int(ref.trading_days),100000,np.random.default_rng(np.random.SeedSequence([302425,int(ref.trading_days)])))
        edges=np.r_[s[0]-(s[1]-s[0])/2,(s[:-1]+s[1:])/2,s[-1]+(s[-1]-s[-2])/2]
        counts,_=np.histogram(np.exp(logs),bins=edges)
        prior_out=(s<empirical.support_low)|(s>empirical.support_high)
        # Vary only pseudocount floor, no smoothing on nonuniform strike grid.
        for label,floor in [("relative_1e-6",1e-6),("relative_0.01",.01),("uniform_price",None)]:
            p=_uniform_price_mass(s) if floor is None else (counts+floor)/(counts.sum()+floor*len(s))
            q,diag,fit=_hard(s,p,k,kind,bid,ask,f,discount)
            row=dict(expiry=e,model=label,support_factor=factor,support_low=s.min(),support_high=s.max(),prior_mass_outside_ordinary=float(p[prior_out].sum()),
                     feasible=q is not None,forward_error=diag.get("forward_error"),spread_error=diag.get("max_spread_violation"),
                     kl=diag.get("kl"),q_mass_outside_ordinary=float(q[prior_out].sum()) if q is not None else np.nan,
                     q_mass_unobserved_bins=float(q[counts==0].sum()) if q is not None else np.nan)
            measures.append(row)
            pd.DataFrame(measures).to_csv(out/"actual_spx_broad_support_entropy_sensitivity.csv",index=False)
            print(row,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--snapshot",type=Path,required=True);a.add_argument("--output",type=Path,default=Path("research_results_stage3"));a.add_argument("--lp-only",action="store_true")
    x=a.parse_args();run(x.snapshot,x.output,not x.lp_only)

