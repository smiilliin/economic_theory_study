"""Exp24-27 current snapshot data availability + sparse historical demo diagnostics.

No actual Q is estimated unless collector's preregistered coverage rules pass.
The historical AAPL demo is outside the universe, with two strikes per expiry;
we only validate schema and model-dependent individual-option correction.
"""
from pathlib import Path
import argparse,json,math
import numpy as np
import pandas as pd
from .stage3_q import carry_forward,corrected_quotes,parity_diagnostics

def actual_blocked(snapshot,output):
    snapshot,output=Path(snapshot),Path(output)
    quality=pd.read_csv(snapshot/"option_chain_quality.csv")
    rows=[]
    for _,r in quality.iterrows():
        accepted=str(r.calibration_candidate).strip().lower() in ("true","1")
        d=r.to_dict()
        d.update(snapshot_id=snapshot.name,observation_kind="actual_current_snapshot",
                 q_eligible=accepted,hard_q_estimated=False,soft_q_estimated=False,
                 q_reason=("eligible_for_separate_estimation_runner" if accepted else
                           "blocked_preregistered_minimum_quotes_or_otm_coverage"),
                 actual_info_available=False,actual_kernel_available=False,actual_truncation_available=False)
        rows.append(d)
    result=pd.DataFrame(rows)
    for i in [24,25,26,27]:
        out=output/f"Exp{i}";out.mkdir(parents=True,exist_ok=True)
        result.to_csv(out/"actual_snapshot_eligibility.csv",index=False)
        n=int(result.q_eligible.sum());m=len(result)
        (out/"actual_data_status.md").write_text(f"""# Exp{i} actual current snapshot eligibility

Snapshot: {snapshot.name}; provider source metadata in snapshot folder.
{n}/{m} ticker-expiry groups pass the preregistered collector's coverage filter:
minimum 10 valid quotes, at least 3 valid OTM puts and 3 valid OTM calls.
Bid/ask observation timestamps are not provided, so a precise as-of alignment
with the underlying quote cannot be verified.

This status file does not estimate any Q. Groups failing coverage are explicitly
blocked from real Q estimation, price-kernel extraction and truncation stability
conclusions. No zero bids or last-traded values substitute for missing intervals.
Any eligible future group must additionally pass model-dependent American
correction validity and hard forward/bid-ask feasibility in its own run.
Mathematical verification files in this folder are clearly labeled synthetic;
they are not used as evidence of real market P-Q structure or performance.
""",encoding="utf-8")
    return result

def historical_demo(demo_path,treasury_path,output):
    """Model-only correction diagnostic on sparse AAPL historical demo quotes."""
    demo=json.loads(Path(demo_path).read_text(encoding="utf-8"))
    d=demo["data"];n=len(d["strike"])
    table=pd.DataFrame({k:v for k,v in d.items() if isinstance(v,list) and len(v)==n})
    table["expiry_date"]=pd.to_datetime(table.expiration,unit="s",utc=True).dt.strftime("%Y-%m-%d")
    table["quote_time_utc"]=pd.to_datetime(table.updated,unit="s",utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rates=pd.read_csv(treasury_path)
    rates["date"]=pd.to_datetime(rates.NEW_DATE).dt.date
    curve_cols=["BC_1MONTH","BC_1_5MONTH","BC_2MONTH","BC_3MONTH"]
    curve_days=[30.,45.,60.,90.]
    rows=[];parity=[];counts=[]
    for expiry,g in table.groupby("expiry_date"):
        g=g.copy()
        quote_date=pd.to_datetime(g.updated.iloc[0],unit="s",utc=True).date()
        available=rates[rates.date<=quote_date].sort_values("date").iloc[-1]
        T=float(g.dte.iloc[0])/365.
        rate_simple=np.interp(g.dte.iloc[0],curve_days,available[curve_cols].to_numpy(float))/100
        r=float(np.log1p(rate_simple));spot=float(g.underlyingPrice.iloc[0])
        # Dividend schedule for this historical demo not provided. Both inputs
        # are purely illustrative assumptions, not asserted as historical AAPL yields.
        for y in [0.,.005]:
            q,c=corrected_quotes(g,spot,T,r,dividend_yield=y,method="tree",max_quotes=24,n_steps=150)
            q["expiry_date"]=expiry;q["quote_time_utc"]=g.quote_time_utc.iloc[0]
            q["assumed_dividend_yield"]=y;q["treasury_rate_date"]=str(available.date)
            q["assumed_continuous_rate"]=r;q["source"]="MarketData historical demo; correction model diagnostic"
            q["research_q_eligible"]=False;q["research_q_estimated"]=False
            rows.append(q)
            pdg=parity_diagnostics(q,spot,T,r,c["forward"])
            if not pdg.empty:
                pdg.insert(0,"expiry_date",expiry);pdg["assumed_dividend_yield"]=y;pdg["treasury_rate_date"]=str(available.date)
                parity.append(pdg)
            counts.append(dict(expiry_date=expiry,assumed_dividend_yield=y,raw_contract_count=len(g),
                               distinct_strikes=g.strike.nunique(),model_correction_ok=int(q.correction_ok.sum()),
                               otm_selected=int(q.selected.sum()),otm_put_selected=int((q.selected&(q.kind=="put")).sum()),
                               otm_call_selected=int((q.selected&(q.kind=="call")).sum()),research_q_eligible=False,
                               reason="outside_universe_two_strikes_per_expiry_insufficient_otm_coverage"))
    out=Path(output)/"Exp24";out.mkdir(parents=True,exist_ok=True)
    pd.concat(rows,ignore_index=True).to_csv(out/"actual_historical_demo_correction.csv",index=False)
    if parity:pd.concat(parity,ignore_index=True).to_csv(out/"actual_historical_demo_parity.csv",index=False)
    counts=pd.DataFrame(counts);counts.to_csv(out/"actual_historical_demo_eligibility.csv",index=False)
    (out/"actual_historical_demo_report.md").write_text(f"""# Sparse historical AAPL demo — actual input/schema diagnostic only

The source is the official unauthenticated MarketData demo response in Exp21.
12 real provider-reported contracts, three expiry dates, two strike levels each.
This is NOT a full option chain, NOT part of the research universe, and cannot
support Q distribution estimation or backtesting. All actual demo Q results are
explicitly ineligible and unestimated. Quote timestamps are retained.

The correction diagnostic uses a contemporaneous Treasury short-yield proxy
(linear interpolation by DTE, 30-day minimum; simple-to-continuous log1p),
with the rate date no later than the demo quote date. AAPL's scheduled dividend
and dividend yield as of the historical quote are unavailable here. We use two
explicit illustrative yield assumptions (0 and 0.5% annualized) only to probe
correction dependence. Neither assumption is represented as a verified historical
dividend. The transformed intervals and parity are model diagnostics, not actual
observed European option prices.

```
{counts.to_string(index=False)}
```
""",encoding="utf-8")
    return counts

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--snapshot",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path("research_results_stage3"))
    ap.add_argument("--demo",type=Path)
    a=ap.parse_args();result=actual_blocked(a.snapshot,a.output)
    print(f"Actual snapshot: {int(result.q_eligible.sum())}/{len(result)} coverage-eligible; no Q estimated in eligibility run.")
    if a.demo:print(historical_demo(a.demo,a.snapshot/"treasury_curve_raw.csv",a.output).to_string(index=False))


