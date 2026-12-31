"""Secondary common-risk-sizing contrasts for Stage8, separate from native."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from .stage8_periods import paired_period_bootstrap,holm_table

SECONDARY=[("M1","B1","fixed67")]+[(m,b,e) for m,b in [("M2","B2"),("M3","B1"),("M4","B2")] for e in ("vol8","vol12")]

def run(source,manifest_path,output=None):
    manifest=json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    output=Path(output or Path(manifest_path).parent)
    out=output/"Exp111";out.mkdir(parents=True,exist_ok=True)
    daily=pd.read_csv(source)
    fee=float(manifest["representative_fee"]);d=daily[(np.isclose(daily.fee,fee,rtol=0,atol=1e-12))&(daily.sizing=="original")]
    stats=manifest["stats"];rows=[]
    for m,b,e in SECONDARY:
        a=d[(d.model==m)&(d.exposure_policy==e)].sort_values("date")
        r=d[(d.model==b)&(d.exposure_policy==e)].sort_values("date")
        for g in [a,r]:
            if len(g)!=231 or len(g.cohort.unique())!=11 or g.date.duplicated().any():raise ValueError(f"missing exposure path {m} {b} {e}")
            np.testing.assert_allclose(np.cumprod(1+g.daily_return),g.nav,atol=1e-10,rtol=1e-9)
        q=paired_period_bootstrap(a,r,tuple(stats["block_dates"]),stats["replicates"],stats["bootstrap_seed"])
        q["family"]="secondary_common_P_sizing";q["model"]=m;q["reference"]=b;q["exposure_policy"]=e;q["sizing"]="original"
        q["model_policy"]=a.policy.iloc[0];q["reference_policy"]=r.policy.iloc[0]
        q["model_mean_realized_exposure"]=float(a.risky_exposure.mean())
        q["reference_mean_realized_exposure"]=float(r.risky_exposure.mean())
        q["mean_exposure_diff"]=q.model_mean_realized_exposure-q.reference_mean_realized_exposure
        q["max_abs_daily_exposure_diff"]=float(np.max(np.abs(a.risky_exposure.to_numpy()-r.risky_exposure.to_numpy())))
        q["identical_daily_exposure"]=q.max_abs_daily_exposure_diff<1e-7
        q["exact_risk_match_claim"]=False
        q["classification"]="same_fixed_exposure" if e.startswith("fixed") else "same_GARCH_P_sizing_rule_not_exact_risk_or_exposure_match"
        rows.extend(q.to_dict("records"))
    table=holm_table(rows)
    table.to_csv(output/"exposure_paired_bootstrap.csv",index=False)
    table.to_csv(out/"common_exposure_paired_bootstrap.csv",index=False)
    p=table[table.block==stats["primary_block"]][["model","reference","exposure_policy","estimate_mean_period_log_diff",
               "ci_low","ci_high","p_holm","mean_exposure_diff","practical_equivalence_1e7"]]
    (out/"common_exposure_inference.md").write_text(f"""# Secondary common-P-sizing contrasts

Predeclared secondary family: M1 vs B1 at fixed 6/7, and M2/B2, M3/B1, M4/B2
under 8% and 12% common Original-GARCH P-risk sizing. 10bp, common 231 days,
11 paired cohorts of 21 daily returns. Separate from the five native contrast
family, all supplied root exposure paths checked to reproduce own NAV.
Same P-risk sizing rule does NOT imply exact realized exposure or exact risk
matching; actual targeted allocation affects root solve and achieved exposure.
Report mean realized risky exposure difference, no exact-risk-match claim.

Manifest seed {stats["bootstrap_seed"]}, blocks 1/2/3/4, 4,000 circular date
block draws; estimand mean net log-return difference per 21-day cohort,
centered approximate two-sided p, Holm across seven secondary contrasts at
each block length. Reused short sample; no independent inference.

```
{p.to_string(index=False)}
```
""",encoding="utf-8")
    print(p.to_string(index=False),flush=True)
    return table

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,default=Path("research_results_stage8/exposure_daily_returns.csv"))
    ap.add_argument("--manifest",type=Path,default=Path("research_results_stage8/frozen_model_manifest.json"))
    ap.add_argument("--output",type=Path)
    a=ap.parse_args();run(a.source,a.manifest,a.output)

