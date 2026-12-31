"""Frozen Stage8 definitions; immutable data hashes captured before evaluation."""
from pathlib import Path
import hashlib,json,datetime
import pandas as pd
import numpy as np
from .stage7_common import manifest as prior_manifest,load_contexts,ASSETS,SYMS
from .stage7_calibration import model_specs
OUT=Path('research_results_stage8')
OLD6=Path('research_results_stage6');OLD7=Path('research_results_stage7')
MODELS={
 "B0":dict(label="EqualWeight",stage=6,policy="M0_EW|fixed67|uniform|rank|defensive|eta0|none|default",kind="A0",outer="fixed67",risk_model="R0",budget="uniform"),
 "B1":dict(label="GARCH MinVar",stage=6,policy="M1_MinVar|fixed67|uniform|rank|defensive|eta0|none|default",kind="A1",outer="fixed67",risk_model="R0",budget="uniform"),
 "B2":dict(label="GARCH Risk Parity",stage=6,policy="M2_RP|fixed67|uniform|rank|defensive|eta0|none|default",kind="A3",outer="fixed67",risk_model="R0",budget="uniform"),
 "B3":dict(label="GARCH centered CVaR budget",stage=6,policy="CVaR_convex|fixed67|uniform|rank|defensive|eta0|none|centered",kind="A5",outer="fixed67",risk_model="R0",budget="uniform"),
 "M1":dict(label="Volatility target 8% MinVar",stage=6,policy="M1_MinVar|vol8|uniform|rank|defensive|eta0|none|default",kind="A1",outer="vol8",risk_model="R0",budget="uniform"),
 "M2":dict(label="CG-KL defensive ERB",stage=6,policy="M4_ERB|fixed67|cg_kl_quantile|rank|defensive|eta1|none|default",kind="ERB",outer="fixed67",risk_model="R0",budget="cg_kl_quantile"),
 "M3":dict(label="Option-calibrated MinVar",stage=7,policy="A2|R3_down_qlike|fixed67|original|none|linear|qlike_compare",kind="A2",outer="fixed67",risk_model="R3_down_qlike",budget="uniform"),
 "M4":dict(label="Option-calibrated RP",stage=7,policy="A4|R3_down_qlike|fixed67|original|none|linear|qlike_compare",kind="A4",outer="fixed67",risk_model="R3_down_qlike",budget="uniform"),
 "C2":dict(label="Same-budget conventional RP",stage=6,policy="M4_RP|fixed67|cg_kl_quantile|rank|defensive|eta1|none|default",kind="A7",outer="fixed67",risk_model="R0",budget="cg_kl_quantile")
}
FEES=(0.,.0005,.001,.003,.005)
EXPOSURES=('fixed67','fixed100','vol8','vol12')
def hashes():
    old=prior_manifest()
    files=list(OLD7.rglob('*'))+list(Path('src/garch_entropy').glob('stage7*.py'))+list(Path('tests').glob('test_stage7*.py'))+[Path('STAGE7_README.md')]
    rows=[dict(path=f.as_posix(),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(set(files)) if f.is_file()]
    live=pd.concat([old,pd.DataFrame(rows)],ignore_index=True).drop_duplicates('path')
    # Older exploratory outputs can be archived; hash actual ZIP member bytes.
    archive=Path('_archive/stage1_to7_exploration.zip')
    manifest=OUT/'frozen_input_hashes.csv'
    if archive.is_file() and manifest.is_file():
        import zipfile
        frozen=pd.read_csv(manifest)
        missing=frozen.loc[~frozen.path.isin(live.path)]
        archived=[]
        with zipfile.ZipFile(archive) as z:
            names=set(z.namelist())
            for key in missing.path:
                if key in names:
                    raw=z.read(key)
                    archived.append(dict(path=key,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        if archived:
            live=pd.concat([live,pd.DataFrame(archived)],ignore_index=True)
    return live.sort_values('path').reset_index(drop=True)
def freeze():
    OUT.mkdir(exist_ok=True);(OUT/'.gitignore').write_text('*\n!.gitignore\n')
    file=OUT/'frozen_model_manifest.json'
    if file.exists():raise RuntimeError("Manifest already frozen; do not overwrite")
    # Verify exact policy names exist before any new evaluations.
    for id,s in MODELS.items():
        df=pd.read_csv((OLD6 if s['stage']==6 else OLD7)/'target_weights.csv',usecols=['policy'])
        if (df.policy==s['policy']).sum()!=11:raise ValueError(id+' prior target unavailable')
    panel=pd.read_csv(OLD7/'garch_risk_forecast_errors.csv')
    specs=[s for s in model_specs(panel,include_intercept_matched=True) if s['model'] in ['R0','R1','R1_qlike','R1_matched','R1_matched_qlike','R3_down_qlike','R6_matched_qlike','R7_qlike']]
    h=hashes();h.to_csv(OUT/'frozen_input_hashes.csv',index=False)
    m=dict(frozen_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),research_only=True,models=MODELS,risk_forecast_baselines=['R0','R1','R1_qlike','R1_matched','R1_matched_qlike','R6_matched_qlike','R7_qlike','R3_down_qlike'],calibration_specs=specs,
        asset_universe=ASSETS,observations=11,days=231,cap=.30,long_only=True,no_leverage=True,costs=FEES,representative_fee=.001,execution='next completed close',delay_stress=[0,1,2],allocation_exposures=EXPOSURES,
        garch=dict(model='Student-t GARCH(1,1)',window=756,paths=24000,cutoff=.001,terminal_state_grid='cached Stage4',joint_paths=4096,gaussian_rank_copula_seed=702,cash_return='trailing63 SGOV daily log return mean times maturity'),
        calibration='Stage7 exact QLIKE log link, ridge=1 unpenalized intercept; min 3 matured dates and 8 rows; expiry strictly before observation; learned slopes refit walk-forward, no tuning; no clipping/smearing in representative; common intercept for missing Q and warmup, original GARCH fallback before common intercept ready',
        signal='Stage6 exact Quantile CG-KL, centered strict-prior pooled rank [-.5,.5], minimum 3 earlier valid dates, eta=1 defensive, Q missing/warmup neutral multiplier, not raw zero',
        stats=dict(bootstrap_seed=810112,replicates=4000,block_dates=[1,2,3,4],primary_block=3,holm='within contrast family',annualization=252,annualized_return='short sample extrapolated CAGR, not one-year realized'),
        validation_plan=dict(exposure='original model then common fixed67/100 and vol8/12, original vs own sizing for calibrated',regime='as-of trailing63 EW risk return sign; trailing RV compared to strictly earlier date median, first date undefined; realized market sign descriptive only; Q coverage<=3 low; first5/last6; leave-one-period omit contribution without refit',loo='each risky asset excluded; same P scenarios restricted, strict refit omits asset from option calibration and pooled rank; retained fits use original panel and subset/re-normalize budget; same fixed67 exposure for comparison and native policies',perturbation='predefined symmetric variance ±20%, correlation shrink .1/.3, option signal ±25% scale, calibration ratio ±20% and common scaling, Q support/floor/quote perturbations, common MC seed variants, one available Q dropped',cost='self-financing 0/5/10/30/50bp',matching='fixed67 comparable controls, common P variance and CVaR, exact turnover, joint vol+turnover if feasible',no_param_tuning=True),
        input_hash_count=len(h),input_hash_file='frozen_input_hashes.csv',input_hash_manifest_sha256=hashlib.sha256((OUT/'frozen_input_hashes.csv').read_bytes()).hexdigest(),code_hashes={r.path:r.sha256 for r in h.itertuples() if r.path.startswith('src/') or r.path.startswith('tests/')})
    file.write_text(json.dumps(m,indent=2,default=str,ensure_ascii=False),encoding='utf8')
    print('FROZEN',len(h),'old files',len(MODELS),'portfolios',flush=True)
if __name__=='__main__':freeze()
