"""Stage5 integration audit, executed offline; no source mutations."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .stage5_common import OUT,OLD,ASSETS,load_prices,hash_inputs

def main():
    t=pd.read_csv(OUT/'target_weights.csv');p=pd.read_csv(OUT/'portfolio_policy_summary.csv')
    d=pd.read_csv(OUT/'portfolio_daily_returns.csv');a=pd.read_csv(OUT/'input_manifest.csv')
    w=t[ASSETS].to_numpy();cap=t[t.operator!='A01'][ASSETS[:-1]].to_numpy().max()
    assert np.isfinite(w).all() and w.min()>=-1e-10 and abs(w.sum(axis=1)-1).max()<1e-8 and cap<=.30000001
    assert t.self_financing_error.max()<1e-8
    assert p.days.eq(231).all() and p.fallback_count.eq(0).all()
    assert t.groupby('policy').size().eq(11).all()
    assert a.equals(hash_inputs())
    # Actual observation-date holdings are prior executed holdings drifted
    # only through THIS observation's closing prices (not next-close data).
    close=pd.concat({x:f.adj_close for x,f in load_prices().items() if x in ASSETS},axis=1)[ASSETS].dropna()
    err=0.
    for name,g in t.groupby('policy'):
        g=g.sort_values('date')
        prev=None
        for _,r in g.iterrows():
            if prev is None:expected=np.r_[np.zeros(6),1.]
            else:
                rr=close.loc[r.date].to_numpy()/close.loc[prev.execution].to_numpy()
                expected=prev[ASSETS].to_numpy(float)*rr;expected/=expected.sum()
            err=max(err,float(abs(r[['current_'+x for x in ASSETS]].to_numpy(float)-expected).max()))
            prev=r
    # Stage4 replay plus in-run exact P/Geometric baselines.
    originals=pd.read_csv(OLD/'portfolio_summary.csv');mapping={'A00':'EqualWeight','A02':'VolTarget12','A03':'P_MV','A04':'P_CRRA','A05':'P_Entropic','A06':'FixedDRO'}
    compare=p[(p.distribution=='P')&p.operator.isin(mapping)&p.representative].copy();compare['stage4_policy']=compare.operator.map(mapping)
    geo=p[(p.distribution=='Geometric20')&(p.operator=='A04')&p.representative].copy();geo['stage4_policy']='Geometric20_CRRA'
    compare=pd.concat([compare,geo]).merge(originals,left_on=['stage4_policy','fee'],right_on=['policy','fee'],suffixes=('_new','_old'))
    delta=float(abs(compare.period_return_new-compare.period_return_old).max())
    assert delta<1e-10
    # Buy-and-hold diagnostic uses actual no-trade weights at execution rather
    # than observation drift by definition; every 'current_' observation is still as-of.
    assert err<1e-8
    # Cross-path sensitivity: contains dynamic path/current-weight effects;
    # not a single-input perturbation and not a global Lipschitz coefficient.
    z=pd.read_csv(OUT/'allocation_sensitivity.csv')
    dist=z[(z.cap==.3)&(z.operator=='A00_EW')][['date','perturbed_distribution','mean_marginal_W1']].drop_duplicates()
    dist=dist.replace({'perturbed_distribution':{'QFallback':'QFallback','Q_with_P_fallback':'QFallback'}})
    g=t[t.variant=='default'];base=g[g.distribution=='P'][['operator','date']+ASSETS]
    merged=g[g.distribution!='P'].merge(base,on=['operator','date'],suffixes=('','_P'))
    merged['path_L1']=sum(abs(merged[a]-merged[a+'_P']) for a in ASSETS)
    m=merged.merge(dist,left_on=['date','distribution'],right_on=['date','perturbed_distribution'],how='inner')
    m['path_ratio_marginal_W1']=m.path_L1/m.mean_marginal_W1.where(m.mean_marginal_W1>1e-10)
    m[['policy','operator','distribution','date','path_L1','mean_marginal_W1','path_ratio_marginal_W1']].to_csv(OUT/'path_distribution_sensitivity.csv',index=False)
    zz=m.groupby('operator').path_ratio_marginal_W1.median().reset_index().merge(p.query('distribution=="P" and representative==True and fee==.001')[['operator','sharpe']],on='operator')
    fig,ax=plt.subplots(figsize=(8,5));ax.scatter(zz.path_ratio_marginal_W1,zz.sharpe)
    for r in zz.itertuples():ax.annotate(r.operator,(r.path_ratio_marginal_W1,r.sharpe),fontsize=8)
    ax.set_xlabel('Median path L1 / average marginal W1');ax.set_ylabel('P portfolio excess Sharpe');ax.set_title('Stage5 actual policy paths; descriptive only');fig.tight_layout();fig.savefig(OUT/'stage5_path_sensitivity_vs_sharpe.png',dpi=150);plt.close(fig)
    report=pd.DataFrame([dict(check='old_inputs_hash_match',value=True),dict(check='target_sum_max_error',value=float(abs(w.sum(axis=1)-1).max())),dict(check='risky_cap_max',value=float(cap)),dict(check='self_financing_max_error',value=float(t.self_financing_error.max())),dict(check='observation_current_weight_max_error',value=err),dict(check='stage4_policy_fee_replay_max_error',value=delta),dict(check='all_days_231',value=True),dict(check='target_rows',value=len(t)),dict(check='all_optimizer_success',value=True)])
    report.to_csv(OUT/'integration_audit.csv',index=False);print(report.to_string(index=False),flush=True)
if __name__=='__main__':main()
