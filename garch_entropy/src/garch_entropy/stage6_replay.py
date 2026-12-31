"""Replay only affected Stage6 paths after independent convex RP solver repair."""
import pandas as pd
import numpy as np
from .stage6_common import OUT,load_contexts,manifest
from .stage6_matrix import specs,pid,build_budgets,init,run_policy,evaluate,FEES

def main():
    before=manifest();d=pd.read_csv(OUT/'optimization_diagnostics.csv',low_memory=False)
    failed=set(d.loc[~d.success,'policy']);ss=[s for s in specs() if pid(s) in failed or s['model'].startswith('CVaR_')]
    names={pid(s) for s in ss};print('Retry paths',len(ss),flush=True)
    d[d.policy.isin(names)].to_csv(OUT/'initial_rp_cvar_diagnostics.csv',index=False)
    oldt=pd.read_csv(OUT/'target_weights.csv');oldp=pd.read_csv(OUT/'portfolio_summary.csv')
    oldt[oldt.policy.isin(names)].to_csv(OUT/'initial_rp_cvar_targets.csv',index=False);oldp[oldp.policy.isin(names)].to_csv(OUT/'initial_rp_cvar_summary.csv',index=False)
    close,c=load_contexts();init(close,c,build_budgets(c,ss))
    rows=[];dx=[];ds=[];ps=[]
    for s in ss:
        t,z=run_policy(s);rows+=t;dx+=z
        for f in FEES:
            day,p=evaluate(t,c,close,f);ds+=day;ps.append(p)
        print(pid(s),'failed',sum(not r['success'] for r in t),flush=True)
    t=pd.concat([oldt[~oldt.policy.isin(names)],pd.DataFrame(rows)],ignore_index=True)
    d=pd.concat([d[~d.policy.isin(names)],pd.DataFrame(dx)],ignore_index=True)
    p=pd.concat([oldp[~oldp.policy.isin(names)],pd.DataFrame(ps)],ignore_index=True)
    tmp=OUT/'portfolio_daily_returns_replay.tmp';old=OUT/'portfolio_daily_returns.csv';audit=OUT/'initial_rp_cvar_daily.csv';first=True;firstaudit=True
    for chunk in pd.read_csv(old,chunksize=50000):
        chunk[~chunk.policy.isin(names)].to_csv(tmp,mode='w' if first else 'a',index=False,header=first);first=False
        chunk[chunk.policy.isin(names)].to_csv(audit,mode='w' if firstaudit else 'a',index=False,header=firstaudit);firstaudit=False
    pd.DataFrame(ds).to_csv(tmp,mode='a',index=False,header=False);tmp.replace(old)
    t.to_csv(OUT/'target_weights.csv',index=False);d.to_csv(OUT/'optimization_diagnostics.csv',index=False);p.to_csv(OUT/'portfolio_summary.csv',index=False)
    p[p.metric!='uniform'].to_csv(OUT/'information_risk_budget_summary.csv',index=False)
    p[p.model.str.startswith('M5')].to_csv(OUT/'entropy_regularization_summary.csv',index=False)
    p[(p.variant=='default')&(p.eta.isin([0,1]))&(p.metric.isin(['uniform','cg_kl_quantile','macro_kernel_down']))&(p['transform']=='rank')].to_csv(OUT/'exposure_policy_matrix.csv',index=False)
    p[p.placebo!='none'].to_csv(OUT/'placebo_results.csv',index=False)
    t[[x for x in t.columns if x in ['policy','date','model','risk_entropy','risk_entropy_normalized','risk_KL','risk_budget_L1','risk_concentration','RC_negative_count','risky_exposure']]].to_csv(OUT/'risk_entropy_history.csv',index=False)
    t[['policy','date','model']+[x for x in t if x.startswith(('RC_','budget_','CVaR_RC_'))]].to_csv(OUT/'risk_contribution_history.csv',index=False)
    assert before.equals(manifest());print('Retry final',len(t),int(t.success.sum()),'fallbacks',int((~t.success).sum()),flush=True)
if __name__=='__main__':main()
