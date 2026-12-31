"""Frozen Stage8 prospective evaluation interface; never submits orders.
Upstream historical price/option engine prepares as-of P scenarios and features.
Current outcomes are explicitly unknown. Uses original Stage6/7 model code.
"""
import numpy as np
import pandas as pd
from .stage8_common import MODELS,ASSETS,SYMS,OUT
from .stage7_calibration import model_specs,prepare_panel,_date_rows,_decorate
from .stage6_signals import budget_for_date
from .stage7_allocate import allocate as stage7_allocate
from . import stage6_matrix
CONTROLS={
 'C3':dict(kind='A2',risk_model='R1_qlike',outer='fixed67',budget='uniform',label='intercept calibrated MinVar'),
 'C4':dict(kind='A4',risk_model='R1_qlike',outer='fixed67',budget='uniform',label='intercept calibrated RP'),
 'C5':dict(kind='A2',risk_model='R6_matched_qlike',outer='fixed67',budget='uniform',label='matched nonoption MinVar'),
 'C6':dict(kind='A4',risk_model='R6_matched_qlike',outer='fixed67',budget='uniform',label='matched nonoption RP'),
 'C7':dict(kind='A2',risk_model='R1_matched_qlike',outer='fixed67',budget='uniform',label='matched intercept MinVar'),
 'C8':dict(kind='A4',risk_model='R1_matched_qlike',outer='fixed67',budget='uniform',label='matched intercept RP')
}
ALL={**MODELS,**CONTROLS}
def prospective_calibration(history,current):
    """Current RV2 unavailable (NaN); only actual matured history enters fit.
    history includes original features/realized RV2 through strictly < current date.
    current rows use existing frozen feature schema without outcome labels.
    """
    test=pd.DataFrame(current).copy()
    test['date']=pd.to_datetime(test.date).dt.normalize();test['expiry']=pd.to_datetime(test.expiry).dt.normalize()
    if test.date.nunique()!=1 or not (test.expiry>test.date).all() or (test.V_P<=0).any():raise ValueError('invalid as-of panel')
    asof=test.date.iloc[0];test['RV2']=np.nan
    test['q_available']=test.q_available.astype(str).str.lower().isin(['true','1'])
    old=pd.DataFrame(history).copy();old['expiry']=pd.to_datetime(old.expiry).dt.normalize();old['date']=pd.to_datetime(old.date).dt.normalize()
    old=old[old.expiry<asof].copy();train=prepare_panel(old)
    if 'past_garch_error_expiry' in test:
        exp=pd.to_datetime(test.past_garch_error_expiry,errors='coerce')
        if (test.past_garch_error.notna()&((exp>=asof)|exp.isna())).any():raise ValueError('unmatured past error')
    models=['R0','R1','R1_qlike','R1_matched_qlike','R6_qlike','R6_matched_qlike','R3_down_qlike','R7_qlike']
    result={};audit=[]
    for spec in model_specs(test,include_intercept_matched=True):
        if spec['model'] not in models:continue
        base=result.get(spec['baseline']) if spec['model']!='R0' else None
        result[spec['model']]=_decorate(_date_rows(test,spec,base,audit,train))
    if set(result)!=set(models):raise RuntimeError('missing frozen model')
    out=pd.concat(result.values(),ignore_index=True)
    assert out.RV2.isna().all();assert (pd.to_datetime(out.max_train_expiry).fillna(pd.Timestamp('1900-01-01'))<asof).all()
    return out,pd.DataFrame(audit)
def frozen_budgets(as_of,signal_panel):
    b,d=budget_for_date(as_of,metric='cg_kl_quantile',transform='rank',eta=1.,direction='defensive',data=signal_panel)
    return np.asarray(b,float),d
def evaluate_observation(context,model_id,multipliers=None,info_budget=None,current=None,exposure_policy=None,sizing='original'):
    """Common output: asof risk estimate, calibration ratio, risk budget,
    target weights, exposure and optimization diagnostic. No live execution.
    Context requires as-of R,p,Sigma,D,h,date and price/quote provenance supplied by upstream pipeline.
    """
    s=ALL[model_id];ex=exposure_policy or s['outer'];R=np.asarray(context['R'],float);p=np.asarray(context['p'],float)
    if R.shape[1]!=7 or p.shape!=(len(R),):raise ValueError('frozen universe requires 6 risky+SGOV')
    current=np.asarray(np.r_[np.zeros(6),1.] if current is None else current,float)
    if current.shape!=(7,) or current.min()<0 or abs(current.sum()-1)>1e-7:raise ValueError('invalid current')
    m=np.ones(6) if s['risk_model']=='R0' else np.asarray(multipliers,float)
    if m.shape!=(6,) or not np.isfinite(m).all() or np.any(m<=0):raise ValueError('invalid variance multiplier')
    b=np.full(6,1/6) if s['budget']=='uniform' else np.asarray(info_budget,float)
    if b.shape!=(6,) or not np.isfinite(b).all() or np.any(b<=0) or abs(b.sum()-1)>1e-8:raise ValueError('invalid budget')
    if s['risk_model']=='R0':
        model={'A0':'M0_EW','A1':'M1_MinVar','A3':'M2_RP','A5':'CVaR_convex','ERB':'M4_ERB','A7':'M4_RP'}[s['kind']]
        proto=dict(model=model,exposure_policy=ex,centered=True)
        # Clear module cache: Stage6 cache key uses positional date index and
        # must not carry old covariance into a new prospective observation.
        stage6_matrix.CACHE.clear()
        w,z=stage6_matrix.target(context,0,proto,b,current)
    else:
        w,z=stage7_allocate(R,p,m,s['kind'],exposure=1. if ex=='fixed100' else 6/7,outer='fixed' if ex.startswith('fixed') else ex,outer_risk=sizing,horizon=context['D'],budget=b,scenario_transform='linear')
    w=np.asarray(w,float)
    if w.min()<-1e-8 or w[:-1].max()>.30000001 or abs(w.sum()-1)>1e-8:raise RuntimeError('constraint violation')
    S=np.asarray(context['Sigma']);Snew=S*np.sqrt(np.outer(m,m))
    return dict(as_of=str(context['date']),model=model_id,exposure_policy=ex,sizing=sizing,original_covariance=S,calibrated_covariance=Snew,variance_ratio=m,risk_budget=b,target_weights=w,risky_exposure=float(w[:-1].sum()),diagnostic=z)
