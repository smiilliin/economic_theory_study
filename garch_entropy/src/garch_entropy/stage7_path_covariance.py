"""Separate same-expiry realized path covariance diagnostic; no lookahead in predictions."""
import numpy as np
import pandas as pd
from .stage7_common import OUT,load_contexts,SYMS
from .stage7_report import holm
def main():
    close,contexts=load_contexts();h=pd.read_csv(OUT/'variance_calibration_history.csv',low_memory=False)
    base=pd.read_csv(OUT/'garch_risk_forecast_errors.csv');rows=[]
    for c in contexts:
        date=c['date'];ds=str(date.date());b=base[base.date==ds].set_index('ticker').loc[SYMS]
        if b.expiry.nunique()!=1:raise ValueError('noncommon maturity')
        expiry=pd.Timestamp(b.expiry.iloc[0]);X=np.log(close.loc[date:expiry,SYMS]).diff().dropna().to_numpy()
        realized=X.T@X;D=len(X)
        assert D==int(b.D.iloc[0]) and max(abs(np.diag(realized)-b.RV2.to_numpy()))<1e-9
        S=c['Sigma'];d=np.sqrt(np.diag(S));C=S/np.outer(d,d)
        # P terminal copula/scenario correlation held fixed as a proxy for path
        # cross-covariance; path marginal V_P sums are actual GARCH forecasts.
        for name,g in h[h.date==ds].groupby('model'):
            g=g.set_index('ticker').loc[SYMS]
            for shrink in ([0.,.2] if name in ['R0','R1','R2_down','R3_down','R7'] else [0.]):
                cp=(1-shrink)*C+shrink*np.eye(6);sd=np.sqrt(g.V_tilde.to_numpy());pred=cp*np.outer(sd,sd)
                eig=np.linalg.eigvalsh(pred);ld=np.linalg.slogdet(pred);lr=np.linalg.slogdet(realized)
                if ld[0]<=0 or lr[0]<=0:loss=np.nan
                else:loss=float(np.trace(np.linalg.solve(pred,realized))-lr[1]+ld[1]-6)
                rows.append(dict(date=ds,expiry=str(expiry.date()),D=D,model=name,corr_shrink=shrink,stein_loss=loss,relative_frobenius=float(np.linalg.norm(pred-realized)/np.linalg.norm(realized)),path_vol_rmse_ann=float(np.sqrt(np.mean((sd-np.sqrt(np.diag(realized)))**2)*252/D)),min_eig=float(eig.min()),condition=float(eig.max()/eig.min()),realized_diag_error=float(max(abs(np.diag(realized)-b.RV2.to_numpy()))),correlation_source='P joint terminal correlation proxy'))
    d=pd.DataFrame(rows);d.to_csv(OUT/'realized_path_covariance_scores.csv',index=False)
    agg=d.groupby(['model','corr_shrink']).agg(n=('stein_loss','size'),stein_loss=('stein_loss','mean'),relative_frobenius=('relative_frobenius','mean'),annual_vol_rmse=('path_vol_rmse_ann','mean'),min_eig=('min_eig','min')).reset_index();agg.to_csv(OUT/'realized_path_covariance_summary.csv',index=False)
    v=d[d.corr_shrink==0].pivot(index='date',columns='model',values='stein_loss');n=len(v);rng=np.random.default_rng(79089);ids=(rng.integers(0,n,(4000,int(np.ceil(n/3)),1))+np.arange(3))%n;ids=ids.reshape(4000,-1)[:,:n]
    reps=['R1','R2_down','R2_cvar','R3_down','R3_down_qlike','R5','R6_matched','R7','R7_qlike'];out=[]
    for m in reps:
        a=(v[m]-v.R0).to_numpy();est=float(a.mean());bs=a[ids].mean(axis=1);out.append(dict(model=m,reference='R0',n=n,delta_stein=est,ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),p=(1+(abs(bs-est)>=abs(est)).sum())/(len(bs)+1)))
    out=pd.DataFrame(out);out['p_holm']=holm(out.p);out.to_csv(OUT/'realized_path_covariance_paired.csv',index=False)
    print(agg[(agg.model.isin(['R0',*reps]))&(agg.corr_shrink==0)].to_string(index=False),flush=True)
if __name__=='__main__':main()
