"""Stage 2 synthetic regime-switching DGP and as-of forecast engine."""
import numpy as np
from scipy.stats import rankdata,norm
from .synthetic import market,RF,HORIZON,TRADING_DAYS,joint_scenarios
from .pq_engine import Garch,fit_garch,simulate_terminal,discretize,synth_quotes,project,tail_stats

REGIMES=("lowvol_bull","highvol_bull","lowvol_bear","highvol_bear",
         "vol_transition","correlation_spike","premium_shift")
MU=np.array([.00075,.00055,-.00055,-.00105,.0000,-.00015,.0003])
VOL=np.array([.72,1.55,.8,1.65,1.95,1.25,1.0])
CORR=np.array([.15,.35,.30,.55,.45,.82,.20])
LOADING=np.array([3.,5.,6.,8.,9.,7.,12.])

def regime_market(seed,months,warmup=756):
    rng=np.random.default_rng(seed)
    n=warmup+months*HORIZON
    mu0=np.array([.00025,.00014,.00032])
    sig0=np.array([.011,.008,.016])
    a=np.array([.07,.05,.08]);b=np.array([.90,.92,.89])
    nu=7.
    block=np.empty(n//HORIZON+1,dtype=int);block[0]=rng.integers(7)
    for j in range(1,len(block)):
        block[j]=block[j-1] if rng.random()<.45 else rng.integers(7)
    reg=np.repeat(block,HORIZON)[:n]
    x=np.empty((n,3));v=np.empty((n+1,3)); v[0]=sig0**2
    mus=np.empty_like(x);omegas=np.empty_like(x)
    for t,h in enumerate(reg):
        # DGP is nonstationary; forecast GARCH has constant coefficients.
        mu=mu0+MU[h]*np.array([1.,.65,1.35])
        om=(1-a-b)*(sig0*VOL[h])**2
        if h==6:mu=mu+np.array([-.0004,.00045,0.])
        c=CORR[h]; corr=(1-c)*np.eye(3)+c*np.ones((3,3))
        z=np.linalg.cholesky(corr)@rng.normal(size=3)*np.sqrt((nu-2)/rng.chisquare(nu))
        eps=np.sqrt(v[t])*z
        x[t]=mu+eps;v[t+1]=om+a*eps**2+b*v[t]
        mus[t]=mu;omegas[t]=om
    return x,v,mus,omegas,a,b,nu,warmup,reg

def copula_scenarios(marg,history,rng,kind="t",n=2048):
    h=history[-63:] if kind=="dynamic" else history
    u=np.column_stack([(rankdata(h[:,j])-.5)/len(h) for j in range(len(marg))])
    corr=np.corrcoef(norm.ppf(u),rowvar=False)
    corr=.95*corr+.05*np.eye(len(marg))
    z=rng.multivariate_normal(np.zeros(len(marg)),corr,size=n)
    if kind=="t":z*=np.sqrt(5/rng.chisquare(5,size=n))[:,None]
    cols=[]
    for j,(s,p) in enumerate(marg):
        a=(rankdata(z[:,j])-.5)/n
        cols.append(s[np.minimum(np.searchsorted(np.cumsum(p),a),len(s)-1)]-1)
    cols.append(np.full(n,np.expm1(RF*HORIZON/TRADING_DAYS)))
    return np.column_stack(cols),np.full(n,1/n)

def safe_garch(history):
    # Explicit fallback only if rolling t-GARCH fails: exponentially weighted
    # variance and fixed t innovations. Record fallback and never hide it.
    try:return fit_garch(history),False
    except RuntimeError:
        h=np.asarray(history);mu=float(h.mean())
        eps=h-mu
        a=.07;b=.90;om=(1-a-b)*max(eps.var(),1e-8)
        var=max(eps.var(),1e-8)
        for e in eps:var=om+a*e*e+b*var
        return Garch(mu,om,a,b,7.,var),True

def forecasts2(seed,months=24,mode="regime",nprior=12000,noracle=18000):
    from .stage2_divergence import information,partition_edges,decompose
    if mode=="regime":
        x,v,mus,oms,a,b,nu,warmup,reg=regime_market(seed,months)
    else:
        x,v,mu,om,a,b,nu,warmup=market(seed,months)
        mus=np.tile(mu,(len(x),1));oms=np.tile(om,(len(x),1));reg=np.full(len(x),-1)
    disc=np.exp(-RF*HORIZON/TRADING_DAYS);f=1/disc
    for m in range(months):
        t=warmup+m*HORIZON;hist=x[t-warmup:t]
        rng=np.random.default_rng(np.random.SeedSequence([seed,403,m]))
        signals=[];marg=[]
        for j in range(3):
            model,fallback=safe_garch(hist[:,j])
            pred=simulate_terminal(model,HORIZON,nprior,rng)
            oracle=Garch(mus[t,j],oms[t,j],a[j],b[j],nu,v[t,j])
            truth=simulate_terminal(oracle,HORIZON,noracle,rng)
            pl,ph=np.quantile(pred,[.001,.999]);ql,qh=np.quantile(truth,[.001,.999])
            bounds=(min(pl,ql,-.15),max(ph,qh,.16))
            s,p,retain=discretize(pred,.001,301,bounds)
            _,p0,retain0=discretize(truth,.001,301,bounds)
            loading=(LOADING[reg[t]] if mode=="regime" else 4.)+1.5*np.sin(m*.37+j+seed*.11)
            k,kind,bid,ask,mid,q0=synth_quotes(s,p0,f,disc,loading,.04)
            pr=project(s,p,k,kind,bid,ask,f,disc)
            if not pr.diagnostics["feasible"]:
                # Same quotes and grid, a more uniform positive prior prevents
                # nearly singular I-projection; explicit fallback diagnostic.
                p=.9999*p+.0001/len(p)
                pr=project(s,p,k,kind,bid,ask,f,disc)
                prior_floor_retry=True
            else:prior_floor_retry=False
            if not pr.diagnostics["feasible"]:raise RuntimeError(f"Infeasible seed {seed} month {m} asset {j}")
            inf=information(s,p,pr.q)
            quant=decompose(s,p,pr.q,partition_edges(s,p,"quantile",5))
            std=decompose(s,p,pr.q,partition_edges(s,p,"standardized",5))
            inf.update(quantile_cg=quant["macro"],quantile_js=quant["cg_js"],standard_cg=std["macro"])
            inf.update(pr.diagnostics);inf.update(tail_stats(s,p,pr.q))
            # Separate macro/micro metrics, optional macro masses for kernel policies.
            labels=np.digitize(s-1,[-.15,-.05,.05,.15])
            inf.update(seed=seed,month=m,asset=j,prior_retained=retain,oracle_retained=retain0,
                       garch_fallback=fallback,prior_floor_retry=prior_floor_retry,
                       forecast_sd=float(np.sqrt(p@((s-p@s)**2))),
                       macro_p=[float(p[labels==k].sum()) for k in range(5)],
                       macro_q=[float(pr.q[labels==k].sum()) for k in range(5)])
            signals.append(inf);marg.append((s,p))
        R,p=joint_scenarios(marg,hist,rng)
        tR,tp=copula_scenarios(marg,hist,np.random.default_rng(np.random.SeedSequence([seed,404,m])),"t")
        dR,dp=copula_scenarios(marg,hist,np.random.default_rng(np.random.SeedSequence([seed,405,m])),"dynamic")
        days=np.column_stack((np.expm1(x[t:t+HORIZON]),np.full(HORIZON,np.expm1(RF/TRADING_DAYS))))
        # Regime label and future path are evaluation-only metadata.
        yield m,R,p,signals,(tR,tp),(dR,dp),days,REGIMES[reg[t]] if mode=="regime" else "stationary"


