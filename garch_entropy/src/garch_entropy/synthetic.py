"""Reproducible synthetic, dividend-free markets. No historical option chains.

Realizations, hypothetical European option quotes and forecast scenarios use
separate random streams. At t, no data after t enters a policy's information set.
The oracle uses the known simulated GARCH state, not future realized returns.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from .pq_engine import Garch, fit_garch, simulate_terminal, discretize, synth_quotes, project, tail_stats

TRADING_DAYS=252
HORIZON=21
RF=.03

def market(seed,months=48,warmup=756):
    rng=np.random.default_rng(seed)
    n=warmup+months*HORIZON
    corr=np.array([[1,.30,.50],[.30,1,.15],[.50,.15,1.]])
    chol=np.linalg.cholesky(corr)
    mu=np.array([.00025,.00014,.00032])
    vol=np.array([.011,.008,.016])
    alpha=np.array([.07,.05,.08]); beta=np.array([.90,.92,.89])
    omega=(1-alpha-beta)*vol**2
    nu=7.
    v=np.empty((n+1,3)); v[0]=vol**2
    x=np.empty((n,3))
    # A common scale induces multivariate Student-t tail dependence.
    for t in range(n):
        z=chol@rng.normal(size=3)*np.sqrt((nu-2)/rng.chisquare(nu))
        eps=np.sqrt(v[t])*z
        x[t]=mu+eps
        v[t+1]=omega+alpha*eps**2+beta*v[t]
    return x,v,mu,omega,alpha,beta,nu,warmup

def joint_scenarios(marginals, history, rng, n=2048):
    """Gaussian copula empirical ranks, stratified marginal inverse CDF.
    Dependence estimated using trailing log returns only. This is a benchmark,
    not a recovered option-implied joint Q. No claim of tail copula adequacy.
    """
    u=np.column_stack([(rankdata(history[:,j])-.5)/len(history) for j in range(history.shape[1])])
    corr=np.corrcoef(norm.ppf(u),rowvar=False)
    corr=.95*corr+.05*np.eye(len(marginals))
    z=rng.multivariate_normal(np.zeros(len(marginals)),corr,size=n)
    columns=[]
    for j,(s,p) in enumerate(marginals):
        stratified=(rankdata(z[:,j])-.5)/n
        columns.append(s[np.minimum(np.searchsorted(np.cumsum(p),stratified),len(s)-1)]-1)
    columns.append(np.full(n,np.expm1(RF*HORIZON/TRADING_DAYS)))
    return np.column_stack(columns),np.full(n,1/n)

def forecasts(seed,months=48,cutoff=.001):
    x,v,mu,omega,alpha,beta,nu,warmup=market(seed,months)
    rng=np.random.default_rng(np.random.SeedSequence([seed,301]))
    discount=np.exp(-RF*HORIZON/TRADING_DAYS)
    forward=1/discount
    for month in range(months):
        t=warmup+month*HORIZON
        hist=x[t-warmup:t]
        signals=[]; marg=[]; fits=[]
        for j in range(x.shape[1]):
            model=fit_garch(hist[:,j])
            pred=simulate_terminal(model,HORIZON,20000,rng)
            oracle=Garch(mu[j],omega[j],alpha[j],beta[j],nu,v[t,j])
            truth=simulate_terminal(oracle,HORIZON,30000,rng)
            # Common support covers both finite-support prior and synthetic oracle;
            # bounds fixed using forecasts available at t (never realized future).
            pl,ph=np.quantile(pred,[cutoff,1-cutoff])
            ql,qh=np.quantile(truth,[cutoff,1-cutoff])
            bounds=(min(pl,ql,-.12),max(ph,qh,.12))
            s,p,retain=discretize(pred,cutoff,301,bounds)
            _,p0,retain0=discretize(truth,cutoff,301,bounds)
            risk_loading=4.+2.*np.sin(month*.37+j+seed*.11)
            strikes,kinds,bid,ask,mid,q0=synth_quotes(s,p0,forward,discount,risk_loading,.04)
            pr=project(s,p,strikes,kinds,bid,ask,forward,discount)
            if not pr.diagnostics["feasible"]:
                raise RuntimeError(f"projection infeasible seed={seed} month={month} asset={j}: {pr.diagnostics}")
            # Threshold uses -5% monthly; support guaranteed on both sides.
            signal=dict(pr.diagnostics,**tail_stats(s,p,pr.q),retained_mass=retain,
                        oracle_retained_mass=retain0,oracle_q_kl=float(np.sum(q0*(np.log(q0)-np.log(np.maximum(pr.q,1e-300))))),
                        seed=seed,month=month,asset=j,nu=model.nu,persistence=model.alpha+model.beta,
                        risk_loading=float(risk_loading))
            signals.append(signal); marg.append((s,p));fits.append(pr)
        R,p=joint_scenarios(marg,hist,rng)
        future=np.column_stack((np.expm1(x[t:t+HORIZON]),np.full(HORIZON,np.expm1(RF/TRADING_DAYS))))
        # Future data is passed solely to evaluation, after forecasts are frozen.
        yield month,R,p,signals,future

