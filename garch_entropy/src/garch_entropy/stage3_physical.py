"""Exp23/28: actual daily-price P and dependence estimates. Research only.

P forecasts condition on finite log-return support and use trailing adjusted prices
(total-return proxy). An explicitly supplied expected log dividend contribution can
be subtracted for approximate ex-dividend terminal price forecasts, otherwise
states are total-return relatives, not option settlement spot relatives.
No historical option data are manufactured or inferred here.
"""
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone, date, timedelta
from zoneinfo import ZoneInfo
import argparse,json, warnings
import numpy as np
import pandas as pd
from scipy.special import ndtri,stdtrit,gammaln
from scipy.stats import rankdata
from scipy.optimize import minimize
from arch import arch_model
from .pq_engine import fit_garch,discretize
from .stage2_tail import ConditionalLaw,from_garch,arch_fitted,modified_fit,simulate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRIMARY="StudentT_terminal"
MODELS=("StudentT_terminal","Gaussian_fitted","Truncated_t_approx","Tempered_t_approx",
        "Truncated_t_refit_fixed_nu","Tempered_t_refit_fixed_nu","GJR_t_fitted","EGARCH_t_fitted")
STOCKS=("MSFT","JPM","XOM","KO","JNJ","CAT")
BENCHMARKS=("SPY","QQQ")
ALL=STOCKS+("SGOV",)+BENCHMARKS

@dataclass
class EGarch:
    mu: float
    omega: float
    alpha: float
    beta: float
    leverage: float
    nu: float
    next_log_var_pct: float
    fit_success: bool=True

def egarch_fit(history):
    fit=arch_model(np.asarray(history)*100,mean="Constant",vol="EGARCH",
                   p=1,o=1,q=1,dist="StudentsT",rescale=False).fit(disp="off")
    if fit.convergence_flag: raise RuntimeError("EGARCH optimizer did not converge")
    a=fit.params
    z=fit.resid[-1]/fit.conditional_volatility[-1]
    lg=a["omega"]+a["alpha[1]"]*(abs(z)-np.sqrt(2/np.pi))+a["gamma[1]"]*z+a["beta[1]"]*np.log(fit.conditional_volatility[-1]**2)
    return EGarch(float(a["mu"])/100,float(a["omega"]),float(a["alpha[1]"]),
                 float(a["beta[1]"]),float(a["gamma[1]"]),float(a["nu"]),float(lg))

def egarch_simulate(model,u):
    z=stdtrit(model.nu,u)*np.sqrt((model.nu-2)/model.nu)
    h=np.full(u.shape[1],model.next_log_var_pct)
    ret=np.zeros_like(h)
    with np.errstate(over="ignore",invalid="ignore"):
        for row in z:
            ret += model.mu+np.exp(h/2)*row/100
            h=model.omega+model.alpha*(abs(row)-np.sqrt(2/np.pi))+model.leverage*row+model.beta*h
    return ret

def _fit_model(history,name,base):
    if name==PRIMARY:return from_garch(base)
    if name=="Gaussian_fitted":return arch_fitted(history,gaussian=True)
    if name=="GJR_t_fitted":return arch_fitted(history,gjr=True)
    if name=="EGARCH_t_fitted":return egarch_fit(history)
    if name.startswith("Truncated_t"):law=ConditionalLaw(base.nu,cut=5.)
    elif name.startswith("Tempered_t"):law=ConditionalLaw(base.nu,tau=.04)
    else:raise ValueError(f"Unknown P model {name}")
    if name.endswith("_approx"):return from_garch(base,law)
    if name.endswith("_refit_fixed_nu"):return modified_fit(history,base,law)
    raise ValueError(f"Unknown P model {name}")

def physical_forecasts(history_log_returns,horizon=21,seed=42,window=756,paths=20000,
                       cutoff=.001,n_states=401,models=(PRIMARY,),bounds=None,
                       log_dividend_adjustment=0.):
    """Return dict keyed by model name; entries states, p, logs, retained_mass,
    diagnostics, model (and error only upon failure). States are gross returns.
    bounds is optional (lo,hi) in log-price-relative units *after* adjustment.
    """
    history=np.asarray(history_log_returns,dtype=float).reshape(-1)
    if window<60 or len(history)<window:raise ValueError("Insufficient history")
    history=history[-window:]
    if not np.isfinite(history).all() or horizon<1 or paths<1000 or not 0<cutoff<.1:
        raise ValueError("Invalid history or forecast configuration")
    if not np.isfinite(log_dividend_adjustment):
        raise ValueError("Invalid log dividend adjustment")
    u=np.clip(np.random.default_rng(seed).random((horizon,paths)),1e-12,1-1e-12)
    base=None; base_error=None
    if any(m not in ("Gaussian_fitted","GJR_t_fitted","EGARCH_t_fitted") for m in models):
        try: base=fit_garch(history)
        except Exception as exc:base_error=str(exc)
    result={}
    for name in models:
        try:
            if name not in ("Gaussian_fitted","GJR_t_fitted","EGARCH_t_fitted") and base is None:
                raise RuntimeError(base_error)
            model=_fit_model(history,name,base)
            all_logs=(egarch_simulate(model,u) if isinstance(model,EGarch) else simulate(model,u))-log_dividend_adjustment
            # Do not clip an extreme path into a support boundary. Keep a count.
            valid=all_logs[np.isfinite(all_logs)]
            finite_fraction=len(valid)/paths
            if finite_fraction<.99:
                raise RuntimeError(f"Too many non-finite paths: {finite_fraction:.4%} finite")
            lo,hi=np.quantile(valid,[cutoff,1-cutoff]) if bounds is None else bounds
            # A numerically nonrepresentable support is reported as failure.
            if lo<=-700 or hi>=700:raise RuntimeError("Nonrepresentable terminal price support")
            states,p,mass=discretize(valid,cutoff,n_states,(lo,hi))
            retain=float(mass*finite_fraction)
            mu=float(p@states)
            log_mu=float(p@np.log(states))
            dx=dict(fit_success=True,horizon=horizon,window=window,paths=paths,cutoff=cutoff,
                    retained_mass=retain,finite_fraction=finite_fraction,support_log_lo=lo,support_log_hi=hi,
                    expected_return=mu-1,terminal_vol=np.sqrt(p@((states-mu)**2)),
                    log_terminal_vol=np.sqrt(p@((np.log(states)-log_mu)**2)),
                    prob_down5=p[states<.95].sum(),p_q05=states[min(np.searchsorted(np.cumsum(p),.05),len(states)-1)]-1,
                    model_mu=model.mu,model_alpha=model.alpha,model_beta=model.beta,
                    model_leverage=model.leverage,model_nu=model.nu,dividend_log_adjustment=log_dividend_adjustment,
                    is_price_relative_approximation=bool(log_dividend_adjustment!=0))
            result[name]=dict(states=states,p=p,logs=valid,retained_mass=retain,
                              diagnostics=dx,model=model)
        except Exception as exc:
            result[name]=dict(error=str(exc),diagnostics=dict(fit_success=False,horizon=horizon,window=window,paths=paths))
    return result

def _spd_corr(c,shrink=.02):
    c=np.asarray(c,dtype=float)
    c=(c+c.T)/2
    vals,vec=np.linalg.eigh(c)
    c=(vec*np.maximum(vals,1e-7))@vec.T
    sd=np.sqrt(np.diag(c));c=c/np.outer(sd,sd)
    return (1-shrink)*c+shrink*np.eye(len(c))

def ewma_corr(history,decay=.94):
    x=np.asarray(history,dtype=float)
    w=(1-decay)*decay**np.arange(len(x)-1,-1,-1)
    w/=w.sum()
    centered=x-w@x
    cov=(centered*w[:,None]).T@centered
    sd=np.sqrt(np.diag(cov))
    if np.any(sd<=1e-12):raise ValueError("Constant asset in EWMA")
    return _spd_corr(cov/np.outer(sd,sd)),cov

def _rank_uniform(history):
    x=np.asarray(history,dtype=float)
    return np.column_stack([(rankdata(x[:,j])-.5)/len(x) for j in range(x.shape[1])])

def gaussian_corr(history):
    z=ndtri(_rank_uniform(history))
    return _spd_corr(np.corrcoef(z,rowvar=False))

def tcopula_fit(history):
    u=_rank_uniform(history)
    n,d=u.shape
    candidates=[]
    for nu in [3.,4.,6.,8.,12.,20.,40.]:
        z=stdtrit(nu,u)
        # Correlation estimated by transformed ranks, nu chosen by pseudo-LL profile.
        C=_spd_corr(np.corrcoef(z,rowvar=False))
        _,ld=np.linalg.slogdet(C)
        mahal=np.einsum("ij,ij->i",z,np.linalg.solve(C,z.T).T)
        lj=(gammaln((nu+d)/2)-gammaln(nu/2)-.5*(d*np.log(nu*np.pi)+ld)
              -(nu+d)/2*np.log1p(mahal/nu))
        lm=(gammaln((nu+1)/2)-gammaln(nu/2)-.5*np.log(nu*np.pi)
              -(nu+1)/2*np.log1p(z*z/nu)).sum(axis=1)
        candidates.append((float(np.sum(lj-lm)),nu,C))
    ll,nu,C=max(candidates,key=lambda x:x[0])
    return C,nu,ll

def _standard_residuals(history):
    out=[]
    for x in np.asarray(history).T:
        f=arch_model(x*100,mean="Constant",vol="GARCH",p=1,q=1,dist="StudentsT",rescale=False).fit(disp="off")
        if f.convergence_flag:raise RuntimeError("DCC marginal GARCH convergence failed")
        out.append(np.asarray(f.resid/f.conditional_volatility))
    z=np.column_stack(out)
    z=z[np.isfinite(z).all(axis=1)]
    return z

def dcc_fit(history):
    """Gaussian quasi-likelihood on fitted marginal t-GARCH residuals.
    Uses one-step conditional correlation as a stationary terminal copula proxy.
    This is not a simulation of the complete evolving DCC terminal joint law.
    """
    z=_standard_residuals(history)
    S=_spd_corr(np.cov(z,rowvar=False))
    def filter_q(params,score=True):
        a,b=params;Q=S.copy();ll=0.
        for row in z:
            if score:
                sd=np.sqrt(np.diag(Q));R=Q/np.outer(sd,sd)
                sign,ld=np.linalg.slogdet(R)
                if sign<=0:return 1e12,Q
                ll+=.5*(ld+row@np.linalg.solve(R,row))
            Q=(1-a-b)*S+a*np.outer(row,row)+b*Q
        return ll,Q
    fit=minimize(lambda x:filter_q(x)[0],[.03,.90],method="SLSQP",
                 bounds=[(0,.5),(0,.998)],constraints=[{"type":"ineq","fun":lambda x:.998-x.sum()}],
                 options={"maxiter":120,"ftol":1e-7})
    if not fit.success or fit.x.sum()>.99801:
        raise RuntimeError("DCC GARCH quasi-likelihood failed: "+str(fit.message))
    ll,Q=filter_q(fit.x,False)
    return _spd_corr(Q,0.),float(fit.x[0]),float(fit.x[1]),float(fit.fun)

def joint_marginal_scenarios(marginals,history_log_returns,method="gaussian",horizon=21,
                             paths=4096,seed=42,cash_return=None):
    """Joint discrete P scenarios by stratified rank-coupling prescribed marginals.
    marginals = [(states,p), ...] with positive gross terminal return states.
    Returns R (simple terminal returns), equal probabilities, diagnostics.
    EWMA is a covariance-implied Gaussian rank copula (not independent Gaussian
    marginals). DCC is one-step correlation proxy, both preserve empirical P.
    """
    if isinstance(marginals,dict):marginals=list(marginals.values())
    normalized=[]
    for m in marginals:
        s,p=(m["states"],m["p"]) if isinstance(m,dict) else m
        s=np.asarray(s);p=np.asarray(p)
        if len(s)!=len(p) or np.any(s<=0) or np.any(p<0) or not np.isclose(p.sum(),1):
            raise ValueError("Invalid marginal")
        order=np.argsort(s)
        normalized.append((s[order],p[order]))
    history=np.asarray(history_log_returns,dtype=float)
    d=len(normalized)
    if history.ndim!=2 or history.shape[1]!=d or d<2 or not np.isfinite(history).all():
        raise ValueError("Aligned multivariate history required")
    aliases={"student_t":"t","student-t":"t","dcc-garch":"dcc","gaussian_copula":"gaussian"}
    method=aliases.get(method,method)
    dx=dict(method=method,horizon=horizon,paths=paths,fit_success=True)
    nu=None
    if method=="ewma":
        C,cov=ewma_corr(history);dx["daily_cov"]=cov
    elif method=="gaussian":C=gaussian_corr(history)
    elif method=="t":
        C,nu,ll=tcopula_fit(history);dx.update(nu=nu,profile_loglik=ll)
    elif method=="dcc":
        C,a,b,ll=dcc_fit(history);dx.update(dcc_alpha=a,dcc_beta=b,negative_loglik=ll,
            approximation="one-step DCC correlation held fixed for terminal rank coupling")
    else:raise ValueError(f"Unknown dependence method {method}")
    rng=np.random.default_rng(seed)
    z=rng.multivariate_normal(np.zeros(d),C,size=paths)
    if nu is not None:z/=np.sqrt(rng.chisquare(nu,paths)[:,None]/nu)
    columns=[]
    for j,(s,p) in enumerate(normalized):
        u=(rankdata(z[:,j])-.5)/paths
        indices=np.minimum(np.searchsorted(np.cumsum(p),u),len(s)-1)
        columns.append(s[indices]-1)
    if cash_return is not None:columns.append(np.full(paths,cash_return))
    R=np.column_stack(columns)
    dx["corr"]=C
    dx["scenario_corr"]=np.corrcoef(R[:,:d],rowvar=False)
    dx["min_eigenvalue"]=np.linalg.eigvalsh(C).min()
    return R,np.full(paths,1/paths),dx

def cdf_score(states,p,realized_return,threshold=-.05):
    """Proper scores based on forecast mass treated as uniform within log bins.
    CRPS uses a discrete mass approximation; outside support NLPD=inf, never clipped.
    """
    s=np.asarray(states);p=np.asarray(p);y=1+realized_return
    if y<=0:raise ValueError("Nonpositive realization")
    log_s=np.log(s);step=np.median(np.diff(log_s))
    edges=np.r_[log_s[0]-step/2,log_s+step/2]
    t=np.log(y)
    j=np.searchsorted(edges,t,side="right")-1
    c=np.cumsum(p)
    if j<0:pit=0.;nlpd=np.inf
    elif j>=len(p):pit=1.;nlpd=np.inf
    else:
        frac=(t-edges[j])/step
        pit=float((c[j-1] if j else 0)+p[j]*frac)
        # Density in simple gross return space from log-price bins.
        nlpd=float(-np.log(p[j]/step/y)) if p[j]>0 else np.inf
    crps=float(p@abs(s-y)-np.sum(p*s*(2*c-p-1)))
    prob=float(p[(s-1)<threshold].sum())
    j05=min(np.searchsorted(c,.05),len(p)-1)
    var=float(s[j05]-1)
    tail_mass=np.minimum(p,np.maximum(.05-(c-p),0))
    es=float(tail_mass@(s-1)/tail_mass.sum())
    return dict(realized_return=realized_return,nlpd=nlpd,pit=pit,crps=crps,
                brier=(prob-(realized_return<threshold))**2,prob_down5=prob,
                var05=var,es05=es,var_exceedance=bool(realized_return<var),outside_support=not np.isfinite(nlpd))

def _asof_default():
    now=datetime.now(ZoneInfo("America/New_York"))
    return now.date() if (now.hour>=17 and now.weekday()<5) else now.date()-timedelta(days=1)

def read_price_csv(path):
    d=pd.read_csv(path)
    datecol=next((c for c in d if str(c).lower() in ("date","datetime","timestamp")),None)
    if datecol is None:raise ValueError("Missing Date column")
    idx=pd.DatetimeIndex(pd.to_datetime(d[datecol],utc=True)).tz_convert("America/New_York").tz_localize(None).normalize()
    # Date-only CSV strings are dates, not UTC midnight.
    plain=d[datecol].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    if plain.all():idx=pd.DatetimeIndex(pd.to_datetime(d[datecol])).normalize()
    d.index=idx
    cols={c.lower().replace("_"," "):c for c in d if isinstance(c,str)}
    acol=cols.get("adj close") or cols.get("adjusted close")
    if acol is None:raise ValueError("Adjusted Close field unavailable; raw close not silently substituted")
    d["adjusted_price"]=pd.to_numeric(d[acol],errors="coerce")
    return d[~d.index.duplicated(keep="last")].sort_index()

def collect_prices(output,asof,prices_dir=None):
    """Use supplied snapshot price files, else independent daily Yahoo download."""
    import yfinance as yf
    out=Path(output);raw=out/"raw_prices";raw.mkdir(parents=True,exist_ok=True)
    manifest=[];data={}
    for ticker in ALL:
        try:
            existing=Path(prices_dir)/f"{ticker}.csv" if prices_dir else raw/f"{ticker}.csv"
            if existing.exists():
                d=read_price_csv(existing);source=str(existing)
            else:
                end=(date.fromisoformat(asof)+timedelta(days=1)).isoformat()
                h=yf.Ticker(ticker).history(start="2018-01-01",end=end,auto_adjust=False,actions=True)
                if len(h)<2 or "Adj Close" not in h:raise RuntimeError("No adjusted daily prices")
                path=raw/f"{ticker}.csv"
                if path.exists():raise RuntimeError("Refusing to overwrite raw price file")
                h.to_csv(path)
                d=read_price_csv(path);source="Yahoo Finance/yfinance; "+str(path)
            d=d.loc[d.index<=pd.Timestamp(asof)]
            prices=d.adjusted_price.dropna()
            if not len(prices) or np.any(prices<=0):raise RuntimeError("Invalid adjusted prices")
            data[ticker]=prices
            manifest.append(dict(ticker=ticker,status="available",source=source,rows=len(prices),
                    first=str(prices.index[0].date()),last=str(prices.index[-1].date()),
                    retrieved_utc=datetime.now(timezone.utc).isoformat(),yfinance_version=yf.__version__))
        except Exception as exc:
            manifest.append(dict(ticker=ticker,status="unavailable",error=str(exc)))
    pd.DataFrame(manifest).to_csv(out/"price_manifest.csv",index=False)
    return data

def _current_forecasts(data,out,asof,paths):
    rows=[];distributions=[];marg={}
    for j,ticker in enumerate(STOCKS+BENCHMARKS):
        if ticker not in data:continue
        hist=np.diff(np.log(data[ticker].to_numpy()))
        for window in [504,756,1260]:
            if len(hist)<window:continue
            for horizon in [5,21,63]:
                mods=MODELS if window==756 and horizon==21 else (PRIMARY,)
                forecasts=physical_forecasts(hist,horizon,seed=2301+j,window=window,paths=paths,models=mods)
                for name,r in forecasts.items():
                    row=dict(ticker=ticker,asof=str(data[ticker].index[-1].date()),model=name,**r["diagnostics"])
                    if "error" in r:row["error"]=r["error"]
                    elif window==756 and horizon==21:
                        distributions.extend(dict(ticker=ticker,asof=row["asof"],model=name,horizon=horizon,
                                        window=window,state=s,p=pi) for s,pi in zip(r["states"],r["p"]))
                        if name==PRIMARY:marg[ticker]=r
                    rows.append(row)
        print("Exp23 snapshot",ticker,flush=True)
    pd.DataFrame(rows).to_csv(out/"physical_model_comparison.csv",index=False)
    pd.DataFrame(distributions).to_csv(out/"physical_distribution.csv",index=False)
    if marg:
        fig,ax=plt.subplots(figsize=(10,5))
        for ticker,r in marg.items():
            s=r["states"]-1;ax.plot(s,r["p"]/np.gradient(s),label=ticker)
        ax.set(title="Actual-price Student-t GARCH P (21 trading days; finite support)",xlabel="Total return",ylabel="Density")
        ax.set_xlim(-.35,.35);ax.legend();fig.tight_layout();fig.savefig(out/"physical_distributions.png",dpi=160);plt.close(fig)
    return pd.DataFrame(rows),marg

def _walkforward(data,out,months=12,paths=10000):
    rows=[]
    for j,ticker in enumerate(STOCKS+BENCHMARKS):
        if ticker not in data:continue
        price=data[ticker]
        x=np.diff(np.log(price.to_numpy()))
        end=len(x);h=21;start=max(756,end-months*h)
        for t in range(start,end-h+1,h):
            # x[t:] is exclusively evaluation. Forecast as of price[t].
            f=physical_forecasts(x[:t],h,seed=7300+100*j+t,window=756,paths=paths)
            r=f[PRIMARY];row=dict(ticker=ticker,asof=str(price.index[t].date()),expiry=str(price.index[t+h].date()),
                                  horizon=h,model=PRIMARY,fit_success="error" not in r)
            if "error" in r:row["error"]=r["error"]
            else:
                actual=float(np.expm1(x[t:t+h].sum()))
                row.update(cdf_score(r["states"],r["p"],actual))
                row.update(predicted_log_vol=r["diagnostics"]["log_terminal_vol"],
                           realized_log_vol=np.sqrt(np.sum(x[t:t+h]**2)))
            rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(out/"forecast_evaluation_p_only.csv",index=False)
    v=df[df.fit_success].copy()
    if not v.empty:
        v["nlpd_inside_support"]=v.nlpd.where(np.isfinite(v.nlpd))
        v["vol_sq_error"]=(v.predicted_log_vol-v.realized_log_vol)**2
        summary=v.groupby("ticker").agg(n=("ticker","size"),crps=("crps","mean"),
             nlpd_inside_support=("nlpd_inside_support","mean"),outside_support=("outside_support","sum"),
             brier=("brier","mean"),var_exceedance=("var_exceedance","mean"),
             vol_mse=("vol_sq_error","mean"))
        summary["vol_rmse"]=summary.pop("vol_mse")**.5
        summary.to_csv(out/"forecast_evaluation_p_only_summary.csv")
        fig,ax=plt.subplots(figsize=(7,4));ax.hist(v.pit,bins=np.linspace(0,1,11),edgecolor="white")
        ax.axhline(len(v)/10,color="black",ls="--",alpha=.6)
        ax.set(title="P-only walk-forward PIT (pooled, dependent cross-section)",xlabel="PIT",ylabel="Count")
        fig.tight_layout();fig.savefig(out/"pit_p_only.png",dpi=150);plt.close(fig)
    return df

def run23(out,asof,paths,months,prices_dir=None):
    out.mkdir(parents=True,exist_ok=True)
    data=collect_prices(out,asof,prices_dir)
    (out/"config.json").write_text(json.dumps(dict(asof=asof,paths=paths,windows=[504,756,1260],
                horizons=[5,21,63],models=MODELS,walkforward_months=months,seed=2301),indent=2),encoding="utf-8")
    df,marg=_current_forecasts(data,out,asof,paths)
    walk=_walkforward(data,out,months,min(paths,10000)) if months else pd.DataFrame()
    n=int(df.fit_success.sum()) if "fit_success" in df else 0
    (out/"report.md").write_text(f"""# Exp23 — actual adjusted-price P forecasting
As-of cutoff {asof}; daily adjusted prices and corporate actions from Yahoo Finance
(or supplied snapshot copies); see price_manifest.csv. No historical option chains used.
{n}/{len(df)} snapshot prior fits successful. {len(walk)} nonoverlapping 21-day
P-only walk-forward forecasts attempted, separate from any P-Q forecasting test.
Adjusted prices model total-return relatives (dividends/splits reflected). For
option price-relative use, externally provided forward-looking dividend adjustment
is available; a deterministic log adjustment approximates future cash dividends
and is not an exact joint stock/dividend model. Student-t logs have no positive
exponential moment on unbounded support. P mass is conditioned on explicitly
recorded finite terminal boundaries; modified innovation laws are separate
truncation/tempering and restandardized before simulation. The approximate
variants reuse baseline parameters; fixed-nu refits maximize modified likelihood.
Only the prior is forecast; Q unavailable here. P-only NLPD outside support is
infinite and counted rather than censored into a finite score; cross-sectional
PIT is descriptive because assets/dates are dependent. GARCH estimation uses
trailing observations only, and walk-forward predictions are scored on later observations.
No real P-Q portfolio inference follows.
""",encoding="utf-8")
    return data,marg

def run28(out,data,marg,asof,paths):
    out.mkdir(parents=True,exist_ok=True)
    tickers=[x for x in STOCKS if x in data and x in marg]
    if len(tickers)<2:
        (out/"report.md").write_text("Insufficient aligned actual daily price P marginals. No joint estimate.",encoding="utf-8")
        return
    aligned=pd.concat([data[t].rename(t) for t in tickers],axis=1,join="inner").dropna()
    history=np.diff(np.log(aligned.to_numpy()),axis=0)[-756:]
    rows=[];pairs=[];scens=[]
    for method in ["ewma","gaussian","t","dcc"]:
        try:
            R,p,dx=joint_marginal_scenarios([marg[t] for t in tickers],history,method,seed=2801,paths=max(4096,paths))
            eq=R.mean(axis=1);k=max(1,int(.05*len(eq)))
            row=dict(method=method,fit_success=True,assets=" ".join(tickers),n_history=len(history),
                expected_equal_risky_return=p@eq,vol_equal_risky_return=np.sqrt(p@((eq-p@eq)**2)),
                cvar95=-np.sort(eq)[:k].mean(),prob_at_least_two_down5=float(p[(R<-.05).sum(axis=1)>=2].sum()),
                prob_at_least_three_down5=float(p[(R<-.05).sum(axis=1)>=3].sum()),
                **{k:v for k,v in dx.items() if k not in ("corr","scenario_corr","daily_cov","fit_success","method")})
            rows.append(row)
            for i,a in enumerate(tickers):
                for j,b in enumerate(tickers):
                    pairs.append(dict(method=method,asset_i=a,asset_j=b,latent_corr=dx["corr"][i,j],
                                      scenario_corr=dx["scenario_corr"][i,j]))
            scens.extend(dict(method=method,scenario=i,probability=p[i],**dict(zip(tickers,r))) for i,r in enumerate(R))
        except Exception as exc:rows.append(dict(method=method,fit_success=False,error=str(exc)))
    df=pd.DataFrame(rows);df.to_csv(out/"joint_comparison.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"correlations.csv",index=False)
    pd.DataFrame(scens).to_csv(out/"joint_scenarios.csv",index=False)
    (out/"config.json").write_text(json.dumps(dict(asof=asof,tickers=tickers,horizon=21,window=756,
                  paths=max(4096,paths),seed=2801,ewma_decay=.94),indent=2),encoding="utf-8")
    if pairs:
        methods=list(dict.fromkeys(r["method"] for r in pairs))
        fig,axes=plt.subplots(1,len(methods),figsize=(4*len(methods),4),squeeze=False)
        for m,ax in zip(methods,axes[0]):
            z=pd.DataFrame([r for r in pairs if r["method"]==m]).pivot(index="asset_i",columns="asset_j",values="scenario_corr").loc[tickers,tickers]
            ax.imshow(z,vmin=-1,vmax=1,cmap="RdBu_r");ax.set_xticks(range(len(tickers)),tickers,rotation=45)
            ax.set_yticks(range(len(tickers)),tickers);ax.set_title(m)
        fig.tight_layout();fig.savefig(out/"joint_correlation.png",dpi=160);plt.close(fig)
    (out/"report.md").write_text(f"""# Exp28 — actual-price dependence estimates
Same Student-t GARCH finite-support terminal marginals (21 trading days) coupled
using 756 aligned daily returns; assets {tickers}; as-of {asof}.
EWMA covariance with decay .94 converted to Gaussian rank correlation; empirical
Gaussian rank copula; Student-t rank copula (degrees of freedom selected by
pseudo-likelihood grid); DCC-GARCH Gaussian quasi-likelihood fitted on standardized
Student-t GARCH residuals. One-step DCC correlation held fixed for terminal
rank coupling; this is an explicit terminal-copula approximation, not recursively
simulated joint DCC paths. Ranks are stratified to approximately preserve marginal
mass. No option-implied joint Q is identifiable from marginal P or Q.
Nearby tail probabilities and covariance-dependent risk statistics are model
diagnostics, not realized investment returns or proof of superior copula.
```
{df.to_string(index=False)}
```
""",encoding="utf-8")

def main():
    a=argparse.ArgumentParser();a.add_argument("--exp",choices=["23","28","all"],default="all")
    a.add_argument("--output",default="research_results_stage3");a.add_argument("--asof",default=str(_asof_default()))
    a.add_argument("--prices-dir");a.add_argument("--paths",type=int,default=12000);a.add_argument("--months",type=int,default=12)
    args=a.parse_args();root=Path(args.output)
    if args.exp in ("23","all"):
        data,marg=run23(root/"Exp23",args.asof,args.paths,args.months,args.prices_dir)
    else:
        data=collect_prices(root/"Exp23",args.asof,args.prices_dir)
        marg={}
        for j,ticker in enumerate(STOCKS):
            if ticker not in data:continue
            f=physical_forecasts(np.diff(np.log(data[ticker].to_numpy())),21,seed=2301+j,paths=args.paths)[PRIMARY]
            if "error" not in f:marg[ticker]=f
    if args.exp in ("28","all"):run28(root/"Exp28",data,marg,args.asof,args.paths)
if __name__=="__main__":main()

