"""Exp16: synthetic fixed-quote sensitivity to the physical tail law.

Every model at a snapshot uses the same European quotes, oracle, and terminal
grid. No realised future return enters fitting, support selection or policies.
Modified likelihood variants refit mu, omega, alpha, beta at baseline-fitted nu;
they do not re-estimate nu or the externally specified truncation/tempering level.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp, roots_legendre, stdtrit, ndtri, gammaln
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.integrate import cumulative_trapezoid
from scipy.stats import wasserstein_distance
from arch import arch_model
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .pq_engine import Garch, fit_garch, simulate_terminal, discretize, synth_quotes, project, kl
from .synthetic import market, joint_scenarios, HORIZON, RF, TRADING_DAYS
from .policies import solve

@dataclass
class ConditionalLaw:
    nu: float
    tau: float=0.
    cut: float|None=None
    def __post_init__(self):
        if self.nu<=2 or self.tau<0 or (self.cut is None and self.tau<=0):
            raise ValueError("Modified law requires nu>2 and finite truncation or positive tempering")
        lim=self.cut if self.cut is not None else max(40.,np.sqrt(45/self.tau))
        nodes,weights=roots_legendre(256)
        x=nodes*lim
        lw=np.log(weights*lim)+self.raw_logpdf(x)
        self.log_z=logsumexp(lw)
        self.sd=np.sqrt(np.exp(logsumexp(lw+np.log(x*x))-self.log_z))
        grid=np.linspace(-lim,lim,32769)
        density=np.exp(self.raw_logpdf(grid)-self.log_z)
        cdf=np.r_[0.,cumulative_trapezoid(density,grid)]
        cdf/=cdf[-1]
        keep=np.r_[True,np.diff(cdf)>0]
        self.x=grid[keep]/self.sd
        self.cdf=cdf[keep]
    def raw_logpdf(self,x):
        nu=self.nu
        # Raw t already standardized to unit variance before modification.
        return (gammaln((nu+1)/2)-gammaln(nu/2)-.5*np.log((nu-2)*np.pi)
                -((nu+1)/2)*np.log1p(x*x/(nu-2))-self.tau*x*x)
    def logpdf(self,z):
        raw=z*self.sd
        lp=self.raw_logpdf(raw)-self.log_z+np.log(self.sd)
        if self.cut is not None:
            lp=np.where(np.abs(raw)<=self.cut+1e-10,lp,-np.inf)
        return lp
    def inverse(self,u):
        return np.interp(u,self.cdf,self.x)

@dataclass
class VolModel:
    mu: float
    omega: float
    alpha: float
    beta: float
    next_var: float
    nu: float|None
    leverage: float=0.
    law: ConditionalLaw|None=None
    fit_success: bool=True
    likelihood: float=np.nan

def from_garch(g,law=None):
    return VolModel(g.mu,g.omega,g.alpha,g.beta,g.next_var,g.nu,law=law)

def arch_fitted(history,gaussian=False,gjr=False):
    mod=arch_model(np.asarray(history)*100,mean="Constant",vol="GARCH",
                   p=1,o=int(gjr),q=1,dist="Normal" if gaussian else "StudentsT",rescale=False)
    r=mod.fit(disp="off")
    if r.convergence_flag:
        raise RuntimeError("ARCH fitting failed")
    a=r.params
    e=r.resid[-1]
    gamma=float(a["gamma[1]"]) if gjr else 0.
    h=float(a["omega"]+(a["alpha[1]"]+gamma*(e<0))*e*e+a["beta[1]"]*r.conditional_volatility[-1]**2)
    return VolModel(float(a["mu"])/100,float(a["omega"])/10000,float(a["alpha[1]"]),
              float(a["beta[1]"]),h/10000,None if gaussian else float(a["nu"]),gamma,
              likelihood=float(r.loglikelihood))

def modified_fit(history,base,law):
    """Conditional MLE re-estimation at fixed nu and law hyperparameters.

    Percent returns; deterministic initial variance (sample variance).
    Truncated likelihood explicitly imposes innovation support constraints.
    """
    y=np.asarray(history)*100
    init_var=max(np.var(y),1e-6)
    def conditional(x):
        mu,om,a,b=x[0],np.exp(x[1]),x[2],x[3]
        e=y-mu
        h=np.r_[init_var,lfilter([1.],[1.,-b],om+a*e[:-1]**2,zi=[b*init_var])[0]]
        z=e/np.sqrt(h)
        return e,h,z
    x=np.array([base.mu*100,np.log(max(base.omega*1e4,1e-8)),base.alpha,base.beta])
    if x[2]+x[3]>.994:
        x[2:]*=.994/(x[2]+x[3])
    # Starting intercept inflation makes truncated hard support constraints
    # feasible except for first sample, which is separately checked.
    if law.cut is not None:
        for _ in range(20):
            _,_,z=conditional(x)
            if np.max(np.abs(z*law.sd))<=law.cut: break
            x[1]=min(x[1]+.3,4)
    def fun(x):
        _,h,z=conditional(x)
        lp=law.raw_logpdf(z*law.sd)-law.log_z+np.log(law.sd)-.5*np.log(h)
        return float(-np.mean(lp))
    cons=[{"type":"ineq","fun":lambda x:.999-x[2]-x[3]}]
    if law.cut is not None:
        cons.append({"type":"ineq","fun":lambda x:law.cut**2-(conditional(x)[2]*law.sd)**2})
    r=minimize(fun,x,method="SLSQP",bounds=[(-5,5),(-20,4),(0,.995),(0,.995)],
               constraints=cons,options={"maxiter":180,"ftol":1e-10})
    e,h,z=conditional(r.x)
    valid=bool(r.success and r.x[2]+r.x[3]<=.99901 and
          (law.cut is None or np.max(abs(z*law.sd))<=law.cut+1e-6))
    if not valid:
        raise RuntimeError("Modified likelihood fit infeasible: "+str(r.message))
    mu,om,a,b=r.x[0],np.exp(r.x[1]),r.x[2],r.x[3]
    return VolModel(mu/100,om/1e4,a,b,(om+a*e[-1]**2+b*h[-1])/1e4,base.nu,
                    law=law,fit_success=valid,likelihood=-r.fun*len(y))

def simulate(model,uniforms):
    variance=np.full(uniforms.shape[1],model.next_var)
    logs=np.zeros_like(variance)
    if model.law is not None:
        z=model.law.inverse(uniforms)
    elif model.nu is None:
        z=ndtri(uniforms)
    else:
        z=stdtrit(model.nu,uniforms)*np.sqrt((model.nu-2)/model.nu)
    for k in range(len(uniforms)):
        eps=np.sqrt(variance)*z[k]
        logs+=model.mu+eps
        variance=np.maximum(model.omega+(model.alpha+model.leverage*(eps<0))*eps**2+model.beta*variance,1e-14)
    return logs

def js(p,q):
    m=(p+q)/2
    return (kl(p,m)+kl(q,m))/2

NAMES=["Gaussian_fitted","StudentT_terminal","Truncated_t_approx","Tempered_t_approx",
       "Truncated_t_refit_fixed_nu","Tempered_t_refit_fixed_nu","GJR_t_fitted"]

def model_set(history):
    errors={}
    base=fit_garch(history)
    laws={"Truncated":ConditionalLaw(base.nu,cut=5.),"Tempered":ConditionalLaw(base.nu,tau=.04)}
    models={"StudentT_terminal":from_garch(base),
            "Truncated_t_approx":from_garch(base,laws["Truncated"]),
            "Tempered_t_approx":from_garch(base,laws["Tempered"])}
    fits={"Gaussian_fitted":lambda:arch_fitted(history,gaussian=True),
          "GJR_t_fitted":lambda:arch_fitted(history,gjr=True),
          "Truncated_t_refit_fixed_nu":lambda:modified_fit(history,base,laws["Truncated"]),
          "Tempered_t_refit_fixed_nu":lambda:modified_fit(history,base,laws["Tempered"])}
    for name,fn in fits.items():
        try:
            models[name]=fn()
        except Exception as e:
            errors[name]=str(e)
    return models,errors

def forecast_stats(s,p,q,q_oracle,discount,realized):
    m=discount*q/p
    def quantile(q,mass):
        return s[min(np.searchsorted(np.cumsum(mass),q),len(s)-1)]-1
    tail=s<.95
    mn=p@s
    return dict(p_return_mean=mn-1,p_vol=np.sqrt(p@((s-mn)**2)),p_q05=quantile(.05,p),
             p_q01=quantile(.01,p),p_down=float(p[tail].sum()),q_down=float(q[tail].sum()),
             log_down_ratio=float(np.log(q[tail].sum()/p[tail].sum())),
             kernel_down_mean=float(discount*q[tail].sum()/p[tail].sum()),
             kernel_max=float(m.max()),kernel_ep=float(p@m),
             js=js(p,q),wasserstein=wasserstein_distance(s,s,u_weights=p,v_weights=q),
             oracle_q_js=js(q,q_oracle),
             q_oracle_l1=float(np.abs(q-q_oracle).sum()),
             realized_return=realized,
             q05_covered=bool(realized<quantile(.05,p)),
             q01_covered=bool(realized<quantile(.01,p)),
             squared_mean_error=float((realized-(mn-1))**2))

def run(output,seeds,dates,paths):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(dict(seeds=seeds,dates=dates,paths=paths,assets=3,horizon=HORIZON,rf=RF,cutoff=.001,states=301,innovation_cutoff=5.,tempering=.04),indent=2),encoding="utf-8")
    rows=[]; portfolio=[]; curves=[]
    discount=np.exp(-RF*HORIZON/TRADING_DAYS); forward=1/discount
    for seed in seeds:
        x,v,mu,omega,alpha,beta,nu,warmup=market(seed,max(dates)+1)
        for month in dates:
            t=warmup+month*HORIZON; history=x[t-warmup:t]
            future=np.expm1(x[t:t+HORIZON])
            marginal={name:[] for name in NAMES}
            for j in range(3):
                rng=np.random.default_rng(np.random.SeedSequence([seed,month,j,1601]))
                uniforms=np.clip(rng.random((HORIZON,paths)),1e-12,1-1e-12)
                models,errors=model_set(history[:,j])
                predictions={name:simulate(model,uniforms) for name,model in models.items()}
                oracle=Garch(mu[j],omega[j],alpha[j],beta[j],nu,v[t,j])
                truth=simulate_terminal(oracle,HORIZON,max(30000,paths),rng)
                baseline=predictions["StudentT_terminal"]
                lo,hi=np.quantile(baseline,[.001,.999]); ol,oh=np.quantile(truth,[.001,.999])
                bounds=(min(lo,ol,-.12),max(hi,oh,.12))
                s,p0,ret0=discretize(truth,.001,301,bounds)
                load=4.+2.*np.sin(month*.37+j+seed*.11)
                strikes,kinds,bid,ask,mid,q0=synth_quotes(s,p0,forward,discount,load,.04)
                realised=float(np.prod(1+future[:,j])-1)
                for name in NAMES:
                    row=dict(seed=seed,month=month,asset=j,model=name,oracle_retained_mass=ret0,
                             priors="fixed common terminal support",support_lo=bounds[0],support_hi=bounds[1],
                             realized_return=realised,fit_success=name in models,feasible=False)
                    if name not in models:
                        row["error"]=errors.get(name,"fit unavailable")
                        rows.append(row);continue
                    model=models[name]
                    _,p,retain=discretize(predictions[name],.001,301,bounds)
                    row.update(retained_mass=retain,nu=model.nu,mu=model.mu,omega=model.omega,
                               alpha=model.alpha,beta=model.beta,leverage=model.leverage,
                               log_likelihood=model.likelihood,law_cut=model.law.cut if model.law else np.nan,
                               law_tau=model.law.tau if model.law else np.nan,
                               innovation_sd_before_restandardization=model.law.sd if model.law else 1.)
                    try:
                        pr=project(s,p,strikes,kinds,bid,ask,forward,discount)
                        row.update(pr.diagnostics)
                        if pr.diagnostics["feasible"]:
                            row.update(forecast_stats(s,p,pr.q,q0,discount,realised))
                            marginal[name].append((s,p))
                            if seed==seeds[0] and month==dates[0] and j==0:
                                curves.extend(dict(model=name,state=state,p=pi,q=qi,kernel=mi,
                                              oracle_q=qo) for state,pi,qi,mi,qo in zip(s,p,pr.q,discount*pr.q/p,q0))
                    except Exception as e:
                        row["error"]=str(e)
                    rows.append(row)
            for name,margs in marginal.items():
                if len(margs)!=3: continue
                R,p=joint_scenarios(margs,history,np.random.default_rng(np.random.SeedSequence([seed,month,1602])))
                terminal=np.r_[np.prod(1+future,axis=0)-1,forward-1]
                for kind in ["crra","dro"]:
                    try:
                        w,d=solve(R,p,kind)
                        portfolio.append(dict(seed=seed,month=month,model=name,policy=kind,
                                  predicted_mean=p@(R@w),predicted_vol=np.sqrt(p@((R@w-p@(R@w))**2)),
                                  realized_21d_return=float(w@terminal),cash=w[-1],**{f"w{i}":v for i,v in enumerate(w)},**d))
                    except Exception as e:
                        portfolio.append(dict(seed=seed,month=month,model=name,policy=kind,error=str(e),success=False))
        print("Exp16 completed seed",seed,flush=True)
    df=pd.DataFrame(rows)
    port=pd.DataFrame(portfolio)
    df.to_csv(out/"tail_model_comparison.csv",index=False)
    port.to_csv(out/"snapshot_portfolio.csv",index=False)
    pd.DataFrame(curves).to_csv(out/"example_density.csv",index=False)
    valid=df[df.feasible]
    summary=valid.groupby("model")[["kl","js","wasserstein","oracle_q_js","q_oracle_l1","p_vol","p_down",
                   "q_down","log_down_ratio","retained_mass","q05_covered","q01_covered","squared_mean_error"]].mean()
    summary["n_fit"]=df.groupby("model").fit_success.sum()
    summary["n_total"]=df.groupby("model").size()
    summary["n_feasible"]=valid.groupby("model").size()
    summary.to_csv(out/"model_summary.csv")
    if not port.empty:
        port.groupby(["model","policy"])[["predicted_mean","predicted_vol","realized_21d_return","cash"]].agg(["mean","std","count"]).to_csv(out/"portfolio_summary.csv")
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for field,a,title in zip(["kl","oracle_q_js","p_vol"],ax,["KL(Q||P)","JS(Q, oracle Q)","Forecast 21d volatility"]):
        data=[valid[valid.model==name][field] for name in NAMES]
        a.boxplot(data,tick_labels=[n.replace("_"," ") for n in NAMES],showfliers=False)
        a.tick_params(axis="x",labelrotation=65);a.set_title(title)
    fig.tight_layout();fig.savefig(out/"tail_model_sensitivity.png",dpi=160);plt.close(fig)
    cd=pd.DataFrame(curves)
    if not cd.empty:
        fig,ax=plt.subplots(1,3,figsize=(14,4))
        for name,g in cd.groupby("model"):
            ax[0].plot(g.state,g.p/np.gradient(g.state),label=name)
            ax[1].plot(g.state,g.q/np.gradient(g.state),label=name)
            ax[2].plot(g.state,g.kernel,label=name)
        ax[0].set_title("P density");ax[1].set_title("Q density");ax[2].set_title("Pricing kernel")
        ax[2].set_yscale("log");ax[0].legend(fontsize=6)
        for a in ax:a.set_xlabel("Terminal price/spot");a.set_xlim(.75,1.25)
        fig.tight_layout();fig.savefig(out/"example_density.png",dpi=160);plt.close(fig)
    counts=len(df); passing=int(df.feasible.sum())
    (out/"report.md").write_text(f"""# Exp16: Tail-model robustness (synthetic)
Seeds {seeds}; pre-specified months {dates}; 3 assets; {paths} paths per model.
{passing}/{counts} model/snapshot calibrations feasible; failed fits retained in CSV.
Same quotes and grid per snapshot, common random uniforms. Fit only trailing 756 days.
Gaussian and GJR-t fitted with ARCH. StudentT_terminal uses standard t innovations
and conditions on finite terminal support. Truncated_t_approx (raw standardized t
cut at +/-5) and Tempered_t_approx (density multiplied by exp(-.04*z^2)) both
renormalize and rescale innovations to zero mean/unit variance while reusing
baseline GARCH parameters. Refits separately maximize modified innovation
likelihood, holding baseline nu and the law hyperparameters fixed; finite
terminal support is still shared to avoid conflating changed innovations with
changed terminal support. Approximation and refit are not equivalent.
The tempered law is numerically integrated on a range whose omitted exponential
weight is negligible. Re-standardized truncated/tempered innovations have finite
exponential moments at fixed variance; finite-horizon GARCH mixtures still
require careful moment analysis. No untruncated expected-price claim is made.
Q is a pricing measure; marginal KL is not forecast error. Oracle is available
only in this synthetic exercise. Coverage of the prior 5%/1% quantile and
realized one-horizon diagnostic policies are descriptive; two snapshots per
seed are not continuous rebalancing or a market backtest. 
```
{summary.round(6).to_string()}
```
""",encoding="utf-8")
    print(summary.round(6).to_string(),flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--output",default="research_results_stage2/Exp16")
    a.add_argument("--seeds",type=int,nargs="+",default=[391,472,853,601,719,823,915,1013,1129,1283])
    a.add_argument("--dates",type=int,nargs="+",default=[0,24])
    a.add_argument("--paths",type=int,default=10000)
    args=a.parse_args()
    if min(args.dates)<0 or args.paths<1000 or len(set(args.seeds))!=len(args.seeds) or len(set(args.dates))!=len(args.dates):
        a.error("Invalid configuration")
    run(args.output,args.seeds,args.dates,args.paths)
if __name__=="__main__":main()



