"""Research-only long-only portfolio policies. No broker or order code."""
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import logsumexp

def bounded_weights(n):
    # n risky assets (last asset is cash), cap each risky asset at 45%.
    return [(0.,.45)]*(n-1)+[(0.,1.)]

def solve(R, p, kind, gamma=4., radius=.03, mu=None, asset_penalty=None):
    """R: simple returns; each row a joint P scenario. CRRA loss dimensionless.
    All policies maximize the specified utility with same constraints.
    """
    R=np.asarray(R)
    p=np.asarray(p)
    n=R.shape[1]
    mean=p@R
    centered=R-mean
    cov=(centered*p[:,None]).T@centered
    logp=np.log(p)
    init=np.full(n,1/n)
    penalty=np.zeros(n) if asset_penalty is None else np.asarray(asset_penalty)
    def loss(w):
        wealth=1+R@w
        if np.min(wealth)<=0:
            raise ValueError("Nonpositive terminal wealth")
        # negative utility, normalized to zero at W=1
        if abs(gamma-1)<1e-8:
            return -np.log(wealth), -(R/wealth[:,None])
        return np.expm1((1-gamma)*np.log(wealth))/(gamma-1), -R*wealth[:,None]**(-gamma)
    if kind=="dro" and radius<=1e-10:
        kind="crra"
    def objective(x):
        w=x[:n]
        if kind=="mv":
            m=mean if mu is None else mu
            return .5*gamma*w@cov@w-m@w+penalty@w, gamma*cov@w-m+penalty
        if kind=="entropic":
            l=-R@w
            z=logp+gamma*l
            z0=logsumexp(z)
            return float(z0/gamma+penalty@w), -np.exp(z-z0)@R+penalty
        l,dl=loss(w)
        if kind=="crra":
            return float(p@l+penalty@w), p@dl+penalty
        if kind=="dro":
            eta=x[-1]
            z=logp+l/eta
            z0=logsumexp(z)
            adversary=np.exp(z-z0)
            return float(eta*(z0+radius)+penalty@w), np.r_[adversary@dl+penalty, z0+radius-adversary@l/eta]
        raise ValueError(kind)
    is_dro=kind=="dro"
    x0=np.r_[init,.1] if is_dro else init
    bounds=bounded_weights(n)+([(1e-6,100.)] if is_dro else [])
    g=np.r_[np.ones(n),0.] if is_dro else np.ones(n)
    res=minimize(objective,x0,jac=True,method="SLSQP",bounds=bounds,
                 constraints=[{"type":"eq","fun":lambda x:g@x-1,"jac":lambda x:g}],
                 options={"ftol":1e-10,"maxiter":350})
    if not res.success or abs(g@res.x-1)>1e-6 or not np.isfinite(res.fun):
        raise RuntimeError(f"{kind} optimizer: {res.message}")
    w=np.maximum(res.x[:n],0); w/=w.sum()
    diag=dict(iterations=int(res.nit),objective=float(res.fun),success=bool(res.success))
    if is_dro:
        l,_=loss(w)
        eta=res.x[-1]
        # Recover a radius-feasible worst-case distribution independently of the
        # optimizer's eta floor. Near cash the loss is essentially constant.
        shifted=l-l.max()
        scale=max(np.ptp(l),1e-15)
        zscore=shifted/scale
        def adversary(t):
            z=logp+t*zscore
            loga=z-logsumexp(z)
            a=np.exp(loga)
            return a,float(a@(loga-logp))
        if np.ptp(l)<1e-13:
            a,k=p,0.
        else:
            maxmask=zscore>=-1e-13
            saturation=-np.log(p[maxmask].sum())
            if radius>=saturation:
                a=np.where(maxmask,p/p[maxmask].sum(),0.)
                k=float(saturation)
            else:
                hi=1.
                while adversary(hi)[1]<radius and hi<1e12: hi*=2
                t=brentq(lambda t:adversary(t)[1]-radius,0.,hi,xtol=1e-12)
                a,k=adversary(t)
        diag.update(eta=float(eta),adversary_kl=k,radius=float(radius),
                    worst_loss=float(a@l),dual_bound=float(res.fun-penalty@w))
    return w,diag

def targets(R,p,signals,gamma=4.,fixed_radius=.03,only=None):
    """Predeclared policies; dynamic constants are hypotheses, not tuned optima."""
    k=np.array([x["kl"] for x in signals])
    ratios=np.array([x["down_ratio"] for x in signals])
    tail=np.array([x["kl_down_contribution"] for x in signals])
    avg=float(np.mean(k)); avg_tail=float(np.mean(tail))
    dyn_gamma=gamma*(1+min(3.,10*avg))
    tail_gamma=gamma*(1+min(3.,10*avg_tail))
    # A marginal KL average is a signal for radius, not joint KL itself.
    radius=float(np.clip(.01+avg*.5,.01,.15))
    prem=np.r_[[x["p_mean"]-x["q_mean"] for x in signals],0.]
    base_mu=p@R
    cash=base_mu[-1]
    # In dividend-free synthetic data P-Q equals P excess return when exact forward.
    out={}
    specs=[
        ("Exp01_MV","mv",gamma,.03,None,None),
        ("Exp02_CRRA","crra",gamma,.03,None,None),
        ("Exp03_Entropic","entropic",gamma,.03,None,None),
        ("Exp04_PQ","mv",gamma,.03,prem+cash,None),
        ("Exp05_KernelDefensive","crra",gamma,.03,None,np.r_[.015*np.maximum(np.log(ratios),0),0.]),
        ("Exp05_KernelReward","crra",gamma,.03,None,np.r_[-.015*np.maximum(np.log(ratios),0),0.]),
        ("Exp06_KL","crra",dyn_gamma,.03,None,None),
        ("Exp06_TailKL","crra",tail_gamma,.03,None,None),
        ("Exp07_DRO","dro",gamma,fixed_radius,None,None),
        ("Exp08_DynamicDRO","dro",gamma,radius,None,None)]
    for key,kind,g,rad,mu,pen in specs:
        if only is not None and not key.startswith(only) and not (only=="Exp09" and key=="Exp08_DynamicDRO"): continue
        w,diag=solve(R,p,kind,g,rad,mu,pen)
        diag.update(gamma=float(g),mean_marginal_kl=avg,mean_tail_kl=avg_tail)
        out[key]=(w,diag)
    for key in ("Exp09_FixedPartial","Exp09_DynamicPartial"):
        if only not in (None,"Exp09"): continue
        w,diag=out["Exp08_DynamicDRO"]
        out[key]=(w.copy(),dict(diag,adjustment=.5 if key=="Exp09_FixedPartial" else float(np.clip(.7/(1+10*avg),.15,.7))))
    return {k:v for k,v in out.items() if only is None or k.startswith(only)}



