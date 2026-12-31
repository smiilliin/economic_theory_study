"""Stage5 convex weight entropy and proximal allocation; no network or broker I/O.
Fee penalty = first-order fee*L1; execution separately charges exact costs.
All penalties use normalized terminal CRRA utility units. Denominator smoothing
never changes original current/reference holdings. SGOV is last, cap 30% risky.
"""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize,minimize_scalar,brentq
from scipy.special import xlogy
from .stage3_portfolio import validate,validate_current

KINDS=("reference","temporal","double","l1","l2","partial","cost_only")
EXPERIMENTS={"reference":"A12","temporal":"A13","double":"A14","l1":"A15","l2":"A16",
             "partial":"FixedPartial","cost_only":"CostOnly"}

def smooth_denominator(w,floor=1e-6):
    """Additive positive pseudomass, normalized; no mutation."""
    if not 0<floor<1:raise ValueError("KL denominator floor must be in (0,1)")
    w=np.asarray(w,float)
    if np.any(w<0) or not np.all(np.isfinite(w)) or not np.isclose(w.sum(),1.,atol=1e-8,rtol=0):
        raise ValueError("denominator must be simplex")
    a=w+floor
    return a/a.sum()

def coefficients(kind,alpha,beta,fee):
    if kind not in KINDS:raise ValueError(f"unknown kind {kind}")
    if not np.isfinite([alpha,beta,fee]).all() or alpha<0 or beta<0 or not 0<=fee<.1:
        raise ValueError("invalid alpha/beta/fee")
    return (alpha if kind in ("reference","double") else 0.,
            beta if kind in ("temporal","double") else 0.,
            beta if kind=="l1" else 0.,beta if kind=="l2" else 0.,fee)

def crra_value_grad(R,p,w,gamma=4.):
    z=R@w;wealth=1+z
    if np.any(wealth<=0):raise ValueError("nonpositive terminal wealth")
    ell=np.log1p(z)
    value=-ell if abs(gamma-1)<1e-9 else np.expm1((1-gamma)*ell)/(gamma-1)
    return float(p@value),-R.T@(p*wealth**(-gamma))

def _kl(w,b):
    return float(np.sum(xlogy(w,w)-w*np.log(b)))

def _smooth(R,p,w,old,b,t,a1,a2,l2,gamma):
    value,grad=crra_value_grad(R,p,w,gamma)
    if a1:
        value+=a1*_kl(w,b);grad+=a1*(np.log(np.maximum(w,1e-300))-np.log(b)+1)
    if a2:
        value+=a2*_kl(w,t);grad+=a2*(np.log(np.maximum(w,1e-300))-np.log(t)+1)
    if l2:
        diff=w-old;value+=.5*l2*float(diff@diff);grad+=l2*diff
    return value,grad

def objective(x,R,p,current,reference,kind,alpha=.01,beta=.01,fee=.001,floor=1e-6,gamma=4.):
    """Original unscaled objective and analytic Jacobian, for finite differences.
    x=w or x=[w,z] with z_i>=|w_i-current_i| when combined L1 coefficient >0.
    """
    R,p=np.asarray(R,float),np.asarray(p,float)
    n=R.shape[1];old=np.asarray(current,float);ref=np.asarray(reference,float)
    a1,a2,l1,l2,c=coefficients(kind,alpha,beta,fee)
    b=smooth_denominator(ref,floor);t=smooth_denominator(old,floor)
    w=np.asarray(x,float)[:n];v,g=_smooth(R,p,w,old,b,t,a1,a2,l2,gamma)
    c1=l1+c
    if c1:
        if len(x)!=2*n:raise ValueError("L1 epigraph expected")
        v+=c1*np.sum(x[n:]);g=np.r_[g,np.full(n,c1)]
    elif len(x)!=n:raise ValueError("unexpected epigraph")
    return v,g

def capped_projection(w,cap=.30):
    """Euclidean projection on capped simplex (SGOV last)."""
    w=np.asarray(w,float);hi=np.r_[np.full(len(w)-1,cap),1.]
    lo=float(np.min(w-hi))-1.;up=float(np.max(w))+1.
    for _ in range(64):
        m=(lo+up)/2
        if np.clip(w-m,0,hi).sum()>1:lo=m
        else:up=m
    out=np.clip(w-(lo+up)/2,0,hi);err=1-out.sum()
    j=int(np.argmax(hi-out) if err>=0 else np.argmax(out));out[j]+=err
    return out

def _linearized_gap(w,g,old,c,hi,lo):
    """Convex certificate via min_v g·v+c||v-old||1 on capped simplex.
    Fill piecewise-linear slope segments; objective gap bounds suboptimality.
    """
    v=np.asarray(lo,float).copy();remaining=1-float(v.sum());segments=[]
    for i in range(len(w)):
        kink=float(np.clip(old[i],lo[i],hi[i]))
        segments.append((g[i]-c,kink-lo[i],i));segments.append((g[i]+c,hi[i]-kink,i))
    for _,size,i in sorted(segments,key=lambda row:row[0]):
        take=min(remaining,size)
        if take>0:v[i]+=take;remaining-=take
        if remaining<=1e-14:break
    if remaining>1e-8:raise RuntimeError("linearized oracle infeasible")
    val=lambda a:float(g@a+c*np.abs(a-old).sum())
    return max(0.,val(w)-val(v))

def kkt_diagnostics(w,smooth_grad,old,l1coef,cap=.30,numerical_lower=0.,active_tol=1e-7):
    """Interval subgradient stationarity with box/simplex constraints.
    L1 kink derivative interval [g-c,g+c]. Interior weights common dual
    t=-lambda must lie in interval; lower active permits t<=upper derivative,
    upper active permits t>=lower derivative. Minimax intersection violation.
    """
    w=np.asarray(w,float);g=np.asarray(smooth_grad,float);old=np.asarray(old,float)
    hi=np.r_[np.full(len(w)-1,cap),1.];lo=np.full(len(w),numerical_lower)
    delta=w-old
    gl=g+l1coef*np.where(delta>active_tol,1.,-1.)
    gu=g+l1coef*np.where(delta<-active_tol,-1.,1.)
    low_active=w<=lo+active_tol;high_active=w>=hi-active_tol
    L=float(np.where(low_active,-np.inf,gl).max())
    U=float(np.where(high_active,np.inf,gu).min())
    stationarity=max(0.,(L-U)/2) if np.isfinite(L) and np.isfinite(U) else 0.
    dual=(L+U)/2 if np.isfinite(L) and np.isfinite(U) else L if np.isfinite(L) else U if np.isfinite(U) else 0.
    primal=max(abs(w.sum()-1),float(np.max(lo-w)),float(np.max(w-hi)),0.)
    # True original lower bound zero, not numerical KL bound.
    gap=_linearized_gap(w,g,old,l1coef,hi,np.zeros(len(w)))
    return dict(kkt_stationarity=float(stationarity),kkt_primal=float(primal),
                kkt_residual=float(max(primal,stationarity)),kkt_simplex_dual=float(-dual),
                linearized_optimality_gap=float(gap),
                active_lower_count=int(low_active.sum()),active_upper_count=int(high_active.sum()))

def _initial_weights(old,ref,cap,lower):
    a=capped_projection((old+ref)/2,cap)
    if lower:
        interior=np.r_[np.full(len(a)-1,min(cap*.5,1/len(a))),0.]
        interior[-1]=1-interior[:-1].sum();a=(1-1e-6)*a+1e-6*interior
    return a

def _kl_polish(R,p,w,old,b,t,a1,a2,c1,gamma,cap,lower,maxiter=250):
    """Log-coordinate separable minimizer of tangent utility + exact KL + L1.
    Composite conditional-gradient polishing handles tiny optimal weights
    missed by objective-based SLSQP termination. Full objective monotone,
    line search bounded; independent convex gap remains acceptance test.
    """
    A=a1+a2;hi=np.r_[np.full(len(w)-1,cap),1.]
    if A<=0:raise RuntimeError("KL polish requires positive regularization")
    logbase=(a1*np.log(b)+a2*np.log(t))/A
    w=np.maximum(w,lower);w=w/w.sum()
    def value(v):
        val,_=_smooth(R,p,v,old,b,t,a1,a2,0.,gamma)
        return val+c1*np.abs(v-old).sum()
    def candidate(g,lam):
        z=logbase-1-(g+lam)/A
        below=np.exp(np.clip(z+c1/A,-745,50))
        above=np.exp(np.clip(z-c1/A,-745,50))
        x=np.where(below<old,below,np.where(above>old,above,old))
        return np.clip(x,lower,hi)
    prev=value(w)
    for k in range(maxiter):
        _,baseg=crra_value_grad(R,p,w,gamma)
        margin=max(1.,100*A+c1)
        low=-float(np.max(baseg))-margin;high=-float(np.min(baseg))+margin
        while candidate(baseg,low).sum()<1:low-=margin;margin*=2
        while candidate(baseg,high).sum()>1:high+=margin;margin*=2
        lam=brentq(lambda l:candidate(baseg,l).sum()-1,low,high,xtol=1e-14)
        v=candidate(baseg,lam);v/=v.sum()
        # Full replacement often corrects log-small coordinates exactly.
        vval=value(v)
        if vval<=prev+1e-14:
            w=v;prev=vval
        else:
            res=minimize_scalar(lambda s:value(w+s*(v-w)),bounds=(0.,1.),method="bounded",options={"xatol":1e-10})
            if res.fun<=prev+1e-14:w=w+float(res.x)*(v-w);prev=float(res.fun)
        _,g=_smooth(R,p,w,old,b,t,a1,a2,0.,gamma)
        diag=kkt_diagnostics(w,g,old,c1,cap,lower)
        if diag["linearized_optimality_gap"]<=1e-6 and diag["kkt_primal"]<=1e-7:
            return w,diag,k+1
    return w,diag,maxiter


def allocate(R,p,current,reference,kind,alpha=.01,beta=.01,fee=.001,floor=1e-6,gamma=4.,*,cap=.30,eta=None):
    """Return weights and numerical diagnostics. Kinds reference/temporal/double
    use alpha KL(w||reference), beta KL(w||current), or both; l1=beta*L1;
    l2=beta/2*L2 squared; cost_only=fee*L1; partial=eta mix toward pure CRRA
    target (eta keyword or alpha if omitted). Cap=1 is explicit sensitivity only.
    """
    tic=perf_counter();R,p=validate(R,p);n=R.shape[1]
    old=validate_current(current,n);ref=validate_current(reference,n)
    if not 0<cap<=1 or not gamma>0 or not np.isfinite(gamma):raise ValueError("invalid cap/gamma")
    a1,a2,l1,l2,c=coefficients(kind,alpha,beta,fee)
    b=smooth_denominator(ref,floor);t=smooth_denominator(old,floor)
    hi=np.r_[np.full(n-1,cap),1.]
    # At least one KL penalty => mathematical optimum strictly positive.
    # Numerical 1e-12 bound avoids singular derivative; original holdings unchanged.
    lower=min(1e-12,cap*.01,1/(10*n)) if a1 or a2 else 0.
    if kind=="partial":
        adjustment=float(alpha if eta is None else eta)
        if not 0<=adjustment<=1:raise ValueError("eta must lie in [0,1]")
        raw,base=allocate(R,p,old,ref,"cost_only",alpha=0.,beta=0.,fee=0.,floor=floor,gamma=gamma,cap=cap)
        blend=old+adjustment*(raw-old)
        w=capped_projection(blend,cap) if np.any(blend[:-1]>cap+1e-12) else blend.copy()
        status=dict(success=True,iterations=base["iterations"],solver="partial_rule",kkt_applicable=False,
                    kkt_residual=np.nan,kkt_primal=float(max(abs(w.sum()-1),float(np.max(-w)),float(np.max(w-hi)),0.)),
                    kkt_stationarity=np.nan,linearized_optimality_gap=np.nan,raw_target_kkt_residual=base["kkt_residual"],
                    adjustment_eta=adjustment,forced_cap_projection=bool(np.any(blend[:-1]>cap+1e-12)))
    else:
        w0=_initial_weights(old,ref,cap,lower);c1=l1+c;has_l1=c1>0
        x0=np.r_[w0,np.abs(w0-old)] if has_l1 else w0
        bounds=list(zip(np.full(n,lower),hi))+([(0.,1.)]*n if has_l1 else [])
        eq=np.r_[np.ones(n),np.zeros(n)] if has_l1 else np.ones(n)
        const=[dict(type="eq",fun=lambda x:eq@x-1,jac=lambda x:eq)]
        if has_l1:
            A=np.block([[-np.eye(n),np.eye(n)],[np.eye(n),np.eye(n)]]);bb=np.r_[old,-old]
            const.append(dict(type="ineq",fun=lambda x:A@x+bb,jac=lambda x:A))
        def fun(x):
            v,g=_smooth(R,p,x[:n],old,b,t,a1,a2,l2,gamma)
            if has_l1:v+=c1*x[n:].sum();g=np.r_[g,np.full(n,c1)]
            return v,g
        # Avoid premature SLSQP success on small monthly objective gradient.
        scale=float(np.clip(1/max(np.max(abs(fun(x0)[1])),1e-6),1.,1000.))
        def scaled(x):
            val,jac=fun(x);return val*scale,jac*scale
        res=minimize(scaled,x0,jac=True,method="SLSQP",bounds=bounds,constraints=const,
                     options=dict(ftol=1e-11,maxiter=400))
        w=np.asarray(res.x[:n],float)
        eqerr=abs(w.sum()-1);ineqerr=max(0.,float(-np.min(A@res.x+bb))) if has_l1 else 0.
        feasible=bool(eqerr<=1e-7 and ineqerr<=1e-7 and np.all(w>=-1e-8) and np.all(w<=hi+1e-8))
        if not feasible and not (a1 or a2):
            raise RuntimeError(f"{kind} optimizer failed: {res.message}; eq {eqerr}; ineq {ineqerr}")
        w=np.maximum(w,0.) if feasible else w0.copy();w/=w.sum()
        _,g=_smooth(R,p,w,old,b,t,a1,a2,l2,gamma)
        kkt=kkt_diagnostics(w,g,old,c1,cap,lower)
        polished=0;method="SLSQP"
        ep_slack=float(np.max(np.abs(res.x[n:]-np.abs(w-old)))) if has_l1 else 0.
        if (a1 or a2) and (not res.success or not feasible or kkt["linearized_optimality_gap"]>1e-5):
            w,kkt,polished=_kl_polish(R,p,w,old,b,t,a1,a2,c1,gamma,cap,lower)
            method="SLSQP+KL_polish";ineqerr=0.;ep_slack=0.
        elif not res.success:
            raise RuntimeError(f"{kind} optimizer failed: {res.message}")
        status=dict(success=True,iterations=int(res.nit)+polished,solver=method,solver_message=str(res.message),
                    polish_iterations=polished,kkt_applicable=True,objective_scale=scale,epigraph_error=ineqerr,
                    epigraph_slack=ep_slack,**kkt)
        status["numerically_certified"]=bool(kkt["linearized_optimality_gap"]<=1e-5 and kkt["kkt_primal"]<=1e-7)
        if not status["numerically_certified"]:raise RuntimeError(f"{kind} optimizer KKT/gap failed: {kkt}")
    loss,_=crra_value_grad(R,p,w,gamma)
    kl_b=_kl(w,b);kl_t=_kl(w,t);turnover=float(np.abs(w-old).sum());l2s=float(np.sum((w-old)**2))
    status.update(kind=kind,policy=EXPERIMENTS[kind],alpha=float(alpha),beta=float(beta),fee=float(fee),
                  floor=float(floor),gamma=float(gamma),cap=float(cap),numerical_lower_bound=float(lower),
                  expected_utility=-loss,negative_utility=loss,kl_reference=kl_b,kl_current=kl_t,
                  reference_penalty=float(a1*kl_b),temporal_penalty=float(a2*kl_t),
                  proximal_l1_penalty=float(l1*turnover),proximal_l2_penalty=float(.5*l2*l2s),
                  cost_penalty=float(c*turnover),turnover_l1=turnover,weight_change_l2=float(np.sqrt(l2s)),
                  shannon_entropy=float(-np.sum(xlogy(w,w))),weight_concentration=float(w@w),
                  risky_exposure=float(w[:-1].sum()),cash_exposure=float(w[-1]),
                  reference_zero_count=int(np.count_nonzero(ref==0)),current_zero_count=int(np.count_nonzero(old==0)),
                  active_risky_caps=int(np.count_nonzero(np.abs(w[:-1]-cap)<1e-7)),
                  objective=float(loss+a1*kl_b+a2*kl_t+l1*turnover+.5*l2*l2s+c*turnover),
                  runtime_seconds=float(perf_counter()-tic))
    return w,status


