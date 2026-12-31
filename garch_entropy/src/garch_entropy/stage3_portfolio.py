"""Stage3 portfolio policy and prospective evaluation (research only).

SGOV must be last and is a traded ETF sleeve, not risk-free by assumption.
R holds terminal simple TOTAL returns, including SGOV. Targets are long only,
risky assets <=30%, sum 1. No broker, account access, or live execution.
A calibrated Q is never fabricated. No option information => M00..M05 only.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize,brentq
from scipy.special import logsumexp

CAP=.30
GAMMA=4.
RADIUS=.03
FEES=(0.,.0005,.001,.003)
NAMES={"M00":"EqualWeight","M01":"MeanVariance","M02":"VolatilityTarget",
       "M03":"P_CRRA","M04":"P_Entropic","M05":"FixedDRO","M06":"RawKLDRO",
       "M07":"CoarseKLDRO","M08":"MacroMicroDRO","M09":"MacroKernelReward",
       "M10":"GeometricCRRA","M11":"GeometricEntropic","M12":"MacroFusionCRRA",
       "M13":"ArithmeticCRRA","M14":"DynamicFusionCRRA"}

def validate(R,p,tickers=None):
    R,p=np.asarray(R,float),np.asarray(p,float)
    if R.ndim!=2 or p.shape!=(len(R),) or R.shape[1]<2 or not np.isfinite(R).all() or np.any(R<=-1):
        raise ValueError("finite joint simple returns > -1, with SGOV, required")
    if np.any(p<0) or not np.isfinite(p).all() or not np.isclose(p.sum(),1.,atol=1e-8,rtol=0):
        raise ValueError("invalid scenario probabilities")
    if tickers is not None and (len(tickers)!=R.shape[1] or len(set(tickers))!=len(tickers) or tickers[-1]!="SGOV"):
        raise ValueError("unique ticker order with SGOV last required")
    mask=p>0
    if not mask.any():raise ValueError("no positive probability")
    return R[mask],p[mask]/p[mask].sum()

def validate_current(w,n):
    w=np.asarray(w,float)
    if w.shape!=(n,) or not np.all(np.isfinite(w)) or np.any(w< -1e-10) or not np.isclose(w.sum(),1,atol=1e-8,rtol=0):
        raise ValueError("current weights must be nonnegative and sum to 1")
    return np.maximum(w,0)/np.maximum(w,0).sum()

def restore_cap(w):
    w=np.asarray(w,float).copy()
    risky=np.clip(w[:-1],0,CAP)
    if risky.sum()>1:risky/=risky.sum()
    return np.r_[risky,max(0.,1-risky.sum())]

def empirical_ew(n):
    w=np.full(n,1/n)
    return restore_cap(w)

def stats(R,p,w):
    z=R@w;m=p@z
    return float(m),float(np.sqrt(p@((z-m)**2)))

def trade(current,target,fee,*,charge_sgov=True):
    """Proportional commission by dollar bought or sold, self-financing.

    SGOV is a traded ETF; default charges SGOV as well. If scale*target
    is posttrade NAV-normalized dollar holdings, scale+fee*L1=1 exactly.
    """
    current=validate_current(current,len(target));target=validate_current(target,len(current))
    if not 0<=fee<.1:raise ValueError("invalid fee")
    end=None if charge_sgov else -1
    def f(scale):return scale+fee*np.abs(scale*target[:end]-current[:end]).sum()-1
    scale=brentq(f,0.,1.,xtol=1e-14) if fee else 1.
    turnover=float(np.abs(scale*target[:end]-current[:end]).sum())
    return float(scale),turnover

def crra_loss(R,w,gamma):
    wealth=1+R@w
    if np.any(wealth<=0):raise ValueError("nonpositive terminal wealth")
    if abs(gamma-1)<1e-8:return -np.log(wealth),-R/wealth[:,None]
    return np.expm1((1-gamma)*np.log(wealth))/(gamma-1),-R*wealth[:,None]**(-gamma)

def objective(x,R,p,kind,gamma=GAMMA,radius=RADIUS,bonus=None,fee=0.,anchor=None):
    """Convex utility/entropic/DRO objectives, with analytical Jacobian.
    L1 epigraph variables after weights (or after weights and DRO dual eta).
    Fee is a first-order penalty in unit-wealth utility units; exact simulated
    transaction cost is handled separately by trade().
    """
    n=R.shape[1];w=x[:n]
    b=np.zeros(n) if bonus is None else np.asarray(bonus,float)
    k=kind=="dro"
    if kind=="mv":
        mu=p@R;center=R-mu;cov=(center*p[:,None]).T@center
        value=.5*gamma*w@cov@w-mu@w;grad=gamma*cov@w-mu
    elif kind=="entropic":
        z=np.log(p)-gamma*(R@w);logz=logsumexp(z)
        value=logz/gamma;grad=-R.T@np.exp(z-logz)
    elif kind=="tracking":
        # For rule-based targets only: first-order 0.1 tracking penalty.
        delta=w-anchor;value=.5*.1*delta@delta;grad=.1*delta
    else:
        l,dl=crra_loss(R,w,gamma)
        if k:
            eta=x[n];z=np.log(p)+l/eta;lz=logsumexp(z);a=np.exp(z-lz)
            value=eta*(lz+radius);grad=np.r_[a@dl,lz+radius-a@l/eta]
        elif kind=="crra":
            value=p@l;grad=p@dl
        else:raise ValueError(kind)
    value=float(value-b@w);grad[:n]-=b
    if fee:
        t=x[n+int(k):];value+=fee*t.sum();grad=np.r_[grad,np.full(n,fee)]
    return value,grad

def adversary_feasible(loss,p,radius):
    """Recover feasible adversary independently from dual eta floor."""
    lp=np.log(p);shifted=loss-loss.max()
    if np.ptp(loss)<1e-12:return p,0.
    zscore=shifted/max(np.ptp(loss),1e-15)
    def measure(beta):
        z=lp+beta*zscore;la=z-logsumexp(z);a=np.exp(la)
        return a,float(a@(la-lp))
    mask=zscore>=-1e-13;saturation=-np.log(p[mask].sum())
    if radius>=saturation:return np.where(mask,p/p[mask].sum(),0.),float(saturation)
    hi=1.
    while measure(hi)[1]<radius and hi<1e12:hi*=2
    beta=brentq(lambda t:measure(t)[1]-radius,0.,hi,xtol=1e-12)
    return measure(beta)

def solve_target(R,p,kind,gamma=GAMMA,radius=RADIUS,bonus=None,current=None,fee=0.,anchor=None):
    R,p=validate(R,p);n=R.shape[1];is_dro=kind=="dro"
    if is_dro and radius<=1e-10:kind="crra";is_dro=False
    if gamma<=0 or radius<0 or not 0<=fee<.1:raise ValueError("invalid optimization parameters")
    if kind=="tracking":
        anchor=restore_cap(anchor);w0=anchor.copy()
    else:w0=empirical_ew(n)
    old=validate_current(current,n) if current is not None else np.r_[np.zeros(n-1),1.]
    x0=np.r_[w0,.1] if is_dro else w0
    bounds=[(0.,CAP)]*(n-1)+[(0.,1.)]+([(1e-6,100.)] if is_dro else [])
    if fee:
        x0=np.r_[x0,np.abs(w0-old)]
        bounds += [(0.,1.)]*n
    eq=np.zeros(len(x0));eq[:n]=1
    constraints=[{"type":"eq","fun":lambda x:eq@x-1,"jac":lambda x:eq}]
    if fee:
        A=np.zeros((2*n,len(x0)));offset=n+int(is_dro)
        for j in range(n):
            A[j,j]=-1;A[j,offset+j]=1
            A[n+j,j]=1;A[n+j,offset+j]=1
        bb=np.r_[old,-old]
        constraints.append({"type":"ineq","fun":lambda x:A@x+bb,"jac":lambda x:A})
    res=minimize(objective,x0,args=(R,p,kind,gamma,radius,bonus,fee,anchor),jac=True,
                 method="SLSQP",bounds=bounds,constraints=constraints,
                 options={"ftol":1e-11,"maxiter":400})
    if not res.success or abs(eq@res.x-1)>1e-7 or (fee and np.min(A@res.x+bb)<-1e-7):
        raise RuntimeError(f"{kind} solver failed: {res.message}")
    w=restore_cap(res.x[:n]);d=dict(success=True,iterations=int(res.nit),objective=float(res.fun),
               objective_kind=kind,fee_objective_approximation=bool(fee))
    if fee:d["epigraph_slack"]=float(np.max(np.abs(res.x[offset:]-np.abs(w-old))))
    if is_dro:
        l,_=crra_loss(R,w,gamma);a,ar=adversary_feasible(l,p,radius)
        worst=float(a@l)
        dual=float(res.fun+(0 if bonus is None else np.asarray(bonus)@w)-
                   (fee*np.abs(w-old).sum() if fee else 0.))
        d.update(radius=float(radius),adversary_kl=ar,worst_loss=worst,dual_bound=dual,duality_gap=dual-worst,eta=float(res.x[n]))
    return w,d

def volatility_match(R,p,target_vol,*,max_risky=1.):
    """Equal-weight risky sleeve + SGOV, match total ex-ante volatility.

    Variable SGOV return/correlation retained. Exact quadratic roots if
    feasible, else nearest feasible point; diagnostics distinguish clipping.
    """
    n=R.shape[1];u=np.r_[np.full(n-1,1/(n-1)),0.];cash=np.r_[np.zeros(n-1),1.]
    cap=min(max_risky,1.,CAP*(n-1))
    x=R@cash;y=R@(u-cash);x=x-p@x;y=y-p@y
    A=float(p@(y*y));B=float(2*p@(x*y));C=float(p@(x*x)-target_vol**2)
    candidates=[0.,cap]
    if A>1e-16:
        candidates.append(float(np.clip(-B/(2*A),0.,cap)))
        disc=B*B-4*A*C
        if disc>=0:
            candidates.extend([q for q in ((-B-np.sqrt(disc))/(2*A),(-B+np.sqrt(disc))/(2*A)) if 0<=q<=cap])
    elif abs(B)>1e-16:
        candidates.append(float(np.clip(-C/B,0.,cap)))
    q=min(candidates,key=lambda a:(abs(stats(R,p,cash+a*(u-cash))[1]-target_vol),a))
    w=cash+q*(u-cash);actual=stats(R,p,w)[1]
    return w,dict(vol_match_error=actual-target_vol,vol_match_feasible=abs(actual-target_vol)<1e-7,
                  requested_vol=float(target_vol),predicted_vol=actual)

def historic_percentile(value,history,key):
    """Only observations passed as already available before current snapshot."""
    previous=np.asarray([] if history is None else history.get(key,[]),float)
    previous=previous[np.isfinite(previous)]
    if len(previous)<12:return .5,False
    return float((np.sum(previous<value)+.5*np.sum(previous==value))/len(previous)),True

def dynamic_radius(value,history,key):
    pct,ready=historic_percentile(value,history,key)
    return float(RADIUS+.03*(pct-.5)),ready

def _signal_mean(signals,aliases):
    vals=[]
    for s in signals:
        v=next((s[k] for k in aliases if k in s),None)
        if v is None or not np.isfinite(v):return None
        vals.append(float(v))
    return float(np.mean(vals))

def macro_bonus(signals):
    scores=[]
    for s in signals:
        explicit=s.get("macro_kernel_reward")
        if explicit is not None and np.isfinite(explicit):
            scores.append(float(explicit));continue
        mp=s.get("macro_p");mq=s.get("macro_q")
        if mp is None or mq is None:return None
        a=np.asarray(mp,float);b=np.asarray(mq,float)
        if a.shape!=(5,) or b.shape!=(5,) or (a<0).any() or (b<0).any() or not np.isclose(a.sum(),1.) or not np.isclose(b.sum(),1.):return None
        r=np.clip((b[:2]+.001)/(a[:2]+.001),.25,4.)
        scores.append(float(np.maximum(np.log(1+.5*(r-1)),0)@np.array([.6,.4])))
    return np.r_[.015*np.asarray(scores),0.]

def portfolio_targets(R,p,*,tickers,signals=None,fused=None,current=None,fee=.001,adjustment="full",eta=.5,deadband=.015,history=None,horizon=21):
    """M00-M14 targets, with SGOV asset and conditional Q/fusion availability.

    current is a vector or mapping by policy id. The caller must supply
    historically available observations in history (no same-period future).
    adjustment: full, partial, deadband, cost_aware.
    Fused dict keys geometric/macro/arithmetic/dynamic each (R,p) same ticker order.
    """
    R,p=validate(R,p,tickers);n=len(tickers)
    if horizon<1 or not 0<=eta<=1 or deadband<0 or adjustment not in ("full","partial","deadband","cost_aware"):
        raise ValueError("bad adjustment/horizon")
    old_cash=np.r_[np.zeros(n-1),1.]
    def old(name):return validate_current(current.get(name,old_cash) if isinstance(current,dict) else (old_cash if current is None else current),n)
    f=fee if adjustment=="cost_aware" else 0.
    out={}
    eq=empirical_ew(n)
    vol,vd=volatility_match(R,p,.12*np.sqrt(horizon/252.))
    for name,w,d in (("M00",eq,{}),("M02",vol,vd)):
        if f:w,diag=solve_target(R,p,"tracking",current=old(name),fee=f,anchor=w);d=dict(d,**diag)
        out[name]=(w,dict(d,success=True))
    specs=[("M01",R,p,"mv",RADIUS,None,{}),("M03",R,p,"crra",RADIUS,None,{}),
           ("M04",R,p,"entropic",RADIUS,None,{}),("M05",R,p,"dro",RADIUS,None,{})]
    # No admissible Q => all option-related policies omitted, even if fused provided.
    have_q=(signals is not None and len(signals)==n-1 and all(isinstance(s,dict) and s.get("available",s.get("q_available",True)) is not False and s.get("kl",s.get("forward_kl")) is not None and np.isfinite(s.get("kl",s.get("forward_kl"))) for s in signals))
    if have_q:
        raw=_signal_mean(signals,("kl","forward_kl"))
        coarse=_signal_mean(signals,("cg_kl_quantile","cg_quantile_kl","quantile_cg_kl","cg_kl"))
        micro=_signal_mean(signals,("micro_kl","microscopic_kl"))
        for name,val,key in (("M06",raw,"raw_kl"),("M07",coarse,"cg_kl"),("M08",None if coarse is None or micro is None else .75*coarse+.25*micro,"macro_micro_kl")):
            if val is not None:
                rho,ready=dynamic_radius(val,history,key)
                specs.append((name,R,p,"dro",rho,None,dict(info_signal=val,info_radius_warmup=not ready)))
        b=macro_bonus(signals)
        if b is not None:specs.append(("M09",R,p,"crra",RADIUS,b,{}))
        fused=fused or {}
        for name,key,kind in (("M10","geometric","crra"),("M11","geometric","entropic"),
                              ("M12","macro","crra"),("M13","arithmetic","crra"),("M14","dynamic","crra")):
            if key not in fused or fused[key] is None:continue
            r,pr=validate(*fused[key],tickers=tickers)
            specs.append((name,r,pr,kind,RADIUS,None,dict(fusion_kind=key)))
    for name,r,pr,kind,rho,b,meta in specs:
        w,d=solve_target(r,pr,kind,radius=rho,bonus=b,current=old(name),fee=f)
        out[name]=(w,dict(d,**meta))
    result={}
    for name,(w,d) in sorted(out.items()):
        before=old(name)
        if adjustment=="partial":w=before+eta*(w-before)
        elif adjustment=="deadband":
            # Freeze small risky moves; SGOV is residual balancing sleeve.
            w=np.r_[np.where(abs(w[:-1]-before[:-1])<deadband,before[:-1],w[:-1]),0.]
        w=restore_cap(w)
        # Compare all risk measures under same base P.
        mean,vol=stats(R,p,w)
        scale,turn=trade(before,w,fee)
        result[name]=(w,dict(d,policy=NAMES[name],adjustment=adjustment,eta_adjustment=float(eta) if adjustment=="partial" else 1.,
                fee=float(fee),predicted_return_P=mean,predicted_vol_P=vol,annual_vol_P=vol*np.sqrt(252./horizon),
                risky_weight=float(w[:-1].sum()),cash_sgov_weight=float(w[-1]),turnover=turn,
                cost_fraction=1-scale,quote_status="Q_available" if have_q else "P_only_no_option_signal",hypothetical=True))
    return result

def exposure_matched(R,p,target):
    n=len(target);cash=np.r_[np.zeros(n-1),1.];u=np.r_[np.full(n-1,1/(n-1)),0.]
    risky=float(target[:-1].sum());w=restore_cap(cash+risky*(u-cash))
    vw,diag=volatility_match(R,p,stats(R,p,target)[1])
    return {"risk_weight_matched_EW":(w,{"risk_weight_match_error":float(w[:-1].sum()-risky)}),
            "predicted_vol_matched_EW":(vw,diag)}

def turnover_matched(before,target,fee,desired_turn):
    """EW movement limited to same trade turnover (or nearest feasible).
    The drifted before state may be over cap: restore cap takes priority.
    """
    n=len(before);w0=restore_cap(before);w1=restore_cap(target)
    def path(a):return restore_cap(w0+a*(w1-w0))
    def turn(a):return trade(before,path(a),fee)[1]
    if turn(0)>=desired_turn:a=0.
    elif turn(1)<=desired_turn:a=1.
    else:a=brentq(lambda x:turn(x)-desired_turn,0.,1.)
    w=path(a);return w,dict(turnover_match_error=turn(a)-desired_turn,turnover_match_feasible=abs(turn(a)-desired_turn)<1e-7)

def prospective_plan_table(R,p,*,tickers,signals=None,fused=None,current=None,history=None,horizon=21,fees=FEES,as_of=None,target_date=None,execution_date=None,recorded_at=None):
    """Return (policy_weights, diagnostics, matched_benchmarks) DataFrames.

    No rows are realized trades. Every strategy and match uses same forecast.
    No fabricated outcomes. Dates only metadata until a genuine recorded prospective
    observation has matured and total return prices are available.
    """
    R,p=validate(R,p,tickers);n=len(tickers);default=np.r_[np.zeros(n-1),1.]
    rows=[];diags=[];matches=[]
    configs=[("full",1.),("partial",.1),("partial",.25),("partial",.5),("deadband",1.),("cost_aware",1.)]
    def flatten(w):return {f"w_{ticker}":float(a) for ticker,a in zip(tickers,w)}
    for fee in fees:
        for adjustment,eta in configs:
            model=portfolio_targets(R,p,tickers=tickers,signals=signals,fused=fused,current=current,fee=fee,
                                    adjustment=adjustment,eta=eta,history=history,horizon=horizon)
            for name,(w,d) in model.items():
                before=validate_current(current.get(name,default) if isinstance(current,dict) else default if current is None else current,n)
                keys=dict(policy_id=name,policy=NAMES[name],adjustment=adjustment,eta=eta,fee=fee,
                          as_of=as_of,target_date=target_date,execution_date=execution_date,recorded_at=recorded_at,horizon=horizon,committed=False,hypothetical=True)
                rows.append(dict(keys,**flatten(w),**{f"pre_{ticker}":float(a) for ticker,a in zip(tickers,before)},
                    cost_fraction=d["cost_fraction"],turnover=d["turnover"],performance_status="awaiting_realized_return"))
                diags.append(dict(keys,**{k:v for k,v in d.items() if k not in keys}))
                controls=exposure_matched(R,p,w)
                controls["turnover_matched_EW"]=turnover_matched(before,empirical_ew(n),fee,d["turnover"])
                for label,(bm,bd) in controls.items():
                    m,v=stats(R,p,bm);scale,turn=trade(before,bm,fee)
                    matches.append(dict(keys,benchmark=label,**flatten(bm),**bd,
                         benchmark_risky_weight=float(bm[:-1].sum()),benchmark_predicted_vol=v,
                         target_predicted_vol=d["predicted_vol_P"],target_risky_weight=d["risky_weight"],
                         benchmark_predicted_return=m,benchmark_turnover=turn,benchmark_cost_fraction=1-scale,
                         benchmark_status="hypothetical_no_realized_return"))
    # A buy-and-hold benchmark accepts drift > cap; no rebalancing, zero turnover.
    for fee in fees:
        inception=current is None or (isinstance(current,dict) and "BuyHold" not in current)
        before=validate_current(current.get("BuyHold",default) if isinstance(current,dict) else default if current is None else current,n)
        buyhold=empirical_ew(n) if inception else before
        scale,turn=trade(before,buyhold,fee)
        rows.append(dict(policy_id="BuyHold",policy="BuyAndHold",adjustment="none",eta=0.,fee=fee,as_of=as_of,target_date=target_date,
                         execution_date=execution_date,recorded_at=recorded_at,horizon=horizon,committed=False,hypothetical=True,
                         **flatten(buyhold),**{f"pre_{ticker}":float(a) for ticker,a in zip(tickers,before)},
                         cost_fraction=1-scale,turnover=turn,performance_status="awaiting_realized_return"))
    return pd.DataFrame(rows),pd.DataFrame(diags),pd.DataFrame(matches)

def evaluate_prospective(ledger,prices,*,as_of):
    """Score only matured, explicitly committed hypothetical observation rows.

    ledger rows must be genuine as-of prospective records with explicit
    observation timestamp, execution_date, target_date, committed=True and
    wide w_<ticker> columns. prices must be TOTAL-return adjusted close, dates exact.
    For no matching/immature row return status only, never substitute prices.
    Per-horizon outcomes only; overlapping horizons not compounded.
    """
    ledger=pd.DataFrame(ledger);prices=pd.DataFrame(prices).copy()
    cutoff=pd.Timestamp(as_of)
    if cutoff.tzinfo is None:raise ValueError("evaluation as_of must include timezone")
    prices.index=pd.DatetimeIndex(prices.index)
    if prices.index.tz is not None:prices.index=prices.index.tz_convert("America/New_York").tz_localize(None)
    prices.index=prices.index.normalize()
    if prices.index.has_duplicates:raise ValueError("duplicate total-return dates")
    available_through=cutoff.tz_convert("America/New_York")
    # Daily closes at 16:00 ET. Conservative: no same-day price before close.
    bound=available_through.normalize().tz_localize(None)
    if available_through.hour<16:bound-=pd.Timedelta(days=1)
    prices=prices.loc[prices.index<=bound]
    weight_cols=[k for k in ledger if k.startswith("w_")]
    tickers=[k[2:] for k in weight_cols]
    out=[]
    for i,r in ledger.iterrows():
        base={k:r.get(k) for k in ("snapshot_id","policy_id","adjustment","eta","fee","as_of","execution_date","target_date","horizon")}
        base.update(row_id=i,status="blocked_no_prospective_record")
        if str(r.get("committed",False)).lower()!="true":
            out.append(base);continue
        try:
            observed=pd.Timestamp(r["as_of"]);start=pd.Timestamp(r["execution_date"]);end=pd.Timestamp(r["target_date"])
            recorded=pd.Timestamp(r["recorded_at"])
        except (ValueError,KeyError,TypeError):out.append(dict(base,status="blocked_missing_dates"));continue
        if observed.tzinfo is None or recorded.tzinfo is None or recorded<observed or recorded>cutoff:
            out.append(dict(base,status="blocked_invalid_observation_timestamp"));continue
        if start.tzinfo is not None:start=start.tz_convert("America/New_York").tz_localize(None)
        if end.tzinfo is not None:end=end.tz_convert("America/New_York").tz_localize(None)
        start,end=start.normalize(),end.normalize()
        # Require record frozen by intended execution close.
        execution_close=(start+pd.Timedelta(hours=16)).tz_localize("America/New_York")
        if not (recorded<=execution_close and start<end):
            out.append(dict(base,status="blocked_not_as_of"));continue
        if end>bound:out.append(dict(base,status="pending_immature"));continue
        if start not in prices.index or end not in prices.index or not set(tickers).issubset(prices.columns):
            out.append(dict(base,status="blocked_exact_prices_missing"));continue
        startv=prices.loc[start,tickers].to_numpy(float);endv=prices.loc[end,tickers].to_numpy(float)
        if (not np.isfinite(startv).all() or not np.isfinite(endv).all() or np.any(startv<=0) or np.any(endv<=0)):
            out.append(dict(base,status="blocked_bad_total_return_prices"));continue
        w=validate_current(r[weight_cols].to_numpy(float),len(tickers))
        cost=float(r.get("cost_fraction",np.nan))
        if not 0<=cost<.1:out.append(dict(base,status="blocked_unknown_cost"));continue
        return_value=float((1-cost)*w@(endv/startv)-1.)
        post=w*(endv/startv)/float(w@(endv/startv))
        linked={f"post_{ticker}":float(a) for ticker,a in zip(tickers,post)}
        linked.update({f"pre_{ticker}":float(r.get(f"pre_{ticker}",np.nan)) for ticker in tickers})
        out.append(dict(base,status="matured_hypothetical",net_total_return=return_value,
                        gross_total_return=float(w@(endv/startv)-1),n_assets=len(tickers),
                        sgov_total_return=float(endv[tickers.index("SGOV")]/startv[tickers.index("SGOV")]-1) if "SGOV" in tickers else np.nan,
                        cost_fraction=cost,turnover=float(r.get("turnover",np.nan)),**linked))
    return pd.DataFrame(out)

def summarize_matured(evaluation,*,min_periods=12,min_calendar_days=365,weight_tol=1e-7):
    """Portfolio wealth evaluation only for contiguous, nonoverlapping, linked records.

    Monthly/weekly endpoint metrics (not daily). Require at least a year and
    12 observations by default; refuse to compound overlapping or independently
    reset targets. Sharpe/Sortino use actual SGOV sleeve excess per interval.
    """
    evaluation=pd.DataFrame(evaluation)
    if evaluation.empty or "status" not in evaluation:
        return pd.DataFrame([dict(status="blocked_no_matured_records")])
    rows=[]
    groups=[k for k in ("policy_id","adjustment","eta","fee","horizon") if k in evaluation]
    if not groups:groups=["policy_id"]
    postcols=[c for c in evaluation if c.startswith("post_")]
    precols=["pre_"+c[5:] for c in postcols]
    for key,g in evaluation.groupby(groups,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        base=dict(zip(groups,key))
        # A skipped or pending latest snapshot is not treated as an observed return.
        g=g[g.status=="matured_hypothetical"].sort_values("execution_date")
        if len(g)<min_periods:
            rows.append(dict(base,status="blocked_insufficient_matured_records",periods=len(g)));continue
        start=pd.to_datetime(g.execution_date).dt.normalize().to_numpy()
        end=pd.to_datetime(g.target_date).dt.normalize().to_numpy()
        days=int((end[-1]-start[0])/np.timedelta64(1,"D"))
        if days<min_calendar_days:
            rows.append(dict(base,status="blocked_insufficient_time_span",periods=len(g),calendar_days=days));continue
        if not np.array_equal(start[1:],end[:-1]):
            rows.append(dict(base,status="blocked_noncontiguous_or_overlap",periods=len(g)));continue
        if not postcols or not set(precols).issubset(g.columns):
            rows.append(dict(base,status="blocked_no_linked_holdings"));continue
        prior=g[postcols].to_numpy(float)[:-1]
        subsequent=g[precols].to_numpy(float)[1:]
        if not np.all(np.isfinite(prior)) or not np.all(np.isfinite(subsequent)) or np.max(np.abs(prior-subsequent))>weight_tol:
            rows.append(dict(base,status="blocked_inconsistent_holdings"));continue
        returns=g.net_total_return.to_numpy(float)
        excess=returns-g.sgov_total_return.to_numpy(float)
        nav=np.r_[1.,np.cumprod(1+returns)]
        annual_factor=len(returns)*365/days
        vol=float(returns.std(ddof=1)*np.sqrt(annual_factor))
        exvol=float(excess.std(ddof=1)*np.sqrt(annual_factor))
        downside=float(np.sqrt(np.mean(np.minimum(excess,0)**2))*np.sqrt(annual_factor))
        mdd=float(np.min(nav/np.maximum.accumulate(nav)-1))
        cagr=float(nav[-1]**(365/days)-1)
        worst=np.sort(returns)
        rows.append(dict(base,status="matured_hypothetical_endpoint_metrics",periods=len(g),calendar_days=days,
                         CAGR=cagr,Sharpe=float(excess.mean()*annual_factor/exvol) if exvol>1e-8 else np.nan,
                         Sortino=float(excess.mean()*annual_factor/downside) if downside>1e-8 else np.nan,
                         Calmar=cagr/-mdd if mdd<0 else np.nan,MDD_endpoint=mdd,Volatility_endpoint=vol,
                         CVaR95_period=float(-worst[:max(1,int(np.ceil(len(worst)*.05)))].mean()),
                         CVaR99_period=float(-worst[:max(1,int(np.ceil(len(worst)*.01)))].mean()),
                         Turnover_annual=float(g.turnover.sum()*annual_factor),TradingCost_sum=float(g.cost_fraction.sum()),
                         FinalNAV=float(nav[-1]),metric_note="interval endpoints only; SGOV excess; no intraperiod daily MDD/CVaR"))
    return pd.DataFrame(rows)


def paired_matured_bootstrap(evaluation,reference="M00",*,min_periods=24,block=4,replicates=2000,seed=3737):
    """Paired circular block bootstrap for contiguous matched-period mean returns.

    Intended only for mature observations. A return path may be overlapping or
    inconsistent even if rows are individually mature, so reject noncontiguous
    intervals. This compares mean per-period return, not causal option value.
    Multiple comparison adjustment uses Holm per adjustment/fee/horizon.
    """
    e=pd.DataFrame(evaluation)
    if e.empty or "status" not in e:return pd.DataFrame([dict(status="blocked_no_matured_records")])
    e=e[e.status=="matured_hypothetical"].copy()
    dims=[x for x in ("adjustment","eta","fee","horizon") if x in e]
    rows=[];rng=np.random.default_rng(seed)
    def contiguous(a):
        start=pd.to_datetime(a.execution_date).dt.normalize().to_numpy()
        end=pd.to_datetime(a.target_date).dt.normalize().to_numpy()
        return len(start)>1 and np.array_equal(start[1:],end[:-1])
    for key,g in e.groupby(dims,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        base=dict(zip(dims,key))
        ref=g[g.policy_id==reference]
        dates=["execution_date","target_date"]
        if ref.duplicated(dates).any():continue
        for name,a in g.groupby("policy_id"):
            if name==reference or a.duplicated(dates).any():continue
            pair=a.merge(ref,on=dates,suffixes=("_alt","_ref")).sort_values("execution_date")
            if len(pair)<min_periods or not contiguous(pair):
                rows.append(dict(base,policy_id=name,reference=reference,status="blocked_insufficient_or_noncontiguous_pairs",n=len(pair)));continue
            d=(pair.net_total_return_alt-pair.net_total_return_ref).to_numpy(float)
            n=len(d);nb=int(np.ceil(n/block))
            indices=(rng.integers(n,size=(replicates,nb,1))+np.arange(block)[None,None,:])%n
            indices=indices.reshape(replicates,-1)[:,:n]
            bs=d[indices].mean(axis=1);centered=bs-d.mean()
            pval=(1+np.count_nonzero(np.abs(centered)>=abs(d.mean())))/(replicates+1)
            rows.append(dict(base,policy_id=name,reference=reference,status="matured_hypothetical",n=n,
                             block=block,paired_mean=float(d.mean()),ci_lo=float(np.quantile(bs,.025)),
                             ci_hi=float(np.quantile(bs,.975)),p_centered_bootstrap=pval))
    out=pd.DataFrame(rows)
    if "p_centered_bootstrap" in out:
        out["p_holm"]=np.nan
        for _,g in out.dropna(subset=["p_centered_bootstrap"]).groupby(dims,dropna=False):
            a=g.sort_values("p_centered_bootstrap")
            out.loc[a.index,"p_holm"]=np.minimum(1.,np.maximum.accumulate(a.p_centered_bootstrap.to_numpy()*np.arange(len(a),0,-1)))
    return out if not out.empty else pd.DataFrame([dict(status="blocked_no_matched_matured_policies")])


def write_plan(out,R,p,**kwargs):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plan,diag,match=prospective_plan_table(R,p,**kwargs)
    plan.to_csv(out/"portfolio_policy_summary.csv",index=False)
    diag.to_csv(out/"optimization_diagnostics.csv",index=False)
    match.to_csv(out/"risk_matched_comparison.csv",index=False)
    for exp,select in (("Exp34",plan.policy_id.isin([f"M{i:02d}" for i in range(10)]+["BuyHold"])),
                       ("Exp35",plan.policy_id.isin([f"M{i:02d}" for i in range(10,15)])),
                       ("Exp36",np.ones(len(plan),bool)),("Exp37",np.ones(len(plan),bool))):
        d=out/exp;d.mkdir(exist_ok=True)
        plan[select].to_csv(d/"hypothetical_weights.csv",index=False)
        if exp=="Exp36":match.to_csv(d/"risk_matched_comparison.csv",index=False)
        (d/"report.md").write_text(
            f"# {exp} — prospective research only\n\nTarget rows: {int(select.sum())}.\n"
            "No historical as-of options chain and no matured prospective observations are asserted by this planner.\n"
            "CAGR, Sharpe, MDD and actual strategy evaluations remain blocked.\n"
            "SGOV total returns included as last scenario column, 30% cap applies to target risky assets (not BuyHold drift).\n"
            "Costs charge buys/sells of SGOV and risky ETFs, direct optimizer uses first-order L1 cost approximation.\n"
            "Risk and turnover matches are forecast-based diagnostics, not realized performance.\n",encoding="utf-8")
    pd.DataFrame([dict(status="blocked_no_matured_prospective_observations",CAGR=np.nan,Sharpe=np.nan,
                       MDD=np.nan,reason="current snapshot alone cannot support retrospective option backtest")]).to_csv(out/"portfolio_evaluation_status.csv",index=False)
    return plan,diag,match

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,help="JSON with tickers,R,p, optional signals,fused,current,history,as_of,target_date,horizon")
    ap.add_argument("--output",type=Path,default=Path("research_results_stage3"))
    ap.add_argument("--ledger",type=Path);ap.add_argument("--prices",type=Path);ap.add_argument("--evaluation-as-of")
    args=ap.parse_args()
    if args.ledger:
        if not args.prices or not args.evaluation_as_of:ap.error("--ledger requires --prices and --evaluation-as-of")
        args.output.mkdir(parents=True,exist_ok=True)
        evaluated=evaluate_prospective(pd.read_csv(args.ledger),pd.read_csv(args.prices,index_col=0,parse_dates=True),as_of=args.evaluation_as_of)
        evaluated.to_csv(args.output/"portfolio_prospective_evaluation.csv",index=False)
        summarize_matured(evaluated).to_csv(args.output/"portfolio_matured_summary.csv",index=False)
        paired_matured_bootstrap(evaluated).to_csv(args.output/"portfolio_paired_bootstrap.csv",index=False)
        return
    if not args.input:ap.error("--input required for prospective planning")
    z=json.loads(args.input.read_text(encoding="utf-8-sig"))
    R=z.pop("R");p=z.pop("p")
    plan,diag,match=write_plan(args.output,R,p,**z)
    print("Hypothetical rows",len(plan),"risk matches",len(match),"realized performance BLOCKED")

if __name__=="__main__":main()



