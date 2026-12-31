"""Stage 3: model-dependent American-to-European correction and Q estimation.

Research only. Inputs are as-observed option bid/ask in dollars and a P mass on
terminal stock PRICE relatives, not total returns. The American tree with discrete
dividends uses an escrowed-dividend approximation; do not interpret corrected
intervals as exact observed European quotes. All soft fits are separately flagged.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize, brentq, linprog
from .pq_engine import project,payoffs
from .stage2_divergence import information,partition_edges,decompose,prior

TOL=2e-7

def _cashflows(dividends,T):
    if dividends is None: return ()
    return tuple(sorted((float(t),float(d)) for t,d in dividends if 0<float(t)<=T and float(d)>0))

def carry_forward(spot,T,r,dividends=(),dividend_yield=0.):
    """Cash dividend schedule takes precedence over a continuously paid rate proxy."""
    if not np.isfinite([spot,T,r,dividend_yield]).all() or spot<=0 or T<=0:
        raise ValueError("invalid spot/maturity/rate")
    cash=_cashflows(dividends,T)
    pv=sum(d*np.exp(-r*t) for t,d in cash)
    prepaid=spot-pv
    if prepaid<=0: raise ValueError("PV dividends exceeds spot")
    continuous=spot*np.exp((r-dividend_yield)*T)
    discrete=prepaid*np.exp(r*T)
    return dict(forward=float(discrete if cash else continuous),
                forward_rel=float((discrete if cash else continuous)/spot),
                cash_schedule_forward=float(discrete),yield_proxy_forward=float(continuous),
                pv_dividends=float(pv),discount=float(np.exp(-r*T)),
                dividend_method="scheduled_cash_escrow" if cash else "continuous_yield_proxy",
                dividend_count=len(cash),dividend_yield=float(dividend_yield))

def binomial_prices(spot,strike,T,r,sigma,kind,dividends=(),dividend_yield=0.,n_steps=150):
    """CRR American and European prices under continuous yield OR escrowed cash.

    Cash dividends are snapped to nearest future tree step (ceil). A stock node
    comprises the stochastic prepaid asset plus the PV of remaining cashflows.
    At snapped ex-dividend nodes evaluate exercise immediately before the drop.
    This retains recombination but is not an exact discrete-dividend stock model.
    """
    kind=str(kind).lower()
    if kind not in ("call","put"): raise ValueError("kind must be call/put")
    if not np.isfinite([spot,strike,T,r,sigma,dividend_yield]).all() or min(spot,strike,T,sigma)<=0:
        raise ValueError("invalid option parameters")
    n=int(n_steps)
    if n<10: raise ValueError("tree too short")
    dt=T/n; cash=_cashflows(dividends,T)
    y=0. if cash else dividend_yield
    flows=np.zeros(n+1)
    for t,d in cash:
        flows[min(n,max(1,int(np.ceil(t/dt-1e-12))))]+=d
    # PV at the nearest tree-date, not actual schedule. Difference is reported
    # through step-resolution sensitivity, while carry uses exact ex-date PV.
    remaining=np.zeros(n+1)
    disc=np.exp(-r*dt)
    for j in range(n-1,-1,-1): remaining[j]=disc*(remaining[j+1]+flows[j+1])
    pre=spot-remaining[0]
    if pre<=0: raise ValueError("dividend-adjusted spot nonpositive")
    logu=sigma*np.sqrt(dt);u=np.exp(logu);d=1/u
    prob=(np.exp((r-y)*dt)-d)/(u-d)
    if not 0<=prob<=1: raise ValueError("CRR probability outside [0,1]")
    idx=np.arange(n+1)
    nodes=pre*np.exp((2*idx-n)*logu)
    def intrinsic(S):
        return np.maximum(S-strike,0) if kind=="call" else np.maximum(strike-S,0)
    european=intrinsic(nodes)
    # if ex-date snapped to T, an American holder can exercise right before cash drop.
    american=np.maximum(european,intrinsic(nodes+flows[n]))
    for j in range(n-1,-1,-1):
        european=disc*((1-prob)*european[:-1]+prob*european[1:])
        cont=disc*((1-prob)*american[:-1]+prob*american[1:])
        nodes=pre*np.exp((2*np.arange(j+1)-j)*logu)+remaining[j]
        american=np.maximum(cont,np.maximum(intrinsic(nodes),intrinsic(nodes+flows[j])))
    a,e=float(american[0]),float(european[0])
    return a,e,max(0.,a-e)

def implied_american_iv(price,spot,strike,T,r,kind,dividends=(),dividend_yield=0.,n_steps=150):
    """Invert the American tree. No root => None, never forced vol or quote."""
    y=0. if _cashflows(dividends,T) else dividend_yield
    lo=max(.0001,abs(r-y)*np.sqrt(T/n_steps)+1e-5);hi=5.
    def f(vol): return binomial_prices(spot,strike,T,r,vol,kind,dividends,dividend_yield,n_steps)[0]-price
    try:
        fl,fh=f(lo),f(hi)
        # Permit numerical error relative to spot at the lower/upper limit, never silently clip market price.
        tol=1e-9*spot
        if abs(fl)<=tol: return lo
        if abs(fh)<=tol: return hi
        if fl>0 or fh<0:return None
        return float(brentq(f,lo,hi,xtol=1e-5,maxiter=80))
    except (ValueError,OverflowError,FloatingPointError): return None

def _tree_interval(spot,strike,T,r,kind,bid,ask,dividends,dividend_yield,n_steps,uncertainty_bps):
    mid=(bid+ask)/2
    ivs=[implied_american_iv(price,spot,strike,T,r,kind,dividends,dividend_yield,n_steps) for price in [bid,mid,ask]]
    # Mid IV essential, and endpoint failures reported. If endpoints fail do not
    # invent premiums there; use broad bounds including zero and intrinsic gap.
    if ivs[1] is None: return dict(correction_ok=False,correction_reason="mid_american_iv_no_root",iv_bid=ivs[0],iv_mid=ivs[1],iv_ask=ivs[2])
    premiums=[binomial_prices(spot,strike,T,r,iv,kind,dividends,dividend_yield,n_steps)[2] for iv in ivs if iv is not None]
    mid_premium=binomial_prices(spot,strike,T,r,ivs[1],kind,dividends,dividend_yield,n_steps)[2]
    alt_premium=binomial_prices(spot,strike,T,r,ivs[1],kind,dividends,dividend_yield,n_steps*2)[2]
    discretization=abs(alt_premium-mid_premium)
    margin=discretization+uncertainty_bps*1e-4*spot
    # A missing endpoint is too ambiguous for a hard interval. Do not let it
    # manufacture a feasible observation. Keep diagnostic interval but mark unusable.
    complete=all(iv is not None for iv in ivs)
    pmin=max(0.,min(premiums+[alt_premium])-margin)
    pmax=max(premiums+[alt_premium])+margin
    lower=max(0.,bid-pmax); upper=max(0.,ask-pmin)
    return dict(correction_ok=complete,correction_reason="ok" if complete else "endpoint_american_iv_no_root",
                iv_bid=ivs[0],iv_mid=ivs[1],iv_ask=ivs[2],premium_mid=mid_premium,
                premium_bid_ask_min=min(premiums),premium_bid_ask_max=max(premiums),
                premium_low=pmin,premium_high=pmax,premium_step_sensitivity=discretization,
                premium_model_margin=margin,tree_euro_bid=lower/spot,tree_euro_ask=upper/spot,
                tree_euro_mid=(mid-mid_premium)/spot,
                model_dependent=True)

def _canonical(chain):
    c=pd.DataFrame(chain).copy()
    cols={str(k).lower().replace("_",""):k for k in c.columns}
    def col(*names):
        return next((cols[n] for n in names if n in cols),None)
    mapping={}
    for name,candidates in {"strike":("strike","strikeprice"),"kind":("kind","type","optiontype","putcall","side","callput"),
                           "bid":("bid","bidprice"),"ask":("ask","askprice")}.items():
        key=col(*candidates)
        if key is None: raise ValueError(f"missing required chain column {name}")
        mapping[key]=name
    c=c.rename(columns=mapping)
    ex=col("expiration","expiry","expirationdate","expirationdatetime","maturity")
    if ex is not None and c[ex].dropna().astype(str).nunique()>1:
        raise ValueError("estimate_q requires one expiration")
    for k in ("strike","bid","ask"):c[k]=pd.to_numeric(c[k],errors="coerce")
    c["kind"]=c.kind.astype(str).str.strip().str.lower().replace({"c":"call","p":"put","calls":"call","puts":"put"})
    c["same_strike_kind_count"]=c.groupby(["strike","kind"])["strike"].transform("size")
    return c

def corrected_quotes(chain,spot,T,r,dividends=(),dividend_yield=0.,method="tree",option_style="american",
                     n_steps=150,max_quotes=24,max_relative_spread=.50,uncertainty_bps=.10,parity_pairs=5):
    """Quote QC then stratified OTM selection plus nearest-ATM parity pairs.

    Outputs only preselected candidate rows; all selected/rejected correction
    candidates have flags. Input/raw chain untouched. European constraints are
    normalized by spot, premium quantities are in original dollars.
    """
    if method not in ("tree","otm") or option_style not in ("american","european"):
        raise ValueError("invalid quote correction method/style")
    carry=carry_forward(spot,T,r,dividends,dividend_yield)
    forward=carry["forward"]; discount=carry["discount"]
    c=_canonical(chain); input_n=len(c)
    c["mid"]=(c.bid+c.ask)/2
    c["relative_spread"]=(c.ask-c.bid)/c.mid.replace(0,np.nan)
    valid=(np.isfinite(c.strike)&(c.strike>0)&np.isfinite(c.bid)&np.isfinite(c.ask)&(c.bid>0)&
           (c.ask>=c.bid)&c.kind.isin(["call","put"])&(c.relative_spread<=max_relative_spread)&
           (c.strike/forward>=.65)&(c.strike/forward<=1.40)&(c.same_strike_kind_count==1))
    c=c.loc[valid].copy().reset_index(drop=True)
    c["otm"]=np.where(c.kind=="call",c.strike>=forward,c.strike<forward)
    c["candidate_q"]=False
    for kind,g in c[c.otm].sort_values("strike").groupby("kind"):
        count=max(1,max_quotes//2)
        if len(g)>count:
            ix=np.unique(np.rint(np.linspace(0,len(g)-1,count)).astype(int))
            g=g.iloc[ix]
        c.loc[g.index,"candidate_q"]=True
    paired=c.pivot(index="strike",columns="kind",values="mid")
    if {"call","put"}<=set(paired.columns):
        eligible=paired.dropna(subset=["call","put"]).index
        ks=sorted(eligible,key=lambda k:abs(k-forward))[:parity_pairs]
    else:ks=[]
    c["parity_candidate"]=c.strike.isin(ks)
    c=c[c.candidate_q|c.parity_candidate].copy()
    rows=[]
    for _,z in c.iterrows():
        d=z.to_dict();d.update(strike_rel=float(z.strike/spot),model_dependent=False)
        if option_style=="european":
            d.update(correction_ok=True,correction_reason="observed_european",
                     premium_mid=0.,premium_low=0.,premium_high=0.,tree_euro_bid=z.bid/spot,
                     tree_euro_ask=z.ask/spot,tree_euro_mid=z.mid/spot)
        else:
            try: d.update(_tree_interval(spot,z.strike,T,r,z.kind,z.bid,z.ask,dividends,dividend_yield,n_steps,uncertainty_bps))
            except (ValueError,OverflowError,FloatingPointError) as exc:
                d.update(correction_ok=False,correction_reason=str(exc),model_dependent=True)
        if not d.get("correction_ok",False):
            d.update(euro_bid=np.nan,euro_ask=np.nan,selected=False)
        elif method=="otm" and option_style=="american":
            # Approximation accepts only small model-estimated early-exercise premium.
            # Premium high contains discretization and model margin.
            threshold=max(.00005*spot,.20*(z.ask-z.bid))
            small=bool(d["premium_high"]<=threshold)
            d.update(approx_premium_threshold=threshold,euro_bid=z.bid/spot,euro_ask=z.ask/spot,
                     selected=bool(z.candidate_q and small),otm_approx_ok=small)
        else:
            d.update(euro_bid=d["tree_euro_bid"],euro_ask=d["tree_euro_ask"],selected=bool(z.candidate_q))
        rows.append(d)
    quotes=pd.DataFrame(rows)
    if quotes.empty:
        quotes=pd.DataFrame(columns=["strike","strike_rel","kind","bid","ask","euro_bid","euro_ask","selected","correction_ok","parity_candidate"])
    carry.update(input_quotes=input_n,qc_valid_quotes=len(c.loc[c.index]) if input_n==0 else int(valid.sum()),
                 correction_candidates=len(quotes),selected_quotes=int(quotes.selected.sum()),
                 correction_rejections=int((~quotes.correction_ok.astype(bool)).sum()),
                 method=method,option_style=option_style,correction_model="escrowed_cash_CRR" if option_style=="american" else "none",
                 uncertainty_bps=uncertainty_bps)
    return quotes,carry

def parity_diagnostics(quotes,spot,T,r,carry_forward_value):
    """Corrected European parity intervals; returns independent forward diagnostics."""
    discount=np.exp(-r*T);rows=[]
    if quotes.empty:return pd.DataFrame()
    for k,g in quotes[quotes.parity_candidate.astype(bool)].groupby("strike"):
        a=g[g.kind=="call"];b=g[g.kind=="put"]
        if len(a)!=1 or len(b)!=1: continue
        a,b=a.iloc[0],b.iloc[0]
        raw_low=k+(a.bid-b.ask)/discount;raw_high=k+(a.ask-b.bid)/discount
        d=dict(strike=k,raw_forward_low=raw_low,raw_forward_high=raw_high,
               raw_forward_mid=(raw_low+raw_high)/2,carry_forward=carry_forward_value,
               raw_contains_carry=raw_low<=carry_forward_value<=raw_high)
        if bool(a.correction_ok) and bool(b.correction_ok):
            # Always compare tree-corrected European intervals for parity; not the
            # raw low-exercise approximation even if method=otm.
            lo=k+spot*(a.tree_euro_bid-b.tree_euro_ask)/discount
            hi=k+spot*(a.tree_euro_ask-b.tree_euro_bid)/discount
            d.update(corrected_forward_low=lo,corrected_forward_high=hi,
                corrected_forward_mid=(lo+hi)/2,corrected_contains_carry=lo<=carry_forward_value<=hi,
                corrected_forward_error=(lo+hi)/2-carry_forward_value,
                model_dependent=bool(a.model_dependent or b.model_dependent))
        rows.append(d)
    return pd.DataFrame(rows)

def linear_feasibility(s,k,kind,bid,ask,fwd,discount):
    """Independent LP feasibility test with tolerance-relaxed price constraints.
    If even this relaxation is infeasible, no hard Q within tolerance exists.
    """
    h=discount*payoffs(s,k,kind)
    lp=linprog(np.zeros(len(s)),A_ub=np.r_[h.T,-h.T],b_ub=np.r_[ask+TOL,-bid+TOL],
               A_eq=np.stack([np.ones(len(s)),s]),b_eq=np.array([1.,fwd]),bounds=(0.,None),
               method="highs",options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    return dict(linear_feasible=bool(lp.success) if lp.status in (0,2) else None,
                linear_status=int(lp.status),linear_message=str(lp.message))

def _hard(s,p,k,kind,bid,ask,fwd,discount):
    try:
        ld=linear_feasibility(s,k,kind,bid,ask,fwd,discount)
        if ld["linear_feasible"] is False:
            return None,dict(ld,feasible=False,hard_constraint=True,error="linear_constraints_infeasible_even_with_tolerance"),None
        fit=project(s,p,k,kind,bid,ask,fwd,discount,tol=TOL)
        q=fit.q
        d=dict(fit.diagnostics,**ld,normalization_error=float(abs(q.sum()-1)),
               min_probability=float(q.min()),hard_constraint=True)
        d["feasible"]=bool(d["feasible"] and abs(q.sum()-1)<1e-10 and q.min()>=0 and np.isfinite(q).all())
        return q if d["feasible"] else None,d,fit.prices
    except (ValueError,RuntimeError,FloatingPointError,OverflowError) as exc:
        return None,dict(feasible=False,error=str(exc),hard_constraint=True),None

def soft_project(s,p,k,kind,bid,ask,fwd,discount,regularization=1e-4):
    """KL minimization with slack penalty on scaled bid/ask violations.

    Dual objective logsumexp(logp-G*lambda)+0.5*reg*sum(lambda_ineq^2).
    Forward is hard (unpenalized multiplier), option spread constraints soft.
    A soft result is NOT a hard calibrated Q and must not be substituted as one.
    """
    h=discount*payoffs(s,k,kind);sf=max(float(np.std(s)),1e-5)
    sh=np.maximum(np.std(h,axis=0),1e-5)
    G=np.column_stack(((s-fwd)/sf,(h-ask)/sh,(bid-h)/sh))
    lp=np.log(p);m=len(k);reg=np.r_[0.,np.full(2*m,regularization)]
    def fun(lam):
        z=lp-G@lam;lz=logsumexp(z);q=np.exp(z-lz)
        return float(lz+.5*np.sum(reg*lam**2)),-G.T@q+reg*lam
    opt=minimize(fun,np.zeros(1+2*m),jac=True,method="L-BFGS-B",bounds=[(None,None)]+[(0,None)]*(2*m),
                 options={"maxiter":2500,"ftol":1e-14,"gtol":1e-9,"maxls":100,"maxcor":20})
    z=lp-G@opt.x
    # Final exact-forward tilt; only numerical correction. Recompute diagnostics.
    def q_at(a):
        l=z+a*(s-fwd); q=np.exp(l-logsumexp(l)); return q/q.sum()
    if s.min()<fwd<s.max():
        try:a=brentq(lambda a:q_at(a)@s-fwd,-1e6,1e6);q=q_at(a)
        except ValueError:q=q_at(0.)
    else:q=q_at(0.)
    price=h.T@q
    violation=max(0.,float(np.max(bid-price)),float(np.max(price-ask)))
    ferror=float(q@s-fwd)
    from .stage2_divergence import divergence
    d=dict(solver="L-BFGS-B_soft",optimizer_success=bool(opt.success),iterations=int(opt.nit),
           regularization=regularization,hard_constraint=False,soft=True,
           normalization_error=float(abs(q.sum()-1)),min_probability=float(q.min()),
           forward_error=ferror,max_spread_violation=violation,kl=divergence(q,p),
           rmse=float(np.sqrt(np.mean((price-(bid+ask)/2)**2))),
           inside_spread=float(np.mean((price>=bid-TOL)&(price<=ask+TOL))),
           hard_feasible=bool(abs(ferror)<=TOL and violation<=TOL),
           usable_soft=bool(abs(ferror)<=TOL and np.isfinite(q).all() and abs(q.sum()-1)<1e-10 and q.min()>=0))
    return q if d["usable_soft"] else None,d,price

def _uniform_price_mass(s):
    edges=np.r_[s[0]-(s[1]-s[0])/2,(s[:-1]+s[1:])/2,s[-1]+(s[-1]-s[-2])/2]
    w=np.diff(edges);return w/w.sum()

@dataclass
class QEstimate:
    q: np.ndarray|None
    q_uniform: np.ndarray|None
    q_soft: np.ndarray|None
    quotes: pd.DataFrame
    diagnostics: dict
    info: dict|None
    kernels: pd.DataFrame
    parity: pd.DataFrame
    macro_kernel: pd.DataFrame
    soft_info: dict|None=None

def _information_and_kernels(s,p,q,discount):
    info=information(s,p,q)
    rows=[]
    for scheme in ["fixed","quantile","standardized"]:
        edges=partition_edges(s,p,scheme,5)
        d=decompose(s,p,q,edges)
        info["cg_kl_"+scheme]=d["macro"];info["cg_js_"+scheme]=d["cg_js"]
        boundaries=np.r_[-np.inf,edges,np.inf]
        for j,(pk,qk) in enumerate(zip(d["p"],d["q"])):
            rows.append(dict(scheme=scheme,state=j,lower_return=boundaries[j],upper_return=boundaries[j+1],
                             p=pk,q=qk,macro_kernel=discount*qk/pk if pk>0 else np.nan,
                             macro_kl_term=d["bin_contribution"][j],weighted_micro_kl=d["micro"][j],
                             low_mass=bool(pk<.001)))
    info["ep_kernel"]=float(np.sum(discount*q));info["discount"]=discount
    return info,pd.DataFrame(rows)

def calibrate_corrected(s,p,quotes,carry,parity=None,forward_method="carry",soft_regularization=1e-4,compare_uniform=True):
    """Calibrate on exact same transformed price intervals. Hard acceptance only."""
    s,p=np.asarray(s,dtype=float),np.asarray(p,dtype=float)
    if s.ndim!=1 or len(s)<2 or s.shape!=p.shape or np.any(~np.isfinite(s)) or np.any(s<=0) or np.any(np.diff(s)<=0) or np.any(p<=0) or np.any(~np.isfinite(p)) or not np.isclose(p.sum(),1.,rtol=0,atol=1e-8):
        raise ValueError("invalid common support or P")
    p=p/p.sum()
    fwd=carry["forward_rel"];discount=carry["discount"]
    parity=pd.DataFrame() if parity is None else parity
    if not parity.empty and "corrected_forward_mid" in parity:
        vals=parity.corrected_forward_mid.dropna()
        if len(vals): carry=dict(carry,parity_forward_median=float(vals.median()),parity_pairs_corrected=len(vals))
    if forward_method=="parity":
        if carry.get("parity_pairs_corrected",0)<2:
            raise ValueError("parity forward requires at least 2 corrected pairs")
        fwd=carry["parity_forward_median"]/(carry["forward"]/carry["forward_rel"])
    elif forward_method!="carry":raise ValueError(forward_method)
    diag=dict(carry,forward_method=forward_method,used_forward_rel=fwd)
    used=quotes[quotes.selected.astype(bool)].copy();q=qu=qs=None;info=softinfo=None;macro=pd.DataFrame()
    kernel=pd.DataFrame(dict(state=s,p=p))
    if len(used)<4 or used.kind.nunique()!=2 or not s.min()<fwd<s.max():
        diag.update(feasible=False,reason="insufficient_two_sided_quotes_or_forward_outside_support",
                    hard=dict(feasible=False),maxent=dict(feasible=False),soft=dict(usable_soft=False))
        return QEstimate(None,None,None,quotes.copy(),diag,None,kernel,parity,macro)
    k=used.strike_rel.to_numpy(float);kind=used.kind.to_numpy();bid=used.euro_bid.to_numpy(float);ask=used.euro_ask.to_numpy(float)
    if np.any(~np.isfinite(bid)) or np.any(~np.isfinite(ask)) or np.any(bid<0) or np.any(ask<bid):
        raise ValueError("invalid selected European intervals")
    q,d,prices=_hard(s,p,k,kind,bid,ask,fwd,discount)
    if compare_uniform:
        qu,du,pu=_hard(s,_uniform_price_mass(s),k,kind,bid,ask,fwd,discount)
    else:du,pu=dict(feasible=False,skipped=True),None
    try:qs,ds,ps=soft_project(s,p,k,kind,bid,ask,fwd,discount,regularization=soft_regularization)
    except (ValueError,RuntimeError,FloatingPointError,OverflowError) as exc:
        ds,ps=dict(usable_soft=False,error=str(exc)),None
    diag.update(feasible=q is not None,hard=d,maxent=du,soft=ds,maxent_reference="uniform_density_wrt_price_on_finite_grid")
    quotes=quotes.copy()
    for key,val in [("hard_fitted_price_rel",prices),("maxent_fitted_price_rel",pu),("soft_fitted_price_rel",ps)]:
        quotes[key]=np.nan
        if val is not None:quotes.loc[used.index,key]=val
    if q is not None:
        info,macro=_information_and_kernels(s,p,q,discount)
        kernel["q"]=q;kernel["pricing_kernel"]=discount*q/p
        kernel["low_prior_mass"]=(p<p.max()*1e-4)
        kernel["unstable_local_ratio"]=(kernel.low_prior_mass | (q<q.max()*1e-6) | (q/p>100))
    if qu is not None:kernel["q_uniform_maxent"]=qu
    if qs is not None:
        kernel["q_soft_candidate"]=qs
        try: softinfo,_=_information_and_kernels(s,p,qs,discount)
        except (ValueError,FloatingPointError) as exc: diag["soft_info_error"]=str(exc)
    return QEstimate(q,qu,qs,quotes,diag,info,kernel,parity,macro,softinfo)

def estimate_q(s,p,chain,spot,T,r,dividends=(),dividend_yield=0.,method="tree",option_style="american",
               n_steps=150,max_quotes=24,forward_method="carry",max_relative_spread=.50,uncertainty_bps=.10,
               soft_regularization=1e-4,compare_uniform=True):
    quotes,carry=corrected_quotes(chain,spot,T,r,dividends,dividend_yield,method,option_style,
                                  n_steps,max_quotes,max_relative_spread,uncertainty_bps)
    parity=parity_diagnostics(quotes,spot,T,r,carry["forward"])
    return calibrate_corrected(s,p,quotes,carry,parity,forward_method,soft_regularization,compare_uniform)

def truncation_sensitivity(log_returns,estimate,cutoffs=(.0001,.0005,.001,.005,.01),grids=(201,401,801)):
    """Same corrected chain and forward for all prior cutoffs/grids; no forced fit."""
    rows=[]
    for cutoff in cutoffs:
        for grid in grids:
            bounds=tuple(np.quantile(log_returns,[cutoff,1-cutoff]))
            s,p,ret=prior(log_returns,bounds,grid)
            row=dict(cutoff=cutoff,n_states=grid,retained_mass=ret,state_low=s.min(),state_high=s.max())
            try:
                fit=calibrate_corrected(s,p,estimate.quotes,estimate.diagnostics,estimate.parity,
                                        estimate.diagnostics.get("forward_method","carry"),compare_uniform=False)
                d=fit.diagnostics["hard"]
                row.update(feasible=fit.q is not None,forward_error=d.get("forward_error",np.nan),
                           max_spread_violation=d.get("max_spread_violation",np.nan))
                if fit.info is not None:row.update(fit.info)
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                row.update(feasible=False,error=str(exc))
            rows.append(row)
    return pd.DataFrame(rows)

def verify_math_only(output="research_results_stage3"):
    """Deterministic synthetic tree quotes; no historical/current market data."""
    from pathlib import Path
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output=Path(output)
    for i in [24,25,26,27]:(output/f"Exp{i}").mkdir(parents=True,exist_ok=True)
    quote_frames=[];parity_frames=[];diag_rows=[];density_frames=[];macro_frames=[];sens_frames=[];info_rows=[]
    generator=np.random.default_rng(31024)
    logs=generator.standard_t(7,100000)*.075*np.sqrt(5/7)+.006
    s,p,_=prior(logs,(-.6,.6),401)
    for label,div,y in [("nondividend",(),0.),("discrete_dividend",((.08,2.5),),.018),("yield_proxy",(),.025)]:
        T=.25; r=.04; spot=100.
        rows=[]
        for K in np.arange(80.,121.,4.):
            for kind in ("call","put"):
                a,e,premium=binomial_prices(spot,K,T,r,.24,kind,div,y,180)
                half=max(.025*a,.005)
                if a>half:rows.append(dict(strike=K,kind=kind,bid=a-half,ask=a+half,oracle_american=a,oracle_european=e,oracle_premium=premium))
        chain=pd.DataFrame(rows)
        for method in ["tree","otm"]:
            est=estimate_q(s,p,chain,spot,T,r,div,y,method=method,n_steps=180,max_quotes=24)
            d=est.diagnostics
            row=dict(case=label,method=method,selected=d["selected_quotes"],hard_feasible=d["feasible"],
                     maxent_feasible=d["maxent"]["feasible"],soft_usable=d["soft"].get("usable_soft",False),
                     forward_rel=d["used_forward_rel"],carry_dividend_method=d["dividend_method"],
                     cash_forward=d["cash_schedule_forward"],yield_forward=d["yield_proxy_forward"],
                     **{f"hard_{k}":v for k,v in d["hard"].items() if np.isscalar(v) and k!="feasible"},
                     **{f"soft_{k}":v for k,v in d["soft"].items() if np.isscalar(v)})
            diag_rows.append(row)
            z=est.quotes.copy();z.insert(0,"method",method);z.insert(0,"case",label);quote_frames.append(z)
            z=est.parity.copy();z.insert(0,"method",method);z.insert(0,"case",label);parity_frames.append(z)
            if est.q is not None:
                z=est.kernels.copy();z.insert(0,"method",method);z.insert(0,"case",label);density_frames.append(z)
                z=est.macro_kernel.copy();z.insert(0,"method",method);z.insert(0,"case",label);macro_frames.append(z)
                info_rows.append(dict(case=label,method=method,**est.info))
                if method=="tree":
                    ss=truncation_sensitivity(logs,est,cutoffs=(.0001,.001,.005,.01),grids=(201,401))
                    ss.insert(0,"case",label);sens_frames.append(ss)
    d=pd.DataFrame(diag_rows)
    paths={24:"synthetic_mathematical_american_correction.csv",25:"synthetic_mathematical_q_diagnostics.csv",
           26:"synthetic_mathematical_info.csv",27:"synthetic_mathematical_macro_kernel.csv"}
    pd.concat(quote_frames,ignore_index=True).to_csv(output/"Exp24"/paths[24],index=False)
    pd.concat(parity_frames,ignore_index=True).to_csv(output/"Exp24"/"synthetic_mathematical_parity.csv",index=False)
    d.to_csv(output/"Exp25"/paths[25],index=False)
    if density_frames:
        pd.concat(density_frames,ignore_index=True).to_csv(output/"Exp25"/"synthetic_mathematical_distributions.csv",index=False)
    if info_rows:pd.DataFrame(info_rows).to_csv(output/"Exp26"/paths[26],index=False)
    if sens_frames:pd.concat(sens_frames,ignore_index=True).to_csv(output/"Exp26"/"synthetic_mathematical_truncation.csv",index=False)
    if macro_frames:pd.concat(macro_frames,ignore_index=True).to_csv(output/"Exp27"/paths[27],index=False)
    if density_frames:
        z=pd.concat(density_frames,ignore_index=True);fig,axes=plt.subplots(1,2,figsize=(10,4))
        for label,g in z[z.method=="tree"].groupby("case"):
            axes[0].plot(g.state,g.q/np.gradient(g.state),label=label)
            mask=~g.unstable_local_ratio;axes[1].plot(g.state[mask],g.pricing_kernel[mask],label=label)
        axes[0].set(xlabel="Terminal price / spot",ylabel="Density",title="Synthetic Q")
        axes[1].set(xlabel="Terminal price / spot",ylabel="Kernel",title="Stable-density regions only",yscale="log")
        for ax in axes:ax.legend()
        fig.tight_layout();fig.savefig(output/"Exp27"/"synthetic_mathematical_kernel.png",dpi=140);plt.close(fig)
    for i in [24,25,26,27]:
        fn=output/f"Exp{i}"/"mathematical_verification.md"
        fn.write_text(f"""# Exp{i} mathematical verification only

These are **synthetic American tree prices**, NOT observed market prices or forecasts.
No live/historical options used in this mathematical verification. Three cases:
positive scheduled discrete cash dividend (escrowed CRR), no dividend and
continuous dividend-yield proxy. Same quote intervals used for the same method
under every prior cutoff. Fixed carry forward for each case; independent MaxEnt
uses uniform density with respect to price on the finite grid.

```
{d[['case','method','selected','hard_feasible','maxent_feasible','soft_usable']].to_string(index=False)}
```

Tree uses IV inversions at American bid/mid/ask and 2x-step premium sensitivity;
uncertainty interval contains min/max sampled early exercise premium and
resolution margin of 0.1 basis points of spot. This is model-dependent, not a
confidence interval, and escrowed cash dividends are approximate.
OTM method keeps raw intervals only where model-estimated premium upper bound is
small (max 0.5bp of spot and 20% of spread). Both require at least four OTM quotes
and both call/put coverage. Nonfeasible calibrations are never promoted to hard Q.
Soft fit is an independent candidate with relaxed price constraints only and
hard forward requirement; even a soft candidate satisfying prices is labeled soft.

No future outcomes, investment performance or real cross-sectional conclusion.
""",encoding="utf-8")
    print(d[['case','method','selected','hard_feasible','maxent_feasible','soft_usable']].to_string(index=False))

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description="Synthetic math-only verification, not market data")
    ap.add_argument("--output",default="research_results_stage3")
    ap.add_argument("--verify-math",action="store_true",required=True)
    a=ap.parse_args();verify_math_only(a.output)




