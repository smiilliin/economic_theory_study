import unittest
import numpy as np
from garch_entropy.stage5_matching import (N,vertices,clean_weight,exposure_ew,validate_weight,
  covar,cvar_gradient,vol_gradient,risk_match,turnover_interval,turnover_match,TTOL,CTOL,VTOL)
from garch_entropy.stage3_portfolio import trade

class MatchingTests(unittest.TestCase):
    def test_vertices_and_risk_gradient(self):
        a=.91;V=vertices(a)
        self.assertTrue(all(validate_weight(w,a) for w in V))
        rng=np.random.default_rng(7);R=rng.normal(0,.05,(200,N));p=np.full(len(R),1/len(R));w=exposure_ew(a)
        C=covar(R,p);eps=1e-7
        for fn in (lambda w:vol_gradient(C,w),lambda w:cvar_gradient(R,p,w)):
            x,g=fn(w)
            finite=(fn(w+eps*np.eye(N)[0])[0]-fn(w-eps*np.eye(N)[0])[0])/(2*eps)
            self.assertAlmostEqual(g[0],finite,places=6)
    def test_cvar_and_vol_exact(self):
        rng=np.random.default_rng(202);R=rng.normal(0,.07,(256,N));p=np.full(len(R),1/len(R))
        a=.79;ref=clean_weight([.3,.3,.19,0,0,0,.21],a);center=exposure_ew(a);C=covar(R,p)
        for kind,tol in (("vol",VTOL),("cvar",CTOL)):
            w,d=risk_match(kind,R,p,C,ref,a,center,vertices(a))
            self.assertTrue(d["matched"])
            self.assertLessEqual(abs(d["match_error"]),tol)
            self.assertTrue(validate_weight(w,a))
            self.assertLessEqual(d["feasible_min"],d["target_metric"]+tol)
            self.assertGreaterEqual(d["feasible_max"],d["target_metric"]-tol)
    def test_turnover_exact_and_infeasible_clipping(self):
        a=.75;current=np.array([.34,.05,.10,.05,.05,.05,.36]);V=vertices(a);fee=.003
        interval=turnover_interval(current,a,fee,V)
        self.assertLess(interval[1],interval[3])
        target=(interval[1]+interval[3])/2
        for desired,matched in ((target,True),(interval[3]+.2,False),(max(0,interval[1]-.01),False)):
            w,d=turnover_match(current,a,fee,desired,exposure_ew(a),V,interval)
            s,t=trade(current,w,fee)
            self.assertEqual(d["matched"],matched)
            self.assertLessEqual(abs(t-d["selected_turnover"]),TTOL)
            self.assertAlmostEqual(s+fee*t,1.,places=10)
            self.assertTrue(validate_weight(w,a))
    def test_shared_turnover_interval(self):
        a=.85;V=vertices(a);fee=.001
        u=np.array([.15,.25,.10,.05,.10,.05,.30]);v=np.array([.1,.1,.1,.2,.2,.1,.2])
        i=turnover_interval(u,a,fee,V);j=turnover_interval(v,a,fee,V)
        lo=max(i[1],j[1]);hi=min(i[3],j[3]);self.assertLess(lo,hi);target=(lo+hi)/2
        _,di=turnover_match(u,a,fee,target,exposure_ew(a),V,i)
        _,dj=turnover_match(v,a,fee,target,exposure_ew(a),V,j)
        self.assertTrue(di["matched"] and dj["matched"])
        self.assertAlmostEqual(di["actual_turnover"],dj["actual_turnover"],places=7)
if __name__=="__main__":unittest.main()
