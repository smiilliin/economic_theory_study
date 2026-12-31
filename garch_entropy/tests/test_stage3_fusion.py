"""Synthetic mathematical tests only. No claim about real market forecasting."""
import unittest
from datetime import datetime, timezone, timedelta
import numpy as np
from scipy.special import rel_entr
from scipy.integrate import quad
from garch_entropy.stage3_fusion import (
    THETA_GRID, arithmetic_fusion, geometric_fusion, macroscopic_fusion, partition,
    fusion_grid, fusion_information, dynamic_theta, performance_theta, MaturedScore,
    forecast_scores, distribution_summary, discrete_crps, randomized_discrete_pit,
    score_summary, score_matured_forecast,
)

class TestProbabilityFusion(unittest.TestCase):
    def setUp(self):
        self.s = np.array([.6,.82,.95,1.05,1.21,1.4])
        self.p = np.array([.04,.11,.40,.22,.2,.03])
        self.q = np.array([.12,.20,.29,.19,.14,.06])

    def test_grid_endpoints_and_mass(self):
        models = fusion_grid(self.s,self.p,self.q)
        self.assertEqual(len(models),4*len(THETA_GRID))
        for (method,t),r in models.items():
            self.assertAlmostEqual(r.sum(),1)
            self.assertTrue(np.all(r>=0))
            if t==0:
                np.testing.assert_allclose(r,self.p)
            if t==1 and method in ("geometric","arithmetic"):
                np.testing.assert_allclose(r,self.q)

    def test_geometric_is_reverse_kl_barycenter(self):
        p,q = self.p,self.q
        t = .35
        r = geometric_fusion(p,q,t)
        def cost(x):
            return (1-t)*rel_entr(x,p).sum()+t*rel_entr(x,q).sum()
        rng = np.random.default_rng(17)
        self.assertLess(cost(r),cost(p))
        self.assertLess(cost(r),cost(q))
        for x in rng.dirichlet(np.ones(len(p)),size=50):
            # Objective minus minimum is exactly KL(x||r).
            self.assertAlmostEqual(cost(x)-cost(r),rel_entr(x,r).sum(),places=13)

    def test_arithmetic_is_forward_kl_barycenter(self):
        t = .2
        p,q = self.p,self.q
        r = arithmetic_fusion(p,q,t)
        def cost(x):
            return (1-t)*rel_entr(p,x).sum()+t*rel_entr(q,x).sum()
        for x in np.random.default_rng(43).dirichlet(np.ones(len(p)),size=25):
            self.assertAlmostEqual(cost(x)-cost(r),rel_entr(r,x).sum(),places=13)

    def test_support_and_rare_probabilities(self):
        p = np.array([0.,1e-300,.5,.5,0])
        q = np.array([.2,1e-240,.8,0.,0.])
        self.assertEqual(geometric_fusion(p,q,.5)[0],0.)
        self.assertGreater(geometric_fusion(p,q,.5)[1],0.)
        self.assertEqual(geometric_fusion(p,q,.5)[3],0.)
        np.testing.assert_allclose(geometric_fusion(p,q,0.),p)
        np.testing.assert_allclose(geometric_fusion(p,q,1.),q)
        np.testing.assert_allclose(arithmetic_fusion([1,0],[0,1],.5),[.5,.5])
        with self.assertRaises(ValueError):
            geometric_fusion([1,0],[0,1],.5)
        for bad in [[1.1,-.1],[.1,.1],[np.nan,1]]:
            with self.assertRaises(ValueError):
                geometric_fusion(bad,[.5,.5],.25)
        with self.assertRaises(ValueError):
            geometric_fusion([1],[1],1.1)

    def test_macro_bin_weights_and_p_conditionals(self):
        for scheme in ("fixed","quantile","standardized"):
            edges,i = partition(self.s,self.p,scheme)
            pp = np.bincount(i,weights=self.p,minlength=len(edges)+1)
            qq = np.bincount(i,weights=self.q,minlength=len(edges)+1)
            for theta in (.2,1):
                r = macroscopic_fusion(self.s,self.p,self.q,theta,scheme)
                rr = np.bincount(i,weights=r,minlength=len(edges)+1)
                np.testing.assert_allclose(rr,geometric_fusion(pp,qq,theta))
                for k in np.flatnonzero(rr>0):
                    np.testing.assert_allclose(r[i==k]/rr[k],self.p[i==k]/pp[k])
        r=macroscopic_fusion(self.s,self.p,self.q,1.,edges=[0.])
        self.assertFalse(np.allclose(r,self.q))

    def test_macro_missing_conditional_and_disjoint_micro_support(self):
        s=np.array([.7,.8,1.1,1.2])
        p=np.array([.5,0.,.5,0.])
        q=np.array([0.,.5,0.,.5])
        with self.assertRaises(ValueError):
            geometric_fusion(p,q,.3)
        np.testing.assert_allclose(macroscopic_fusion(s,p,q,.3,edges=[0.]),p)
        with self.assertRaises(ValueError):
            macroscopic_fusion(s,[1,0,0,0],[0,0,1,0],1.,edges=[0.])

    def test_information_is_current_not_performance(self):
        d=fusion_information(self.s,self.p,self.q)
        self.assertEqual(set(d),{"cg_kl","js","vol"})
        self.assertGreater(d["cg_kl"],0)
        self.assertGreater(d["js"],0)
        self.assertGreater(d["vol"],0)


class TestPastOnlyMappings(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,31,12,tzinfo=timezone.utc)

    def test_dynamic_rules_ignore_future_and_equal_timestamp(self):
        now=self.now
        recent=[dict(as_of=now-timedelta(days=i+1),cg_kl=i,js=i,vol=i,quality=i/10,regime=i) for i in range(8)]
        future=[dict(as_of=now+timedelta(days=i),cg_kl=-99,js=-99,vol=-99,quality=-99,regime=-99) for i in range(3)]
        for signal in ("cg_kl","js","vol","quality","regime"):
            current={signal:5.5}
            inc=dynamic_theta(current,recent,now,signal)
            mutated=dynamic_theta(current,recent+future,now,signal)
            self.assertEqual(inc,mutated)
            dec=dynamic_theta(current,recent,now,signal,"decreasing")
            self.assertEqual(inc["history_n"],8)
            self.assertAlmostEqual(inc["theta"]+dec["theta"],.5)
        self.assertEqual(dynamic_theta({"cg_kl":9},[],now,"cg_kl")["theta"],.2)
        self.assertEqual(dynamic_theta({"cg_kl":9},recent,now,"cg_kl",quality=0.)["theta"],0.)
        self.assertEqual(dynamic_theta({"cg_kl":9},recent,now,"cg_kl")["theta"],.5)
        with self.assertRaises(ValueError):
            dynamic_theta({"cg_kl":9},recent,now.replace(tzinfo=None),"cg_kl")

    def test_performance_requires_stored_prior_matured_aligned_scores(self):
        now=self.now
        grid=(0.,.2,.5)
        hist=[]
        for i in range(6):
            f=now-timedelta(days=50+i)
            m=f+timedelta(days=21)
            hist.extend(MaturedScore(f,m,m,t,abs(.5-t),series="synthetic_test") for t in grid)
        selected=performance_theta(hist,now,grid,min_matured=6)
        self.assertEqual(selected["theta"],.5)
        self.assertEqual(selected["history_n"],6)
        # Forecasts matured but unreleased until >= now must be ignored.
        future=[]
        for i in range(20):
            f=now-timedelta(days=30+i)
            m=f+timedelta(days=21)
            future.extend(MaturedScore(f,m,now,t,1000*t,series="synthetic_future") for t in grid)
        self.assertEqual(performance_theta(hist+future,now,grid,min_matured=6),selected)
        self.assertEqual(performance_theta(hist[:2],now,grid,min_matured=1)["history_n"],0)
        self.assertEqual(performance_theta(hist[:2],now,grid,min_matured=1)["theta"],.2)

    def test_information_not_yet_available_rejected(self):
        with self.assertRaises(ValueError):
            dynamic_theta(dict(as_of=self.now+timedelta(seconds=1),cg_kl=.3),[],self.now,"cg_kl")

    def test_infinite_log_loss_retained_in_comparison(self):
        f=self.now-timedelta(days=3)
        m=f+timedelta(days=1)
        scores=[MaturedScore(f,m,m,t,e) for t,e in [(0.,1),(.2,0),(.5,np.inf)]]
        d=performance_theta(scores,self.now,(0.,.2,.5),min_matured=1)
        self.assertEqual(d["theta"],.2)
        self.assertTrue(np.isinf(d["mean_loss"][.5]))


class TestProperForecastScoring(unittest.TestCase):
    def test_uniform_analytic_values(self):
        a=forecast_scores([.5],[1],.25,downside_threshold=.4,alpha=.05,bin_edges=[0.,1.])
        self.assertAlmostEqual(a["nlpd"],0.)
        self.assertAlmostEqual(a["crps"],(.25**3+.75**3)/3)
        self.assertAlmostEqual(a["pit"],.25)
        self.assertAlmostEqual(a["brier"],.6**2)
        self.assertAlmostEqual(a["var_return"],.05)
        self.assertAlmostEqual(a["es_return"],.025)
        self.assertEqual(a["var_exceedance"],0.)
        self.assertTrue(np.isnan(a["volatility_squared_error"]))

    def test_zero_density_and_outside_support(self):
        z=forecast_scores([.5],[1],2.,bin_edges=[0,1])
        self.assertTrue(z["support_breach"])
        self.assertTrue(np.isinf(z["nlpd"]))
        self.assertEqual(z["pit"],1.)
        self.assertAlmostEqual(z["crps"],4/3)
        z=forecast_scores([.5,1.5,2.5],[.5,0.,.5],1.5,bin_edges=[0,1,2,3])
        self.assertFalse(z["support_breach"])
        self.assertTrue(z["zero_density"])
        self.assertTrue(np.isinf(z["nlpd"]))

    def test_histogram_crps_against_numeric_integral(self):
        x=np.array([-.25,.02,.8])
        e=np.array([-.5,-.1,.2,1.5])
        p=np.array([.2,.65,.15])
        def F(z):
            return p@np.clip((z-e[:-1])/np.diff(e),0.,1.)
        for y in (-.8,-.25,.01,.8,2.):
            res=forecast_scores(x,p,y,bin_edges=e)
            lo=min(y,e[0]);hi=max(y,e[-1])
            breakpoints=sorted(set([y]+e.tolist()))
            expected=quad(lambda z:(F(z)-float(z>=y))**2,lo,hi,points=breakpoints)[0]
            self.assertAlmostEqual(res["crps"],expected,places=12)

    def test_discrete_summary_pit_and_crps(self):
        x=np.array([0.,1.]);p=np.array([.5,.5])
        self.assertAlmostEqual(discrete_crps(x,p,.25),.25)
        self.assertAlmostEqual(randomized_discrete_pit(x,p,1.,.4),.7)
        d=distribution_summary(x,p,downside_threshold=.5,alpha=.75)
        self.assertAlmostEqual(d["var_return"],1.)
        self.assertAlmostEqual(d["es_return"],1/3)
        self.assertAlmostEqual(d["p_down"],.5)

    def test_maturity_gate(self):
        f=datetime(2026,12,1,tzinfo=timezone.utc)
        m=f+timedelta(days=21)
        o=m+timedelta(minutes=5)
        kwargs=dict(forecast_at=f,maturity_at=m,observed_at=o,bin_edges=[0.,1.])
        with self.assertRaises(ValueError):
            score_matured_forecast([.5],[1.],.3,as_of=m,**kwargs)
        self.assertAlmostEqual(score_matured_forecast([.5],[1.],.3,as_of=o,**kwargs)["pit"],.3)

    def test_separate_path_vol_and_aggregate(self):
        s=forecast_scores([.5],[1],.1,bin_edges=[0,1],predicted_vol=.1,realized_vol=.3)
        self.assertAlmostEqual(s["volatility_squared_error"],.04)
        self.assertAlmostEqual(score_summary([s])["volatility_rmse"],.2)
        self.assertEqual(score_summary([])["status"],"no_matured_forecasts")
        with self.assertRaises(ValueError):
            forecast_scores([.5],[1],.1,bin_edges=[0,1],predicted_vol=.1)

if __name__=="__main__":
    unittest.main()

