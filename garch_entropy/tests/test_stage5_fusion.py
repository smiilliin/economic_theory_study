"""Stage5 mathematical unit tests; no fabricated market outcomes."""
import unittest
import numpy as np
from scipy.special import rel_entr
from garch_entropy.stage5_fusion import mean_preserving,moments
from garch_entropy.stage3_fusion import geometric_fusion,arithmetic_fusion


class TestMeanPreservingFusion(unittest.TestCase):
    def setUp(self):
        self.s=np.array([.70,.85,.95,1.05,1.15,1.45])
        self.p=np.array([.03,.1,.23,.37,.2,.07])
        self.q=np.array([.11,.20,.31,.24,.10,.04])

    def test_preserves_mean_mass_and_kkt(self):
        for kind in ("geometric","arithmetic"):
            for target in (None,.81,1.01,1.39):
                r,d=mean_preserving(self.s,self.p,self.q,target=target,kind=kind)
                self.assertTrue(d["feasible"])
                self.assertEqual(d["status"],"ok")
                self.assertLess(abs(d["mean_error"]),1e-11)
                self.assertLess(d["kkt_inf"],1e-10)
                self.assertAlmostEqual(r.sum(),1.)
                self.assertTrue(np.all(r>=0))
                self.assertAlmostEqual(r@self.s,self.p@self.s if target is None else target,places=11)

    def test_objective_optimality_and_stationarity(self):
        # Find any independent tangent perturbation preserving total mass and mean.
        s,p,q=self.s,self.p,self.q
        A=np.vstack([np.ones(len(s)),s])
        u=np.arange(len(s),dtype=float)**2
        u-=A.T@np.linalg.solve(A@A.T,A@u)
        u/=np.linalg.norm(u)
        for kind in ("geometric","arithmetic"):
            r,d=mean_preserving(s,p,q,kind=kind)
            base=geometric_fusion(p,q,.2) if kind=="geometric" else arithmetic_fusion(p,q,.2)
            direction=.01*r.min()*u
            for v in (r+direction,r-direction):
                self.assertAlmostEqual(v@s,r@s,places=13)
                self.assertGreater(rel_entr(v,base).sum(),rel_entr(r,base).sum())
                self.assertAlmostEqual(rel_entr(v,base).sum()-rel_entr(r,base).sum(),rel_entr(v,r).sum(),places=12)
            stationarity=np.log(r/base)+d["lambda_tilt"]*s
            self.assertLess(np.ptp(stationarity),1e-10)

    def test_endpoints_and_same_distribution(self):
        r,d=mean_preserving(self.s,self.p,self.q,theta=0.)
        np.testing.assert_allclose(r,self.p,atol=1e-14)
        r,d=mean_preserving(self.s,self.p,self.p)
        np.testing.assert_allclose(r,self.p,atol=1e-14)
        r,d=mean_preserving(self.s,self.p,self.q,theta=1.)
        self.assertAlmostEqual(r@self.s,self.p@self.s,places=12)

    def test_infeasible_support_and_boundary(self):
        s=np.array([.5,1,1.5])
        p=np.array([.8,.2,0.])
        q=np.array([0.,.3,.7])
        r,d=mean_preserving(s,p,q)
        self.assertIsNone(r)
        self.assertFalse(d["feasible"])
        self.assertEqual(d["status"],"infeasible_target_outside_support")
        r,d=mean_preserving(s,p,q,kind="arithmetic")
        self.assertTrue(d["feasible"])
        self.assertAlmostEqual(r@s,p@s)
        r,d=mean_preserving(s,p,q,target=1.)
        np.testing.assert_array_equal(r,[0,1,0])
        self.assertEqual(d["status"],"boundary_limit")
        r,d=mean_preserving(s,p,q,target=.5,kind="arithmetic")
        np.testing.assert_array_equal(r,[1,0,0])
        self.assertEqual(d["status"],"boundary_limit")
        r,d=mean_preserving(s,[1,0,0],[0,0,1])
        self.assertIsNone(r)
        self.assertEqual(d["status"],"infeasible_empty_support")

    def test_missing_q_keeps_p_even_if_shrink_target_differs(self):
        r,d=mean_preserving(self.s,self.p,None,target=1.20)
        np.testing.assert_array_equal(r,self.p/self.p.sum())
        self.assertEqual(d["status"],"fallback_P_missing_Q")
        self.assertFalse(d["mean_preserved"])
        self.assertFalse(d["q_available"])
        self.assertNotEqual(d["mean_error"],0.)

    def test_tiny_probabilities_stable(self):
        s=np.array([.5,1.,1.5])
        p=np.array([1e-300,1.,1e-300])
        q=np.array([1e-280,1.,1e-310])
        r,d=mean_preserving(s,p,q,target=1.4)
        self.assertTrue(d["feasible"])
        self.assertAlmostEqual(r@s,1.4,places=10)
        self.assertTrue(np.all(np.isfinite(r)))
        self.assertLess(d["kkt_inf"],1e-10)

    def test_arithmetic_moment_decomposition(self):
        t=.2
        mp=moments(self.s,self.p)
        mq=moments(self.s,self.q)
        r=arithmetic_fusion(self.p,self.q,t)
        mr=moments(self.s,r)
        self.assertAlmostEqual(mr["mean"],(1-t)*mp["mean"]+t*mq["mean"])
        self.assertAlmostEqual(mr["variance"],(1-t)*mp["variance"]+t*mq["variance"]+t*(1-t)*(mp["mean"]-mq["mean"])**2)
        self.assertLessEqual(mr["es_return"],mr["var_return"])

    def test_invalid_inputs(self):
        for kind in ("blank","geometric"):
            with self.assertRaises(ValueError):
                mean_preserving(self.s[::-1],self.p,self.q,kind=kind)
        with self.assertRaises(ValueError):
            mean_preserving(self.s,self.p,self.q,theta=2.)
        with self.assertRaises(ValueError):
            mean_preserving(self.s,self.p,self.q,target=np.nan)

if __name__=="__main__":
    unittest.main()

