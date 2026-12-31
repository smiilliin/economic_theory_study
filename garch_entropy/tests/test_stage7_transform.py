import unittest
import numpy as np
from garch_entropy.stage7_transform import covariance_calibration,calibrate,weighted_covariance,empirical_forecast_scores

class TransformTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1)
        x=rng.normal(.01,.04,(512,5));x[:,1]+=.5*x[:,0]
        x[:,-1]=.001+.01*x[:,0]+rng.normal(0,.002,len(x))
        self.R=x;self.p=np.linspace(1,3,len(x));self.p/=self.p.sum()
        self.f=np.array([.5,1.5,.9,2.])

    def test_covariance_psd_diag_corr_identity(self):
        _,S=weighted_covariance(self.R,self.p)
        T,d=covariance_calibration(S,self.f)
        allf=np.r_[self.f,1.]
        np.testing.assert_allclose(T,np.sqrt(allf)[:,None]*S*np.sqrt(allf)[None,:],atol=1e-14)
        self.assertTrue(d["psd"]);self.assertLess(d["corr_target_error"],1e-12)
        np.testing.assert_allclose(np.diag(T),np.diag(S)*allf,atol=1e-14)
        T0,d0=covariance_calibration(S,np.ones(len(S)-1))
        np.testing.assert_array_equal(T0,S);self.assertTrue(d0["alpha0_identity"])

    def test_linear_exact_and_input_immutable(self):
        orig=self.R.copy();mu,S=weighted_covariance(orig,self.p)
        for shrink in [0.,.25,1.]:
            new,d=calibrate(self.R,self.p,self.f,"linear",shrink)
            self.assertTrue(d["feasible"],d)
            np.testing.assert_array_equal(new[:,-1],orig[:,-1])
            np.testing.assert_array_equal(orig,self.R)
            mu1,S1=weighted_covariance(new,self.p)
            target,_=covariance_calibration(S,self.f,shrink)
            np.testing.assert_allclose(mu1,mu,atol=1e-13)
            np.testing.assert_allclose(S1,target,atol=1e-12)

    def test_support_violation_and_log(self):
        R=np.array([[-.9,.001],[.1,.001]])
        p=np.ones(2)/2
        linear,d=calibrate(R,p,[4.],"linear")
        self.assertIsNone(linear);self.assertFalse(d["feasible"])
        self.assertEqual(d["support_violation_count"],1)
        self.assertAlmostEqual(d["support_violation_probability"],.5)
        new,d=calibrate(R,p,[4.],"log")
        self.assertTrue(d["feasible"]);self.assertTrue((new>-1).all())
        np.testing.assert_allclose(p@new,p@R)
        self.assertTrue(d["log_space_covariance_approximation"])
        self.assertGreater(d["relative_variance_error"],1e-3)

    def test_identity_exact_both_modes(self):
        for mode in ["linear","log"]:
            new,d=calibrate(self.R,self.p,np.ones(4),mode)
            np.testing.assert_array_equal(new,self.R)
            self.assertTrue(d["alpha0_identity"])
            self.assertEqual(d["mean_error"],0.)
            self.assertEqual(d["covariance_error"],0.)

    def test_log_shrink_fixed_cash(self):
        new,d=calibrate(self.R,self.p,self.f,"log",.2)
        self.assertTrue(d["feasible"]);self.assertTrue((new>-1).all())
        np.testing.assert_allclose(self.p@new,self.p@self.R,atol=1e-12)
        np.testing.assert_array_equal(new[:,-1],self.R[:,-1])

    def test_rank_deficient_shrink_explicit(self):
        x=self.R[:,0]
        R=np.column_stack((x,x,np.ones(len(x))*.001))
        new,d=calibrate(R,self.p,[1.,1.],"linear",.2)
        self.assertIsNone(new);self.assertFalse(d["feasible"])
        self.assertIn("rank",d["error"])

    def test_weighted_crps_and_fractional_es(self):
        x=np.array([-.2,-.1,.1]);p=np.array([.02,.05,.93]);y=-.15
        d=empirical_forecast_scores(x,p,y)
        brute=p@abs(x-y)-.5*np.sum(p[:,None]*p[None,:]*abs(x[:,None]-x[None,:]))
        self.assertAlmostEqual(d["crps"],brute)
        self.assertAlmostEqual(d["es_return"],-.14)
        self.assertAlmostEqual(d["var_return"],-.1)
        self.assertAlmostEqual(d["brier"],(.07-1)**2)
        self.assertAlmostEqual(d["quantile_loss"],.95*.05)

    def test_fz_scoring_truth(self):
        x=np.array([-.2,-.1,.1,.3]);p=np.array([.04,.06,.4,.5])
        truthful=sum(pi*empirical_forecast_scores(x,p,y)["joint_var_es_fz_exp"] for y,pi in zip(x,p))
        shifted=sum(pi*empirical_forecast_scores(x+.1,p,y)["joint_var_es_fz_exp"] for y,pi in zip(x,p))
        self.assertLess(truthful,shifted)
        positive=empirical_forecast_scores(np.array([.01,.02]),np.ones(2)/2,.02)
        self.assertIsNone(positive["joint_var_es_fz0"])
        self.assertTrue(np.isfinite(positive["joint_var_es_fz_exp"]))

if __name__=="__main__":unittest.main()

