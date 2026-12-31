import unittest
import numpy as np
from scipy.optimize import check_grad
from garch_entropy.stage5_risk import allocate,covariance,cvar,minvar_loss,log_variance_loss,cvar_epigraph_loss

class AllocationRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(12)
        cls.R=rng.normal(.005,.05,(1024,7));cls.R[:,-1]=.003
        cls.p=np.ones(len(cls.R))/len(cls.R)
    def test_all_operators(self):
        for k in ["minvar","riskparity","mincvar","cvarbudget","wasserstein"]:
            w,d=allocate(self.R,self.p,k)
            self.assertAlmostEqual(w.sum(),1.,places=9)
            self.assertAlmostEqual(w[:-1].sum(),6/7,places=9)
            self.assertTrue(np.all(w>=-1e-9));self.assertLessEqual(max(w[:-1]),.30000001)
            self.assertTrue(d["success"]);self.assertLess(d["kkt_residual"],2e-3)
            self.assertAlmostEqual(sum(d["total_variance_contributions"]),1.,places=8)
            self.assertAlmostEqual(sum(d["total_cvar_contributions"]),d["cvar"],places=8)
    def test_fractional_tail(self):
        self.assertAlmostEqual(cvar(np.array([1.,2.,4.]),np.array([.6,.3,.1]),alpha=.8),3.)
    def test_diagonal_variance_riskparity(self):
        # Orthogonal symmetric two-point returns; variance exactly diagonal.
        sd=np.array([.03,.04,.05,.06,.07,.08])
        R=np.column_stack((np.array(np.meshgrid(*[[-1,1]]*6)).T.reshape(-1,6)*sd,np.zeros(64)))
        p=np.ones(64)/64
        a=.6
        w,_=allocate(R,p,"minvar",exposure=a)
        expected=a*sd**-2/(sd**-2).sum()
        np.testing.assert_allclose(w[:-1],expected,atol=1e-6)
        w,d=allocate(R,p,"riskparity",exposure=a)
        expected=a*sd**-1/(sd**-1).sum()
        np.testing.assert_allclose(w[:-1],expected,atol=1e-6)
        self.assertLess(d["risk_budget_max_abs_error"],1e-5)
    def test_cvar_budget_equal_symmetric(self):
        R=np.column_stack((np.array(np.meshgrid(*[[-1,1]]*6)).T.reshape(-1,6)*.04,np.zeros(64)))
        p=np.ones(64)/64
        w,d=allocate(R,p,"cvarbudget")
        np.testing.assert_allclose(w,np.ones(7)/7,atol=1e-5)
        self.assertLess(d["risk_budget_max_abs_error"],1e-4)
    def test_wasserstein_zero(self):
        w,_=allocate(self.R,self.p,"mincvar")
        v,_=allocate(self.R,self.p,"wasserstein",radius=0.)
        np.testing.assert_allclose(w,v,atol=1e-9)
    def test_wasserstein_exact_adversary(self):
        a=.8;alpha=.95;radius=.001
        w,d=allocate(self.R,self.p,"wasserstein",exposure=a,alpha=alpha,radius=radius)
        nominal,q=cvar(-self.R@w,self.p,alpha,True)
        tau=1-alpha;tail_mass=tau*q
        # Move the worst tail by the full transport budget in coordinate
        # with maximum portfolio loading. SGOV remains fixed.
        changed=self.R.copy();changed[:,np.argmax(w[:-1])]-=radius/tau
        p2=np.r_[self.p-tail_mass,tail_mass]
        R2=np.vstack((self.R,changed))
        realized=cvar(-R2@w,p2,alpha)
        self.assertAlmostEqual(realized,d["robust_cvar"],places=10)
        self.assertAlmostEqual(realized,nominal+radius*w[:-1].max()/tau,places=10)
    def test_gradient(self):
        C=covariance(self.R,self.p);wr=np.full(6,.1);a=.6
        for fn,x in [(lambda x:minvar_loss(x,C,a,.01),wr),
                     (lambda x:log_variance_loss(x,C[:-1,:-1]/.002,np.ones(6)/6),wr+.4),
                     (lambda x:cvar_epigraph_loss(x,np.ones(6)/6),np.r_[wr+.4,.2])]:
            self.assertLess(check_grad(lambda x:fn(x)[0],lambda x:fn(x)[1],x),1e-6)
    def test_invalid_exposure(self):
        with self.assertRaises(ValueError):allocate(self.R,self.p,"minvar",exposure=1.,cap=.1)

if __name__=="__main__":unittest.main()

