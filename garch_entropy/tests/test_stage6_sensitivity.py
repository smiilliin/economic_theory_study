import numpy as np
from garch_entropy.stage6_sensitivity import (covariance,covariance_perturb,shift_budget,
    metrics,evaluate,OPS,EW,EXPOSURES)

def test_psd_and_variance():
    rng=np.random.default_rng(123);R=rng.normal(size=(4096,7))*.02
    C=covariance(R)
    for kind,size in [('variance_global',.8),('variance_cross_section',.3),
                      ('correlation_mix',-.2),('correlation_mix',.2)]:
        K=covariance_perturb(C,kind,size)
        assert np.linalg.eigvalsh(K).min()>=-1e-10
        if kind=='correlation_mix':np.testing.assert_allclose(np.diag(K),np.diag(C))
    np.testing.assert_allclose(covariance_perturb(C,'variance_global',1.2),1.2*C)

def test_missing_signal_multiplier():
    b=np.array([1,2,3,4,5,6.]);b=b/b.sum()
    mask=np.array([True,False,True,False,False,True])
    x=shift_budget(b,mask,.25)
    np.testing.assert_allclose((x/b)[~mask],np.full(3,(x/b)[~mask][0]))
    assert np.isclose(x.sum(),1) and np.all(x>0)
    np.testing.assert_array_equal(shift_budget(b,np.zeros(6,bool),1.),b)

def test_all_operators_ignore_mean_and_obey_constraints():
    C=np.diag(np.linspace(.002,.008,6))+.001*np.ones((6,6))
    old=np.r_[np.zeros(6),1.]
    for a in EXPOSURES:
        for op in OPS:
            b=shift_budget(EW,np.ones(6,bool),.5) if 'Information' in op else EW
            w,d=evaluate(C,b,op,a,old,mean=np.zeros(6))
            x,_=evaluate(C,b,op,a,old,mean=np.array([1,-1]*3)*.1)
            np.testing.assert_allclose(w,x,atol=1e-10)
            assert abs(w.sum()-1)<1e-7 and abs(w[:-1].sum()-a)<1e-7
            assert w[:-1].max()<=.3000001 and d['contribution_sum_residual']<1e-10

def test_entropy_domain_and_rp_erb():
    C=np.diag(np.linspace(.002,.008,6))+.001*np.ones((6,6))
    old=np.r_[np.zeros(6),1.]
    w,d=evaluate(C,EW,'UniformRP',6/7,old)
    x,e=evaluate(C,EW,'UniformERB',6/7,old)
    assert np.linalg.norm(w-x,ord=1)<1e-4
    assert abs(e['normalized_risk_entropy']-1)<1e-6
    S=np.eye(6);S[0,1]=S[1,0]=-.8
    v=np.array([.05,.4,.1375,.1375,.1375,.1375])
    m=metrics(S,np.r_[v,0.],EW)
    assert m['negative_rc']>0 and np.isnan(m['tracking_kl']) and np.isnan(m['risk_entropy'])
