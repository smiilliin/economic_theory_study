import numpy as np
from garch_entropy.stage5_sensitivity import scenarios, distances, perturb, policy, compare, safe
from garch_entropy.stage3_physical import joint_marginal_scenarios, gaussian_corr

def fixture():
    rng=np.random.default_rng(43);hist=rng.normal(0,.02,(100,6))
    s=np.array([.9,1.01,1.1]);p=np.array([.2,.6,.2])
    m=[(s,p)]*6;C=gaussian_corr(hist);cash=.003
    A=scenarios(m,C,cash,paths=512)
    return hist,m,C,cash,A

def test_exact_stage4_rank_coupling():
    hist,m,C,cash,A=fixture()
    R,_,_=joint_marginal_scenarios(m,hist,paths=512,seed=702,cash_return=cash)
    np.testing.assert_array_equal(A,R)

def test_zero_denominator_and_invariant_ew():
    _,m,C,cash,A=fixture()
    w,j,u=distances(A,A)
    assert (w,j,u)==(0,0,0)
    r=compare(A,A,safe(A,"A00_EW",21,.3),"A00_EW",21,.3,(w,j,u),{})
    assert r["weight_L1"]==0 and r["zero_W1"] and np.isnan(r["L1_over_marginalW1"])

def test_mean_and_variance_perturbations():
    _,m,C,cash,A=fixture()
    B=perturb(A,m,C,cash,"mean_shift",.005)
    np.testing.assert_allclose(B[:,:-1].mean(0)-A[:,:-1].mean(0),[.005,-.005]*3,atol=1e-12)
    V=perturb(A,m,C,cash,"variance_scale",1.2)
    np.testing.assert_allclose(V.mean(0),A.mean(0),atol=1e-12)
    np.testing.assert_allclose(V[:,:-1].var(0),1.2*A[:,:-1].var(0))

def test_correlation_psd_and_marginal_preserved():
    _,m,C,cash,_=fixture();A=scenarios(m,C,cash)
    for k in [-.2,.2]:
        B=perturb(A,m,C,cash,"correlation_mix",k)
        np.testing.assert_allclose(np.sort(B,axis=0),np.sort(A,axis=0))
        assert np.linalg.eigvalsh(np.cov(B[:,:-1],rowvar=False)).min()>-1e-12
        assert distances(A,B)[0]<1e-12

def test_operators_and_caps():
    _,m,C,cash,A=fixture()
    for cap in [.3,1.]:
        for op in ["A00_EW","A02_VolTarget12","A03_MV","A04_CRRA","A05_Entropic","A06_DRO","A07_RiskyMinVar","A12_CRRA_KL_EW"]:
            w,_,_=policy(A,op,21,cap)
            assert abs(w.sum()-1)<1e-7 and w.min()>=-1e-7 and w[:-1].max()<=cap+1e-7
