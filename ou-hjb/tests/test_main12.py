import unittest
from dataclasses import replace

import torch

from ou_hjb.main10 import CFG, MacroModel, ValueNetwork, hjb_residual
from ou_hjb.main12 import LogValueNetwork, log_derivatives, log_hjb_residual, log_policy


class _AnalyticMertonLogValue(torch.nn.Module):
    def __init__(self, horizon: float, rate: float):
        super().__init__()
        self.horizon = horizon
        self.rate = rate

    def forward(self, t, z):
        return self.rate * (self.horizon-t)


class Main12Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = replace(CFG, iterations=2, seed=321)

    def test_exact_terminal_condition(self):
        model = LogValueNetwork(self.cfg).double()
        t = torch.full((7,), self.cfg.horizon, dtype=torch.float64)
        z = torch.randn(7, 2, dtype=torch.float64)
        g = model(t, z)
        self.assertTrue(torch.equal(g, torch.zeros_like(g)))
        self.assertTrue(torch.equal(torch.exp(g), torch.ones_like(g)))

    def test_log_pde_matches_original_pde_divided_by_G(self):
        torch.manual_seed(88)
        log_model = LogValueNetwork(self.cfg).double()
        direct_model = ValueNetwork(self.cfg).double()
        direct_model.load_state_dict(log_model.state_dict())
        econ = MacroModel(self.cfg)
        t = torch.linspace(.1, self.cfg.horizon-.1, 11, dtype=torch.float64)
        z = torch.randn(11, 2, dtype=torch.float64)*.4
        G, direct_policy, direct_residual = hjb_residual(direct_model, econ, t, z, create_graph=False)
        g, log_result_policy, log_residual = log_hjb_residual(log_model, econ, t, z, create_graph=False)
        self.assertLess(float(torch.max(torch.abs(log_residual-direct_residual/G)).detach()), 2e-10)
        self.assertLess(float(torch.max(torch.abs(log_result_policy-direct_policy)).detach()), 2e-10)
        self.assertTrue(torch.all(G > 0))
        self.assertTrue(torch.allclose(torch.log(G), g, atol=1e-12, rtol=1e-12))

    def test_gradient_identity(self):
        model = LogValueNetwork(self.cfg).double()
        t = torch.tensor([.3, 2.1, 5.0], dtype=torch.float64)
        z = torch.tensor([[.1, -.2], [.4, .3], [-.1, .5]], dtype=torch.float64)
        _, _, g, _, grad_g, _ = log_derivatives(model, t, z, False)
        t2 = t.clone().requires_grad_(True)
        z2 = z.clone().requires_grad_(True)
        G = torch.exp(model(t2, z2))
        grad_G = torch.autograd.grad(G.sum(), z2)[0]
        self.assertTrue(torch.allclose(grad_g, grad_G/G[:, None], atol=1e-12, rtol=1e-12))

    def test_merton_exact_policy_and_hjb(self):
        cfg = replace(self.cfg, beta_mu=tuple((0.0, 0.0) for _ in self.cfg.tickers),
            macro_mean=(0.0, 0.0), log_diag_ts=(0.0,)*len(self.cfg.tickers),
            log_diag_cs=(0.0,)*len(self.cfg.tickers), lower_ts=(0.0,)*len(self.cfg.lower0),
            lower_cs=(0.0,)*len(self.cfg.lower0),
            shock_correlation=tuple((0.0, 0.0) for _ in self.cfg.tickers))
        econ = MacroModel(cfg)
        z = torch.randn(13, 2, dtype=torch.float64)
        zeros = torch.zeros((13, 2), dtype=torch.float64)
        mu, sigma, _, _ = econ.opportunities(z)
        expected = torch.linalg.solve(sigma, mu.unsqueeze(-1)).squeeze(-1)/cfg.gamma
        actual = log_policy(econ, z, zeros)
        self.assertLess(float(torch.max(torch.abs(actual-expected))), 1e-12)
        p = 1-cfg.gamma
        solved = torch.linalg.solve(sigma[0], mu[0])
        rate = (-cfg.discount_rate+p*cfg.risk_free_rate
                +p/(2*cfg.gamma)*(mu[0]*solved).sum()).item()
        model = _AnalyticMertonLogValue(cfg.horizon, rate)
        t = torch.linspace(0, cfg.horizon*.999, 13, dtype=torch.float64)
        _, _, residual = log_hjb_residual(model, econ, t, z, create_graph=False)
        self.assertLess(float(torch.max(torch.abs(residual)).detach()), 1e-12)


if __name__ == "__main__":
    unittest.main()
