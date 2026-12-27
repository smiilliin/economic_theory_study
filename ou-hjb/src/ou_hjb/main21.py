"""Backward supervised Bellman fitting on the original Main18 calendar."""
from copy import deepcopy
from dataclasses import fields
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from . import main9 as old, main15 as prev, main17 as ito, main18 as b
from . import main19 as qp, main20 as warm

OUT = prev.OUT.parent/"main21_backward_bellman"
GRID = tuple(range(0, 504, 5))+(504,)
AUDIT = (0, 1, 2, 3, 4, 25, 50, 75, 95, 100)
COUNT, STEPS, PATHS = 768, 36, 8


class Slice(b.Value):
    def forward(self, tau, w, x):
        z = torch.cat([tau[..., None]-1, 2*w-1, x], -1)
        return tau*torch.exp(.1*tau*self.layers(z).squeeze(-1))


def batch(s, k, n, paths, seed, cfg):
    _, w, market, z = b.sample(s, n, paths, torch.Generator().manual_seed(seed), cfg)
    return torch.full((n,), 504-GRID[k]), w, market, z


def independent(data, seed, paths):
    return (*data[:3], b.shocks(len(data[0]), paths, torch.Generator().manual_seed(seed)))


def target(nxt, data, dynamic, cfg):
    prepared = b.prepare(nxt, data, dynamic, cfg)
    u = b.solve(nxt, prepared, cfg)
    q = b.objective(nxt, prepared, u, cfg).detach()
    if not (torch.isfinite(q).all() and q.min() > 0):
        raise ArithmeticError("Invalid target")
    return q, u


def eval_slice(cur, nxt, data, dynamic, cfg, seed, deep=False):
    left, w, s, z = data
    q, u = target(nxt, data, dynamic, cfg)
    dt = left.clamp_max(5)/252
    y = w+dt[:, None]*u
    assert y.min() >= -1e-6 and y.sum(1).max() <= 1+1e-6 and u.abs().max() <= .500001
    v, g = warm.gradient(cur, left, w, s)
    other = independent(data, seed, z.size(1))
    # Envelope derivative of the independent objective with the action held fixed.
    ww = w.detach().requires_grad_()
    d = b.prepare(nxt, (left, ww, s, other[-1]), dynamic, cfg)
    hold = b.objective(nxt, d, u, cfg)
    ref = torch.autograd.grad(hold.sum(), ww)[0]
    hold = hold.detach()
    row = dict(rms=float(((v-q)/dt).square().mean().sqrt()),
               independent_rms=float(((v-hold)/dt).square().mean().sqrt()),
               independent_minus_fit=float((hold-q).mean()),
               grad_error=float((g-ref).square().mean().sqrt()),
               grad_l1=float(g.abs().sum(1).mean()), cash_grad=float(-g.mean()),
               min_value=float(v.min()), mean_value=float(v.mean()),
               cash_action=float((w-y).sum(1).mean()))
    if deep:
        first = b.prepare(nxt, data, dynamic, cfg)
        refined = b.solve(nxt, first, cfg, 5, u)
        zsmall = torch.cat([z[:, :16], -z[:, :16]], 1)
        _, small = target(nxt, (left,w,s,zsmall), dynamic, cfg)
        q8 = b.objective(nxt, first, refined, cfg).detach()
        reopt = b.solve(nxt, d, cfg)
        row.update(max_gap=float((q8-q).abs().max()),
                   mc_weight_l1=float(((small-u).abs().sum(1)*dt).mean()),
                   independent_regret=float((hold-b.objective(nxt,d,reopt,cfg).detach()).mean()))
    return row


def fit(train, valid, dynamic, cfg):
    torch.manual_seed(817)
    name = "dynamic" if dynamic else "frozen"
    start = perf_counter()
    terminal = Slice(train)
    torch.nn.init.zeros_(terminal.layers[-1].weight)
    torch.nn.init.zeros_(terminal.layers[-1].bias)
    models = {101: terminal.requires_grad_(False)}
    logs, diagnostics = [], []
    for k in reversed(range(101)):
        nxt = models[k+1]
        net = deepcopy(nxt).requires_grad_(True)
        data = batch(train, k, COUNT, PATHS, 818+k, cfg)
        q, _ = target(nxt, data, dynamic, cfg)
        left, w, s, _ = data
        tau = left/252
        x = net.norm(s)
        val = batch(valid, k, 64, 32, 1803, cfg)
        vq, _ = target(nxt, val, dynamic, cfg)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
        gen = torch.Generator().manual_seed(2817+k)
        best = np.inf
        for step in range(1, STEPS+1):
            ix = torch.randint(COUNT, (192,), generator=gen)
            y = net(tau[ix], w[ix], x[ix])
            loss = ((y-q[ix])/(.1*tau[ix].square())).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
            opt.step()
            err = np.nan
            if step % 6 == 0 or step == 1:
                with torch.no_grad():
                    pred = net(val[0]/252, val[1], net.norm(val[2]))
                    err = float((pred-vq).square().mean().sqrt())
                if err < best:
                    best, chosen, state = err, step, deepcopy(net.state_dict())
            logs.append(dict(model=name, k=k, update=step, loss=loss.item(), validation=err))
        net.load_state_dict(state)
        models[k] = net.eval().requires_grad_(False)
        check = batch(valid, k, 64, 32, 3801, cfg)
        diagnostics.append(dict(model=name, k=k, left=504-GRID[k], chosen=chosen,
            seconds=perf_counter()-start, **eval_slice(net,nxt,check,dynamic,cfg,3802)))
        if k % 20 == 0:
            print(name, k, diagnostics[-1], flush=True)
    torch.save({k: m.state_dict() for k,m in models.items()}, OUT/f"{name}.pt")
    return models, logs, diagnostics


class Policy:
    def __init__(self, models, s, dynamic):
        self.models, self.s, self.dynamic = models, s, dynamic
        self.z = b.shocks(1, 64, torch.Generator().manual_seed(1806))
        self.i = 0

    def policy(self, t, w, mu, frozen, cfg):
        k = GRID.index(round(t.item()*252))
        market = tuple(v[self.i:self.i+1] for v in self.s)
        torch.testing.assert_close(market[0], mu)
        self.i += 1
        left = torch.tensor([504-GRID[k]])
        _, action = target(self.models[k+1], (left, w, market, self.z), self.dynamic, cfg)
        return action


def references(train, cfg):
    base = qp.checkpoint(ito.OUT/"full.pt", cfg)
    refs = {"Main17_and_hybrid": warm.Wrapped(base)}
    for name in ("dynamic", "frozen", "dynamic_480", "frozen_480",
                 "warm_dynamic", "warm_dynamic_480", "warm_frozen"):
        net = warm.Wrapped(base, train) if name.startswith("warm") else b.Value(train)
        folder = b.OUT if name in ("frozen","dynamic") else warm.OUT
        state = torch.load(folder/f"{name}.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        refs[name] = net.eval().requires_grad_(False)
    return refs


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    raw = json.loads((prev.BASE/"config.json").read_text())
    for path in (b.OUT, warm.OUT):
        assert json.loads((path/"config.json").read_text())["main9"] == raw
    opts = {f.name: raw[f.name] for f in fields(old.Main9Config) if f.init and f.name in raw}
    opts["output_dir"] = OUT
    cfg = old.Main9Config(**opts)
    assert cfg.horizon*252 == GRID[-1] and cfg.weekly_interval_days == 5
    torch.set_num_threads(cfg.torch_threads)
    frame = pd.read_csv(prev.OUT/"weekly_states.csv", parse_dates=["date"], float_precision="round_trip")
    diag = prev.read("monthly_bayesian_garch.csv")
    train = b.inputs(frame[(frame.date >= cfg.train_start) & (frame.date < cfg.train_end)], diag, cfg)
    valid = b.inputs(frame[(frame.date >= cfg.train_end) & (frame.date < cfg.validation_end)], diag, cfg)
    config = dict(main9=raw, grid=GRID, audit=AUDIT, samples=COUNT, updates=STEPS,
                  train_paths=PATHS, batch=192, seed=817, validation_paths=32,
                  audit_paths=128, execution_paths=64)
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    models, logs, diagnostics = {}, [], []
    for name in ("back_frozen", "back_dynamic"):
        models[name], rows, slices = fit(train, valid, name=="back_dynamic", cfg)
        logs.extend(rows)
        diagnostics.extend(slices)
        pd.DataFrame(logs).to_csv(OUT/"training.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(OUT/"slices.csv", index=False)
    refs = references(train, cfg)
    audits = []
    for k in AUDIT:
        data = batch(valid, k, 64, 128, 4101, cfg)
        pairs = {key: (net,net) for key,net in refs.items()}
        pairs.update({key: (nets[k],nets[k+1]) for key,nets in models.items()})
        for name,(cur,nxt) in pairs.items():
            audits.append(dict(model=name, k=k, **eval_slice(cur,nxt,data,True,cfg,4102,True)))
    a = pd.DataFrame(audits)
    a.to_csv(OUT/"operator.csv", index=False)
    for col in ("rms","independent_rms","grad_error"):
        a[col] = a[col]**2
    summary = a.groupby("model").mean().drop(columns="k")
    for col in ("rms","independent_rms","grad_error"):
        summary[col] = np.sqrt(summary[col])
    summary["max_gap"] = a.groupby("model").max_gap.max()
    summary.to_csv(OUT/"operator_summary.csv")
    print(summary.to_string(), flush=True)
    active = frame[frame.date >= cfg.backtest_start]
    market = b.inputs(active, diag, cfg)
    returns = prev.read("adjusted_prices.csv").set_index("date")[cfg.tickers].pct_change().dropna()
    markets = prev.read("market_scenarios.csv")
    saved = pd.read_csv(warm.OUT/"metrics.csv", index_col="model")
    paths = {}
    for name in saved.index:
        paths[name] = pd.read_csv(warm.OUT/f"{name}_daily.csv", parse_dates=["date"],
                                  float_precision="round_trip")
    for name, nets in models.items():
        rule = Policy(nets, market, name=="back_dynamic")
        result = old._backtest(rule, returns, markets, cfg)
        np.testing.assert_array_equal(result["weekly"].date, active.date)
        assert rule.i == 446
        result["weekly"].to_csv(OUT/f"{name}_weekly.csv", index=False)
        paths[name] = result["daily"]
    rows = []
    fig, axes = plt.subplots(2, 1, figsize=(12,8), sharex=True)
    for label, d in paths.items():
        assert len(d) == 2007
        np.testing.assert_array_equal(d.date, paths["Main9"].date)
        np.testing.assert_array_equal(d.weekly_policy_applied, paths["Main9"].weekly_policy_applied)
        np.testing.assert_array_equal(d.filter(regex="^return_"), paths["Main9"].filter(regex="^return_"))
        w = d.filter(regex="^weight_").values
        assert w.min() >= -1e-8 and abs(w.sum(1)-1).max() < 1e-8
        perf = qp.performance(d, cfg, 0)
        if label in saved.index:
            for key in ("cagr","sharpe_ratio","final","L1","cash"):
                np.testing.assert_allclose(perf[key], saved.loc[label,key], rtol=1e-10)
        d.to_csv(OUT/f"{label}_daily.csv", index=False)
        rows.append(dict(model=label, **perf))
        if label in ("Ito_H","Ito_B","dynamic_B","warm_dynamic_480_B","back_dynamic","back_frozen"):
            axes[0].plot(d.date, d.wealth, label=label)
            axes[1].plot(d.date, d.weight_BOXX, label=label)
    axes[0].set_ylabel("Wealth USD")
    axes[1].set_ylabel("Cash weight")
    for ax in axes:
        ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUT/"paths.png")
    plt.close(fig)
    diagframe = pd.DataFrame(diagnostics)
    fig, axes = plt.subplots(2, 2, figsize=(11,7))
    for ax, col in zip(axes.flat, ("independent_rms","cash_grad","grad_error","mean_value")):
        diagframe.pivot(index="left", columns="model", values=col).plot(ax=ax, title=col)
    fig.tight_layout()
    fig.savefig(OUT/"slices.png")
    plt.close(fig)
    table = pd.DataFrame(rows).set_index("model")
    for ref in ("Main9","Ito_H","warm_dynamic_480_B"):
        table["beats_"+ref] = (table.cagr > table.loc[ref,"cagr"]) & (
            table.sharpe_ratio > table.loc[ref,"sharpe_ratio"])
    table.to_csv(OUT/"metrics.csv")
    cols = "cagr sharpe_ratio maximum_drawdown annualized_volatility final L1 cash cash2020 beats_Main9 beats_Ito_H beats_warm_dynamic_480_B".split()
    report = f"""# Main21 | 유한 만기 역방향 Bellman 학습

## 같은 경로의 실적
2019년 1월 2일부터 2026년 12월 24일까지 이미 여러 차례 관찰한 경로다.
주요 실험은 back_dynamic, 대조군은 back_frozen이다. Ito_H는 Main17,
Ito_B는 Main20 혼합 정책, dynamic_B와 frozen_F는 Main18이다.
승리 조건은 CAGR과 Sharpe가 모두 높아야 한다. cash2020은 2~4월 평균이다.
실거래 없이 Main9의 가상 BOXX와 동일한 수익률을 사용했다.

```
{table[cols].to_string()}
```

## 2018년 공통 확률 전이 검증
동일한 10개 시간대와 각 64개 상태에서 128개 경로로 행동을 구했다.
별도 128개 충격에서 같은 행동의 목적값을 재평가했다. RMS는 한 주 길이로
나눈 잔차의 제곱평균제곱근이다. Main17과 혼합 정책은 가치함수가 같아
같은 연산자를 쓰면 한 행에 해당한다. 이 표는 저장 정책 자체의 성과가 아니다.
max_gap은 3회와 8회 최적화 차이, mc_weight_l1은 32와 128경로의 거래 차이다.
독립 재최적화 대비 차이 independent_regret에는 표본별 최소화 편향도 포함된다.
grad_error는 행동을 고정한 독립 목표의 편미분과 현재 가치 기울기의 차이다.
활성 제약의 경계 이동 효과가 빠져 있어 정확한 최적 기울기 오차로 볼 수 없다.

```
{summary.to_string()}
```

## 계산 방법
남은 만기 tau에 대해 F=tau exp(0.1 tau N)으로 양성과 만기 0을 보장했다.
504일에서 500일까지 마지막 4일을 먼저 풀고 5일 단위로 0일까지 총 101개
구간을 학습했다. 다음 구간의 신경망을 고정하고 현재 구간의 초기값으로 복사했다.
Main17 교사는 사용하지 않았다. 각 구간의 지도학습 목표는 거래 후 주식 수를
고정한 경로에서 일별 할인된 효용과 할인된 다음 가치의 합을 조건부 평균한 값이다.
각 시점의 부 배율 G에 G^(1-gamma)를 적용한다. 거래속도 제곱 비용은 목적함수에만
들어간다. Main18과 같은 유계 충격, 베이지안 평균 중심화, 분산 재귀와
투영 최적화 3회를 썼다. 월초에는 정책 시간을 재설정하고 실제 거래일에는
다음 구간의 고정된 가치함수로 행동을 결정한다.

모형별 101 x 36 = 3636회 Adam 갱신, 구간별 768개 훈련 상태와 8개 경로,
배치 192를 사용했다. 2018년 별도 검증 표본에서 각 구간의 체크포인트를
선택했다. Main18의 240 또는 480회, Main20의 추가 사전학습 240회와 연산량과
표현력이 다르다. 학습 순서만의 인과효과는 분리되지 않는다. 각 구간의
훈련 상태는 저장된 실제 시장 상태이며, 장기 모의 상태의 분포를 전부 덮지 않는다.
개별 구간 잔차가 작아도 장기 오차의 누적이나 정책 최적성을 보장하지 않는다.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(table[cols].tail(2).to_string())


if __name__ == "__main__":
    main()

