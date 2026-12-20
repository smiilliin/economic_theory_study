import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from simple_crra_rebalancer.crra import get_weekly_weights, kalman_filter_weights
from simple_crra_rebalancer import main as main_module
from simple_crra_rebalancer.main import _get_weekly_portfolio_returns


class WeeklyWeightTests(unittest.TestCase):
    def test_weekly_optimization_uses_only_prior_data(self):
        index = pd.date_range("2026-01-05", periods=15, freq="B")
        returns = pd.DataFrame(
            {"A": np.linspace(-0.01, 0.01, len(index)), "B": 0.0},
            index=index,
        )
        observed_histories = []

        def capture_weights(history, gamma, n_simulations, random_seed):
            observed_histories.append(history)
            return pd.Series([0.5, 0.5], index=history.columns)

        with patch(
            "simple_crra_rebalancer.crra.get_best_weights",
            side_effect=capture_weights,
        ):
            weights = get_weekly_weights(returns, gamma=5, n_simulations=1)

        expected_periods = index.to_period("W-SUN").unique()[1:]
        self.assertEqual(list(weights.index), list(expected_periods))
        for history, period in zip(observed_histories, weights.index):
            self.assertLess(history.index.max(), period.start_time)

    def test_kalman_filter_smooths_weights_and_preserves_simplex(self):
        observations = pd.DataFrame(
            {"A": [0.9, 0.1, 0.9], "B": [0.1, 0.9, 0.1]},
            index=pd.period_range("2026-01-05", periods=3, freq="W-SUN"),
        )

        filtered = kalman_filter_weights(observations)

        self.assertTrue(np.allclose(filtered.sum(axis=1), 1))
        self.assertTrue(np.all(filtered.to_numpy() >= 0))
        self.assertLess(
            abs(filtered.iloc[1, 0] - filtered.iloc[0, 0]),
            abs(observations.iloc[1, 0] - observations.iloc[0, 0]),
        )

    def test_kalman_filter_rejects_invalid_noise(self):
        observations = pd.DataFrame({"A": [1.0], "B": [0.0]})

        with self.assertRaises(ValueError):
            kalman_filter_weights(observations, observation_noise=0)

    def test_weekly_backtest_holds_positions_until_rebalance(self):
        index = pd.to_datetime(
            ["2026-01-05", "2026-01-06", "2026-01-12", "2026-01-13"]
        )
        returns = pd.DataFrame(
            {"A": [0.5, 0.0, 0.0, 0.0], "B": [0.0, 1.0, -0.1, 0.0]},
            index=index,
        )
        weekly_weights = pd.DataFrame(
            {"A": [0.5, 0.0], "B": [0.5, 1.0]},
            index=pd.PeriodIndex(
                ["2026-01-05/2026-01-11", "2026-01-12/2026-01-18"],
                freq="W-SUN",
            ),
        )

        portfolio_returns = _get_weekly_portfolio_returns(
            returns, weekly_weights
        )

        np.testing.assert_allclose(
            portfolio_returns.to_numpy(),
            [0.25, 0.4, -0.1, 0.0],
        )

    def test_main3_plots_gamma_5_8_and_10(self):
        tickers = ["V", "KO", "MMM", "TMO", "KMI", "LIN", "BOXX"]
        index = pd.bdate_range("2026-01-05", periods=25)
        prices = {
            ticker: pd.Series(
                100 * (1 + 0.001 * (asset_index + 1)) ** np.arange(len(index)),
                index=index,
            )
            for asset_index, ticker in enumerate(tickers)
        }
        gamma_values = []

        class FakeStockCache:
            def __init__(self, ticker, period, interval):
                self.data = pd.DataFrame({"Close": prices[ticker]})

        def fake_weekly_weights(returns, gamma, n_simulations, random_seed):
            gamma_values.append(gamma)
            periods = returns.index.to_period("W-SUN").unique()[1:]
            observations = pd.DataFrame(0.0, index=periods, columns=tickers)
            observations[tickers[0]] = 1.0
            return observations

        def check_plot():
            axes = main_module.plt.gcf().axes
            self.assertEqual(len(axes[0].lines), 3)
            self.assertEqual(len(axes[1].lines), 3)
            self.assertEqual(
                [line.get_label().split()[0] for line in axes[0].lines],
                ["gamma=5", "gamma=8", "gamma=10"],
            )

        try:
            with (
                patch.object(main_module, "StockCache", FakeStockCache),
                patch.object(
                    main_module,
                    "get_weekly_weights",
                    side_effect=fake_weekly_weights,
                ),
                patch.object(main_module.plt, "show", side_effect=check_plot),
            ):
                main_module.main3()
        finally:
            main_module.plt.close("all")

        self.assertEqual(gamma_values, [5.0, 8.0, 10.0])

    def test_main4_compares_provided_portfolio_with_gamma_8(self):
        tickers = ["V", "KO", "TMO", "KMI", "LIN", "BOXX"]
        index = pd.bdate_range("2026-01-05", periods=25)
        prices = {
            ticker: pd.Series(
                100 * (1 + 0.001 * (asset_index + 1)) ** np.arange(len(index)),
                index=index,
            )
            for asset_index, ticker in enumerate(tickers)
        }
        gamma_values = []
        applied_weights = []
        weekly_backtest = main_module._get_weekly_portfolio_returns

        class FakeStockCache:
            def __init__(self, ticker, period, interval):
                self.data = pd.DataFrame({"Close": prices[ticker]})

        def capture_backtest_weights(returns, weekly_weights):
            applied_weights.append(weekly_weights.copy())
            return weekly_backtest(returns, weekly_weights)

        def fake_weekly_weights(returns, gamma, n_simulations, random_seed):
            gamma_values.append(gamma)
            periods = returns.index.to_period("W-SUN").unique()[1:]
            observations = pd.DataFrame(0.0, index=periods, columns=tickers)
            observations[tickers[0]] = 1.0
            return observations

        def check_plot():
            axes = main_module.plt.gcf().axes
            self.assertEqual(len(axes[0].lines), 2)
            self.assertEqual(len(axes[1].lines), 2)

        try:
            with (
                patch.object(main_module, "StockCache", FakeStockCache),
                patch.object(
                    main_module,
                    "get_weekly_weights",
                    side_effect=fake_weekly_weights,
                ),
                patch.object(
                    main_module,
                    "_get_weekly_portfolio_returns",
                    side_effect=capture_backtest_weights,
                ),
                patch.object(main_module.plt, "show", side_effect=check_plot),
            ):
                main_module.main4()
        finally:
            main_module.plt.close("all")

        self.assertEqual(gamma_values, [8.0])
        self.assertEqual(list(applied_weights[1].columns), tickers)
        expected_weights = np.array([32.28, 15.66, 1.73, 27.89, 2.80, 19.63])
        expected_weights /= expected_weights.sum()
        np.testing.assert_allclose(
            applied_weights[1].to_numpy(),
            np.tile(expected_weights, (len(applied_weights[1]), 1)),
        )


if __name__ == "__main__":
    unittest.main()
