from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import torch
from execution import Config, ExecutionEnv, evaluate, train
from market_data import ROOT, days, load


def flat_bars():
    return pd.DataFrame({"close": np.full(48, 100.), "vwap": np.full(48, 100.),
                         "volume": np.full(48, 1000.)},
                        index=pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC"))


class ExecutionTests(unittest.TestCase):
    def test_terminal_completion(self):
        env = ExecutionEnv(flat_bars())
        for _ in range(24):
            env.step(0)
        self.assertTrue(env.done)
        self.assertAlmostEqual(env.remaining, 0)
        self.assertAlmostEqual(sum(t["quantity"] for t in env.trades), 100)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_known_zero_cost_case(self):
        for side in (-1, 1):
            env = ExecutionEnv(flat_bars(), Config(half_spread_bps=0, impact_bps=0, risk_bps=0), side)
            while not env.done:
                _, reward, _ = env.step(2)
                self.assertAlmostEqual(reward, 0)
            self.assertAlmostEqual(env.shortfall, 0)

    def test_cost_and_reward_accounting(self):
        env = ExecutionEnv(flat_bars())
        reward = 0
        while not env.done:
            _, r, _ = env.step(2)
            reward += r
        expected = 1 + 50 * np.sqrt((100 / 24) / 1000)
        self.assertAlmostEqual(env.shortfall, expected)
        self.assertAlmostEqual(-reward, env.shortfall + env.risk)

    def test_future_data_is_not_in_state(self):
        original = flat_bars()
        changed = original.copy()
        changed.iloc[24:, :] *= 10
        np.testing.assert_array_equal(ExecutionEnv(original).state(), ExecutionEnv(changed).state())

    def test_actions_and_inventory(self):
        env = ExecutionEnv(flat_bars())
        with self.assertRaises(ValueError):
            env.step(-1)
        with self.assertRaises(ValueError):
            env.trade(float("nan"))
        env.trade(1e6)
        self.assertEqual(env.remaining, 0)
        self.assertAlmostEqual(env.trades[0]["quantity"], 100)

    def test_config_rejects_nonfinite_values(self):
        for quantity in (float("nan"), float("inf"), -float("inf"), 0, -1):
            with self.subTest(quantity=quantity), self.assertRaises(ValueError):
                Config(quantity=quantity)
        for field in ("half_spread_bps", "impact_bps", "risk_bps"):
            for value in (float("nan"), float("inf"), -float("inf"), -1):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    Config(**{field: value})

    def test_tiny_order_normalized_accounting(self):
        for side in (-1, 1):
            for equal_participation in (False, True):
                with self.subTest(side=side, equal_participation=equal_participation):
                    bars = flat_bars()
                    tiny_bars = bars.copy()
                    costs = {} if equal_participation else dict(
                        half_spread_bps=0, impact_bps=0, risk_bps=0)
                    if equal_participation:
                        tiny_bars["volume"] *= 1e-9 / 100
                    ordinary = ExecutionEnv(bars, Config(**costs), side)
                    tiny = ExecutionEnv(tiny_bars, Config(quantity=1e-9, **costs), side)
                    self.assertFalse(tiny.done)
                    np.testing.assert_allclose(tiny.state(), ordinary.state(), atol=1e-7)
                    for hour in range(24):
                        normal_state, normal_reward, normal_done = ordinary.step(2)
                        tiny_state, tiny_reward, tiny_done = tiny.step(2)
                        np.testing.assert_allclose(tiny_state, normal_state, atol=1e-7)
                        self.assertTrue(np.isfinite(tiny_reward))
                        self.assertAlmostEqual(tiny_reward, normal_reward)
                        self.assertEqual(tiny_done, normal_done)
                        self.assertEqual(tiny_done, hour == 23)
                    self.assertEqual(tiny.remaining, 0)
                    self.assertTrue(all(t["quantity"] > 0 for t in tiny.trades))
                    self.assertAlmostEqual(sum(t["quantity"] for t in tiny.trades) / 1e-9, 1)
                    self.assertAlmostEqual(tiny.shortfall, ordinary.shortfall)
                    self.assertAlmostEqual(tiny.risk, ordinary.risk)

    def test_tiny_order_evaluation(self):
        class FixedAction(torch.nn.Module):
            def forward(self, state):
                return state.new_tensor([0., 0., 1., 0., 0.])

        results, trades = evaluate(FixedAction(), [flat_bars()], [flat_bars()],
                                   Config(quantity=1e-9))
        self.assertEqual({(r["policy"], r["side"]) for r in results},
                         {(policy, side) for policy in ("TWAP", "liquidity", "DQN")
                          for side in (-1, 1)})
        self.assertEqual(len(results), 6)
        for result in results:
            with self.subTest(policy=result["policy"], side=result["side"]):
                fills = [t for t in trades if t["policy"] == result["policy"]
                         and t["side"] == result["side"]]
                self.assertEqual(len(fills), 24)
                self.assertTrue(all(t["quantity"] > 0 for t in fills))
                self.assertAlmostEqual(result["filled"] / 1e-9, 1)
                self.assertAlmostEqual(sum(t["quantity"] for t in fills) / 1e-9, 1)
                for field in ("shortfall_bps", "risk_bps", "objective_bps", "max_participation"):
                    self.assertTrue(np.isfinite(result[field]))
                self.assertGreater(result["max_participation"], 0)

    @unittest.skipUnless((ROOT / "data/BTCUSDT-1h-2024-01.zip").exists(), "Run market_data.py for real data")
    def test_real_data_training_and_replay(self):
        frame = load()
        self.assertEqual(len(frame), 2184)
        replay = days(frame)
        train_days = [d for d in replay if d.index[24].month < 3]
        test_days = [d for d in replay if d.index[24].month == 3]
        self.assertLess(train_days[-1].index[-1], test_days[0].index[24])
        model, history = train(train_days[:3], episodes=10, seed=1)
        self.assertEqual(len(history), 10)
        self.assertTrue(all(np.isfinite(row["loss"]) for row in history))
        results, _ = evaluate(model, test_days[:2], train_days)
        self.assertEqual(len(results), 12)
        self.assertTrue(all(np.isfinite(row["shortfall_bps"]) for row in results))
        self.assertTrue(all(abs(row["filled"] - 100) < 1e-7 for row in results))


if __name__ == "__main__":
    unittest.main()
