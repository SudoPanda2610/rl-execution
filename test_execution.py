from pathlib import Path
import unittest

import numpy as np
import pandas as pd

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
