"""Finite-inventory execution with real bar replay and modeled impact."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    quantity: float = 100.0
    half_spread_bps: float = 1.0
    impact_bps: float = 50.0
    risk_bps: float = 2.0
    horizon: int = 24

    def __post_init__(self):
        if not np.isfinite(self.quantity) or self.quantity <= 0:
            raise ValueError("Quantity must be positive and finite")
        costs = (self.half_spread_bps, self.impact_bps, self.risk_bps)
        if any(not np.isfinite(cost) or cost < 0 for cost in costs):
            raise ValueError("Costs must be nonnegative and finite")


class ExecutionEnv:
    # Actions are multiples of the initial TWAP slice.
    slices = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    state_size = 8

    def __init__(self, bars, config=Config(), side=1):
        if side not in (-1, 1):
            raise ValueError("side must be +1 (buy) or -1 (sell)")
        if config.horizon != 24:
            raise ValueError("Use the 24-hour horizon")
        if len(bars) != 48:
            raise ValueError("Need 24 history bars and 24 execution bars")
        self.bars, self.config, self.side = bars, config, side
        self.arrival = float(bars.close.iloc[23])
        self.t, self.remaining, self.shortfall, self.risk = 0, config.quantity, 0.0, 0.0
        self.trades = []

    @property
    def done(self):
        return self.t == self.config.horizon or self.remaining <= 0

    def state(self):
        if self.done:
            return np.zeros(self.state_size, dtype=np.float32)
        history = self.bars.iloc[self.t:self.t + 24]
        prices = history.close.to_numpy()
        returns = np.diff(np.log(prices))
        last_volume = float(history.volume.iloc[-1])
        hour = self.bars.index[self.t + 24].hour
        values = [self.remaining / self.config.quantity, (24 - self.t) / 24,
                  np.clip(self.side * np.log(prices[-1] / self.arrival) * 100, -5, 5),
                  np.clip(self.side * returns[-1] * 100, -5, 5),
                  np.clip(np.std(returns) * 100, 0, 5),
                  np.clip(np.log(last_volume / history.volume.mean()), -3, 3),
                  np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
        return np.asarray(values, dtype=np.float32)

    def step(self, action):
        if not isinstance(action, (int, np.integer)) or not 0 <= action < len(self.slices):
            raise ValueError("Invalid action")
        return self.trade(self.slices[action] * self.config.quantity / 24)

    def trade(self, requested):
        if self.done:
            raise RuntimeError("Episode is over")
        if not np.isfinite(requested) or requested < 0:
            raise ValueError("Trade size must be nonnegative and finite")
        qty = min(float(requested), self.remaining)
        if self.t == 23:
            qty = self.remaining
        bar = self.bars.iloc[24 + self.t]
        participation = qty / float(bar.volume)
        impact = self.config.half_spread_bps + self.config.impact_bps * np.sqrt(participation)
        fill = float(bar.vwap) * (1 + self.side * impact / 10_000)
        cost = self.side * qty / self.config.quantity * (fill / self.arrival - 1) * 10_000
        self.remaining = max(0.0, self.remaining - qty)
        risk = self.config.risk_bps * (self.remaining / self.config.quantity) ** 2 / 24
        self.shortfall += cost
        self.risk += risk
        self.trades.append({"hour": self.t, "quantity": qty, "market_vwap": float(bar.vwap),
                            "fill": fill, "participation": participation, "cost_bps": cost})
        self.t += 1
        return self.state(), -(cost + risk), self.done


def network():
    return nn.Sequential(nn.Linear(8, 48), nn.ReLU(), nn.Linear(48, 48),
                         nn.ReLU(), nn.Linear(48, 5))


def train(train_days, config=Config(), episodes=1200, seed=7):
    """Double DQN. The test month is never passed here."""
    if episodes < 1 or not train_days:
        raise ValueError("Need training days and positive episodes")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    online = network()
    target = deepcopy(online).eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=0.0007)
    replay = deque(maxlen=30_000)
    records, updates = [], 0
    for episode in range(episodes):
        env = ExecutionEnv(train_days[int(rng.integers(len(train_days)))], config,
                           side=int(rng.choice([-1, 1])))
        state = env.state()
        epsilon = max(0.08, 1 - episode / (episodes * 0.8))
        losses = []
        while not env.done:
            if rng.random() < epsilon:
                action = int(rng.integers(5))
            else:
                with torch.no_grad():
                    action = int(online(torch.from_numpy(state)).argmax())
            next_state, reward, done = env.step(action)
            replay.append((state, action, reward / 100, next_state, done))
            state = next_state
            if len(replay) < 128:
                continue
            batch = [replay[i] for i in rng.integers(len(replay), size=64)]
            states, actions, rewards, future, ends = zip(*batch)
            states = torch.tensor(np.asarray(states), dtype=torch.float32)
            future = torch.tensor(np.asarray(future), dtype=torch.float32)
            actions = torch.tensor(actions, dtype=torch.long)
            rewards = torch.tensor(rewards, dtype=torch.float32)
            ends = torch.tensor(ends, dtype=torch.float32)
            q = online(states).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                best = online(future).argmax(1)
                next_q = target(future).gather(1, best[:, None]).squeeze(1)
                goal = rewards + (1 - ends) * next_q
            loss = nn.functional.smooth_l1_loss(q, goal)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), 5)
            optimizer.step()
            updates += 1
            if updates % 200 == 0:
                target.load_state_dict(online.state_dict())
            losses.append(float(loss.detach()))
        records.append({"episode": episode + 1, "cost_bps": env.shortfall,
                        "objective_bps": env.shortfall + env.risk,
                        "loss": float(np.mean(losses)) if losses else 0.0})
    return online.eval(), records


def evaluate(model, test_days, train_days, config=Config()):
    # Estimate the hourly volume shape on training data only.
    profile = np.mean([day.volume.to_numpy()[24:] for day in train_days], axis=0)
    results, trades = [], []
    for day in test_days:
        for side in (-1, 1):
            for policy in ("TWAP", "liquidity", "DQN"):
                env = ExecutionEnv(day, config, side)
                while not env.done:
                    if policy == "TWAP":
                        env.trade(env.remaining / (24 - env.t))
                    elif policy == "liquidity":
                        # Prior volume updates the known training profile.
                        observed = float(day.volume.iloc[23 + env.t])
                        prior_hour = (env.t - 1) % 24
                        ratio = np.clip(observed / profile[prior_hour], 0.5, 2)
                        weight = profile[env.t] * ratio
                        env.trade(env.remaining * weight / (weight + profile[env.t + 1:].sum()))
                    else:
                        with torch.no_grad():
                            action = int(model(torch.from_numpy(env.state())).argmax())
                        env.step(action)
                date = str(day.index[24].date())
                results.append({"date": date, "side": side, "policy": policy,
                                "shortfall_bps": env.shortfall, "risk_bps": env.risk,
                                "objective_bps": env.shortfall + env.risk,
                                "filled": sum(t["quantity"] for t in env.trades),
                                "max_participation": max(t["participation"] for t in env.trades)})
                trades.extend({"date": date, "side": side, "policy": policy, **t} for t in env.trades)
    return results, trades
