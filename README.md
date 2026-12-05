![RL Execution banner](assets/banner.svg)

# RL execution on historical market data

A small Double DQN learns how quickly to complete a fixed buy or sell order.
It trades against real BTCUSDT hourly price and volume history, with an explicit
spread/impact model. TWAP and a liquidity-aware schedule provide simple baselines.

## Run

Python 3.10+ on CPU is enough.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python run.py
python -m unittest -v
```

The first run downloads three small monthly archives. Files stay cached, and each
archive is checked against Binance's published SHA-256. `data/provenance.json`
records the URLs and hashes. `python market_data.py` only fetches and checks data.

`python run.py --episodes 200 --output quick-results` gives a shorter experiment.
The full recorded run uses 1,200 episodes, seed 7, two CPU threads, and a 100 BTC order.

## What the agent learns

An episode lasts at most 24 hours. The observation includes time left, inventory
left, price movement since arrival, the last return, recent volatility, lagged
relative volume, and hour of day. All market features use completed prior bars.
An action requests 0, 0.5, 1, 2, or 4 times the original TWAP slice. Sizes are capped
at remaining inventory; the last bar completes any remainder. Orders accept any
finite positive quantity, including quantities below `1e-8` BTC; there is no minimum
order threshold. Completion requires zero remaining inventory or the 24-hour
horizon, not an absolute inventory tolerance. `Config` rejects nonfinite or
nonpositive quantities and nonfinite or negative spread, impact, and risk
coefficients at construction.

Execution uses the next bar's actual volume-weighted traded price
(`quote_volume / volume`). Modeled price concession is
`1 + 50 * sqrt(quantity / bar_volume)` basis points. That is spread plus temporary
impact, not a fitted market-impact law. Reward is negative implementation shortfall
in basis points of original order notional, plus a small squared-inventory penalty.
Double DQN uses a replay buffer, target network, Huber loss, and a two-layer 48-unit net.
Discount factor is one because this is a finite-horizon total-cost problem.

Training uses Jan-Feb 2024; March is held out. No test dates enter the volume profile
or neural training. Buy and sell episodes prevent the rising-price sample from
turning “buy immediately” into the only useful policy. They are correlated, so
confidence intervals resample complete dates.

## Results and checks

See [the measured report](results/report.md), [per-order scores](results/episodes.csv),
and [trade accounting](results/trades.csv). The report includes weak results too.
Tests check terminal completion, cost identities, no future observations, capped
inventory, and an actual short training/replay run on downloaded exchange bars.

This is an execution research exercise. Historical prices and volumes are real;
counterfactual fills are modeled. There are no queues, order cancellations, fees,
permanent impact, or feedback into the historical path. Hourly crypto data does
not establish equity-market execution quality. One training seed and one test
month are deliberately reported as a small experiment, not a robust trading edge.

## Files and sources

Four Python files: `market_data.py`, `execution.py`, `run.py`, `test_execution.py`.

- [Binance public-data format and checksums](https://github.com/binance/binance-public-data)
- [Double Q-learning paper](https://arxiv.org/abs/1509.06461)

Raw exchange archives and weights are excluded from Git; the download command,
source hashes, metrics and report are included. Market data retains its source terms.
