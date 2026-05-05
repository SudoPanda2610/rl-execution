# Measured run

Seed 7; 1200 training episodes; 59 training days and 31 test days.
Actual BTCUSDT hourly bars: Jan-Feb training, March 2024 test. Both buy and sell orders are evaluated.
Each order is 100 BTC. Lower implementation shortfall is better.

| Policy | Mean cost bp | Std bp | 95th percentile bp | Mean objective bp |
|---|---:|---:|---:|---:|
| DQN | 9.373 | 191.205 | 399.129 | 9.845 |
| TWAP | 3.581 | 208.657 | 340.446 | 4.207 |
| liquidity | 3.675 | 207.518 | 320.255 | 4.397 |

DQN minus TWAP mean cost: 5.792 bp. A paired date-cluster bootstrap interval is
[-8.929, 21.552] bp. This interval describes these replay dates, not training-seed uncertainty
or a live trading guarantee. Positive differences mean the learned agent did worse.

Prices and volume are observed exchange data. Fills, spread, impact and inventory risk are modeled.
Realized next-bar VWAP and volume enter fills only after the action. The model sees prior bars.
Maximum participation across all runs: 5.67%; no queue or capacity model.
The price path ignores our own trades. Large participation invalidates that approximation.

No parameters were selected on March results. This is one training seed and one test month.
Use more dates and training seeds before making a performance claim.
