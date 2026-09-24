"""Train on Jan-Feb, then score once on March 2024."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from execution import Config, evaluate, train
from market_data import ROOT, days, download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quantity", type=float, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    frame = download()
    replay = days(frame)
    train_days = [d for d in replay if d.index[24].month < 3]
    test_days = [d for d in replay if d.index[24].month == 3]
    config = Config(quantity=args.quantity)
    model, history = train(train_days, config, args.episodes, args.seed)
    rows, trades = evaluate(model, test_days, train_days, config)
    args.output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(args.output / "episodes.csv", index=False)
    pd.DataFrame(trades).to_csv(args.output / "trades.csv", index=False)
    pd.DataFrame(history).to_csv(args.output / "training.csv", index=False)
    torch.save(model.state_dict(), args.output / "dqn.pt")
    summary = scores.groupby("policy").agg(mean_bps=("shortfall_bps", "mean"),
                median_bps=("shortfall_bps", "median"), std_bps=("shortfall_bps", "std"),
                p95_bps=("shortfall_bps", lambda x: x.quantile(0.95)),
                objective_bps=("objective_bps", "mean"),
                max_participation=("max_participation", "max"))
    # Both sides of a date share market data, so resample dates as clusters.
    paired = scores.groupby(["date", "policy"]).shortfall_bps.mean().unstack()
    delta = (paired.DQN - paired.TWAP).to_numpy()
    rng = np.random.default_rng(args.seed)
    means = delta[rng.integers(len(delta), size=(5000, len(delta)))].mean(1)
    ci = np.quantile(means, [0.025, 0.975]).tolist()
    metadata = {"config": asdict(config), "seed": args.seed, "episodes": args.episodes,
                "train_days": len(train_days), "test_days": len(test_days),
                "bars": len(frame), "dqn_minus_twap_bps": float(delta.mean()),
                "date_cluster_bootstrap_95pct": ci,
                "torch_version": torch.__version__,
                "numpy_version": np.__version__, "pandas_version": pd.__version__}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summary.to_csv(args.output / "summary.csv")
    table = ["| Policy | Mean cost bp | Std bp | 95th percentile bp | Mean objective bp |",
             "|---|---:|---:|---:|---:|"]
    for name, row in summary.iterrows():
        table.append(f"| {name} | {row.mean_bps:.3f} | {row.std_bps:.3f} | {row.p95_bps:.3f} | {row.objective_bps:.3f} |")
    report = f"""# Measured run

Seed {args.seed}; {args.episodes} training episodes; {len(train_days)} training days and {len(test_days)} test days.
Actual BTCUSDT hourly bars: Jan-Feb training, March 2024 test. Both buy and sell orders are evaluated.
Each order is {args.quantity:g} BTC. Lower implementation shortfall is better.

{chr(10).join(table)}

DQN minus TWAP mean cost: {delta.mean():.3f} bp. A paired date-cluster bootstrap interval is
[{ci[0]:.3f}, {ci[1]:.3f}] bp. This interval describes these replay dates, not training-seed uncertainty
or a live trading guarantee. Positive differences mean the learned agent did worse.

Prices and volume are observed exchange data. Fills, spread, impact and inventory risk are modeled.
Realized next-bar VWAP and volume enter fills only after the action. The model sees prior bars.
Maximum participation across all runs: {scores.max_participation.max():.2%}; no queue or capacity model.
The price path ignores our own trades. Large participation invalidates that approximation.

No parameters were selected on March results. This is one training seed and one test month.
Use more dates and training seeds before making a performance claim.
"""
    (args.output / "report.md").write_text(report)
    print(summary.round(3).to_string())
    print(f"Saved {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
