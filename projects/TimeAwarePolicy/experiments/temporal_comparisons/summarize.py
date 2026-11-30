"""Aggregate local, first-episode evaluations of one method and task."""
import argparse
import json
from pathlib import Path

import numpy as np


def statistics(values):
    if not len(values):
        return dict(n=0, mean=None, sd=None, se=None)
    sd = float(values.std(ddof=1)) if len(values) > 1 else None
    return dict(n=len(values), mean=float(values.mean()), sd=sd,
                se=sd / np.sqrt(len(values)) if sd is not None else None)


def summarize(directories):
    runs = {}
    timings, costs, peaks = [], [], []
    protocol = None
    pairing = {}
    for directory in directories:
        summary = json.loads((directory / "summary.json").read_text())
        settings = tuple(summary[k] for k in ("task", "seed", "estimator", "stagewise", "mean_actions",
                                               "native_reset_cadence", "freeze_finished"))
        if protocol is not None and settings != protocol:
            raise ValueError("Aggregate one task and evaluation protocol at a time")
        protocol = settings
        key = (summary["training_seed"], summary["ratio"])
        if key in runs:
            raise ValueError(f"Duplicate training seed and command {key}")
        fingerprint = summary["configuration_sha256"]
        if pairing.setdefault(key[1], fingerprint) != fingerprint:
            raise ValueError(f"Unpaired configuration sets for ratio {key[1]}")
        with np.load(directory / "episodes.npz") as data:
            wins = data["success"]
            if wins.dtype != np.bool_ or len(wins) != summary["episodes"]:
                raise ValueError(f"Invalid success vector in {directory}")
            runs[key] = float(wins.mean())
            timings.append(np.abs(data["completion"][wins] - data["goal"][wins]))
            peaks.append(data["peak"][wins])
            costs.append(data["cost"])
    ratios = sorted({key[1] for key in runs})
    seeds = sorted({key[0] for key in runs})
    if len(runs) != len(seeds)*len(ratios):
        raise ValueError("Every seed must have an evaluation for every command")
    rates = np.array([np.mean([runs[seed, ratio] for ratio in ratios]) * 100 for seed in seeds])
    return dict(task=protocol[0], training_seeds=seeds, ratios=ratios,
                success_percent_across_seeds=statistics(rates),
                timing_error_seconds=statistics(np.concatenate(timings)),
                instability_cost=statistics(np.concatenate(costs)),
                peak_motion_successful_trials=statistics(np.concatenate(peaks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    print(json.dumps(summarize(parser.parse_args().directories), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
