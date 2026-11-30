"""Measure leave-one-out time-reference errors for a task's calibration bank."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

POSITION_FIELDS = {"cube": ("cubeA_state", "cubeB_state"), "gmpour": ("cupA_state", "cupB_state"),
                   "cabinet": ("cabinet_base_pose",)}


def predictions(bank, task, horizon, seed):
    times = np.asarray(bank["time_used"]).reshape(-1)
    if task == "cabinet":
        orientations = np.asarray(bank["cabinet_base_pose"])[:, 3:7]
        if not np.allclose(orientations, orientations[0]):
            raise ValueError("Drawer bank must share the cabinet orientation for handle-distance lookup")
    positions = [np.asarray(bank[key])[:, :3] for key in POSITION_FIELDS[task]]
    features = np.column_stack(positions + [np.asarray(bank["franka_state"])[:, :7]])
    if len(times) < 6 or len(np.unique(features, axis=0)) != len(times):
        raise ValueError("A leave-one-out bank needs six or more distinct configurations")
    distances = cdist(features, features)
    np.fill_diagonal(distances, np.inf)
    order = np.argsort(distances, axis=1, kind="stable")
    estimates = {f"nearest{k}": times[order[:, :k]].mean(axis=1) for k in (1, 3, 5)}
    rng = np.random.default_rng(seed)
    indices = np.arange(len(times))
    draws = [rng.choice(indices[indices != i], 5, replace=False) for i in indices]
    estimates.update(random5=times[draws].mean(axis=1), all_mean=(times.sum()-times)/(len(times)-1),
                     deadline0=np.zeros_like(times), reference02H=np.full_like(times, .2*horizon))
    return {name: np.abs(values-times) for name, values in estimates.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=POSITION_FIELDS, required=True)
    parser.add_argument("--reference-bank", required=True, type=Path)
    parser.add_argument("--horizon-seconds", required=True, type=float)
    parser.add_argument("--seed", type=int, default=61703)
    args = parser.parse_args()
    errors = predictions(json.loads(args.reference_bank.read_text()), args.task, args.horizon_seconds, args.seed)
    writer = csv.writer(sys.stdout)
    writer.writerow(["estimator", "configurations", "mae_seconds", "se_seconds"])
    for name, values in errors.items():
        writer.writerow([name, len(values), values.mean(), values.std(ddof=1)/np.sqrt(len(values))])


if __name__ == "__main__":
    main()
