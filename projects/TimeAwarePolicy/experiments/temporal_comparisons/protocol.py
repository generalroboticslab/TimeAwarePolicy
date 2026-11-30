"""Shared numerical routines for the temporal policy comparisons."""
import json
from pathlib import Path

import numpy as np
import torch


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def non_dominated(values):
    """Keep returns for which no other return is strictly better on at least one axis and no worse on all axes."""
    values = np.asarray(values)
    weak = np.all(values[None, :, :] >= values[:, None, :], axis=-1)
    strict = np.any(values[None, :, :] > values[:, None, :], axis=-1)
    return ~np.any(weak & strict, axis=1)


def suffix_returns(rewards):
    return torch.flip(torch.cumsum(torch.flip(rewards, [0]), 0), [0])


def pack_features(x, width, task, tasks=3):
    """Concatenate padded native features, their validity mask and a task one-hot."""
    padded = x.new_zeros((len(x), width))
    padded[:, :x.shape[-1]] = x
    mask = torch.zeros_like(padded)
    mask[:, :x.shape[-1]] = 1
    label = x.new_zeros((len(x), tasks))
    label[:, task] = 1
    return torch.cat((padded, mask, label), dim=-1)


class OnlineReference:
    """Accumulate timing and motion over qualifying fast-command successes."""
    def __init__(self, horizon, minimum_ratio=.2, motion_guess=1.5):
        self.horizon = float(horizon)
        self.cap = minimum_ratio * self.horizon
        self.time = self.cap
        self.motion = motion_guess
        self.count = 0
        self.time_sum = 0.
        self.motion_sum = 0.
        self.capped_observations = 0

    def update(self, durations, peaks):
        durations, peaks = np.asarray(durations), np.asarray(peaks)
        if not len(durations):
            return
        self.count += len(durations)
        self.time_sum += float(durations.sum())
        self.motion_sum += float(peaks.sum())
        self.capped_observations += int((durations > self.cap).sum())
        self.time = max(.05, min(self.time_sum / self.count, self.cap))
        self.motion = max(1e-4, self.motion_sum / self.count)

    def state(self):
        return vars(self).copy()
