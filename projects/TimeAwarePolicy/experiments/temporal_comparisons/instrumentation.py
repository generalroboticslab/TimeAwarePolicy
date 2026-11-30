"""Time-reference selection and first-episode configuration capture."""
import numpy as np
import torch


def capture_reference(env, env_ids, geometry, clean_time, neighbors):
    if not hasattr(env, "reference_seen"):
        env.reference_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.heldout_geometry = {
            name: values.new_zeros((env.num_envs,) + values.shape[1:])
            for name, values in geometry.items()
        }
    fresh = ~env.reference_seen[env_ids]
    for key, values in geometry.items():
        env.heldout_geometry[key][env_ids[fresh]] = values[fresh]
    env.reference_seen[env_ids] = True

    estimator = env.cfg.get("reference_estimator", "nearest5")
    times = env.env_configs["time_used"]
    if estimator == "nearest5":
        return clean_time
    if estimator in ("nearest1", "nearest3"):
        return times[neighbors[:, :int(estimator[-1])]].mean(dim=1)
    if estimator == "random5":
        if not hasattr(env, "random_reference_ids"):
            rng = np.random.default_rng(env.cfg.get("seed", 61703))
            choices = [rng.choice(len(times), 5, replace=False) for _ in range(env.num_envs)]
            env.random_reference_ids = torch.as_tensor(np.stack(choices), device=times.device)
        return times[env.random_reference_ids[env_ids]].mean(dim=1)
    if estimator == "all_mean":
        return times.mean().expand_as(clean_time)
    if estimator == "reference02H":
        return torch.full_like(clean_time, .2 * env.max_eps_time)
    if estimator == "deadline0":
        return torch.zeros_like(clean_time)
    raise ValueError(f"Unknown time estimator: {estimator}")
