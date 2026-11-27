"""Evaluate first episodes on paired held-out configurations and save the raw measurements."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import isaacgym
import numpy as np
import torch

from core.agents.agent import get_agent
from projects.TimeAwarePolicy.arguments.evaluation import get_args
from .pcn import MatchedPCN, advance, episode_objectives, ideal_command
from .protocol import atomic_json, pack_features
from .runtime import BUNDLE, REPO, TASKS, bundled_inputs, make_env, seed_all


def horizon(task, ratio):
    regular = {"cube": 2400, "gmpour": 2000, "cabinet": 3800}
    if ratio <= .05:
        return {"cube": 7200, "gmpour": 5400, "cabinet": 14400}[task]
    if ratio < .2:
        return 7200 if task == "cabinet" else 3600
    return regular[task]


def load_actor(env, config, checkpoint):
    dims = env
    if "shared_obs_width" in config:
        dims = SimpleNamespace(num_observations=2 * config["shared_obs_width"] + len(TASKS),
                               num_states=2 * config["shared_state_width"] + len(TASKS),
                               num_actions=env.num_actions, fourier_idxs=[])
    actor = get_agent(dims, SimpleNamespace(**config), env.device)
    actor.load_state_dict(torch.load(checkpoint, map_location=env.device), strict=True)
    actor.set_mode("eval")
    if config.get("unclip_temporal"):
        actor.enable_unclipped_temporal()
    return actor


def lookup_latency(env):
    query = env._compute_init_config_features(env.heldout_geometry).float()[:1]
    bank = env._knn_reference_features
    timings = []
    for repeat in range(30):
        torch.cuda.synchronize()
        start = time.perf_counter()
        indices = torch.topk(torch.cdist(query, bank), k=5, dim=1, largest=False).indices
        env.env_configs["time_used"][indices].mean(dim=1)
        torch.cuda.synchronize()
        if repeat >= 5:
            timings.append((time.perf_counter() - start) * 1000)
    return float(np.mean(timings))


@torch.no_grad()
def evaluate(options):
    task = options.task
    demo, bank = bundled_inputs(task)
    checkpoint = Path(options.checkpoint or demo).resolve()
    pcn = checkpoint.suffix == ".pt"
    folder = checkpoint.parent if pcn else checkpoint.parents[1]
    saved = json.loads((folder / "config.json").read_text())
    shared = "shared_obs_width" in saved
    native = Path(options.task_policy or demo).resolve() if (shared or pcn) else checkpoint
    native_config = json.loads((native.parents[1] / "config.json").read_text())
    task_name = BUNDLE[task]["task_name"]
    if native_config["task_name"] != task_name:
        raise ValueError(f"Checkpoint task must be {task_name}")
    argv = ["--task_name", task_name, "--checkpoint", str(native.parents[1]),
            "--index_episode", native.name[4:], "--num_envs", str(options.episodes),
            "--knn_configs_eval", "--apply_noise_eval", "true", "--goal_speed", str(options.ratio),
            "--episodeLength_eval", str(options.horizon or horizon(task, options.ratio)),
            "--graphics_device_id", "-1", "--seed", str(options.seed)]
    if options.stagewise:
        profile = json.loads((REPO / "projects/TimeAwarePolicy/paper/configs/stagewise_stability_evaluation.json").read_text())
        schedule = next(v for v in profile["tasks"].values() if v["task"] == task_name)
        for field in ("budget_portion", "speed_describe"):
            argv.extend(["--" + field, json.dumps(schedule[field])])
    args = get_args(argv)
    args.reference_bank = str(Path(options.reference_bank or args.reference_bank or bank).resolve())
    if pcn:
        args.unclip_temporal = saved.get("unclip_temporal", False)
    args.reference_estimator = options.estimator
    args.capture_reference = True
    args.fixed_configs = False
    args.stu_train = False
    args.warmup_rand = False
    args.eval_training_reset_tick = not options.native_reset_cadence
    env = make_env(args)
    if pcn:
        blob = torch.load(checkpoint, map_location=env.device)
        model = MatchedPCN(env, blob["base_config"])
        model.load_state_dict(blob["model"], strict=True)
        model.eval()
    else:
        model = load_actor(env, saved, checkpoint)
        model.deterministic = options.mean_actions
    seed_all(options.seed)
    env.reference_seen.zero_()
    env.reset_all()
    env.update_observations_dict()
    obs = env.reset()["obs"].clone()
    if not env.reference_seen.all():
        raise RuntimeError("Missing reference for a held-out start")
    geometry = np.concatenate([v.cpu().numpy().reshape(env.num_envs, -1)
                               for _, v in sorted(env.heldout_geometry.items())], axis=1)
    if len(np.unique(geometry, axis=0)) != env.num_envs:
        raise ValueError("Duplicate held-out configurations")
    target = env.real_time2end_init.flatten().clone()
    alive = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    success = torch.zeros_like(alive)
    cost = torch.zeros_like(target)
    elapsed = torch.zeros_like(target)
    peak = torch.zeros_like(target)
    command = ideal_command(env.num_envs, env.device) if pcn else None
    for _ in range(env.max_episode_length + 8):
        if pcn:
            dist = model.distribution(obs, command)
            action = dist.mean if options.mean_actions else dist.sample()
        else:
            features = pack_features(obs, saved["shared_obs_width"], TASKS.index(task)) if shared else obs
            action, _ = model.get_action_and_value(features, action_only=True)
        if options.freeze_finished:
            env.reset_buf[~alive] = 0
        out, _, done, info = env.step(action)
        obs = out["obs"]
        cost += info["cost"][:, 1] * alive
        if pcn:
            advance(command, episode_objectives(info))
            command[done.bool()] = ideal_command(int(done.bool().sum()), env.device)
        ended = alive & done.bool()
        success[ended] = info["success"][ended].flatten().bool()
        elapsed[ended] = info["eps_time"][ended].flatten()
        peak[ended] = info["eps_max_scevel"][ended].flatten()
        alive &= ~ended
        if not alive.any():
            break
    if alive.any():
        raise RuntimeError("Some first episodes did not finish within the evaluation horizon")
    arrays = {k: v.cpu().numpy() for k, v in dict(success=success, cost=cost, completion=elapsed,
                                                  goal=target, peak=peak).items()}
    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "episodes.npz", **arrays)
    errors = np.abs(arrays["completion"] - arrays["goal"])[arrays["success"]]
    summary = dict(vars(options), checkpoint=str(checkpoint), reference_bank=args.reference_bank,
                   configuration_sha256=hashlib.sha256(geometry.tobytes()).hexdigest(),
                   training_seed=saved.get("distill_seed", saved.get("seed")),
                   successes=int(success.sum()), success_rate=float(success.float().mean()),
                   timing_mae_s=float(errors.mean()) if len(errors) else None,
                   mean_cost=float(arrays["cost"].mean()))
    if options.benchmark_lookup:
        summary["mean_lookup_ms"] = lookup_latency(env)
    atomic_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--checkpoint", help="Native/shared eps_* or PCN pcn_last.pt")
    parser.add_argument("--task-policy", help="Native task configuration for a shared or PCN actor")
    parser.add_argument("--reference-bank")
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--benchmark-lookup", action="store_true", help="Time 25 synchronized, single-query five-neighbor lookups")
    parser.add_argument("--seed", type=int, default=61703)
    parser.add_argument("--ratio", type=float, default=.5)
    parser.add_argument("--stagewise", action="store_true")
    parser.add_argument("--mean-actions", action="store_true")
    parser.add_argument("--native-reset-cadence", action="store_true")
    parser.add_argument("--freeze-finished", action="store_true",
                        help="Suppress subsequent resets of scored slots, as in the threshold and countdown evaluations")
    parser.add_argument("--horizon", type=int, help="Evaluation cutoff in physics ticks")
    parser.add_argument("--estimator", choices=("nearest1", "nearest3", "nearest5", "random5",
                                                "all_mean", "deadline0", "reference02H"), default="nearest5")
    options = parser.parse_args()
    if options.episodes < 1 or not 0 < options.ratio <= 1:
        parser.error("Provide a positive episode count and a time ratio in (0, 1]")
    evaluate(options)


if __name__ == "__main__":
    main()
