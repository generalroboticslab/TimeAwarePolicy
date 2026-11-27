"""Shared task settings and calibrated simulator construction."""
import json
import random
from pathlib import Path

import isaacgym  # Load the native library before PyTorch.
import numpy as np
import torch
from envs import isaacgymenvs

from projects.TimeAwarePolicy.arguments.training import parse_args

REPO = Path(__file__).resolve().parents[3]
BUNDLE = json.loads((REPO / "projects/TimeAwarePolicy/paper/configs/bundled_files.json").read_text())["tasks"]
TASKS = tuple(BUNDLE)
TRAIN_HORIZON = {"cube": 2000, "gmpour": 1600, "cabinet": 3600}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def bundled_inputs(task):
    spec = BUNDLE[task]
    policy = spec["time_aware_policy"]
    checkpoint = REPO / policy["directory"] / policy["selected_checkpoint"]
    bank = REPO / spec["reference_bank"]["directory"] / "trajectories/init_configs.json"
    return checkpoint, bank


def arguments(task, count, seed, *, bank=None, checkpoint=None, updates=1, output=None, joint=False):
    argv = [
        "--task_name", BUNDLE[task]["task_name"], "--num_envs", str(count),
        "--num_updates", str(updates), "--seed", str(seed),
        "--episodeLength", str(TRAIN_HORIZON[task]), "--init_curri_ratio", "1",
        "--success_threshold", "0", "--graphics_device_id", "-1",
        "--wandb", "false", "--time2end", "--time_ratio", "--use_cost",
        "--gamma", "1", "--value_bootstrap", "false", "--lr", "0.0002",
        "--epstimeRewardScale", "[100,100]", "--r2_threshold_rule", "linear",
    ]
    if not joint:
        checkpoint = Path(checkpoint or bundled_inputs(task)[0]).resolve()
        if checkpoint.parent.name != "checkpoints" or not checkpoint.name.startswith("eps_"):
            raise ValueError("Provide a policy file from a run's checkpoints directory")
        argv += ["--checkpoint", str(checkpoint.parents[1]), "--index_episode", checkpoint.name[4:],
                 "--fixed_configs", "--ratio_range", "[0.2,1]", "--no_dense",
                 "--reference_bank", str(Path(bank or bundled_inputs(task)[1]).resolve())]
    else:
        argv += ["--no_dense", "false"]
    if output:
        argv += ["--saving", "--train_res_dir", str(Path(output).resolve()),
                 "--force_name", ("joint_" if joint else "pcn_")]
    args = parse_args(argv)
    args.pre_train = False
    args.warmup_iters = 0
    args.minibatch_size = min(131072, count * args.num_steps)
    if joint:
        args.joint_reference = True
        args.ratio_range = [.2, 1.]
        args.joint_clock_scale = args.episodeLength / 60
    return args


def make_env(args):
    env = isaacgymenvs.make(seed=args.seed, task=args.task_name, num_envs=args.num_envs,
                            sim_device="cuda:0", rl_device="cuda:0", graphics_device_id=-1,
                            headless=True, force_render=False, custom_args=args)
    env.reset_all()
    env.update_observations_dict()
    return env
