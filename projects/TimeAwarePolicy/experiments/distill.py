"""Distill the three temporal specialists on teacher- and student-visited states."""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import isaacgym
import torch
import torch.nn.functional as F

from core.agents.agent import get_agent
from .evaluate import load_actor
from .protocol import atomic_json, pack_features
from .runtime import TASKS, arguments, bundled_inputs, make_env, seed_all


@torch.inference_mode()
def collect(options):
    task = options.task
    checkpoint, bank = bundled_inputs(task)
    checkpoint = Path(options.teacher or checkpoint).resolve()
    args = arguments(task, options.num_envs, options.seed, checkpoint=checkpoint,
                     bank=options.reference_bank or bank)
    args.distill_endpoint_sampling = True
    config = json.loads((checkpoint.parents[1] / "config.json").read_text())
    args.unclip_temporal = config.get("unclip_temporal", False)
    env = make_env(args)
    teacher = load_actor(env, config, checkpoint)
    if options.stage == "refine":
        run = options.output / "teacher" / "student"
        saved = json.loads((run / "config.json").read_text())
        student = load_actor(env, saved, run / "checkpoints/eps_last")
        student.deterministic = False
    obs = env.reset()["obs"].clone()
    features, labels = [], []
    for step in range(options.control_steps):
        logits = teacher.actor(teacher.preprocess_obs(obs))
        alpha, beta = logits.exp().chunk(2, dim=-1)
        action = torch.distributions.Beta(alpha, beta).sample()
        action[::4] = (action[::4] + .025 * torch.randn_like(action[::4])).clamp(0, 1)
        if options.stage == "refine":
            packed = pack_features(obs, saved["shared_obs_width"], TASKS.index(task))
            student_action, _ = student.get_action_and_value(packed, action_only=True)
            use_student = ((torch.arange(env.num_envs, device=env.device) % 2 == 0)
                           | (torch.rand(env.num_envs, device=env.device) < .5))
            action = torch.where(use_student[:, None], student_action, action)
        if step % 2 == 0:
            features.append(obs.cpu())
            labels.append(logits.cpu())
        next_obs, _, _, _ = env.step(action)
        obs = next_obs["obs"].clone()
    data = dict(obs=torch.cat(features), target=torch.cat(labels), states=env.num_states,
                envs=env.num_envs, teacher_config=config, checkpoint=str(checkpoint))
    if not all(torch.isfinite(data[k]).all() for k in ("obs", "target")):
        raise ValueError("Collected nonfinite observations or labels")
    dest = options.output / options.stage / (task + ".pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)


def imitation_loss(predicted, target):
    alpha, beta = predicted.chunk(2, dim=-1)
    a, b = target.chunk(2, dim=-1)
    mean_error = (torch.sigmoid(alpha - beta) - torch.sigmoid(a - b)).square().mean()
    reference = torch.distributions.Beta(a.double().exp(), b.double().exp(), validate_args=False)
    fitted = torch.distributions.Beta(alpha.double().clamp(-15, 18).exp(),
                                      beta.double().clamp(-15, 18).exp(), validate_args=False)
    kl = torch.distributions.kl_divergence(reference, fitted).clamp_min(0)
    return F.smooth_l1_loss(predicted, target) + 4 * mean_error + .2 * torch.log1p(kl).mean()


def fit(options):
    dataset = []
    for task in TASKS:
        parts = [torch.load(options.output / stage / (task + ".pt"), map_location="cpu")
                 for stage in (("teacher", "refine") if options.stage == "refine" else ("teacher",))]
        if len(parts) == 2 and parts[0]["checkpoint"] != parts[1]["checkpoint"]:
            raise ValueError(f"Teacher checkpoint changed between collections for {task}")
        # Keep all visits from a single simulator slot on the same side of the split.
        observations, labels = [], []
        for part in parts:
            training = torch.arange(len(part["obs"])) % part["envs"] % 20 != 0
            observations.append(part["obs"][training])
            labels.append(part["target"][training])
        dataset.append((torch.cat(observations), torch.cat(labels), parts[0]["states"], parts[0]["teacher_config"]))
    width = max(d[0].shape[1] for d in dataset)
    state_width = max(d[2] for d in dataset)
    config = dict(dataset[0][3], shared_obs_width=width, shared_state_width=state_width,
                  hidden_size=[512, 256, 128], use_cost=False, use_fourier=False, use_lstm=False,
                  norm_obs=True, unclip_temporal=False, task_order=list(TASKS))
    dims = SimpleNamespace(num_observations=2*width+len(TASKS), num_states=2*state_width+len(TASKS),
                           num_actions=dataset[0][1].shape[1]//2, fourier_idxs=[])
    model = get_agent(dims, SimpleNamespace(**config), "cuda:0").eval()
    batches = [(pack_features(x.cuda(), width, i), y.cuda()) for i, (x, y, _, _) in enumerate(dataset)]
    if options.stage == "refine":
        previous = options.output / "teacher/student/checkpoints/eps_last"
        model.load_state_dict(torch.load(previous, map_location="cuda:0"), strict=True)
    else:
        samples = torch.cat([x for x, _ in batches])
        rms = model.obs_normalizer.running_mean_std
        rms.running_mean.copy_(samples.mean(0))
        rms.running_var.copy_(samples.var(0, unbiased=False))
        rms.count.fill_(len(samples))
        del samples
    batches = [(model.preprocess_obs(x), y) for x, y in batches]
    high, low = (.0006, .00004) if options.stage == "teacher" else (.00025, .00002)
    optimizer = torch.optim.AdamW(model.actor.parameters(), lr=high, weight_decay=1e-6)
    run = options.output / options.stage / "student"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    config.update(distill_updates=options.updates, distill_stage=options.stage, distill_seed=options.seed)
    atomic_json(run / "config.json", config)
    with (run / "fit.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["update", "training_loss"])
        for update in range(1, options.updates+1):
            xs, ys = [], []
            for x, y in batches:
                sample = torch.randint(len(x), (512,), device=x.device)
                xs.append(x[sample])
                ys.append(y[sample])
            loss = imitation_loss(model.actor(torch.cat(xs)), torch.cat(ys))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            optimizer.param_groups[0]["lr"] = low + (high-low)*(1+math.cos(math.pi*update/options.updates))/2
            if update == 1 or update % 500 == 0 or update == options.updates:
                log.writerow([update, float(loss)])
                stream.flush()
    model.save_checkpoint(run / "checkpoints", suffix="last")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--task", required=True, choices=TASKS)
    collect_parser.add_argument("--teacher", help="Defaults to the bundled full time-aware policy for this task")
    collect_parser.add_argument("--reference-bank")
    collect_parser.add_argument("--num-envs", type=int, default=768)
    collect_parser.add_argument("--control-steps", type=int, default=1200)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--updates", type=int, default=15000)
    for child in (collect_parser, fit_parser):
        child.add_argument("--stage", choices=("teacher", "refine"), required=True)
        child.add_argument("--output", type=Path, default=Path("results/distillation"))
        child.add_argument("--seed", type=int)
    options = parser.parse_args()
    if options.seed is None:
        options.seed = 86421 if options.stage == "teacher" else 86422
    if options.action == "collect" and (options.num_envs < 2 or options.control_steps < 1):
        parser.error("Collection requires at least two environments and one control step")
    if options.action == "fit" and options.updates < 1:
        parser.error("Training requires at least one update")
    seed_all(options.seed)
    torch.set_float32_matmul_precision("high")
    (collect if options.action == "collect" else fit)(options)


if __name__ == "__main__":
    main()
