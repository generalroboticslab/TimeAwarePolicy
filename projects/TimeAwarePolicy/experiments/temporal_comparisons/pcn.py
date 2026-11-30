"""Return-conditioned supervised replay for the native temporal adaptation task."""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import isaacgym
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.distributions import Beta

from core.agents.agent import get_agent
from .protocol import atomic_json, non_dominated, suffix_returns
from .runtime import TASKS, arguments, make_env, seed_all


def episode_objectives(info):
    success = info['success'].float()
    return torch.stack((success, -success * info['eps_time_p'].abs().clamp(max=5),
                        -info['cost'][:, 1]), dim=-1)


def ideal_command(n, device):
    returns = torch.zeros(n, 3, device=device)
    returns[:, 0] = 1
    return returns


def advance(command, reward):
    command.sub_(reward)
    command[:, 0].clamp_(0, 1)
    command[:, 1:].clamp_(max=0)


class MatchedPCN(nn.Module):
    def __init__(self, env, config, state=None):
        super().__init__()
        self.base = get_agent(env, SimpleNamespace(**config), env.device)
        if state is not None:
            self.base.load_state_dict(state, strict=True)
        self.base.eval()
        if config.get("unclip_temporal"):
            self.base.enable_unclipped_temporal()
        for name, param in self.base.named_parameters():
            param.requires_grad_(name.startswith('actor.'))
        self.state = nn.Sequential(nn.Linear(self.base.obs_dim, 64), nn.Sigmoid())
        self.command = nn.Sequential(nn.Linear(3, 64), nn.Sigmoid())
        self.output = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, self.base.action_logits_num))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.to(env.device)

    def distribution(self, obs, returns):
        x = self.base.preprocess_obs(obs)
        # Keep physical units in replay. Compress the unbounded cumulative cost at the input.
        command = torch.stack((returns[:, 0], returns[:, 1] / 5,
                               -torch.log1p((-returns[:, 2]).clamp_min(0))), dim=-1)
        logits = self.base.actor(x) + self.output(self.state(x) * self.command(command))
        alpha, beta = logits.exp().chunk(2, -1)
        return Beta(alpha, beta)


def priorities(values):
    """Original PCN return distance, duplicate penalty and crowding threshold."""
    # Within each success level, scan points in descending punctuality order.
    # A point survives if it improves motion and no better success level dominates it.
    unique_values, first = np.unique(values, axis=0, return_index=True)
    best_by_level = []
    frontier_indices = []
    for level in np.unique(unique_values[:, 0])[::-1]:
        ids = np.flatnonzero(unique_values[:, 0] == level)[::-1]
        times, motion = unique_values[ids, 1:].T
        prior_motion = np.r_[-np.inf, np.maximum.accumulate(motion)[:-1]]
        survives = motion > prior_motion
        for better_times, better_motion in best_by_level:
            count = np.searchsorted(-better_times, -times, side='right')
            survives &= (count == 0) | (motion > better_motion[np.maximum(count - 1, 0)])
        frontier_indices.extend(first[ids[survives]])
        best_by_level.append((times, np.maximum.accumulate(motion)))
    distinct = np.asarray(frontier_indices, dtype=int)
    front = values[distinct]
    _, nearest = cKDTree(front).query(values)
    score = -np.linalg.norm(values - front[nearest], axis=1)
    duplicates = np.ones(len(values), dtype=bool)
    duplicates[distinct] = False
    score[duplicates] -= 1e-5
    normalized = (values - values.min(0)) / (np.ptp(values, axis=0) + 1e-8)
    crowding = np.zeros_like(normalized)
    for j in range(values.shape[1]):
        order = normalized[:, j].argsort()
        crowding[order[[0, -1]], j] = 1
        crowding[order[1:-1], j] = normalized[order[2:], j] - normalized[order[:-2], j]
    score[crowding.sum(1) <= .2] *= 2
    return score


class Archive:
    def __init__(self, capacity):
        self.capacity = capacity
        self.episodes = []
        self.front = None

    def values(self):
        return np.stack([ep['returns'][0].numpy() for ep in self.episodes])

    def update(self, arrivals):
        keep = min(len(self.episodes), self.capacity - len(arrivals))
        if keep < len(self.episodes):
            order = np.argsort(priorities(self.values()), kind='stable')[::-1]
            self.episodes = [self.episodes[i] for i in order[:keep]]
        self.episodes.extend(arrivals)
        self.front = None

    def commands(self, n, device, frontier_pool):
        if not self.episodes:
            return ideal_command(n, device)
        if self.front is None:
            values = self.values()
            best = values[priorities(values).argsort()[-frontier_pool:]]
            self.front = np.unique(best[non_dominated(best)], axis=0)
        front = self.front
        result = front[np.random.randint(len(front), size=n)].copy()
        axis = np.random.randint(1, 3, size=n)
        result[np.arange(n), axis] += np.random.uniform(size=n) * front.std(0)[axis]
        result[:, 0] = 1
        result[:, 1:] = np.minimum(result[:, 1:], 0)
        return torch.as_tensor(result, device=device)

    def fit(self, model, optimizer, job, device):
        lengths = torch.tensor([len(ep['obs']) for ep in self.episodes], device=device)
        starts = lengths.cumsum(0) - lengths
        data = {k: torch.cat([ep[k] for ep in self.episodes]) for k in self.episodes[0]}
        losses = []
        for _ in range(job.fit_steps):
            ep = torch.randint(len(lengths), (job.batch_size,), device=device)
            i = starts[ep] + (torch.rand(job.batch_size, device=device) * lengths[ep]).long()
            i = i.cpu()
            dist = model.distribution(data['obs'][i].to(device), data['returns'][i].to(device))
            loss = -dist.log_prob(data['actions'][i].to(device)).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        return float(torch.stack(losses).mean())


def collect_candidates(pool, limit, ended, positions, history):
    # Independent random priorities give a uniform sample of all completions across
    # the entire rollout, even when different simulator ticks finish unequal counts.
    keys = torch.rand(len(ended), device=ended.device)
    top, indices = keys.topk(min(limit, len(ended)))
    cutoff = pool[-1][0] if len(pool) == limit else -1
    for key, slot in zip(top.tolist(), ended[indices].tolist()):
        if key <= cutoff:
            break
        length = int(positions[slot])
        obs, actions, rewards = [buf[:length, slot].cpu() for buf in history]
        pool.append((key, dict(obs=obs, actions=actions, returns=suffix_returns(rewards))))
    pool.sort(key=lambda item: item[0], reverse=True)
    del pool[limit:]


def collect_step(ended, positions, history, limit):
    selected = ended[torch.randperm(len(ended), device=ended.device)[:limit]]
    lengths = positions[selected]
    lengths_cpu = lengths.tolist()
    steps = torch.arange(max(lengths_cpu), device=ended.device)
    rows, ticks = (steps[None, :] < lengths[:, None]).nonzero(as_tuple=True)
    slots = selected[rows]
    # Batch the transfer for this step and give retained episodes their own storage.
    tensors = [buf[ticks, slots].cpu().split(lengths_cpu) for buf in history]
    return [dict(obs=x.clone(), actions=u.clone(), returns=suffix_returns(rew))
            for x, u, rew in zip(*tensors)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--output', default='results/pcn')
    parser.add_argument('--reference-bank')
    parser.add_argument('--initialize', required=True)
    for name, default in [('seed', 123456), ('updates', 1500), ('num-envs', 16384), ('steps', 32),
                          ('capacity', 4096), ('bootstrap', 20), ('episodes-per-step', 128),
                          ('fit-steps', 50), ('batch-size', 256)]:
        parser.add_argument('--' + name, type=int, default=default)
    parser.add_argument('--lr', type=float, default=1e-3)
    job = parser.parse_args()
    assert 0 < job.episodes_per_step * job.steps <= job.capacity and 0 < job.bootstrap <= job.capacity
    seed_all(job.seed)
    a = arguments(job.task, job.num_envs, job.seed, updates=job.updates, output=job.output,
                  checkpoint=job.initialize, bank=job.reference_bank)
    a.warmup_iters = 0
    a.reset_critic = False
    assert a.fixed_configs and a.use_cost and a.vel_match and a.no_dense
    folder = Path(a.instance_dir)
    atomic_json(folder / 'job.json', vars(job))
    print('Output', folder, flush=True)
    checkpoint = Path(job.initialize).resolve()
    base_config = json.loads((checkpoint.parents[1] / "config.json").read_text())
    a.unclip_temporal = base_config.get("unclip_temporal", False)
    atomic_json(a.json_file_path, vars(a))
    env = make_env(a)
    device, n = env.device, env.num_envs
    model = MatchedPCN(env, base_config, torch.load(checkpoint, map_location=device))
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=job.lr)
    replay = Archive(job.capacity)
    max_length = math.ceil(env.max_episode_length / env.control_freq_inv) + 3
    history = [torch.empty(max_length, n, width, device=device)
               for width in (env.num_observations, env.num_actions, 3)]
    positions = torch.zeros(n, dtype=torch.long, device=device)
    slots = torch.arange(n, device=device)
    previous_done = torch.zeros(n, dtype=torch.bool, device=device)
    obs = env.reset()['obs'].clone()
    command = ideal_command(n, device)
    with torch.no_grad():
        base_dist = model.base.get_action_and_value(obs, action_only=True)[1]
        initial_dist = model.distribution(obs, command)
        assert torch.equal(base_dist.concentration1, initial_dist.concentration1)
        assert torch.equal(base_dist.concentration0, initial_dist.concentration0)
    assert {'time_ratio','time_to_end'} <= set(env.obs_slice)
    atomic_json(folder / 'inputs.json', dict(native=env.num_observations, additional=3,
                slots={k:str(env.obs_slice[k]) for k in ('time_ratio','time_to_end')},
                identical_initial_policy=True, additional_inputs=['success', 'punctuality', 'motion_cost']))
    started = time.time()
    for iteration in range(1, job.updates + 1):
        candidates = []
        bootstrap_remaining = max(0, job.bootstrap - len(replay.episodes))
        arrivals = []
        completed = successes = 0
        for _ in range(job.steps):
            with torch.no_grad():
                actions = model.distribution(obs, command).sample()
            valid = ~previous_done
            history[0][positions[valid], slots[valid]] = obs[valid]
            history[1][positions[valid], slots[valid]] = actions[valid]
            out, _, done, info = env.step(actions)
            reward = episode_objectives(info)
            history[2][positions[valid], slots[valid]] = reward[valid]
            positions[valid] += 1
            ended = ((done > 0) & valid).nonzero().flatten()
            advance(command, reward * valid[:, None])
            if len(ended):
                completed += len(ended)
                successes += int(info['success'][ended].sum())
                if bootstrap_remaining:
                    collect_candidates(candidates, bootstrap_remaining, ended, positions, history)
                else:
                    arrivals.extend(collect_step(ended, positions, history, job.episodes_per_step))
                positions[ended] = 0
                command[ended] = replay.commands(len(ended), device, job.bootstrap)
            obs = out['obs'].clone()
            previous_done = done.bool().clone()
        arrivals.extend(ep for _, ep in candidates)
        replay.update(arrivals)
        loss = replay.fit(model, opt, job, device) if len(replay.episodes) >= job.bootstrap else None
        values = replay.values() if replay.episodes else None
        row = dict(iteration=iteration, interactions=iteration*n*job.steps, episodes=completed,
                   success_rate=successes/completed if completed else None, admitted=len(arrivals),
                   cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   archive_mib=sum(t.numel()*t.element_size() for ep in replay.episodes for t in ep.values())/2**20,
                   archive_episodes=len(replay.episodes), supervised_loss=loss, wall_seconds=time.time()-started,
                   archive_min=values.min(0).tolist() if values is not None else None,
                   archive_max=values.max(0).tolist() if values is not None else None)
        with (folder / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        print('PCN', json.dumps(row), flush=True)
        if iteration % 50 == 0 or iteration == job.updates:
            output = folder / ('pcn_last.pt' if iteration == job.updates else 'pcn_latest.pt')
            tmp = output.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(), base_config=base_config,
                       iteration=iteration, architecture_version=3, job=vars(job)), tmp)
            tmp.replace(output)
    atomic_json(folder / 'complete.json', dict(updates=job.updates, interactions=row['interactions'],
                                               mode='matched_pcn', seed=job.seed))


if __name__ == '__main__':
    main()
