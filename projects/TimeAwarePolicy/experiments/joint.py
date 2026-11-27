"""Train with online time and motion references from random initialization."""
import argparse
from pathlib import Path

import isaacgym
from core.training.trainer import PolicyTrainer
from .protocol import atomic_json
from .runtime import TASKS, arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--updates", type=int, default=4500)
    parser.add_argument("--num-envs", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--output", default="results/joint")
    options = parser.parse_args()
    args = arguments(options.task, options.num_envs, options.seed, updates=options.updates,
                     output=options.output, joint=True)
    atomic_json(args.json_file_path, vars(args))
    trainer = PolicyTrainer(args)
    trainer.train()
    atomic_json(Path(args.instance_dir) / "online_reference.json", trainer.envs.online_reference.state())


if __name__ == "__main__":
    main()
