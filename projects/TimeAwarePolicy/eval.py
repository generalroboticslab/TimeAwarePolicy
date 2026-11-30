"""Command-line entrypoint for TimeAwarePolicy evaluation."""

import json
import os

from projects.TimeAwarePolicy.evaluation.policy_evaluator import TimeAwarePolicyEvaluator
from projects.TimeAwarePolicy.arguments.evaluation import get_args


def main(argv=None):
    args = get_args(argv)
    print(f"###### Evaluation PID is {os.getpid()} ######")
    if args.saving:
        with open(args.json_file_path, "w") as stream:
            json.dump(vars(args), stream, indent=4)

    evaluator = TimeAwarePolicyEvaluator(args)
    evaluator.run()


if __name__ == "__main__":
    main()
