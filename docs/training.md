# Training protocol

Run commands from the repository root. TASK is one of FrankaCubeStack,
FrankaGmPour, or FrankaCabinet.

Training logs to W&B when saving results. Set `--wandb_entity TEAM` and
`--wandb_project PROJECT`, or use `WANDB_MODE=offline` to log locally.
Each checkpoint's `config.json` records the settings for that run.

## Training budgets

| Stage | Cube stacking | Granular pouring | Drawer opening |
|---|---:|---:|---:|
| Initial task policy | 2,500 | 6,000 | 2,500 |
| Time-optimal fine-tuning | 1,500 | 2,500 | 1,500 |
| Temporal-input distillation | 1,500 | 2,500 | 1,500 |
| Time-aware CMDP fine-tuning | 1,500 | 2,500 | 1,500 |

Select the four initializer-quality checkpoints from the same initial-policy
run. Retain a distilled student when its strict evaluation success rate is
within 5 percentage points of its time-optimal teacher.

## Task settings

| Task | Initial/time-optimal/student horizon | Time-aware horizon |
|---|---:|---:|
| FrankaCubeStack | 500 | 2000 |
| FrankaGmPour | 500 | 1600 |
| FrankaCabinet | 800 | 2600 |

## 1. Initial task policy

~~~bash
bash exec/TimeAwarePolicy/train/initial_policy.sh \
  --task "$TASK"
~~~

Initial-policy training starts the domain-randomization curriculum at ratio 0.
After ten qualifying records above 90% rolling success, it expands the ratio
by 0.03. Once rolling success first reaches 90% while the ratio is still 0,
the command above saves an **unlabeled** candidate immediately and every five
accepted updates thereafter. Rejected updates do not need another snapshot
because they do not change the policy.

After training, preview the held-out evaluation commands and then execute them:

~~~bash
bash exec/TimeAwarePolicy/train/initializer_quality.sh \
  --task "$TASK" \
  --producer "$INITIAL_TRAINING_FOLDER" \
  --output-bank "$INITIALIZER_SET"

bash exec/TimeAwarePolicy/train/initializer_quality.sh \
  --task "$TASK" \
  --producer "$INITIAL_TRAINING_FOLDER" \
  --output-bank "$INITIALIZER_SET" \
  --execute
~~~

The first command is a dry-run: it prints the strict-evaluation commands
without launching them. `--execute` runs the evaluations and creates
`INITIALIZER_SET`, a folder containing the selected Q40/Q60/Q80/Q95
checkpoints and their measured-success metadata. This initializer checkpoint
set is separate from the temporal calibration set created after student
distillation.

Each candidate is measured on the same 2,000 newly sampled configurations at
full domain randomization, with observation/action noise enabled and no fixed
reference bank. Evaluation proceeds in update order until measured success
reaches 95%, or until all candidates are exhausted. Four distinct candidates
are assigned to the nominal 40/60/80/95 targets by minimum total absolute
error. The metadata records the measured success rate for each candidate.

## 2. Time-optimal fine-tuning

~~~bash
bash exec/TimeAwarePolicy/train/time_optimal.sh \
  --task "$TASK" \
  --checkpoint "$INITIAL_CHECKPOINT" \
  --index best
~~~

## 3. Temporal-input distillation

~~~bash
bash exec/TimeAwarePolicy/train/temporal_student.sh \
  --task "$TASK" \
  --checkpoint "$TIME_OPTIMAL_CHECKPOINT"
~~~

For student training, time_ratio defaults to true. The sampled time ratio
therefore controls the remaining-time clock.

## Temporal calibration

~~~bash
bash exec/TimeAwarePolicy/eval/temporal_calibration.sh \
  --checkpoint "$TEMPORAL_STUDENT"
~~~

The command loads the student's time-optimal parent policy and uses it to
measure minimum times and instability thresholds for 1,000 configurations.
It saves the calibration set under `eval_res/` for use with that student.

## 4. Time-aware CMDP fine-tuning

~~~bash
bash exec/TimeAwarePolicy/train/time_aware.sh \
  --task "$TASK" \
  --checkpoint "$TEMPORAL_STUDENT"
~~~

Set `--cmdp_method` to `np3o`, `ppo_lagrangian`, or `cpo`. Training reinitializes the
reward and cost critics and updates only the critics for the first 50 attempted
updates. PPO-Lagrangian also freezes its multiplier during warmup.
CPO uses its own max-KL trust region (default 0.01).

## Common optimization settings

| Setting | Value |
|---|---:|
| PPO learning rate | 0.0002 |
| Parallel environments | 16,384 |
| Control frequency | 20 Hz |
| Rollout steps per update | 32 |
| Rollout batch size | 524,288 |
| Minibatch size | 131,072 |
| Update epochs | 5 |
| Reward discount | 0.995 |
| GAE lambda | 0.95 |
| PPO clip coefficient | 0.2 |
| Reward/cost critic coefficient | 0.5 |
| Entropy coefficient | 0.005 |
| Gradient-norm limit | 0.5 |
| PPO target KL | 2.5 |
| Hidden widths | [256, 128, 64] |
| Task-success reward scale | 1,000 |

The stage scripts override these defaults for the distillation learning rate
and time-aware reward discount. They pass extra arguments to
[train.py](../projects/TimeAwarePolicy/train.py). Set `--num_updates` or
`--total_timesteps` to override the training budget. Logs record attempted
and accepted updates. Training curves use attempted updates on the x-axis.
