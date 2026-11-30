# Evaluation

## Strict 2,000-rollout evaluation

~~~bash
bash exec/TimeAwarePolicy/eval/run.sh \
  --saving --graphics_device_id -1 \
  --num_envs 2000 --target_success_eps 2000 --strict_eval \
  --checkpoint CHECKPOINT --index_episode best_rew
~~~

Strict mode gives every environment one rollout and then removes it from the
active set. The reported denominator is therefore exactly 2,000.

For a time-aware policy evaluated over the saved temporal calibration set:

~~~bash
bash exec/TimeAwarePolicy/eval/run.sh \
  --saving --graphics_device_id -1 \
  --num_envs 2000 --target_success_eps 2000 --strict_eval \
  --par_configs_eval true \
  --goal_ratio_range "[0.2, 1.0, 0.1]" \
  --checkpoint CHECKPOINT --index_episode best_rew
~~~

Fixed-set evaluation draws 2,000 rollouts from 1,000 configurations with
replacement. Paired stage-wise evaluation runs each of the 1,000 configurations
twice in the same order for both controllers.

## Metrics

Time-optimal policies:

- success rate over every rollout;
- completion time averaged only over successful episodes.

Time-aware CMDP policies:

- success rate over every rollout;
- absolute punctuality mismatch averaged only over successful episodes;
- cumulative and peak scene-instability metrics averaged only over successful
  episodes.

Training and evaluation record `eps_time_p` over successful episodes.

## Robustness conditions

Add the task-specific flags to the evaluation command above.

| Task | Condition | Extra flags |
|---|---|---|
| Cube | Restitution | `--add_restitution` |
| Cube | Disturbance | `--apply_disturbances --disturbance_v 10` |
| Pouring | 40 particles | `--num_gms_eval 40` |
| Drawer | Double friction | `--friction_mul 2` |
| Drawer | Six payload objects | `--num_props_eval 6` |

## Evaluation protocols

Use `launch_policy_evaluations` for time-optimal and CMDP checkpoints.
Use `launch_stagewise_stability` to compare constant and stage-wise time ratios
on paired configurations. First check the checkpoints and calibration sets
specified by each profile.

~~~bash
python -m projects.TimeAwarePolicy.evaluation.launch_policy_evaluations \
  --preflight-only \
  --train-res-dir /path/to/train_res \
  --eval-res-dir /path/to/eval_res

python -m projects.TimeAwarePolicy.evaluation.launch_stagewise_stability \
  --preflight-only full \
  --train-res-dir /path/to/train_res \
  --eval-res-dir /path/to/eval_res
~~~

Preflight prints the profile and resolved input paths. The evaluation saves
them in its manifest. See the [results guide](results.md) for plotting commands.

## Curves

The [training curve command](../README.md#results-and-plotting) plots metrics
by attempted update. Timing curves also read the offline W&B history.
