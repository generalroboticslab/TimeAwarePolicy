# Temporal representation, calibration and policy comparisons

Run the examples from the repository root after [installation](../README.md#installation).
Set these shell variables before running any section. The examples use cube
stacking (`cube`). The other task keys are `gmpour` for pouring and `cabinet`
for drawer opening.

~~~bash
TASK=FrankaCubeStack
python_module=projects.TimeAwarePolicy.experiments.temporal_comparisons
~~~

## Matched clocks, calibration and motion thresholds (S6–S11)

Use the same time-optimal teacher, reference bank, seed, and update budget
for both clocks. Set `TEACHER` to the time-optimal run directory and train
the countdown student.

~~~bash
bash exec/TimeAwarePolicy/train/temporal_student.sh --task "$TASK" --checkpoint "$TEACHER" \
  --index_episode best_rew --physical-countdown --unclip_temporal
~~~

Set `STUDENT` to the resulting student run directory. After
[calibration](training.md#temporal-calibration), set `BANK` to its
`trajectories/init_configs.json`. Use the checkpoint index saved by each run.

~~~bash
bash exec/TimeAwarePolicy/train/time_aware.sh --task "$TASK" --checkpoint "$STUDENT" \
  --index_episode best --physical-countdown --unclip_temporal --threshold-rule linear \
  --reference_bank "$BANK" --num_updates 1500
~~~

For Full, omit `--physical-countdown` from both stages. Full observes the internal clock and commanded ratio. The countdown actor and critic observe physical time remaining and a constant ratio of one. The countdown rescales immediately when the command changes. Use 1,500 final-stage updates for the paired representation comparison on each task and an explicit `--episodeLength 3600` on Drawer.

Set `POLICY` to the trained run's `checkpoints/eps_last`. Evaluate both
policies with the same seeds and reference bank. Each command scores one
episode per held-out configuration (2,000 total) and records a hash of the
configurations. The stage-wise command uses the schedule in the evaluation profile.

~~~bash
for ratio in 0.05 0.10 0.15 0.2 0.5 1.0; do
  python -m "$python_module.evaluate" --task cube --checkpoint "$POLICY" --reference-bank "$BANK" \
    --ratio "$ratio" --freeze-finished --output "results/clocks/full/cube/$ratio"
done
python -m "$python_module.evaluate" --task cube --checkpoint "$POLICY" --reference-bank "$BANK" \
  --ratio 0.5 --stagewise --freeze-finished --output results/clocks/full/cube/stages
~~~

Use a distinct output directory for each policy. For S10–S11, train each threshold with `--threshold-rule constant`, `linear` or `quadratic`, then evaluate its own checkpoint at 0.2, 0.5 and 1. Cube used 1,500 updates and `--mean-actions`. Pouring used 2,500 updates and sampled actions. The evaluation saves timing error and peak motion on successful trials and cumulative instability cost on every trial.

For S8, the measured calibration entry point accepts the calibration arguments in the [training guide](training.md). It records collection wall time, attempted rollouts, successful trials and serialization time. Add `--benchmark-lookup` to a held-out evaluation for synchronized single-query latency. Record the elapsed time of each of the three training stages independently for the training subtotal.

~~~bash
python -m "$python_module.calibrate" --saving --task_name "$TASK" --checkpoint "$STUDENT" --index_episode best \
  --graphics_device_id -1 --num_envs 10000 --target_success_eps 10000 --target_record_eps 1000 \
  --save_threshold 10 --record_init_configs --use_par_checkpoint
for estimator in nearest1 nearest3 nearest5 random5 all_mean deadline0 reference02H; do
  python -m "$python_module.evaluate" --task cube --ratio 0.5 --estimator "$estimator" \
    --reference-bank "$BANK" --benchmark-lookup --freeze-finished --output "results/calibration/cube/$estimator"
done
python -m "$python_module.reference_error" --task cube --reference-bank "$BANK" --horizon-seconds 40
~~~

For S9, `--horizon-seconds` is the evaluation cutoff in seconds (2,400 physics ticks at 60 Hz for Cube). `reference02H` sets the temporal lower bound to one fifth of that horizon. The leave-one-out calculation excludes the query configuration from the bank.

## PCN and joint training (S12–S13)

Set `STUDENT_WEIGHT` to the temporal-input student's `checkpoints/eps_*` file.
Start PCN and the staged policy from the same student and use the same task
reference bank. PCN starts with 20 completed episodes and keeps up to 4,096
trajectories, adding up to 128 per vectorized control step. Train for 1,500
updates of 32 steps in 16,384 environments. Each replay update uses 50
minibatches of 256 transitions. At evaluation, the PCN target is success
with zero timing error and zero cumulative motion cost.

~~~bash
for seed in 123456 234567 345678; do
  python -m "$python_module.pcn" --task cube --seed "$seed" --initialize "$STUDENT_WEIGHT" \
    --reference-bank "$BANK" --output results/pcn
  python -m "$python_module.joint" --task cube --seed "$seed" --output results/joint
done
~~~

Joint training starts with random weights. It applies dense task shaping, punctuality and the motion constraint from the first update. Successful fast-command trials update both reference estimates. The default budget is 4,500 updates. For staged controls, use the final time-aware training command with 1,500 updates per seed.

For PCN and its matched staged policy, use mean actions, the native reset
timing, and the same reference bank. Set `PCN_CHECKPOINT` to the run's
`pcn_last.pt` and `SEED` to its training seed. For joint training and its
staged comparison, the evaluator defaults to sampled actions and four physics
ticks per control interval. Use `--horizon 4200` for that comparison on Drawer.

~~~bash
for ratio in 1.0 0.5 0.2; do
  python -m "$python_module.evaluate" --task cube --checkpoint "$PCN_CHECKPOINT" --reference-bank "$BANK" \
    --task-policy "$STUDENT_WEIGHT" --ratio "$ratio" --mean-actions --native-reset-cadence \
    --output "results/eval/pcn/cube/$SEED/$ratio"
done
python -m "$python_module.summarize" results/eval/pcn/cube/*/*
~~~

Use one output directory per method, task, seed, and time ratio. The summary
weights time ratios equally within each seed and reports success-rate SD
across seeds. It reports timing-error SD and SE over successful episodes.

## Distillation into a shared policy (S14)

The default teachers are the three bundled full time-aware policies. To use independently trained teachers, pass the appropriate `--teacher` checkpoint and `--reference-bank` on each collection call. Use the same teacher for both stages of a task. The first fit uses 15,000 updates on teacher-visited states. The second uses another 15,000 updates on the combined dataset, including teacher labels at student-visited states. Each update draws 512 samples per task. Feature masks and explicit task identity allow one shared actor to use task-specific observations.

~~~bash
for stage in teacher refine; do
  for task in cube gmpour cabinet; do
    python -m "$python_module.distill" collect --stage "$stage" --task "$task" --output results/distillation
  done
  python -m "$python_module.distill" fit --stage "$stage" --output results/distillation
done
for task in cube gmpour cabinet; do
  for ratio in 1.0 0.5 0.2; do
    python -m "$python_module.evaluate" --task "$task" --ratio "$ratio" \
      --output "results/eval/teacher/$task/$ratio"
    python -m "$python_module.evaluate" --task "$task" --ratio "$ratio" \
      --checkpoint results/distillation/refine/student/checkpoints/eps_last \
      --output "results/eval/shared/$task/$ratio"
  done
done
~~~

For custom teachers, supply their native checkpoint to the teacher evaluation and as `--task-policy` for the shared evaluation. Use the same bank, seed and cutoff for both. The default evaluation uses sampled actions. Compare the saved configuration hashes before comparing teacher and student performance. Each output directory contains `episodes.npz` and `summary.json`.
