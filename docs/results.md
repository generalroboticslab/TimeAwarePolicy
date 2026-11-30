# Paper evaluation and figures

The evaluation and plotting scripts read three profiles from
`projects/TimeAwarePolicy/paper/configs/`.

| Definition | Scope |
|---|---|
| `policy_evaluation.json` | Strict time-optimal and CMDP evaluation jobs |
| `stagewise_stability_evaluation.json` | Paired staged/constant stability jobs and schedules |
| `figure_generation.json` | Available curve inputs, tables, stability status, and CMDP plots |

Each output manifest records the profile path and SHA-256 hash.

## 1. Verify inputs

The small demo bundle included in Git can be checked directly:

~~~bash
bash tests/release/check.sh
~~~

The full evaluations require the checkpoints and calibration sets named in
the profiles. These include inputs beyond the six bundled demo policies.
Check the input paths before launching the simulations.

~~~bash
python -m projects.TimeAwarePolicy.evaluation.launch_policy_evaluations \
  --profile projects/TimeAwarePolicy/paper/configs/policy_evaluation.json \
  --train-res-dir /path/to/train_res \
  --eval-res-dir /path/to/eval_res \
  --output-dir /path/to/evaluation_output \
  --preflight-only

python -m projects.TimeAwarePolicy.evaluation.launch_stagewise_stability \
  --profile projects/TimeAwarePolicy/paper/configs/stagewise_stability_evaluation.json \
  --train-res-dir /path/to/train_res \
  --eval-res-dir /path/to/eval_res \
  --output-dir /path/to/stagewise_stability_campaign \
  --preflight-only full
~~~

Preflight lists the resolved inputs and flags missing or ambiguous paths.

## 2. Run and validate stagewise stability

Run a short check (`canary`), then the full paired evaluation.

~~~bash
python -m projects.TimeAwarePolicy.evaluation.launch_stagewise_stability \
  --launch canary --gpus 0,1,2 \
  --train-res-dir /path/to/train_res \
  --eval-res-dir /path/to/eval_res \
  --output-dir /path/to/stagewise_stability_campaign

python -m projects.TimeAwarePolicy.evaluation.launch_stagewise_stability \
  --launch full --gpus 0,1,2 \
  --train-res-dir /path/to/train_res \
  --eval-res-dir /path/to/eval_res \
  --output-dir /path/to/stagewise_stability_campaign

python -m projects.TimeAwarePolicy.evaluation.validate_stagewise_stability \
  /path/to/stagewise_stability_campaign/full_fullstable_repeat2_status.json
~~~

Each controller runs twice on each of the 1,000 calibration configurations.
For trials where both controllers succeed and record stable-stage samples,
compute the mean and peak object motion during stable stages. The Cube plot
shows the mean ± SD within each of 20 manipulation-distance bins.

## 3. Build available figures and tables

Place the four training-history CSVs at the paths in `figure_generation.json`
under the output directory. Place the time-optimal evaluation table at
`tables/time_optimal_evaluation_12x_metrics.csv`. Then build the figures and tables.

~~~bash
python -m projects.TimeAwarePolicy.paper.build_results \
  --profile projects/TimeAwarePolicy/paper/configs/figure_generation.json \
  --output-dir /path/to/final_three_task \
  --review-cube-dir /path/to/cube_quality_campaign \
  --include-stagewise-stability \
  --stagewise-stability-status /path/to/stagewise_stability_campaign/full_fullstable_repeat2_status.json
~~~

To plot stage-wise stability directly from the paired evaluation results, run:

~~~bash
python -m projects.TimeAwarePolicy.plot stagewise-stability \
  --output-dir /path/to/final_three_task \
  --stagewise-stability-status /path/to/stagewise_stability_campaign/full_fullstable_repeat2_status.json
~~~

The builder saves PDF and PNG figures, the plotted values as CSVs, and a
manifest identifying the source runs.
