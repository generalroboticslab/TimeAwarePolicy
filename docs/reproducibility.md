# Reproducibility

## Determinism

Training seeds Python, NumPy, and PyTorch and enables deterministic cuDNN
behavior by default. Isaac Gym GPU physics can still exhibit platform- and
driver-dependent numerical variation. Record the GPU model, driver, CUDA
runtime, command, seed, code commit, and checkpoint hashes for every reported
campaign.

## Domain randomization

Randomization expands through a curriculum. Ratio 0 uses the narrowest
settings; ratio 1 uses the configured full range. Full observation noise
includes:

- source position ±0.01 m and source orientation ±π/60 rad;
- source-to-target relative position ±0.01 m for Cube and GM Pour;
- drawer handle position ±0.01 m;
- end-effector position ±0.01 m and orientation ±π/60 rad;
- current arm joint position ±π/60 rad.

Target poses are spatially randomized, but target orientation is not a
separate actor observation for Cube or GM Pour. Controller randomization uses
gripper velocity noise ±0.005 m/s and a sampled 0.1–0.3 s delay after a
gripper-mode change is detected.

## Task semantics

Cube success requires 5 cm of end-effector clearance by default. Each run
records this setting. Cabinet has no general contact-force cutoff because
grasping the handle produces large forces.

## Temporal calibration sampling

The 1,000-entry fixed calibration sets supply configuration-specific minimum
completion times and instability thresholds. Fixed-set evaluation samples
entries with replacement. Paired stage-wise evaluation visits each entry
twice per controller, uses the same `T_goal = 2*T_min` for each pair, and
checks the pairing before plotting.

## Artifact integrity

Run `bash tests/release/check.sh` before checkpoint evaluation.
The release tests load all six bundled policies strictly against their recorded
MLP layouts. The verifier also checks each selected policy, reward normalizer,
saved config, and calibration-set files against
`projects/TimeAwarePolicy/paper/configs/bundled_files.json`, then
checks that every calibration-set field contains exactly 1,000 entries.
