# Included checkpoints

The repository includes one initializer and one final time-aware policy for
each task, plus the matching 1,000-configuration temporal calibration set.

| Task | Vanilla checkpoint | Time-aware checkpoint |
|---|---|---|
| Cube stacking | 20250716_142057_va_FrankaCubeStack | 20250717_162724_tw_FrankaCubeStack |
| GM pouring | 20250703_164406_va_FrankaGmPour | 20250715_123940_tw_FrankaGmPour |
| Drawer opening | 20250730_012004_va_FrankaCabinet | 20250730_151924_tw_FrankaCabinet |

The initializer folders contain init, last, best-success, and best-score policy
snapshots plus matching reward normalizers. The time-aware folders contain
last, best-success, and best-score snapshots. Use index_episode best_rew for
the public demos.

The [checkpoint manifest](../projects/TimeAwarePolicy/paper/configs/bundled_files.json)
lists each task's policy and calibration files, checksums, and calibration set size.
Verify the 24 files with:

~~~bash
bash tests/release/check.sh
~~~

Each checkpoint's `config.json` records its training settings, including any
parent checkpoint. The evaluator restores the saved architecture and controller
settings, then applies command-line overrides. For new training runs, start
from the initializer listed for the task.

Do not overwrite included folders. New runs receive timestamped names and
should be stored in a separate result root when comparing implementations.
