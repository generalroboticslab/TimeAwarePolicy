"""Write the evaluation tables and figure summary, and verify the output files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from projects.TimeAwarePolicy.paper.definitions import (
    METHOD_DISPLAY,
    METHODS,
    TASK_DISPLAY,
    TASKS,
)


def format_mean_std(mean: float, std: float, n: int, digits: int = 3) -> str:
    if n > 1 and np.isfinite(std):
        return f"{mean:.{digits}f} ± {std:.{digits}f}"
    return f"{mean:.{digits}f} (n=1)"


def build_cmdp_training_table(
    data: pd.DataFrame, tables_dir: Path
) -> pd.DataFrame:
    """Summarize the final 100 attempted iterations of each selected run."""
    metrics = ("success_rate", "punctuality_mismatch_success_s", "cost")
    per_run = []
    for run_id, history in data.groupby("curve_run_id", sort=False):
        tail = history.sort_values("iteration").tail(100)
        first = tail.iloc[0]
        row = {
            "task_profile": first.task_profile,
            "method": first.comparison,
            "curve_run_id": run_id,
            "seed": first.seed,
            "source_campaign": first.source_campaign,
            "tail_start_iteration": int(tail.iteration.min()),
            "tail_end_iteration": int(tail.iteration.max()),
        }
        for metric in metrics:
            row[metric] = float(tail[metric].mean())
        per_run.append(row)
    per_run_frame = pd.DataFrame(per_run)
    per_run_frame.to_csv(tables_dir / "cmdp_final100_per_run.csv", index=False)

    rows = []
    for task in TASKS:
        for method in METHODS:
            group = per_run_frame[
                (per_run_frame.task_profile == task)
                & (per_run_frame.method == method)
            ]
            row = {
                "task": TASK_DISPLAY[task],
                "method": METHOD_DISPLAY[method],
                "runs": len(group),
                "summary_window": "final 100 iterations per selected run",
            }
            for metric in metrics:
                values = group[metric].to_numpy(float)
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else np.nan
                )
            row["success_rate_percent_mean"] = 100 * row["success_rate_mean"]
            row["success_rate_percent_std"] = 100 * row["success_rate_std"]
            row["formatted_success_rate_percent"] = format_mean_std(
                row["success_rate_percent_mean"],
                row["success_rate_percent_std"],
                len(group),
                2,
            )
            row["formatted_time_mismatch_s"] = format_mean_std(
                row["punctuality_mismatch_success_s_mean"],
                row["punctuality_mismatch_success_s_std"],
                len(group),
                3,
            )
            row["formatted_instability"] = format_mean_std(
                row["cost_mean"], row["cost_std"], len(group), 3
            )
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(
        tables_dir / "cmdp_training_final100_9x_metrics.csv", index=False
    )
    return result


def load_time_optimal_2000_table(tables_dir: Path) -> pd.DataFrame:
    path = tables_dir / "time_optimal_evaluation_12x_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    if len(frame) != 12 or not (frame.rollouts == 2000).all():
        raise RuntimeError(
            "Time-optimal strict evaluation table is not 12 x 2,000 rollouts"
        )
    return frame


def write_primary_tables(
    time_frame: pd.DataFrame,
    cmdp_frame: pd.DataFrame,
    tables_dir: Path,
) -> None:
    time_view = time_frame[[
        "task",
        "initial_policy",
        "formatted_success_rate_percent",
        "formatted_completion_time_s",
    ]].copy()
    time_view.columns = [
        "Task",
        "Initial Policy",
        "Success Rate (%)",
        "Completion Time (s)",
    ]
    cmdp_view = cmdp_frame[[
        "task",
        "method",
        "formatted_success_rate_percent",
        "formatted_time_mismatch_s",
        "formatted_instability",
    ]].copy()
    cmdp_view.columns = [
        "Task",
        "Method",
        "Success Rate (%)",
        "Time Mismatch (s)",
        "Instability",
    ]
    text = "# Primary result tables\n\n"
    text += "## Time-optimal policies\n\n"
    text += "Each policy is evaluated on 2,000 fresh configurations. Completion time is averaged over successful episodes.\n\n"
    text += time_view.to_markdown(index=False) + "\n\n"
    text += "## CMDP training\n\n"
    text += (
        "Each entry averages the final 100 attempted updates per run. "
        "Values show the mean ± SD across runs, or the single value for n=1.\n\n"
    )
    text += cmdp_view.to_markdown(index=False) + "\n"
    (tables_dir / "PRIMARY_TABLES.md").write_text(text)


def write_provenance(
    time_manifest: list[dict],
    cmdp_manifest: list[dict],
    cmdp_single_seed_manifest: list[dict],
    provenance_dir: Path,
) -> None:
    manifest = time_manifest + cmdp_manifest
    pd.DataFrame(manifest).to_csv(
        provenance_dir / "curve_source_manifest.csv", index=False
    )
    (provenance_dir / "curve_source_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    pd.DataFrame(cmdp_single_seed_manifest).to_csv(
        provenance_dir / "cmdp_real_single_seed_manifest.csv", index=False
    )
    (provenance_dir / "cmdp_real_single_seed_manifest.json").write_text(
        json.dumps(cmdp_single_seed_manifest, indent=2) + "\n"
    )


def write_summary(
    output_dir: Path,
    time_table: pd.DataFrame,
    cmdp_table: pd.DataFrame,
    stability_summary: pd.DataFrame | None,
) -> None:
    """Describe the figures and tables produced by this run."""
    text = "# Three-task results\n"
    if not time_table.empty and not cmdp_table.empty:
        text += """
## Training curves and tables

- [Time-optimal curves](training_curves/time_optimal/time_optimal_training_3x2.pdf) show success rate and completion time for each initializer quality. Cube completion times are derived from logged rewards and success rates.
- [CMDP curves](training_curves/cmdp/cmdp_training_3x3.pdf) show success rate, timing error, and instability by solver. The [single-seed figure](training_curves/cmdp/cmdp_training_real_single_seed_3x3.pdf) shows one run per task and solver.
- [Tables](tables/PRIMARY_TABLES.md) summarize the 2,000-configuration time-optimal evaluation and the final 100 CMDP training updates.

Shading shows one SD across the selected runs. For pouring and drawer initializers, the band spans three runs across training settings. For the Drawer CMDP curves, shading shows a centered 51-update SD within one run. The [source manifest](provenance/curve_source_manifest.csv) lists the runs and the initializer reward scales and horizons.
"""
    if stability_summary is not None:
        text += """
## Stage-wise stability

Both controllers run twice on each calibration configuration with the same target duration. The [stability plots](stagewise_stability/) show mean and peak object motion during stable stages for paired trials in which both controllers succeeded and recorded stable-stage samples. Cube curves show the mean ± SD within each manipulation-distance bin.

"""
        for row in stability_summary.itertuples():
            text += (
                f"- {row.task}, {row.controller_display}, {row.metric}: "
                f"{row.value_mean:.4f} ± {row.value_std:.4f} "
                f"(n={row.both_successful_valid_stable_rollouts} paired trials).\n"
            )
    (output_dir / "SUMMARY.md").write_text(text)


def validate(
    time_table: pd.DataFrame,
    cmdp_table: pd.DataFrame,
    include_stagewise_stability: bool,
    *,
    output_dir: Path,
    provenance_dir: Path,
    tables_dir: Path,
    time_optimal_dir: Path,
    cmdp_dir: Path,
    stagewise_stability_dir: Path,
    stagewise_stability_status: Path,
) -> None:
    expected = [
        time_optimal_dir / "time_optimal_training_3x2.pdf",
        time_optimal_dir / "time_optimal_training_3x2.png",
        cmdp_dir / "cmdp_training_3x3.pdf",
        cmdp_dir / "cmdp_training_3x3.png",
        cmdp_dir / "cmdp_training_real_single_seed_3x3.pdf",
        cmdp_dir / "cmdp_training_real_single_seed_3x3.png",
        tables_dir / "time_optimal_evaluation_12x_metrics.csv",
        tables_dir / "cmdp_training_final100_9x_metrics.csv",
        tables_dir / "PRIMARY_TABLES.md",
        provenance_dir / "curve_source_manifest.csv",
        provenance_dir / "cmdp_real_single_seed_manifest.csv",
        output_dir / "SUMMARY.md",
    ]
    if include_stagewise_stability:
        expected += [
            stagewise_stability_dir
            / "stagewise_stable_mean_object_motion_binned20.pdf",
            stagewise_stability_dir
            / "stagewise_stable_peak_object_motion_binned20.pdf",
            stagewise_stability_dir / "data" / "stable_object_motion_summary.csv",
            stagewise_stability_dir
            / "data"
            / "paired_fixed_bank_1000x2_per_controller.csv",
            stagewise_stability_dir
            / "data"
            / "evaluation_provenance_fullstable.json",
            stagewise_stability_status,
        ]
    missing = [
        str(path)
        for path in expected
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise RuntimeError(f"Missing outputs: {missing}")
    if len(time_table) != 12 or len(cmdp_table) != 9:
        raise RuntimeError("Primary table shape validation failed")
    validation = {
        "status": "passed",
        "training_x_label": "Iterations",
        "time_optimal_table_rows": len(time_table),
        "cmdp_training_table_rows": len(cmdp_table),
        "stagewise_stability_complete": include_stagewise_stability,
        "checked_files": [str(path) for path in expected],
    }
    (provenance_dir / "final_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
