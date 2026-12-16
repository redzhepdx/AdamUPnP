"""Task metrics of residual-RLPD episodes, aggregated with the imitation-learning eval functions.

An episode record (`ResidualCollector._episode_record`) carries the same fields `rollout_imitation_episode`
returns, so `summarize_with_intervals` and `summary_metrics` grade it exactly as IL eval does and
the numbers are comparable key for key. This module adds what IL does not log: the start-type split,
the failure-cause shares and the size of the residual correction.
"""

from typing import Any

import numpy as np

from adamu_pnp.imitation.sim_eval import summarize_with_intervals, summary_metrics

START_TYPES = ("flat", "side")
CAUSES = ("success", "fell", "empty_grasp", "wrong_drop", "edge", "dropped", "timeout", "other")
STAGES = ("approach", "carry", "place")
AXES = ("x", "y", "z")
GAIN_NAMES = (
    "success_2mm", "success_3mm", "success_5mm", "success_10mm", "success_15mm",
    "grasped", "carried", "dropped", "placed", "left_flipped", "xy_err_mm", "tilt_deg",
    "episode_len",
)  # fmt: skip


def termination_cause(
    success: bool, truncated: bool, fell: bool, metrics: dict[str, Any], rule_cause: str = ""
) -> str:
    """Why an episode ended; the first matching entry of `CAUSES` wins.

    Args:
        success: The episode ended with the env's success.
        truncated: The time limit ended it.
        fell: The nut left the table on the last step.
        metrics: The env's episode_metrics dict (may be empty).
        rule_cause: The env's `termination_cause` of the last step; only the opt-in failure rules
            ("empty_grasp", "wrong_drop") are read from it.
    """

    if success:
        return "success"

    if fell:
        return "fell"

    if rule_cause in ("empty_grasp", "wrong_drop"):
        return rule_cause

    if metrics.get("stopped_for_edge_lift") or metrics.get("closed_on_edge"):
        return "edge"

    if metrics.get("dropped"):
        return "dropped"

    return "timeout" if truncated else "other"


def _correction_metrics(prefix: str, records: list[dict[str, Any]]) -> dict[str, float]:
    """Step-weighted mean |correction| per axis and per episode stage, in mm.

    Args:
        prefix: Key prefix.
        records: Episode records.
    """
    steps = float(sum(r["length"] for r in records))
    axis_sum = np.sum([r["abs_delta_mm_sum"] for r in records], axis=0)
    stage_sum = np.sum([r["stage_abs_mm_sum"] for r in records], axis=0)
    stage_steps = np.sum([r["stage_steps"] for r in records], axis=0)
    metrics = {
        f"{prefix}/resid_abs_delta_mm/{a}": float(axis_sum[i] / steps) for i, a in enumerate(AXES)
    }

    for i, stage in enumerate(STAGES):
        if stage_steps[i] > 0:
            metrics[f"{prefix}/resid_stage_mm/{stage}"] = float(stage_sum[i] / stage_steps[i])

    return metrics


def rolling_metrics(prefix: str, records: list[dict[str, Any]]) -> dict[str, float]:
    """IL metric set plus residual stats over finished episodes; empty when there are none.

    Args:
        prefix: Key prefix, e.g. "train", "seed" or "eval".
        records: Episode records from the collector.
    """

    if not records:
        return {}

    metrics = summary_metrics(prefix, summarize_with_intervals(records))
    metrics[f"{prefix}/success"] = float(np.mean([r["success"] for r in records]))
    metrics[f"{prefix}/peak_lift_mm"] = float(np.mean([r["peak_lift_mm"] for r in records]))
    metrics[f"{prefix}/mean_correction_mm"] = float(
        np.mean([r["mean_correction_mm"] for r in records])
    )

    for cause in CAUSES:
        metrics[f"{prefix}/cause/{cause}"] = float(np.mean([r["cause"] == cause for r in records]))

    metrics.update(_correction_metrics(prefix, records))
    return metrics


def eval_metrics(prefix: str, records: list[dict[str, Any]]) -> dict[str, float]:
    """`rolling_metrics` plus the same IL metric set per start type (flat / side).

    Args:
        prefix: Key prefix, "eval" or "eval_base".
        records: Episode records of one eval arm.
    """
    metrics = rolling_metrics(prefix, records)

    for start in START_TYPES:
        group = [r for r in records if r["start_type"] == start]
        metrics[f"{prefix}/by_start/{start}/n_episodes"] = float(len(group))

        if group:
            metrics.update(
                summary_metrics(f"{prefix}/by_start/{start}", summarize_with_intervals(group))
            )

    return metrics


def gain_metrics(
    prefix: str, base_prefix: str, metrics: dict[str, float], base: dict[str, float]
) -> dict[str, float]:
    """Residual minus base for every shared IL metric, overall and per start type.

    Args:
        prefix: Residual arm prefix, e.g. "eval".
        base_prefix: Base arm prefix, e.g. "eval_base".
        metrics: `eval_metrics` of the residual arm.
        base: `eval_metrics` of the base arm.
    """
    scopes = ("", *(f"/by_start/{s}" for s in START_TYPES))
    gains = {}

    for scope in scopes:
        for name in GAIN_NAMES:
            key, base_key = f"{prefix}{scope}/{name}", f"{base_prefix}{scope}/{name}"

            if key in metrics and base_key in base:
                gains[f"{prefix}/gain{scope}/{name}"] = metrics[key] - base[base_key]

    return gains
