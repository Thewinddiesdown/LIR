"""Aggregate metrics over a batch of evaluation rollouts.

The Evaluator runs a policy on N test instances (optionally with sampling)
and produces per-instance results; ``EvalMetrics`` summarizes those into the
numbers reported in the paper's Table I:

* mean / min / max / std of mission time
* mission completion rate
* mean / total wall-clock decoding time

Times are stored in seconds internally; convenience properties expose them
in minutes for printing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class EvalMetrics:
    """Summary statistics over an evaluation run.

    Attributes
    ----------
    costs_s : (N,) float
        Per-instance mission times in seconds. Includes the penalty for
        instances that did not complete.
    mission_complete : (N,) bool
        True for instances that finished cleanly.
    decoding_time_s : float
        Total wall-clock time spent decoding (seconds).
    n_instances : int
        Number of instances evaluated.
    extra : dict
        Free-form bag for caller-specific extras (e.g. n_samples for
        sampling decoders, decode strategy name, etc.).
    """
    costs_s: torch.Tensor
    mission_complete: torch.Tensor
    decoding_time_s: float
    n_instances: int
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Aggregate stats                                                    #
    # ------------------------------------------------------------------ #

    @property
    def mean_cost_s(self) -> float:
        return float(self.costs_s.mean().item())

    @property
    def mean_cost_min(self) -> float:
        return self.mean_cost_s / 60.0

    @property
    def min_cost_s(self) -> float:
        return float(self.costs_s.min().item())

    @property
    def min_cost_min(self) -> float:
        return self.min_cost_s / 60.0

    @property
    def max_cost_s(self) -> float:
        return float(self.costs_s.max().item())

    @property
    def max_cost_min(self) -> float:
        return self.max_cost_s / 60.0

    @property
    def std_cost_s(self) -> float:
        # unbiased=False because we treat the test set as the full population
        return float(self.costs_s.std(unbiased=False).item())

    @property
    def std_cost_min(self) -> float:
        return self.std_cost_s / 60.0

    @property
    def completion_rate(self) -> float:
        return float(self.mission_complete.float().mean().item())

    @property
    def mean_decoding_time_s(self) -> float:
        return self.decoding_time_s / max(self.n_instances, 1)

    # ------------------------------------------------------------------ #
    # Pretty printing                                                    #
    # ------------------------------------------------------------------ #

    def summary(self) -> str:
        """One-line summary suitable for logging."""
        return (
            f"n={self.n_instances}  "
            f"mean={self.mean_cost_min:.2f}min  "
            f"min={self.min_cost_min:.2f}min  "
            f"max={self.max_cost_min:.2f}min  "
            f"std={self.std_cost_min:.2f}min  "
            f"complete={self.completion_rate * 100:.1f}%  "
            f"time/inst={self.mean_decoding_time_s * 1000:.1f}ms"
        )

    def as_dict(self) -> dict:
        """Flat dict suitable for json/csv export (excludes per-instance arrays)."""
        return {
            "n_instances":          self.n_instances,
            "mean_cost_min":        self.mean_cost_min,
            "min_cost_min":         self.min_cost_min,
            "max_cost_min":         self.max_cost_min,
            "std_cost_min":         self.std_cost_min,
            "completion_rate":      self.completion_rate,
            "mean_decoding_time_s": self.mean_decoding_time_s,
            "total_decoding_time_s": self.decoding_time_s,
            **{f"extra/{k}": v for k, v in self.extra.items()},
        }

    @classmethod
    def from_results(
        cls,
        costs_s: torch.Tensor,
        mission_complete: torch.Tensor,
        decoding_time_s: float,
        extra: Optional[dict] = None,
    ) -> "EvalMetrics":
        """Construct from raw per-instance tensors."""
        if costs_s.shape != mission_complete.shape:
            raise ValueError(
                f"Shape mismatch: costs {costs_s.shape}, "
                f"mission_complete {mission_complete.shape}"
            )
        return cls(
            costs_s=costs_s.detach().cpu(),
            mission_complete=mission_complete.detach().cpu(),
            decoding_time_s=decoding_time_s,
            n_instances=costs_s.numel(),
            extra=extra or {},
        )