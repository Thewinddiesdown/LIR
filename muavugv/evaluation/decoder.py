"""Decoding strategies for evaluation.

Two strategies, both wrapping :func:`muavugv.training.rollout.rollout_policy`:

* :func:`greedy_decode` — one rollout per instance with ``decode_type="greedy"``.
  Deterministic; produces the same answer every time. Fast.

* :func:`sampling_decode` — ``n_samples`` independent stochastic rollouts per
  instance, take the lowest-cost rollout as the final answer. Slower but
  generally produces better solutions than greedy (especially with
  n_samples=1024 or 10240, matching the paper).

Both return a :class:`DecodeResult` with per-instance costs, completion
flags, and the best-action-sequence indices (useful for visualization).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import torch

from muavugv.env.scenario import RoadNetwork
from muavugv.models.policy import Policy
from muavugv.training.rollout import rollout_policy


@dataclass
class DecodeResult:
    """Output of a decoding run on a batch of instances.

    Attributes
    ----------
    cost : (B,) float
        Best mission time achieved per instance (seconds).
    mission_complete : (B,) bool
        True if the chosen rollout finished cleanly.
    decoding_time_s : float
        Total wall-clock time for the entire decode call (seconds).
    n_samples : int
        How many rollouts were sampled per instance. Always 1 for greedy.
    """
    cost: torch.Tensor
    mission_complete: torch.Tensor
    decoding_time_s: float
    n_samples: int


# ==========================================================================
#  Greedy
# ==========================================================================

def greedy_decode(
    policy: Policy,
    batch: dict[str, torch.Tensor],
    *,
    n_uav: int,
    n_ugv: int,
    scheduler: str = "sortie",
    road_network: Optional[RoadNetwork] = None,
    max_steps: int = 250,
    device: torch.device | str = "cpu",
) -> DecodeResult:
    """Deterministic argmax decode. One pass per instance."""
    was_training = policy.training
    policy.eval()

    t0 = time.time()
    with torch.no_grad():
        res = rollout_policy(
            policy, batch,
            n_uav=n_uav, n_ugv=n_ugv,
            scheduler=scheduler, decode_type="greedy",
            road_network=road_network, max_steps=max_steps,
            device=device,
        )
    dt = time.time() - t0

    if was_training:
        policy.train()

    return DecodeResult(
        cost=res.cost.detach().cpu(),
        mission_complete=res.mission_complete.detach().cpu(),
        decoding_time_s=dt,
        n_samples=1,
    )


# ==========================================================================
#  Sampling (best-of-N)
# ==========================================================================

def sampling_decode(
    policy: Policy,
    batch: dict[str, torch.Tensor],
    *,
    n_samples: int,
    n_uav: int,
    n_ugv: int,
    scheduler: str = "sortie",
    road_network: Optional[RoadNetwork] = None,
    max_steps: int = 250,
    device: torch.device | str = "cpu",
    sample_batch_size: Optional[int] = None,
    temperature: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> DecodeResult:
    """Stochastic decode, return the best sample per instance.

    Implementation
    --------------
    We tile the input batch ``n_samples`` times along the batch dimension,
    run a single forward, then reduce by ``argmin(cost)`` per original
    instance. This is dramatically faster than a Python loop over samples
    because the encoder runs once for all replicas.

    For very large ``n_samples`` (e.g. 10240) tiling may OOM, so we expose
    ``sample_batch_size`` to chunk the samples into smaller groups and
    aggregate the per-instance best across chunks.

    Parameters
    ----------
    policy : Policy
    batch : dict
        Collated scenario batch. The batch dim is B; we will replicate it.
    n_samples : int
        How many stochastic rollouts per instance. Must be >= 1.
    n_uav, n_ugv : int
    scheduler : str
    road_network : RoadNetwork, optional
    max_steps : int
    device : torch.device | str
    sample_batch_size : int, optional
        Maximum number of *replicas* per forward. If None, all ``n_samples``
        replicas are run in one shot. Smaller values trade speed for
        memory. Recommended: 256 or 1024 for big problems.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    was_training = policy.training
    policy.eval()

    B = next(iter(batch.values())).shape[0]
    device = torch.device(device)

    if sample_batch_size is None:
        sample_batch_size = n_samples

    # Per-instance running best (initially +inf, will be replaced by first chunk)
    best_cost = torch.full((B,), float("inf"))
    best_complete = torch.zeros(B, dtype=torch.bool)

    t0 = time.time()
    samples_done = 0
    while samples_done < n_samples:
        chunk = min(sample_batch_size, n_samples - samples_done)
        tiled = _tile_batch(batch, chunk)  # each tensor: (B*chunk, ...)

        with torch.no_grad():
            res = rollout_policy(
                policy, tiled,
                n_uav=n_uav, n_ugv=n_ugv,
                scheduler=scheduler, decode_type="sampling",
                road_network=road_network, max_steps=max_steps,
                device=device,
                fixed_tau=temperature, top_k=top_k, top_p=top_p,
            )
        # res.cost: (B*chunk,). Reshape to (chunk, B), reduce over samples.
        cost_grid = res.cost.detach().cpu().view(chunk, B)
        complete_grid = res.mission_complete.detach().cpu().view(chunk, B)

        chunk_best_cost, chunk_best_idx = cost_grid.min(dim=0)  # (B,)
        chunk_best_complete = complete_grid.gather(0, chunk_best_idx.unsqueeze(0)).squeeze(0)

        # Merge with running best
        update = chunk_best_cost < best_cost
        best_cost = torch.where(update, chunk_best_cost, best_cost)
        best_complete = torch.where(update, chunk_best_complete, best_complete)

        samples_done += chunk

    dt = time.time() - t0

    if was_training:
        policy.train()

    return DecodeResult(
        cost=best_cost,
        mission_complete=best_complete,
        decoding_time_s=dt,
        n_samples=n_samples,
    )


# ==========================================================================
#  Helpers
# ==========================================================================

def _tile_batch(batch: dict[str, torch.Tensor], n_rep: int) -> dict[str, torch.Tensor]:
    """Replicate each tensor in ``batch`` ``n_rep`` times along dim 0.

    Input tensor shape (B, ...) becomes (B*n_rep, ...). The replication
    layout is ``[batch_inst_0, batch_inst_1, ..., batch_inst_0, ...]`` —
    i.e. samples are *outer*, original instances are *inner*. This matches
    the reshape ``(n_rep, B, ...)`` we do for the per-sample min.
    """
    out = {}
    for k, v in batch.items():
        # (B, ...) -> (1, B, ...) -> (n_rep, B, ...) -> (n_rep*B, ...)
        # Use -1 for unchanged dims so expand respects the original sizes.
        expand_shape = (n_rep,) + (-1,) * v.dim()
        out[k] = v.unsqueeze(0).expand(expand_shape).reshape(-1, *v.shape[1:])
    return out