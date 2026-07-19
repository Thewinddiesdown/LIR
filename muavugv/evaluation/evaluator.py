"""High-level evaluation orchestrator.

Loads a trained policy from a checkpoint and runs it on a (possibly large)
test dataset, batching as needed, and aggregates the results into an
:class:`EvalMetrics` summary. Optionally writes per-instance results to CSV.

Usage:
    evaluator = Evaluator.from_checkpoint("outputs/u1g1/epoch-99.pt")
    metrics = evaluator.evaluate(
        n_instances=100,
        decode_strategy="sampling",
        n_samples=1024,
    )
    print(metrics.summary())
    evaluator.save_per_instance_csv(metrics, "results/u1g1_sampling1024.csv")
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import torch
from torch.utils.data import DataLoader

from muavugv.data.dataset import UAVUGVDataset
from muavugv.env.scenario import RoadNetwork
from muavugv.evaluation.decoder import (
    DecodeResult,
    greedy_decode,
    sampling_decode,
)
from muavugv.evaluation.metrics import EvalMetrics
from muavugv.models.policy import Policy
from muavugv.training.config import TrainConfig
from muavugv.utils.logging import setup_logger


DecodeStrategy = Literal["greedy", "sampling"]


def _collate(items: list[dict]) -> dict[str, torch.Tensor]:
    """Stack tensors along dim 0 per key (no baseline-wrapping support needed)."""
    if not items:
        return {}
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


# ==========================================================================
#  Evaluator
# ==========================================================================

class Evaluator:
    """Runs a trained policy on test instances and aggregates metrics.

    Parameters
    ----------
    policy : Policy
        Trained policy, already on the target device.
    cfg : TrainConfig
        Config used to construct the policy (we need n_uav/n_ugv/scheduler/
        max_steps for env setup).
    road_network : RoadNetwork, optional
        Shared road network. Built fresh if not provided.
    device : torch.device | str
    """

    def __init__(
        self,
        policy: Policy,
        cfg: TrainConfig,
        road_network: Optional[RoadNetwork] = None,
        device: Optional[str | torch.device] = None,
    ):
        self.cfg = cfg
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.policy = policy.to(self.device)
        self.policy.eval()
        self.road_network = road_network if road_network is not None else RoadNetwork.build_default()
        self.log = setup_logger("muavugv.eval")

    # ------------------------------------------------------------------ #
    # Construction                                                       #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: Optional[str | torch.device] = None,
        road_network: Optional[RoadNetwork] = None,
    ) -> "Evaluator":
        """Load a checkpoint produced by :class:`muavugv.training.Trainer`."""
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        cfg = TrainConfig.from_dict(ckpt["config"])

        # Build policy with the same hyperparameters. The exploration block is
        # forwarded so checkpoints trained with the learned-industriousness
        # controller rebuild the matching ``effort_controller`` submodule and
        # load strictly. (The controller is inert at evaluation time — the
        # greedy/sampling decoders never invoke it — but the module must exist
        # for the state_dict keys to line up.) For checkpoints trained without
        # it, ``exploration.enabled`` defaults to False and nothing is added.
        m = cfg.model
        e = cfg.exploration
        policy = Policy(
            embed_dim=m.embedding_dim,
            n_heads=m.n_heads,
            n_encode_layers=m.n_encode_layers,
            feed_forward_hidden=m.feed_forward_hidden,
            normalization=m.normalization,
            tanh_clipping=m.tanh_clipping,
            encoder=m.encoder,
            num_dist_buckets=m.num_dist_buckets,
            equity_context=m.equity_context,
            # Rebuild the DRL-VRPD submodules (recurrent decoder / critic) so the
            # state_dict keys line up for checkpoints trained with that arm. Both
            # are inert at eval time (greedy/sampling never call the critic) but
            # must exist for a strict load. Defaults leave every other arm as-is.
            decoder=m.decoder,
            critic_baseline=(cfg.training.baseline.type == "critic"),
            exploration_enabled=e.enabled,
            expl_tau_max=e.tau_max,
            expl_beta_max=e.beta_max,
            expl_sigma=e.sigma,
            expl_hidden=e.hidden,
            expl_init_effort=e.init_effort,
            parco_comm_layers=m.parco_comm_layers,
        )
        policy.load_state_dict(ckpt["policy"])

        return cls(policy=policy, cfg=cfg, road_network=road_network, device=device)

    # ------------------------------------------------------------------ #
    # Main evaluation entry point                                        #
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        n_instances: int,
        *,
        decode_strategy: DecodeStrategy = "greedy",
        n_samples: int = 1,
        batch_size: int = 256,
        seed: int = 42,
        sample_batch_size: Optional[int] = None,
        dataset: Optional[UAVUGVDataset] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> EvalMetrics:
        """Run the policy on ``n_instances`` test instances and return metrics.

        Parameters
        ----------
        n_instances : int
            How many test instances to evaluate.
        decode_strategy : {'greedy', 'sampling'}
        n_samples : int
            Only used when decode_strategy == 'sampling'. Number of stochastic
            rollouts per instance. Typically 1024 or 10240 in the paper.
        batch_size : int
            Forward-pass batch size (in *instances*, before sample replication).
            For sampling decode, effective in-flight batch size is
            ``batch_size * min(n_samples, sample_batch_size)``.
        seed : int
            Seed for deterministic test set generation. Set to a different
            value from training to avoid evaluating on training instances.
        sample_batch_size : int, optional
            For sampling decode only. Max replicas per forward; chunks larger
            ``n_samples`` to fit in memory.
        dataset : UAVUGVDataset, optional
            Pre-built dataset. If None, one is generated with the seed above.

        Returns
        -------
        EvalMetrics
        """
        if decode_strategy not in ("greedy", "sampling"):
            raise ValueError(f"Unknown decode_strategy '{decode_strategy}'")

        if dataset is None:
            dataset = UAVUGVDataset(
                n_samples=n_instances,
                n_uav=self.cfg.problem.uav_graph_size,
                n_ugv=self.cfg.problem.ugv_graph_size,
                seed=seed,
            )
        else:
            if len(dataset) < n_instances:
                raise ValueError(
                    f"Provided dataset has only {len(dataset)} instances, "
                    f"need {n_instances}"
                )

        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate,
        )

        all_costs: list[torch.Tensor] = []
        all_complete: list[torch.Tensor] = []
        total_time = 0.0
        total_done = 0

        self.log.info(
            "Evaluating: n=%d strategy=%s n_samples=%d batch_size=%d scheduler=%s",
            n_instances, decode_strategy, n_samples, batch_size,
            self.cfg.model.agent_selection,
        )

        for batch in loader:
            if total_done >= n_instances:
                break

            # Trim final batch if it would exceed n_instances
            this_batch_size = next(iter(batch.values())).shape[0]
            if total_done + this_batch_size > n_instances:
                cut = n_instances - total_done
                batch = {k: v[:cut] for k, v in batch.items()}
                this_batch_size = cut

            batch = {k: v.to(self.device) for k, v in batch.items()}

            if decode_strategy == "greedy":
                res = greedy_decode(
                    self.policy, batch,
                    n_uav=self.cfg.problem.num_uavs,
                    n_ugv=self.cfg.problem.num_ugvs,
                    scheduler=self.cfg.model.agent_selection,
                    road_network=self.road_network,
                    max_steps=self.cfg.problem.max_steps,
                    device=self.device,
                )
            else:  # sampling
                res = sampling_decode(
                    self.policy, batch,
                    n_samples=n_samples,
                    n_uav=self.cfg.problem.num_uavs,
                    n_ugv=self.cfg.problem.num_ugvs,
                    scheduler=self.cfg.model.agent_selection,
                    road_network=self.road_network,
                    max_steps=self.cfg.problem.max_steps,
                    device=self.device,
                    sample_batch_size=sample_batch_size,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

            all_costs.append(res.cost)
            all_complete.append(res.mission_complete)
            total_time += res.decoding_time_s
            total_done += this_batch_size

            self.log.info(
                "  batch done: %d/%d  mean=%.2f min  complete=%.1f%%",
                total_done, n_instances,
                res.cost.mean().item() / 60.0,
                res.mission_complete.float().mean().item() * 100.0,
            )

        costs = torch.cat(all_costs, dim=0)
        complete = torch.cat(all_complete, dim=0)

        metrics = EvalMetrics.from_results(
            costs_s=costs,
            mission_complete=complete,
            decoding_time_s=total_time,
            extra={
                "decode_strategy": decode_strategy,
                "n_samples":       n_samples,
                "scheduler":       self.cfg.model.agent_selection,
                "n_uav":           self.cfg.problem.num_uavs,
                "n_ugv":           self.cfg.problem.num_ugvs,
                "problem":         f"U{self.cfg.problem.uav_graph_size}G{self.cfg.problem.ugv_graph_size}",
                "temperature":     temperature,
                "top_k":           top_k,
                "top_p":           top_p,
            },
        )
        self.log.info("Result: %s", metrics.summary())
        return metrics

    # ------------------------------------------------------------------ #
    # Export                                                             #
    # ------------------------------------------------------------------ #

    def save_per_instance_csv(self, metrics: EvalMetrics, path: str | Path) -> None:
        """Write per-instance cost / completion / metadata to a CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["instance_id", "cost_s", "cost_min", "mission_complete"])
            for i in range(metrics.n_instances):
                cost_s = float(metrics.costs_s[i].item())
                w.writerow([i, cost_s, cost_s / 60.0,
                            bool(metrics.mission_complete[i].item())])
        self.log.info("Saved per-instance results -> %s", path)

    def save_summary_csv(self, metrics: EvalMetrics, path: str | Path) -> None:
        """Write the aggregate summary (one row) to a CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        d = metrics.as_dict()
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(d.keys())
            w.writerow(d.values())
        self.log.info("Saved summary -> %s", path)