"""CLI for evaluating a trained UAV-UGV cooperative routing policy.

Examples
--------
Greedy decode on 100 instances:
    python scripts/evaluate.py \
        --checkpoint outputs/u1g1/epoch-99.pt \
        --n-instances 100 \
        --strategy greedy \
        --output results/u1g1_greedy.csv

Sampling decode with 1024 samples/instance:
    python scripts/evaluate.py \
        --checkpoint outputs/u1g1/epoch-99.pt \
        --n-instances 100 \
        --strategy sampling \
        --n-samples 1024 \
        --sample-batch-size 256 \
        --output results/u1g1_sampling1024.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from muavugv.evaluation.evaluator import Evaluator
from muavugv.utils.logging import setup_logger

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Path to a .pt checkpoint")
    p.add_argument("--n-instances", type=int, default=100,
                   help="Number of test instances to evaluate")
    p.add_argument("--strategy", choices=["greedy", "sampling"], default="greedy")
    p.add_argument("--n-samples", type=int, default=1,
                   help="Samples per instance (sampling only). Use 1024 or 10240.")
    p.add_argument("--batch-size", type=int, default=256,
                   help="Instances per forward pass")
    p.add_argument("--sample-batch-size", type=int, default=None,
                   help="Max replicas per forward (sampling). Lower = less memory.")
    p.add_argument("--temperature", type=float, default=None,
                   help="Sampling temperature (sampling only). >1 = more exploration, "
                        "<1 = sharper/greedier. Default: no tempering.")
    p.add_argument("--top-k", type=int, default=None,
                   help="Keep only the top-k highest-probability actions before "
                        "sampling (sampling only).")
    p.add_argument("--top-p", type=float, default=None,
                   help="Nucleus sampling: keep the smallest set of top actions "
                        "whose cumulative probability exceeds p, in (0, 1] "
                        "(sampling only).")
    p.add_argument("--temperature-sweep", type=str, default=None,
                   help="Comma-separated temperatures to sweep, e.g. '0.7,1.0,1.3'. "
                        "Runs the full --n-samples decode at each temperature and "
                        "keeps the best per-instance result across all runs. "
                        "Overrides --temperature.")
    p.add_argument("--seed", type=int, default=42,
                   help="Seed for the test set (use different from training)")
    p.add_argument("--device", type=str, default=None,
                   help="Override device, e.g. 'cuda:0' or 'cpu'")
    p.add_argument("--output", type=Path, default=None,
                   help="Where to write per-instance CSV. Also writes a "
                        "matching '_summary.csv' next to it.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logger("muavugv.evaluate")

    evaluator = Evaluator.from_checkpoint(args.checkpoint, device=args.device)
    log.info("Loaded checkpoint from %s", args.checkpoint)

    if args.temperature_sweep is not None:
        temps = [float(t) for t in args.temperature_sweep.split(",")]
        metrics = None
        for t in temps:
            log.info("Sweep: temperature=%.3f", t)
            m = evaluator.evaluate(
                n_instances=args.n_instances,
                decode_strategy=args.strategy,
                n_samples=args.n_samples,
                batch_size=args.batch_size,
                sample_batch_size=args.sample_batch_size,
                seed=args.seed,
                temperature=t,
                top_k=args.top_k,
                top_p=args.top_p,
            )
            if metrics is None:
                metrics = m
            else:
                # Same seed -> same instance order each run, so per-index
                # comparison is valid. Keep whichever run did better per instance.
                better = m.costs_s < metrics.costs_s
                metrics.costs_s = torch.where(better, m.costs_s, metrics.costs_s)
                metrics.mission_complete = torch.where(
                    better, m.mission_complete, metrics.mission_complete
                )
        metrics.extra["temperature_sweep"] = args.temperature_sweep
    else:
        metrics = evaluator.evaluate(
            n_instances=args.n_instances,
            decode_strategy=args.strategy,
            n_samples=args.n_samples,
            batch_size=args.batch_size,
            sample_batch_size=args.sample_batch_size,
            seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    log.info("Done: %s", metrics.summary())

    if args.output is not None:
        evaluator.save_per_instance_csv(metrics, args.output)
        summary_path = args.output.with_name(args.output.stem + "_summary.csv")
        evaluator.save_summary_csv(metrics, summary_path)


if __name__ == "__main__":
    main()