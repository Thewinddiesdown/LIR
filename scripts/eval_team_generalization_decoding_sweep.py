"""
Team-composition generalization sweep x decoding-strategy sweep, combined.

Same override mechanism as eval_team_generalization.py (arbitrary problem
size, arbitrary list of team configs, any single checkpoint) but for EACH
team config, runs all 5 decoding strategies used elsewhere in this project:

    1. greedy                  - deterministic argmax decode
    2. DRL_1024                - plain sampling, n_samples=1024
    3. temperature_1.3         - sampling with temperature=1.3, n_samples=1024
    4. top_k_5                 - sampling with top_k=5, n_samples=1024
    5. temp_sweep_0.7_1.0_1.3  - sampling at tau=0.7/1.0/1.3 (1024 each),
                                  keeps the best-per-instance result

Requires the same evaluate.py-side changes as run_decoding_sweep.py:
    Policy._select_action(top_k=..., top_p=...), Policy.act(top_k=..., top_p=...),
    rollout_policy(fixed_tau=..., top_k=..., top_p=...),
    sampling_decode(temperature=..., top_k=..., top_p=...),
    Evaluator.evaluate(temperature=..., top_k=..., top_p=...)

Usage:
    python scripts/eval_team_generalization_decoding_sweep.py ^
        --checkpoint "D:\\muavugv_project\\outputs\\u4g2_hetero_industrious_et4515\\best.pt" ^
        --team-configs 4,2 5,3 6,4 ^
        --problem-uav-graph-size 75 --problem-ugv-graph-size 25 ^
        --n-instances 100 --batch-size 16 --sample-batch-size 128
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from muavugv.evaluation.evaluator import Evaluator

N_SAMPLES = 1024
TEMP_SWEEP = [0.7, 1.0, 1.3]


def parse_team_config(s: str) -> tuple[int, int]:
    """Parse 'n_uav,n_ugv' -> (n_uav, n_ugv)."""
    try:
        uav_str, ugv_str = s.split(",")
        return int(uav_str), int(ugv_str)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Team config must be 'n_uav,n_ugv' (e.g. '2,1'), got '{s}'"
        ) from e


def describe_checkpoint(evaluator: Evaluator) -> None:
    cfg = evaluator.cfg
    print("=" * 72)
    print("CHECKPOINT IDENTITY (read straight from the saved training config)")
    print("-" * 72)
    print(f"Experiment name             : {cfg.experiment.name}")
    print(f"Encoder                     : {cfg.model.encoder}")
    print(f"Decoder                     : {cfg.model.decoder}")
    print(f"Equity context enabled      : {cfg.model.equity_context}")
    print(f"Learned exploration enabled : {cfg.exploration.enabled}")
    print(f"Agent-selection scheduler   : {cfg.model.agent_selection}")
    print(f"Trained problem size        : U{cfg.problem.uav_graph_size}G{cfg.problem.ugv_graph_size}")
    print(f"Trained team composition    : {cfg.problem.num_uavs} UAV(s) - {cfg.problem.num_ugvs} UGV(s)")
    print("=" * 72)
    print()


def run_greedy(evaluator, n_instances, batch_size, seed):
    return evaluator.evaluate(
        n_instances=n_instances,
        decode_strategy="greedy",
        batch_size=batch_size,
        seed=seed,
    )


def run_sampling(evaluator, n_instances, batch_size, sample_batch_size, seed,
                  temperature=None, top_k=None, top_p=None):
    return evaluator.evaluate(
        n_instances=n_instances,
        decode_strategy="sampling",
        n_samples=N_SAMPLES,
        batch_size=batch_size,
        sample_batch_size=sample_batch_size,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )


def run_temperature_sweep(evaluator, n_instances, batch_size, sample_batch_size, seed):
    """Run each temperature in TEMP_SWEEP, keep the best per-instance cost."""
    best = None
    total_time_s = 0.0
    for t in TEMP_SWEEP:
        m = run_sampling(evaluator, n_instances, batch_size, sample_batch_size, seed,
                          temperature=t)
        total_time_s += m.decoding_time_s
        if best is None:
            best = m
        else:
            better = m.costs_s < best.costs_s
            best.costs_s = torch.where(better, m.costs_s, best.costs_s)
            best.mission_complete = torch.where(better, m.mission_complete, best.mission_complete)
    best.decoding_time_s = total_time_s
    return best


def metrics_to_row(team_str: str, config_label: str, metrics) -> dict:
    return {
        "team": team_str,
        "config": config_label,
        "n_instances": metrics.n_instances,
        "mean_cost_min": round(metrics.mean_cost_min, 3),
        "std_cost_min": round(metrics.std_cost_min, 3),
        "min_cost_min": round(metrics.min_cost_min, 3),
        "max_cost_min": round(metrics.max_cost_min, 3),
        "completion_rate_pct": round(metrics.completion_rate * 100, 2),
        "mean_decoding_time_ms": round(metrics.mean_decoding_time_s * 1000, 2),
        "total_decoding_time_s": round(metrics.decoding_time_s, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt")
    parser.add_argument(
        "--team-configs", nargs="+", type=parse_team_config,
        default=[(1, 1), (2, 1), (2, 2), (4, 2)],
        help="Team compositions to test, each as 'n_uav,n_ugv'.",
    )
    parser.add_argument("--problem-uav-graph-size", type=int, default=None,
                         help="Override # of UAV task points (default: trained size)")
    parser.add_argument("--problem-ugv-graph-size", type=int, default=None,
                         help="Override # of ground/road task points (default: trained size, "
                              "hard-capped at len(ROAD_NETWORK_POINTS_KM) = 28)")
    parser.add_argument("--n-instances", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-batch-size", type=int, default=None,
                         help="Max replicas per forward (sampling configs only). "
                              "Lower = less memory; needed for larger problem sizes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-csv", default="results/team_generalization_decoding_sweep.csv")
    args = parser.parse_args()

    evaluator = Evaluator.from_checkpoint(args.checkpoint, device=args.device)
    describe_checkpoint(evaluator)

    if args.problem_uav_graph_size is not None:
        evaluator.cfg.problem.uav_graph_size = args.problem_uav_graph_size
    if args.problem_ugv_graph_size is not None:
        evaluator.cfg.problem.ugv_graph_size = args.problem_ugv_graph_size

    print(
        f"Test problem size: U{evaluator.cfg.problem.uav_graph_size}"
        f"G{evaluator.cfg.problem.ugv_graph_size}  "
        f"(held fixed across every team config below, seed={args.seed})\n"
    )

    rows: list[dict] = []
    for n_uav, n_ugv in args.team_configs:
        evaluator.cfg.problem.num_uavs = n_uav
        evaluator.cfg.problem.num_ugvs = n_ugv
        team_str = f"{n_uav}UAV-{n_ugv}UGV"
        print(f"=== {team_str} ===")

        specs = [
            ("greedy", lambda: run_greedy(evaluator, args.n_instances, args.batch_size, args.seed)),
            ("DRL_1024", lambda: run_sampling(evaluator, args.n_instances, args.batch_size,
                                               args.sample_batch_size, args.seed)),
            ("temperature_1.3", lambda: run_sampling(evaluator, args.n_instances, args.batch_size,
                                                       args.sample_batch_size, args.seed, temperature=1.3)),
            ("top_k_5", lambda: run_sampling(evaluator, args.n_instances, args.batch_size,
                                              args.sample_batch_size, args.seed, top_k=5)),
            ("temp_sweep_0.7_1.0_1.3", lambda: run_temperature_sweep(
                evaluator, args.n_instances, args.batch_size, args.sample_batch_size, args.seed)),
        ]

        for label, fn in specs:
            metrics = fn()
            print(f"  {label:<24} mean={metrics.mean_cost_min:7.2f}min  "
                  f"complete={metrics.completion_rate * 100:5.1f}%  "
                  f"time/inst={metrics.mean_decoding_time_s * 1000:.1f}ms")
            rows.append(metrics_to_row(team_str, label, metrics))

    if not rows:
        print("No results collected.")
        return

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows -> {out_path.resolve()}")


if __name__ == "__main__":
    main()