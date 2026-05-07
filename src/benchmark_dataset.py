import argparse
import csv
import json
from pathlib import Path

import numpy as np

from active_wind.dataset import UrbanWindDataset
from active_wind.path_planning import WindEnergyGridPlanner
from config import (
    DATASET_DIR,
    DEFAULT_REQUIRE_CARDINAL,
    GRID_SIZE,
    GROUND_SPEED,
    OUTPUT_DIR,
    POWER_BASE,
    POWER_DRAG,
)
from main import build_dataset_scenario, run_episode, run_global_belief_episode


def _mean(values):
    values = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def _success_rate(rows, key):
    if not rows:
        return float("nan")
    return float(np.mean([1.0 if row[key]["reached_goal"] else 0.0 for row in rows]))


def _summarize(rows):
    active_energy = [row["active"]["energy"] for row in rows]
    greedy_energy = [row["greedy"]["energy"] for row in rows]
    global_mean_energy = [row["global_belief_mean"]["energy"] for row in rows]
    global_active_energy = [row["global_belief_active"]["energy"] for row in rows]
    oracle_energy = [row["oracle_known_wind"]["energy"] for row in rows]
    oracle_global_energy = [row["oracle_global_energy_path"]["energy"] for row in rows]
    active_minus_greedy = [a - g for a, g in zip(active_energy, greedy_energy)]
    global_active_minus_greedy = [a - g for a, g in zip(global_active_energy, greedy_energy)]
    global_active_minus_global_mean = [a - g for a, g in zip(global_active_energy, global_mean_energy)]
    active_minus_oracle = [a - o for a, o in zip(active_energy, oracle_energy)]
    greedy_minus_oracle = [g - o for g, o in zip(greedy_energy, oracle_energy)]
    active_minus_global = [a - o for a, o in zip(active_energy, oracle_global_energy)]
    greedy_minus_global = [g - o for g, o in zip(greedy_energy, oracle_global_energy)]
    global_active_minus_oracle_global = [a - o for a, o in zip(global_active_energy, oracle_global_energy)]
    return {
        "num_cases": len(rows),
        "active_success_rate": _success_rate(rows, "active"),
        "greedy_success_rate": _success_rate(rows, "greedy"),
        "global_mean_success_rate": _success_rate(rows, "global_belief_mean"),
        "global_active_success_rate": _success_rate(rows, "global_belief_active"),
        "oracle_success_rate": _success_rate(rows, "oracle_known_wind"),
        "mean_active_energy": _mean(active_energy),
        "mean_greedy_energy": _mean(greedy_energy),
        "mean_global_mean_energy": _mean(global_mean_energy),
        "mean_global_active_energy": _mean(global_active_energy),
        "mean_oracle_energy": _mean(oracle_energy),
        "mean_oracle_global_energy": _mean(oracle_global_energy),
        "mean_active_minus_greedy": _mean(active_minus_greedy),
        "mean_global_active_minus_greedy": _mean(global_active_minus_greedy),
        "mean_global_active_minus_global_mean": _mean(global_active_minus_global_mean),
        "mean_active_minus_oracle": _mean(active_minus_oracle),
        "mean_greedy_minus_oracle": _mean(greedy_minus_oracle),
        "mean_active_minus_oracle_global": _mean(active_minus_global),
        "mean_greedy_minus_oracle_global": _mean(greedy_minus_global),
        "mean_global_active_minus_oracle_global": _mean(global_active_minus_oracle_global),
        "active_better_than_greedy_cases": int(sum(1 for delta in active_minus_greedy if delta < 0.0)),
        "global_active_better_than_greedy_cases": int(sum(1 for delta in global_active_minus_greedy if delta < 0.0)),
    }


def _flatten_for_csv(row):
    flat = {
        "case_id": row["case_id"],
        "split": row["split"],
        "layout_id": row["layout_id"],
        "motif": row["motif"],
        "direction_deg": row["direction_deg"],
        "speed": row["speed"],
    }
    for method in ("greedy", "active", "global_belief_mean", "global_belief_active", "oracle_known_wind"):
        metrics = row[method]
        for key, value in metrics.items():
            flat[f"{method}_{key}"] = value
    for key, value in row["oracle_global_energy_path"].items():
        flat[f"oracle_global_energy_path_{key}"] = value
    flat["active_minus_greedy_energy"] = row["active"]["energy"] - row["greedy"]["energy"]
    flat["active_minus_oracle_energy"] = row["active"]["energy"] - row["oracle_known_wind"]["energy"]
    flat["active_minus_oracle_global_energy"] = row["active"]["energy"] - row["oracle_global_energy_path"]["energy"]
    return flat


def _oracle_global_energy_path(scenario):
    planner = WindEnergyGridPlanner(
        buildings=scenario.buildings,
        x_bounds=scenario.x_bounds,
        y_bounds=scenario.y_bounds,
        grid_size=GRID_SIZE,
        wind_field=scenario.wind_field,
        ground_speed=GROUND_SPEED,
        base_power=POWER_BASE,
        drag_coeff=POWER_DRAG,
    )
    path = planner.plan(scenario.start, scenario.goal)
    return {
        "energy": round(float(path.length), 3),
        "steps": max(len(path.points) - 1, 0),
        "reached_goal": bool(path.points and np.linalg.norm(path.points[-1] - scenario.goal) <= GRID_SIZE * 0.75),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark active wind discovery on exported OpenFOAM slices.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument("--split", default="test")
    parser.add_argument("--layout-id", default=None)
    parser.add_argument("--direction-deg", type=float, default=None)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--allow-diagonal", action="store_true")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR / "dataset_benchmark"))
    args = parser.parse_args()

    dataset = UrbanWindDataset(args.dataset_dir)
    cases = dataset.select_cases(
        split=args.split,
        layout_id=args.layout_id,
        direction_deg=args.direction_deg,
        speed=args.speed,
        require_cardinal=DEFAULT_REQUIRE_CARDINAL and not args.allow_diagonal,
        limit=args.limit,
    )
    if not cases:
        raise RuntimeError("No dataset cases matched the benchmark filters.")

    rows = []
    for index, dataset_case in enumerate(cases, start=1):
        scenario = build_dataset_scenario(args, dataset_case)
        greedy = run_episode(scenario, active_sampling=False)[2]
        active = run_episode(scenario, active_sampling=True)[2]
        global_mean = run_global_belief_episode(scenario, active_sampling=False)[2]
        global_active = run_global_belief_episode(scenario, active_sampling=True)[2]
        oracle = run_episode(scenario, active_sampling=False, oracle_wind=True)[2]
        oracle_global = _oracle_global_energy_path(scenario)
        row = {
            "case_id": dataset_case.case_id,
            "split": dataset_case.split,
            "layout_id": dataset_case.layout_id,
            "motif": dataset_case.motif,
            "direction_deg": dataset_case.direction_deg,
            "speed": dataset_case.speed,
            "greedy": greedy,
            "active": active,
            "global_belief_mean": global_mean,
            "global_belief_active": global_active,
            "oracle_known_wind": oracle,
            "oracle_global_energy_path": oracle_global,
        }
        rows.append(row)
        print(
            f"[{index:03d}/{len(cases):03d}] {dataset_case.case_id}: "
            f"greedy={greedy['energy']:.2f}, active={active['energy']:.2f}, "
            f"global_active={global_active['energy']:.2f}, "
            f"oracle_local={oracle['energy']:.2f}, oracle_global={oracle_global['energy']:.2f}",
            flush=True,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = _summarize(rows)
    payload = {"summary": summary, "cases": rows}
    with (output_dir / "summary.json").open("w") as fp:
        json.dump(payload, fp, indent=2)

    csv_rows = [_flatten_for_csv(row) for row in rows]
    with (output_dir / "per_case.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {output_dir / 'summary.json'}")
    print(f"Wrote {output_dir / 'per_case.csv'}")


if __name__ == "__main__":
    main()
