import argparse
import json
from dataclasses import dataclass

import numpy as np

from active_wind.cfd_like_field import WindField2D
from active_wind.dataset import UrbanWindDataset
from active_wind.belief_path_planning import BeliefEnergyGridPlanner
from active_wind.gp_belief import KnownWindBelief, WindGPBelief
from active_wind.grid_env import GridSliceEnv
from active_wind.path_planning import OccupancyGridPlanner, WindEnergyGridPlanner
from active_wind.planner import BeliefAwarePlanner
from active_wind.visualization import plot_comparison, plot_run
from config import (
    BOUNDARY_PENALTY,
    BUILDINGS,
    DATASET_DIR,
    DEFAULT_CASE_ID,
    DEFAULT_REQUIRE_CARDINAL,
    DEFAULT_SPLIT,
    DOMAIN_X,
    DOMAIN_Y,
    DT,
    ENERGY_WEIGHT,
    GOAL,
    GOAL_WEIGHT,
    GP_LENGTH_SCALE,
    GP_MAX_OBSERVATIONS,
    GP_NOISE_STD,
    GP_REFIT_INTERVAL,
    GLOBAL_ACTIVE_EXPLORATION_WEIGHT,
    GLOBAL_ACTIVE_GATE_MARGIN,
    GLOBAL_BELIEF_EXPLORATION_WEIGHT,
    GLOBAL_BELIEF_HEURISTIC_WEIGHT,
    GLOBAL_BELIEF_RISK_WEIGHT,
    GP_SIGNAL_STD,
    GRID_SIZE,
    GROUND_SPEED,
    INFO_DISCOUNT,
    INFO_BASE_MARGIN,
    INFO_WEIGHT,
    MAX_STEPS,
    MEASUREMENT_NOISE,
    OBSTACLE_PENALTY,
    OUTPUT_DIR,
    PLANNER_HORIZON,
    POWER_BASE,
    POWER_DRAG,
    PROGRESS_WEIGHT,
    PRIOR_MEAN,
    PRIOR_WIND_SCALE,
    RANDOM_SEED,
    START,
    STEP_DIRECTIONS,
)


@dataclass
class Scenario:
    name: str
    title: str
    wind_field: object
    buildings: list[tuple[float, float, float, float]]
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    start: np.ndarray
    goal: np.ndarray
    prior_mean: np.ndarray
    metadata: dict


def build_synthetic_scenario():
    wind_field = WindField2D(BUILDINGS, mean=PRIOR_MEAN, seed=RANDOM_SEED)
    return Scenario(
        name="synthetic_debug",
        title="Synthetic debug field",
        wind_field=wind_field,
        buildings=list(BUILDINGS),
        x_bounds=DOMAIN_X,
        y_bounds=DOMAIN_Y,
        start=START.copy(),
        goal=GOAL.copy(),
        prior_mean=np.array(PRIOR_MEAN, dtype=float),
        metadata={"mode": "synthetic"},
    )


def build_dataset_scenario(args, dataset_case):
    loaded = UrbanWindDataset(args.dataset_dir).load_case(dataset_case)
    route_planner = OccupancyGridPlanner(
        buildings=loaded.buildings,
        x_bounds=loaded.x_bounds,
        y_bounds=loaded.y_bounds,
        grid_size=GRID_SIZE,
    )
    start, goal = route_planner.choose_terminals()
    prior_mean = PRIOR_WIND_SCALE * loaded.prior_mean
    title = (
        f"{loaded.case_id} | split={loaded.split} | motif={loaded.motif} | "
        f"wind={loaded.speed:.1f} m/s @ {loaded.direction_deg:.0f} deg"
    )
    return Scenario(
        name=loaded.case_id,
        title=title,
        wind_field=loaded.wind_field,
        buildings=loaded.buildings,
        x_bounds=loaded.x_bounds,
        y_bounds=loaded.y_bounds,
        start=np.asarray(start, dtype=float),
        goal=np.asarray(goal, dtype=float),
        prior_mean=np.asarray(prior_mean, dtype=float),
        metadata=loaded.metadata,
    )


def _make_gp_belief(scenario):
    return WindGPBelief(
        length_scale=GP_LENGTH_SCALE,
        signal_std=GP_SIGNAL_STD,
        noise_std=GP_NOISE_STD,
        prior_mean=scenario.prior_mean,
        max_observations=GP_MAX_OBSERVATIONS,
        refit_interval=GP_REFIT_INTERVAL,
    )


def run_episode(scenario, active_sampling=False, oracle_wind=False):
    route_planner = OccupancyGridPlanner(
        buildings=scenario.buildings,
        x_bounds=scenario.x_bounds,
        y_bounds=scenario.y_bounds,
        grid_size=GRID_SIZE,
    )
    env = GridSliceEnv(
        wind_field=scenario.wind_field,
        buildings=scenario.buildings,
        start=scenario.start,
        goal=scenario.goal,
        x_bounds=scenario.x_bounds,
        y_bounds=scenario.y_bounds,
        grid_size=GRID_SIZE,
        ground_speed=GROUND_SPEED,
        dt=DT,
        base_power=POWER_BASE,
        drag_coeff=POWER_DRAG,
        max_steps=MAX_STEPS,
        measurement_noise=MEASUREMENT_NOISE,
        seed=RANDOM_SEED,
    )
    if oracle_wind:
        belief = KnownWindBelief(scenario.wind_field)
    else:
        belief = _make_gp_belief(scenario)
    planner = BeliefAwarePlanner(
        belief=belief,
        goal=scenario.goal,
        buildings=scenario.buildings,
        x_bounds=scenario.x_bounds,
        y_bounds=scenario.y_bounds,
        grid_size=GRID_SIZE,
        ground_speed=GROUND_SPEED,
        dt=DT,
        base_power=POWER_BASE,
        drag_coeff=POWER_DRAG,
        step_directions=STEP_DIRECTIONS,
        horizon=PLANNER_HORIZON,
        info_discount=INFO_DISCOUNT,
        goal_weight=GOAL_WEIGHT,
        progress_weight=PROGRESS_WEIGHT,
        energy_weight=ENERGY_WEIGHT,
        info_weight=INFO_WEIGHT if active_sampling else 0.0,
        obstacle_penalty=OBSTACLE_PENALTY,
        boundary_penalty=BOUNDARY_PENALTY,
        info_base_margin=INFO_BASE_MARGIN,
        route_planner=route_planner,
    )

    position = env.reset()
    initial_wind = scenario.wind_field.velocity_at(position[0], position[1])
    belief.update(position, initial_wind)

    trajectory = [position.copy()]
    observations = [] if oracle_wind else [position.copy()]
    done = False
    collision = False
    out_of_bounds = False

    for _ in range(MAX_STEPS):
        direction, _ = planner.choose_action(position)
        result = env.step(direction)
        position = result.position
        if not oracle_wind and not result.collision and not result.out_of_bounds:
            belief.update(position, result.measured_wind)
            observations.append(position.copy())
        trajectory.append(position.copy())
        done = result.done
        collision = result.collision
        out_of_bounds = result.out_of_bounds
        if done:
            break

    metrics = {
        "energy": round(env.cumulative_energy, 3),
        "steps": env.step_count,
        "samples": len(observations),
        "goal_distance": round(float(np.linalg.norm(scenario.goal - position)), 3),
        "reached_goal": bool(np.linalg.norm(scenario.goal - position) <= GRID_SIZE * 0.6),
        "collision": bool(collision),
        "out_of_bounds": bool(out_of_bounds),
    }
    return trajectory, observations, metrics


def run_global_belief_episode(scenario, active_sampling=False, oracle_wind=False):
    env = GridSliceEnv(
        wind_field=scenario.wind_field,
        buildings=scenario.buildings,
        start=scenario.start,
        goal=scenario.goal,
        x_bounds=scenario.x_bounds,
        y_bounds=scenario.y_bounds,
        grid_size=GRID_SIZE,
        ground_speed=GROUND_SPEED,
        dt=DT,
        base_power=POWER_BASE,
        drag_coeff=POWER_DRAG,
        max_steps=MAX_STEPS,
        measurement_noise=MEASUREMENT_NOISE,
        seed=RANDOM_SEED,
    )
    if oracle_wind:
        belief = KnownWindBelief(scenario.wind_field)
    else:
        belief = _make_gp_belief(scenario)

    mean_planner = BeliefEnergyGridPlanner(
        buildings=scenario.buildings,
        x_bounds=scenario.x_bounds,
        y_bounds=scenario.y_bounds,
        grid_size=GRID_SIZE,
        belief=belief,
        ground_speed=GROUND_SPEED,
        base_power=POWER_BASE,
        drag_coeff=POWER_DRAG,
        exploration_weight=GLOBAL_BELIEF_EXPLORATION_WEIGHT,
        risk_weight=GLOBAL_BELIEF_RISK_WEIGHT,
        heuristic_weight=GLOBAL_BELIEF_HEURISTIC_WEIGHT,
    )
    active_planner = BeliefEnergyGridPlanner(
        buildings=scenario.buildings,
        x_bounds=scenario.x_bounds,
        y_bounds=scenario.y_bounds,
        grid_size=GRID_SIZE,
        belief=belief,
        ground_speed=GROUND_SPEED,
        base_power=POWER_BASE,
        drag_coeff=POWER_DRAG,
        exploration_weight=GLOBAL_ACTIVE_EXPLORATION_WEIGHT if active_sampling else GLOBAL_BELIEF_EXPLORATION_WEIGHT,
        risk_weight=GLOBAL_BELIEF_RISK_WEIGHT,
        heuristic_weight=GLOBAL_BELIEF_HEURISTIC_WEIGHT,
    )

    position = env.reset()
    initial_goal_distance = max(float(np.linalg.norm(scenario.goal - position)), 1e-8)
    initial_wind = scenario.wind_field.velocity_at(position[0], position[1])
    belief.update(position, initial_wind)
    trajectory = [position.copy()]
    observations = [] if oracle_wind else [position.copy()]
    collision = False
    out_of_bounds = False

    for _ in range(MAX_STEPS):
        remaining_fraction = float(np.linalg.norm(scenario.goal - position)) / initial_goal_distance
        active_planner.exploration_weight = GLOBAL_ACTIVE_EXPLORATION_WEIGHT * max(min(remaining_fraction, 1.0), 0.0)
        mean_direction, mean_path = mean_planner.first_direction(position, scenario.goal)
        if active_sampling:
            active_direction, active_path = active_planner.first_direction(position, scenario.goal)
            if active_path.length <= mean_path.length + GLOBAL_ACTIVE_GATE_MARGIN:
                direction = active_direction
            else:
                direction = mean_direction
        else:
            direction = mean_direction
        result = env.step(direction)
        position = result.position
        if not oracle_wind and not result.collision and not result.out_of_bounds:
            belief.update(position, result.measured_wind)
            observations.append(position.copy())
        trajectory.append(position.copy())
        collision = result.collision
        out_of_bounds = result.out_of_bounds
        if result.done:
            break

    metrics = {
        "energy": round(env.cumulative_energy, 3),
        "steps": env.step_count,
        "samples": len(observations),
        "goal_distance": round(float(np.linalg.norm(scenario.goal - position)), 3),
        "reached_goal": bool(np.linalg.norm(scenario.goal - position) <= GRID_SIZE * 0.6),
        "collision": bool(collision),
        "out_of_bounds": bool(out_of_bounds),
    }
    return trajectory, observations, metrics


def _plot_scenario_runs(scenario, active_run, greedy_run):
    active_metrics = active_run[2]
    greedy_metrics = greedy_run[2]
    safe_name = scenario.name.replace("/", "_")

    plot_run(
        OUTPUT_DIR / f"{safe_name}_active.png",
        scenario.x_bounds,
        scenario.y_bounds,
        scenario.buildings,
        scenario.wind_field,
        active_run[0],
        active_run[1],
        scenario.goal,
        f"{scenario.title} | active",
        (
            f"Reached goal: {active_metrics['reached_goal']}\n"
            f"Energy: {active_metrics['energy']:.2f}\n"
            f"Steps: {active_metrics['steps']}\n"
            f"Samples: {active_metrics['samples']}\n"
            f"Goal dist: {active_metrics['goal_distance']:.3f}"
        ),
    )
    plot_run(
        OUTPUT_DIR / f"{safe_name}_greedy.png",
        scenario.x_bounds,
        scenario.y_bounds,
        scenario.buildings,
        scenario.wind_field,
        greedy_run[0],
        greedy_run[1],
        scenario.goal,
        f"{scenario.title} | greedy",
        (
            f"Reached goal: {greedy_metrics['reached_goal']}\n"
            f"Energy: {greedy_metrics['energy']:.2f}\n"
            f"Steps: {greedy_metrics['steps']}\n"
            f"Samples: {greedy_metrics['samples']}\n"
            f"Goal dist: {greedy_metrics['goal_distance']:.3f}"
        ),
    )
    plot_comparison(OUTPUT_DIR / f"{safe_name}_comparison.png", active_metrics, greedy_metrics)


def evaluate_scenario(scenario, do_plot=False):
    active_run = run_episode(scenario, active_sampling=True)
    greedy_run = run_episode(scenario, active_sampling=False)
    global_mean_run = run_global_belief_episode(scenario, active_sampling=False)
    global_active_run = run_global_belief_episode(scenario, active_sampling=True)
    oracle_run = run_episode(scenario, active_sampling=False, oracle_wind=True)
    oracle_global = _oracle_global_energy_path(scenario)
    if do_plot:
        _plot_scenario_runs(scenario, active_run, greedy_run)
    return {
        "scenario": scenario.name,
        "title": scenario.title,
        "active": active_run[2],
        "greedy": greedy_run[2],
        "global_belief_mean": global_mean_run[2],
        "global_belief_active": global_active_run[2],
        "oracle_known_wind": oracle_run[2],
        "oracle_global_energy_path": oracle_global,
    }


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


def resolve_dataset_cases(args):
    dataset = UrbanWindDataset(args.dataset_dir)
    split = None if args.case_id else args.split
    selected = dataset.select_cases(
        split=split,
        layout_id=args.layout_id,
        direction_deg=args.direction_deg,
        speed=args.speed,
        case_id=args.case_id,
        require_cardinal=args.require_cardinal,
        limit=args.benchmark if args.benchmark else 1,
    )
    if not selected:
        raise RuntimeError("No dataset cases matched the requested filters.")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Active wind-field discovery prototype on CFD slices.")
    parser.add_argument("--plot", action="store_true", help="Save plots for the evaluated scenarios.")
    parser.add_argument("--synthetic", action="store_true", help="Run the legacy synthetic debug field.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Directory containing exported CFD slices.")
    parser.add_argument("--case-id", default=DEFAULT_CASE_ID, help="Exact case id to load from the dataset.")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="Dataset split to use when case-id is not provided.")
    parser.add_argument("--layout-id", default=None, help="Optional layout id filter.")
    parser.add_argument("--direction-deg", type=float, default=None, help="Optional direction filter.")
    parser.add_argument("--speed", type=float, default=None, help="Optional wind-speed filter.")
    parser.add_argument("--benchmark", type=int, default=0, help="Evaluate the first N matching dataset cases.")
    parser.add_argument(
        "--allow-diagonal",
        action="store_true",
        help="Include diagonal-wind cases. By default only cardinal cases are used.",
    )
    args = parser.parse_args()

    args.require_cardinal = DEFAULT_REQUIRE_CARDINAL and not args.allow_diagonal
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        scenario = build_synthetic_scenario()
        result = evaluate_scenario(scenario, do_plot=args.plot)
        print(json.dumps(result, indent=2))
        return

    dataset_cases = resolve_dataset_cases(args)
    results = []
    for index, dataset_case in enumerate(dataset_cases):
        scenario = build_dataset_scenario(args, dataset_case)
        do_plot = args.plot and (args.benchmark == 0 or index < 3)
        results.append(evaluate_scenario(scenario, do_plot=do_plot))

    payload = results[0] if len(results) == 1 else {"results": results}
    with (OUTPUT_DIR / "latest_results.json").open("w") as fp:
        json.dump(payload, fp, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
