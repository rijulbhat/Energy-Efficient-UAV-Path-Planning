import heapq

import numpy as np

from active_wind.energy import energy_sensitivity, propulsion_power
from active_wind.path_planning import PlannedPath


class BeliefEnergyGridPlanner:
    """Grid planner whose edge costs come from the current wind belief."""

    def __init__(
        self,
        buildings,
        x_bounds,
        y_bounds,
        grid_size,
        belief,
        ground_speed,
        base_power,
        drag_coeff,
        exploration_weight=0.0,
        risk_weight=0.0,
        heuristic_weight=0.05,
    ):
        self.buildings = list(buildings)
        self.x_bounds = tuple(float(v) for v in x_bounds)
        self.y_bounds = tuple(float(v) for v in y_bounds)
        self.grid_size = float(grid_size)
        self.belief = belief
        self.ground_speed = float(ground_speed)
        self.base_power = float(base_power)
        self.drag_coeff = float(drag_coeff)
        self.exploration_weight = float(exploration_weight)
        self.risk_weight = float(risk_weight)
        self.heuristic_weight = float(heuristic_weight)
        self.x_values = np.arange(self.x_bounds[0], self.x_bounds[1] + 0.5 * self.grid_size, self.grid_size)
        self.y_values = np.arange(self.y_bounds[0], self.y_bounds[1] + 0.5 * self.grid_size, self.grid_size)
        self.neighbor_offsets = (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        )
        self._edge_cost_cache = {}

    def plan(self, start_pos, goal_pos):
        start_idx = self._nearest_free_index(start_pos)
        goal_idx = self._nearest_free_index(goal_pos)
        if start_idx is None or goal_idx is None:
            return PlannedPath(points=[], length=float("inf"))

        frontier = [(self._heuristic(start_idx, goal_idx), 0.0, start_idx)]
        came_from = {start_idx: None}
        cost_so_far = {start_idx: 0.0}

        while frontier:
            _, current_cost, current = heapq.heappop(frontier)
            if current == goal_idx:
                break
            if current_cost > cost_so_far[current] + 1e-9:
                continue

            for nxt in self._neighbors(current):
                edge_cost = self._belief_edge_cost(current, nxt)
                new_cost = current_cost + edge_cost
                if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                    cost_so_far[nxt] = new_cost
                    priority = new_cost + self.heuristic_weight * self._heuristic(nxt, goal_idx)
                    heapq.heappush(frontier, (priority, new_cost, nxt))
                    came_from[nxt] = current

        if goal_idx not in came_from:
            return PlannedPath(points=[], length=float("inf"))

        indices = []
        current = goal_idx
        while current is not None:
            indices.append(current)
            current = came_from[current]
        indices.reverse()
        points = [self._idx_to_pos(idx) for idx in indices]
        return PlannedPath(points=points, length=float(cost_so_far[goal_idx]))

    def first_direction(self, start_pos, goal_pos):
        path = self.plan(start_pos, goal_pos)
        if len(path.points) < 2:
            to_goal = np.asarray(goal_pos, dtype=float) - np.asarray(start_pos, dtype=float)
            norm = max(float(np.linalg.norm(to_goal)), 1e-8)
            return to_goal / norm, path
        direction = path.points[1] - path.points[0]
        norm = max(float(np.linalg.norm(direction)), 1e-8)
        return direction / norm, path

    def _belief_edge_cost(self, current_idx, next_idx):
        version = int(getattr(self.belief, "version", 0))
        cache_key = (version, current_idx, next_idx)
        cached = self._edge_cost_cache.get(cache_key)
        if cached is not None:
            return cached

        current = self._idx_to_pos(current_idx)
        nxt = self._idx_to_pos(next_idx)
        delta = nxt - current
        step_length = max(float(np.linalg.norm(delta)), 1e-8)
        direction = delta / step_length
        midpoint = 0.5 * (current + nxt)
        mean, var = self.belief.predict(midpoint.reshape(1, 2))
        ground_velocity = self.ground_speed * direction
        power = propulsion_power(ground_velocity, mean[0], self.base_power, self.drag_coeff)
        step_time = step_length / self.ground_speed
        expected_energy = power * step_time

        sigma = float(np.sqrt(np.sum(var[0])))
        sensitivity = energy_sensitivity(ground_velocity, mean[0])
        uncertainty_value = sensitivity * sigma * step_time
        cost = expected_energy + self.risk_weight * uncertainty_value - self.exploration_weight * uncertainty_value
        cost = max(float(cost), 1e-6)
        self._edge_cost_cache[cache_key] = cost
        if len(self._edge_cost_cache) > 20000:
            self._prune_edge_cache(version)
        return cost

    def _prune_edge_cache(self, current_version):
        self._edge_cost_cache = {
            key: value
            for key, value in self._edge_cost_cache.items()
            if key[0] >= current_version - 1
        }

    def _neighbors(self, idx):
        ix, iy = idx
        for dx, dy in self.neighbor_offsets:
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < len(self.x_values) and 0 <= ny < len(self.y_values) and self._is_free(nx, ny):
                yield nx, ny

    def _nearest_free_index(self, pos):
        pos = np.asarray(pos, dtype=float)
        base_ix = int(np.argmin(np.abs(self.x_values - pos[0])))
        base_iy = int(np.argmin(np.abs(self.y_values - pos[1])))
        max_radius = max(len(self.x_values), len(self.y_values))

        for radius in range(max_radius):
            for ix in range(max(0, base_ix - radius), min(len(self.x_values), base_ix + radius + 1)):
                for iy in range(max(0, base_iy - radius), min(len(self.y_values), base_iy + radius + 1)):
                    if max(abs(ix - base_ix), abs(iy - base_iy)) != radius:
                        continue
                    if self._is_free(ix, iy):
                        return ix, iy
        return None

    def _is_free(self, ix, iy):
        return not self._inside_building(self.x_values[ix], self.y_values[iy])

    def _inside_building(self, x, y):
        for xmin, ymin, xmax, ymax in self.buildings:
            if xmin <= x <= xmax and ymin <= y <= ymax:
                return True
        return False

    def _idx_to_pos(self, idx):
        return np.array([self.x_values[idx[0]], self.y_values[idx[1]]], dtype=float)

    def _heuristic(self, a_idx, b_idx):
        a = self._idx_to_pos(a_idx)
        b = self._idx_to_pos(b_idx)
        return float(np.linalg.norm(a - b))
