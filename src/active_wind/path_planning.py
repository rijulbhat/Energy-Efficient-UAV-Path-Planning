import heapq
from dataclasses import dataclass

import numpy as np

from active_wind.energy import propulsion_power


@dataclass
class PlannedPath:
    points: list[np.ndarray]
    length: float


class OccupancyGridPlanner:
    """Geometry-only A* planner used to provide obstacle-topology guidance."""

    def __init__(self, buildings, x_bounds, y_bounds, grid_size):
        self.buildings = list(buildings)
        self.x_bounds = tuple(float(v) for v in x_bounds)
        self.y_bounds = tuple(float(v) for v in y_bounds)
        self.grid_size = float(grid_size)
        self.x_values = np.arange(self.x_bounds[0], self.x_bounds[1] + 0.5 * self.grid_size, self.grid_size)
        self.y_values = np.arange(self.y_bounds[0], self.y_bounds[1] + 0.5 * self.grid_size, self.grid_size)
        self.neighbor_offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))
        self._distance_cache = {}

    def plan(self, start_pos, goal_pos):
        start_idx = self._nearest_free_index(start_pos)
        goal_idx = self._nearest_free_index(goal_pos)
        if start_idx is None or goal_idx is None:
            return PlannedPath(points=[], length=float("inf"))

        distances = self._distance_to_goal_map(goal_idx)
        if not np.isfinite(distances[start_idx]):
            return PlannedPath(points=[], length=float("inf"))

        indices = [start_idx]
        current = start_idx
        max_steps = len(self.x_values) * len(self.y_values)
        for _ in range(max_steps):
            if current == goal_idx:
                break
            next_idx = self._best_descent_neighbor(current, distances)
            if next_idx is None or next_idx == current:
                return PlannedPath(points=[], length=float("inf"))
            indices.append(next_idx)
            current = next_idx

        points = [self._idx_to_pos(idx) for idx in indices]
        length = float(distances[start_idx])
        return PlannedPath(points=points, length=length)

    def choose_terminals(self, margin_cells=1):
        margin = margin_cells * self.grid_size
        xmin, xmax = self.x_bounds
        ymin, ymax = self.y_bounds
        anchors = [
            np.array([xmin + margin, ymin + margin], dtype=float),
            np.array([xmin + margin, ymax - margin], dtype=float),
            np.array([xmax - margin, ymin + margin], dtype=float),
            np.array([xmax - margin, ymax - margin], dtype=float),
        ]
        candidate_pairs = (
            (anchors[0], anchors[3]),
            (anchors[1], anchors[2]),
            (anchors[0], anchors[2]),
            (anchors[1], anchors[3]),
        )

        best_pair = None
        best_length = -float("inf")
        for start_anchor, goal_anchor in candidate_pairs:
            path = self.plan(start_anchor, goal_anchor)
            if not path.points or not np.isfinite(path.length):
                continue
            if path.length > best_length:
                best_length = path.length
                best_pair = (path.points[0], path.points[-1])

        if best_pair is not None:
            return best_pair

        fallback_start = self._nearest_free_index(anchors[0])
        fallback_goal = self._nearest_free_index(anchors[3])
        if fallback_start is None or fallback_goal is None:
            raise RuntimeError("Could not find free start/goal terminals for this layout.")
        return self._idx_to_pos(fallback_start), self._idx_to_pos(fallback_goal)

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

    def _neighbors(self, idx):
        ix, iy = idx
        for dx, dy in self.neighbor_offsets:
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < len(self.x_values) and 0 <= ny < len(self.y_values) and self._is_free(nx, ny):
                yield nx, ny

    def _distance_to_goal_map(self, goal_idx):
        cached = self._distance_cache.get(goal_idx)
        if cached is not None:
            return cached

        distances = np.full((len(self.x_values), len(self.y_values)), np.inf, dtype=float)
        distances[goal_idx] = 0.0
        frontier = [(0.0, goal_idx)]
        while frontier:
            current_cost, current = heapq.heappop(frontier)
            if current_cost > distances[current] + 1e-9:
                continue
            for nxt in self._neighbors(current):
                new_cost = current_cost + self.grid_size
                if new_cost < distances[nxt]:
                    distances[nxt] = new_cost
                    heapq.heappush(frontier, (new_cost, nxt))

        self._distance_cache[goal_idx] = distances
        return distances

    def _best_descent_neighbor(self, idx, distances):
        candidates = list(self._neighbors(idx))
        if not candidates:
            return None
        return min(candidates, key=lambda candidate: distances[candidate])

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
        ax, ay = self._idx_to_pos(a_idx)
        bx, by = self._idx_to_pos(b_idx)
        return abs(ax - bx) + abs(ay - by)


class WindEnergyGridPlanner(OccupancyGridPlanner):
    """Known-wind energy planner used as an offline lower-bound baseline."""

    def __init__(self, buildings, x_bounds, y_bounds, grid_size, wind_field, ground_speed, base_power, drag_coeff):
        super().__init__(buildings, x_bounds, y_bounds, grid_size)
        self.wind_field = wind_field
        self.ground_speed = float(ground_speed)
        self.base_power = float(base_power)
        self.drag_coeff = float(drag_coeff)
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
                edge_cost = self._energy_edge_cost(current, nxt)
                new_cost = current_cost + edge_cost
                if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                    cost_so_far[nxt] = new_cost
                    priority = new_cost + 0.05 * self._heuristic(nxt, goal_idx)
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

    def _energy_edge_cost(self, current_idx, next_idx):
        current = self._idx_to_pos(current_idx)
        nxt = self._idx_to_pos(next_idx)
        delta = nxt - current
        step_length = max(float(np.linalg.norm(delta)), 1e-8)
        direction = delta / step_length
        midpoint = 0.5 * (current + nxt)
        wind = self.wind_field.velocity_at(midpoint[0], midpoint[1])
        ground_velocity = self.ground_speed * direction
        power = propulsion_power(ground_velocity, wind, self.base_power, self.drag_coeff)
        return power * (step_length / self.ground_speed)
