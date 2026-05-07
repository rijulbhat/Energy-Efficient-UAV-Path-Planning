import numpy as np

from active_wind.energy import energy_sensitivity, propulsion_power


class BeliefAwarePlanner:
    def __init__(
        self,
        belief,
        goal,
        buildings,
        x_bounds,
        y_bounds,
        grid_size,
        ground_speed,
        dt,
        base_power,
        drag_coeff,
        step_directions,
        horizon,
        info_discount,
        goal_weight,
        progress_weight,
        energy_weight,
        info_weight,
        obstacle_penalty,
        boundary_penalty,
        info_base_margin=float("inf"),
        route_planner=None,
    ):
        self.belief = belief
        self.goal = np.array(goal, dtype=float)
        self.buildings = list(buildings)
        self.x_bounds = tuple(x_bounds)
        self.y_bounds = tuple(y_bounds)
        self.grid_size = float(grid_size)
        self.ground_speed = float(ground_speed)
        self.dt = float(dt)
        self.base_power = float(base_power)
        self.drag_coeff = float(drag_coeff)
        self.step_directions = tuple(np.array(step, dtype=float) for step in step_directions)
        self.horizon = int(horizon)
        self.info_discount = float(info_discount)
        self.goal_weight = float(goal_weight)
        self.progress_weight = float(progress_weight)
        self.energy_weight = float(energy_weight)
        self.info_weight = float(info_weight)
        self.info_base_margin = float(info_base_margin)
        self.obstacle_penalty = float(obstacle_penalty)
        self.boundary_penalty = float(boundary_penalty)
        self.route_planner = route_planner
        self._route_cache = {}

    def choose_action(self, position):
        position = np.asarray(position, dtype=float)
        best_score = float("inf")
        best_direction = self.step_directions[0]
        diagnostics = []
        current_goal_cost = self._goal_distance_cost(position)
        candidates = []

        for direction in self.step_directions:
            direction = direction / max(np.linalg.norm(direction), 1e-6)
            next_pos = position + self.grid_size * direction
            if self._outside(next_pos):
                diagnostics.append((direction, self.boundary_penalty, 0.0, 0.0))
                continue
            if self._inside_building(next_pos):
                diagnostics.append((direction, self.obstacle_penalty, 0.0, 0.0))
                continue

            rollout_energy = self._expected_rollout_energy(next_pos, direction)
            goal_cost = self._goal_distance_cost(next_pos)
            progress_gain = max(current_goal_cost - goal_cost, 0.0)
            base_score = (
                self.energy_weight * rollout_energy
                + self.goal_weight * goal_cost
                - self.progress_weight * progress_gain
            )
            candidates.append((direction, next_pos, base_score, rollout_energy))

        if not candidates:
            return best_direction, diagnostics

        best_base_score = min(candidate[2] for candidate in candidates)
        for direction, next_pos, base_score, rollout_energy in candidates:
            if self.info_weight > 0.0 and base_score <= best_base_score + self.info_base_margin:
                info_gain = self._energy_relevant_information_gain(next_pos)
            else:
                info_gain = 0.0
            score = base_score - self.info_weight * info_gain
            diagnostics.append((direction, score, rollout_energy, info_gain))

            if score < best_score:
                best_score = score
                best_direction = direction

        return best_direction, diagnostics

    def _expected_rollout_energy(self, position, direction):
        total_energy = self._expected_step_energy(position, direction)
        path_points, path_dirs = self._predict_route(position)
        discount = self.info_discount
        for point, path_dir in zip(path_points, path_dirs):
            total_energy += discount * self._expected_step_energy(point, path_dir)
            discount *= self.info_discount
        return total_energy

    def _expected_step_energy(self, position, direction):
        mean, _ = self.belief.predict(position.reshape(1, 2))
        ground_velocity = self.ground_speed * direction
        power = propulsion_power(ground_velocity, mean[0], self.base_power, self.drag_coeff)
        return power * self.dt

    def _goal_distance_cost(self, position):
        if self.route_planner is not None:
            route = self._cached_route(position)
            if route.points:
                return route.length
            return self.obstacle_penalty
        return float(np.linalg.norm(self.goal - position))

    def _energy_relevant_information_gain(self, sample_position):
        path_points, path_dirs = self._predict_route(sample_position)
        if len(path_points) == 0:
            return 0.0

        mean, var = self.belief.predict(path_points)
        post_var = self.belief.predicted_variance_after_sample(sample_position, path_points)

        total_gain = 0.0
        discount = 1.0
        for idx, direction in enumerate(path_dirs):
            sigma_now = float(np.sqrt(np.sum(var[idx])))
            sigma_after = float(np.sqrt(np.sum(post_var[idx])))
            sensitivity = energy_sensitivity(self.ground_speed * direction, mean[idx])
            total_gain += discount * sensitivity * max(sigma_now - sigma_after, 0.0)
            discount *= self.info_discount

        return total_gain

    def _predict_route(self, start_pos):
        if self.route_planner is not None:
            route = self._cached_route(start_pos)
            if len(route.points) <= 1:
                return np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float)

            full_points = [np.asarray(point, dtype=float) for point in route.points[1 : self.horizon + 1]]
            if not full_points:
                return np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float)

            points = np.asarray(full_points, dtype=float)
            previous = np.vstack([np.asarray(start_pos, dtype=float).reshape(1, 2), points[:-1]])
            directions = points - previous
            norms = np.linalg.norm(directions, axis=1, keepdims=True)
            directions = directions / np.clip(norms, 1e-6, None)
            return points, directions

        points = []
        directions = []
        pos = np.array(start_pos, dtype=float)

        for _ in range(self.horizon):
            to_goal = self.goal - pos
            if np.linalg.norm(to_goal) < self.grid_size * 0.6:
                break
            direction = self._best_progress_direction(pos, to_goal)
            next_pos = pos + self.grid_size * direction
            if self._outside(next_pos) or self._inside_building(next_pos):
                break
            points.append(next_pos.copy())
            directions.append(direction.copy())
            pos = next_pos

        if not points:
            return np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float)
        return np.asarray(points, dtype=float), np.asarray(directions, dtype=float)

    def _cached_route(self, start_pos):
        key = tuple(np.round(np.asarray(start_pos, dtype=float) / self.grid_size).astype(int).tolist())
        route = self._route_cache.get(key)
        if route is None:
            route = self.route_planner.plan(start_pos, self.goal)
            self._route_cache[key] = route
        return route

    def _best_progress_direction(self, position, to_goal):
        desired = to_goal / max(np.linalg.norm(to_goal), 1e-6)
        best_direction = desired
        best_alignment = -float("inf")

        for step in self.step_directions:
            direction = step / max(np.linalg.norm(step), 1e-6)
            next_pos = position + self.grid_size * direction
            if self._outside(next_pos) or self._inside_building(next_pos):
                continue
            alignment = float(np.dot(direction, desired))
            if alignment > best_alignment:
                best_alignment = alignment
                best_direction = direction

        return best_direction

    def _outside(self, pos):
        return not (self.x_bounds[0] <= pos[0] <= self.x_bounds[1] and self.y_bounds[0] <= pos[1] <= self.y_bounds[1])

    def _inside_building(self, pos):
        x, y = pos
        for xmin, ymin, xmax, ymax in self.buildings:
            if xmin <= x <= xmax and ymin <= y <= ymax:
                return True
        return False
