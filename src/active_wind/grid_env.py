from dataclasses import dataclass

import numpy as np

from active_wind.energy import propulsion_power


@dataclass
class StepResult:
    position: np.ndarray
    measured_wind: np.ndarray
    power: float
    energy: float
    done: bool
    collision: bool
    out_of_bounds: bool


class GridSliceEnv:
    def __init__(
        self,
        wind_field,
        buildings,
        start,
        goal,
        x_bounds,
        y_bounds,
        grid_size,
        ground_speed,
        dt,
        base_power,
        drag_coeff,
        max_steps,
        measurement_noise,
        seed=0,
    ):
        self.wind_field = wind_field
        self.buildings = list(buildings)
        self.start = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)
        self.x_bounds = tuple(x_bounds)
        self.y_bounds = tuple(y_bounds)
        self.grid_size = float(grid_size)
        self.ground_speed = float(ground_speed)
        self.dt = float(dt)
        self.base_power = float(base_power)
        self.drag_coeff = float(drag_coeff)
        self.max_steps = int(max_steps)
        self.measurement_noise = float(measurement_noise)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.position = self.start.copy()
        self.step_count = 0
        self.cumulative_energy = 0.0
        return self.position.copy()

    def step(self, direction):
        direction = np.asarray(direction, dtype=float)
        direction = direction / max(np.linalg.norm(direction), 1e-6)
        next_position = self.position + self.grid_size * direction

        out_of_bounds = not self._in_bounds(next_position)
        collision = self._inside_building(next_position)
        done = False

        if out_of_bounds or collision:
            done = True
            measured_wind = np.zeros(2, dtype=float)
            power = 0.0
            energy = 0.0
        else:
            ground_velocity = self.ground_speed * direction
            true_wind = self.wind_field.velocity_at(next_position[0], next_position[1])
            measured_wind = true_wind + self.rng.normal(scale=self.measurement_noise, size=2)
            power = propulsion_power(ground_velocity, true_wind, self.base_power, self.drag_coeff)
            energy = power * self.dt
            self.position = next_position
            self.cumulative_energy += energy
            self.step_count += 1
            done = np.linalg.norm(self.goal - self.position) <= self.grid_size * 0.6 or self.step_count >= self.max_steps

        return StepResult(
            position=self.position.copy(),
            measured_wind=measured_wind,
            power=power,
            energy=energy,
            done=done,
            collision=collision,
            out_of_bounds=out_of_bounds,
        )

    def _in_bounds(self, pos):
        return self.x_bounds[0] <= pos[0] <= self.x_bounds[1] and self.y_bounds[0] <= pos[1] <= self.y_bounds[1]

    def _inside_building(self, pos):
        x, y = pos
        for xmin, ymin, xmax, ymax in self.buildings:
            if xmin <= x <= xmax and ymin <= y <= ymax:
                return True
        return False
