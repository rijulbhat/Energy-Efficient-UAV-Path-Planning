import numpy as np


class WindField2D:
    """Hidden 2D wind field used as a computationally cheap stand-in for CFD.

    The interface is intentionally simple so it can later be replaced by
    OpenFOAM-derived slices without changing the planner or belief model.
    """

    def __init__(self, buildings, mean=(0.2, 0.02), seed=0):
        self.buildings = list(buildings)
        self.mean = np.array(mean, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.localized_vortices = self._sample_vortices()

    def velocity_at(self, x, y):
        pos = np.array([x, y], dtype=float)
        wind = self.mean.copy()
        wind += self._building_effects(pos)
        wind += self._vortex_effects(pos)
        return wind

    def _sample_vortices(self):
        centers = [
            np.array([6.0, 3.5], dtype=float),
            np.array([8.6, 8.8], dtype=float),
            np.array([2.2, 9.0], dtype=float),
        ]
        vortices = []
        for center in centers:
            strength = self.rng.uniform(0.25, 0.8)
            radius = self.rng.uniform(0.9, 1.7)
            sign = self.rng.choice([-1.0, 1.0])
            vortices.append((center, strength * sign, radius))
        return vortices

    def _building_effects(self, pos):
        effect = np.zeros(2, dtype=float)
        base_speed = float(np.linalg.norm(self.mean))
        flow_dir = self.mean / max(base_speed, 1e-6)
        cross_dir = np.array([-flow_dir[1], flow_dir[0]], dtype=float)

        for xmin, ymin, xmax, ymax in self.buildings:
            center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5], dtype=float)
            rel = pos - center
            along = float(np.dot(rel, flow_dir))
            cross = float(np.dot(rel, cross_dir))
            half_w = (xmax - xmin) * 0.5
            half_h = (ymax - ymin) * 0.5

            wake = np.exp(-max(along, 0.0) / 2.4) * np.exp(-(cross / (half_w + 0.6)) ** 2)
            if along > 0.0:
                effect -= 0.42 * base_speed * wake * flow_dir
                effect += 0.18 * base_speed * np.tanh(cross / (half_w + 0.3)) * wake * cross_dir

            side = np.exp(-(along / (half_h + 0.8)) ** 2) * np.exp(-(abs(cross) - half_w) ** 2 / 0.7)
            effect += 0.10 * base_speed * np.sign(cross) * side * cross_dir

        return effect

    def _vortex_effects(self, pos):
        total = np.zeros(2, dtype=float)
        for center, strength, radius in self.localized_vortices:
            rel = pos - center
            r = float(np.linalg.norm(rel))
            if r < 1e-6:
                continue
            tangential = np.array([-rel[1], rel[0]], dtype=float) / r
            gain = strength * np.exp(-(r / radius) ** 2)
            total += gain * tangential
        return total
