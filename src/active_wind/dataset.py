import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class PrecomputedWindField2D:
    """Bilinear interpolator over a precomputed 2D CFD slice."""

    def __init__(self, x_grid, y_grid, u, v):
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.y_grid = np.asarray(y_grid, dtype=float)
        self.u = np.asarray(u, dtype=float)
        self.v = np.asarray(v, dtype=float)

    @classmethod
    def from_npz(cls, npz_path):
        arrays = np.load(npz_path)
        return cls(
            x_grid=arrays["x_grid"],
            y_grid=arrays["y_grid"],
            u=arrays["u"],
            v=arrays["v"],
        )

    def velocity_at(self, x, y):
        x = float(np.clip(x, self.x_grid[0], self.x_grid[-1]))
        y = float(np.clip(y, self.y_grid[0], self.y_grid[-1]))

        ix = int(np.searchsorted(self.x_grid, x, side="right") - 1)
        iy = int(np.searchsorted(self.y_grid, y, side="right") - 1)
        ix = int(np.clip(ix, 0, len(self.x_grid) - 2))
        iy = int(np.clip(iy, 0, len(self.y_grid) - 2))

        x0, x1 = self.x_grid[ix], self.x_grid[ix + 1]
        y0, y1 = self.y_grid[iy], self.y_grid[iy + 1]
        tx = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
        ty = 0.0 if y1 == y0 else (y - y0) / (y1 - y0)

        u00 = self.u[iy, ix]
        u01 = self.u[iy, ix + 1]
        u10 = self.u[iy + 1, ix]
        u11 = self.u[iy + 1, ix + 1]
        v00 = self.v[iy, ix]
        v01 = self.v[iy, ix + 1]
        v10 = self.v[iy + 1, ix]
        v11 = self.v[iy + 1, ix + 1]

        u0 = (1.0 - tx) * u00 + tx * u01
        u1 = (1.0 - tx) * u10 + tx * u11
        v0 = (1.0 - tx) * v00 + tx * v01
        v1 = (1.0 - tx) * v10 + tx * v11
        return np.array([(1.0 - ty) * u0 + ty * u1, (1.0 - ty) * v0 + ty * v1], dtype=float)


@dataclass(frozen=True)
class DatasetCase:
    case_id: str
    layout_id: str
    split: str
    motif: str
    direction_deg: float
    speed: float
    turbulence_label: str
    metadata_path: Path
    npz_path: Path

    @property
    def is_cardinal(self):
        angle = self.direction_deg % 360.0
        return abs((angle / 90.0) - round(angle / 90.0)) < 1e-6


@dataclass
class LoadedCase:
    case_id: str
    layout_id: str
    split: str
    motif: str
    direction_deg: float
    speed: float
    turbulence_label: str
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    buildings: list[tuple[float, float, float, float]]
    wind_field: PrecomputedWindField2D
    metadata: dict

    @property
    def prior_mean(self):
        angle_rad = math.radians(self.direction_deg)
        return np.array([math.cos(angle_rad), math.sin(angle_rad)], dtype=float) * self.speed


class UrbanWindDataset:
    def __init__(self, dataset_dir):
        self.dataset_dir = Path(dataset_dir)
        self.cases = self._scan_cases()

    def _scan_cases(self):
        cases = []
        for metadata_path in sorted(self.dataset_dir.glob("*.metadata.json")):
            case_id = metadata_path.name[: -len(".metadata.json")]
            npz_path = self.dataset_dir / f"{case_id}.npz"
            if not npz_path.exists():
                continue
            with metadata_path.open() as fp:
                metadata = json.load(fp)
            wind = metadata["wind"]
            cases.append(
                DatasetCase(
                    case_id=case_id,
                    layout_id=metadata["layout_id"],
                    split=metadata["split"],
                    motif=metadata["motif"],
                    direction_deg=float(wind["direction_deg"]),
                    speed=float(wind["speed"]),
                    turbulence_label=str(wind["turbulence_label"]),
                    metadata_path=metadata_path,
                    npz_path=npz_path,
                )
            )
        return cases

    def select_cases(
        self,
        split=None,
        layout_id=None,
        direction_deg=None,
        speed=None,
        case_id=None,
        require_cardinal=False,
        limit=None,
    ):
        selected = self.cases
        if case_id is not None:
            selected = [case for case in selected if case.case_id == case_id]
        if split is not None:
            selected = [case for case in selected if case.split == split]
        if layout_id is not None:
            selected = [case for case in selected if case.layout_id == layout_id]
        if direction_deg is not None:
            selected = [case for case in selected if abs(case.direction_deg - float(direction_deg)) < 1e-6]
        if speed is not None:
            selected = [case for case in selected if abs(case.speed - float(speed)) < 1e-6]
        if require_cardinal:
            selected = [case for case in selected if case.is_cardinal]
        selected = sorted(selected, key=lambda case: case.case_id)
        if limit is not None:
            selected = selected[: int(limit)]
        return selected

    def load_case(self, dataset_case):
        with dataset_case.metadata_path.open() as fp:
            metadata = json.load(fp)
        domain = metadata["domain"]
        buildings = [
            (float(b["xmin"]), float(b["ymin"]), float(b["xmax"]), float(b["ymax"]))
            for b in metadata["buildings"]
        ]
        return LoadedCase(
            case_id=dataset_case.case_id,
            layout_id=dataset_case.layout_id,
            split=dataset_case.split,
            motif=dataset_case.motif,
            direction_deg=dataset_case.direction_deg,
            speed=dataset_case.speed,
            turbulence_label=dataset_case.turbulence_label,
            x_bounds=(float(domain["xmin"]), float(domain["xmax"])),
            y_bounds=(float(domain["ymin"]), float(domain["ymax"])),
            buildings=buildings,
            wind_field=PrecomputedWindField2D.from_npz(dataset_case.npz_path),
            metadata=metadata,
        )
