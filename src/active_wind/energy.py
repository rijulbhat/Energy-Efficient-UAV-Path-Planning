import numpy as np


def propulsion_power(ground_velocity, wind_vector, base_power, drag_coeff):
    air_velocity = np.asarray(ground_velocity, dtype=float) - np.asarray(wind_vector, dtype=float)
    airspeed = float(np.linalg.norm(air_velocity))
    return base_power + drag_coeff * airspeed**3


def energy_sensitivity(ground_velocity, mean_wind):
    """Approximate how much local wind uncertainty matters for future energy."""
    air_velocity = np.asarray(ground_velocity, dtype=float) - np.asarray(mean_wind, dtype=float)
    airspeed = max(float(np.linalg.norm(air_velocity)), 1e-6)
    return 3.0 * (airspeed**2 / (1.0 + 0.25 * airspeed**2))
