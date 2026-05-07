import numpy as np


class WindGPBelief:
    """Two independent exact GPs for the wind components on a 2D slice."""

    def __init__(self, length_scale, signal_std, noise_std, prior_mean, max_observations=None, refit_interval=1):
        self.length_scale = float(length_scale)
        self.signal_std = float(signal_std)
        self.noise_std = float(noise_std)
        self.prior_mean = np.array(prior_mean, dtype=float)
        self.max_observations = None if max_observations is None else int(max_observations)
        self.refit_interval = max(int(refit_interval), 1)
        self.X = np.zeros((0, 2), dtype=float)
        self.y_u = np.zeros((0,), dtype=float)
        self.y_v = np.zeros((0,), dtype=float)
        self._pending_X = []
        self._pending_y = []
        self.version = 0
        self._dirty = True
        self._L = None
        self._K_inv = None
        self._alpha_u = None
        self._alpha_v = None

    def update(self, position, wind_observation):
        position = np.asarray(position, dtype=float).reshape(1, 2)
        wind_observation = np.asarray(wind_observation, dtype=float)
        self._pending_X.append(position.reshape(2))
        self._pending_y.append(wind_observation.copy())
        if len(self.X) == 0 or len(self._pending_X) >= self.refit_interval:
            self._flush_pending()

    def _flush_pending(self):
        if not self._pending_X:
            return
        pending_X = np.asarray(self._pending_X, dtype=float).reshape(-1, 2)
        pending_y = np.asarray(self._pending_y, dtype=float).reshape(-1, 2)
        self.X = np.vstack([self.X, pending_X])
        self.y_u = np.append(self.y_u, pending_y[:, 0])
        self.y_v = np.append(self.y_v, pending_y[:, 1])
        self._pending_X = []
        self._pending_y = []
        if self.max_observations is not None and len(self.X) > self.max_observations:
            keep_from = len(self.X) - self.max_observations
            self.X = self.X[keep_from:]
            self.y_u = self.y_u[keep_from:]
            self.y_v = self.y_v[keep_from:]
        self.version += 1
        self._dirty = True

    def predict(self, query_points):
        query_points = np.asarray(query_points, dtype=float).reshape(-1, 2)
        if len(self.X) == 0:
            mean = np.repeat(self.prior_mean.reshape(1, 2), len(query_points), axis=0)
            var = np.full((len(query_points), 2), self.signal_std**2, dtype=float)
            return mean, var

        self._ensure_cache()

        K_qx = self._kernel(query_points, self.X)
        mean_u = self.prior_mean[0] + K_qx @ self._alpha_u
        mean_v = self.prior_mean[1] + K_qx @ self._alpha_v

        projected = K_qx @ self._K_inv
        var_scalar = np.clip(self.signal_std**2 - np.sum(projected * K_qx, axis=1), 1e-8, None)
        mean = np.column_stack([mean_u, mean_v])
        var = np.column_stack([var_scalar, var_scalar])
        return mean, var

    def predicted_variance_after_sample(self, sample_position, query_points):
        sample_position = np.asarray(sample_position, dtype=float).reshape(1, 2)
        query_points = np.asarray(query_points, dtype=float).reshape(-1, 2)

        _, current_var = self.predict(query_points)
        _, sample_var = self.predict(sample_position)
        cov_qs = self.posterior_covariance_to_sample(sample_position, query_points)
        denom = float(sample_var[0, 0] + self.noise_std**2 + 1e-8)
        var = np.clip(current_var[:, 0] - (cov_qs**2) / denom, 1e-8, None)
        return np.column_stack([var, var])

    def posterior_covariance_to_sample(self, sample_position, query_points):
        """Posterior covariance k_t(query, sample) under the current GP belief."""
        sample_position = np.asarray(sample_position, dtype=float).reshape(1, 2)
        query_points = np.asarray(query_points, dtype=float).reshape(-1, 2)
        prior_cov = self._kernel(query_points, sample_position).reshape(-1)
        if len(self.X) == 0:
            return prior_cov

        self._ensure_cache()
        K_qx = self._kernel(query_points, self.X)
        K_xs = self._kernel(self.X, sample_position)
        posterior_cov = prior_cov - (K_qx @ self._K_inv @ K_xs).reshape(-1)
        return posterior_cov

    def _kernel(self, X1, X2):
        diff = X1[:, None, :] - X2[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        return (self.signal_std**2) * np.exp(-0.5 * dist_sq / (self.length_scale**2))

    def _ensure_cache(self):
        if not self._dirty and self._L is not None:
            return
        if len(self.X) == 0:
            self._L = None
            self._K_inv = None
            self._alpha_u = None
            self._alpha_v = None
            self._dirty = False
            return

        K_xx = self._kernel(self.X, self.X)
        K_xx = K_xx + (self.noise_std**2 + 1e-6) * np.eye(len(self.X))
        self._L = np.linalg.cholesky(K_xx)
        self._K_inv = np.linalg.inv(K_xx)
        self._alpha_u = self._K_inv @ (self.y_u - self.prior_mean[0])
        self._alpha_v = self._K_inv @ (self.y_v - self.prior_mean[1])
        self._dirty = False

    @staticmethod
    def _solve_cholesky(L, y):
        return np.linalg.solve(L.T, np.linalg.solve(L, y))


class KnownWindBelief:
    """Oracle belief used only as an analysis baseline, never as a deployable method."""

    def __init__(self, wind_field):
        self.wind_field = wind_field
        self.version = 0

    def update(self, position, wind_observation):
        return None

    def predict(self, query_points):
        query_points = np.asarray(query_points, dtype=float).reshape(-1, 2)
        mean = np.array([self.wind_field.velocity_at(x, y) for x, y in query_points], dtype=float)
        var = np.zeros_like(mean)
        return mean, var

    def predicted_variance_after_sample(self, sample_position, query_points):
        query_points = np.asarray(query_points, dtype=float).reshape(-1, 2)
        return np.zeros((len(query_points), 2), dtype=float)
