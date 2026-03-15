"""Path smoothing using a C1-continuous cubic Hermite spline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .geometry import as_waypoint_array, cumulative_arc_length


@dataclass
class SmoothPath:
    """Continuous 2D path represented by piecewise cubic Hermite segments."""

    waypoints: np.ndarray
    u: np.ndarray
    tangents: np.ndarray

    def evaluate(self, u_query: float | np.ndarray) -> np.ndarray:
        """Evaluate path position at one or more parameter values."""
        return self._evaluate(u_query, order=0)

    def derivative(self, u_query: float | np.ndarray) -> np.ndarray:
        """Evaluate first derivative dP/du at one or more parameter values."""
        return self._evaluate(u_query, order=1)

    def second_derivative(self, u_query: float | np.ndarray) -> np.ndarray:
        """Evaluate second derivative d2P/du2 at one or more parameter values."""
        return self._evaluate(u_query, order=2)

    def sample_by_parameter(self, num_samples: int = 500) -> tuple[np.ndarray, np.ndarray]:
        if num_samples < 2:
            raise ValueError("num_samples must be >= 2.")
        u_samples = np.linspace(self.u[0], self.u[-1], num_samples)
        points = self.evaluate(u_samples)
        return u_samples, points

    def sample_by_arc_length(
        self, ds: float = 0.05, oversample_factor: int = 12
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample path approximately uniformly in arc length."""
        if ds <= 0.0:
            raise ValueError("ds must be positive.")
        if oversample_factor < 2:
            raise ValueError("oversample_factor must be >= 2.")

        approx_segments = max(int(np.ceil(self.u[-1] / ds)), 2)
        dense_count = max(1500, approx_segments * oversample_factor)
        u_dense = np.linspace(self.u[0], self.u[-1], dense_count)
        dense_points = self.evaluate(u_dense)
        s_dense = cumulative_arc_length(dense_points)
        total_length = float(s_dense[-1])

        if total_length < 1e-9:
            raise ValueError("Generated path has near-zero arc length.")

        n_samples = max(int(np.ceil(total_length / ds)), 2)
        s_samples = np.linspace(0.0, total_length, n_samples + 1)
        x = np.interp(s_samples, s_dense, dense_points[:, 0])
        y = np.interp(s_samples, s_dense, dense_points[:, 1])
        u_samples = np.interp(s_samples, s_dense, u_dense)
        sampled_points = np.column_stack((x, y))
        return s_samples, u_samples, sampled_points

    def heading_and_curvature(self, u_samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute heading and curvature at path parameters."""
        d1 = self.derivative(u_samples)
        d2 = self.second_derivative(u_samples)
        heading = np.arctan2(d1[:, 1], d1[:, 0])

        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        denom = np.power(d1[:, 0] ** 2 + d1[:, 1] ** 2, 1.5)
        curvature = np.divide(cross, denom, out=np.zeros_like(cross), where=denom > 1e-12)
        return heading, curvature

    def _evaluate(self, u_query: float | np.ndarray, order: int) -> np.ndarray:
        scalar_input = np.isscalar(u_query)
        uq = np.atleast_1d(np.asarray(u_query, dtype=float))
        uq = np.clip(uq, self.u[0], self.u[-1])

        seg_idx = np.searchsorted(self.u, uq, side="right") - 1
        seg_idx = np.clip(seg_idx, 0, len(self.u) - 2)

        u0 = self.u[seg_idx]
        u1 = self.u[seg_idx + 1]
        du = u1 - u0
        tau = np.divide(uq - u0, du, out=np.zeros_like(uq), where=du > 0.0)

        p0 = self.waypoints[seg_idx]
        p1 = self.waypoints[seg_idx + 1]
        m0 = self.tangents[seg_idx]
        m1 = self.tangents[seg_idx + 1]

        tau_col = tau[:, None]
        du_col = du[:, None]

        if order == 0:
            h00 = 2.0 * tau_col**3 - 3.0 * tau_col**2 + 1.0
            h10 = tau_col**3 - 2.0 * tau_col**2 + tau_col
            h01 = -2.0 * tau_col**3 + 3.0 * tau_col**2
            h11 = tau_col**3 - tau_col**2
            out = h00 * p0 + h10 * du_col * m0 + h01 * p1 + h11 * du_col * m1
        elif order == 1:
            dh00 = 6.0 * tau_col**2 - 6.0 * tau_col
            dh10 = 3.0 * tau_col**2 - 4.0 * tau_col + 1.0
            dh01 = -6.0 * tau_col**2 + 6.0 * tau_col
            dh11 = 3.0 * tau_col**2 - 2.0 * tau_col
            d_tau = dh00 * p0 + dh10 * du_col * m0 + dh01 * p1 + dh11 * du_col * m1
            out = np.divide(d_tau, du_col, out=np.zeros_like(d_tau), where=du_col > 0.0)
        elif order == 2:
            d2h00 = 12.0 * tau_col - 6.0
            d2h10 = 6.0 * tau_col - 4.0
            d2h01 = -12.0 * tau_col + 6.0
            d2h11 = 6.0 * tau_col - 2.0
            d2_tau = d2h00 * p0 + d2h10 * du_col * m0 + d2h01 * p1 + d2h11 * du_col * m1
            out = np.divide(d2_tau, du_col**2, out=np.zeros_like(d2_tau), where=du_col > 0.0)
        else:
            raise ValueError("order must be 0, 1, or 2.")

        if scalar_input:
            return out[0]
        return out


def generate_smooth_path(
    waypoints: Sequence[Sequence[float]] | np.ndarray,
    tension: float = 0.15,
) -> SmoothPath:
    """Convert discrete waypoints into a smooth continuous path.

    Uses piecewise cubic Hermite interpolation with Catmull-Rom style tangents
    scaled by a tension parameter.  The resulting spline is C1-continuous
    (position and first derivative are continuous at every knot).

    Args:
        waypoints: Sequence of (x, y) waypoint pairs, shape (N, 2).
        tension: In [0, 1). 0 = full Catmull-Rom smoothness, approaching 1
                 reduces tangent magnitude toward a polyline.

    Returns:
        A ``SmoothPath`` object that can be evaluated at any parameter value.

    Raises:
        ValueError: If tension is out of range or waypoints are invalid.
    """
    if not (0.0 <= tension < 1.0):
        raise ValueError("tension must be in [0, 1).")

    points = as_waypoint_array(waypoints)
    u = cumulative_arc_length(points)
    if u[-1] < 1e-9:
        raise ValueError("Waypoint path has near-zero total length.")

    n = points.shape[0]
    tangents = np.zeros_like(points)
    alpha = 1.0 - tension

    tangents[0] = alpha * (points[1] - points[0]) / (u[1] - u[0])
    tangents[-1] = alpha * (points[-1] - points[-2]) / (u[-1] - u[-2])
    for i in range(1, n - 1):
        denom = u[i + 1] - u[i - 1]
        tangents[i] = alpha * (points[i + 1] - points[i - 1]) / denom

    return SmoothPath(waypoints=points, u=u, tangents=tangents)
