"""EGM2008 Earth-fixed gravity and its transformation to inertial axes."""

from math import ceil
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import gammaln, lpmv


class EGM2008Gravity:
    """Static tide-free gravity through degree and order 20, rotating with Earth."""

    def __init__(self, epoch_utc, duration_seconds):
        header, data = self._load_coefficients()
        self.mu = float(header["earth_gravity_constant"])
        self.radius = float(header["radius"])
        degree = data[:, 0].astype(int)
        order = data[:, 1].astype(int)
        self._degree = degree
        self._order = order
        self._indices = degree * (degree + 1) // 2 + order
        self._previous_indices = np.where(degree > order, self._indices - degree, 0)
        self._previous_factors = np.where(degree > order, degree + order, 0)
        self._legendre_degree, self._legendre_order = np.tril_indices(degree.max() + 1)

        # scipy.special.lpmv includes the Condon–Shortley phase.
        scale = np.sqrt((2 * degree + 1) * np.where(order == 0, 1, 2)
                        * np.exp(gammaln(degree - order + 1) - gammaln(degree + order + 1)))
        scale *= (-1.0)**order
        self._cosine = scale * data[:, 2]
        self._sine = scale * data[:, 3]
        self._rotation = self._earth_rotation(epoch_utc, duration_seconds)

    @staticmethod
    def _load_coefficients():
        header = {}
        rows = []
        path = Path(__file__).with_name("egm2008_20.gfc")
        for line in path.read_text(encoding="ascii").splitlines():
            fields = line.split()
            if not fields or line.startswith("#"):
                continue
            if fields[0] == "gfc":
                rows.append([float(value) for value in fields[1:5]])
            elif len(fields) == 2:
                header[fields[0]] = fields[1]
        data = np.asarray(rows)
        expected = [(n, m) for n in range(2, 21) for m in range(n + 1)]
        if (header.get("norm") != "fully_normalized" or data.shape != (len(expected), 4)
                or not np.array_equal(data[:, :2], expected) or not np.all(np.isfinite(data))):
            raise ValueError("Invalid EGM2008 coefficient file. Expected all degree/order 20 terms.")
        return header, data

    @staticmethod
    def _earth_rotation(epoch_utc, duration_seconds):
        try:
            import erfa
            from astropy.time import Time, TimeDelta
            from astropy.utils import iers
        except ImportError as exc:
            raise RuntimeError("The EGM2008 gravity model requires Astropy. Install it with python -m pip install astropy.") from exc

        # Interpolate time-dependent GCRS-to-ITRS rotations between 120 s knots.
        elapsed = np.linspace(0.0, duration_seconds, max(3, ceil(duration_seconds / 120)) + 1)
        times = Time(epoch_utc, scale="utc") + TimeDelta(elapsed, format="sec")
        with iers.conf.set_temp("auto_download", False):
            table = iers.earth_orientation_table.get()
            xp, yp, status = table.pm_xy(times, return_status=True)
            if np.any(status < 0):
                raise ValueError("EGM2008 requires IERS orientation data covering the entire run. "
                                 "Update astropy-iers-data or choose the zonal gravity model.")
            tt, ut1 = times.tt, times.ut1
            rotations = erfa.c2t06a(tt.jd1, tt.jd2, ut1.jd1, ut1.jd2,
                                   xp.to_value("rad"), yp.to_value("rad"))
        return CubicSpline(elapsed, rotations, extrapolate=False)

    def _terms(self, radius, latitude_sine, longitude):
        distance = (self.radius / radius[..., None])**self._degree
        angles = longitude[..., None] * self._order
        sine, cosine = np.sin(angles), np.cos(angles)
        longitude_terms = self._cosine * cosine + self._sine * sine
        polynomials = lpmv(self._legendre_order, self._legendre_degree, latitude_sine[..., None])
        return distance, sine, cosine, longitude_terms, polynomials

    def _positive_perturbing_potential(self, position):
        radius = np.linalg.norm(position, axis=-1)
        sine_latitude = np.clip(position[..., 2] / radius, -1.0, 1.0)
        longitude = np.arctan2(position[..., 1], position[..., 0])
        distance, _, _, longitude_terms, polynomials = self._terms(radius, sine_latitude, longitude)
        return self.mu / radius * np.sum(distance * polynomials[..., self._indices] * longitude_terms, axis=-1)

    def _perturbing_acceleration(self, position):
        x, y, z = position
        radius = np.linalg.norm(position)
        horizontal = np.hypot(x, y)
        cos_latitude = horizontal / radius
        if cos_latitude < 1e-6:
            # At the poles use Cartesian derivatives of the small harmonic potential.
            offset = 25.0 * np.eye(3)
            return (self._positive_perturbing_potential(position + offset)
                    - self._positive_perturbing_potential(position - offset)) / 50.0

        latitude_sine = z / radius
        distance, sin_m_lon, cos_m_lon, longitude_terms, polynomials = self._terms(
            radius, latitude_sine, np.arctan2(y, x))
        current = polynomials[self._indices]
        previous = polynomials[self._previous_indices]
        lat_derivative = (self._previous_factors * previous - self._degree * latitude_sine * current)
        lon_derivative = self._order * (self._sine * cos_m_lon - self._cosine * sin_m_lon)

        radial = -np.dot(distance * (self._degree + 1) * current, longitude_terms)
        north = np.dot(distance * lat_derivative, longitude_terms) / cos_latitude
        east = np.dot(distance * current, lon_derivative) / cos_latitude
        cos_lon, sin_lon = x / horizontal, y / horizontal
        unit_r = position / radius
        unit_north = np.array([-latitude_sine * cos_lon, -latitude_sine * sin_lon, cos_latitude])
        unit_east = np.array([-sin_lon, cos_lon, 0.0])
        return self.mu / radius**2 * (radial * unit_r + north * unit_north + east * unit_east)

    def acceleration(self, t, position):
        rotation = self._rotation(t)
        perturbation = rotation.T @ self._perturbing_acceleration(rotation @ position)
        return -self.mu * position / np.linalg.norm(position)**3 + perturbation

    def potential_energy(self, times, positions):
        """Return the specific gravity potential at inertial positions and times."""
        fixed = np.einsum("...ij,...j->...i", self._rotation(times), positions)
        central = -self.mu / np.linalg.norm(positions, axis=-1)
        return central - self._positive_perturbing_potential(fixed)

    def rotation_power(self, t, position):
        """Return the explicit time derivative of the specific gravity potential."""
        fixed = self._rotation(t) @ position
        rate = self._rotation(t, 1) @ position
        return -np.dot(self._perturbing_acceleration(fixed), rate)
