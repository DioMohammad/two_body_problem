"""Observed space weather and surface forces for the orbit propagator."""

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import atan2, cos, isfinite, sin
from pathlib import Path

import numpy as np

from earth_gravity import EGM2008Gravity


class MSISAtmosphere:
    """NRLMSIS 2.0 with a local CelesTrak space-weather file."""

    def __init__(self, path, epoch, duration, rotation):
        try:
            import erfa
            from pymsis import Variable, calculate
        except ImportError as exc:
            raise RuntimeError("The MSIS atmosphere needs pymsis. Install it with python -m pip install pymsis.") from exc

        self._calculate = calculate
        self._geodetic = erfa.gc2gd
        self._mass_density = Variable.MASS_DENSITY
        self._rotation = rotation
        self._start = np.datetime64(epoch.replace(tzinfo=None), "us")
        first = epoch.replace(hour=epoch.hour // 3 * 3, minute=0, second=0, microsecond=0)
        end = epoch + timedelta(seconds=duration)
        count = (end - first) // timedelta(hours=3) + 1
        self._offset = (epoch - first).total_seconds()
        self._weather = self._read_weather(path, first, count)

    @staticmethod
    def _read_weather(path, first, count):
        preceding = first.date() - timedelta(days=3)
        last = (first + timedelta(hours=3 * (count - 1))).date()
        fields = ["F10.7_OBS", "F10.7_OBS_CENTER81", "AP_AVG", *(f"AP{i}" for i in range(1, 9))]
        days = {}
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not set(["DATE", *fields]).issubset(rows.fieldnames or ()):
                raise ValueError(f"{path} lacks the required CelesTrak SW-All CSV columns.")
            for row in rows:
                day = date.fromisoformat(row["DATE"])
                if preceding <= day <= last:
                    try:
                        record = np.array([float(row[field]) for field in fields])
                    except (TypeError, ValueError):
                        continue
                    if np.all(np.isfinite(record)) and day not in days:
                        days[day] = record

        def ap_at(instant):
            return days[instant.date()][3 + instant.hour // 3]

        inputs = []
        for index in range(count):
            instant = first + timedelta(hours=3 * index)
            try:
                today = days[instant.date()]
                yesterday = days[instant.date() - timedelta(days=1)]
                history = [ap_at(instant - timedelta(hours=3 * lag)) for lag in range(20)]
            except KeyError as exc:
                raise ValueError(f"Missing space weather for {exc.args[0]} in {path}.") from exc
            f107, f107a = yesterday[0], today[1]
            if f107 <= 0 or f107a <= 0 or today[2] < 0 or min(history) < 0:
                raise ValueError(f"Invalid F10.7 or Ap near {instant.isoformat()} in {path}.")
            inputs.append((f107, f107a, [today[2], *history[:4],
                                        np.mean(history[4:12]), np.mean(history[12:20])]))
        return inputs

    def density(self, t, position):
        longitude, latitude, altitude = self._geodetic(1, self._rotation(t) @ position)
        if altitude < 100e3:
            raise ValueError("This orbital drag model is limited to altitudes at or above 100 km.")
        if altitude > 1e6:
            return 0.0
        instant = self._start + np.timedelta64(round(t * 1e6), "us")
        f107, f107a, ap = self._weather[int((t + self._offset) // 10800)]
        density = self._calculate(
            [instant], [np.degrees(longitude)], [np.degrees(latitude)], [altitude / 1e3],
            f107s=[f107], f107as=[f107a], aps=[ap], version=2.0, geomagnetic_activity=-1,
        )[0, self._mass_density]
        if not isfinite(density) or density < 0:
            raise RuntimeError(f"NRLMSIS returned an invalid density at {instant}.")
        return float(density)


class Sentinel1ASurfaces:
    """Sentinel-1A nominal roll-steered box and Sun-tracking solar wings."""

    # CPOD Sentinel-1 properties for GNSS POD, v2.0, Figure 2-4 and Table 5-3.
    _areas = np.array([5.57, 5.57, 6.79, 6.79, 12.55, 12.55, 34.456, 34.456])
    _specular = np.array([.64, .64, .64, .64, .81, .56, .09, .08])
    _diffuse = np.array([.06, .06, .06, .06, 0., 0., 0., 0.])
    _harmonics = np.arange(1, 5)
    _height_amplitudes = np.array([8351.5, 8947.0, 23.32, 11.74])
    _height_phases = np.array([3.1495, -1.5655, -3.1297, 4.7222])

    def __init__(self, mass_path, epoch, rotation):
        self._rotation = rotation
        times, masses = [], []
        for line in Path(mass_path).read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            if not fields or line.lstrip().startswith("#"):
                continue
            try:
                year, month, day, hour, minute = map(int, fields[:5])
                second, mass = map(float, fields[5:7])
                instant = datetime(year, month, day, hour, minute, tzinfo=timezone.utc) + timedelta(seconds=second)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid Sentinel-1A mass-history row in {mass_path}.") from exc
            time = (instant - epoch).total_seconds()
            if (times and time <= times[-1]) or not isfinite(mass) or mass <= 0:
                raise ValueError(f"Unordered timestamps or invalid masses in {mass_path}.")
            times.append(time)
            masses.append(mass)
        if not times or times[0] > 0:
            raise ValueError(f"{mass_path} has no mass record at or before the orbit epoch.")
        self._times = np.array(times)
        self._masses = masses

    def mass(self, t):
        return self._masses[self._times.searchsorted(t, side="right") - 1]

    def normals(self, t, position, velocity, v_relative, sunward):
        pole = self._rotation(t)[2]
        orbital_normal = np.cross(position, velocity)
        normal_norm = np.linalg.norm(orbital_normal)
        speed = np.linalg.norm(v_relative)
        if normal_norm == 0 or speed == 0:
            raise ValueError("The Sentinel-1A attitude needs a nondegenerate orbit and nonzero Earth-relative velocity.")
        orbital_normal /= normal_norm
        node = np.cross(pole, orbital_normal)
        phase = atan2(np.dot(position, np.cross(orbital_normal, node)), np.dot(position, node))
        delta_height = np.dot(self._height_amplitudes, np.sin(self._harmonics * phase + self._height_phases))
        roll = 0.513999 - 9.878564e-7 * (707714.8 - 711700.0 + delta_height)

        along = v_relative / speed
        geodetic_up = position + 0.0060611 * np.dot(position, pole) * pole
        right = np.cross(along, geodetic_up)
        right /= np.linalg.norm(right)
        down = np.cross(along, right)
        body_y = cos(roll) * right - sin(roll) * down
        body_z = sin(roll) * right + cos(roll) * down
        wing = sunward - np.dot(sunward, along) * along
        wing_norm = np.linalg.norm(wing)
        wing = wing / wing_norm if wing_norm > 1e-12 else -body_y
        return np.array([along, -along, body_y, -body_y, body_z, -body_z, wing, -wing])

    def drag_area(self, normals, flow_direction):
        return np.dot(self._areas, np.maximum(normals @ flow_direction, 0.0))

    def radiation_area_vector(self, normals, sunward):
        incidence = np.maximum(normals @ sunward, 0.0)
        intercepted = self._areas * incidence
        # Absorption and diffuse reflection transfer incident photon momentum.
        axial = np.dot(intercepted, 1.0 - self._specular)
        recoil = (2 * intercepted * (self._specular * incidence + self._diffuse / 3)) @ normals
        return -axial * sunward - recoil


@dataclass(frozen=True)
class SurfaceModels:
    atmosphere: MSISAtmosphere | None
    spacecraft: Sentinel1ASurfaces | None


DEFAULT_SURFACE_MODELS = SurfaceModels(None, None)


def build_surface_models(config, duration_seconds, earth_gravity):
    """Build only the force options used by the configured propagation."""
    flags = config["perturbations"]
    use_msis = flags["drag"] and config["atmosphere_model"] == "nrlmsis2"
    use_surfaces = (flags["drag"] or flags["SRP"]) and config["spacecraft_model"] == "sentinel1a"
    atmosphere_path = config["space_weather_csv"] if use_msis else ""
    mass_path = config["sentinel1a_mass_history"] if use_surfaces else ""
    if not atmosphere_path and not mass_path:
        return DEFAULT_SURFACE_MODELS

    epoch = config["epoch_utc"]
    rotation = earth_gravity.rotation if earth_gravity is not None else EGM2008Gravity.earth_rotation(
        epoch, duration_seconds,
    )
    atmosphere = MSISAtmosphere(atmosphere_path, epoch, duration_seconds, rotation) if atmosphere_path else None
    spacecraft = Sentinel1ASurfaces(mass_path, epoch, rotation) if mass_path else None
    return SurfaceModels(atmosphere, spacecraft)
