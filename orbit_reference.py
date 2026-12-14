"""Read and compare time-tagged Sentinel-1A precise orbit data."""

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


SECONDS_PER_HOUR = 3600.0
TIME_TOLERANCE = 1e-6
# AUX_POEORB is sampled every 10 seconds. A gap of 20 seconds misses a sample.
MAX_SAMPLE_INTERVAL = 15.0


def read_poeorb(path):
    """Read UTC epochs and SI state vectors in the product's Earth-fixed frame."""
    root = ET.parse(path).getroot()
    header = root.find("./Earth_Explorer_Header")
    if header is None or (
        header.findtext("./Fixed_Header/Mission") != "Sentinel-1A"
        or header.findtext("./Fixed_Header/File_Type") != "AUX_POEORB"
        or header.findtext("./Variable_Header/Ref_Frame") != "EARTH_FIXED"
        or header.findtext("./Variable_Header/Time_Reference") != "UTC"
    ):
        raise ValueError("Expected a Sentinel-1A AUX_POEORB file in the EARTH_FIXED frame with UTC epochs.")

    rows = root.findall("./Data_Block/List_of_OSVs/OSV")
    if len(rows) < 2:
        raise ValueError("The reference needs at least two orbit state vectors.")
    epochs, states = [], []
    columns = ("X", "Y", "Z", "VX", "VY", "VZ")
    units = ("m", "m", "m", "m/s", "m/s", "m/s")
    for row in rows:
        utc = row.findtext("UTC", default="")
        if not utc.startswith("UTC="):
            raise ValueError("Each orbit state vector needs a UTC timestamp.")
        epochs.append(utc.removeprefix("UTC="))
        fields = [row.find(column) for column in columns]
        if any(field is None or field.text is None or field.get("unit") != unit
               for field, unit in zip(fields, units)):
            raise ValueError("Expected all six state components in meters and meters per second.")
        states.append([float(field.text) for field in fields])
    states = np.array(states)
    if not np.all(np.isfinite(states)):
        raise ValueError("Reference position and velocity must be finite.")
    return epochs, states


def load_reference(path, hours):
    """Return reference epochs, elapsed seconds, and inertial SI states."""
    from astropy.time import Time

    if not isfinite(hours) or hours <= 0:
        raise ValueError("--hours must be positive and finite.")
    utc, states = read_poeorb(path)
    times = Time(utc, format="isot", scale="utc")
    elapsed = (times - times[0]).to_value("sec")
    if not np.all(np.diff(elapsed) > 0):
        raise ValueError("Reference epochs must be strictly increasing.")
    limit = hours * 3600.0
    if limit > elapsed[-1] + 1e-6:
        raise ValueError(f"Requested span exceeds {elapsed[-1] / 3600:.3f} hours of reference data.")
    count = np.searchsorted(elapsed, limit + 1e-6, side="right")
    if count < 2:
        raise ValueError("Requested span contains fewer than two reference epochs.")
    times, elapsed, states = times[:count], elapsed[:count], states[:count]

    positions, velocities = _inertial_states(times, states)
    return times, elapsed, positions, velocities


def _inertial_states(times, states):
    import astropy.units as u
    from astropy.coordinates import CartesianDifferential, CartesianRepresentation, GCRS, ITRS
    from astropy.utils import iers

    fixed = ITRS(
        CartesianRepresentation(
            states[:, :3].T * u.m,
            differentials=CartesianDifferential(states[:, 3:].T * u.m / u.s),
        ),
        obstime=times,
    )
    # Use the packaged Earth orientation tables so the comparison is repeatable offline.
    with iers.conf.set_temp("auto_download", False):
        inertial = fixed.transform_to(GCRS(obstime=times))
    positions = inertial.cartesian.xyz.to_value(u.m).T
    velocities = inertial.velocity.d_xyz.to_value(u.m / u.s).T
    return positions, velocities


@dataclass(frozen=True)
class ReferenceArc:
    epoch: datetime
    available_seconds: float
    file_count: int
    elapsed: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray


def load_reference_arc(paths, duration_seconds, start_utc=None):
    """Join overlapping orbit files and transform the contiguous comparison samples."""
    from astropy.time import Time

    files = set()
    for item in paths:
        path = Path(item)
        if path.is_dir():
            contents = {entry.resolve() for entry in path.iterdir()
                        if entry.is_file() and entry.suffix.lower() == ".eof"}
            if not contents:
                raise ValueError(f"No .EOF orbit files in {path}.")
            files.update(contents)
        else:
            files.add(path.resolve())

    if not files:
        raise ValueError("Provide at least one Sentinel-1A AUX_POEORB file.")
    arcs = []
    for path in sorted(files):
        utc, states = read_poeorb(path)
        time = Time(utc, format="isot", scale="utc")
        if np.any(np.diff((time - time[0]).to_value("sec")) <= 0):
            raise ValueError(f"Reference epochs must be strictly increasing in {path.name}.")
        arcs.append((time, states))
    arcs.sort(key=lambda arc: (arc[0].jd1[0], arc[0].jd2[0]))

    jd1 = np.concatenate([time.jd1 for time, _ in arcs])
    jd2 = np.concatenate([time.jd2 for time, _ in arcs])
    states = np.concatenate([state for _, state in arcs])
    order = np.lexsort((jd2, jd1))
    ordered_jd1, ordered_jd2 = jd1[order], jd2[order]
    unique = np.r_[True, (np.diff(ordered_jd1) != 0) | (np.diff(ordered_jd2) != 0)]
    indices = order[unique]
    times = Time(jd1[indices], jd2[indices], format="jd", scale="utc")

    if start_utc is not None:
        offset = (times - Time(start_utc)).to_value("sec")
        first = np.searchsorted(offset, -TIME_TOLERANCE)
        if first == len(times) or abs(offset[first]) > TIME_TOLERANCE:
            raise ValueError("reference.start_utc must match a sample timestamp in the orbit data.")
        times, indices = times[first:], indices[first:]

    elapsed = (times - times[0]).to_value("sec")
    gaps = np.flatnonzero(np.diff(elapsed) > MAX_SAMPLE_INTERVAL)
    last = gaps[0] if gaps.size else len(elapsed) - 1
    available_seconds = float(elapsed[last])
    count = min(last + 1, np.searchsorted(elapsed, duration_seconds + TIME_TOLERANCE, side="right"))
    positions, velocities = _inertial_states(times[:count], states[indices[:count]])
    return ReferenceArc(times[0].to_datetime(timezone=timezone.utc), available_seconds,
                        len(files), elapsed[:count], positions, velocities)


def reference_errors(solution, elapsed, positions, velocities):
    """Return three-dimensional errors, excluding the shared initial sample."""
    predicted = solution.sol(elapsed[1:]).T
    return (np.linalg.norm(predicted[:, :3] - positions[1:], axis=1),
            np.linalg.norm(predicted[:, 3:] - velocities[1:], axis=1))


def error_metrics(position_error, velocity_error):
    """Return position RMSE, last and maximum error, and velocity RMSE."""
    return (np.sqrt(np.mean(position_error**2)), position_error[-1], position_error.max(),
            np.sqrt(np.mean(velocity_error**2)))
