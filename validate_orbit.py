"""Compare the simulator with a Sentinel-1A precise orbit file."""

import argparse
from datetime import timezone
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from earth_gravity import EGM2008Gravity
from orbit_config import GRAVITY_MODELS, ZONAL_TERMS, epoch_offset_days, load_config
from orbit_environment import build_surface_models
from two_body_problem import propagate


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
    import astropy.units as u
    from astropy.coordinates import CartesianDifferential, CartesianRepresentation, GCRS, ITRS
    from astropy.time import Time
    from astropy.utils import iers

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
    return times, elapsed, positions, velocities


def compare_reference(path, hours, gravity_model=None, *, config_path=None):
    """Propagate from the first observed state and compare at later reference epochs."""
    if gravity_model is not None and gravity_model not in GRAVITY_MODELS:
        raise ValueError(f"Unknown gravity model: {gravity_model}")
    if gravity_model is not None and config_path is not None:
        raise ValueError("Choose either a configuration file or a gravity model override.")
    times, elapsed, positions, velocities = load_reference(path, hours)
    count = len(elapsed)
    initial = np.concatenate((positions[0], velocities[0]))
    epoch = times[0].to_datetime(timezone=timezone.utc)
    config = load_config(config_path, epoch)
    if gravity_model is None:
        gravity_model = config["gravity_model"]
    earth_gravity = EGM2008Gravity(epoch, elapsed[-1]) if gravity_model == "egm2008" else None
    flags = config["perturbations"]
    models = build_surface_models(config, elapsed[-1], earth_gravity)
    solution = propagate(
        initial, elapsed[-1], config["spacecraft"], flags,
        epoch_offset_days(epoch, elapsed[-1]), **config["solver"], earth_gravity=earth_gravity,
        surface_models=models,
    )
    # Exclude the initial state, since it is shared by the model and reference.
    predicted = solution.sol(elapsed[1:]).T
    position_error = np.linalg.norm(predicted[:, :3] - positions[1:], axis=1)
    velocity_error = np.linalg.norm(predicted[:, 3:] - velocities[1:], axis=1)

    print(f"Reference: {Path(path).name}")
    zonal = ", ".join(term for term in ZONAL_TERMS if flags[term])
    gravity_label = "EGM2008 degree/order 20" if earth_gravity is not None else zonal or "Central only"
    print(f"Gravity model: {gravity_label}")
    if config_path is not None:
        drag = config["atmosphere_model"] if flags["drag"] else "off"
        print(f"Drag: {drag} | SRP: {'on' if flags['SRP'] else 'off'} | Spacecraft: {config['spacecraft_model']}")
    print(f"Start UTC: {times[0].isot}   End UTC: {times[-1].isot}")
    print(f"Compared duration: {elapsed[-1] / 3600:.6f} h")
    print(f"Compared samples: {count - 1:,} (excluding the initial state)")
    print(f"3D position RMSE: {np.sqrt(np.mean(position_error**2)):.3f} m")
    print(f"Maximum 3D position error: {position_error.max():.3f} m")
    print(f"Final 3D position error: {position_error[-1]:.3f} m")
    print(f"3D velocity RMSE: {np.sqrt(np.mean(velocity_error**2)):.6f} m/s")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poeorb", type=Path, help="Local Sentinel-1A AUX_POEORB .EOF file.")
    parser.add_argument("--hours", type=float, default=24.0, help="Comparison span from the first state (default 24).")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--gravity-model", choices=GRAVITY_MODELS,
                        help="Use the baseline with the specified gravity model (default: egm2008).")
    models.add_argument("--config", type=Path, help="Use the force and solver settings in a JSON configuration.")
    args = parser.parse_args()
    try:
        compare_reference(args.poeorb, args.hours, args.gravity_model, config_path=args.config)
    except ImportError as exc:
        parser.exit(1, f"Reference comparison requires its configured dependencies. {exc}\n")
    except (OSError, ValueError, RuntimeError, ET.ParseError) as exc:
        parser.exit(1, f"Reference comparison error: {exc}\n")


if __name__ == "__main__":
    cli()
