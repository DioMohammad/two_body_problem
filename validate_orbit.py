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
from orbit_reference import error_metrics, load_reference, read_poeorb, reference_errors
from orbit_report import print_table
from two_body_problem import propagate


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
    errors = reference_errors(solution, elapsed, positions, velocities)
    rms, last, maximum, velocity_rms = error_metrics(*errors)
    zonal = ", ".join(term for term in ZONAL_TERMS if flags[term])
    gravity_label = "EGM2008 degree/order 20" if earth_gravity is not None else zonal or "Central only"
    rows = [("Reference file", Path(path).name), ("Gravity model", gravity_label)]
    if config_path is not None:
        drag = config["atmosphere_model"] if flags["drag"] else "off"
        rows.extend((("Drag", drag), ("SRP", "On" if flags["SRP"] else "Off"),
                     ("Spacecraft", config["spacecraft_model"])))
    rows.extend((
        ("Start (UTC)", times[0].isot), ("Last sample (UTC)", times[-1].isot),
        ("Compared duration", f"{elapsed[-1] / 3600:.6f} h"),
        ("Samples after initialization", f"{count - 1:,}"),
        ("3D position RMSE", f"{rms:,.3f} m"),
        ("Final 3D position error", f"{last:,.3f} m"),
        ("Maximum 3D position error", f"{maximum:,.3f} m"),
        ("3D velocity RMSE", f"{velocity_rms:,.6f} m/s"),
    ))
    print_table("Reference comparison | Sentinel-1A AUX_POEORB", ("Metric", "Value"), rows)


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
