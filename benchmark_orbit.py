"""Compare four orbit-force configurations on independent Sentinel-1A arcs."""

import argparse
import csv
from datetime import timezone
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from earth_gravity import EGM2008Gravity
from orbit_config import epoch_offset_days, load_config
from orbit_environment import MSISAtmosphere, Sentinel1ASurfaces, SurfaceModels
from two_body_problem import propagate
from validate_orbit import load_reference


CASES = ("baseline", "msis", "spacecraft", "combined")


def benchmark_arc(path, windows, weather_path, mass_path):
    """Use identical measured initial states and output epochs in all four cases."""
    times, elapsed, positions, velocities = load_reference(path, max(windows))
    epoch = times[0].to_datetime(timezone=timezone.utc)
    elapsed_end = elapsed[-1]
    config = load_config(epoch_utc=epoch)
    gravity = EGM2008Gravity(epoch, elapsed_end)
    atmosphere = MSISAtmosphere(weather_path, epoch, elapsed_end, gravity.rotation)
    spacecraft = Sentinel1ASurfaces(mass_path, epoch, gravity.rotation)
    surface_models = (
        SurfaceModels(None, None), SurfaceModels(atmosphere, None),
        SurfaceModels(None, spacecraft), SurfaceModels(atmosphere, spacecraft),
    )
    initial = np.concatenate((positions[0], velocities[0]))
    radial = positions[1:] / np.linalg.norm(positions[1:], axis=1)[:, None]
    normal = np.cross(positions[1:], velocities[1:])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    along = np.cross(normal, radial)
    axes = np.stack((radial, along, normal), axis=1)
    epoch_days = epoch_offset_days(epoch, elapsed_end)

    for label, model in zip(CASES, surface_models, strict=True):
        prediction = propagate(
            initial, elapsed_end, config["spacecraft"], config["perturbations"], epoch_days,
            **config["solver"], earth_gravity=gravity, surface_models=model,
        ).sol(elapsed[1:]).T
        residual = prediction[:, :3] - positions[1:]
        error = np.linalg.norm(residual, axis=1)
        rtn = np.einsum("nij,nj->ni", axes, residual)
        velocity_error = np.linalg.norm(prediction[:, 3:] - velocities[1:], axis=1)
        for hours in windows:
            samples = np.searchsorted(elapsed[1:], hours * 3600 + 1e-6, side="right")
            if samples == 0:
                raise ValueError(f"{path} has no reference samples within {hours:g} h.")
            rmse_r, rmse_t, rmse_n = np.sqrt(np.mean(rtn[:samples]**2, axis=0))
            yield {
                "reference": Path(path).name, "start_utc": times[0].isot, "hours": hours,
                "case": label, "samples": samples, "position_rmse_m": np.sqrt(np.mean(error[:samples]**2)),
                "radial_rmse_m": rmse_r, "along_rmse_m": rmse_t, "normal_rmse_m": rmse_n,
                "max_position_error_m": error[:samples].max(), "final_position_error_m": error[samples - 1],
                "velocity_rmse_m_s": np.sqrt(np.mean(velocity_error[:samples]**2)),
            }


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", nargs="+", type=Path, help="Local Sentinel-1A AUX_POEORB files.")
    parser.add_argument("--space-weather", type=Path, required=True, help="Local CelesTrak SW-All CSV.")
    parser.add_argument("--mass-history", type=Path, required=True, help="Local CPOD Sentinel-1A mass-history file.")
    parser.add_argument("--windows", nargs="+", type=float, default=[1, 6, 24], help="Spans in hours.")
    parser.add_argument("--csv", type=Path, help="Optional detailed benchmark output.")
    args = parser.parse_args()
    windows = sorted(set(args.windows))
    if any(not isfinite(hours) or hours <= 0 for hours in windows):
        parser.error("--windows requires positive, finite spans.")

    rows = []
    print("Start UTC                Case           Hours    RMS-3D     RMS-R     RMS-T     RMS-N  (m)", flush=True)
    try:
        for path in args.references:
            for row in benchmark_arc(path, windows, args.space_weather, args.mass_history):
                rows.append(row)
                print(
                    f"{row['start_utc']}  {row['case']:<12} {row['hours']:>6g} "
                    f"{row['position_rmse_m']:>9.3f} {row['radial_rmse_m']:>9.3f} "
                    f"{row['along_rmse_m']:>9.3f} {row['normal_rmse_m']:>9.3f}",
                    flush=True,
                )
        if args.csv:
            with args.csv.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    except (ImportError, OSError, ValueError, RuntimeError, ET.ParseError) as exc:
        parser.exit(1, f"Benchmark error: {exc}\n")

    print("\nMedian of per-arc 3D position RMSE (m)")
    print(f"{'Hours':>7}" + "".join(f"{case:>13}" for case in CASES))
    for hours in windows:
        medians = [
            np.median([row["position_rmse_m"] for row in rows if row["hours"] == hours and row["case"] == case])
            for case in CASES
        ]
        print(f"{hours:>7g}" + "".join(f"{median:>13.3f}" for median in medians))


if __name__ == "__main__":
    cli()
