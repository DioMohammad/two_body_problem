"""Configuration loading and validation for the orbit simulator."""

from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from sys import float_info


SECONDS_PER_DAY = 86400.0
J2000_REFERENCE = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
DEFAULT_EPOCH_UTC = datetime(2026, 3, 20, 12, tzinfo=timezone.utc)
GRAVITY_MODELS = ("egm2008", "zonal")
DEFAULT_GRAVITY_MODEL = "egm2008"
ATMOSPHERE_MODELS = ("harris_priester", "nrlmsis2")
SPACECRAFT_MODELS = ("constant", "sentinel1a")
ZONAL_TERMS = ("J2", "J3", "J4", "J5", "J6")

_DEFAULT_CONFIG = {
    "epoch_utc": DEFAULT_EPOCH_UTC.isoformat(),
    "duration_days": 30.0,
    "isolation_days": 0.0,
    "gravity_model": DEFAULT_GRAVITY_MODEL,
    "atmosphere_model": "harris_priester",
    "spacecraft_model": "constant",
    "space_weather_csv": "",
    "sentinel1a_mass_history": "",
    "orbit": {
        "semi_major_axis_km": 7071.137,
        "eccentricity": 0.0001,
        "inclination_deg": 98.18,
        "raan_deg": 0.0,
        "argument_of_perigee_deg": 0.0,
        "true_anomaly_deg": 0.0,
    },
    "spacecraft": {
        "m": 2300.0,
        "A_drag": 30.0,
        "C_D": 2.2,
        "A_SRP": 30.0,
        "C_R": 1.3,
        "P_SRP": 4.56e-6,
    },
    "perturbations": dict.fromkeys((*ZONAL_TERMS, "drag", "SRP"), True),
    "solver": {"rtol": 1e-12, "atol": 1e-14},
    "reference": {"paths": [], "start_utc": "", "hours": [1, 24, 720]},
    "output": {
        "save_plot": True,
        "show_plot": True,
        "plot_path": "sentinel1a_orbit_v2.0.9.png",
        "energy_budget": False,
    },
}


def _is_finite_number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def _merge_config(defaults, overrides, prefix=""):
    if not isinstance(overrides, dict):
        raise ValueError(f"{prefix or 'Configuration'} must be a JSON object.")
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(prefix + key for key in sorted(unknown))}")

    merged = {}
    for key, default in defaults.items():
        name = prefix + key
        value = overrides.get(key, {} if isinstance(default, dict) else default)
        if isinstance(default, dict):
            value = _merge_config(default, value, name + ".")
        elif type(default) is float:
            if not _is_finite_number(value):
                raise ValueError(f"{name} must be a finite JSON number.")
        elif type(value) is not type(default):
            raise ValueError(f"{name} must be a {type(default).__name__}.")
        merged[key] = value
    return merged


def epoch_offset_days(epoch, duration_seconds):
    """Validate a UTC epoch and the run's coverage in the JPL Sun model."""
    if not isinstance(epoch, datetime) or epoch.utcoffset() is None:
        raise ValueError("epoch_utc needs an ISO 8601 date-time with a UTC offset.")
    epoch = epoch.astimezone(timezone.utc)
    first = datetime(1800, 1, 1, tzinfo=timezone.utc)
    last = datetime(2051, 1, 1, tzinfo=timezone.utc)
    if not isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("The simulation duration must be positive and finite.")
    if not first <= epoch < last or duration_seconds >= (last - epoch).total_seconds():
        raise ValueError("The simulation interval must lie within the Sun model's 1800–2050 range.")
    return (epoch - J2000_REFERENCE).total_seconds() / SECONDS_PER_DAY


def load_config(path=None, epoch_utc=None):
    """Merge a partial JSON configuration with the built-in scenario."""
    overrides = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8"))
    config = _merge_config(_DEFAULT_CONFIG, overrides)
    if path is not None:
        for key in ("space_weather_csv", "sentinel1a_mass_history"):
            if config[key]:
                config[key] = str(Path(path).resolve().parent / config[key])
    reference = config["reference"]
    if any(not isinstance(item, str) or not item.strip() for item in reference["paths"]):
        raise ValueError("reference.paths must contain nonempty paths to .EOF files or directories.")
    hours = reference["hours"]
    if not hours or any(not _is_finite_number(hour) or hour <= 0 for hour in hours):
        raise ValueError("reference.hours must contain positive, finite numbers.")
    reference["hours"] = sorted(set(hours))
    if path is not None:
        reference["paths"] = [Path(path).resolve().parent / item for item in reference["paths"]]
    reference["start_utc"] = parse_utc(reference["start_utc"], "reference.start_utc") if reference["start_utc"] else None
    if "gravity_model" not in overrides and set(ZONAL_TERMS).intersection(overrides.get("perturbations", {})):
        config["gravity_model"] = "zonal"
    if "atmosphere_model" not in overrides and config["space_weather_csv"]:
        config["atmosphere_model"] = "nrlmsis2"
    if "spacecraft_model" not in overrides and config["sentinel1a_mass_history"]:
        config["spacecraft_model"] = "sentinel1a"

    for key, choices in (
        ("gravity_model", GRAVITY_MODELS),
        ("atmosphere_model", ATMOSPHERE_MODELS),
        ("spacecraft_model", SPACECRAFT_MODELS),
    ):
        if config[key] not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}.")

    flags = config["perturbations"]
    if config["gravity_model"] == "egm2008" and not all(flags[key] for key in ZONAL_TERMS):
        raise ValueError('Set gravity_model to "zonal" to change individual J2–J6 switches.')
    if flags["drag"] and config["atmosphere_model"] == "nrlmsis2" and not config["space_weather_csv"]:
        raise ValueError("NRLMSIS 2.0 with drag enabled requires space_weather_csv.")
    if (flags["drag"] or flags["SRP"]) and config["spacecraft_model"] == "sentinel1a":
        if not config["sentinel1a_mass_history"]:
            raise ValueError("The Sentinel-1A surface model requires sentinel1a_mass_history.")
    if config["output"]["save_plot"] and not config["output"]["plot_path"].strip():
        raise ValueError("output.plot_path must name a file when output.save_plot is true.")
    if epoch_utc is None:
        epoch_utc = parse_utc(config["epoch_utc"], "epoch_utc")

    duration = config["duration_days"]
    isolation = config["isolation_days"]
    if duration <= 0 or isolation < 0:
        raise ValueError("duration_days must be positive and isolation_days must be nonnegative.")
    epoch_offset_days(epoch_utc, max(duration, isolation) * SECONDS_PER_DAY)
    config["epoch_utc"] = epoch_utc.astimezone(timezone.utc)

    orbit = config["orbit"]
    if orbit["semi_major_axis_km"] <= 0 or not 0 <= orbit["eccentricity"] < 1:
        raise ValueError("A bound orbit needs semi_major_axis_km > 0 and 0 <= eccentricity < 1.")
    if not 0 <= orbit["inclination_deg"] <= 180:
        raise ValueError("inclination_deg must be between 0 and 180.")

    spacecraft = config["spacecraft"]
    if spacecraft["m"] <= 0:
        raise ValueError("spacecraft.m must be positive.")
    if any(value < 0 for key, value in spacecraft.items() if key != "m"):
        raise ValueError("Spacecraft areas, force coefficients, and reference pressure must be nonnegative.")

    solver = config["solver"]
    if not 100 * float_info.epsilon <= solver["rtol"] < 1 or solver["atol"] <= 0:
        raise ValueError("Use 100 × machine epsilon <= solver.rtol < 1 and solver.atol > 0.")
    return config


def parse_utc(value, setting):
    """Parse a timezone-qualified ISO date-time."""
    try:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{setting} needs an ISO 8601 date-time with a UTC offset.") from exc
    if instant.utcoffset() is None:
        raise ValueError(f"{setting} needs an ISO 8601 date-time with a UTC offset.")
    return instant.astimezone(timezone.utc)
