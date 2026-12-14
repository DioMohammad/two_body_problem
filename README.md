# Two-Body Orbit Simulator · v2.0.10

A Python simulator for predicting a spacecraft's 3D position and velocity in Earth orbit. It converts initial orbital elements into an inertial Cartesian state and integrates it with SciPy's adaptive DOP853 solver. The default example is a nearly circular, Sentinel-1A-like orbit. The terminal summarizes the forces, orbital changes and eclipse fraction.

## Force models

| Effect | Available models |
| --- | --- |
| Earth gravity | Rotating EGM2008 through degree and order 20, or a J2–J6 zonal model. |
| Atmospheric drag | The default Harris–Priester atmosphere or NRLMSIS 2.0 using geodetic position and a local CelesTrak space-weather CSV. The MSIS inputs include previous-day observed F10.7, the centered 81-day mean, daily Ap, and current and recent 3-hour Ap. |
| Spacecraft surfaces | The default constant mass and areas or the Sentinel-1A box and solar-wing model. The latter uses CPOD mass history, six body faces, two solar-wing sides, nominal zero-Doppler roll steering and single-axis Sun tracking. The drag coefficient defaults to 2.2. |
| Solar radiation pressure | Distance-dependent pressure with a conical eclipse model. The Sentinel-1A surface model uses the CPOD visible specular and diffuse coefficients. |

The Sentinel-1A attitude is computed from its nominal pointing law. The optical model covers direct sunlight. Geometry, nominal attitude parameters and the mass source are documented in the [CPOD Sentinel-1 properties note](https://sentinels.copernicus.eu/documents/247904/3455957/Sentinel-1-properties-for-GPS-POD) and on the [Copernicus Sentinel-1 POD page](https://sentiwiki.copernicus.eu/web/s1-processing#S1Processing-Sentinel-1CopernicusPODService).

## Run locally

From the repository directory, use Python 3.13.

```bash
python -m pip install numpy scipy matplotlib astropy
python two_body_problem.py
```

## Configuration

Edit [orbit_settings.json](orbit_settings.json) to select the models, perturbations, initial orbit, spacecraft properties, solver tolerances and output. The simulator loads this file automatically. Use `--config orbit.json` to use another file. Partial configurations and the v2.0.8 data-path options remain supported.

| Setting | Options |
| --- | --- |
| `gravity_model` | `egm2008` or `zonal`. EGM2008 includes the zonal and nonzonal terms through degree and order 20. Use `zonal` for individual J2–J6 switches. Central gravity remains active when every perturbation is disabled. |
| `atmosphere_model` | `harris_priester` or `nrlmsis2`. NRLMSIS 2.0 with drag requires `pymsis` and `space_weather_csv`. |
| `spacecraft_model` | `constant` or `sentinel1a`. The Sentinel-1A surface model uses `sentinel1a_mass_history` when drag or SRP is enabled. |
| `perturbations` | Boolean switches for `J2` through `J6`, `drag` and `SRP`. |
| `isolation_days` | Set a positive duration to compare the active perturbations. The default is zero. |
| `output` | Control `save_plot`, `show_plot`, `plot_path` and `energy_budget`. The default plot is `sentinel1a_orbit_v2.0.9.png`. Relative plot paths resolve from the working directory. Use `--no-plot` for terminal output only. |

This example enables J2 and drag. Save it as `j2_drag.json` and run `python two_body_problem.py --config j2_drag.json`.

```json
{
  "gravity_model": "zonal",
  "atmosphere_model": "harris_priester",
  "perturbations": {
    "J2": true,
    "J3": false,
    "J4": false,
    "J5": false,
    "J6": false,
    "drag": true,
    "SRP": false
  }
}
```

For NRLMSIS 2.0 and the Sentinel-1A surfaces, install `pymsis` and set both model selectors and data paths. The two data paths are relative to the JSON file.

```json
{
  "epoch_utc": "2023-07-31T22:59:42Z",
  "duration_days": 1,
  "atmosphere_model": "nrlmsis2",
  "spacecraft_model": "sentinel1a",
  "space_weather_csv": "SW-All.csv",
  "sentinel1a_mass_history": "s1a.mhf"
}
```

```bash
python -m pip install pymsis
python two_body_problem.py --no-plot
```

Download [SW-All.csv](https://celestrak.org/SpaceData/SW-All.csv) and the Sentinel-1A mass-history file listed under **Satellite Parameters for POD**. Each simulation uses its local weather file. An operational forecast requires an as-issued weather dataset with suitable forecast inputs for the full horizon. [CelesTrak data definitions](https://celestrak.org/SpaceData/SpaceWx-format.php) · [Sentinel-1 POD files](https://sentiwiki.copernicus.eu/web/s1-processing#S1Processing-SatelliteParametersforPOD)

## Reference comparison

To include measured orbit errors in the simulator's terminal report, pass a Sentinel-1A AUX_POEORB file with `--reference`. [Download the one-day example file](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20230821T080724_V20230731T225942_20230802T005942.EOF)

```bash
python two_body_problem.py --reference sentinel1a-reference.EOF --no-plot
```

For regular use, add this block to your existing JSON file. `paths` accepts individual .EOF files or directories of .EOF files, relative to the configuration file. A folder of consecutive daily products can support a 30-day comparison.

```json
{
  "reference": {
    "paths": ["references"],
    "start_utc": "",
    "hours": [1, 24, 720]
  }
}
```

In reference mode, the simulator initializes from the first observed position and velocity. An optional `start_utc` selects a specific sample timestamp. The chosen forces and run duration come from your simulation configuration. Overlapping products are merged chronologically, keeping one state at each epoch. Errors are evaluated at the reference epochs after initialization. The table reports 3D position RMSE, last and maximum position error, and 3D velocity RMSE. A span beyond the run or beyond contiguous reference coverage is labeled accordingly. For a one-day run, set `duration_days` to `1`. Set it to at least `30` for the 720-hour row. The comparison includes the effects of any maneuvers present in the reference orbit.

`validate_orbit.py` compares one file against the baseline or against the force and solver settings supplied with `--config`. In either case it takes the start time, initial state and comparison samples from the reference file. `benchmark_orbit.py` compares the original force settings, MSIS alone, the spacecraft profile alone, and both together, using the same initial reference state, epochs, gravity and solver settings. It reports 3D position and velocity errors and radial, along-track and cross-track position RMSE. The initial reference state is excluded from all scores.

```bash
python validate_orbit.py sentinel1a-reference.EOF --hours 24
python validate_orbit.py sentinel1a-reference.EOF --hours 24 --config orbit_settings.json
python benchmark_orbit.py references/*.EOF --space-weather SW-All.csv --mass-history s1a.mhf --csv benchmark.csv
```

Each of the six arcs starts at 22:59:42 UTC. No scheduled maneuvers or GNSS gaps overlap the tested spans according to the CPOD Sentinel-1A outage file. The benchmarks use historical space-weather values and mass records without parameter fitting. The first arc is the previous README example. All files come from the [ASF Sentinel-1 AUX_POEORB archive](https://registry.opendata.aws/s1-orbits/).

| UTC start date | v2.0.7 24 h RMSE | Combined 24 h RMSE | Reference |
| --- | ---: | ---: | --- |
| 2023-07-31 | 231.98 m | 60.90 m | [EOF](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20230821T080724_V20230731T225942_20230802T005942.EOF) |
| 2023-08-04 | 242.38 m | 30.36 m | [EOF](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20230825T080653_V20230804T225942_20230806T005942.EOF) |
| 2023-08-13 | 282.33 m | 23.05 m | [EOF](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20230903T080644_V20230813T225942_20230815T005942.EOF) |
| 2023-09-18 | 160.18 m | 82.02 m | [EOF](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20231009T080646_V20230918T225942_20230920T005942.EOF) |
| 2023-11-05 | 94.53 m | 129.35 m | [EOF](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20231126T070751_V20231105T225942_20231107T005942.EOF) |
| 2024-05-11 | 159.09 m | 33.75 m | [EOF](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20240601T070816_V20240511T225942_20240513T005942.EOF) |

The following values are medians of the six per-arc 3D position RMSEs.

| Span | v2.0.7 baseline | MSIS only | Spacecraft only | Combined |
| --- | ---: | ---: | ---: | ---: |
| 1 h | 3.225 m | 3.249 m | 3.328 m | 3.336 m |
| 6 h | 13.110 m | 14.465 m | 12.293 m | 11.312 m |
| 24 h | 196.078 m | 132.979 m | 60.239 m | 47.325 m |

On the five additional arcs, the 24-hour median fell from 160.18 m to 33.75 m and improved in four of the five cases. The 1- and 6-hour medians on those arcs increased from 3.151 m to 3.255 m and from 8.040 m to 10.563 m, respectively. The 24-hour gain was predominantly along track.

Benchmark environment was Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, Astropy 8.0.3 and pymsis 0.13.0. The weather and mass files were retrieved on 2026-12-13. The benchmark uses Astropy's installed IERS tables.

## License

GNU General Public License, version 3. See [LICENSE](LICENSE).
