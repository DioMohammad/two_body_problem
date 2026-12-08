# Two-Body Orbit Simulator

A Python simulator for a spacecraft in low Earth orbit. It integrates the Cartesian state for a nominal Sentinel-1A-like orbit in the fixed J2000 equatorial frame.

## Run locally

Use Python 3 with NumPy, SciPy, Matplotlib, and Astropy.

```bash
git clone https://github.com/DioMohammad/two_body_problem.git
cd two_body_problem
```

**Linux and macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy matplotlib astropy
.venv/bin/python two_body_problem.py
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy matplotlib astropy
.\.venv\Scripts\python.exe two_body_problem.py
```

The default run prints a 7-day comparison of zonal perturbations and the configured full model, then continues with full-model propagation for 30 days. It writes and displays `sentinel1a_orbit_v2.0.7.png`, which includes a 3D trajectory and time histories of altitude, speed, orbital elements, and specific energy. The terminal report includes the initial and final orbital states and the fraction of time with modeled illumination below 50%. It also compares time averages over the first and last complete revolutions. The energy budget accounts for drag, solar radiation pressure, and work associated with the rotating gravity field when EGM2008 is selected.

## Orbit and force model

- The default `egm2008` field uses all spherical harmonic terms through degree and order 20. The propagator uses IERS Earth orientation to evaluate gravitational acceleration in the terrestrial frame and rotate it back to the inertial frame. The coefficient subset is bundled with its source. [ICGEM gravity model catalog](https://icgem.gfz.de/tom_longtime)
- The `zonal` option uses central gravity and selected zonal harmonics `J2` through `J6`.
- Atmospheric drag relative to a co-rotating atmosphere. The modified Harris–Priester density model uses a table for mean solar activity over 100–1,000 km. [Harris–Priester reference](https://test.orekit.org/site-orekit-7.1/jacoco/org.orekit.forces.drag/HarrisPriester.java.html)
- Distance-dependent solar radiation pressure with a conical shadow model. The Sun vector uses the JPL Earth–Moon barycenter approximation in J2000. [JPL solar position model](https://ssd.jpl.nasa.gov/planets/approx_pos.html)
- Adaptive integration with SciPy's DOP853 solver.

The default initial semimajor axis is 7,071.137 km, the eccentricity is 0.0001, and the inclination is 98.18°. The default epoch is 20 March 2026 at 12:00 UTC. Orbital elements in the report are osculating and include short-period variations.

The phase plot displays `ω + ν`, with `ν` denoting true anomaly for eccentric orbits. For circular inclined orbits, `ω` is set to zero and the phase is measured from the ascending node. For equatorial orbits, `Ω` is set to zero and the phase is measured from inertial `+X` in the direction of motion.

## Configuration

The simulator uses built-in defaults when run with no arguments. Save a partial configuration as `orbit.json` to override individual settings.

```json
{
  "epoch_utc": "2026-03-20T12:00:00Z",
  "duration_days": 1,
  "isolation_days": 0,
  "gravity_model": "egm2008",
  "orbit": { "inclination_deg": 98.18 },
  "spacecraft": { "m": 2300 },
  "perturbations": { "drag": false },
  "solver": { "rtol": 1e-12, "atol": 1e-14 }
}
```

Use the virtual environment's Python interpreter for these commands.

```bash
python two_body_problem.py --config orbit.json --no-plot
```

| Setting | What it controls |
| --- | --- |
| `epoch_utc` | Start date and time in ISO 8601 with a UTC offset |
| `duration_days`, `isolation_days` | Main run and force-isolation durations. Set `isolation_days` to `0` to skip isolation runs. |
| `orbit` | `semi_major_axis_km`, `eccentricity`, `inclination_deg`, `raan_deg`, `argument_of_perigee_deg`, and `true_anomaly_deg` |
| `spacecraft` | Mass `m` in kg, areas `A_drag` and `A_SRP` in m², coefficients `C_D` and `C_R`, and reference pressure `P_SRP` at 1 AU in N/m² |
| `gravity_model` | `egm2008` for the rotating degree/order 20 field, or `zonal` for the J2–J6 field |
| `perturbations` | Boolean switches for `drag` and `SRP`. The zonal model also supports individual `J2` through `J6` switches. |
| `solver` | Relative tolerance `rtol` and absolute tolerance `atol` for DOP853 |

Existing JSON files that specify individual zonal switches select `zonal` if `gravity_model` is omitted. EGM2008 uses the bundled Astropy IERS data offline and requires those data to cover the run's dates. Update `astropy-iers-data` for newer covered dates.

Invalid settings and failed or partial propagation runs produce an error and a nonzero exit status. The final report and plot require a complete trajectory.

## Reference comparison

Save the example precise orbit file as `sentinel1a-reference.EOF` in the repository directory. [Sentinel-1A AUX_POEORB file](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20230821T080724_V20230731T225942_20230802T005942.EOF)

```bash
python validate_orbit.py sentinel1a-reference.EOF --hours 24
```

The comparison converts the file's Earth-fixed position and velocity to GCRS with Astropy and its packaged IERS tables. It uses those axes as the simulator's J2000-aligned frame, initializes from the first observed state, then compares predictions with later observations at the same epochs. [Copernicus orbit product documentation](https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel1.html)

The example begins at 2023-07-31 22:59:42 UTC. Both models start from the same reference state and use the same sample epochs.

| Gravity model | Duration | Reference samples after initialization | 3D position RMSE | Maximum 3D position error | Final 3D position error |
| --- | --- | ---: | ---: | ---: | ---: |
| Zonal J2–J6 | 1 hour | 360 | 100.016 m | 221.034 m | 221.034 m |
| EGM2008 degree/order 20 | 1 hour | 360 | 3.299 m | 4.759 m | 3.939 m |
| Zonal J2–J6 | 24 hours | 8,640 | 1,477.792 m | 3,292.289 m | 3,170.592 m |
| EGM2008 degree/order 20 | 24 hours | 8,640 | 231.978 m | 480.658 m | 479.720 m |

To reproduce the zonal baseline, add `--gravity-model zonal` to the comparison command.

## Version history

| Version | Changes |
| --- | --- |
| [2.0.0](https://github.com/DioMohammad/two_body_problem/commit/6ac09dbe42716d0f3f7f2882c32bece4af4f06cc) | Imported the original release as the baseline for the nominal Sentinel-1A simulation. |
| [2.0.1](https://github.com/DioMohammad/two_body_problem/commit/8b4606efc6f1b5750949d7cc8a4959f22219d3af) | Corrected the direction of the `J3`, `J5`, and `J6` accelerations and solar radiation pressure. |
| [2.0.2](https://github.com/DioMohammad/two_body_problem/commit/e963d854e76429129e347ea1261074de8ef14834) | Restricted shadow crossings to the night side and calculated eclipse fraction from elapsed time. |
| [2.0.3](https://github.com/DioMohammad/two_body_problem/commit/77b269c599b88e5f9935a47d2ad7fd018abb9a8b) | Corrected the Harris–Priester atmosphere and added an epoch-based J2000 Sun model with distance-dependent radiation pressure. |
| [2.0.4](https://github.com/DioMohammad/two_body_problem/commit/f9277b6a2071f0df1961f0a2603639be1862495d) | Compared complete-orbit averages and reported the separate work of drag and solar radiation pressure. |
| [2.0.5](https://github.com/DioMohammad/two_body_problem/commit/dc8423550b6672d81e6b35a3adf7fbf0bab32748) | Preserved orbital phase for circular and equatorial states and corrected the phase plot label. |
| [2.0.6](https://github.com/DioMohammad/two_body_problem/commit/f29004bfec1f1c0e53752193b105c578afe319eb) | Added validated JSON configuration, stopped on failed propagation, and compared the simulator with a precise Sentinel-1A orbit. |
| [2.0.7](https://github.com/DioMohammad/two_body_problem/commit/3f0b44cffe78b4416d485e0380f46af77d49a972) | Added rotating EGM2008 gravity through degree and order 20 and compared its predictions with the zonal baseline. |

## License

GNU General Public License, version 3. See [LICENSE](LICENSE).
