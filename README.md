# Two-Body Orbit Simulator · v2.0.7

A Python simulator that predicts a spacecraft's 3D position and velocity in low Earth orbit from its initial orbital elements and a UTC start time. The default example propagates a nearly circular, Sentinel-1A-like orbit at about 693 km altitude for 30 days. It produces a diagnostic report and `sentinel1a_orbit_v2.0.7.png`, showing the trajectory, altitude, speed, orbital elements, and specific energy over time.

## How it works

The code converts the initial orbital elements into Cartesian position and velocity in an Earth-centered inertial frame. SciPy's adaptive, eighth-order DOP853 solver advances the state using the current velocity and the sum of the accelerations below.

| Effect | Model |
| --- | --- |
| Earth gravity | The default EGM2008 field includes spherical harmonics through degree and order 20. The code uses IERS Earth orientation to evaluate gravity in the rotating Earth-fixed frame and transform the result back to the inertial frame. A simpler J2–J6 zonal model is also available. |
| Atmospheric drag | The modified Harris–Priester model estimates density for mean solar activity. Drag uses velocity relative to a co-rotating atmosphere. |
| Solar radiation pressure | Pressure varies with distance from the Sun. A conical Earth shadow model reduces illumination in penumbra and sets it to zero in umbra. |

The report includes time spent below 50% illumination, changes in orbital averages, and an energy budget. By default, a separate 7-day analysis pairs J2 with individual perturbations to show how each affects the orbit.

## Measured accuracy

The validator initializes the simulation from the first state in a Sentinel-1A precise orbit file (AUX_POEORB). It transforms the reference states from Earth-fixed to inertial coordinates and compares the predicted position and velocity at later reference times. The default EGM2008 model gave these results for the arc starting on 31 July 2023 at 22:59:42 UTC.

| Time span | 3D position RMSE | Maximum position error | Final position error | 3D velocity RMSE |
| --- | ---: | ---: | ---: | ---: |
| 1 hour | 3.299 m | 4.759 m | 3.939 m | 0.002753 m/s |
| 24 hours | 231.978 m | 480.658 m | 479.720 m | 0.245975 m/s |

RMSE measures the typical magnitude of the 3D position difference over the comparison span. These values apply to this reference arc. The force model uses fixed spacecraft properties, a mean-activity atmosphere, and Earth gravity truncated at degree and order 20.

## Run locally

From the repository directory, use Python 3 to install the dependencies and run the simulator.

```bash
python -m pip install numpy scipy matplotlib astropy
python two_body_problem.py
```

Pass `--config orbit.json` to change the epoch, duration, orbital elements, spacecraft properties, or force settings. Pass `--no-plot` for terminal output only.

To reproduce the accuracy results, save the [Sentinel-1A AUX_POEORB reference file](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20230821T080724_V20230731T225942_20230802T005942.EOF) as `sentinel1a-reference.EOF`.

```bash
python validate_orbit.py sentinel1a-reference.EOF --hours 1
python validate_orbit.py sentinel1a-reference.EOF --hours 24
```

## License

GNU General Public License, version 3. See [LICENSE](LICENSE).
