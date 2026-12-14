"""
Sentinel-1A LEO Orbit Simulation  —  v2.0.8
=============================================
Force models: EGM2008 degree/order 20 or J2–J6, atmospheric drag, and solar radiation pressure

v2.0.7: Added rotating EGM2008 gravity through degree and order 20.
v2.0.6: Added validated JSON settings and a separate Sentinel-1A reference comparison.
v2.0.5: Preserved orbital phase in circular and equatorial element conversions.
v2.0.4: Compared complete-orbit averages and reported the specific work of drag and SRP.
v2.0.3: Updated the Harris-Priester atmosphere and added an epoch-based J2000 Sun model.
v2.0.2: Corrected eclipse crossing counts and computed eclipse fraction from elapsed time.
v2.0.1: Corrected the acceleration directions of J3, J5, J6 and solar radiation pressure.

Earlier changes:
  1. Earth rotation in drag: V_rel = V - omega_Earth x R
  2. Sun radius in meters in shadow model (was km in MATLAB)
  3. Harris-Priester table built once as module-level interpolators
  4. sun_position() called once per ODE step (shared by drag & SRP)
  5. Standard mu constant (no G*M floating-point loss)
  6. Variable 'y' shadowing eliminated (renamed y_c)
  7. Shadow geometry fixed (perpendicular distance method)
  8. penumbra_fraction: smooth linear transition (no sqrt cusp)
  9. shadow_event: squared-distance comparison (no sqrt, no cusp)
 10. ICs reverted to original (e=0.0001, omega=0) — frozen orbit formula was wrong
 11. Isolation test added final-window averaging, superseded in v2.0.4.
 12. All plots downsampled uniformly to avoid black fills
 13. RAAN plotted with np.unwrap (no spike at t=0)
"""

import argparse
from functools import partial
from math import asin, cos, exp, radians, sin, sqrt

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time

from earth_gravity import EGM2008Gravity
from orbit_config import DEFAULT_EPOCH_UTC, J2000_REFERENCE, SECONDS_PER_DAY, epoch_offset_days, load_config
from orbit_environment import DEFAULT_SURFACE_MODELS, build_surface_models

VERSION = "2.0.8"

# ──────────────────────────────────────────────────────────
#  PHYSICAL CONSTANTS
# ──────────────────────────────────────────────────────────
MU       = 3.986004418e14      # [m^3/s^2]  standard gravitational parameter
R_EARTH  = 6378.137e3          # [m]        Earth equatorial radius
OMEGA_E  = 7.2921150e-5        # [rad/s]    Earth rotation rate
J2       = 1.0826269e-3
J3       = -2.5323e-6
J4       = -1.6204e-6
J5       = -2.2730e-7
J6       = 5.4068e-7
RE2, RE3, RE4, RE5, RE6 = R_EARTH**2, R_EARTH**3, R_EARTH**4, R_EARTH**5, R_EARTH**6
AU = 149_597_870_700.0  # [m]
R_SUN_RADIUS = 6.96e8  # [m]
WGS84_FLATTENING = 1 / 298.257223563
WGS84_ECCENTRICITY_SQUARED = WGS84_FLATTENING * (2 - WGS84_FLATTENING)

# Epoch for calls that use the default nominal scenario.
_J2000_REFERENCE = J2000_REFERENCE
_DEFAULT_EPOCH_DAYS = (DEFAULT_EPOCH_UTC - J2000_REFERENCE).total_seconds() / SECONDS_PER_DAY

# ──────────────────────────────────────────────────────────
#  HARRIS-PRIESTER ATMOSPHERE TABLE  (built once)
# ──────────────────────────────────────────────────────────
# Montenbruck & Gill time-averaged solar activity table, as used in Orekit.
# Altitude in km, minimum and maximum density in kg/m^3.
# https://test.orekit.org/site-orekit-7.1/jacoco/org.orekit.forces.drag/HarrisPriester.java.html
_HP = np.array([
    [100,4.974e-7,4.974e-7],[120,2.490e-8,2.490e-8],[130,8.377e-9,8.710e-9],
    [140,3.899e-9,4.059e-9],[150,2.122e-9,2.215e-9],[160,1.263e-9,1.344e-9],
    [170,8.008e-10,8.758e-10],[180,5.283e-10,6.010e-10],[190,3.617e-10,4.297e-10],
    [200,2.557e-10,3.162e-10],[210,1.839e-10,2.396e-10],[220,1.341e-10,1.853e-10],
    [230,9.949e-11,1.455e-10],[240,7.488e-11,1.157e-10],[250,5.709e-11,9.308e-11],
    [260,4.403e-11,7.555e-11],[270,3.430e-11,6.182e-11],[280,2.697e-11,5.095e-11],
    [290,2.139e-11,4.226e-11],[300,1.708e-11,3.526e-11],[320,1.099e-11,2.511e-11],
    [340,7.214e-12,1.819e-11],[360,4.824e-12,1.337e-11],[380,3.274e-12,9.955e-12],
    [400,2.249e-12,7.492e-12],[420,1.558e-12,5.684e-12],[440,1.091e-12,4.355e-12],
    [460,7.701e-13,3.362e-12],[480,5.474e-13,2.612e-12],[500,3.916e-13,2.042e-12],
    [520,2.819e-13,1.605e-12],[540,2.042e-13,1.267e-12],[560,1.488e-13,1.005e-12],
    [580,1.092e-13,7.997e-13],[600,8.070e-14,6.390e-13],[620,6.012e-14,5.123e-13],
    [640,4.519e-14,4.121e-13],[660,3.430e-14,3.325e-13],[680,2.632e-14,2.691e-13],
    [700,2.043e-14,2.185e-13],[720,1.607e-14,1.779e-13],[740,1.281e-14,1.452e-13],
    [760,1.036e-14,1.190e-13],[780,8.496e-15,9.776e-14],[800,7.069e-15,8.059e-14],
    [840,4.680e-15,5.741e-14],[880,3.200e-15,4.210e-14],[920,2.210e-15,3.130e-14],
    [960,1.560e-15,2.360e-14],[1000,1.150e-15,1.810e-14],
])
_hp_alts = _HP[:, 0]
_hp_log_rho_min = np.log(_HP[:, 1])
_hp_log_rho_max = np.log(_HP[:, 2])
_HP_BULGE_COS = cos(radians(30.0))
_HP_BULGE_SIN = sin(radians(30.0))

# ──────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────

def sun_position(t, epoch_days=_DEFAULT_EPOCH_DAYS):
    """Approximate Earth-to-Sun vector [m] in the fixed J2000 equatorial frame.

    t is elapsed seconds and epoch_days is the start date in days from J2000.
    Uses the JPL Earth-Moon barycenter approximation (1800–2050). UTC
    approximates the ephemeris time, and the barycenter approximates Earth.
    https://ssd.jpl.nasa.gov/planets/approx_pos.html
    """
    centuries = (epoch_days + t / 86400.0) / 36525.0
    semi_major_axis = 1.00000261 + 0.00000562 * centuries  # [AU]
    eccentricity = 0.01671123 - 0.00004392 * centuries
    inclination = -0.00001531 - 0.01294668 * centuries  # [deg]
    mean_longitude = 100.46457166 + 35999.37244981 * centuries
    perihelion_longitude = 102.93768193 + 0.32327364 * centuries

    mean_anomaly = radians((mean_longitude - perihelion_longitude + 180.0) % 360.0 - 180.0)
    eccentric_anomaly = mean_anomaly + eccentricity * sin(mean_anomaly)
    # Two Newton steps suffice for Earth's small eccentricity.
    for _ in range(2):
        residual = eccentric_anomaly - eccentricity * sin(eccentric_anomaly) - mean_anomaly
        eccentric_anomaly -= residual / (1.0 - eccentricity * cos(eccentric_anomaly))

    x_orbit = semi_major_axis * (cos(eccentric_anomaly) - eccentricity)
    y_orbit = semi_major_axis * sqrt(1.0 - eccentricity**2) * sin(eccentric_anomaly)
    perihelion = radians(perihelion_longitude)
    x_node = x_orbit * cos(perihelion) - y_orbit * sin(perihelion)
    y_node = x_orbit * sin(perihelion) + y_orbit * cos(perihelion)
    # The fit has a zero ascending-node longitude. Both tilts rotate about x.
    equatorial_tilt = radians(23.43928 + inclination)
    return -AU * np.array([x_node, y_node * cos(equatorial_tilt), y_node * sin(equatorial_tilt)])


def atmosphere_density(h_km, R_sat, R_sun):
    """Modified Harris-Priester density [kg/m^3] for mean solar activity."""
    if h_km < _hp_alts[0]:
        raise ValueError("Harris-Priester does not cover altitudes below 100 km.")
    if h_km > _hp_alts[-1]:
        return 0.0

    # Linear interpolation of log-density gives the reference exponential profile.
    rho_min = exp(np.interp(h_km, _hp_alts, _hp_log_rho_min))
    rho_max = exp(np.interp(h_km, _hp_alts, _hp_log_rho_max))
    norm_product = np.linalg.norm(R_sat) * np.linalg.norm(R_sun)
    if norm_product == 0.0:
        return rho_min

    # The density bulge is 30 degrees east of the subsolar direction.
    x_sun, y_sun, z_sun = R_sun
    bulge = np.array([
        x_sun * _HP_BULGE_COS - y_sun * _HP_BULGE_SIN,
        x_sun * _HP_BULGE_SIN + y_sun * _HP_BULGE_COS,
        z_sun,
    ])
    cos_psi = min(1.0, max(-1.0, np.dot(R_sat, bulge) / norm_product))
    # cos^4(psi/2), the default Harris-Priester cosine exponent.
    weight = ((1.0 + cos_psi) / 2.0)**2
    return rho_min + (rho_max - rho_min) * weight


def penumbra_fraction(psi, alpha_earth, alpha_sun):
    """
    Smooth linear shadow fraction across penumbra band.
    FIX: replaces sqrt-based geometric overlap (caused ODE step cusps).
    """
    c, a, b = psi, alpha_earth, alpha_sun
    if c >= a + b:
        return 1.0
    if c <= abs(a - b):
        return 0.0
    return float(np.clip((c - (a - b)) / (2 * b), 0.0, 1.0))


def is_in_shadow(R_sat, R_sun, R_earth_radius):
    """
    Conical shadow model. Returns nu: 0=umbra, (0,1)=penumbra, 1=sunlit.
    FIX: uses perpendicular-distance geometry (not dot-product sign).
    FIX: Sun radius in meters.
    """
    r_sat   = np.linalg.norm(R_sat)
    r_sun   = np.linalg.norm(R_sun)
    sun_dir = -R_sun / r_sun                     # unit vector Sun → Earth

    proj = np.dot(R_sat, sun_dir)
    if proj < 0:
        return 1.0                               # satellite on sunlit side

    perp2 = max(r_sat**2 - proj**2, 0.0)        # FIX: no sqrt here
    perp  = np.sqrt(perp2)

    alpha_sun   = np.arcsin(np.clip(R_SUN_RADIUS   / r_sun,     -1, 1))
    alpha_earth = np.arcsin(np.clip(R_earth_radius / r_sat,     -1, 1))
    psi         = np.arcsin(np.clip(perp           / r_sat,     -1, 1))

    if psi < alpha_earth - alpha_sun:
        return 0.0
    elif psi > alpha_earth + alpha_sun:
        return 1.0
    else:
        return penumbra_fraction(psi, alpha_earth, alpha_sun)


def shadow_event(t, state, epoch_days=_DEFAULT_EPOCH_DAYS, contact=0):
    """Return the LEO shadow boundary residual for 0%, 50%, or 100% light.

    contact=-1 marks entry to or exit from umbra, 0 marks half illumination,
    and +1 marks entry to or exit from full light.
    """
    position = state[:3]
    sun = sun_position(t, epoch_days)
    sun_distance = np.linalg.norm(sun)
    night_axis = -sun / sun_distance
    night_projection = max(0.0, np.dot(position, night_axis))
    radius_squared = np.dot(position, position)
    boundary_radius = R_EARTH
    if contact != 0:
        radius = sqrt(radius_squared)
        earth_angle = asin(min(1.0, R_EARTH / radius))
        sun_angle = asin(min(1.0, R_SUN_RADIUS / sun_distance))
        boundary_radius = radius * sin(earth_angle + contact * sun_angle)
    return radius_squared - night_projection**2 - boundary_radius**2


def eclipse_statistics(solution, event=shadow_event):
    """Return eclipse seconds and the number of illumination transitions inside the run."""
    boundaries = np.unique(np.r_[solution.t[0], solution.t_events[0], solution.t[-1]])
    durations = np.diff(boundaries)
    midpoints = boundaries[:-1] + durations / 2
    in_eclipse = np.array([
        event(time, solution.sol(time)) < 0.0
        for time in midpoints
    ], dtype=bool)
    crossings = np.count_nonzero(in_eclipse[1:] != in_eclipse[:-1])
    return durations[in_eclipse].sum(), crossings


def nonconservative_accelerations(t, R, V, r, sat, flags, epoch_days, surface_models=None):
    """Return drag and solar radiation pressure accelerations [m/s^2]."""
    # Sun position — computed once, shared by drag and SRP
    R_sun = sun_position(t, epoch_days)
    models = surface_models or DEFAULT_SURFACE_MODELS
    profile = models.spacecraft
    mass = sat['m'] if profile is None else profile.mass(t)
    V_rel = V - np.cross(np.array([0., 0., OMEGA_E]), R)
    sun_to_sat = R - R_sun
    distance_to_sun = np.linalg.norm(sun_to_sat)
    if profile is not None and (flags['drag'] or flags['SRP']):
        normals = profile.normals(t, R, V, V_rel, -sun_to_sat / distance_to_sun)

    # Atmospheric drag relative to the rotating atmosphere.
    a_drag = np.zeros(3)
    if flags['drag']:
        if models.atmosphere is None:
            # Radial height above the WGS-84 ellipsoid approximates geodetic altitude.
            cos_latitude_squared = 1.0 - (R[2] / r)**2
            e2 = WGS84_ECCENTRICITY_SQUARED
            surface_radius = R_EARTH * sqrt((1.0 - e2) / (1.0 - e2 * cos_latitude_squared))
            rho = atmosphere_density((r - surface_radius) / 1e3, R, R_sun)
        else:
            rho = models.atmosphere.density(t, R)
        v_rel = np.linalg.norm(V_rel)
        if v_rel > 0 and rho > 0:
            area = sat['A_drag'] if profile is None else profile.drag_area(normals, V_rel / v_rel)
            B = sat['C_D'] * area / mass
            a_drag = -0.5 * B * rho * v_rel * V_rel

    # Solar radiation pressure
    a_SRP = np.zeros(3)
    if flags['SRP']:
        nu = is_in_shadow(R, R_sun, R_EARTH)
        if nu > 1e-6 and distance_to_sun > 0:
            pressure = sat['P_SRP'] * (AU / distance_to_sun)**2
            incoming = sun_to_sat / distance_to_sun
            if profile is None:
                B_srp = sat['C_R'] * sat['A_SRP'] / mass
                a_SRP = nu * pressure * B_srp * incoming
            else:
                a_SRP = nu * pressure / mass * profile.radiation_area_vector(normals, -incoming)
    return a_drag, a_SRP


# ──────────────────────────────────────────────────────────
#  ODE
# ──────────────────────────────────────────────────────────

def zonal_acceleration(R, r, flags):
    r2 = r * r;     r3 = r2 * r

    # 1. Two-body gravity
    a_grav = -MU * R / r3

    # Zonal acceleration is the negative gradient of the potential term
    # U_n = MU * J_n * R_EARTH**n * P_n(z/r) / r**(n+1).
    # 2. J2
    a_J2 = np.zeros(3)
    if flags['J2']:
        z      = R[2];  zr2 = (z/r)**2
        f      = 1.5 * J2 * MU * RE2 / r**5
        a_J2   = f * np.array([R[0]*(5*zr2-1), R[1]*(5*zr2-1), R[2]*(5*zr2-3)])

    # 3. J3
    a_J3 = np.zeros(3)
    if flags['J3']:
        x, y_c, z = R[0], R[1], R[2]
        f    = (-5 * J3 * MU * RE3) / (2 * r**7)
        term = 3*z - 7*z**3 / r2
        a_J3 = f * np.array([x*term, y_c*term, 6*z**2 - 7*z**4/r2 - 0.6*r2])

    # 4. J4
    a_J4 = np.zeros(3)
    if flags['J4']:
        x, y_c, z = R[0], R[1], R[2]
        eta = z/r;  eta2 = eta**2;  eta4 = eta**4
        f   = (5/8) * J4 * MU * RE4 / r**7
        a_J4 = f * np.array([x*(3-42*eta2+63*eta4),
                              y_c*(3-42*eta2+63*eta4),
                              z*(15-70*eta2+63*eta4)])

    # 5. J5
    a_J5 = np.zeros(3)
    if flags.get('J5', False):
        x, y_c, z = R[0], R[1], R[2]
        s   = z / r;  s2 = s**2;  s4 = s2**2
        P5  = (1/8) * s  * (63*s4 - 70*s2 + 15)
        dP5 = (1/8)      * (315*s4 - 210*s2 + 15)
        C   = -MU * J5 * RE5 / r**7
        a_J5 = C * np.array([
            -(6)*P5*x/r + dP5*(-z*x/r2),
            -(6)*P5*y_c/r + dP5*(-z*y_c/r2),
            -(6)*P5*z/r + dP5*(1 - z**2/r2),
        ])

    # 6. J6
    a_J6 = np.zeros(3)
    if flags.get('J6', False):
        x, y_c, z = R[0], R[1], R[2]
        s   = z / r;  s2 = s**2;  s4 = s2**2;  s6 = s4*s2
        P6  = (1/16) * (231*s6 - 315*s4 + 105*s2 - 5)
        dP6 = (1/16) * (1386*s4*s - 1260*s2*s + 210*s)
        C   = -MU * J6 * RE6 / r**8
        a_J6 = C * np.array([
            -(7)*P6*x/r + dP6*(-z*x/r2),
            -(7)*P6*y_c/r + dP6*(-z*y_c/r2),
            -(7)*P6*z/r + dP6*(1 - z**2/r2),
        ])

    return a_grav + a_J2 + a_J3 + a_J4 + a_J5 + a_J6


def satellite_ode(t, state, sat, flags, epoch_days=_DEFAULT_EPOCH_DAYS, earth_gravity=None, surface_models=None):
    R, V = state[:3], state[3:]
    r = np.linalg.norm(R)
    if earth_gravity is None:
        a_gravity = zonal_acceleration(R, r, flags)
    else:
        a_gravity = earth_gravity.acceleration(t, R)
    a_drag, a_SRP = nonconservative_accelerations(t, R, V, r, sat, flags, epoch_days, surface_models)
    return np.concatenate([V, a_gravity + a_drag + a_SRP])


# ──────────────────────────────────────────────────────────
#  ORBITAL ELEMENT CONVERSIONS
# ──────────────────────────────────────────────────────────

def oe2rv(a, e, inc, Omega, omega, nu, mu=MU):
    p     = a * (1 - e**2)
    r     = p / (1 + e * np.cos(nu))
    R_pqw = r  * np.array([np.cos(nu), np.sin(nu), 0.0])
    V_pqw = np.sqrt(mu/p) * np.array([-np.sin(nu), e+np.cos(nu), 0.0])
    cO,sO = np.cos(Omega), np.sin(Omega)
    ci,si = np.cos(inc),   np.sin(inc)
    cw,sw = np.cos(omega),  np.sin(omega)
    Q = np.array([
        [ cO*cw - sO*sw*ci,  -cO*sw - sO*cw*ci,  sO*si],
        [ sO*cw + cO*sw*ci,  -sO*sw + cO*cw*ci, -cO*si],
        [ sw*si,               cw*si,              ci   ],
    ])
    return Q @ R_pqw, Q @ V_pqw


# Treat a direction as undefined only at the scale of floating-point noise.
_ELEMENT_DIRECTION_TOL = 32 * np.finfo(float).eps


def rv2oe(R, V, mu=MU):
    """Return [a, e, i, Omega, omega, nu] with angles in radians.

    For a circular orbit, omega is zero and nu carries the phase from the
    ascending node. For an equatorial orbit, Omega is zero and the phase is
    measured from inertial +X in the direction of motion. In a circular
    equatorial orbit, both Omega and omega are zero.
    """
    r = np.linalg.norm(R)
    v = np.linalg.norm(V)
    momentum = np.cross(R, V)
    h = np.linalg.norm(momentum)
    if r == 0.0 or h == 0.0:
        raise ValueError("Orbital elements require nonzero position and angular momentum.")

    normal = momentum / h
    node = np.array([-normal[1], normal[0], 0.0])
    sin_inc = np.hypot(node[0], node[1])
    inc = np.arctan2(sin_inc, normal[2])
    if sin_inc > _ELEMENT_DIRECTION_TOL:
        reference = node / sin_inc
        Omega = np.arctan2(node[1], node[0]) % (2 * np.pi)
    else:
        reference = np.array([1.0, 0.0, 0.0])
        Omega = 0.0

    eccentricity_vector = ((v**2 - mu / r) * R - np.dot(R, V) * V) / mu
    e = np.linalg.norm(eccentricity_vector)
    energy = v**2 / 2 - mu / r
    a = -mu / (2 * energy) if abs(e - 1) > 1e-10 else np.inf

    transverse = np.cross(normal, reference)
    phase = np.arctan2(np.dot(R, transverse), np.dot(R, reference))
    if e > _ELEMENT_DIRECTION_TOL:
        omega = np.arctan2(np.dot(eccentricity_vector, transverse), np.dot(eccentricity_vector, reference))
    else:
        omega = 0.0
    nu = (phase - omega) % (2 * np.pi)
    return np.array([a, e, inc, Omega, omega % (2 * np.pi), nu])


def batch_rv2oe(R_arr, V_arr, mu=MU):
    return np.array([rv2oe(R_arr[k], V_arr[k], mu) for k in range(len(R_arr))])


# ──────────────────────────────────────────────────────────
#  ORBIT AND ENERGY DIAGNOSTICS
# ──────────────────────────────────────────────────────────

def make_orbit_event(R0, V0):
    """Mark complete revolutions at consecutive ascending crossings."""
    normal = np.cross(R0, V0)
    axis = np.array([0.0, 0.0, 1.0])
    if np.hypot(normal[0], normal[1]) < 1e-8 * np.linalg.norm(normal):
        # In an equatorial orbit, use a plane through the initial radius.
        axis = np.cross(normal, R0)
        axis /= np.linalg.norm(axis)

    def orbit_event(t, state):
        return np.dot(state[:3], axis)

    orbit_event.direction = 1
    return orbit_event


def orbit_mean_change(solution, crossing_times, mu=MU):
    """Return last minus first complete-orbit means for a, e, and altitudes.

    Semi-major axis and altitudes are in meters. Uniform time samples from
    the dense solution give equal weight to equal intervals of elapsed time.
    """
    boundaries = np.unique(crossing_times)
    if boundaries.size < 3:
        return None

    means = []
    for start, end in (boundaries[:2], boundaries[-2:]):
        times = np.linspace(start, end, 257)
        states = solution.sol(times).T
        positions, velocities = states[:, :3], states[:, 3:]
        a, e = batch_rv2oe(positions, velocities, mu)[:, :2].T
        perigee_altitude = a * (1.0 - e) - R_EARTH
        altitude = np.linalg.norm(positions, axis=1) - R_EARTH
        means.append(simpson(np.vstack((a, e, perigee_altitude, altitude)), x=times) / (end - start))
    return means[1] - means[0]


def specific_mechanical_energy(positions, velocities, flags, *, times=None, earth_gravity=None):
    """Return kinetic plus gravity potential energy [J/kg]."""
    kinetic = 0.5 * np.sum(velocities**2, axis=-1)
    if earth_gravity is not None:
        return kinetic + earth_gravity.potential_energy(times, positions)

    radius = np.linalg.norm(positions, axis=-1)
    latitude_sine = positions[..., 2] / radius
    zonal_sum = np.zeros_like(radius)
    for degree, coefficient in enumerate((J2, J3, J4, J5, J6), start=2):
        if flags.get(f"J{degree}", False):
            polynomial = np.polynomial.legendre.legval(latitude_sine, [0.0] * degree + [1.0])
            zonal_sum += coefficient * (R_EARTH / radius)**degree * polynomial
    potential = -MU / radius * (1.0 - zonal_sum)
    return kinetic + potential


def nonconservative_work(solution, sat, flags, epoch_days, shadow_contacts, *, earth_gravity=None, surface_models=None):
    """Integrate drag and SRP work, plus rotating-field work when applicable [J/kg]."""
    # Split the integration at both ends of each penumbra transition.
    boundaries = np.unique(np.concatenate((solution.t, *shadow_contacts)))
    widths = np.diff(boundaries)
    times = np.empty(2 * boundaries.size - 1)
    times[::2] = boundaries
    times[1::2] = boundaries[:-1] + widths / 2.0

    powers = np.empty((times.size, 2 if earth_gravity is None else 3))
    for k, (t, state) in enumerate(zip(times, solution.sol(times).T)):
        R, V = state[:3], state[3:]
        drag, srp = nonconservative_accelerations(t, R, V, np.linalg.norm(R), sat, flags, epoch_days, surface_models)
        powers[k, :2] = np.dot(V, drag), np.dot(V, srp)
        if earth_gravity is not None:
            powers[k, 2] = earth_gravity.rotation_power(t, R)

    return widths @ (powers[:-2:2] + 4.0 * powers[1::2] + powers[2::2]) / 6.0


# ──────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────

def propagate(initial_state, duration_seconds, sat, flags, epoch_days, rtol, atol, events=(), *,
              earth_gravity=None, surface_models=None):
    """Integrate a complete trajectory, raising on failed or partial runs."""
    solution = solve_ivp(
        fun=lambda t, y: satellite_ode(t, y, sat, flags, epoch_days, earth_gravity, surface_models),
        t_span=(0.0, duration_seconds),
        y0=initial_state,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=True,
        events=events,
    )
    if not solution.success or solution.status != 0 or solution.t[-1] != duration_seconds:
        raise RuntimeError(f"Propagation stopped at {solution.t[-1]:.6g} s: {solution.message}")
    if not np.all(np.isfinite(solution.y)):
        raise RuntimeError("The solver returned nonfinite position or velocity states.")
    return solution


def run_isolation(initial_state, sat, flags, epoch_days, days, solver, orbit_event, earth_gravity=None, surface_models=None):
    """Print the changes between complete-orbit averages for each force case."""
    j2_only = dict.fromkeys(flags, False) | {"J2": True}
    cases = {"J2_only": j2_only}
    cases.update({f"J2+{force}": j2_only | {force: True}
                  for force in flags if force != "J2"})
    cases["all"] = flags

    print(f"\n[PERTURBATION ISOLATION — {days:g} days, first vs. last complete orbit]")
    print(f"  {'Case':<12} {'Δe_mean':>12} {'Δa_mean[km]':>14} {'Δperi_mean[km]':>16}")
    for name, forces in cases.items():
        gravity = earth_gravity if name == "all" else None
        try:
            solution = propagate(
                initial_state, days * SECONDS_PER_DAY, sat, forces, epoch_days,
                max(solver["rtol"], 1e-10), max(solver["atol"], 1e-12), events=orbit_event,
                earth_gravity=gravity, surface_models=surface_models,
            )
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Isolation case {name} failed: {exc}") from exc
        change = orbit_mean_change(solution, solution.t_events[0], MU if gravity is None else gravity.mu)
        if change is None:
            print(f"  {name:<12} Fewer than two complete orbits")
            continue
        a_change, e_change, perigee_change, _ = change
        print(f"  {name:<12} {e_change:>+12.8f} {a_change / 1e3:>+14.6f} {perigee_change / 1e3:>+16.6f}")


def main(epoch_utc=None, *, config_path=None, make_plot=True):
    config = load_config(config_path, epoch_utc)
    epoch_utc = config["epoch_utc"]
    T_days = config["duration_days"]
    T_seconds = T_days * SECONDS_PER_DAY
    epoch_days = epoch_offset_days(epoch_utc, T_seconds)
    sat = config["spacecraft"]
    flags = config["perturbations"]
    solver = config["solver"]

    orbit = config["orbit"]
    a_0 = orbit["semi_major_axis_km"] * 1e3
    e_0 = orbit["eccentricity"]
    # The spherical Earth used by the orbital report bounds the input orbit.
    if not np.isfinite(a_0) or a_0 * (1.0 - e_0) <= R_EARTH:
        raise ValueError("The orbit's perigee must be above the Earth's equatorial radius.")
    angles = np.radians([orbit["inclination_deg"], orbit["raan_deg"],
                         orbit["argument_of_perigee_deg"], orbit["true_anomaly_deg"]])
    earth_gravity = None
    duration = max(T_seconds, config["isolation_days"] * SECONDS_PER_DAY)
    if config["gravity_model"] == "egm2008":
        earth_gravity = EGM2008Gravity(epoch_utc, duration)
    surface_models = build_surface_models(config, duration, earth_gravity)
    mu = MU if earth_gravity is None else earth_gravity.mu
    R0, V0 = oe2rv(a_0, e_0, *angles, mu=mu)
    y0 = np.concatenate([R0, V0])
    orbit_event = make_orbit_event(R0, V0)
    shadow_at_epoch = partial(shadow_event, epoch_days=epoch_days)
    umbra_contact = partial(shadow_at_epoch, contact=-1)
    sunlight_contact = partial(shadow_at_epoch, contact=1)

    if config["isolation_days"] > 0:
        run_isolation(y0, sat, flags, epoch_days, config["isolation_days"], solver, orbit_event,
                      earth_gravity, surface_models)

    print(f"\nStarting integration for {T_days:g} days...")
    t_start = time.time()
    sol = propagate(
        y0, T_seconds, sat, flags, epoch_days, **solver,
        events=(shadow_at_epoch, orbit_event, umbra_contact, sunlight_contact), earth_gravity=earth_gravity,
        surface_models=surface_models,
    )
    elapsed = time.time() - t_start
    print(f"Integration complete in {elapsed:.2f} seconds.")
    print(f"Total time points: {len(sol.t):,}")

    # ── Extract ───────────────────────────────
    t      = sol.t
    R      = sol.y[:3].T
    V      = sol.y[3:].T
    r_mag  = np.linalg.norm(R, axis=1)
    v_mag  = np.linalg.norm(V, axis=1)
    alt    = (r_mag - R_EARTH) / 1e3

    profile = surface_models.spacecraft
    m = sat['m'] if profile is None else np.array([profile.mass(seconds) for seconds in t])
    eps_t  = specific_mechanical_energy(R, V, flags, times=t, earth_gravity=earth_gravity)
    E_tot  = m * eps_t
    L      = np.cross(R, np.asarray(m)[..., None] * V)
    L_mag  = np.linalg.norm(L, axis=1)

    print("Computing orbital elements...")
    OE      = batch_rv2oe(R, V, mu)
    a_t     = OE[:,0]/1e3
    e_t     = OE[:,1]
    i_t     = np.degrees(OE[:,2])
    Omega_t = np.degrees(OE[:,3])
    omega_t = np.degrees(OE[:,4])
    nu_t    = np.degrees(OE[:,5])
    phase_t = (omega_t + nu_t) % 360

    T_orbit      = 2*np.pi*np.sqrt((a_t*1e3)**3/mu)
    Omega_unwrap = np.unwrap(np.radians(Omega_t)) * 180/np.pi
    raan_rate    = (Omega_unwrap[-1] - Omega_unwrap[0]) / T_days

    r_peri = a_t*(1-e_t) - R_EARTH/1e3
    r_apo  = a_t*(1+e_t) - R_EARTH/1e3

    E_var  = (E_tot.max()-E_tot.min()) / abs(E_tot.mean()) * 100
    L_var  = (L_mag.max()-L_mag.min()) /     L_mag.mean()  * 100
    mean_change = orbit_mean_change(sol, sol.t_events[1], mu)
    work = nonconservative_work(sol, sat, flags, epoch_days, sol.t_events[2:], earth_gravity=earth_gravity,
                                surface_models=surface_models)
    drag_work, srp_work = work[:2]
    eps_change = eps_t[-1] - eps_t[0]
    energy_residual = eps_change - work.sum()

    eclipse_seconds, n_crossings = eclipse_statistics(sol, shadow_at_epoch)
    eclipse_frac = 100 * eclipse_seconds / (t[-1] - t[0])

    alt_sm  = np.convolve(alt, np.ones(max(1,len(t)//5000))/max(1,len(t)//5000), mode='same')
    peaks,_ = find_peaks(alt_sm);  troughs,_ = find_peaks(-alt_sm)
    osc_amp = np.mean(alt_sm[peaks])-np.mean(alt_sm[troughs]) if len(peaks)>0 and len(troughs)>0 else 0

    dt_arr = np.diff(t)

    # ── Diagnostic report ─────────────────────
    print(f"\n{'='*57}")
    print(f"  Sentinel-1A LEO Simulation — Diagnostic Report v{VERSION}")
    print(f"{'='*57}")

    print(f"\n[INTEGRATION]")
    print(f"  Epoch (UTC)       : {epoch_utc.isoformat()}")
    print("  Reference frame  : J2000-aligned inertial axes")
    gravity_label = "Zonal J2–J6" if earth_gravity is None else "EGM2008 degree/order 20"
    print(f"  Gravity model     : {gravity_label}")
    atmosphere = "Harris–Priester" if surface_models.atmosphere is None else "NRLMSIS 2.0"
    spacecraft = "Constant mass and areas" if profile is None else "Sentinel-1A box and solar wings"
    print(f"  Atmosphere        : {atmosphere}")
    print(f"  Spacecraft model  : {spacecraft}")
    if profile is not None:
        print(f"  Initial mass      : {profile.mass(0):.3f} kg")
    print(f"  Duration          : {T_days:g} days  ({T_seconds:.0f} s)")
    print(f"  Total ODE steps   : {len(sol.t):,}")
    print(f"  Avg step size     : {T_seconds/len(sol.t):.2f} s")
    print(f"  ODE success       : {sol.success}  |  {sol.message}")

    print(f"\n[INITIAL STATE]")
    print(f"  Position ECI [km] : [{R[0,0]/1e3:.2f}, {R[0,1]/1e3:.2f}, {R[0,2]/1e3:.2f}]")
    print(f"  Velocity ECI [m/s]: [{V[0,0]:.4f}, {V[0,1]:.4f}, {V[0,2]:.4f}]")
    print(f"  Altitude          : {alt[0]:.4f} km")
    print(f"  Speed             : {v_mag[0]:.4f} m/s")
    print(f"  Semi-major axis   : {a_t[0]:.4f} km")
    print(f"  Eccentricity      : {e_t[0]:.8f}")
    print(f"  Inclination       : {i_t[0]:.6f} deg")
    print(f"  RAAN (Ω)          : {Omega_t[0]:.6f} deg")
    print(f"  Arg. of perigee(ω): {omega_t[0]:.6f} deg")
    print(f"  Orbital period    : {T_orbit[0]:.2f} s  ({T_orbit[0]/60:.2f} min)")

    print(f"\n[FINAL STATE]")
    print(f"  Altitude          : {alt[-1]:.4f} km")
    print(f"  Speed             : {v_mag[-1]:.4f} m/s")
    print(f"  Semi-major axis   : {a_t[-1]:.4f} km")
    print(f"  Eccentricity      : {e_t[-1]:.8f}")
    print(f"  Inclination       : {i_t[-1]:.6f} deg")
    print(f"  RAAN (Ω)          : {Omega_t[-1]:.6f} deg")
    print(f"  Orbital period    : {T_orbit[-1]:.2f} s  ({T_orbit[-1]/60:.2f} min)")

    print(f"\n[ORBITAL VARIATION  (min / max / Δ final-initial)]")
    print(f"  Altitude [km]     : {alt.min():.3f} / {alt.max():.3f} / Δ{alt[-1]-alt[0]:.3f}")
    print(f"  Semi-major [km]   : {a_t.min():.3f} / {a_t.max():.3f} / Δ{a_t[-1]-a_t[0]:.3f}")
    print(f"  Eccentricity      : {e_t.min():.8f} / {e_t.max():.8f} / Δ{e_t[-1]-e_t[0]:.8f}")
    print(f"  Inclination [deg] : {i_t.min():.6f} / {i_t.max():.6f} / Δ{i_t[-1]-i_t[0]:.6f}")
    print(f"  Perigee alt [km]  : {r_peri.min():.3f} / {r_peri.max():.3f} / Δ{r_peri[-1]-r_peri[0]:.3f}")
    print(f"  Apogee alt [km]   : {r_apo.min():.3f} / {r_apo.max():.3f} / Δ{r_apo[-1]-r_apo[0]:.3f}")
    print(f"  Oscillation amp.  : {osc_amp:.3f} km")

    print(f"\n[PERTURBATION EFFECTS]")
    print(f"  RAAN drift        : {raan_rate:+.6f} deg/day  (theory SSO: +0.9856)")
    print(f"  RAAN total change : {Omega_unwrap[-1]-Omega_unwrap[0]:+.4f} deg")
    if mean_change is None:
        print("  Mean orbit change : Fewer than two complete orbits")
    else:
        a_change, _, peri_change, alt_change = mean_change
        print("  Mean change      : Last minus first complete orbit")
        print(f"  Mean semi-major Δ: {a_change / 1e3:+.6f} km")
        print(f"  Mean perigee Δ   : {peri_change / 1e3:+.6f} km")
        print(f"  Mean altitude Δ  : {alt_change / 1e3:+.6f} km")
    print(f"  Eclipse fraction  : {eclipse_frac:.2f} %  (<50% illumination, {eclipse_seconds / 3600:.2f} h)")

    print(f"\n[ENERGY AND ANGULAR MOMENTUM]")
    print(f"  Spec. energy init : {eps_t[0]:.4f} J/kg")
    print(f"  Spec. energy final: {eps_t[-1]:.4f} J/kg")
    print(f"  Spec. energy Δ    : {eps_change:+.6f} J/kg")
    print(f"  Drag work         : {drag_work:+.6f} J/kg")
    print(f"  SRP work          : {srp_work:+.6f} J/kg")
    if earth_gravity is not None:
        print(f"  Rotating gravity  : {work[2]:+.6f} J/kg (work)")
    print(f"  Mean drag power   : {drag_work / (t[-1] - t[0]):+.6e} W/kg")
    print(f"  Energy residual   : {energy_residual:+.6e} J/kg (energy change minus work)")
    print(f"  Total energy var. : {E_tot.max()-E_tot.min():.6e} J  ({E_var:.6e} %)")
    print(f"  Ang. mom. var.    : {L_mag.max()-L_mag.min():.6e} kg·m²/s  ({L_var:.6e} %)")

    print(f"\n[NUMERICAL QUALITY]")
    print(f"  Min step size     : {dt_arr.min():.6e} s")
    print(f"  Steps under 1s    : {np.sum(dt_arr < 1)}  "
          f"({'OK — event bisection' if np.sum(dt_arr<1) < 20 else 'WARNING'})")
    print(f"  Steps under 10s   : {np.sum(dt_arr < 10)}")
    print(f"  Max step size     : {dt_arr.max():.4f} s")
    print(f"  Mean step size    : {dt_arr.mean():.4f} s")
    print(f"  Step size std     : {dt_arr.std():.4f} s")
    print(f"  rtol / atol       : {solver['rtol']:.3g} / {solver['atol']:.3g}")
    print(f"  Shadow crossings  : {n_crossings}  (50% illumination threshold)")
    print(f"{'='*57}\n")

    if not make_plot:
        return

    # ── Plots ─────────────────────────────────
    t_days = t / 86400

    # FIX: uniform downsampling for all dense plots
    step   = max(1, len(t) // 3000)
    tp     = t_days[::step]
    altp   = alt[::step]
    vp     = v_mag[::step]
    ap     = a_t[::step]
    ep     = e_t[::step]
    ip     = i_t[::step]
    Op     = Omega_unwrap[::step]   # FIX: use unwrapped RAAN
    phasep = phase_t[::step]
    epsp   = eps_t[::step]

    flag_str = f"{gravity_label}, Drag={flags['drag']}, SRP={flags['SRP']}"
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f"Sentinel-1A Orbit — {T_days:g} days  ({flag_str})", fontsize=13)

    # 1 — 3D trajectory (no downsampling needed — lw handles it)
    ax1 = fig.add_subplot(3, 3, 1, projection='3d')
    ax1.plot(R[:,0]/1e3, R[:,1]/1e3, R[:,2]/1e3, 'b', lw=0.3)
    u_s, v_s = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
    ax1.plot_surface(R_EARTH/1e3*np.cos(u_s)*np.sin(v_s),
                     R_EARTH/1e3*np.sin(u_s)*np.sin(v_s),
                     R_EARTH/1e3*np.cos(v_s),
                     color='cyan', alpha=0.25, linewidth=0)
    ax1.scatter(*R[0]/1e3,  color='green', s=40, zorder=5, label='Start')
    ax1.scatter(*R[-1]/1e3, color='red',   s=40, zorder=5, label='End')
    ax1.set_xlabel('X [km]'); ax1.set_ylabel('Y [km]'); ax1.set_zlabel('Z [km]')
    ax1.set_title('3D Trajectory'); ax1.legend(fontsize=7)

    # 2 — Altitude
    ax2 = fig.add_subplot(3, 3, 2)
    ax2.plot(tp, altp, 'b', lw=0.8)
    ax2.set_xlabel('Time [days]'); ax2.set_ylabel('Altitude [km]')
    ax2.set_title('Altitude vs Time'); ax2.grid(True)

    # 3 — Speed
    ax3 = fig.add_subplot(3, 3, 3)
    ax3.plot(tp, vp, 'r', lw=0.8)
    ax3.set_xlabel('Time [days]'); ax3.set_ylabel('Speed [m/s]')
    ax3.set_title('Speed vs Time'); ax3.grid(True)

    # 4 — Semi-major axis
    ax4 = fig.add_subplot(3, 3, 4)
    ax4.plot(tp, ap, 'k', lw=0.8)
    ax4.set_xlabel('Time [days]'); ax4.set_ylabel('Semi-major axis [km]')
    ax4.set_title('Osculating Semi-major Axis'); ax4.grid(True)

    # 5 — Eccentricity
    ax5 = fig.add_subplot(3, 3, 5)
    ax5.plot(tp, ep, 'm', lw=0.8)
    ax5.set_xlabel('Time [days]'); ax5.set_ylabel('Eccentricity')
    ax5.set_title('Eccentricity Evolution'); ax5.grid(True)

    # 6 — Inclination
    ax6 = fig.add_subplot(3, 3, 6)
    ax6.plot(tp, ip, 'g', lw=0.8)
    ax6.set_xlabel('Time [days]'); ax6.set_ylabel('Inclination [deg]')
    ax6.set_title('Inclination Evolution'); ax6.grid(True)

    # 7 — RAAN (unwrapped, no spike)
    ax7 = fig.add_subplot(3, 3, 7)
    ax7.plot(tp, Op, 'c', lw=0.8)
    ax7.set_xlabel('Time [days]'); ax7.set_ylabel('RAAN [deg]')
    ax7.set_title('RAAN (Ω) — unwrapped'); ax7.grid(True)

    # 8 — Argument of latitude for inclined orbits, along-motion longitude for equatorial orbits
    ax8 = fig.add_subplot(3, 3, 8)
    ax8.plot(tp, phasep, color=(0.8, 0.4, 0), lw=0.8)
    ax8.set_xlabel('Time [days]'); ax8.set_ylabel('Orbital Phase [deg]')
    ax8.set_title('Orbital Phase (ω + ν)'); ax8.grid(True)

    # 9 — Specific mechanical energy including zonal potential
    ax9 = fig.add_subplot(3, 3, 9)
    ax9.plot(tp, epsp/1e6, color=(0.5, 0, 0.5), lw=0.8)
    ax9.set_xlabel('Time [days]'); ax9.set_ylabel('Specific Energy [MJ/kg]')
    ax9.set_title('Specific Mechanical Energy'); ax9.grid(True)

    plt.tight_layout()
    out = f'sentinel1a_orbit_v{VERSION}.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Plot saved to: {out}")
    plt.show()


def cli():
    parser = argparse.ArgumentParser(description="Propagate a bound Earth orbit.")
    parser.add_argument("--config", type=str, help="Path to a JSON configuration file.")
    parser.add_argument("--no-plot", action="store_true", help="Run without saving or displaying a plot.")
    args = parser.parse_args()
    try:
        main(config_path=args.config, make_plot=not args.no_plot)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Simulation error: {exc}\n")


if __name__ == '__main__':
    cli()
