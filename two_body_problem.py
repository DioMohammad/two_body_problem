"""Numerical orbit propagation with configurable gravity and surface forces."""

import argparse
from functools import partial
from math import asin, cos, exp, radians, sin, sqrt
from pathlib import Path
from time import perf_counter
from xml.etree.ElementTree import ParseError

import numpy as np
from scipy.integrate import simpson, solve_ivp

from earth_gravity import EGM2008Gravity
from orbit_config import DEFAULT_EPOCH_UTC, J2000_REFERENCE, SECONDS_PER_DAY, ZONAL_TERMS, epoch_offset_days, load_config
from orbit_environment import DEFAULT_SURFACE_MODELS, build_surface_models
from orbit_reference import SECONDS_PER_HOUR, load_reference_arc
from orbit_report import print_reference_accuracy, print_table

VERSION = "2.0.10"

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
    if not (flags['drag'] or flags['SRP']):
        return np.zeros(3), np.zeros(3)

    R_sun = sun_position(t, epoch_days)
    models = surface_models or DEFAULT_SURFACE_MODELS
    profile = models.spacecraft
    mass = sat['m'] if profile is None else profile.mass(t)
    V_rel = V - np.cross(np.array([0., 0., OMEGA_E]), R)
    sun_to_sat = R - R_sun
    distance_to_sun = np.linalg.norm(sun_to_sat)
    if profile is not None:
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
    """Compare the active perturbations over complete orbits."""
    baseline = dict.fromkeys(flags, False)
    baseline["J2"] = earth_gravity is None and flags["J2"]
    if earth_gravity is not None:
        baseline_name = "EGM2008"
        terms = ("drag", "SRP")
    else:
        baseline_name = "J2" if baseline["J2"] else "Central"
        terms = (*ZONAL_TERMS[1:], "drag", "SRP")

    cases = {baseline_name: baseline}
    cases.update({f"{baseline_name}+{term}": baseline | {term: True} for term in terms if flags[term]})
    if len(cases) > 2:
        cases["All selected"] = flags
    mu = MU if earth_gravity is None else earth_gravity.mu

    rows = []
    for name, forces in cases.items():
        try:
            solution = propagate(
                initial_state, days * SECONDS_PER_DAY, sat, forces, epoch_days,
                max(solver["rtol"], 1e-10), max(solver["atol"], 1e-12), events=orbit_event,
                earth_gravity=earth_gravity, surface_models=surface_models,
            )
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Isolation case {name} failed: {exc}") from exc
        change = orbit_mean_change(solution, solution.t_events[0], mu)
        if change is None:
            rows.append((name, "-", "-", "-"))
            continue
        a_change, e_change, perigee_change, _ = change
        rows.append((name, f"{e_change:+.8f}", f"{a_change / 1e3:+.6f}", f"{perigee_change / 1e3:+.6f}"))
    print_table(f"Force comparison | {days:g} days | Last minus first complete orbit",
                ("Case", "Δe", "Δa [km]", "Δperigee [km]"), rows, right=(1, 2, 3))


def plot_orbit(times, positions, diagnostics, title, output):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 10), layout="constrained")
    fig.suptitle(title, fontsize=13)
    trajectory = fig.add_subplot(3, 3, 1, projection="3d")
    xyz = positions / 1e3
    trajectory.plot(*xyz.T, color="tab:blue", linewidth=0.4)
    longitude, colatitude = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    radius = R_EARTH / 1e3
    trajectory.plot_surface(
        radius * np.cos(longitude) * np.sin(colatitude),
        radius * np.sin(longitude) * np.sin(colatitude),
        radius * np.cos(colatitude),
        color="cyan", alpha=0.25, linewidth=0,
    )
    trajectory.scatter(*xyz[0], color="green", label="Start")
    trajectory.scatter(*xyz[-1], color="red", label="End")
    trajectory.set(title="3D trajectory", xlabel="X [km]", ylabel="Y [km]", zlabel="Z [km]")
    trajectory.legend(fontsize=7)

    samples = np.linspace(0, len(times) - 1, min(len(times), 3000), dtype=int)
    time_days = times[samples] / SECONDS_PER_DAY
    for index, (label, values) in enumerate(diagnostics, start=2):
        axis = fig.add_subplot(3, 3, index)
        axis.plot(time_days, values[samples], linewidth=0.8)
        axis.set(xlabel="Time [days]", ylabel=label)
        axis.grid(alpha=0.3)

    if output["save_plot"]:
        path = Path(output["plot_path"])
        fig.savefig(path, dpi=150)
        print_table("Output", ("Item", "File"), [("Orbit plot", str(path))])
    if output["show_plot"]:
        plt.show()
    plt.close(fig)


def main(epoch_utc=None, *, config_path=None, make_plot=True, reference_paths=None):
    config = load_config(config_path, epoch_utc)
    epoch_utc = config["epoch_utc"]
    duration_days = config["duration_days"]
    duration = duration_days * SECONDS_PER_DAY
    sat = config["spacecraft"]
    flags = config["perturbations"]
    output = config["output"]
    isolation_days = config["isolation_days"]

    model_duration = max(duration, isolation_days * SECONDS_PER_DAY)
    reference_settings = config["reference"]
    paths = reference_settings["paths"] if reference_paths is None else reference_paths
    windows = reference_settings["hours"]
    reference = None
    if paths:
        print("Loading Sentinel-1A orbit reference...", flush=True)
        reference = load_reference_arc(paths, min(duration, windows[-1] * SECONDS_PER_HOUR),
                                       reference_settings["start_utc"])
        epoch_utc = config["epoch_utc"] = reference.epoch
    epoch_days = epoch_offset_days(epoch_utc, model_duration)

    earth_gravity = None
    if config["gravity_model"] == "egm2008":
        earth_gravity = EGM2008Gravity(epoch_utc, model_duration)
    surface_models = build_surface_models(config, model_duration, earth_gravity)
    mu = MU if earth_gravity is None else earth_gravity.mu
    if reference is None:
        orbit = config["orbit"]
        a0 = orbit["semi_major_axis_km"] * 1e3
        e0 = orbit["eccentricity"]
        if not np.isfinite(a0) or a0 * (1.0 - e0) <= R_EARTH:
            raise ValueError("The orbit's perigee must be above the Earth's equatorial radius.")
        angles = np.radians([orbit[key] for key in ("inclination_deg", "raan_deg",
                                                   "argument_of_perigee_deg", "true_anomaly_deg")])
        position0, velocity0 = oe2rv(a0, e0, *angles, mu=mu)
    else:
        position0, velocity0 = reference.positions[0], reference.velocities[0]
    initial_state = np.concatenate((position0, velocity0))
    orbit_event = make_orbit_event(position0, velocity0)
    shadow = partial(shadow_event, epoch_days=epoch_days)
    events = (shadow, orbit_event)
    if output["energy_budget"] and flags["SRP"]:
        events += (partial(shadow, contact=-1), partial(shadow, contact=1))

    zonal = ", ".join(term for term in ZONAL_TERMS if flags[term])
    gravity_label = "EGM2008 (20 × 20)" if earth_gravity is not None else zonal or "Central only"
    atmosphere = "NRLMSIS 2.0" if config["atmosphere_model"] == "nrlmsis2" else "Harris–Priester"
    spacecraft = "Sentinel-1A box and solar wings" if config["spacecraft_model"] == "sentinel1a" else "Constant mass and areas"
    initial_source = "Configured orbit elements"
    reference_status = "Off (set reference.paths or pass --reference)"
    if reference is not None:
        initial_source = "Observed position and velocity"
        reference_status = (f"{reference.file_count} file(s), "
                            f"{reference.available_seconds / SECONDS_PER_HOUR:,.3f} h contiguous")
    print_table(f"Two-Body Orbit Simulator v{VERSION}", ("Setting", "Value"), [
        ("Start (UTC)", epoch_utc.isoformat()),
        ("Duration", f"{duration_days:g} days"),
        ("Initial state", initial_source),
        ("Gravity", gravity_label),
        ("Drag", atmosphere if flags["drag"] else "Off"),
        ("SRP", "On" if flags["SRP"] else "Off"),
        ("Spacecraft", spacecraft),
        ("Reference", reference_status),
    ])

    if isolation_days:
        run_isolation(initial_state, sat, flags, epoch_days, isolation_days, config["solver"], orbit_event,
                      earth_gravity, surface_models)

    print("Integrating orbit...", flush=True)
    time_start = perf_counter()
    solution = propagate(
        initial_state, duration, sat, flags, epoch_days, **config["solver"],
        events=events, earth_gravity=earth_gravity, surface_models=surface_models,
    )
    elapsed = perf_counter() - time_start
    times = solution.t
    positions, velocities = solution.y[:3].T, solution.y[3:].T
    altitude_km = (np.linalg.norm(positions, axis=1) - R_EARTH) / 1e3
    a, e, inc, raan, omega, nu = batch_rv2oe(positions, velocities, mu).T
    raan_deg = np.degrees(np.unwrap(raan))
    mean_change = orbit_mean_change(solution, solution.t_events[1], mu)
    eclipse_seconds, _ = eclipse_statistics(solution, shadow)

    rows = [
        ("Integration", f"{elapsed:.2f} s / {len(times) - 1:,} steps"),
        ("Altitude range", f"{altitude_km.min():.3f} to {altitude_km.max():.3f} km"),
        ("Final altitude", f"{altitude_km[-1]:.3f} km"),
        ("Final semi-major axis", f"{a[-1] / 1e3:.3f} km"),
        ("Final eccentricity", f"{e[-1]:.7f}"),
        ("Final inclination (J2000)", f"{np.degrees(inc[-1]):.6f} deg"),
        ("RAAN drift (J2000)", f"{(raan_deg[-1] - raan_deg[0]) / duration_days:+.6f} deg/day"),
        ("Eclipse (<50% illumination)", f"{100 * eclipse_seconds / duration:.2f}%"),
    ]
    if mean_change is not None:
        a_change, _, perigee_change, altitude_change = mean_change
        rows.extend((
            ("Mean Δa (last vs first orbit)", f"{a_change:+.1f} m"),
            ("Mean Δperigee", f"{perigee_change:+.1f} m"),
            ("Mean Δaltitude", f"{altitude_change:+.1f} m"),
        ))
    print_table("Simulation results", ("Metric", "Value"), rows)
    if reference is not None:
        print_reference_accuracy(solution, reference, windows)

    plot_enabled = make_plot and (output["save_plot"] or output["show_plot"])
    if plot_enabled or output["energy_budget"]:
        energy = specific_mechanical_energy(positions, velocities, flags, times=times, earth_gravity=earth_gravity)
    if output["energy_budget"]:
        work = nonconservative_work(solution, sat, flags, epoch_days, solution.t_events[2:],
                                    earth_gravity=earth_gravity, surface_models=surface_models)
        delta = energy[-1] - energy[0]
        rows = [("Specific energy change", f"{delta:+.6f}"),
                ("Energy balance residual", f"{delta - work.sum():+.6e}")]
        if flags["drag"]:
            rows.append(("Drag work", f"{work[0]:+.6f}"))
        if flags["SRP"]:
            rows.append(("SRP work", f"{work[1]:+.6f}"))
        if earth_gravity is not None:
            rows.append(("Rotating gravity work", f"{work[2]:+.6f}"))
        print_table("Energy budget", ("Metric", "Value [J/kg]"), rows, right=(1,))
    if plot_enabled:
        diagnostics = (
            ("Altitude [km]", altitude_km),
            ("Speed [m/s]", np.linalg.norm(velocities, axis=1)),
            ("Osculating semi-major axis [km]", a / 1e3),
            ("Eccentricity", e),
            ("Inclination [deg]", np.degrees(inc)),
            ("RAAN, unwrapped [deg]", raan_deg),
            ("Orbital phase [deg]", np.degrees(omega + nu) % 360),
            ("Specific energy [MJ/kg]", energy / 1e6),
        )
        plot_orbit(times, positions, diagnostics, f"Orbit over {duration_days:g} days | {gravity_label}", output)


def cli():
    parser = argparse.ArgumentParser(description="Propagate a bound Earth orbit.")
    parser.add_argument("--config", type=Path, help="JSON configuration (defaults to orbit_settings.json).")
    parser.add_argument("--no-plot", action="store_true", help="Run without saving or displaying a plot.")
    parser.add_argument("--reference", type=Path, nargs="+", help="Sentinel-1A .EOF files or directories for error reporting.")
    args = parser.parse_args()
    default_path = Path(__file__).with_name("orbit_settings.json")
    config_path = args.config
    if config_path is None and default_path.is_file():
        config_path = default_path
    try:
        main(config_path=config_path, make_plot=not args.no_plot, reference_paths=args.reference)
    except (ImportError, OSError, ValueError, RuntimeError, ParseError) as exc:
        parser.exit(1, f"Simulation error: {exc}\n")


if __name__ == "__main__":
    cli()
