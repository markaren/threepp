"""The humanoid's body: white shells over a dark flexible under-body, drawn as distance shapes.

Every part is a closed shape in the modelling pose of rig.py. Left parts are built once and
mirrored. A shell follows one bone rigidly; the under-body ("suit") is skinned smoothly.
"""
import math

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

import rig as R
from sdf import (DEV, T, Loft, capsule, cut, disc, ellipsoid, halfspace, ring, rmax, rmin, smax, smin, sphere)

A, O, F = R.ARM_DIR, R.ARM_OUT, R.FWD
X, Y, Z = np.eye(3)
EDGE = 0.0035     # bevel of the shell edges
GAP = 0.0022      # half the gap between two shells


def arm(v, u=0.0, w=0.0):
    return R.SHOULDER + v * A + u * O + w * F


def fore(v, u=0.0, w=0.0):
    return R.ELBOW + v * A + u * O + w * F


def hand(v, u=0.0, w=0.0):
    return R.WRIST + v * A + u * O + w * F


def mirrored(f):
    def g(p):
        return f(p * T([-1, 1, 1]))
    return g


def symmetric_point(p):
    return torch.cat([p[:, :1].abs(), p[:, 1:]], 1)


def symmetric(f):
    """Evaluates f on |x|."""
    def g(p):
        return f(symmetric_point(p))
    return g


# =================================================================================== under-body

TORSO = Loft([0, 0, 0], X, Y, Z, [
    # y      cx  cz      rx     rz     n
    (0.840, 0, -0.004, 0.060, 0.058, 2.0),
    (0.880, 0, -0.006, 0.116, 0.088, 2.1),
    (0.930, 0, -0.008, 0.146, 0.100, 2.2),
    (0.985, 0, -0.005, 0.145, 0.097, 2.2),
    (1.050, 0, 0.000, 0.131, 0.089, 2.3),
    (1.105, 0, 0.001, 0.126, 0.086, 2.3),
    (1.170, 0, -0.001, 0.131, 0.088, 2.3),
    (1.250, 0, -0.005, 0.147, 0.095, 2.3),
    (1.330, 0, -0.009, 0.158, 0.099, 2.4),
    (1.395, 0, -0.014, 0.152, 0.093, 2.4),
    (1.440, 0, -0.018, 0.122, 0.078, 2.3),
    (1.478, 0, -0.020, 0.090, 0.067, 2.1),
    (1.510, 0, -0.019, 0.069, 0.062, 2.0),
])
NECK_AXIS = np.array([0, 0.092, 0.014]) / math.hypot(0.092, 0.014)
NECK = Loft([0, 1.455, -0.026], X, NECK_AXIS, np.cross(X, NECK_AXIS), [
    (0.000, 0, 0.000, 0.070, 0.065, 2.0),
    (0.040, 0, 0.000, 0.0625, 0.0610, 2.0),
    (0.075, 0, 0.001, 0.0585, 0.0590, 2.0),
    (0.125, 0, 0.004, 0.0575, 0.0595, 2.0),
])
UPPER = Loft(R.SHOULDER, O, A, F, [
    (-0.050, 0, 0, 0.044, 0.044, 2.0),
    (0.000, 0, 0.000, 0.052, 0.051, 2.0),
    (0.060, 0, 0.001, 0.047, 0.050, 2.1),
    (0.130, 0, 0.003, 0.041, 0.047, 2.1),
    (0.200, 0, 0.002, 0.037, 0.042, 2.1),
    (0.282, 0, 0.000, 0.034, 0.037, 2.0),
    (0.320, 0, 0.000, 0.034, 0.037, 2.0),
])
FORE = Loft(R.ELBOW, O, A, F, [
    (-0.040, 0, 0, 0.034, 0.037, 2.0),
    (0.000, 0, 0.000, 0.034, 0.037, 2.0),
    (0.050, 0, 0.001, 0.037, 0.043, 2.1),
    (0.100, 0, 0.001, 0.035, 0.041, 2.1),
    (0.170, 0, 0.000, 0.028, 0.034, 2.1),
    (0.225, 0, 0.000, 0.022, 0.028, 2.1),
    (0.252, 0, 0.000, 0.020, 0.026, 2.1),
    (0.275, 0, 0.000, 0.019, 0.027, 2.1),
])
LEG_U, LEG_V = X, -Y
THIGH = Loft(R.HIP, LEG_U, LEG_V, F, [
    (-0.060, -0.010, -0.004, 0.054, 0.070, 2.0),
    (0.000, -0.008, -0.003, 0.068, 0.082, 2.1),
    (0.080, -0.002, 0.002, 0.073, 0.084, 2.1),
    (0.170, 0.003, 0.006, 0.068, 0.077, 2.1),
    (0.270, 0.004, 0.007, 0.057, 0.064, 2.1),
    (0.350, 0.005, 0.006, 0.048, 0.053, 2.1),
    (0.430, 0.005, 0.006, 0.043, 0.047, 2.0),
    (0.480, 0.005, 0.004, 0.043, 0.046, 2.0),
])
CALF = Loft(R.KNEE, LEG_U, LEG_V, F, [
    (-0.050, 0, 0.001, 0.042, 0.046, 2.0),
    (0.000, 0, 0.000, 0.043, 0.047, 2.0),
    (0.055, 0.002, -0.009, 0.046, 0.051, 2.1),
    (0.115, 0.004, -0.016, 0.0490, 0.0560, 2.1),
    (0.190, 0.003, -0.017, 0.0430, 0.0505, 2.1),
    (0.280, 0.002, -0.017, 0.0335, 0.0400, 2.0),
    (0.360, 0.003, -0.020, 0.0295, 0.0350, 2.0),
    (0.423, 0.003, -0.021, 0.0300, 0.0355, 2.0),
    (0.450, 0.003, -0.021, 0.0300, 0.0355, 2.0),
])


def ribs(v, v0, v1, pitch, depth):
    """A corrugation between v0 and v1 that fades out at both ends."""
    fade = torch.clamp((v - v0) / 0.015, 0, 1) * torch.clamp((v1 - v) / 0.015, 0, 1)
    c = torch.cos(2 * math.pi * (v - v0) / pitch)
    return -depth * fade * (0.5 + 0.5 * c) ** 2


def cap(loft, p, v0, v1, r):
    v = loft.coords(p)[1]
    return rmax(loft(p), torch.maximum(v0 - v, v - v1), r)


def suit_torso(p):
    y = p[:, 1]
    d = rmax(TORSO(p, grow=ribs(y, 1.030, 1.225, 0.0240, 0.0050)), torch.maximum(0.846 - y, y - 1.505), 0.01)
    n = NECK(p, grow=ribs(NECK.coords(p)[1], 0.032, 0.096, 0.0150, 0.0036))
    v = NECK.coords(p)[1]
    n = rmax(n, torch.maximum(0.004 - v, v - 0.121), 0.01)
    return smin(d, n, 0.02)


def suit_leg(p):
    th = cap(THIGH, p, -0.055, 0.470, 0.012)
    v = CALF.coords(p)[1]
    ca = rmax(CALF(p, grow=ribs(v, 0.352, 0.432, 0.0135, 0.0030)), torch.maximum(-0.045 - v, v - 0.445), 0.012)
    return smin(th, ca, 0.016)


def suit_arm(p):
    up = cap(UPPER, p, -0.045, 0.315, 0.012)
    fo = cap(FORE, p, -0.035, 0.270, 0.010)
    return smin(up, fo, 0.014)


def suit(p):
    """Torso, arms and legs as one body (evaluated on the left half)."""
    d = suit_torso(p)
    d = smin(d, suit_leg(p), 0.030)
    return smin(d, suit_arm(p), 0.030)


# ======================================================================================== torso

COLLAR_C, COLLAR_AX, COLLAR_R = np.array([0, 1.487, -0.0225]), np.array([0, 0.972, 0.235]), 0.0735

CHEST = Loft([0, 0, 0], X, Y, Z, [
    (1.160, 0, -0.004, 0.134, 0.093, 2.4),
    (1.220, 0, -0.006, 0.147, 0.100, 2.5),
    (1.290, 0, -0.007, 0.164, 0.104, 2.6),
    (1.350, 0, -0.007, 0.179, 0.101, 2.7),
    (1.395, 0, -0.011, 0.184, 0.097, 2.7),
    (1.435, 0, -0.017, 0.170, 0.087, 2.6),
    (1.466, 0, -0.022, 0.132, 0.080, 2.5),
    (1.495, 0, -0.024, 0.094, 0.072, 2.2),
    (1.520, 0, -0.024, 0.078, 0.068, 2.0),
])
NAPE_N = np.array([0.0, 0.77, -0.64]) / math.hypot(0.77, 0.64)


def chest_form(p):
    """A flat breastplate; the relief is in the back: trapezius, shoulder blades and the furrow between them."""
    d = CHEST(p)
    # from the neck out to the shoulder: a slope that ends level with the ball of the arm
    d = smin(d, capsule(symmetric_point(p), [0.050, 1.470, -0.034], [0.138, 1.437, -0.022], 0.036, 0.031), 0.030)
    neck = [ellipsoid(p, [side * 0.034, 1.446, -0.061], [0.088, 0.056, 0.047]) for side in (1, -1)]
    d = smin(d, smin(*neck, 0.030), 0.045)
    d = smin(d, ellipsoid(p, [0.082, 1.365, -0.070], [0.070, 0.085, 0.050]), 0.045)
    d = smin(d, ellipsoid(p, [0, 1.400, -0.064], [0.060, 0.120, 0.044]), 0.045)
    d = smax(d, -capsule(p, [0, 1.24, -0.174], [0, 1.41, -0.158], 0.034), 0.035)            # ends below the collar
    d = smax(d, (p - T([0, 1.509, -0.109])) @ T(NAPE_N), 0.018)          # falls away behind the collar
    return smax(d, (p - T(COLLAR_C)) @ T(COLLAR_AX) - 0.0035, 0.018)     # level with the collar


# half-width of the centre plate by height
PLATE = PchipInterpolator([1.10, 1.200, 1.290, 1.385, 1.435, 1.480, 1.60], [0.048, 0.052, 0.067, 0.088, 0.070, 0.050, 0.050])
PLATE_Y = np.linspace(1.10, 1.60, 8192)
PLATE_X = T(PLATE(PLATE_Y))


def plate_edge(p):
    """Distance to the seam between the centre plate and the side plates, positive outside."""
    t = torch.clamp((p[:, 1] - 1.10) / 0.50, 0, 1) * 8191
    i = torch.clamp(t.long(), max=8190)
    f = t - i
    c = PLATE_X[i] * (1 - f) + PLATE_X[i + 1] * f
    slope = (PLATE_X[i + 1] - PLATE_X[i]) * (8191 / 0.50)
    return (p[:, 0].abs() - c) / torch.sqrt(1 + slope ** 2)


SOCKET = 0.0700


def chest_region(p, neck=0.060):
    """What the torso shell leaves out: arm sockets, neck (that deep), waist."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    d = chest_form(p)
    # The socket is a ball around the shoulder joint, so the round shoulder turns in it freely.
    d = cut(d, capsule(p, R.SHOULDER, R.SHOULDER + [0.12, -0.075, 0], SOCKET, SOCKET + 0.012), EDGE)
    d = cut(d, disc(p, COLLAR_C, COLLAR_AX, COLLAR_R + 0.0095, neck, 0.002), EDGE)
    front = torch.clamp((z + 0.02) / 0.08, 0, 1)
    low = 1.196 + front * 0.034 * torch.clamp(1 - (x / 0.125) ** 2, min=0) ** 1.5 + 0.012 * torch.clamp(x / 0.14, 0, 1) ** 2
    return rmax(d, (low - y) * 0.95, EDGE)


SIDE_N = np.array([0.0, 0.20, 1.0])
SIDE_N = SIDE_N / np.linalg.norm(SIDE_N)


def side_plane(p):
    """Positive in front of the line down the flank."""
    return (p - T([0, 1.33, -0.024])) @ T(SIDE_N)


SEAM = 0.0012     # half a seam between two plates of one shell
INLAY = 0.0019    # half of one with a strip of metal in it


def flank_gap(p):
    """Half the gap between front and back: a channel down the flank, a seam over the shoulder."""
    return 0.0025 + 0.0055 * torch.clamp((1.42 - p[:, 1]) / 0.10, 0, 1)


def chest_front(p):
    """Everything in front of the flank line."""
    return rmax(chest_region(p), -side_plane(p) + flank_gap(p), EDGE)


def chest_side(p):
    """The left side plate."""
    return rmax(chest_front(p), -plate_edge(p) + INLAY, 0.0016)


def chest_plate(p):
    """The breastplate between the side plates, a little proud of them."""
    d = rmax(chest_front(p) - 0.0008, plate_edge(p) + INLAY, 0.0016)
    return cut(d, light_slot(p, 0.0018), 0.0014)


def chest_inlay(p):
    """The strips of metal in the two seams of the breast."""
    return rmax(chest_front(p) + 0.0006, plate_edge(p).abs() - INLAY + 0.0002, 0.0005)


def chest_back(p):
    """The back, one plate from flank to flank."""
    return rmax(chest_region(p, 0.013), side_plane(p) + flank_gap(p), EDGE)


def light_slot(p, grow=0.0):
    """A short horizontal bar high on the chest."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    q = torch.sqrt(torch.clamp(x.abs() - 0.0190, min=0) ** 2 + (y - 1.400) ** 2 + 1e-12) - 0.0024 - grow
    return torch.maximum(q, 0.04 - z)


def chest_light(p):
    return rmax(chest_form(p) + 0.0004, light_slot(p), 0.0012)


def collar(p):
    """The ring the neck comes out of."""
    return ring(p, COLLAR_C, COLLAR_AX, COLLAR_R, 0.015, 0.0130, 0.0050)


def abs_plate(y0, y1, half):
    def f(p):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        d = TORSO(p, grow=0.0042)
        half_y = half + 0.10 * (y - (y0 + y1) / 2)      # wider at the top
        m = (y1 - y0) / 2
        # a rounded tile, seen from the front
        qx = torch.clamp(x.abs() - (half_y - 0.012), min=0)
        qy = torch.clamp((y - (y0 + y1) / 2).abs() - (m - 0.012), min=0)
        tile = torch.sqrt(qx ** 2 + qy ** 2 + 1e-12) - 0.012
        tile = torch.maximum(tile, torch.maximum(x.abs() - half_y, (y - (y0 + y1) / 2).abs() - m))
        return rmax(rmax(d, tile, EDGE), 0.02 - z, 0.002)
    return f


PELVIS = Loft([0, 0, 0], X, Y, Z, [
    (0.800, 0, -0.004, 0.050, 0.060, 2.0),
    (0.850, 0, -0.005, 0.098, 0.088, 2.2),
    (0.900, 0, -0.007, 0.145, 0.106, 2.3),
    (0.950, 0, -0.008, 0.165, 0.112, 2.4),
    (1.000, 0, -0.005, 0.160, 0.107, 2.4),
    (1.040, 0, -0.002, 0.146, 0.100, 2.3),
    (1.080, 0, 0.000, 0.138, 0.094, 2.2),
])


def pelvis(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    d = PELVIS(p)
    d = smin(d, ellipsoid(p, [0.064, 0.925, -0.062], [0.068, 0.068, 0.058]), 0.03)   # glutes
    # waistband: dips in front and back, high on the hips
    top = 1.012 + 0.020 * torch.clamp(x / 0.13, 0, 1) ** 2
    d = rmax(d, y - top, EDGE)
    # leg openings: the thigh turns about the hip, so the opening is a cone around it
    leg = capsule(p, R.HIP + [0.012, -0.030, 0.0], R.HIP + [0.060, -0.200, 0.0], 0.0905, 0.135)
    d = cut(d, leg, EDGE)
    return rmax(d, 0.852 - y, EDGE)


def hip_edge(p):
    """Distance to the seam between the middle of the hips and their sides, positive outside."""
    t = torch.clamp((p[:, 1] - 0.852) / 0.175, 0, 1)
    return (p[:, 0].abs() - (0.052 + 0.042 * t ** 1.4)) * 0.93


def hip_side(p):
    return rmax(pelvis(p), -hip_edge(p) + INLAY, 0.0016)


def hip_middle(p):
    return rmax(pelvis(p) + 0.0022, hip_edge(p) + INLAY, 0.0016)


# ========================================================================================= head

# The head is drawn about this point and set on its joint HEAD_SIZE times as large.
HEAD_AT = np.array([0, 1.596, -0.006])
HEAD_SIZE = 1.08


def head_form(p):
    skull = ellipsoid(p, [0, 1.712, -0.006], [0.0770, 0.0890, 0.0985])
    jaw = ellipsoid(p, [0, 1.652, 0.026], [0.0560, 0.0680, 0.0640])
    d = smin(skull, jaw, 0.055)
    # flatten the face a little and the temples
    d = smax(d, p[:, 2] - 0.0905, 0.030)
    return smax(d, p[:, 0].abs() - 0.0740, 0.022)


def visor_mask(p, grow=0.0):
    """The face opening, seen from the front: a rounded shield that narrows to the chin."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    t = torch.clamp((y - 1.625) / 0.12, 0, 1)
    half = 0.0430 + 0.0215 * torch.sin(t * math.pi * 0.5) + grow
    a = torch.clamp(x.abs() / half, min=1e-5)
    b = torch.clamp((y - 1.6865).abs() / (0.0585 + grow), min=1e-5)
    m = (a ** 3.2 + b ** 3.2) ** (1 / 3.2)
    return torch.maximum((m - 1.0) * 0.05, 0.004 - z)


def head_shell(p):
    d = cut(head_form(p), visor_mask(p, 0.0016), 0.0030)
    d = cut(d, capsule(p, [0, 1.52, -0.018], [0, 1.612, -0.006], 0.070, 0.0555), 0.0030)      # neck opening
    d = cut(d, disc(p, [0.086, 1.694, -0.0135], X, 0.0245, 0.020, 0.002), 0.0020)           # ear recess
    return d


def crown_seam(p):
    """Positive in front of a line from ear to ear over the crown."""
    return p[:, 2] + 0.016 + 0.10 * (p[:, 1] - 1.72)


def head_front(p):
    return rmax(head_shell(p), -crown_seam(p) + 0.0011, 0.0018)


def head_back(p):
    return rmax(head_shell(p), crown_seam(p) + 0.0011, 0.0018)


def head_core(p):
    """What is visible behind the gaps of the head."""
    d = head_form(p) + 0.0060
    return cut(d, capsule(p, [0, 1.50, -0.020], [0, 1.600, -0.006], 0.060, 0.047), 0.003)


def visor(p):
    glass = head_form(p) + 0.0014
    return rmax(glass, visor_mask(p, -0.0008), 0.0026)


def eye(p):
    """One eye, left: an upright rounded bar, flush with the glass."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    q = torch.sqrt((x - 0.0235) ** 2 + torch.clamp((y - 1.700).abs() - 0.0085, min=0) ** 2 + 1e-12) - 0.0036
    return rmax(head_form(p) + 0.0008, torch.maximum(q, 0.02 - z), 0.0010)


def ear(p):
    return rmax(disc(p, [0.0730, 1.694, -0.0135], X, 0.0225, 0.0060, 0.0022),
                -disc(p, [0.0800, 1.694, -0.0135], X, 0.0130, 0.0035, 0.001), 0.0012)


def ear_light(p):
    return ring(p, [0.0765, 1.694, -0.0135], X, 0.0112, 0.0026, 0.0012, 0.0006)


# ========================================================================================== arm

def shoulder_cap(p):
    """A ball in the chest's socket that runs out into the upper arm."""
    u, v, w = UPPER.coords(p)
    ball = sphere(p, R.SHOULDER, SOCKET - 0.0035)
    # Only the sleeve makes room for the ribs. The ball stays whole: raised, the arm shows all of it.
    armpit = capsule(p, arm(0.030, -0.120), arm(0.120, -0.095), 0.066, 0.056)
    sleeve = cut(rmax(UPPER(p, grow=0.0085), -v, 0.01), armpit, EDGE)
    return rmax(smin(ball, sleeve, 0.024), v - 0.092 - 0.10 * u, EDGE)      # lower edge, lower on the outside


def arm_band(p):
    """The metal ring under the shoulder."""
    u, v, w = UPPER.coords(p)
    return rmax(UPPER(p, grow=0.0072), (v - 0.0955 - 0.10 * u).abs() - 0.0022, 0.0008)


def arm_shell(p):
    u, v, w = UPPER.coords(p)
    d = UPPER(p, grow=0.0070)
    d = rmax(d, -(v - 0.099 - 0.10 * u), EDGE)
    # the lower edge rises in front, where the forearm folds up
    return rmax(d, v - 0.236 + 0.30 * torch.clamp(w, min=0), EDGE)


def elbow_disc(p):
    d = disc(p, arm(R.UPPERARM), O, 0.0275, 0.0405, 0.0035)
    d = cut(d, disc(p, arm(R.UPPERARM, 0.0440), O, 0.0165, 0.0055, 0.001), 0.0015)
    return cut(d, disc(p, arm(R.UPPERARM, -0.0440), O, 0.0165, 0.0055, 0.001), 0.0015)


def fore_shell(p):
    u, v, w = FORE.coords(p)
    d = FORE(p, grow=0.0065)
    d = rmax(d, 0.040 + 0.52 * torch.clamp(w + 0.010, min=-0.02) - v, EDGE)
    d = rmax(d, v - 0.222, EDGE)
    return d


def fore_outer(p):
    return rmax(fore_shell(p), -(FORE.coords(p)[0] - 0.004) + 0.0012, 0.0020)


def fore_inner(p):
    return rmax(fore_shell(p), (FORE.coords(p)[0] - 0.004) + 0.0012, 0.0020)


def wrist_ring(p):
    u, v, w = FORE.coords(p)
    d = rmax(FORE(p, grow=0.0040), (v - 0.2335).abs() - 0.0050, 0.0022)
    return d


# ========================================================================================= hand

PALM = Loft(R.WRIST, O, A, F, [
    (-0.012, 0, 0.000, 0.0165, 0.0230, 2.2),
    (0.010, 0, 0.000, 0.0160, 0.0265, 2.4),
    (0.035, 0, 0.001, 0.0150, 0.0345, 2.8),
    (0.065, 0, 0.000, 0.0140, 0.0395, 3.0),
    (0.092, 0, -0.001, 0.0120, 0.0395, 3.0),
    (0.104, 0, -0.001, 0.0105, 0.0385, 3.0),
])


def palm(p):
    v = PALM.coords(p)[1]
    d = rmax(PALM(p), torch.maximum(-0.010 - v, v - 0.098 + 6.0 * (PALM.coords(p)[2] - 0.006) ** 2), 0.006)
    ball = ellipsoid(p, hand(0.038, -0.011, 0.021), [0.017, 0.030, 0.017])
    return smin(d, ball, 0.012)


def hand_plate(p):
    """The shell on the back of the hand."""
    u, v, w = PALM.coords(p)
    d = PALM(p, grow=0.0040)
    d = rmax(d, -(u - 0.0030), 0.0020)
    d = rmax(d, torch.maximum(0.018 - v, v - 0.086 + 6.0 * (w - 0.006) ** 2), 0.0030)
    return rmax(d, (w - 0.0005).abs() - 0.0345, 0.0030)


def finger_parts(name):
    """(bone, shape, lo, hi) of every phalanx, as rounded segments with a visible joint."""
    side, dist, seg = R.FINGERS[name]
    r0 = {"index": 0.0093, "middle": 0.0095, "ring": 0.0091, "pinky": 0.0081}[name]
    start = hand(dist, 0.0, side)
    return _digit(name, start, A, seg, r0, O)


def thumb_parts():
    return _digit("thumb", R.THUMB_BASE, R.THUMB_DIR, R.THUMB, 0.0112,
                  np.cross(np.cross(R.THUMB_DIR, O), R.THUMB_DIR))


def _digit(name, start, direction, seg, r0, dorsal):
    parts = []
    p0 = np.asarray(start, float)
    lateral = np.cross(direction, dorsal)
    for i, length in enumerate(seg):
        ra, rb = r0 * (1 - 0.10 * i), r0 * (1 - 0.10 * (i + 1))
        last = i == len(seg) - 1
        a = p0 + direction * (0.0035 if i else -0.004)
        b = p0 + direction * (length - (0.0035 if not last else rb * 0.95))
        keys = [(0.0, 0, 0, ra, ra, 2.5), (1.0 * np.linalg.norm(b - a), 0, 0, rb, rb, 2.5)]
        loft = Loft(a, lateral / np.linalg.norm(lateral), direction, dorsal / np.linalg.norm(dorsal), keys)
        L = float(np.linalg.norm(b - a))

        def seg_shape(p, loft=loft, L=L, ra=ra, rb=rb, last=last):
            v = loft.coords(p)[1]
            if last:
                tip = loft.o + loft.V * (L - 0.15 * rb)
                body = rmax(loft(p), torch.maximum(-v, v - L + 0.15 * rb), 0.0025)
                return smin(body, torch.linalg.norm((p - tip) * 1.0, dim=1) - rb * 0.99, 0.002)
            return rmax(loft(p), torch.maximum(-v, v - L), 0.0025)

        def joint(p, c=p0.copy(), r=ra * 0.86):
            return sphere(p, c, r)

        lo = np.minimum(a, b) - 0.016
        hi = np.maximum(a, b) + 0.016
        parts.append((f"{name}_0{i + 1}", seg_shape, joint if i else None, lo, hi))
        p0 = p0 + direction * length
    return parts


# ========================================================================================== leg

def thigh_shell(p):
    u, v, w = THIGH.coords(p)
    d = THIGH(p, grow=0.0095, grow_v=lambda t: -0.010 * torch.clamp(t - 0.16, 0, 0.30))
    d = smin(d, ellipsoid(p, R.HIP + [0.030, -0.105, 0.030], [0.052, 0.115, 0.058]), 0.03)
    # upper edge: high on the outside, low inside and in front so the hip can fold
    top = 0.052 - 0.62 * torch.clamp(u, -0.06, 0.08) + 0.38 * torch.clamp(w, min=0) + 0.10 * torch.clamp(-w, min=0)
    d = rmax(d, (top - v) * 0.82, EDGE)
    # lower edge: over the knee in front, cut back behind it
    low = 0.362 + 0.34 * torch.clamp(w, -0.05, 0.02)
    d = rmax(d, (v - low) * 0.95, EDGE)
    return d


def thigh_side(p):
    """Positive in front of the line down the outside of the thigh."""
    return p[:, 2] - (R.HIP[2] - 0.004) - 0.05 * (R.HIP[1] - p[:, 1])


def thigh_front(p):
    return rmax(thigh_shell(p), -thigh_side(p) + 0.0013, 0.0022)


def thigh_back(p):
    return rmax(thigh_shell(p), thigh_side(p) + 0.0013, 0.0022)


def knee_disc(p):
    c = R.KNEE + [0.003, 0, 0.002]
    d = disc(p, c, X, 0.0325, 0.0500, 0.0040)
    d = cut(d, disc(p, c + [0.054, 0, 0], X, 0.0200, 0.0060, 0.001), 0.0015)
    return cut(d, disc(p, c - [0.054, 0, 0], X, 0.0200, 0.0060, 0.001), 0.0015)


def shin_shell(p):
    """The lower leg's shell; in front it runs up over the knee as a guard."""
    u, v, w = CALF.coords(p)
    d = CALF(p, grow=0.0092, grow_v=lambda t: -0.016 * torch.clamp(t - 0.16, 0, 0.30))
    d = smin(d, capsule(p, R.KNEE + [0.002, -0.090, 0.028], R.KNEE + [0.003, -0.280, 0.000], 0.0190, 0.0130), 0.03)
    guard = ellipsoid(p, R.KNEE + [0.003, -0.016, 0.004], [0.0480, 0.0850, 0.0590])
    d = smin(d, guard, 0.022)
    # upper edge: a tongue over the knee in front, below the crease behind
    tongue = torch.clamp((w - 0.012) / 0.028, 0, 1)
    tongue = tongue * tongue * (3 - 2 * tongue)
    top = 0.052 + 0.55 * torch.clamp(-w - 0.004, min=0) - 0.092 * tongue
    d = rmax(d, (top - v) * 0.60, EDGE)
    return rmax(d, v - 0.370 + 0.30 * torch.clamp(w + 0.02, min=0), EDGE)


def shin_front(p):
    return rmax(shin_shell(p), -(p[:, 2] - (R.KNEE[2] - 0.014)) + GAP * 0.6, 0.0022)


def shin_back(p):
    return rmax(shin_shell(p), (p[:, 2] - (R.KNEE[2] - 0.014)) + GAP * 0.6, 0.0022)


# ========================================================================================= foot

FOOT = Loft([R.ANKLE[0], 0.0, 0.0], X, Z, Y, [
    # z       cx     cy     rx     ry     n
    (-0.085, 0.000, 0.034, 0.026, 0.034, 2.4),
    (-0.060, 0.000, 0.037, 0.0345, 0.040, 2.5),
    (-0.020, 0.000, 0.042, 0.0365, 0.047, 2.4),
    (0.020, 0.001, 0.038, 0.0385, 0.043, 2.4),
    (0.065, 0.003, 0.031, 0.0430, 0.034, 2.5),
    (0.112, 0.006, 0.025, 0.0475, 0.0265, 2.6),
    (0.155, 0.005, 0.0215, 0.0450, 0.0215, 2.6),
    (0.190, 0.002, 0.019, 0.0350, 0.0180, 2.4),
    (0.205, 0.001, 0.018, 0.0240, 0.0160, 2.2),
])
SOLE_TOP = 0.0165


def foot_form(p):
    v = FOOT.coords(p)[1]
    d = rmax(FOOT(p), torch.maximum(-0.080 - v, v - 0.200), 0.013)
    # ankle collar rising to the shin
    d = smin(d, capsule(p, [R.ANKLE[0] + 0.001, 0.060, -0.026], [R.ANKLE[0] + 0.002, 0.092, -0.028], 0.0375, 0.0345), 0.022)
    return rmax(d, 0.0015 - p[:, 1], 0.004)


def toe_split(p):
    """Positive towards the toes; the foot bends along this line."""
    return (p - T([R.BALL[0], 0.024, R.BALL[2] - 0.002])) @ T([0.10, 0.12, 1.0])


def foot_shell(p):
    y = p[:, 1]
    d = rmax(foot_form(p), SOLE_TOP + 0.0016 - y, 0.0024)
    d = cut(d, capsule(p, [R.ANKLE[0] + 0.001, 0.088, -0.026], [R.ANKLE[0] + 0.002, 0.150, -0.026], 0.0305, 0.040), 0.0030)
    # the collar is lower in front
    d = rmax(d, y - 0.104 + 0.55 * torch.clamp(p[:, 2] + 0.030, min=0), 0.0030)
    return rmax(d, toe_split(p) + 0.0030, 0.0030)


def toe_shell(p):
    d = rmax(foot_form(p), SOLE_TOP + 0.0016 - p[:, 1], 0.0024)
    return rmax(d, -toe_split(p) + 0.0030, 0.0030)


def sole(p):
    y = p[:, 1]
    d = rmax(foot_form(p) - 0.0015, y - SOLE_TOP, 0.0020)
    return d


def sole_back(p):
    return rmax(sole(p), toe_split(p) + 0.0008, 0.0015)


def sole_front(p):
    return rmax(sole(p), -toe_split(p) + 0.0008, 0.0015)


def foot_core(p):
    d = foot_form(p) + 0.0055
    return rmax(d, 0.006 - p[:, 1], 0.002)


# ======================================================================================= hidden

# Around a joint the shells open as it bends: nothing is left out this far from it.
BENDS = ((R.HIP, 0.135), (R.SHOULDER, 0.115), (R.ELBOW, 0.080), (R.KNEE, 0.090))


def but_at_joints(d, p):
    q = symmetric_point(p)
    for joint, reach in BENDS:
        d = torch.maximum(d, -sphere(q, joint, reach))
    return d


def covered(p):
    """Negative inside the big shells, away from the joints: the under-body is not needed deep in there."""
    q = symmetric_point(p)
    d = chest_front(q)
    # the hips by their plates: the under-body shows through the seams between them
    for f in (chest_back, hip_side, hip_middle, thigh_front, thigh_back, shin_front, shin_back, shoulder_cap, arm_shell,
              fore_outer, fore_inner):
        d = torch.minimum(d, f(q))
    return but_at_joints(d, p)


def inside_suit(p):
    return suit(symmetric_point(p))


# ======================================================================================== parts
# (name, material, bone or None for smooth weights, shape, lo, hi, mirrored)

def parts():
    S, E, W, H, K, N, B = R.SHOULDER, R.ELBOW, R.WRIST, R.HIP, R.KNEE, R.ANKLE, R.BALL
    P = []

    def add(name, mat, bone, f, lo, hi, mirror=False, **kw):
        kw.setdefault("h", 0.00125 if mat in ("shell", "frame") else 0.0015)
        if mat in ("shell", "frame", "accent", "metal") and bone != "head" and not (bone or "").startswith(("hand", "foot", "ball")):
            kw.setdefault("keep", lambda p: but_at_joints(inside_suit(p) + 0.010, p))
        P.append(dict(name=name, mat=mat, bone=bone, f=f, lo=lo, hi=hi, mirror=mirror, **kw))

    add("suit", "suit", None, symmetric(suit), [-0.64, 0.02, -0.15], [0.64, 1.64, 0.14], h=0.0028, error=0.0006, normal_dev=0.045,
        keep=lambda p: covered(p) + 0.016)

    sym = symmetric
    add("chest_plate", "shell", "spine_03", sym(chest_plate), [-0.12, 1.17, -0.03], [0.12, 1.52, 0.13])
    add("chest_side", "shell", "spine_03", chest_side, [0.02, 1.17, -0.06], [0.20, 1.52, 0.13], True)
    add("chest_back", "shell", "spine_03", sym(chest_back), [-0.20, 1.17, -0.17], [0.20, 1.52, 0.05])
    add("chest_inlay", "accent", "spine_03", sym(chest_inlay), [-0.12, 1.17, 0.0], [0.12, 1.52, 0.13], h=0.0009, error=0.00015)
    for name, bone, y, half in (("abs_upper", "spine_02", 1.150, 0.082), ("abs_middle", "spine_02", 1.096, 0.075), ("abs_lower", "spine_01", 1.042, 0.068)):
        add(name, "frame", bone, sym(abs_plate(y, y + 0.048, half)), [-0.10, y - 0.01, 0.0], [0.10, y + 0.06, 0.13], h=0.0014)
    add("chest_light", "glow", "spine_03", sym(chest_light), [-0.035, 1.385, 0.02], [0.035, 1.415, 0.14], h=0.0007, error=0.00006)
    add("collar", "metal", "spine_03", sym(collar), [-0.08, 1.46, -0.11], [0.08, 1.53, 0.07], h=0.0016)
    add("hip_side", "shell", "pelvis", hip_side, [0.0, 0.83, -0.16], [0.20, 1.05, 0.14], True, h=0.0013, error=0.00012, normal_dev=0.006)
    add("hip_middle", "frame", "pelvis", sym(hip_middle), [-0.20, 0.83, -0.16], [0.20, 1.05, 0.14], h=0.0013, error=0.00012, normal_dev=0.006)

    head_joint = R.joints()["head"][1]

    def on_head(f):
        return lambda p: HEAD_SIZE * f((p - T(head_joint)) / HEAD_SIZE + T(HEAD_AT))

    def hadd(name, mat, f, lo, hi, mirror=False, **kw):
        lo, hi = (head_joint + HEAD_SIZE * (np.asarray(v, float) - HEAD_AT) for v in (lo, hi))
        add(name, mat, "head", on_head(f), lo, hi, mirror, **kw)

    hadd("head_front", "shell", sym(head_front), [-0.09, 1.56, -0.12], [0.09, 1.82, 0.11], h=0.0011, error=0.00014)
    hadd("head_back", "shell", sym(head_back), [-0.09, 1.56, -0.12], [0.09, 1.82, 0.11], h=0.0011, error=0.00014)
    hadd("head_core", "suit", sym(head_core), [-0.08, 1.57, -0.11], [0.08, 1.80, 0.10], h=0.0025, error=0.0005)
    hadd("visor", "glass", sym(visor), [-0.08, 1.61, -0.01], [0.08, 1.76, 0.11], h=0.0014, error=0.00022)
    hadd("eye", "glow", eye, [0.012, 1.68, 0.01], [0.035, 1.72, 0.11], True, h=0.0008)
    hadd("ear", "metal", ear, [0.06, 1.66, -0.04], [0.085, 1.72, 0.02], True, h=0.0007, error=0.00006)
    hadd("ear_light", "glow", ear_light, [0.07, 1.675, -0.03], [0.082, 1.712, 0.01], True, h=0.0007)

    def box(*pts, pad):
        q = np.stack([np.asarray(x, float) for x in pts])
        return q.min(0) - pad, q.max(0) + pad

    add("shoulder", "shell", "upperarm_l", shoulder_cap, *box(S, arm(0.10), pad=0.085), True, keep=None)
    add("upperarm", "shell", "upperarm_l", arm_shell, *box(arm(0.08), arm(0.24), pad=0.065), True)
    add("arm_band", "accent", "upperarm_l", arm_band, *box(arm(0.10), pad=0.070), True, h=0.0009, error=0.00015)
    add("elbow", "metal", "upperarm_l", elbow_disc, *box(E, pad=0.060), True, h=0.0016)
    add("forearm", "shell", "lowerarm_l", fore_outer, *box(fore(0.0), fore(0.23), pad=0.060), True)
    add("forearm_in", "frame", "lowerarm_l", fore_inner, *box(fore(0.0), fore(0.23), pad=0.060), True)
    add("wrist", "metal", "lowerarm_l", wrist_ring, *box(fore(0.233), pad=0.045), True, h=0.0014)
    add("palm", "suit", "hand_l", palm, *box(W, hand(0.10), pad=0.055), True, h=0.0015, error=0.0003)
    add("hand_plate", "shell", "hand_l", hand_plate, *box(hand(0.02), hand(0.09), pad=0.050), True, h=0.0014, error=0.0002)
    for digit in list(R.FINGERS) + ["thumb"]:
        for bone, seg, joint, lo, hi in (thumb_parts() if digit == "thumb" else finger_parts(digit)):
            add(bone, "suit", bone + "_l", seg, lo, hi, True, h=0.0011, error=0.00028)
            if joint is not None:
                add(bone + "_joint", "metal", bone + "_l", joint, lo, hi, True, h=0.0013, error=0.0004)

    add("thigh", "shell", "thigh_l", thigh_front, *box(H + [0, 0.05, 0], K + [0, 0.04, 0], pad=0.115), True)
    add("hamstring", "frame", "thigh_l", thigh_back, *box(H + [0, 0.05, 0], K + [0, 0.04, 0], pad=0.115), True)
    add("knee", "metal", "thigh_l", knee_disc, *box(K, pad=0.065), True, h=0.0016)
    add("shin", "shell", "calf_l", shin_front, *box(K, N, pad=0.085), True)
    add("calf", "frame", "calf_l", shin_back, *box(K, N, pad=0.085), True)
    add("foot", "shell", "foot_l", foot_shell, [0.04, -0.005, -0.10], [0.17, 0.13, 0.14], True, h=0.0016)
    add("toe", "shell", "ball_l", toe_shell, [0.04, -0.005, 0.08], [0.17, 0.06, 0.22], True, h=0.0016)
    add("sole", "suit", "foot_l", sole_back, [0.04, -0.006, -0.10], [0.17, 0.03, 0.14], True, h=0.0016)
    add("toe_sole", "suit", "ball_l", sole_front, [0.04, -0.006, 0.08], [0.17, 0.03, 0.22], True, h=0.0016)
    add("foot_core", "suit", "foot_l", foot_core, [0.04, -0.005, -0.10], [0.17, 0.14, 0.22], True, h=0.0025, error=0.0005)
    return P
