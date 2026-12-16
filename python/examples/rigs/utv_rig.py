"""
utv_rig -- the TP-UTV: a long-travel 4x4 side-by-side on tp.PhysxVehicle, and its model posed
from it every frame.

  * ``Utv``      -- tp.PhysxVehicle with the TP-UTV's tuning (python/examples/utv/utv_spec.json,
                    its "physics" block) and the handling PhysX's vehicle does not have: a
                    power-limited four-wheel drive with a speed governor (a CVT's), arcade
                    reverse on the brake pedal, speed-sensitive steering with a rack that slews,
                    progressive bump stops and position-sensitive (bypass) damping for the long
                    travel, aerodynamic drag, and a little pitch/roll control in the air. The
                    roll centre (tire_force_height) and the anti-roll bars are PhysX's own.
  * ``Visual``   -- the utv.glb (python/examples/utv/build_utv_blender.py) posed from a Utv:
                    the body on the chassis, the wheels, knuckles, A-arms, trailing arms,
                    radius rods, tie rods, axles and coil-overs on utv_kinematics' geometry, and
                    the steering wheel. Without the .glb: a stand-in of boxes and cylinders on the
                    same nodes, so a scene still drives.
  * ``Keys``     -- the keyboard (W S A D / arrows, SPACE brakes, R puts her back on her wheels) and
                    an XInput gamepad (triggers, left stick, Y):
                    pedals that ramp, a steering input that slews.

FRAMES
------
The spec's: +Z ahead, +Y up, +X to the car's LEFT (PhysX's vehicle frame). PhysX's chassis is a box
whose middle is the centre of mass, (0, com_y, 0) in the model frame at static ride; the model's
origin is on the ground under the middle of the wheelbase. Wheels 0..3 are FL, FR, RL, RR.
Controls: steer +1 = full LEFT (toward +X).

TYPICAL USE
-----------
::

    world = tp.PhysxWorld(fixed_timestep=utv_rig.DT)
    car = Utv(world, position=(0, ground_y, 0), heading=0.0)
    vis = Visual(car)                       # the .glb, or the stand-in
    scene.add(vis.root)
    keys = Keys()
    ...
    car.throttle, car.brake, car.steer = keys.read(canvas, dt)
    if keys.reset: car.reset_upright(ground_y_at)
    debt += dt
    while debt >= DT:                       # the physics at a fixed step
        debt -= DT
        car.control()
        world.step(DT)
        car.sync()
    vis.pose(car, debt / DT)                # drawn between the last two physics steps
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

import threepp as tp

UTV_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utv")
if UTV_DIR not in sys.path:
    sys.path.insert(0, UTV_DIR)

import utv_kinematics as K  # noqa: E402

DT = 1.0 / 120.0            # the physics step the rig is tuned at (PhysxWorld(fixed_timestep=DT))
G = 9.81
RHO_AIR = 1.2
JOUNCE_CAP = 10.0           # m/s: a ray stepping onto a rock reads tens of m/s for one step
PEDAL_DEADZONE = 0.01       # a released pedal decays to 0 and never gets there; PhysX locks a wheel on a tiny brake
LSD_CAP = 900.0             # N m: the most the limited-slip couplings move across an axle
REVERSE_TOP = 7.0           # m/s, the governor in reverse
STEER_G = 1.25              # the lateral g a held steering input asks of the car at speed (the lock's limit)
RACK_RATE = 2.6             # locks per second the rack follows the input at
RACK_RETURN = 4.0           # ... and returns to centre at
# In the air the car is drawn toward an attitude: her nose along the way she flies, wings level,
# and the player only leans that (a held throttle lifts the nose AIR_LEAN, the brake drops it, the
# steering rolls her). A torque that only added rotation looped a car whose throttle was held
# through a 1.9 s jump, and everybody holds it.
AIR_LEAN = (0.35, 0.30)     # rad: a full pedal's pitch, a full steering input's roll, over the neutral attitude
AIR_KP = 2.5                # 1/s^2: how hard the attitude is pulled toward its target
AIR_KD = 1.6                # 1/s: and the rotation damped


def model_path():
    """The built utv.glb, or None where it has not been built (build_utv_blender.py)."""
    p = os.path.join(UTV_DIR, "utv.glb")
    return p if os.path.isfile(p) else None


def heading_quat(heading):
    """Heading 0 = +Z, + toward +X (a turn about +Y), as (x, y, z, w)."""
    return np.array([0.0, math.sin(0.5 * heading), 0.0, math.cos(0.5 * heading)])


class Utv:
    """tp.PhysxVehicle with the TP-UTV's tuning and handling layer (module docstring).

    Inputs (set before control()): throttle 0..1, brake 0..1, steer -1..1 (+ left).
    Readouts after sync(): speed (m/s along the car), kmh, reverse, airborne, rpm (the CVT's
    engine, for a gauge or a sound), grounded[4], jounce[4], slip_lat[4], slip_long[4]."""

    def __init__(self, world, position=(0.0, 0.0, 0.0), heading=0.0, spec=None):
        self.kin = K.UtvKinematics(spec)
        s = self.kin.spec
        p = s["physics"]
        w = s["wheels"]
        self.world = world
        self.p = p
        self.r = float(w["tyre_radius"])
        self.L = float(w["wheelbase"])
        self.track = float(w["track"])
        self.travel = float(s["suspension"]["travel"])
        self.sag = float(s["suspension"]["static_jounce"])
        self.mass = float(p["mass"])
        self.com_y = float(p["com_y"])
        self.max_steer = math.radians(float(s["steering"]["max_steer_deg"]))
        hub_y = float(w["hub"][1])
        # the suspension attachment (the hub at full compression) over the centre of mass
        self.attach_y = hub_y + (self.travel - self.sag) - self.com_y
        corner = self.mass * G / 4.0
        self.k = corner / self.sag
        self.c = 2.0 * float(p["damping_ratio"]) * math.sqrt(self.k * self.mass / 4.0)
        bx, by, bz = (float(v) for v in p["chassis_box"])
        self.box = (bx, by, bz)
        # the chassis' inertia (kg m^2 about x, y, z): the spec's, else the box's; the air control's torques use it
        inertia = p.get("inertia") or [self.mass / 12.0 * (by * by + bz * bz), self.mass / 12.0 * (bx * bx + bz * bz),
                                       self.mass / 12.0 * (bx * bx + by * by)]
        self.inertia = tuple(float(v) for v in inertia)
        self.I_pitch, self.I_roll = self.inertia[0], self.inertia[2]
        self.drive_torque = float(p["drive_torque"])
        self.split_front = float(p.get("split_front", 0.5))     # the front axle's share of the drive torque
        self.lsd = (float(p.get("lsd_front", 0.0)), float(p.get("lsd_rear", 0.0)))   # N m s/rad across each axle
        self.power = float(p["drive_power"])
        self.top = float(p["top_speed"])
        self.veh = tp.PhysxVehicle(
            world, chassis_width=bx, chassis_height=by, chassis_length=bz, chassis_mass=self.mass,
            wheelbase=self.L, track_width=self.track, wheel_radius=self.r,
            wheel_half_width=0.5 * float(w["tyre_width"]), wheel_mass=float(p["wheel_mass"]),
            driven_wheels=[True, True, True, True], max_throttle_torque=self.drive_torque,
            max_brake_torque=float(p["brake_torque"]), max_steer_angle=self.max_steer,
            tire_friction=float(p["tyre_mu"]), longitudinal_stiffness=float(p["long_stiffness"]),
            lateral_stiffness=float(p["lat_stiffness"]), suspension_travel=self.travel,
            suspension_stiffness=self.k, suspension_damping=self.c, suspension_attachment_y=self.attach_y,
            wheel_damping_rate=0.3, engine_brake_torque=float(p.get("engine_brake", 120.0)),
            tire_force_height=float(p["tire_force_height"]),
            anti_roll_front=float(p["anti_roll_front"]), anti_roll_rear=float(p["anti_roll_rear"]),
            chassis_linear_damping=float(p["linear_damping"]),
            chassis_angular_damping=float(p["angular_damping"]), chassis_inertia=self.inertia,
            position=tp.Vector3(0.0, 1.0, 0.0), rotation=tp.Quaternion())
        # the attachment points in the chassis frame (PhysX's order), where the stops push
        hx, hz = 0.5 * self.track, 0.5 * self.L
        self.attach = np.array([[hx, self.attach_y, hz], [-hx, self.attach_y, hz],
                                [hx, self.attach_y, -hz], [-hx, self.attach_y, -hz]])
        # inputs
        self.throttle = self.brake = self.steer = 0.0
        self.knock = np.zeros(3)        # N s: taken by the next step, then 0 (what she hit and did not feel through PhysX)
        self.hold = False               # held on the brakes whatever the pedals say (a start line); the engine still revs
        # state
        self.rack = 0.0                 # the rack's position, -1..1 of the full lock
        self.reverse = False
        self.speed = 0.0
        self.rpm = 0.0
        self.airborne = False
        self.air_time = 0.0
        self.grounded = np.ones(4, bool)
        self.jounce = np.full(4, self.sag)
        self.slip_lat = np.zeros(4)
        self.slip_long = np.zeros(4)
        self.drop = np.zeros(4)         # m/s each wheel was coming down at when it last left the air
        self.vel = np.zeros(3)
        self.omega = np.zeros(3)
        self._prev = None               # (pos, quat) of the step before, for the velocities
        self._fresh = 0                 # steps left before a velocity may be taken (respawn())
        self._snaps = [None, None]      # the last two steps' drawing states
        self.respawn(position, heading)

    # ---- placing ----------------------------------------------------------------------------
    def respawn(self, position, heading=0.0, pitch=0.0, roll=0.0):
        """The model's origin at `position` (on the ground), facing `heading` (0 = +Z, + toward +X),
        tilted by pitch (+ nose up) and roll (+ left side up), at static ride plus a few cm."""
        q = heading_quat(heading)
        if pitch or roll:
            q = K.qmul(q, K.qaxis([1.0, 0.0, 0.0], -pitch))
            q = K.qmul(q, K.qaxis([0.0, 0.0, 1.0], roll))
        p = np.asarray(position, float) + K.qrot(q, [0.0, self.com_y + 0.04, 0.0])
        self.veh.respawn(tp.Vector3(*map(float, p)), tp.Quaternion(*map(float, q)))
        self.veh.gear = tp.PhysxVehicle.Gear.FORWARD
        self.reverse = False
        self.rack = 0.0
        # PhysX's vehicle reports the new pose only after its next simulate: the velocities are
        # differences of poses, so none is taken across the jump
        self._prev = None
        self._fresh = 2
        self.vel = np.zeros(3)
        self.omega = np.zeros(3)
        snap = self._snap(p, q, np.zeros(4), np.zeros(4), np.zeros(4))
        self._snaps = [snap, snap]

    def reset_upright(self, ground_y=None):
        """Back on her wheels where she is, facing the way she was going; ground_y(x, z) gives the
        ground's height there (None: where she is, less her ride height)."""
        pos, q = self._pose()
        fwd = K.qrot(q, [0.0, 0.0, 1.0])
        heading = math.atan2(fwd[0], fwd[2]) if math.hypot(fwd[0], fwd[2]) > 1e-3 else 0.0
        y = ground_y(pos[0], pos[2]) if ground_y else pos[1] - self.com_y
        self.respawn((pos[0], y + 0.3, pos[2]), heading)

    # ---- the step ------------------------------------------------------------------------------
    def _pose(self):
        a = tp.PhysxVehicle.read_states([self.veh])[0]
        return a[0:3].copy(), a[3:7].copy()

    def control(self, dt=DT):
        """Commands and chassis forces for the coming physics step (call right before world.step)."""
        a = tp.PhysxVehicle.read_states([self.veh])[0]
        pos, q = a[0:3], a[3:7]
        wl = a[7:].reshape(4, 15)
        R = K.qmat(q)
        left, up, fwd = R[:, 0], R[:, 1], R[:, 2]
        if self._fresh > 0:
            self._fresh -= 1
        elif self._prev is not None:
            self.vel = (pos - self._prev[0]) / dt
            dq = K.qmul(q, _qconj(self._prev[1]))
            if dq[3] < 0.0:
                dq = -dq
            self.omega = 2.0 * dq[:3] / dt
        self._prev = (pos.copy(), q.copy())
        v_long = float(self.vel @ fwd)
        v_lat = float(self.vel @ left)
        self.speed = v_long
        grounded = wl[:, 8] > 0.5
        jounce = wl[:, 9]
        jspeed = np.clip(wl[:, 10], -JOUNCE_CAP, JOUNCE_CAP)
        spin = wl[:, 11]
        for i in range(4):                              # a wheel in the air: how fast it nears the ground
            if not grounded[i]:
                self.drop[i] = max(0.0, -float(self.vel[1]))
        self.grounded, self.jounce = grounded, jounce
        self.slip_long, self.slip_lat = wl[:, 13], wl[:, 14]
        self.airborne = not grounded.any()

        # -- pedals and the gear: the brake held at a standstill is reverse, the throttle forward again
        thr = self.throttle if self.throttle > PEDAL_DEADZONE else 0.0
        brk = self.brake if self.brake > PEDAL_DEADZONE else 0.0
        if self.hold:
            brk = 0.0
        if not self.reverse and brk > 0.0 and thr == 0.0 and v_long < 0.6:
            self.reverse = True
        elif self.reverse and thr > 0.0 and v_long > -0.6:
            self.reverse = False
        drive, stop = (brk, thr) if self.reverse else (thr, brk)
        top = REVERSE_TOP if self.reverse else self.top
        # -- the engine: constant power through the CVT over a grip-limited launch torque, a governor at the top
        v_w = float(np.mean(np.abs(spin))) * self.r
        f_wheel = self.power / 4.0 / max(v_w, 1.0)
        cap = min(1.0, f_wheel * self.r / self.drive_torque)
        fade = float(np.clip((top - abs(v_long)) / (0.06 * top), 0.0, 1.0))
        self.veh.gear = tp.PhysxVehicle.Gear.REVERSE if self.reverse else tp.PhysxVehicle.Gear.FORWARD
        # The split: PhysX's direct drive gives each of the four wheels the same throttle torque, which
        # is the front's share; the rears get the rest of theirs on top as external torque.
        # load = the four wheels' mean torque as a share of drive_torque (the total is 4x it).
        load = 0.0 if self.hold else drive * cap * fade
        if self.hold:
            stop = 1.0
        front = 2.0 * self.split_front
        self.veh.set_throttle(load * front)
        extra = 2.0 * (1.0 - self.split_front) - front
        torque = np.zeros(4)
        if load > 0.0 and extra > 0.0:
            torque[2:] = load * extra * self.drive_torque * (-1.0 if self.reverse else 1.0)
        # Limited-slip: a viscous coupling across each axle. PhysX's direct drive gives each wheel its
        # torque alone, as open differentials do, and the unloaded inside rear of a car sliding under
        # power flared up (slip ratio 4.6) and spun her. The coupling takes torque from the faster
        # wheel to the slower; its slope on the wheel's own spin is handed to PhysX, which integrates
        # it in every substep (stable however stiff). Like the drive, it acts under throttle or brake.
        if drive > 0.0 or stop > 0.0:
            for a, b, c in ((0, 1, self.lsd[0]), (2, 3, self.lsd[1])):
                t = float(np.clip(c * (spin[b] - spin[a]), -LSD_CAP, LSD_CAP))
                torque[a] += t
                torque[b] -= t
            for i in range(4):
                c = self.lsd[0 if i < 2 else 1]
                self.veh.set_wheel_external_torque(i, float(torque[i]), -c, float(spin[i]))
        else:
            for i in range(4):
                self.veh.clear_wheel_external_torque(i)
        self.veh.set_brake(stop)
        # the CVT's engine speed: idle, up to the clutch's engagement under throttle, then held near
        # peak power while the ratio changes, rising to the limiter at the top
        frac = min(1.0, abs(v_long) / self.top)
        target = 1300.0 + drive * (5000.0 + 2200.0 * frac) if drive > 0.0 else 1300.0 + 3300.0 * frac
        self.rpm += (target - self.rpm) * min(1.0, dt * 6.0)

        # -- steering: the lock that asks STEER_G of the tyres at this speed, more toward a slide
        lock = self.steer_lock(abs(v_long))
        want = float(np.clip(self.steer, -1.0, 1.0)) * lock
        if abs(v_long) > 3.0:
            beta = math.atan2(v_lat, abs(v_long)) / self.max_steer      # the slide, in locks
            if want * beta > 0.0:                                         # steering into the slide: counter-lock allowed
                want = float(np.clip(self.steer, -1.0, 1.0)) * min(1.0, lock + abs(beta))
        rate = RACK_RETURN if abs(want) < abs(self.rack) else RACK_RATE
        self.rack += float(np.clip(want - self.rack, -rate * dt, rate * dt))
        self.veh.set_steer(self.rack)

        # -- forces on the chassis: bump stops and bypass damping per corner, drag, air control
        forces = []
        p = self.p
        top_of_stroke = self.travel - float(p["bump_len"])
        for i in range(4):
            if not grounded[i]:
                continue
            f = 0.0
            d = jounce[i] - top_of_stroke
            if d > 0.0:
                f += float(p["bump_k"]) * d * d + float(p["bump_c"]) * max(jspeed[i], 0.0) * min(1.0, 2.0 * d / float(p["bump_len"]))
            e = jounce[i] - float(p["bypass_start"])
            if e > 0.0 and jspeed[i] > 0.0:
                f += float(p["bypass_c"]) * jspeed[i] * min(1.0, e / 0.05)
            if f > 0.0:
                at = pos + R @ self.attach[i]
                forces.append((up * min(f, 6.0 * self.mass * G), at))
        speed = float(np.linalg.norm(self.vel))
        if speed > 0.5:
            forces.append((-0.5 * RHO_AIR * float(p["drag_area"]) * speed * self.vel, pos.copy()))
        if self.knock.any():
            forces.append((self.knock / dt, pos.copy()))
            self.knock = np.zeros(3)
        if self.airborne:
            self.air_time += dt
            w_body = R.T @ self.omega                       # x = pitch rate (nose down +), z = roll rate
            pitch_in = (thr - brk) if not self.reverse else 0.0
            pitch = math.asin(float(np.clip(fwd[1], -1.0, 1.0)))         # + nose up
            horiz = math.hypot(self.vel[0], self.vel[2])
            path = math.atan2(self.vel[1], horiz) if horiz > 3.0 else 0.0
            if float(self.vel @ fwd) < 0.0:                               # flying backwards: the tail leads
                path = -path
            e = path + AIR_LEAN[0] * pitch_in - pitch
            # +X is nose DOWN: the torque about it is minus the nose-up one
            tau_pitch = -self.I_pitch * (AIR_KP * e + AIR_KD * w_body[0])
            roll_angle = math.asin(float(np.clip(left[1], -1.0, 1.0)))    # + left side up
            roll_want = -AIR_LEAN[1] * float(np.clip(self.steer, -1.0, 1.0))   # steering left drops the left side
            tau_roll = self.I_roll * (AIR_KP * (roll_want - roll_angle) - AIR_KD * w_body[2])
            # a torque as a couple of two forces: about the car's +X (pitch) and +Z (roll)
            forces += _couple(pos, left, up, fwd, tau_pitch, tau_roll)
        else:
            self.air_time = 0.0
        if forces:
            arr = np.zeros((1, len(forces), 6))
            for j, (fv, at) in enumerate(forces):
                arr[0, j, 0:3] = fv
                arr[0, j, 3:6] = at
            tp.PhysxVehicle.add_forces_at_pos([self.veh], arr)

    def steer_lock(self, speed):
        """The share of the full lock (0..1) a full steering input asks for at `speed` (m/s): all
        of it slowly, at speed the lock that turns the car at STEER_G (the bicycle model)."""
        return min(1.0, math.atan(self.L * STEER_G * G / max(speed * speed, 1e-6)) / self.max_steer)

    def sync(self):
        """After world.step: this step's drawing state (the chassis, each corner's rise, steer, spin)."""
        a = tp.PhysxVehicle.read_states([self.veh])[0]
        pos, q = a[0:3].copy(), a[3:7].copy()
        wl = a[7:].reshape(4, 15)
        dy = wl[:, 9] - self.sag
        steer = np.zeros(4)
        for i in range(2):
            wq = wl[i, 3:7]
            ax = K.qrot(wq, [1.0, 0.0, 0.0])
            steer[i] = math.atan2(-ax[2], ax[0])
        spin = wl[:, 7].copy()
        self._snaps = [self._snaps[1], self._snap(pos, q, dy, steer, spin)]

    def _snap(self, pos, q, dy, steer, spin):
        return {"pos": np.asarray(pos, float), "q": np.asarray(q, float), "dy": np.asarray(dy, float),
                "steer": np.asarray(steer, float), "spin": np.asarray(spin, float)}

    def drawn(self, alpha=1.0):
        """The drawing state between the last two steps (alpha 0 = the one before, 1 = the last):
        (chassis position, chassis quaternion, dy[4], steer[4], spin[4])."""
        a, b = self._snaps
        t = float(np.clip(alpha, 0.0, 1.0))
        pos = a["pos"] + (b["pos"] - a["pos"]) * t
        qa, qb = a["q"], b["q"]
        if float(qa @ qb) < 0.0:
            qb = -qb
        q = qa + (qb - qa) * t
        q /= np.linalg.norm(q)
        dspin = (b["spin"] - a["spin"] + math.pi) % (2.0 * math.pi) - math.pi
        return (pos, q, a["dy"] + (b["dy"] - a["dy"]) * t, a["steer"] + (b["steer"] - a["steer"]) * t,
                a["spin"] + dspin * t)

    @property
    def kmh(self):
        return self.speed * 3.6

    def model_matrix_parts(self, alpha=1.0):
        """The model's root (position, quaternion): the chassis' pose less the centre of mass's height."""
        pos, q, *_ = self.drawn(alpha)
        return pos + K.qrot(q, [0.0, -self.com_y, 0.0]), q


def _qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _couple(pos, left, up, fwd, tau_pitch, tau_roll):
    """Forces whose sum is zero and whose moment is tau_pitch about the car's +X and tau_roll about
    its +Z: up-forces at +-1 m ahead (pitch) and +-1 m to the left (roll)."""
    out = []
    if tau_pitch != 0.0:
        # +X x (+Z * f * up)...: a force +f*up at +fwd gives a moment about +X of -f (nose up is -X)
        f = 0.5 * tau_pitch
        out.append((-f * up, pos + fwd))
        out.append((f * up, pos - fwd))
    if tau_roll != 0.0:
        f = 0.5 * tau_roll
        out.append((f * up, pos + left))
        out.append((-f * up, pos - left))
    return out


# ---------------------------------------------------------------------------- the model
class Visual:
    """The utv.glb (or the stand-in) under `root`, posed from a Utv every frame: pose(car, alpha)."""

    def __init__(self, car_or_kin, path="auto", paint=None):
        self.kin = car_or_kin.kin if isinstance(car_or_kin, Utv) else car_or_kin
        self.com_y = float(self.kin.spec["physics"]["com_y"])
        self.paint = paint                          # linear (r, g, b) for the body panels; None: the model's graphite
        self.root = tp.Group()
        self.nodes = {}
        self.driver = None
        if path == "auto":
            path = model_path()
        self.model = bool(path) and os.path.isfile(path)
        if self.model:
            self._load(path)
        else:
            self._standin()
        self.pose_static()

    def _load(self, path):
        gltf = tp.GLTFLoader().load(path)
        scene = gltf.scene
        self.root.add(scene)
        found = {}
        self.driver = None

        def visit(o):
            if o.name == "driver":
                self.driver = o                     # who sits in her (hide it for a camera at the driver's eyes)
            if o.name in self.kin.rest and o.name not in found:
                found[o.name] = o
            if isinstance(o, tp.Mesh):
                o.cast_shadow = True
                o.receive_shadow = True
                if self.paint is not None and "paint" in (o.material.name or ""):
                    o.material.color = tp.Color(*self.paint)
                    o.material.roughness = 0.28
        scene.traverse(visit)
        missing = sorted(set(self.kin.rest) - set(found))
        if missing:
            raise KeyError(f"utv.glb has no node(s) {missing}: rebuild it with utv/build_utv_blender.py")
        self.nodes = found

    def _standin(self):
        """Boxes and cylinders on the same nodes: a body, the cage's roof, wheels, arms, links."""
        dark = tp.MeshStandardMaterial()
        dark.color, dark.roughness, dark.metalness = tp.Color(0.05, 0.05, 0.055), 0.6, 0.2
        paint = tp.MeshStandardMaterial()
        paint.color, paint.roughness = tp.Color(0.10, 0.10, 0.11), 0.45
        red = tp.MeshStandardMaterial()
        red.color, red.roughness = tp.Color(0.6, 0.05, 0.03), 0.4
        rubber = tp.MeshStandardMaterial()
        rubber.color, rubber.roughness = tp.Color(0.02, 0.02, 0.02), 0.9
        rest = self.kin.rest

        def node(name, *meshes):
            g = tp.Group()
            g.name = name
            for m in meshes:
                m.cast_shadow = m.receive_shadow = True
                g.add(m)
            self.root.add(g)
            self.nodes[name] = g
            return g

        def at(mesh, x, y, z):
            mesh.position.set(float(x), float(y), float(z))
            return mesh

        # body: a tub, a hood, a cargo bed and the roof on four posts (local = spec frame)
        body = [at(tp.Mesh(tp.BoxGeometry(1.22, 0.42, 2.6), paint), 0, 0.58, 0.0),
                at(tp.Mesh(tp.BoxGeometry(1.1, 0.22, 0.9), paint), 0, 0.86, 1.05),
                at(tp.Mesh(tp.BoxGeometry(1.2, 0.16, 0.85), paint), 0, 0.95, -1.0),
                at(tp.Mesh(tp.BoxGeometry(1.34, 0.05, 1.12), dark), 0, 1.84, -0.22)]
        for x in (-0.6, 0.6):
            for z, h0 in ((0.34, 0.95), (-0.78, 0.98)):
                body.append(at(tp.Mesh(tp.CylinderGeometry(0.025, 0.025, 1.84 - h0, 8), dark), x, 0.5 * (h0 + 1.84), z))
        node("body", *body)
        sw = tp.Mesh(tp.TorusGeometry(0.17, 0.018, 8, 24), dark)
        node("steering_wheel", sw)
        for c in K.CORNERS:
            d = self.kin.corner[c]
            tyre = tp.Mesh(tp.CylinderGeometry(0.40, 0.40, 0.26, 28), rubber)
            tyre.rotation.z = math.pi / 2
            rim = tp.Mesh(tp.CylinderGeometry(0.19, 0.19, 0.27, 16), dark)
            rim.rotation.z = math.pi / 2
            node(f"wheel_{c}", tyre, rim)
            node(f"knuckle_{c}" if d["front"] else f"carrier_{c}",
                 tp.Mesh(tp.BoxGeometry(0.06, 0.26, 0.10), dark))
            if d["front"]:
                for arm, bj, mid in (("arm_lower", d["lower_bj"], d["lower_mid"]), ("arm_upper", d["upper_bj"], d["upper_mid"])):
                    v = bj - mid
                    m = tp.Mesh(tp.BoxGeometry(abs(v[0]) + 0.04, 0.035, 0.30), dark)
                    node(f"{arm}_{c}", at(m, 0.5 * v[0], 0.5 * v[1], 0.0))
                    m.rotation.z = math.atan2(v[1], v[0]) if v[0] > 0 else math.atan2(-v[1], -v[0])
            else:
                v = d["t_end"] - d["pivot"]
                m = tp.Mesh(tp.BoxGeometry(0.05, 0.12, abs(v[2]) + 0.05), dark)
                node(f"trailing_arm_{c}", at(m, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]))
            for name in [n for n in rest if n.endswith("_" + c) and n.split("_")[0] in ("tie", "axle", "rod", "spring")]:
                L = self.kin.link_length(name)
                rad = 0.045 if name.startswith("spring") else 0.016
                m = tp.Mesh(tp.CylinderGeometry(rad, rad, L, 10), red if name.startswith("spring") else dark)
                node(name, at(m, 0, 0.5 * L, 0))
            for name, length, rad in ((f"shock_body_{c}", 0.30, 0.032), (f"shock_shaft_{c}", 0.36, 0.011)):
                m = tp.Mesh(tp.CylinderGeometry(rad, rad, length, 10), dark)
                node(name, at(m, 0, 0.5 * length, 0))

    def _apply(self, transforms):
        for name, (p, q, s) in transforms.items():
            n = self.nodes.get(name)
            if n is None:
                continue
            n.position.set(float(p[0]), float(p[1]), float(p[2]))
            n.quaternion.set(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            n.scale.set(float(s[0]), float(s[1]), float(s[2]))

    def pose_static(self):
        self._apply(self.kin.static_nodes())

    def pose(self, car, alpha=1.0):
        """The root on the car's chassis and every part on its suspension, between the last two steps."""
        self.pose_state(*car.drawn(alpha))

    def pose_state(self, pos, q, dy, steer, spin):
        """The same from a drawing state (Utv.drawn's five values): a replay, a ghost."""
        root = pos + K.qrot(q, [0.0, -self.com_y, 0.0])
        self.root.position.set(*map(float, root))
        self.root.quaternion.set(*map(float, q))
        self._apply(self.kin.pose(dy, steer, spin))

    def pose_parts(self, dy, steer, spin):
        """Only the parts (a still of the model at given travel and steer)."""
        self._apply(self.kin.pose(dy, steer, spin))


# ---------------------------------------------------------------------------- the keyboard
class Keys:
    """W S A D or the arrows; SPACE brakes; R asks for a reset (read `reset` once a frame).
    Pedals ramp in at PEDAL_RATE per second and out faster; the steering input slews."""

    PEDAL_IN, PEDAL_OUT = 4.0, 8.0
    STEER_IN, STEER_OUT = 3.0, 5.0

    def __init__(self):
        self.throttle = self.brake = self.steer = 0.0
        self.reset = False
        self._r_was = False

    def press(self, up, down, left, right, dt):
        """These keys held for dt: the pedals and the steering they have reached."""
        self.throttle = _ramp(self.throttle, 1.0 if up else 0.0, dt, self.PEDAL_IN, self.PEDAL_OUT)
        self.brake = _ramp(self.brake, 1.0 if down else 0.0, dt, self.PEDAL_IN * 1.5, self.PEDAL_OUT)
        want = (1.0 if left else 0.0) - (1.0 if right else 0.0)
        rate = self.STEER_IN if abs(want) > abs(self.steer) and want * self.steer >= 0 else self.STEER_OUT
        self.steer += float(np.clip(want - self.steer, -rate * dt, rate * dt))
        return self.throttle, self.brake, self.steer

    def read(self, canvas, dt):
        k = canvas.is_key_down
        up = k("W") or k("UP")
        down = k("S") or k("DOWN") or k("SPACE")
        self.press(up, down, k("A") or k("LEFT"), k("D") or k("RIGHT"), dt)
        r = k("R")
        pad = _pad()
        if pad is not None:
            r = r or pad[3]
            if max(pad[0], pad[1], abs(pad[2])) > 0.02:     # the pad in use: as it is, no ramps
                self.throttle, self.brake, self.steer = max(pad[0], self.throttle if up else 0.0), pad[1], pad[2]
        self.reset = r and not self._r_was
        self._r_was = r
        return self.throttle, self.brake, self.steer


_XINPUT = None


def _pad():
    """The first XInput gamepad (Windows): (right trigger, left trigger, left stick + left, Y), or None."""
    global _XINPUT
    if _XINPUT is None:
        import ctypes
        try:
            _XINPUT = ctypes.windll.xinput1_4
        except (AttributeError, OSError):
            _XINPUT = False
    if not _XINPUT:
        return None
    global _PAD_WAIT
    if _PAD_WAIT > 0:                                       # asking for a pad that is not there is slow
        _PAD_WAIT -= 1
        return None
    import ctypes
    buf = (ctypes.c_ubyte * 16)()
    if _XINPUT.XInputGetState(0, buf) != 0:
        _PAD_WAIT = 180
        return None
    b = bytes(buf)
    buttons = int.from_bytes(b[4:6], "little")
    x = int.from_bytes(b[8:10], "little", signed=True) / 32767.0
    mag = max(0.0, (abs(x) - 0.14) / 0.86)
    return b[7] / 255.0, b[6] / 255.0, -math.copysign(min(mag, 1.0) ** 1.5, x), bool(buttons & 0x8000)


_PAD_WAIT = 0


def _ramp(v, target, dt, rate_in, rate_out):
    rate = rate_in if target > v else rate_out
    return v + float(np.clip(target - v, -rate * dt, rate * dt))
