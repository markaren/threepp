"""
evoque_rig -- the Range Rover Evoque: the model as a shell on wheels that turn, and PhysX's
vehicle under it.

Three things, and nothing scene-specific:

  * ``Shell``   -- the model on a node whose +z is ahead, four wheel rigs to turn, the tail and
                   reverse lamps on materials of their own, a paint, and on request the head
                   lamps: their glass as a skin that can glow (``headlamps()``), their light
                   as two spot lights (``beams()``), turned up and down by ``lit()``; and a
                   seat, a place fixed in the cabin for a camera to ride in (``seat()``,
                   ``ride()``). Without the model: a box on four cylinders, so a scene still
                   drives.
  * ``Car``     -- ``tp.PhysxVehicle`` with the Evoque tuning under a Shell: the pose after
                   each physics step, and the drawn pose blended between the last two steps.
  * the helm    -- ``keys()`` (W S A D or the arrows, SPACE brakes: a held key asks for
                   the lock that turns the car at KEY_LAT m/s2 at the speed she has) and
                   ``steer_for()`` (the steer command that holds a path curvature).

The model is "2015 Land-Rover Range Rover Evoque Coupe" by Ddiaz Design (Sketchfab),
CC BY-NC-SA 4.0, from threepp-data (``model_path()`` finds it; THREEPP_DATA_DIR wins).

FRAMES
------
PhysX's vehicle: +Z ahead, +Y up, +X to the chassis' left; set_steer(+) turns toward +X. Its
origin is the chassis' middle, which rides ``ride_height(wheel_radius)`` over the road. Wheel
indices 0..3 are front (+x, -x), rear (+x, -x). The model labels its wheels from inside the
car, so its "FL" sits at +x, where PhysX puts wheel 0: TAGS is in PhysX's order.

A Shell's node has its origin on the road under the car's middle until a Car wears it: then
the node is at the chassis' middle and the hull hangs under it (``Shell.hang``), shifted so
the arches stand over PhysX's axles (the model's axles are 3 cm aft of its origin).

TYPICAL USE
-----------
::

    from evoque_rig import Car, Shell, keys, model_path

    shell = Shell(model_path())
    car = Car(world, position, rotation, shell)
    scene.add(shell.node)
    ...
    car.steer, car.throttle, car.brake = keys(canvas, car.veh.forward_speed, car.steer, dt)
    debt += dt
    while debt >= DT:                   # the physics at a fixed step
        debt -= DT
        car.control()
        world.step(DT)
        car.sync()
    car.draw(debt / DT)                 # the shell between the last two steps
    shell.ride(camera)                  # the camera in the car, where that is the picture

A car that is only shown (traffic) is a Shell alone: place ``shell.node`` on the road and
``shell.roll(distance)``.
"""
import math
import os

import numpy as np

import threepp as tp
from demo_common import standard_material

EVOQUE = ("models", "gltf", "2015_land-rover_range_rover_evoque_coupe", "scene.gltf")
TAGS = ("WheelFL", "WheelFR", "WheelBL", "WheelBR")      # the model's wheels in PhysX's order
LENS = "glass_lights"                                    # the model's lamp glass (head and tail in one mesh)
PANES = ("glass_windows", "glass_border")                # the model's window glass (all of it in one mesh) and its black border

# tp.PhysxVehicle's defaults are the Evoque tuning of the C++ demo (examples/projects/Vehicle):
# a 1.95 x 1.4 x 4.4 m chassis of 1500 kg, four driven wheels, 1500 N m of throttle torque.
WHEELBASE, TRACK, MAX_STEER = 2.66, 1.65, 0.6
# The C++ demo's tyre friction of 2.0 out-grips the geometry: a 1.65 m track under a CoM
# ~0.85 m up rolls at about 1 g, and 2.0 of mu reaches 2, so the car rolls before it slides.
# Measured at 1.1 (warp_mudsnow_drive.py): full lock at 50 km/h on clay peaks at 2.2 degrees of tilt.
TYRE_MU = 1.1
# The chassis' middle over the wheel's hub at rest: the suspension's attachment 0.4 under the
# middle, 0.3 of travel, less the rest jounce.
HUB_TO_CHASSIS = 0.596
# What a held steering key asks of the car sideways (m/s2), whatever her speed: see keys().
KEY_LAT = 4.0


def data_dir():
    """threepp_data's checkout. THREEPP_DATA_DIR wins; otherwise the usual places beside the
    repository (the checkout is commonly named with a hyphen)."""
    env = os.environ.get("THREEPP_DATA_DIR")
    if env and os.path.isdir(env):
        return env
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for name in ("threepp-data", "threepp_data"):
        cand = os.path.join(os.path.dirname(repo), name)
        if os.path.isdir(cand):
            return cand
    return ""


def model_path():
    """The Evoque's .gltf in threepp-data, or None where it is not."""
    path = os.path.join(data_dir(), *EVOQUE)
    return path if os.path.isfile(path) else None


def ride_height(wheel_radius):
    """How far PhysX's chassis middle rides over the road on wheels of this radius."""
    return wheel_radius + HUB_TO_CHASSIS


def key_lock(forward_speed, lat=KEY_LAT):
    """The steer command (0..1) a held key asks for at this speed (m/s): the lock that turns the
    car at `lat` m/s2 sideways (the bicycle model on the wheelbase), full lock where that is
    more than she has (under 14 km/h at KEY_LAT)."""
    return min(1.0, math.atan(WHEELBASE * lat / max(forward_speed * forward_speed, 1e-6)) / MAX_STEER)


def drive_lock(forward_speed):
    """The steer command (0..1) a held key asks for in a car that is there to be thrown about:
    all of it at rest, 1 / (1 + 0.015 km/h) of it at speed (the C++ demo's). Near the tyres'
    limit at any speed, where key_lock() stays well inside it. Measured on hard ground with the
    key held 1.5 s: an 8, 18 and 57 m radius at 30, 50 and 80 km/h, against key_lock()'s 21, 59
    and 155 m, with 7 degrees of tilt at the most."""
    return 1.0 / (1.0 + abs(forward_speed) * 3.6 * 0.015)


def keys(canvas, forward_speed, steer, dt, slew=2.5, lat=KEY_LAT, lock=None):
    """The keyboard: (steer, throttle, brake) from W S A D or the arrows, SPACE brakes too.
    `lock(forward_speed)`, such as drive_lock, replaces the rule below for how far a key steers.

    A key is all or nothing and a steering wheel is not, so a held key asks for the lock that
    turns the car at `lat` m/s2 sideways at the speed she has (key_lock()): held through a bend
    it holds the bend, a tap is a nudge at any speed, and the tyres (TYRE_MU: 10.8 m/s2) are
    never asked for what they have not got. The lock is taken up and given back at `slew` per
    second, the C++ demo's.

    The lock was the C++ demo's too, 1 / (1 + 0.015 km/h) of all of it: 0.63 at 40 km/h, a 7 m
    circle. Measured on the flat at 40 km/h (2026-10-09, physics alone): a key held a tenth of
    a second turned her 8.3 degrees and held a second took her to the tyres' limit, 11 m/s2;
    now 2.0 degrees and 3.3 m/s2."""
    left = canvas.is_key_down("A") or canvas.is_key_down("LEFT")
    right = canvas.is_key_down("D") or canvas.is_key_down("RIGHT")
    far = lock(forward_speed) if lock else key_lock(forward_speed, lat)
    want = ((1.0 if left else 0.0) - (1.0 if right else 0.0)) * far
    steer += (want - steer) * min(1.0, dt * slew)
    throttle = 1.0 if (canvas.is_key_down("W") or canvas.is_key_down("UP")) else 0.0
    brake = 1.0 if (canvas.is_key_down("S") or canvas.is_key_down("DOWN") or canvas.is_key_down("SPACE")) else 0.0
    return steer, throttle, brake


def steer_for(curvature):
    """The steer command (-1..1) that holds a path of this curvature (1/m, + toward the
    chassis' left): the bicycle model on the wheelbase, over the vehicle's full lock."""
    return float(np.clip(math.atan(WHEELBASE * curvature) / MAX_STEER, -1.0, 1.0))


def in_frame(o):
    """A mesh's vertices in the frame its world matrix leads to (N, 3)."""
    a = np.asarray(o.geometry.get_attribute("position"), float).reshape(-1, 3)
    m = np.array(o.matrix_world.elements(), float).reshape(4, 4).T
    return a @ m[:3, :3].T + m[:3, 3]


class Shell:
    """The Evoque's model on a node whose origin is on the road under the car's middle and whose
    +z is ahead; four wheel rigs to turn. A wheel's place is baked into its geometry, and that
    geometry is Z-up under the model's own turns: the hub is read where the model's nodes put the
    wheel, a rig stands there and the wheel hangs in it, turned as the model turns it.

    path     the model's .gltf (model_path()); None or a missing file gives a box on four cylinders
    paint    linear (r, g, b) for the body, in place of the model's white
    radius   the box's wheel radius (the model's is measured: self.radius)

    node, hull    the node a scene places, and under it what hangs from a chassis (see hang())
    rigs, hubs    the four wheel rigs (PhysX's order) and where the model puts their hubs
    tail, reverse the lamps' materials (the model shares one between them): brake() and
                  reversing() flare them, or a scene sets their look itself
    glass, lamps, head, spots   the head lamps, once asked for (headlamps(), beams()): lit()
                  turns them on, or a scene with a night of its own takes them from here
    eye           the seat in the cabin, once asked for (seat()): ride() puts a camera in it
    windows       the window glass and its border (glaze() shows and hides them: a riding
                  camera looks out through none)"""

    LAMP_REST, LAMP_ON = 1.0, 6.0      # the lamps' emissive intensity, and flared
    BEAM = (150.0, 85.0, 24.0)         # a dipped beam: the spot light's intensity, its reach (m), its half-angle (degrees)
    BEAM_AIM = (0.0, -0.9, 14.0)       # where a beam is aimed, from its lamp (m: left, up, ahead)
    GLOW = 14.0                        # the lit glass's radiance
    # A camera's seat in the cabin, hull frame (m: left of the middle, over the road, ahead of the model's
    # origin): on the middle line under the roof's edge, the bonnet and the whole road in its picture. The
    # driver's own eyes are at about (0.37, 1.34, 0.0), where the pillar, the door's mirror, the roof's edge
    # and the dash take half the picture.
    SEAT = (0.0, 1.42, 0.27)
    SEAT_DIP = 1.2                     # degrees under the car's level the seat looks

    def __init__(self, path=None, paint=None, radius=0.4):
        self.node, self.hull = tp.Group(), tp.Group()     # the hull: what hangs under a chassis that rides above the road
        self.node.add(self.hull)
        self.rigs, self.hubs = [], []
        self.tail = self.reverse = self.glass = self.eye = self.screen = None
        self.lamps, self.head, self.spots, self.windows = [], [], [], []
        self._lens = []
        self._braking = self._reversing = False
        self._glazed = True
        self._lit = 0.0
        self.model = path is not None and os.path.isfile(path)
        if not self.model:
            self._box(radius)
            return
        body = tp.GLTFLoader().load(path).scene
        body.scale.set(100.0, 100.0, 100.0)               # the gltf bakes a 0.01 at its root
        self.hull.add(body)
        self.node.update_matrix_world(True)               # the node is still at the origin: world is the node's own frame
        radii = []
        meshes = []
        body.traverse(lambda o: meshes.append(o) if isinstance(o, tp.Mesh) else None)
        for tag in TAGS:
            group = [o for o in meshes if tag in o.name]
            a = np.concatenate([in_frame(o) for o in group])
            lo, hi = a.min(0), a.max(0)
            hub = 0.5 * (lo + hi)
            radii.append(0.5 * float(np.sort(hi - lo)[1]))
            rig = tp.Group()
            rig.position.set(*map(float, hub))
            self.node.add(rig)
            for o in group:
                c = o.clone()                             # before hiding: a clone takes `visible`
                o.visible = False
                c.visible = True
                p, q, s = o.get_world_position(), o.get_world_quaternion(), o.get_world_scale()
                c.position.set(p.x - float(hub[0]), p.y - float(hub[1]), p.z - float(hub[2]))
                c.quaternion.set(q.x, q.y, q.z, q.w)      # a clone has the mesh's own node alone: what stood over it is put back
                c.scale.set(s.x, s.y, s.z)
                rig.add(c)
            self.rigs.append(rig)
            self.hubs.append(hub)
        self.radius = float(np.mean(radii))
        # The model gives the tail and the reverse lamps their own meshes but ONE shared
        # emissive material: a fresh one each, so they can flare independently.
        self.tail = standard_material(0x201a18, 0.6, emissive=0xff2a12)
        self.reverse = standard_material(0x201a18, 0.6, emissive=0xfff2e0)
        self.tail.emissive_intensity = self.reverse.emissive_intensity = self.LAMP_REST
        pm = None
        if paint is not None:
            pm = tp.MeshStandardMaterial()
            pm.color, pm.roughness, pm.metalness = tp.Color(*paint), 0.32, 0.55

        def finish(o):
            if not isinstance(o, tp.Mesh):
                return
            o.cast_shadow = o.receive_shadow = True
            # The .gltf packs AO and metal-roughness into ONE texture (R = AO, G = rough,
            # B = metal) and never authored R: an aoMap read is zero and the body goes black.
            try:
                o.material.ao_map = None
            except Exception:  # noqa: BLE001 - not every material has one
                pass
            if o.material.name == "tyre":
                # The model's tyre is metal-ish (metalness 0.58, roughness 0.35, and the packed
                # metal-roughness map on top): it mirrored the sky as a white sheen. Rubber:
                # near-black, rough, not metal.
                m = o.material
                m.map = m.roughness_map = m.metalness_map = None
                m.color, m.roughness, m.metalness = tp.Color(0.025, 0.025, 0.025), 0.9, 0.0
                m.needs_update()
            if "lights_position_back" in o.name:
                o.set_material(self.tail)
            elif "lights_reverse" in o.name:
                o.set_material(self.reverse)
            elif pm is not None and o.material.name == "carpaint_color":
                o.set_material(pm)
        self.node.traverse(finish)
        self.windows = [o for o in meshes if any(k in o.name for k in PANES)]
        # the head lamps' glass: the front of the model's lamp glass, kept for headlamps()
        for o in [o for o in meshes if LENS in o.name]:
            a = in_frame(o)
            idx = o.geometry.get_index()
            tri = np.arange(len(a)).reshape(-1, 3) if idx is None else np.asarray(idx).reshape(-1, 3)
            tri = tri[(a[tri][:, :, 2] > 0.0).all(1)]     # the same mesh has the tail lamps' glass
            used, inv = np.unique(tri, return_inverse=True)
            self._lens.append((a[used] + (0.0, 0.0, 0.004), inv.reshape(-1)))     # just before the glass

    def _box(self, radius):
        """No model: the chassis' box and four cylinders at PhysX's hubs."""
        self.radius = radius
        box = tp.Mesh(tp.BoxGeometry(1.95, 1.2, 4.4), standard_material(0x7a2f24, 0.5, 0.3))
        box.cast_shadow = True
        box.position.y = ride_height(radius)              # the chassis' middle: hang() takes it there
        self.hull.add(box)
        for sx, sz in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            hub = np.array([sx * 0.5 * TRACK, radius, sz * 0.5 * WHEELBASE])
            rig = tp.Group()
            rig.position.set(*map(float, hub))
            w = tp.Mesh(tp.CylinderGeometry(radius, radius, 0.3, 18), standard_material(0x1c1c1e, 0.8))
            w.rotate_z(math.pi / 2)
            w.cast_shadow = True
            rig.add(w)
            self.node.add(rig)
            self.rigs.append(rig)
            self.hubs.append(hub)

    def hang(self, ride):
        """Under a chassis whose middle rides `ride` over the road: the hull that far down, and
        fore or aft by the model's own offset (the model's axles are not about its origin,
        PhysX's are), so the arches stand over the wheels."""
        self.hull.position.y = -ride
        self.hull.position.z = -float(np.mean(self.hubs, axis=0)[2])

    def roll(self, distance):
        """The wheels turned by a way made (a car that is placed, not simulated)."""
        for rig in self.rigs:
            rig.rotation.x = distance / self.radius

    def _lamp(self, mat, on):
        if mat is not None:
            mat.emissive_intensity = self.LAMP_ON if on else self.LAMP_REST
            mat.needs_update()

    def brake(self, on):
        """The tail lamps flared. The material is touched only when the state flips:
        needs_update() re-uploads it."""
        if on != self._braking:
            self._braking = on
            self._lamp(self.tail, on)

    def reversing(self, on):
        """The reverse lamps lit; as brake()."""
        if on != self._reversing:
            self._reversing = on
            self._lamp(self.reverse, on)

    def headlamps(self):
        """The head lamps' glass as a skin of its own just before the model's glass, hidden until
        a scene shows it: self.glass (its material, emissive intensity 0), self.lamps (the skins)
        and self.head (where a lamp's light leaves from, hull frame, one per side). Built once."""
        if self.glass is not None or not self._lens:
            return
        self.glass = tp.MeshStandardMaterial()
        self.glass.color, self.glass.roughness = tp.Color(0.85, 0.85, 0.82), 0.2
        self.glass.emissive, self.glass.emissive_intensity = tp.Color(1.0, 0.96, 0.88), 0.0
        for v, index in self._lens:
            g = tp.BufferGeometry()
            g.set_attribute("position", np.ascontiguousarray(v, np.float32))
            g.set_index(np.ascontiguousarray(index, np.uint32))
            g.compute_vertex_normals()
            m = tp.Mesh(g, self.glass)
            m.visible = False
            self.hull.add(m)
            self.lamps.append(m)
            for side in (v[v[:, 0] > 0.0], v[v[:, 0] < 0.0]):
                c = side.mean(0)
                self.head.append((float(c[0]), float(c[1]), float(side[:, 2].max()) + 0.05))      # a lamp's light leaves from before its glass

    def beams(self, renderer=None, aim=BEAM_AIM):
        """The head lamps' light: a spot light at each of self.head (headlamps() is called for
        them), aimed `aim` metres from it in the hull's frame, a dipped beam (BEAM), and dark
        until lit(). Make them while the scene is built: a light added to a scene that has
        been drawn has the renderer build it again. With the renderer, the glass is kept from
        being a light of its own (tp.VulkanRenderer samples whatever glows; the spots are the
        lamps' light). Returns the spots (self.spots); built once."""
        self.headlamps()
        if self.spots or not self.head:
            return self.spots
        _, reach, half = self.BEAM
        for p in self.head:
            sp = tp.SpotLight(tp.Color(1.0, 0.96, 0.88), 0.0, reach, math.radians(half), 0.55, 2.0)
            sp.position.set(*p)
            to = tp.Group()
            to.position.set(p[0] + aim[0], p[1] + aim[1], p[2] + aim[2])
            self.hull.add(sp)
            self.hull.add(to)
            sp.set_target(to)
            sp.visible = False
            self.spots.append(sp)
        if renderer is not None and not isinstance(renderer, tp.GLRenderer):
            for m in self.lamps:
                renderer.set_emissive_casts_light(m, False)
        return self.spots

    def lit(self, on=1.0):
        """The head lamps on (1), off (0), or coming on as the dusk falls (between): the glass
        shown and glowing (GLOW), and the beams() there are at that share of BEAM's intensity.
        Touched only when the level changes: needs_update() re-uploads the material."""
        on = min(max(float(on), 0.0), 1.0)
        if on == self._lit:
            return
        self._lit = on
        self.headlamps()
        if self.glass is not None:
            self.glass.emissive_intensity = self.GLOW * on
            self.glass.needs_update()
        for m in self.lamps:
            m.visible = on > 0.02
        for sp in self.spots:
            sp.visible = on > 0.02
            sp.intensity = self.BEAM[0] * on

    def seat(self, at=None, dip=None):
        """The seat: a node fixed in the hull at `at` (hull frame; SEAT) and turned as a camera
        is, -z ahead and +y up, looking `dip` degrees under the car's level (SEAT_DIP). A
        camera that takes this node's place and turn in the world every frame (ride()) turns,
        pitches, rolls and heaves with the body: the car stands still in its picture and the
        road moves. Built once; asked again with `at` or `dip`, the seat is moved. Returns
        the node (self.eye)."""
        if self.eye is None:
            self.eye = tp.Group()
            self.hull.add(self.eye)
            at, dip = at or self.SEAT, self.SEAT_DIP if dip is None else dip
        if at is not None:
            self.eye.position.set(*map(float, at))
        if dip is not None:
            d = 0.5 * math.radians(dip)
            self.eye.quaternion.set(0.0, math.cos(d), math.sin(d), 0.0)       # half a turn about the upright, then the dip
        return self.eye

    def glaze(self, on=True):
        """The window glass and its border shown, or taken out (a camera in the cabin: see
        ride()). A windscreen (windscreen()) stands in for the glass while it is out. Touched
        only when the state flips."""
        if on != self._glazed:
            self._glazed = on
            for o in self.windows:
                o.visible = on
            if self.screen is not None:
                self.screen.visible = not on

    def windscreen(self, rain=2.0):
        """The front glass as a tp.Windscreen, for a camera in the cabin: rain on it (`rain` mm/h)
        and two wipers, drawn by tp.VulkanRenderer over the finished picture, so the road seen
        through it stays clean in motion. Fitted to the model's glass and hung in the hull; it
        shows while the model's glass is out (glaze(False), which ride() does). Built once.
        Step it every frame: self.screen.step(dt, velocity)."""
        if self.screen is not None or not self.model:
            return self.screen
        pts = []
        for o in self.windows:
            if PANES[0] not in o.name:
                continue
            a = in_frame(o)
            idx = o.geometry.get_index()
            tri = np.arange(len(a)).reshape(-1, 3) if idx is None else np.asarray(idx).reshape(-1, 3)
            p = a[tri]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            keep = (np.abs(n[:, 2]) > 0.4) & (p.mean(1)[:, 2] > 0.2)     # facing ahead, in the front half
            pts.append(p[keep].reshape(-1, 3))
        v = np.concatenate(pts) if pts else np.zeros((0, 3))
        if len(v) < 3:
            return None
        mid = v[np.abs(v[:, 0]) < 0.08]                                 # the middle line (hull +x is the car's left)
        bottom, top = mid[np.argmin(mid[:, 1])], mid[np.argmax(mid[:, 1])]
        lo, hi = v[v[:, 1] < bottom[1] + 0.04], v[v[:, 1] > top[1] - 0.04]
        shape = tp.Windscreen.Shape()
        shape.width = float(np.ptp(lo[:, 0]))
        shape.top_width = float(np.ptp(hi[:, 0]))
        shape.height = float(np.linalg.norm(top - bottom))
        shape.corner_radius = 0.08
        # The bow across the glass at mid height: z_pane = x^2 / (2 R).
        up = (top - bottom) / shape.height
        normal = np.cross(np.array([-1.0, 0.0, 0.0]), up)                # toward the seat
        normal /= np.linalg.norm(normal)
        centre = 0.5 * (top + bottom)
        rel = v - centre
        band = np.abs(rel @ up) < 0.1 * shape.height
        x, z = rel[band, 0], rel[band] @ normal
        z -= z[np.argmin(np.abs(x))]
        k = float(np.dot(x ** 2, z) / max(np.dot(x ** 2, x ** 2), 1e-9))
        shape.bend_radius = 0.5 / k if k > 1e-3 else 0.0
        self.screen = tp.Windscreen(shape)
        self.screen.place(tp.Vector3(*map(float, bottom)), tp.Vector3(*map(float, top)), tp.Vector3(-1.0, 0.0, 0.0))
        self.screen.rain.rate = rain
        # Two wipers parked along the bottom, tips to the passenger's side, sweeping up: the
        # driver's ends its stroke along the left pillar (a left-hand-drive car's tandem pair).
        h, k = shape.height, shape.width / 1.4
        wipers = []
        for px, length, sweep in ((-0.42, 0.62, 2.0), (0.12, 0.56, 1.75)):
            w = tp.Windscreen.Wiper()
            w.pivot = tp.Vector2(px * k, -0.5 * h - 0.03)
            w.length, w.blade_length = length * k, 0.78 * length * k
            w.park_angle, w.sweep, w.period = 0.04, sweep, 1.2
            wipers.append(w)
        self.screen.wipers = wipers
        self.screen.shape = shape                                       # rebuilds the wiper meshes
        self.screen.visible = not self._glazed
        self.hull.add(self.screen)
        return self.screen

    def ride(self, camera):
        """Put a camera in the seat (seat()), where the shell is drawn now: call it every
        frame, after Car.draw(). The camera's place and turn are set outright (its `up` is
        left alone, so a look_at() later is level again). Returns the eye, (x, y, z).

        The camera looks out through no glass (glaze(False); Car.draw() puts it back, and a
        scene that takes more than one picture of a frame calls glaze(True) before the
        others). The model's windows are smoked, the pod in the windscreen's black border
        hangs right before the seat, and what tp.VulkanRenderer shows through a clear pane
        is not denoised: its history is dropped whenever the camera moves, so from a moving
        car everything beyond the windscreen crawls with grain."""
        self.glaze(False)
        eye = self.seat()
        self.node.update_matrix_world(True)
        p, q = eye.get_world_position(), eye.get_world_quaternion()
        camera.position.set(p.x, p.y, p.z)
        camera.quaternion.set(q.x, q.y, q.z, q.w)
        return p.x, p.y, p.z


class Car:
    """PhysX's vehicle with the Evoque tuning, and a Shell drawn over it.

    world              the tp.PhysxWorld that steps it
    position, rotation where the chassis' middle spawns (tp.Vector3, tp.Quaternion)
    shell              the Shell to wear (or wear() one later)
    wheel_radius       PhysX's wheel (default: the shell's measured radius, else 0.4)
    tire_friction      default TYRE_MU
    settings           any other tp.PhysxVehicle keyword (chassis_mass=, ...)

    A scene writes steer, throttle and brake (keys(), steer_for(), its own autopilot), then per
    physics step: control(), world.step(DT), sync(); per rendered frame: draw(a)."""

    def __init__(self, world, position, rotation, shell=None, wheel_radius=None, tire_friction=TYRE_MU, **settings):
        if wheel_radius is None:
            wheel_radius = shell.radius if shell is not None else 0.4
        self.world = world
        self.ride = ride_height(wheel_radius)
        self.veh = tp.PhysxVehicle(world, wheel_radius=wheel_radius, tire_friction=tire_friction,
                                   position=position, rotation=rotation, **settings)
        self.steer = self.throttle = self.brake = 0.0
        self.shell = None
        self.was = self.now = self.shown = None
        if shell is not None:
            self.wear(shell)

    def wear(self, shell):
        """Hang a Shell under the chassis and draw it where the car is."""
        self.shell = shell
        shell.hang(self.ride)
        self.was = self.now = None
        self.sync()
        self.draw()

    def respawn(self, position, rotation):
        """Back at a pose, at rest, in the forward gear."""
        self.veh.respawn(position, rotation)
        self.veh.gear = tp.PhysxVehicle.Gear.FORWARD
        self.steer = 0.0
        self.was = self.now = None
        self.sync()
        self.draw()

    @property
    def pos(self):
        p = self.veh.position
        return np.array([p.x, p.y, p.z])

    def axes(self):
        """(ahead, up) of the chassis in the world."""
        q = self.veh.quaternion
        x, y, z, w = q.x, q.y, q.z, q.w
        return (np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]),
                np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]))

    def control(self):
        self.veh.set_steer(self.steer)
        self.veh.set_throttle(self.throttle)
        self.veh.set_brake(self.brake)

    def sync(self):
        """After a step of the physics: where the car is now, and where it was a step ago
        (chassis pose, then the four wheels' local poses)."""
        p, q = self.veh.position, self.veh.quaternion
        now = [np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])]
        for k in range(4):
            lp, lq = self.veh.wheel_local_pose(k)
            now += [np.array([lp.x, lp.y, lp.z]), np.array([lq.x, lq.y, lq.z, lq.w])]
        self.was, self.now = self.now, now
        if self.was is None or float(np.linalg.norm(now[0] - self.was[0])) > 5.0:       # the first step, or a respawn
            self.was = now

    def draw(self, a=1.0):
        """The shell between the car's last two steps (a: 0 the one before, 1 the last). The
        physics steps at a fixed rate and a frame takes what time it takes: drawn at its last
        step, the car moves one step in one frame and two in the next and shakes against its
        own camera. Blended by the time the physics still owes (a = debt / DT) it advances a
        little every rendered frame, at the cost of up to one step of visual latency. A frame
        that is a whole number of steps (a film) draws the last step as it is."""
        if self.now is None:
            self.sync()
        if self.shell is not None:
            self.shell.glaze(True)                        # ride() takes it out again for a camera in the cabin
        if a >= 1.0:
            v = self.now
        else:
            v = []
            for k in range(0, 10, 2):
                # normalised lerp, sign-fixed so it never takes the long way: one step apart
                # (a few degrees at the worst wheelspin) it is the slerp's curve
                q0, q1 = self.was[k + 1], self.now[k + 1]
                q = q0 + ((q1 if float(q0 @ q1) >= 0.0 else -q1) - q0) * a
                v += [self.was[k] + (self.now[k] - self.was[k]) * a, q / max(float(np.linalg.norm(q)), 1e-12)]
        self.shown = (v[0], v[1])
        sh = self.shell
        if sh is None:
            return
        sh.node.position.set(*map(float, v[0]))
        sh.node.quaternion.set(*map(float, v[1]))
        for k in range(4):
            sh.rigs[k].position.set(*map(float, v[2 + 2 * k]))
            sh.rigs[k].quaternion.set(*map(float, v[3 + 2 * k]))

    def view(self):
        """(position, ahead) of the car as it is drawn: what a camera follows."""
        p, (x, y, z, w) = self.shown
        return p, np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
