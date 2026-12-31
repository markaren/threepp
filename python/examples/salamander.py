"""A fire salamander made from nothing: sculpted, thinned, painted and walking, in one file.

    python salamander.py                       # a window; it takes some seconds to make
    python salamander.py --headless out.png    # one picture, without a window

There is no model, scan or picture file behind it. The steps, in the order of the file:

  1. Sculpt it as a function: how far is a point from the skin?   tp.sdf
  2. Paint it as a function: what colour is the skin here?
  3. Make a light mesh that looks like the heavy one              tp.thin_geometry, tp.unwrap, tp.Bake
  4. Give it bones, and let the skin follow them                  tp.skin_weights, tp.SkinnedMesh
  5. Walk: the feet stand still on the ground and the body goes over them
  6. A forest floor to walk on, painted the same way

Drag to orbit, wheel to zoom.  1 the finished animal, 2 the shape alone, 3 its triangles.  SPACE stops it.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threepp as tp
from threepp import sdf

# Lengths are in centimetres. It looks along z, y is up and its left is x.
SPINE = np.array([[0, 1.2, -3], [0, 1.3, -1.4], [0, 1.32, .2], [0, 1.28, 1.8], [0, 1.25, 3.3], [0, 1.35, 4.6]])  # hips to neck
TAIL = np.array([[0, 1.2, -3], [0, 1.08, -4.6], [0, .92, -6.2], [0, .74, -7.8], [0, .56, -9.4], [0, .4, -11], [0, .27, -12.3]])
FRONT = np.array([[.75, 1.1, 3.2], [2, 1.4, 2.6], [2.45, .3, 3.3]])  # shoulder, elbow, wrist
HIND = np.array([[.7, 1.05, -3], [2, 1.3, -2.4], [2.55, .3, -3.2]])  # hip, knee, ankle
MIDDLE = np.concatenate([TAIL[:0:-1], SPINE])  # tip of the tail to neck
EYE = np.array([.88, 1.85, 6.02])
GAZE = np.array([.9, .08, .43])  # which way the left one looks
LOW, HIGH = (-4.6, -.3, -13), (4.6, 3.2, 7.6)  # a box round all of it


# 1. Sculpt -------------------------------------------------------------------------------------

def shape(p):
    """How far each of the (N, 3) points is from the skin, below zero inside."""
    x, y, z = p.T
    m = np.stack([np.abs(x), y, z], 1)  # what is made on the left is there on the right too
    # Trunk and tail: a tube through the middle, its line smoothed, a little wider than tall.
    at = np.linspace(-12.3, 4.6, 45)
    smooth = lambda v: np.convolve(np.pad(np.interp(at, MIDDLE[:, 2], v), 2, "edge"), np.ones(5) / 5, "valid")
    radii = smooth([.17, .3, .44, .58, .7, .82, .98, 1.27, 1.33, 1.16, .9, .86])
    d = sdf.tube(p * (1, 1.12, 1), np.stack([0 * at, 1.12 * smooth(MIDDLE[:, 1]), at], 1), radii, .1)
    # A dozen folds down each flank, and fainter ones along the tail.
    deep = np.interp(z, [-12, -10, -4, -3.2, -2.6, 2.4, 2.9], [0, .06, .07, .02, .11, .11, 0])
    fold = np.exp(-((z * 1.95 + .25 * np.sin(y * 2)) % 1 - .5) ** 2 / .012)
    d += deep * fold * np.clip(np.abs(x) - .3, 0, 1) * np.clip(2.2 - y, 0, 1)
    # The head is broad and flat: skull, snout, the gland behind each eye, the lids.
    head = sdf.ellipsoid(m, (0, 1.5, 5.4), (1.16, .7, 1.45))
    head = sdf.join(head, sdf.ellipsoid(m, (0, 1.4, 6.3), (.84, .52, .74)), .35)
    head = sdf.join(head, sdf.ellipsoid(m, (.78, 1.66, 4.75), (.42, .43, .95)), .1)
    head = sdf.join(head, sdf.ellipsoid(m, (.74, 1.84, 5.95), (.38, .34, .46)), .16)
    d = sdf.join(d, head, .35)
    mouth = y - (1.32 + .05 * np.cos(x * 1.6) - .03 * (6.9 - z))
    d += .06 * np.exp(-(mouth / .045) ** 2) * np.clip((z - 5) * 2, 0, 1)
    d = sdf.cut(d, sdf.sphere(m, (.27, 1.56, 7), .05), .05)  # nostrils
    d = sdf.join(d, limb(m, FRONT, [.52, .4, .33], 4), .35)
    d = sdf.join(d, limb(m, HIND, [.62, .46, .36], 5), .35)
    # The eye sits in its lids: a thicker ball, open to the front, the upper lid farther over it than the lower.
    lids = sdf.meet(sdf.sphere(m, EYE, .385), sdf.halfspace(m, EYE + .13 * GAZE, GAZE + (0, -.35, 0)), .05)
    d = sdf.join(sdf.cut(d, sdf.sphere(m, EYE + .12 * GAZE, .32), .05), lids, .06)
    return sdf.join(d, sdf.sphere(m, EYE, .33))


def limb(p, joints, radii, toes):
    palm = joints[2] + (.12, -.1, .3)
    d = sdf.join(sdf.tube(p, joints, radii, .25), sdf.ellipsoid(p, palm, (.42, .2, .45)), .2)
    for i, turn in enumerate(np.linspace(-.45, 1.25, toes)):  # they fan out, the middle ones are the longest
        way = np.array([np.sin(turn), 0, np.cos(turn)])
        tip = .3 + .62 * (1 - .4 * abs(2 * i / (toes - 1) - 1))
        line = [palm + .15 * way, palm + (.15 + tip / 2) * way + (0, .03, 0), palm + tip * way + (0, -.17, 0)]
        d = sdf.join(d, sdf.tube(p, line, [.17, .12, .08]), .1)
    return d


# 2. Paint --------------------------------------------------------------------------------------

def paint(p, normals):
    """At each of the points: the colour, how high the finest skin stands, and how rough it is."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    n = lambda size, seed: sdf.noise(p / size, seed)
    # Broken rows of blotches along the back, one on each gland, some on the legs.
    turn = np.arctan2(x, y - np.interp(z, MIDDLE[:, 2], MIDDLE[:, 1]))  # 0 on the back, pi under the belly
    rows = np.exp(-((turn - .75) / .4) ** 2) * (x < 1.35)
    legs = np.clip((x - 1.35) * 3, 0, 1) * np.clip(normals[:, 1] * 2 + .8, 0, 1)
    gland = np.exp(-1.2 * (((x - .78) / .42) ** 2 + ((z - 4.8) / .95) ** 2 + ((y - 2) / .5) ** 2))
    blotch = 1.15 * rows + .9 * legs + 1.7 * gland + 1.15 * n(1.25, 3) + .2 * n(.45, 4) - .95
    blotch += .13 * n(.17, 5) + .08 * n(.07, 6)  # their edges are ragged
    yellow = np.clip(blotch / .07 + .5, 0, 1)[:, None]
    deep = np.clip(1 - blotch / .5, 0, 1)[:, None]  # more orange towards the edge
    colour = (1 - deep) * (.88, .42, .004) + deep * (.8, .27, .002)
    colour = (1 - yellow) * (.012, .011, .013) + yellow * colour * (1 + .14 * n(.3, 7) + .1 * n(.06, 8))[:, None]
    # The skin is all small grains. Pores open on the glands and in a row down each side of the spine.
    grain, _, number = sdf.cells(p / .085, 2)
    height = .0055 * np.clip(1 - 1.6 * grain ** 2, 0, 1) * (.5 + number) + .006 * n(.16, 9)
    near, _, _ = sdf.cells(p / .17, 3)
    pores = np.exp(-(near / .2) ** 2) * np.clip(gland * 1.6 - .3, 0, 1)
    beside = np.hypot((z / .38 % 1 - .5) * .38, x - .2 - .02 * n(.4, 10)) * np.where((z > -9) & (z < 4) & (turn < 1), 1, 9)
    height += .03 * np.exp(-(beside / .09) ** 2) - .04 * np.exp(-(beside / .035) ** 2) - .035 * pores
    colour *= 1 - .75 * np.maximum(pores, np.exp(-(beside / .04) ** 2))[:, None]
    rough = .34 + .1 * n(.2, 11)
    # The eye: a wide pupil in a dark brown iris with some gold in it.
    ball = np.stack([x, y, z], 1) - EYE
    colour *= np.clip((np.linalg.norm(ball, axis=1) - .335) / .04, .02, 1)[:, None]  # dark along the lids
    eye = np.linalg.norm(ball, axis=1) < .338
    off = np.arccos(np.clip(ball[eye] @ GAZE / .33, -1, 1))[:, None]  # how far off the middle, as an angle
    gold = np.clip(.5 + n(.035, 12)[eye][:, None], 0, 1) * np.exp(-((off - .62) / .16) ** 2)
    iris = (.03, .012, .004) + gold * (.2, .085, .012)
    colour[eye], height[eye], rough[eye] = np.where(off < .5, .002, iris * (off < 1)), 0, .03
    return colour, height, rough


# 3. A light mesh that looks like the heavy one -------------------------------------------------

def make_body(size=2048):
    """The geometry and its material."""
    sculpture = sdf.mesh(shape, LOW, HIGH, .03)  # every fold is in its triangles
    light = sculpture.geometry()
    light.delete_attribute("normal")  # thinning goes further without them
    light = tp.thin_geometry(light, off=.012)  # nowhere farther than that from where it was
    light.compute_vertex_normals()
    flat = tp.unwrap(light, size=size)  # cut open and laid out flat, so a picture fits on it
    bake = tp.Bake(flat.geometry, size)
    skin = bake.onto(sculpture.geometry(), reach=.1)  # where on the sculpture each pixel belongs

    colour, height, rough = paint(skin.positions, skin.normals)
    shade = skin.interpolate(sdf.occlusion(shape, sculpture.positions, sculpture.normals, .8))
    m = tp.MeshPhysicalMaterial()
    m.map = bake.texture(colour)
    m.normal_map = bake.normal_map(bake.relief(height, skin.positions, skin.normals))  # the folds come back here
    m.ao_map = m.roughness_map = bake.texture(np.stack([shade, rough, 0 * rough], 1), srgb=False)
    m.roughness = 1
    m.clearcoat, m.clearcoat_roughness = .7, .18  # it is wet
    print(f"{len(sculpture.index):,} triangles thinned to {light.get_index().size // 3:,}, laid flat in {flat.count} pieces")
    return flat.geometry, m


# 4. Bones, and 5. how they walk ----------------------------------------------------------------

class Salamander:
    STRIDE = 3.6  # cm forward for each round of the four feet
    ON_GROUND = .7  # the share of a round a foot stands
    SWING = .3  # how far hips and shoulders turn
    COMES_DOWN = {"leftHind": 0, "leftFront": .43, "rightHind": .5, "rightFront": .93}  # when in the round

    def __init__(self, geometry, material, path):
        self.path, self.names, self.parents, places = path, ["hips"], [0], [SPINE[0]]

        def chain(name, parent, joints):
            for i, joint in enumerate(joints):
                self.parents.append(len(self.names) - 1 if i else parent)
                self.names.append(f"{name}{i + 1}")
                places.append(joint)

        chain("spine", 0, SPINE[1:])
        chain("tail", 0, TAIL[1:-1])
        for side, mirror in ("left", (1, 1, 1)), ("right", (-1, 1, 1)):
            chain(side + "Front", self.names.index("spine4"), FRONT * mirror)
            chain(side + "Hind", 0, HIND * mirror)
        self.rest = np.array(places)

        bones = [tp.Bone() for _ in self.names]
        for i, (bone, parent) in enumerate(zip(bones, self.parents)):
            bone.name = self.names[i]
            bone.position.set(*(self.rest[i] - self.rest[parent] if i else self.rest[0]))
            if i:
                bones[parent].add(bone)
        self.mesh = tp.SkinnedMesh(geometry, material)
        self.mesh.add(bones[0])
        self.mesh.update_matrix_world(True)
        skeleton = tp.Skeleton(bones)
        # How much each vertex follows each bone. A bone runs to the next one; the last of a chain is told where it ends.
        weights = tp.skin_weights(geometry, skeleton, ends={"spine5": (0, 1.4, 7), "tail5": TAIL[-1]})
        tp.set_skin_weights(geometry, weights)
        self.mesh.bind(skeleton, tp.Matrix4())
        self.mesh.cast_shadow = self.mesh.receive_shadow = True
        self.mesh.frustum_culled = False
        self.bones = tp.TransformBatch(bones)

    def walk(self, distance):
        """Puts every bone where it is when the animal has come so far along its path."""
        rest, parents, path = self.rest, self.parents, self.path
        at, turned = np.zeros_like(rest), np.zeros((len(rest), 3, 3))  # each bone in the world
        round_ = distance / self.STRIDE
        # Hips and shoulders turn against each other, the back bends between them and a wave runs down the tail.
        wave = lambda late: self.SWING * np.cos(2 * np.pi * (round_ - late))
        swing = [*np.linspace(-wave(0), wave(0), 5), .25 * wave(0)] + [-(1 + .12 * i) * wave(.12 * i) for i in range(1, 6)]
        at[0] = path(distance + rest[0, 2])[0] + (0, rest[0, 1], 0)
        for i in range(len(swing)):
            if i:
                at[i] = self.carried(i, at, turned)
            turned[i] = about_y(path(distance + rest[i, 2])[1] + swing[i])

        for leg, comes_down in self.COMES_DOWN.items():
            a, b, c = (self.names.index(leg + k) for k in "123")
            at[a] = self.carried(a, at, turned)
            # The foot stands where it came down, and then goes over to where it stands next.
            step, part = divmod(round_ - comes_down, 1)
            (p0, way0), (p1, way1) = (path((s + comes_down + self.ON_GROUND / 2) * self.STRIDE + rest[c, 2]) for s in (step, step + 1))
            p0, p1 = (p + about_y(way) @ (rest[c, 0], rest[c, 1], 0) for p, way in ((p0, way0), (p1, way1)))
            t = max(0, (part - self.ON_GROUND) / (1 - self.ON_GROUND))
            over, lift = t * t * (3 - 2 * t), np.sin(np.pi * t)
            at[c] = p0 + over * (p1 - p0) + (0, .5 * lift, 0)
            turned[c] = about_y(way0 + over * (way1 - way0)) @ about_x(.7 * lift * (1 - t))
            # The elbow or knee goes where both bones keep their length, bent out as it is at rest.
            upper, lower = np.linalg.norm(rest[b] - rest[a]), np.linalg.norm(rest[c] - rest[b])
            far = np.linalg.norm(at[c] - at[a])
            to = (at[c] - at[a]) / far
            far = min(far, .999 * (upper + lower))
            along = (upper ** 2 - lower ** 2 + far ** 2) / (2 * far)
            out = turned[parents[a]] @ (rest[b] - (rest[a] + rest[c]) / 2)
            out -= to * (out @ to)
            at[b] = at[a] + along * to + np.sqrt(upper ** 2 - along ** 2) * out / np.linalg.norm(out)
            turned[a] = axes(at[b] - at[a], to) @ axes(rest[b] - rest[a], rest[c] - rest[a]).T
            turned[b] = axes(at[c] - at[b], to) @ axes(rest[c] - rest[b], rest[c] - rest[a]).T

        # From places in the world to places as seen from the parent.
        local = np.zeros((len(rest), 7))
        local[0] = *at[0], *quaternion(turned[0])
        for i, parent in enumerate(parents[1:], 1):
            back = turned[parent].T
            local[i] = *(back @ (at[i] - at[parent])), *quaternion(back @ turned[i])
        self.bones.set(local)

    def carried(self, i, at, turned):
        parent = self.parents[i]
        return at[parent] + turned[parent] @ (self.rest[i] - self.rest[parent])


def about_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def about_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def axes(x, y):
    """Three axes: the first along x, the second as near y as it can be."""
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)


def quaternion(r):
    a, b, c = r.diagonal()
    size = np.sqrt(np.maximum(0, [1 + a - b - c, 1 - a + b - c, 1 - a - b + c, 1 + a + b + c])) / 2
    return np.copysign(size, [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], 1])


def make_path(radius=15):
    """A closed round with bends both ways: (the place, the way it goes there) after so many centimetres."""
    a = np.linspace(0, 2 * np.pi, 2001)
    r = radius * (1 + .3 * np.cos(2 * a) + .06 * np.sin(3 * a))
    x, z = r * np.cos(a), r * np.sin(a)
    length = np.append(0, np.cumsum(np.hypot(np.diff(x), np.diff(z))))
    way = np.unwrap(np.arctan2(np.gradient(x), np.gradient(z)))

    def path(d):
        rounds, d = divmod(d, length[-1])
        place = np.array([np.interp(d, length, x), 0, np.interp(d, length, z)])
        return place, np.interp(d, length, way) + rounds * (way[-1] - way[0])

    return path


# 6. The forest floor ---------------------------------------------------------------------------

def make_ground(size=2048):
    """Wet soil, painted and baked like the animal."""
    plane = tp.PlaneGeometry(130, 130)
    plane.rotate_x(-np.pi / 2)
    bake = tp.Bake(plane, size)
    n = lambda width, seed: sdf.noise(bake.positions / width, seed)
    crumbs, _, number = sdf.cells(bake.positions / .55, 5)
    height = .16 * n(3, 1) + .08 * n(.9, 2) + .05 * n(.35, 3) + .025 * n(.15, 4) + .1 * number * np.clip(1 - 2 * crumbs, 0, 1)
    wet = np.clip(.35 - 2.5 * (.3 * n(7, 9) + height), 0, 1)  # water stands in the hollows
    soil = .05 + .018 * n(4, 6) + .02 * n(.4, 7) + .012 * n(.12, 8) + .05 * number * np.clip(1 - 2 * crumbs, 0, 1)
    m = tp.MeshStandardMaterial()
    m.map = bake.texture((np.clip(soil, .01, 1) * (1 - .4 * wet))[:, None] * (1, .7, .44))
    m.normal_map = bake.normal_map(bake.relief(height * (1 - .8 * wet)))
    m.roughness_map = bake.texture(np.stack([0 * wet, .9 - .65 * wet, 0 * wet], 1), srgb=False)
    m.roughness = 1
    ground = tp.Mesh(plane, m)
    ground.position.y = -.06  # its toes press a little into it
    ground.receive_shadow = True
    return ground


def make_plants(path, seed=4):
    """Moss, wood sorrel and ferns, wherever they leave room to walk."""
    rng = np.random.default_rng(seed)
    trodden = np.array([path(d)[0][[0, 2]] for d in np.arange(0, 130, .5)])
    group = tp.Group()
    for plant, level, count, scale, room, reach, apart in (  # room: cm to the path, apart: to the next one
            (tp.WildPlant.FeatherMoss, 0, 190, 62, 11.6, 60, 5),
            (tp.WildPlant.WoodSorrel, 0, 34, 60, 13.5, 54, 9),
            (tp.WildPlant.WoodFern, 0, 16, 62, 37, 64, 15),
            (tp.WildPlant.FeatherMoss, 0, 150, 38, 8.2, 32, 3.2)):  # small tufts, nearer
        places = np.empty((0, 2))
        for place in rng.uniform(-reach, reach, (5000, 2)):
            clear = np.linalg.norm(trodden - place, axis=1).min() > room and np.linalg.norm(place) < reach
            if clear and len(places) < count and (np.linalg.norm(places - place, axis=1) > apart).all():
                places = np.vstack([places, place])
        for kind in range(3):  # three plants of each sort, each at many places
            some = places[kind::3]
            size = scale * rng.uniform(.85, 1.15, len(some))
            at = np.tile(np.eye(4), (len(some), 1, 1))
            at[:, :3, :3] = [s * about_y(a) for s, a in zip(size, rng.uniform(0, 2 * np.pi, len(some)))]
            at[:, 0, 3], at[:, 1, 3], at[:, 2, 3] = some[:, 0], -.1, some[:, 1]
            mesh = tp.InstancedMesh(tp.make_wild_plant(plant, kind, level), tp.make_wild_plant_material(plant), len(some))
            mesh.set_matrices(at)
            mesh.cast_shadow = plant != tp.WildPlant.WoodFern  # from so high up a real shadow is all blur
            mesh.receive_shadow = True
            mesh.frustum_culled = False
            group.add(mesh)
    return group


def build_scene(renderer):
    scene = tp.Scene()
    haze = tp.Color(.035, .055, .028)
    scene.background = tp.Background(haze)
    scene.set_fog_exp2(haze, .007)
    scene.environment = tp.PMREMGenerator(renderer).from_scene(tp.RoomEnvironment(), .04)
    scene.environment_intensity = .32
    sun = tp.DirectionalLight(0xfff0d8, 4)
    sun.position.set(16, 34, 24)
    sun.cast_shadow = True
    sun.set_shadow_frustum(-45, 45, 45, -45)
    sun.shadow.map_size.set(4096, 4096)
    sun.shadow.radius = 3
    sun.shadow.bias = -.0004
    path = make_path()
    salamander = Salamander(*make_body(), path)
    scene.add(sun, salamander.mesh, make_ground(), make_plants(path))
    return scene, salamander


def main():
    ap = argparse.ArgumentParser(description="A fire salamander: sculpted, thinned, painted and walking.")
    ap.add_argument("--headless", metavar="PNG", help="render one frame without a window and save it")
    ap.add_argument("--size", default="1280x720", help="window size WxH (default 1280x720)")
    args = ap.parse_args()
    w, h = (int(v) for v in args.size.lower().split("x"))

    canvas = tp.Canvas("threepp - salamander", width=w, height=h, headless=bool(args.headless))
    renderer = tp.GLRenderer(canvas)
    renderer.shadow_map_enabled = True
    renderer.tone_mapping = tp.ToneMapping.ACESFilmic
    scene, salamander = build_scene(renderer)

    walked = 28.
    salamander.walk(walked)
    look = lambda: salamander.path(walked - 1.5)[0] + (0, 1, 0)
    target = look()
    camera = tp.PerspectiveCamera(32, canvas.aspect(), .5, 400)
    camera.position.set(*(target + about_y(salamander.path(walked)[1]) @ (19.5, 12.7, 13.7)))
    camera.look_at(*target)

    composer = tp.EffectComposer(renderer, samples=4)
    composer.add_pass(tp.RenderPass(scene, camera))
    gtao = tp.GTAOPass(scene, camera, *renderer.size())
    gtao.update_gtao_material(radius=2.5, thickness=1.0)
    composer.add_pass(gtao)
    lens = tp.BokehPass(scene, camera, 25, .00035, .006)
    composer.add_pass(lens)

    if args.headless:
        for _ in range(3):  # a couple of frames so the environment's PMREM is built
            composer.render()
        os.makedirs(os.path.dirname(os.path.abspath(args.headless)), exist_ok=True)
        renderer.save_frame(args.headless)
        print(f"saved {args.headless}")
        return

    controls = tp.OrbitControls(camera, canvas)
    controls.enable_damping = True
    controls.target = tp.Vector3(*target)

    def on_resize(width, height):
        camera.aspect = width / max(height, 1)
        camera.update_projection_matrix()
        renderer.set_size(width, height)
        composer.set_size(width, height)

    canvas.on_window_resize(on_resize)

    finished, bare, triangles = salamander.mesh.material, tp.MeshStandardMaterial(), tp.MeshStandardMaterial()
    bare.color = triangles.color = tp.Color(.3, .26, .21)
    triangles.wireframe = True
    clock, going, held = tp.Clock(), True, False

    def animate():
        nonlocal walked, target, going, held
        dt = min(clock.get_delta(), .1)
        for key, material in ("1", finished), ("2", bare), ("3", triangles):
            if canvas.is_key_down(key):
                salamander.mesh.set_material(material)
        space = canvas.is_key_down("SPACE")
        going, held = going != (space and not held), space
        if going:
            walked += 3.6 * dt
            salamander.walk(walked)
        # The camera comes along.
        before, target = target, look()
        camera.position.add(tp.Vector3(*(target - before)))
        controls.target = tp.Vector3(*target)
        controls.update()
        lens.focus = np.linalg.norm([camera.position.x, camera.position.y, camera.position.z] - target) - 2
        composer.render(dt)

    canvas.animate(animate)


if __name__ == "__main__":
    main()
