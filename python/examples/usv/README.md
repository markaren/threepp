# The Mariner USV

A model of Maritime Robotics' Mariner sea drone (MKII) for the USV demos, built the
way the TP-1 rover is (`../rover/`): one spec file, a headless-Blender generator, and a
`.glb` that threepp loads with `GLTFLoader`. The Otter X is built the same way; the Otter
is built from a model NTNU publishes, which the generator fetches. See
[The Otter X](#the-otter-x) and [The Otter](#the-otter) at the end.

| file | what it is |
|---|---|
| `mariner_spec.json` | every number: brochure figures, the lines fitted to the vendor's renders and photo, the sensor tower, the waterjet, the mass budget, the materials |
| `build_mariner_blender.py` | builds the geometry (numpy), exports `mariner.glb` through Blender, and integrates the hydrostatics into `mariner_hydro.json` |
| `../build_common.py` | what every generator shares: the mesh accumulator and its primitives, the hydrostatic integrator, the Blender export |
| `../rigs/usv_rig.py` | the boat for any scene: `StripHull` (her buoyancy tables and the rigid body), her drive (`Waterjet`, `AzimuthPods`, `FixedPods`: thrust, resistance, helm, actuator nodes), `Footprint` (the water her hull displaces) and `Wash` (her propulsors' races, her hull's lane and her waves on the water, in the ocean's wake field); see [In another scene](#in-another-scene) |
| `usv_ocean.py` | the demo on `usv_rig.py`: she floats on the FFT ocean on her own buoyancy tables and runs on a steerable jet (`--boat otterx`: the Otter X on her pods; `--boat otter`: the Otter) |
| `mariner.glb`, `mariner_hydro.json` | generated, not committed |

## Build

From this folder, once (about 45 s; `blender` is your Blender executable):

```
blender --background --factory-startup --python build_mariner_blender.py -- --spec mariner_spec.json --out mariner.glb
```

`python build_mariner_blender.py --hydro-only` rebuilds just `mariner_hydro.json` without
Blender. The build fails if the design draft leaves the brochure's 500 mm by more than
6 cm, if the trim passes 2 deg, or if any closed part is not closed and consistently wound.

## Frame and nodes

X forward, Y up, Z starboard, metres. The origin is on the centreline, on the canoe-body
baseline, halfway along the 5.98 m length overall; the keel shoe and gondola reach
y = -0.082. The root node `mariner` sits at identity.

- `hull`, `collar`, `deck_fittings`, `mast`: meshes.
- `jet` > `jet_steering` (turns about local +Y, +-27 deg; positive swings the exit to
  starboard and turns the boat to starboard) and `jet_reverse_bucket` (local +Z, 0..40 deg
  lowers it across the jet).
- `jet_thrust`, `bow_thruster`: empties at the thrust points, identity rotation.
- Sensor empties (look down local -Z, local +Y up): `camera_main`, `radar`, `gnss_fore`,
  `gnss_aft` (1.19 m baseline), `ais_vhf_antenna`, `lte_antenna_1`, `lte_antenna_2`, `imu`,
  `transducer` (gondola flat, looking down), `moonpool`; lights `nav_light_port`,
  `nav_light_stbd`, `allround_light`, `floodlight_port`, `floodlight_stbd`. Field of view,
  resolution and the like ride along as glTF extras.

## Hydrostatics (`mariner_hydro.json`)

Integrated from the buoyant meshes column by column (the winding number, so the collar
and the hull overlapping count once) and checked against the exact volume (0.09 %).

- `conditions`: lightship, departure (design) and full load, each solved for heave and
  trim: draft, trim, LCB, KB, waterplane area, GM_T, GM_L and the waterline outline.
  Departure (2168 kg) floats at 0.465 m maximum draft, 1.3 deg by the stern.
- `bonjean`: the starboard half-section's immersed area and centroid at 30 stations x 71
  water heights. A strip model sums both halves at the local water height on each side of
  each station; `usv_rig.StripHull` does exactly that, and in flat water it settles on the
  solver's pose (0.467 m, +1.31 deg).

## Demo

```
python usv_ocean.py                          # drive: W/S throttle, A/D steer, Q/E bow thruster,
                                             # R reverse bucket, Space stop, C mast camera, X hull
python usv_ocean.py --calm --drop            # flat water, start displaced, settle
python usv_ocean.py --record 36 --out usv.mp4
```

Hydrostatics come from the tables; the manoeuvring (resistance with a planing hump,
planing lift that grows with trim and moves aft as the bow rises and toward the low side
as she rolls, yaw and sway damping, banking) is a lumped sketch tuned so full throttle
makes the brochure's 24 kn with about 4 deg of running trim.

## What is measured and what is assumed

From the vendor: principal dimensions, dry weight, draft, hull material, propulsion type,
bow thruster, fuel, speed. Fitted by eye and by silhouette to the vendor's side and front
renders and top-down photo: every line and fitting (the side silhouette overlaps the
vendor render at 0.905 IoU). Assumed, and marked in the spec: sensor models and fields of
view, thrust figures, the mass budget, the moonpool position. No vendor marks: the livery
is the orange panel only (`livery.side_text` is empty).

## The Otter X

Maritime Robotics' Otter X, a 4.6 m electric catamaran on two rim-drive azimuth pods.

| file | what it is |
|---|---|
| `otterx_spec.json` | every number: brochure figures, the lines and fittings fitted to the vendor's side and front renders, the mass budget, the materials |
| `build_otterx_blender.py` | builds the geometry (numpy) with `../build_common.py`'s mesh, hydrostatics and export code, exports `otterx.glb` through Blender, and integrates `otterx_hydro.json` |
| `otterx.glb`, `otterx_hydro.json` | generated, not committed |

From this folder, once (about 90 s, most of it the hydrostatics):

```
blender --background --factory-startup --python build_otterx_blender.py -- --spec otterx_spec.json --out otterx.glb
```

`python build_otterx_blender.py --hydro-only` rebuilds just `otterx_hydro.json`. The build
fails if the design draft leaves the brochure's 400 mm by more than its +-100 mm, if the
trim passes 2 deg, or if any buoyant part is not closed and consistently wound.

Frame: X forward, Y up, Z starboard, metres. The origin is on the centreline, on the
pontoon keel line, halfway along the 4.6 m length overall; the skegs reach y = -0.22.
The root node `otterx` sits at identity.

- `pontoons` (both demihulls, skegs, the gondola), `body`, `deck_fittings`, `gantry`: meshes.
- `thruster_port`, `thruster_stbd`: the pods, turning about local +Y (positive turns the
  thrust line toward port and the boat to starboard). Each has a `thruster_<side>_rotor`
  that spins about local +X and a `thrust_<side>` empty at the duct centre, thrust along
  local +X.
- Sensor empties (look down local -Z, local +Y up): `camera_main`, `radar`, `gnss_port`,
  `gnss_stbd` (1.38 m athwartships baseline), `sat_compass`, `ais_vhf_antenna`,
  `mimo_antenna`, `lte_antenna`, `imu`, `transducer`, `mbes_mount`; lights
  `nav_light_port`, `nav_light_stbd`, `ram_light_top`, `ram_light_mid`, `ram_light_bottom`
  (red-white-red), `floodlight`.

`otterx_hydro.json` has the same layout as the Mariner's: lightship (950 kg), survey
(1030 kg, the design condition) and full load (1180 kg), and Bonjean tables at 23
stations x 78 water heights. At the survey load she floats at 0.365 m moulded draft,
0.06 deg by the head, GM_T 2.57 m.

From the vendor: principal dimensions, draft, dry weight (< 1000 kg), hull material,
propulsion type and power, battery count, the sensor and radio list. The brochure gives
L x W x H 4600 x 2213 x 1900 mm; the product page swaps width and height, and the front
render's gantry measures 2.17 m across. Fitted to the vendor's side and front renders:
the lines, the body blocks, the gantry and the fittings. The side render is a mild
perspective from above and astern; projected through that camera, the model's silhouette
overlaps the render at 0.957 IoU. Assumed, and marked in the spec: the mass budget and
battery placement, the loading conditions, thrust, sensor models, the transducer and
gondola. The head is two blocks with a pole slot between them on the centreline, open
forward, upward and down through the tunnel roof (`body.head_opening`): the front render
shows it as the grey channel between the white panels, and the vendor photo shows a survey
pole standing in it. The model has the slot and no pole; `mbes_mount` is in it, and
`camera_main` stands on the bridge behind it.

### Otter X demo

```
python usv_ocean.py --boat otterx            # drive: W/S throttle (S past zero: astern),
                                             # A/D steer both pods, Q/E turn on the spot,
                                             # Space stop, C mast camera, X hull
python usv_ocean.py --boat otterx --calm --drop
python usv_ocean.py --boat otterx --record 36 --out otterx.mp4
```

The strip model and the rigid body are the Mariner's; the boat-specific half is her drive,
`usv_rig.AzimuthPods`. Both pods steer to the helm's angle (+-35 deg) and push along
that line from the duct centres; Q/E moves 60 % of full thrust from one pod to the other.
Thrust falls from 900 N per pod at bollard to 60 % of that at the top speed, and astern
gives 60 %. The resistance of a displacement catamaran (linear and quadratic terms and a
mild wave-making hump at Froude number 0.45) is tuned so full throttle makes 8 kn in flat
water, an assumed figure until the vendor publishes one. Each pod loses thrust as the
aft sections on its side leave the water. In flat water she settles on the solver's pose
(0.582 m maximum draft against 0.583, -0.09 deg trim against -0.06). In the scripted run
she reaches 7.6 kn in the default sea, turns at about 20 deg/s on full helm, stops from
5 kn in 4 s on the pods astern, and turns on the spot at about 18 deg/s.

The ocean's hull footprint is a single monohull plan form, so the water in the tunnel
between the pontoons lies flat on her waterline plane.

## The Otter

Maritime Robotics' Otter, the 2 m electric catamaran: 2000 x 1080 x 1065 mm, 62 kg dry,
two fixed electric pods (she steers on differential thrust).

| file | what it is |
|---|---|
| `otter_spec.json` | the source model (URL, pinned sha256, licence, attribution, how its parts map to the nodes and materials), every position measured on it, the product page's figures, the mass budget, the materials |
| `build_otter_blender.py` | fetches the source model, turns it into the vessel frame and the nodes below, exports `otter.glb` through Blender, and integrates `otter_hydro.json` from its pontoons, with `../build_common.py`'s fetch, glTF reader, hydrostatics and export code |
| `otter.glb`, `otter_hydro.json` | generated, not committed |

The geometry is the Otter Jan Henrik Lenes made for his USV simulator
([jhlenes/usv_simulator](https://github.com/jhlenes/usv_simulator)) from Maritime Robotics'
data, as NTNU's ITK publishes it with the Gemini data
([3d_models/Otter](https://www.itk.ntnu.no/milliampere-data/gemini/3d_models/Otter/)), under
the MIT licence. It is not in this repository. The first build fetches it (12 MB) into
`~/.cache/threepp/models/otter_ntnu/` (`$THREEPP_MODEL_CACHE` moves the cache) with its
`LICENSE.txt` and an `ATTRIBUTION.txt`; every build checks it against the sha256 the spec
pins, so a model republished under the same URL stops the build rather than changing the
boat. `otter.glb` carries the copyright and the attribution in its asset copyright and its
root's extras, and the licence text in the extras too; keep them if you pass it on.

```
blender --background --factory-startup --python build_otter_blender.py -- --spec otter_spec.json --out otter.glb
```

About 15 s. `python build_otter_blender.py --hydro-only` rebuilds just `otter_hydro.json`
(it fetches the model too, without Blender). `--source PATH` builds from a copy you
already have, checked against the same hash. The build fails if the budget does not add
up to 62 kg; if the spec's length, beam, height, lowest point, pontoon deck, rotor axes,
blade tips or struts leave the model's own by more than a few millimetres; or if any
condition trims more than 2 deg or puts the pontoon decks within 5 cm of the water.

Frame as the others; the origin is at the lowest point of the pontoons' keel line. The
source is Y up with her bow toward -Z; the generator turns it and lifts it 0.718 m. The
thruster guards reach y = -0.073, the propeller tips y = -0.052 and the housing on the
centre mount y = -0.026. The root node `otter` sits at identity.

- `pontoons`, `body` (deck plate, orange hatches, the pontoons' fittings, lettering),
  `frame` (the black frames fore and aft, the thruster guards, the centre mount),
  `deck_fittings` (GNSS antennas, whip, the pucks and glands on the deck), `gantry`
  (A-frame, box, posts, the camera arch, sidelights): meshes. The source's 346 parts go
  to these by name for the listed ones and by where they sit for the rest
  (`source.parts`); its six colour swatches and its uncoloured parts map onto the spec's
  materials (`source.material_map`).
- `thruster_port`, `thruster_stbd`: the pods and their struts, fixed. Each has a
  `thruster_<side>_rotor` (the source's two-bladed propeller, centred on its axis) that
  spins about local +X and a `thrust_<side>` empty at the propeller.
- Empties: `camera_main` (the front of the round camera in the gantry's arch),
  `gnss_fore`, `gnss_aft` (1.74 m fore-and-aft baseline), `ais_vhf_antenna`,
  `lte_antenna`, `imu`, `transducer` (the bottom of the housing on the centre mount),
  `nav_light_port`, `nav_light_stbd`.

The hydrostatics come from the source's pontoons. They are open where their battery wells
and a few glands are (and at T-junctions of the tessellation), so the column integrator
would find columns with no top; `build_common.capped` closes every boundary loop with a
fan, which caps the wells at their rims, as the hatches do. Lightship 62 kg, survey (77 kg,
the design condition) and full load (92 kg, the vendor's 30 kg payload). At the survey
load she floats at 0.209 m on the pontoons (0.276 m to the guards' feet), 0.4 deg by the
head, GM_T 1.10 m.

From the vendor: the three dimensions, dry weight, speed, endurance, payload, the battery
and thruster count. From the source model: the geometry and every position in the spec;
it agrees with the vendor's 2000 x 1080 x 1065 mm. Assumed, and marked in the spec: the
mass budget, thrust, sensor models, which deck antenna is which, the transducer. The
budget's centroids are still the earlier hand-drawn model's: the source's battery wells
are amidships and low, and the packs moved there with the rest of the budget as it is
trim her 2.5 to 3.5 deg by the stern, past the gate, so the budget waits for a weighed
figure.

### Otter demo

```
python usv_ocean.py --boat otter             # drive: W/S throttle (S past zero: astern),
                                             # A/D steer on the thrust difference,
                                             # Space stop, C mast camera, X hull
python usv_ocean.py --boat otter --calm --drop
python usv_ocean.py --boat otter --record 36 --out otter.mp4
```

Her drive, `usv_rig.FixedPods`, is the Otter X's at her size with fixed pods: the helm moves
60 % of full thrust from one pod to the other, so with the throttle at zero she turns on
the spot. 110 N per pod at bollard (assumed), 60 % of it at the top speed and astern; the
resistance is tuned so full throttle makes the vendor's 4.5 kn. The cameras stand at 0.45
of the distances the larger boats use. In flat water she settles on the solver's pose
(0.275 m to the guards' feet and -0.42 deg against 0.276 and -0.42). In the scripted run
she reaches 4.4 kn, trims 2 to 3.5 deg by the stern at that speed (the pods push 0.27 m
below her centre of gravity), turns at about 21 deg/s under way and 37 deg/s on the spot,
and stops from 2.5 kn in under 2 s. She rides the default sea (7 m/s over 30 km) within
5 deg of roll.

## In another scene

`../rigs/usv_rig.py` imports no renderer and reads no scene's globals. A scene loads the `.glb`, makes
the hull on its ocean, and steps her after each render (`sample_height` reads the last rendered
field):

```python
from usv_rig import Footprint, StripHull, Wash, drive_for

ocean.wake_field.resolution = 1024          # before the first render; .patches = one for each boat
ocean.wake_field.ripple_resolution = 512    # and the waves she makes (0, the default: none)
boat = tp.GLTFLoader().load("usv/otter.glb").scene
hull = StripHull("otter", ocean)             # spec_dir=... for a boat kept elsewhere
hull.seat(x, z, heading)
footprint = Footprint(hull, ocean)          # ocean.vessel(i) where several boats share the sea
drive = drive_for(hull).bind(boat)
wash = Wash(hull, drive, ocean, 0)          # patch 0 of the wake field is hers
```

What she leaves on the water is the ocean's wake field (`ocean.wake_field`, `tp.DisplacedMesh.WakeField`):
patches of simulated surface that trail whoever is making a mark, world-anchored and without the
foam texture's repeat. Each texel carries foam, the bubbles under the surface, turbulence, the lane
where the short waves are flattened, and the water's own velocity; the field is carried by that
velocity and stirred by its turbulence, so a race is drawn out and torn by motion. The field knows
nothing of boats. A producer is a source (`ocean.add_wake_source`): a point, the water velocity it
imparts, a radius, and how much of each quantity it puts in. `Wash` makes the sources of a boat:
each propulsor's race from its thrust by momentum theory (`race()`; `Drive.thrusts(u)` names a
drive's propulsors), run to where it has widened to the surface, with air by how hard it is for the
water over it, and the lane her hull drags from each stern. Each frame: `ocean.clear_wake_sources()`
once, then every boat's `wash.update(dt)`. Anything else puts its own with `wash.put(...)`, such as
a kayak's paddle blades (`Wash(hull, None, ...)` is a hull with no
propulsor).

Her waves are the field's ripples (`wake_field.ripple_resolution`). Each patch holds the spectrum of
a small linear sea, every wavenumber turning at its own deep-water rate, and a source's `push` (the
force in N it bears down on the water with) forces it. `Wash` lays her weight out as her hulls carry
it: the Bonjean strips at her design waterline, a stretch of hull's share of the buoyancy where its
centroid is and as wide as it is at the water, so a fine bow is a narrow load and a catamaran is
two. No wave is drawn. At rest she makes none; under way the waves that keep up with her are the
ones that grow, which is the Kelvin fan of her speed, bent where she turned; two boats' fans pass
through each other. The sea is periodic over its side, so her waves live in a window round her
(`Wash(..., ripples=side)`, 10 of her lengths by default) and die before they have crossed it. They
are slope on the water's normal, not height: they do not move a boat, and they meet no shore.

Under her own power, `hull.drive = drive`: the scene writes `drive.throttle_cmd` and
`drive.steer_cmd`, and each frame calls `drive.tick(dt)`, `hull.advance(dt, substeps)`,
`footprint.update()`, `ocean.clear_wake_sources()`, `wash.update(dt)`, `hull.place(boat)`,
`drive.pose()`. That is `usv_ocean.py`.

On a route, `hull.drive` stays `None` and a soft DP holds her to `hull.set_target(...)`; the
drive then only shows the motion: `drive.follow(u, yaw_rate, dt)` turns the nozzle or pods and
spins the rotors as the path implies.

What the strip model needs beyond the tables is the spec's `strip_model` block: `probe_z`, the
half-breadth where each side's water level is read, and `footprint`, the ocean's hull footprint.
A spec without one gets both from its design waterline.
