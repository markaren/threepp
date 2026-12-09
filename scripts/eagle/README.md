# White-tailed eagle (havørn)

Builds an adult *Haliaeetus albicilla* as glTF. Geometry, textures, skeleton and animations all come
from the code here; there are no imported models or images.

## Build

```
pip install numpy scipy pillow
python scripts/eagle/build.py [--out FOLDER]
```

About 20 seconds, no GPU, no threepp module. The default folder is `scripts/eagle/out/`, which git ignores.
The same code gives the same files.

| file | what |
| --- | --- |
| `eagle.glb` (33 MB, 390k triangles) | one rig: 15 joints, one shape target `Perched` per mesh, opens perched |
| `eagle_perched.glb` (18 MB) | the perched bird alone, no skeleton or shape targets |

| clip in `eagle.glb` | length | |
| --- | --- | --- |
| `Perched` | 4 s | loops; looks left and right |
| `TakeOff` | 5.2 s | once; leaves the perch |
| `Land` | 6 s | once; ends in the pose `TakeOff` starts from |
| `Flap` | 0.62 s | loops |
| `Glide` | 3 s | loops |
| `FlapGlide` | 3.72 s | loops; beats, glides, beats |

## Placing it

Metres, +z forward, +y up. For `Perched`, `TakeOff` and `Land` the node's origin is where the toes grip:
put it on the perch and turn it to a heading.

Turn off frustum culling on its meshes: their bounds do not follow the animation.

```python
res = tp.GLTFLoader().load("scripts/eagle/out/eagle.glb")
meshes = []
res.scene.traverse(lambda o: meshes.append(o) if isinstance(o, tp.Mesh) else None)
for m in meshes:
    m.frustum_culled = False
    m.cast_shadow = m.receive_shadow = True

mixer = tp.AnimationMixer(res.scene)
mixer.clip_action({c.name: c for c in res.animations}["TakeOff"]).play()
# each frame: mixer.update(dt)
```

### Handing over between clips

`TakeOff` and `Land` move the bird inside the clip. The flight clips hold it in place at the node, so
you move the node (about 2.5 m/s). In the bird's own frame, relative to the perch:

- when `TakeOff` ends, put the node at `(0, 1.25, 5.95)` and start a flight clip;
- before `Land`, bring the flying node to `(0, 0.77, -6.25)`, then put the node on the perch and play it.

The wingbeats are not matched at either switch: crossfade over about 0.2 s. Neither hand-over has been
tried in an application yet.

## Limits

- Checked in threepp's OpenGL renderer and glTF loader only. Not tried in Vulkan.
- A close-up bird; there is no low-detail version.
- Wings open and fold as a straight blend between two shapes: fine in motion, ragged if paused.
- No jaw or blink.

## Files

| file | what |
| --- | --- |
| `build.py` | writes the GLBs |
| `eagle.py` | the perched bird and its materials |
| `rig.py` | pairs the perched and flying birds into one rig |
| `takeoff.py`, `landing.py` | the two choreographies |
| `flight.py` | spread wings, tail, tucked feet, skeleton, wingbeat |
| `body.py`, `plumes.py`, `parts.py` | head and trunk plumage; large feathers; bill, eyes, feet |
| `feathers.py`, `geo.py`, `glb.py` | feather atlas and card; mesh and noise helpers; glTF writer |
