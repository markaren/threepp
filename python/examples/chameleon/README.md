# Panther chameleon

A chameleon sculpted, rigged, coloured and lit in code, and drawn by the `GLRenderer`. There is no model, scan or texture
file. Every one of its 17,500 scales is real geometry.

    python play.py               # live: the eyes follow the mouse

| | |
|---|---|
| Mouse | both eyes, and some of the head, follow it; leave it still and each eye wanders off on its own |
| Drag, wheel | orbit, zoom |
| W / S | walk forward, back |
| C | change colour |
| A | ambient occlusion on, off |

    python stills.py --views hero,face     # stills with soft shadows and depth of field
    python film.py --rough                 # a 17 s film, small; without --rough 1920 x 1080
    python check_feet.py                   # measures that the feet clear each other, the belly and the branch

## What it needs

`numpy`, `scipy`, `pillow` and [Warp](https://github.com/NVIDIA/warp) (`warp-lang`) with an NVIDIA GPU, which the
sculpting runs on. The first run takes about half a minute to sculpt and keeps the result in `cache/` (about 270 MB).
`film.py` needs ffmpeg (`pip install imageio-ffmpeg` will do).

With a [threepp_data](https://github.com/markaren/threepp_data) checkout beside this repository, or `THREEPP_DATA_DIR`
set, an HDR sky lights it. Without one, its own painted forest does.

## How it is made

| File | |
|---|---|
| `anatomy.py` | proportions, joints, spines, claws |
| `sculpt.py` | a signed distance field of the body. One seed point per scale is scattered over its surface, sized by where it sits; each scale is the ground nearest to its seed, raised to a bead. Marching cubes turns it into 1.6 million vertices |
| `skin.py` | colour. A vertex knows its kind of skin and its place along the body; a 256 x 128 texture turns that into a colour. Changing mood rewrites the texture, not the mesh, and each scale turns at its own moment |
| `rig.py` | 79 bones, skin weights taken at each scale's centre so that scales ride stiffly and the skin between them stretches, the grip of the feet, the spiral of the tail, the walk |
| `life.py` | eyes that look about separately, breathing, the sway of the body |
| `stage.py` | branch, leaves, forest, light |
| `chameleon.py` | all of it put together: `Chameleon(scene)`, then `pose(...)` every frame |

The stills and the film average many passes per frame, each with the camera, the lights and the pose moved a little.
That gives the soft shadows, the depth of field and the motion blur; the live window draws one pass.
